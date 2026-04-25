from __future__ import annotations

import os
from dataclasses import dataclass

from infrastructure.exceptions import ConfigError
from infrastructure.observability.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SecretRef:
    """Reference to a secret stored in an environment variable.

    Attributes:
        env_var: Name of the environment variable to read.
        required: Whether the secret must be present. If ``True`` and the env var
            is missing, resolution raises :class:`ConfigError`.
        redacted_hint: Non-sensitive label used in log output (e.g.
            ``"exchange_api_key"``).
    """

    env_var: str
    required: bool = True
    redacted_hint: str = ""


def resolve(ref: SecretRef) -> str:
    """Resolve a single secret from the process environment.

    The resolved value is **never** logged. Only the *redacted_hint* is
    emitted at DEBUG level.

    Args:
        ref: Specification of the secret to resolve.

    Returns:
        The secret value, or ``""`` when the env var is absent and
        ``ref.required`` is ``False``.

    Raises:
        ConfigError: When the env var is missing and ``ref.required`` is ``True``.
    """
    value = os.environ.get(ref.env_var)
    if value is None or value == "":
        if ref.required:
            raise ConfigError(
                f"Missing required secret: environment variable '{ref.env_var}' is not set "
                f"(hint: {ref.redacted_hint or ref.env_var})",
            )
        return ""

    logger.debug(
        "resolved_secret",
        redacted_hint=ref.redacted_hint or ref.env_var,
        env_var=ref.env_var,
    )
    return value


def resolve_all(refs: dict[str, SecretRef]) -> dict[str, str]:
    """Resolve multiple secrets in one pass.

    Collects *all* missing required secrets before raising so that operators
    receive a complete list of env vars to set.

    Args:
        refs: Mapping from logical secret name to :class:`SecretRef`.

    Returns:
        Mapping from logical secret name to resolved value.

    Raises:
        ConfigError: When one or more required secrets are missing.
    """
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for name, ref in refs.items():
        try:
            resolved[name] = resolve(ref)
        except ConfigError:
            missing.append(ref.env_var)

    if missing:
        raise ConfigError(
            f"Missing required secrets: {', '.join(missing)}",
        )

    return resolved


def is_credential_shaped(field_name: str) -> bool:
    """Return ``True`` if *field_name* looks like it holds a credential.

    The check is case-insensitive and looks for substrings commonly used in
    secret-bearing identifiers: ``key``, ``secret``, ``password``, ``token``,
    and ``credential``.
    """
    lower = field_name.lower()
    return any(
        token in lower
        for token in ("key", "secret", "password", "token", "credential")
    )
