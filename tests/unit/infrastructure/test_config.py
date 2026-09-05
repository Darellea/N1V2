from __future__ import annotations
import pytest
from decimal import Decimal

from pydantic import ValidationError

from infrastructure.config.env_var_schema import _coerce_env_value
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import ConfigError
from infrastructure.config.loader import load_config


class TestN1V2Config:
    def test_loads_with_all_defaults(self) -> None:
        config = N1V2Config()
        assert config.trading.mode == TradingMode.PAPER
        assert config.strategy.symbols == ["BTC/USDT"]

    def test_risk_config_max_drawdown_pct_default(self) -> None:
        config = N1V2Config()
        assert config.risk.max_drawdown_pct == Decimal("0.05")

    def test_ml_config_max_inference_ms_default(self) -> None:
        config = N1V2Config()
        assert config.ml.max_inference_ms == 2000

    def test_api_config_enable_docs_defaults_to_false(self) -> None:
        config = N1V2Config()
        assert config.api.enable_docs is False

    def test_validate_for_mode_paper_passes_with_valid_config(self, monkeypatch) -> None:
        monkeypatch.setenv("N1V2_EXCHANGE_API_KEY", "test_api_key")
        monkeypatch.setenv("N1V2_EXCHANGE_API_SECRET", "test_api_secret")
        config = N1V2Config(
            exchange={"api_key": "test", "api_secret": "test", "base_url": "https://test.exchange"},
            api={"api_key": "valid-key"},
        )
        # Should not raise
        config.validate_for_mode(TradingMode.PAPER)

    def test_validate_for_mode_live_raises_when_exchange_api_key_empty(self) -> None:
        config = N1V2Config(
            exchange={"api_key": "", "api_secret": "test"},
            risk={
                "circuit_breaker_loss_streak": 3,
            },
            api={"api_key": "valid-key"},
        )
        with pytest.raises(ConfigError, match="api_key"):
            config.validate_for_mode(TradingMode.LIVE)

    def test_validate_for_mode_paper_raises_when_api_key_empty(self, monkeypatch) -> None:
        monkeypatch.setenv("N1V2_EXCHANGE_API_KEY", "test_api_key")
        monkeypatch.setenv("N1V2_EXCHANGE_API_SECRET", "test_api_secret")
        config = N1V2Config(
            exchange={"api_key": "test", "api_secret": "test", "base_url": "https://test.exchange"},
            api={"api_key": ""},
        )
        with pytest.raises(ConfigError, match="api.api_key"):
            config.validate_for_mode(TradingMode.PAPER)

    def test_validate_for_mode_live_raises_when_api_key_empty(self) -> None:
        config = N1V2Config(
            exchange={"api_key": "test", "api_secret": "test"},
            risk={"circuit_breaker_loss_streak": 3},
            api={"api_key": ""},
        )
        with pytest.raises(ConfigError, match="api.api_key"):
            config.validate_for_mode(TradingMode.LIVE)

    def test_validate_for_mode_live_passes_with_non_empty_api_key(self) -> None:
        config = N1V2Config(
            exchange={"api_key": "test", "api_secret": "test"},
            risk={"circuit_breaker_loss_streak": 3},
            api={"api_key": "some-valid-key"},
        )
        config.validate_for_mode(TradingMode.LIVE)  # should not raise

    def test_validate_for_mode_backtest_not_affected_by_empty_api_key(self) -> None:
        config = N1V2Config(
            backtest={
                "start_date": "2024-01-01T00:00:00Z",
                "end_date": "2024-02-01T00:00:00Z",
            },
        )
        config.validate_for_mode(TradingMode.BACKTEST)  # should not raise (no api check)

    def test_load_config_reads_dotenv_file(self, tmp_path, monkeypatch) -> None:
        """Verify load_config() reads .env file via python-dotenv."""
        # Write temporary .env file with notifier enabled
        env_content = "N1V2_NOTIFIER_ENABLED=true\n"
        env_file = tmp_path / ".env"
        env_file.write_text(env_content)
        # Change working directory to tmp_path so load_dotenv finds the temp .env
        monkeypatch.chdir(tmp_path)
        # Load config (no explicit config path, no mode)
        config = load_config()
        assert config.notifier.enabled is True

    def test_env_var_decimal_precision_preserved(self) -> None:
        """Env-var str "0.05" must produce exact Decimal("0.05") via Pydantic coercion (C-11)."""
        from infrastructure.config.env_var_schema import parse_env_overrides
        import os
        os.environ["N1V2_RISK_MAX_DRAWDOWN_PCT"] = "0.05"
        try:
            overrides = parse_env_overrides()
            config = N1V2Config(**overrides)
            assert config.risk.max_drawdown_pct == Decimal("0.05")
            assert tuple(config.risk.max_drawdown_pct.as_tuple().digits) == (5,)
        finally:
            del os.environ["N1V2_RISK_MAX_DRAWDOWN_PCT"]

    def test_env_var_int_field_still_coerces(self) -> None:
        """Integer-typed env-var fields must still work correctly."""
        from infrastructure.config.env_var_schema import parse_env_overrides
        import os
        os.environ["N1V2_EXECUTION_IDEMPOTENCY_TTL_SECONDS"] = "600"
        try:
            overrides = parse_env_overrides()
            config = N1V2Config(**overrides)
            assert config.execution.idempotency_ttl_seconds == 600
            assert isinstance(config.execution.idempotency_ttl_seconds, int)
        finally:
            del os.environ["N1V2_EXECUTION_IDEMPOTENCY_TTL_SECONDS"]

    def test_env_var_bool_still_coerces(self) -> None:
        """Boolean env-var fields must still work correctly."""
        from infrastructure.config.env_var_schema import parse_env_overrides
        import os
        os.environ["N1V2_NOTIFIER_ENABLED"] = "false"
        try:
            overrides = parse_env_overrides()
            config = N1V2Config(**overrides)
            assert config.notifier.enabled is False
            assert isinstance(config.notifier.enabled, bool)
        finally:
            del os.environ["N1V2_NOTIFIER_ENABLED"]

    def test_coerce_env_value_numeric_str_returns_string(self) -> None:
        """_coerce_env_value must return str for non-integer numeric strings (C-11)."""
        result = _coerce_env_value("0.05")
        assert isinstance(result, str)
        assert result == "0.05"

    def test_coerce_env_value_int_still_returns_int(self) -> None:
        """_coerce_env_value must still return int for integer strings."""
        result = _coerce_env_value("42")
        assert isinstance(result, int)
        assert result == 42

    def test_retired_risk_field_max_consecutive_losses_rejected(self) -> None:
        """extra="forbid": the retired max_consecutive_losses name must fail."""
        with pytest.raises(ValidationError):
            N1V2Config.model_validate({"risk": {"max_consecutive_losses": 3}})

    def test_retired_backtest_field_report_dir_rejected(self) -> None:
        """extra="forbid": the retired report_dir name must fail."""
        with pytest.raises(ValidationError):
            N1V2Config.model_validate({"backtest": {"report_dir": "reports/"}})