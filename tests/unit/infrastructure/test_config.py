from __future__ import annotations
import pytest
from decimal import Decimal

from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.exceptions import ConfigError
from infrastructure.config.loader import load_config


class TestN1V2Config:
    def test_loads_with_all_defaults(self) -> None:
        config = N1V2Config()
        assert config.trading.mode == TradingMode.PAPER
        assert config.trading.symbols == ["BTC/USDT"]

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
        )
        # Should not raise
        config.validate_for_mode(TradingMode.PAPER)

    def test_validate_for_mode_live_raises_when_api_key_empty(self) -> None:
        config = N1V2Config(
            exchange={"api_key": "", "api_secret": "test"},
            risk={
                "circuit_breaker_loss_streak": 3,
            },
        )
        with pytest.raises(ConfigError, match="api_key"):
            config.validate_for_mode(TradingMode.LIVE)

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