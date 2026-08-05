from __future__ import annotations

import importlib
from pathlib import Path

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.di import Container
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from infrastructure.exceptions import ConfigurationError, StrategyError
from infrastructure.observability.health import HealthRegistry

from data.cache import OHLCVCache
from data.feed import LiveDataFeed
from data.loader import ParquetDataLoader

from execution.exchange.client import BaseExchangeClient, BinanceClient, BybitClient
from execution.exchange.rate_limiter import RateLimiter
from execution.executors.backtest import BacktestExecutor, DefaultFillSimulator
from execution.executors.live import LiveExecutor
from execution.executors.paper import PaperExecutor
from execution.idempotency import IdempotencyRegistry

from ml.features.engineer import FeatureEngineer
from ml.models.regime import RegimeClassifier
from ml.models.signal_filter import SignalFilterModel
from ml.serving.cache import PredictionCache
from ml.serving.predictor import MLPredictor

from risk.circuit_breaker import CircuitBreaker
from risk.manager import RiskManager
from risk.sizing import (
    FixedFractionalSizer,
    KellySizer,
    VolatilityAdjustedSizer,
)
from risk.stops import (
    ATRStopCalculator,
    FixedPctStopCalculator,
    TrailingStopCalculator,
)

from strategy.base import BaseStrategy
from strategy.signals.combiner import SignalCombiner
from strategy.signals.filter import MLConfidenceFilter

from core.watchdog import ComponentWatchdog
from core.bot_engine import BotEngine

from portfolio.tracker import PortfolioTracker

logger = structlog.get_logger(__name__)


class BotFactory:
    """Wires the full N1V2 component graph for a given trading mode.

    Components are registered into a :class:`Container` by logical type so
    that they can be resolved later if needed (e.g. by the API layer).
    """

    def __init__(self) -> None:
        self._container = Container()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def create(
        self,
        mode: TradingMode,
        config: N1V2Config,
    ) -> BotEngine:
        """Assemble and return a fully-wired :class:`BotEngine`.

        Raises:
            ConfigurationError: If ``config.validate_for_mode(mode)`` fails
                or if an enabled strategy class cannot be imported.
        """
        # 1. Validate configuration for the target mode
        try:
            config.validate_for_mode(mode)
        except Exception as exc:
            raise ConfigurationError(
                f"Configuration validation failed for mode {mode}: {exc}",
            ) from exc

        logger.info("wiring_start", mode=mode.value)

        # 2. Core infrastructure
        event_bus = EventBus()
        self._container.register("event_bus", lambda: event_bus)
        logger.info("wired", component="EventBus", mode=mode.value)

        health_registry = HealthRegistry()
        self._container.register("health_registry", lambda: health_registry)
        logger.info("wired", component="HealthRegistry", mode=mode.value)

        self._container.register("di_container", lambda: self._container)
        logger.info("wired", component="DIContainer", mode=mode.value)

        # 3. Rate limiter
        rate_limiter = RateLimiter(config)
        self._container.register("rate_limiter", lambda: rate_limiter)
        logger.info("wired", component="RateLimiter", mode=mode.value)

        # 4. Exchange client
        # BinanceClient for PAPER (testnet), BybitClient for LIVE.
        # config points to Binance testnet (https://testnet.binance.vision).
        idempotency = IdempotencyRegistry(config.execution.idempotency_ttl_seconds)
        self._container.register("idempotency", lambda: idempotency)
        exchange_client: BaseExchangeClient | None = None
        if mode == TradingMode.LIVE:
            exchange_client = BybitClient(config, rate_limiter, idempotency)
            self._container.register("exchange_client", lambda: exchange_client)  # type: ignore[arg-type]
            logger.info("wired", component="BybitClient", mode=mode.value)
        elif mode == TradingMode.PAPER:
            exchange_client = BinanceClient(config, rate_limiter, idempotency)
            self._container.register("exchange_client", lambda: exchange_client)  # type: ignore[arg-type]
            logger.info("wired", component="BinanceClient", mode=mode.value)

        # 5. ML components
        engineer = FeatureEngineer()
        self._container.register("feature_engineer", lambda: engineer)
        logger.info("wired", component="FeatureEngineer", mode=mode.value)

        prediction_cache = PredictionCache(config)
        self._container.register("prediction_cache", lambda: prediction_cache)
        logger.info("wired", component="PredictionCache", mode=mode.value)

        regime_classifier = RegimeClassifier(engineer, config)
        self._container.register("regime_classifier", lambda: regime_classifier)
        logger.info("wired", component="RegimeClassifier", mode=mode.value)

        signal_filter = SignalFilterModel(config)
        self._container.register("signal_filter", lambda: signal_filter)
        logger.info("wired", component="SignalFilterModel", mode=mode.value)

        ml_predictor = MLPredictor(
            regime_classifier=regime_classifier,
            signal_filter=signal_filter,
            prediction_cache=prediction_cache,
            engineer=engineer,
            config=config,
        )
        self._container.register("ml_predictor", lambda: ml_predictor)
        logger.info("wired", component="MLPredictor", mode=mode.value)

        # 6. Load ML models (cold-start if files absent)
        model_dir = config.ml.model_dir
        classifier_path = model_dir / "regime_classifier.joblib"
        signal_filter_path = model_dir / "signal_filter.joblib"

        if classifier_path.exists():
            await regime_classifier.load_model(classifier_path)
            logger.info("model_loaded", model="regime_classifier", path=str(classifier_path))
        else:
            logger.warning(
                "model_not_found",
                model="regime_classifier",
                path=str(classifier_path),
                message="Continuing with cold-start (UNKNOWN regime)",
            )

        if signal_filter_path.exists():
            await signal_filter.load_model(signal_filter_path)
            logger.info("model_loaded", model="signal_filter", path=str(signal_filter_path))
        else:
            logger.warning(
                "model_not_found",
                model="signal_filter",
                path=str(signal_filter_path),
                message="Continuing with cold-start (0.0 confidence)",
            )

        # 7. Risk components
        circuit_breaker = CircuitBreaker(config)
        self._container.register("circuit_breaker", lambda: circuit_breaker)
        logger.info("wired", component="CircuitBreaker", mode=mode.value)

        sizer = self._build_sizer(config)
        self._container.register("sizer", lambda: sizer)
        logger.info("wired", component=f"{type(sizer).__name__}", mode=mode.value)

        stop_calculator = self._build_stop_calculator(config)
        self._container.register("stop_calculator", lambda: stop_calculator)
        logger.info(
            "wired",
            component=f"{type(stop_calculator).__name__}",
            mode=mode.value,
        )

        risk_manager = RiskManager(
            sizer=sizer,
            stop_calculator=stop_calculator,
            circuit_breaker=circuit_breaker,
            config=config,
        )
        self._container.register("risk_manager", lambda: risk_manager)
        logger.info("wired", component="RiskManager", mode=mode.value)

        # 8. Data components (BACKTEST / PAPER)
        data_loader: ParquetDataLoader | None = None
        data_cache: OHLCVCache | None = None
        if mode in (TradingMode.BACKTEST, TradingMode.PAPER, TradingMode.OPTIMIZE):
            if mode in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
                data_root = Path(config.backtest.data_path)
            else:
                data_root = Path(config.ml.data_path)
            data_loader = ParquetDataLoader(data_root, config)
            self._container.register("data_loader", lambda: data_loader)  # type: ignore[arg-type]
            logger.info("wired", component="ParquetDataLoader", mode=mode.value)

            data_cache = OHLCVCache(config)
            self._container.register("data_cache", lambda: data_cache)
            logger.info("wired", component="OHLCVCache", mode=mode.value)

        # 9. Live data feed (LIVE / PAPER)
        live_feed: LiveDataFeed | None = None
        if mode in (TradingMode.LIVE, TradingMode.PAPER):
            live_feed = LiveDataFeed()
            self._container.register("live_feed", lambda: live_feed)
            logger.info("wired", component="LiveDataFeed", mode=mode.value)

        # 10. Strategies
        strategies = await self._load_strategies(config, event_bus)
        self._container.register("strategies", lambda: strategies)
        logger.info(
            "wired",
            component=f"{len(strategies)} strategies",
            mode=mode.value,
        )

        # 11. Signal combiner & filter
        signal_combiner = SignalCombiner(config)
        self._container.register("signal_combiner", lambda: signal_combiner)
        logger.info("wired", component="SignalCombiner", mode=mode.value)

        ml_confidence_filter = MLConfidenceFilter(
            min_confidence=config.risk.min_ml_confidence,
            config=config,
        )
        self._container.register(
            "ml_confidence_filter",
            lambda: ml_confidence_filter,
        )
        logger.info("wired", component="MLConfidenceFilter", mode=mode.value)

        # 12. Executor
        executor = self._build_executor(
            mode=mode,
            config=config,
            exchange_client=exchange_client,
            event_bus=event_bus,
        )
        self._container.register("executor", lambda: executor)
        logger.info("wired", component=f"{type(executor).__name__}", mode=mode.value)

        # 13. Portfolio tracker
        portfolio_client: BaseExchangeClient | None = exchange_client
        if mode not in (TradingMode.LIVE, TradingMode.PAPER):
            portfolio_client = None
        if mode == TradingMode.OPTIMIZE:
            portfolio_client = None
        portfolio_tracker = PortfolioTracker(
            config=config,
            event_bus=event_bus,
            client=portfolio_client,
        )
        self._container.register("portfolio_tracker", lambda: portfolio_tracker)
        logger.info("wired", component="PortfolioTracker", mode=mode.value)

        # 14. Watchdog
        watchdog = ComponentWatchdog(
            registry=health_registry,
            event_bus=event_bus,
            config=config,
        )
        self._container.register("watchdog", lambda: watchdog)
        logger.info("wired", component="ComponentWatchdog", mode=mode.value)

        # 15. BotEngine
        bot_engine = BotEngine(
            mode=mode,
            config=config,
            event_bus=event_bus,
            strategies=strategies,
            risk_manager=risk_manager,
            executor=executor,
            signal_combiner=signal_combiner,
            ml_confidence_filter=ml_confidence_filter,
            ml_predictor=ml_predictor,
            data_loader=data_loader,
            data_cache=data_cache,
            live_feed=live_feed,
            watchdog=watchdog,
            health_registry=health_registry,
            portfolio_tracker=portfolio_tracker,
            circuit_breaker=circuit_breaker,
            exchange_client=exchange_client,
        )
        self._container.register("bot_engine", lambda: bot_engine)
        logger.info("wired", component="BotEngine", mode=mode.value)

        logger.info("wiring_complete", mode=mode.value)
        return bot_engine

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_sizer(config: N1V2Config) -> KellySizer | FixedFractionalSizer | VolatilityAdjustedSizer:
        """Select and instantiate the position sizer by algorithm name."""
        algo = config.risk.sizing_algorithm
        if algo == "kelly":
            return KellySizer(config)
        if algo == "fixed_fractional":
            return FixedFractionalSizer(config)
        if algo == "volatility_adjusted":
            return VolatilityAdjustedSizer(config)
        raise ConfigurationError(
            f"Unknown sizing_algorithm: {algo!r}. "
            f"Expected one of: kelly, fixed_fractional, volatility_adjusted",
        )

    @staticmethod
    def _build_stop_calculator(
        config: N1V2Config,
    ) -> ATRStopCalculator | FixedPctStopCalculator | TrailingStopCalculator:
        """Select and instantiate the stop calculator by name."""
        name = config.risk.stop_calculator
        if name == "atr":
            return ATRStopCalculator(config)
        if name == "fixed_pct":
            return FixedPctStopCalculator(config)
        if name == "trailing":
            return TrailingStopCalculator(config)
        raise ConfigurationError(
            f"Unknown stop_calculator: {name!r}. "
            f"Expected one of: atr, fixed_pct, trailing",
        )

    @staticmethod
    def _build_executor(
        mode: TradingMode,
        config: N1V2Config,
        exchange_client: BaseExchangeClient | None,
        event_bus: EventBus,
    ) -> BacktestExecutor | PaperExecutor | LiveExecutor:
        """Build the executor matching *mode*."""
        if mode in (TradingMode.BACKTEST, TradingMode.OPTIMIZE):
            fill_simulator = DefaultFillSimulator(config)
            return BacktestExecutor(fill_simulator=fill_simulator, config=config)
        if mode == TradingMode.PAPER:
            return PaperExecutor(config)
        if mode == TradingMode.LIVE:
            if exchange_client is None:
                raise ConfigurationError(
                    "LIVE mode requires an exchange client, but none was created",
                )
            return LiveExecutor(
                client=exchange_client,
                config=config,
                event_bus=event_bus,
            )
        raise ConfigurationError(f"Unsupported trading mode: {mode}")

    @staticmethod
    async def _load_strategies(
        config: N1V2Config,
        event_bus: EventBus,
    ) -> list[BaseStrategy]:
        """Dynamically import and instantiate all enabled strategies.

        Raises:
            ConfigurationError: If a fully-qualified class name cannot be
                imported or the resulting object is not a ``BaseStrategy``.
        """
        strategies: list[BaseStrategy] = []
        for fqcn in config.strategy.enabled_strategies:
            try:
                module_path, _, class_name = fqcn.rpartition(".")
                if not module_path or not class_name:
                    raise ConfigurationError(
                        f"Invalid FQCN format: {fqcn!r}. "
                        "Expected 'package.module.ClassName'",
                    )
                module = importlib.import_module(module_path)
                cls = getattr(module, class_name)
                if not isinstance(cls, type) or not issubclass(cls, BaseStrategy):
                    raise ConfigurationError(
                        f"Class {fqcn!r} is not a subclass of BaseStrategy",
                    )
                instance = cls(
                    strategy_id=class_name,
                    config=config,
                    event_bus=event_bus,
                )
                await instance.validate_config()
                strategies.append(instance)
                logger.info(
                    "strategy_loaded",
                    fqcn=fqcn,
                    strategy_id=instance.strategy_id,
                )
            except ConfigurationError:
                raise
            except (ImportError, AttributeError, StrategyError) as exc:
                logger.error(
                    "strategy_load_failed",
                    fqcn=fqcn,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )
                raise ConfigurationError(
                    f"Failed to load strategy {fqcn!r}: {exc}",
                ) from exc
            except Exception as exc:
                # Unexpected — re-raise as ConfigurationError to preserve interface
                raise ConfigurationError(
                    f"Failed to load strategy {fqcn!r}: {exc}",
                ) from exc
        return strategies