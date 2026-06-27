"""
TradingEngine — top-level orchestration layer for paper trading and live deployment.

Responsibilities
────────────────
- Wire all subsystems into a coherent runtime.
- Expose start() / stop() lifecycle.
- Provide on_bar() as the central per-bar processing entry point.
- Enforce deterministic pipeline order per bar.
- Support graceful session end: flat-all-positions → report → journal.
- Allow full component injection for testability.

Processing order per bar
────────────────────────
  1. BacktestClock.set(ts)        — sync simulated time (if clock injected)
  2. FeatureEngine.on_bar(bar)    — update rolling features
  3. RegimeClassifier.on_bar(bar) — update regime state
  4. EnsembleScorer.on_bar(bar)   — score ML signals → publishes SIGNAL events
  5. StrategyRouter.on_bar(bar)   — strategies queue OrderRequests
  6. PaperBroker.process_bar(bar) — fill queued orders at bar prices
  7. FillTracker.mark_to_market() — update unrealised P&L at bar close
  8. SessionGuard flat-window check — trigger stop() if in close window

Design notes
────────────
- on_bar() is NOT thread-safe. In live mode, serialise incoming market
  data in a queue.Queue and drain from a single thread.
- All optional components (feature_engine, regime_classifier, ensemble_scorer,
  strategy_router) are called only if not None. This allows stub-free partial
  wiring for integration tests.
- mark_to_market() and write_session_summary() are called via getattr with
  a hasattr guard to remain compatible with Phase 9/10 implementations that
  may name these methods differently.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Callable, Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Bar
from intraday_bot.execution.brokers.paper_broker import PaperBroker
from intraday_bot.execution.fill_tracker import FillTracker
from intraday_bot.execution.order_manager import OrderManager
from intraday_bot.reporting.performance_engine import PerformanceEngine
from intraday_bot.reporting.trade_journal import TradeJournal
from intraday_bot.risk.session_guard import SessionGuard

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class TradingEngine:
    """
    Top-level wiring and runtime orchestration for the intraday trading bot.

    For backtesting, use BacktestRunner directly — it handles deterministic
    replay, clock patching, and per-session P&L delta accounting.

    Args:
        symbols:             Ticker symbols to process bars for.
        event_bus:           Shared EventBus instance.
        fill_tracker:        Phase 9 FillTracker.
        order_manager:       Phase 9 OrderManager.
        paper_broker:        Phase 9 PaperBroker.
        session_guard:       Phase 8/10 SessionGuard.
        performance_engine:  Phase 10 PerformanceEngine.
        trade_journal:       Phase 10 TradeJournal.
        initial_capital:     Starting equity for P&L reporting.
        feature_engine:      Optional Phase 3 component; receives on_bar(bar).
        regime_classifier:   Optional Phase 4 component; receives on_bar(bar).
        ensemble_scorer:     Optional Phase 6 component; receives on_bar(bar).
        strategy_router:     Optional Phase 7 component; receives on_bar(bar).
        clock:               Optional BacktestClock for simulated time.
        on_session_end_hook: Optional callable fired after stop() completes.
    """

    def __init__(
        self,
        symbols: list[str],
        event_bus: EventBus,
        fill_tracker: FillTracker,
        order_manager: OrderManager,
        paper_broker: PaperBroker,
        session_guard: SessionGuard,
        performance_engine: PerformanceEngine,
        trade_journal: TradeJournal,
        initial_capital: float = 100_000.0,
        feature_engine: Optional[object] = None,
        regime_classifier: Optional[object] = None,
        ensemble_scorer: Optional[object] = None,
        strategy_router: Optional[object] = None,
        clock: Optional[object] = None,
        on_session_end_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        self._symbols = set(symbols)
        self._bus = event_bus
        self._ft = fill_tracker
        self._om = order_manager
        self._broker = paper_broker
        self._guard = session_guard
        self._perf = performance_engine
        self._journal = trade_journal
        self._capital = initial_capital
        self._feature_engine = feature_engine
        self._regime_classifier = regime_classifier
        self._ensemble_scorer = ensemble_scorer
        self._strategy_router = strategy_router
        self._clock = clock
        self._on_session_end = on_session_end_hook

        self._running = False
        self._lock = threading.Lock()
        self._session_date: Optional[str] = None
        self._bars_processed: int = 0
        self._flat_triggered = False  # prevent redundant stop() from flat window

        logger.info(
            "trading_engine_created",
            symbols=sorted(self._symbols),
            initial_capital=initial_capital,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Initialise state and begin accepting bars.

        Safe to call once per session. Calling start() on an already-running
        engine logs a warning and returns without resetting state.
        """
        with self._lock:
            if self._running:
                logger.warning("trading_engine_already_running")
                return

            self._session_date = datetime.now(tz=timezone.utc).date().isoformat()
            self._bars_processed = 0
            self._flat_triggered = False
            self._running = True

        # Subscribe PerformanceEngine to risk/fill events outside the lock
        try:
            self._perf.subscribe()
        except Exception:
            logger.exception("trading_engine_perf_subscribe_failed")

        logger.info(
            "trading_engine_started",
            session_date=self._session_date,
        )

    def stop(self) -> None:
        """
        Trigger flat-all-positions, generate the end-of-session report,
        and persist the session summary to the TradeJournal.

        Idempotent: safe to call multiple times. Only the first call executes.
        """
        with self._lock:
            if not self._running:
                return
            self._running = False

        logger.info(
            "trading_engine_stopping",
            session_date=self._session_date,
            bars_processed=self._bars_processed,
        )

        # 1. Flat all open positions
        try:
            self._guard.force_flat(session_date=self._session_date)
        except Exception:
            logger.exception("trading_engine_flat_failed")

        # 2. Generate report
        try:
            report = self._perf.generate_report(
                session_date=self._session_date or "unknown",
                initial_capital=self._capital,
            )
        except Exception:
            logger.exception("trading_engine_report_generation_failed")
            report = None

        # 3. Persist session summary — use write_session_summary if available,
        #    fall back to flush_session_summary (alternate Phase 10 naming)
        if report is not None:
            _write = (
                getattr(self._journal, "write_session_summary", None)
                or getattr(self._journal, "flush_session_summary", None)
            )
            if _write is not None:
                try:
                    _write(
                        self._session_date or "unknown",
                        report.session_summary,
                    )
                except Exception:
                    logger.exception("trading_engine_journal_write_failed")
            else:
                logger.warning(
                    "trading_engine_journal_no_write_method",
                    hint="TradeJournal has neither write_session_summary nor flush_session_summary",
                )

            logger.info(
                "trading_engine_session_complete",
                session_date=self._session_date,
                net_pnl=getattr(report.metrics, "net_pnl", "n/a"),
                total_fills=getattr(report.metrics, "total_fills", "n/a"),
            )

        # 4. Fire optional hook
        if self._on_session_end is not None:
            try:
                self._on_session_end()
            except Exception:
                logger.exception("trading_engine_session_end_hook_failed")

        logger.info("trading_engine_stopped")

    def is_running(self) -> bool:
        """Return True if the engine has been started and not yet stopped."""
        return self._running

    # ------------------------------------------------------------------
    # Bar processing
    # ------------------------------------------------------------------

    def on_bar(self, bar: Bar) -> None:
        """
        Process one bar through the full strategy pipeline.

        Bars received after stop() are dropped silently.
        Bars for symbols not in self._symbols are dropped silently.

        Pipeline:
          1  Clock sync
          2  FeatureEngine
          3  RegimeClassifier
          4  EnsembleScorer
          5  StrategyRouter
          6  PaperBroker fill
          7  Mark-to-market
          8  SessionGuard flat-window check
        """
        if not self._running:
            return

        if bar.symbol not in self._symbols:
            return

        # 1. Sync simulated clock (duck-typed: accepts any object with set(ts))
        if self._clock is not None:
            try:
                self._clock.set(bar.timestamp)
            except ValueError:
                logger.warning(
                    "trading_engine_clock_non_monotonic",
                    symbol=bar.symbol,
                    ts=bar.timestamp,
                )
            except Exception:
                logger.exception("trading_engine_clock_error")

        # 2. Feature engine
        self._call_component(self._feature_engine, "on_bar", bar, "feature_engine")

        # 3. Regime classifier
        self._call_component(self._regime_classifier, "on_bar", bar, "regime_classifier")

        # 4. Ensemble scorer (publishes SIGNAL events via event bus)
        self._call_component(self._ensemble_scorer, "on_bar", bar, "ensemble_scorer")

        # 5. Strategy router (subscribes to SIGNAL events, queues OrderRequests)
        self._call_component(self._strategy_router, "on_bar", bar, "strategy_router")

        # 6. Fill queued orders against this bar
        try:
            self._broker.process_bar(symbol=bar.symbol, bar=bar)
        except Exception:
            logger.exception(
                "trading_engine_broker_error", symbol=bar.symbol
            )

        # 7. Mark-to-market (method name may vary across Phase 9 builds)
        _mtm = (
            getattr(self._ft, "mark_to_market", None)
            or getattr(self._ft, "update_unrealised", None)
        )
        if _mtm is not None:
            try:
                _mtm(symbol=bar.symbol, price=bar.close)
            except Exception:
                logger.exception(
                    "trading_engine_mtm_error", symbol=bar.symbol
                )

        # 8. Session guard flat-window check
        # Guard with _flat_triggered to prevent re-entrant stop() calls
        if not self._flat_triggered:
            try:
                if self._guard.is_in_flat_window(bar.timestamp):
                    self._flat_triggered = True
                    logger.info(
                        "trading_engine_flat_window_triggered",
                        symbol=bar.symbol,
                        ts=bar.timestamp,
                        session_date=self._session_date,
                    )
                    self.stop()
                    return
            except Exception:
                logger.exception(
                    "trading_engine_session_guard_error", symbol=bar.symbol
                )

        self._bars_processed += 1

        logger.debug(
            "trading_engine_bar_ok",
            symbol=bar.symbol,
            ts=bar.timestamp,
            n=self._bars_processed,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_component(
        self,
        component: Optional[object],
        method: str,
        bar: Bar,
        label: str,
    ) -> None:
        """Call component.method(bar) safely, logging exceptions without raising."""
        if component is None:
            return
        fn = getattr(component, method, None)
        if fn is None:
            return
        try:
            fn(bar)
        except Exception:
            logger.exception(f"trading_engine_{label}_error", symbol=bar.symbol)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def bars_processed(self) -> int:
        """Return total bars processed since the last start()."""
        return self._bars_processed

    def session_date(self) -> Optional[str]:
        """Return current session date as an ISO string, or None before start()."""
        return self._session_date

    def open_positions(self) -> dict:
        """
        Return current open positions.

        Returns:
            Dict[symbol, ExecutionPosition] from FillTracker.open_positions().
            Returns an empty dict if the method is not available.
        """
        fn = getattr(self._ft, "open_positions", None)
        if fn is None:
            return {}
        return fn()

    def session_summary(self) -> dict:
        """
        Return the live session summary from FillTracker.

        Returns:
            Dict with total_fills, session_net_pnl, session_commission,
            per_strategy, open_positions.
        """
        return self._ft.session_summary()

    def reset(self) -> None:
        """
        Reset engine state between paper trading sessions.

        Must only be called after stop(). Resets FillTracker, PaperBroker,
        and internal counters. Does not reset event bus subscriptions.
        """
        if self._running:
            logger.warning(
                "trading_engine_reset_while_running",
                hint="Call stop() before reset()",
            )
            return

        for component, label in [
            (self._ft, "fill_tracker"),
            (self._broker, "paper_broker"),
            (self._om, "order_manager"),
        ]:
            fn = getattr(component, "reset", None)
            if fn is not None:
                try:
                    fn()
                except Exception:
                    logger.exception(f"trading_engine_reset_{label}_failed")

        self._bars_processed = 0
        self._session_date = None
        self._flat_triggered = False
        logger.info("trading_engine_reset")