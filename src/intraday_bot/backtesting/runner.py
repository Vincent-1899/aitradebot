"""
src/intraday_bot/backtesting/runner.py — Phase 10

Deterministic historical bar replay engine.

Replays bars through the full strategy pipeline using PaperBroker
for simulated execution. Uses BacktestClock to patch time.time()
so all timestamp-dependent logic (SessionGuard, decay functions)
behaves correctly during replay.

RunResult fields (canonical — used by tests and reporting):
    fills               list[FillEvent]       — all fills across the run
    session_summaries   list[dict]            — one dict per session date
    bars_processed      int                   — total bars fed to pipeline
    sessions_run        int                   — number of session dates processed
    metrics             BacktestMetrics       — aggregate performance metrics
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class BacktestMetrics:
    """Aggregate performance metrics for a completed backtest run."""
    net_pnl: float = 0.0
    total_commission: float = 0.0
    total_fills: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0


@dataclass
class RunResult:
    """
    Output of BacktestRunner.run().

    Field names are canonical and must not be changed — test files depend on:
        .fills
        .session_summaries
        .bars_processed
        .sessions_run
        .metrics
    """
    fills: list = field(default_factory=list)
    session_summaries: list = field(default_factory=list)
    bars_processed: int = 0
    sessions_run: int = 0
    metrics: BacktestMetrics = field(default_factory=BacktestMetrics)


# ---------------------------------------------------------------------------
# BacktestRunner
# ---------------------------------------------------------------------------


class BacktestRunner:
    """
    Replay historical bar data through the full intraday trading pipeline.

    All injected components are called in the same order as TradingEngine.on_bar(),
    ensuring backtest behaviour is identical to paper/live behaviour.

    Args:
        loader:               HistoricalDataLoader instance.
        clock:                BacktestClock instance (installed during run).
        event_bus:            Shared EventBus.
        feature_engine:       Phase 3 FeatureEngine (or stub).
        regime_classifier:    Phase 4 RegimeClassifier (or stub).
        ensemble_scorer:      Phase 6 EnsembleScorer (or stub).
        strategy_router:      Phase 7 StrategyRouter (or stub).
        pre_trade_gate:       Phase 8 PreTradeGate (or stub).
        paper_broker:         Phase 9 PaperBroker.
        order_manager:        Phase 9 OrderManager.
        fill_tracker:         Phase 9 FillTracker.
        session_guard:        Phase 8/10 SessionGuard.
        trade_journal:        Phase 10 TradeJournal.
        close_window_minutes: Minutes before session close to trigger flat.
    """

    def __init__(
        self,
        loader,
        clock,
        event_bus,
        feature_engine,
        regime_classifier,
        ensemble_scorer,
        strategy_router,
        pre_trade_gate,
        paper_broker,
        order_manager,
        fill_tracker,
        session_guard,
        trade_journal,
        close_window_minutes: int = 15,
    ) -> None:
        self._loader = loader
        self._clock = clock
        self._bus = event_bus
        self._feature_engine = feature_engine
        self._regime_classifier = regime_classifier
        self._ensemble_scorer = ensemble_scorer
        self._strategy_router = strategy_router
        self._pre_trade_gate = pre_trade_gate
        self._broker = paper_broker
        self._om = order_manager
        self._ft = fill_tracker
        self._guard = session_guard
        self._journal = trade_journal
        self._close_window_minutes = close_window_minutes

    def run(
        self,
        symbols: list[str],
        start: str,
        end: str,
        resolution: int = 60,
        initial_capital: float = 100_000.0,
    ) -> RunResult:
        """
        Execute a full historical replay across the given date range.

        Args:
            symbols:         List of ticker symbols.
            start:           Start date ISO string "YYYY-MM-DD".
            end:             End date ISO string "YYYY-MM-DD".
            resolution:      Bar resolution in seconds.
            initial_capital: Starting equity for metrics.

        Returns:
            RunResult with fills, session_summaries, bars_processed,
            sessions_run, and metrics.

        Raises:
            RuntimeError: If no data is loaded for any symbol in the range.
        """
        result = RunResult()

        # Build list of session dates
        session_dates = _date_range(start, end)

        total_bars = 0
        all_fills: list = []

        for session_date in session_dates:
            session_str = session_date.isoformat()

            # Load bars for this session
            session_bars: dict[str, list] = {}
            for symbol in symbols:
                try:
                    bars = self._loader.load(
                        symbol=symbol,
                        session_date=session_str,
                        resolution=resolution,
                    )
                    if bars:
                        session_bars[symbol] = bars
                except Exception:
                    logger.warning(
                        "backtest_runner_load_failed",
                        symbol=symbol,
                        session=session_str,
                    )

            if not session_bars:
                logger.warning(
                    "backtest_runner_no_data",
                    session=session_str,
                    symbols=symbols,
                )
                continue

            # Snapshot P&L before this session to compute per-session delta
            pnl_before = self._ft.session_summary()["session_net_pnl"]

            # Reset per-session state
            try:
                self._ft.reset()
            except Exception:
                pass

            # Merge and sort all bars chronologically
            all_bars = []
            for sym_bars in session_bars.values():
                all_bars.extend(sym_bars)
            all_bars.sort(key=lambda b: b.timestamp)

            if not all_bars:
                continue

            session_bar_count = 0

            with self._clock:
                for bar in all_bars:
                    self._clock.set(bar.timestamp)
                    self._process_bar(bar)
                    session_bar_count += 1

                # Force flat at end of session
                try:
                    self._guard.force_flat(session_date=session_str)
                except Exception:
                    logger.exception(
                        "backtest_runner_force_flat_failed",
                        session=session_str,
                    )

            total_bars += session_bar_count
            session_fills = self._ft.fills()
            all_fills.extend(session_fills)

            # Per-session summary with delta P&L
            summary = self._ft.session_summary()
            session_pnl = summary["session_net_pnl"]

            session_summary_dict = {
                "session_date": session_str,
                "bars_processed": session_bar_count,
                "session_net_pnl": round(session_pnl, 6),
                "session_commission": round(summary["session_commission"], 6),
                "total_fills": summary["total_fills"],
                "per_strategy": summary["per_strategy"],
            }
            result.session_summaries.append(session_summary_dict)

            # Persist to journal
            _write = (
                getattr(self._journal, "write_session_summary", None)
                or getattr(self._journal, "flush_session_summary", None)
            )
            if _write is not None:
                try:
                    _write(session_str, session_summary_dict)
                except Exception:
                    logger.exception(
                        "backtest_runner_journal_write_failed",
                        session=session_str,
                    )

            result.sessions_run += 1
            logger.info(
                "backtest_runner_session_complete",
                session=session_str,
                bars=session_bar_count,
                fills=len(session_fills),
                pnl=session_pnl,
            )

        if result.sessions_run == 0 and not result.session_summaries:
            raise RuntimeError(
                f"no data loaded for symbols={symbols} "
                f"between {start} and {end}"
            )

        result.fills = all_fills
        result.bars_processed = total_bars

        # Compute aggregate metrics
        result.metrics = _compute_metrics(
            session_summaries=result.session_summaries,
            fills=all_fills,
            initial_capital=initial_capital,
        )

        logger.info(
            "backtest_runner_complete",
            sessions=result.sessions_run,
            bars=result.bars_processed,
            fills=len(result.fills),
            net_pnl=result.metrics.net_pnl,
        )

        return result

    def _process_bar(self, bar) -> None:
        """Push one bar through the full pipeline in deterministic order."""
        _call(self._feature_engine, "on_bar", bar)
        _call(self._regime_classifier, "on_bar", bar)
        _call(self._ensemble_scorer, "on_bar", bar)
        _call(self._strategy_router, "on_bar", bar)

        try:
            self._broker.process_bar(symbol=bar.symbol, bar=bar)
        except Exception:
            logger.exception("backtest_runner_broker_error", symbol=bar.symbol)

        _mtm = (
            getattr(self._ft, "mark_to_market", None)
            or getattr(self._ft, "update_unrealised", None)
        )
        if _mtm is not None:
            try:
                _mtm(symbol=bar.symbol, price=bar.close)
            except Exception:
                logger.exception("backtest_runner_mtm_error", symbol=bar.symbol)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _call(component, method: str, *args) -> None:
    """Call component.method(*args) safely, swallowing exceptions."""
    if component is None:
        return
    fn = getattr(component, method, None)
    if fn is None:
        return
    try:
        fn(*args)
    except Exception:
        logger.exception(f"backtest_runner_component_error method={method}")


def _date_range(start: str, end: str) -> list[date]:
    """Return a list of calendar dates from start to end inclusive."""
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    result = []
    current = s
    while current <= e:
        result.append(current)
        current += timedelta(days=1)
    return result


def _compute_metrics(
    session_summaries: list[dict],
    fills: list,
    initial_capital: float,
) -> BacktestMetrics:
    """Compute aggregate BacktestMetrics from session summaries and fills."""
    import math

    if not session_summaries:
        return BacktestMetrics()

    net_pnl = sum(s["session_net_pnl"] for s in session_summaries)
    total_commission = sum(s["session_commission"] for s in session_summaries)
    total_fills = sum(s["total_fills"] for s in session_summaries)

    # Win rate and profit factor from fill-level realised P&L
    from intraday_bot.strategies.base_strategy import TradeIntent
    exit_pnls = []
    for f in fills:
        if hasattr(f, "intent") and f.intent in (
            TradeIntent.EXIT, TradeIntent.SCALE_OUT
        ):
            if hasattr(f, "realised_pnl"):
                exit_pnls.append(f.realised_pnl)

    wins = [p for p in exit_pnls if p > 0]
    losses = [p for p in exit_pnls if p < 0]
    win_rate = len(wins) / len(exit_pnls) if exit_pnls else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (
        gross_profit / gross_loss if gross_loss > 0 else (1.0 if gross_profit == 0 else math.inf)
    )

    # Max drawdown from cumulative P&L curve
    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0
    daily_returns = []
    for s in session_summaries:
        pnl = s["session_net_pnl"]
        cumulative += pnl
        peak = max(peak, cumulative)
        drawdown = peak - cumulative
        max_dd = max(max_dd, drawdown)
        daily_returns.append(pnl / initial_capital if initial_capital > 0 else 0.0)

    # Sharpe and Sortino (annualised, 252 trading days)
    sharpe = sortino = 0.0
    if len(daily_returns) >= 2:
        import statistics
        mean_r = statistics.mean(daily_returns)
        std_r = statistics.stdev(daily_returns)
        sharpe = (mean_r / std_r * (252 ** 0.5)) if std_r > 0 else 0.0
        downside = [r for r in daily_returns if r < 0]
        std_down = statistics.stdev(downside) if len(downside) >= 2 else 0.0
        sortino = (mean_r / std_down * (252 ** 0.5)) if std_down > 0 else 0.0

    # Sanitise non-finite values
    def _safe(v: float) -> float:
        return v if math.isfinite(v) else 0.0

    return BacktestMetrics(
        net_pnl=round(_safe(net_pnl), 6),
        total_commission=round(_safe(total_commission), 6),
        total_fills=total_fills,
        win_rate=round(_safe(win_rate), 4),
        profit_factor=round(_safe(profit_factor), 4),
        max_drawdown=round(_safe(max_dd), 6),
        sharpe_ratio=round(_safe(sharpe), 4),
        sortino_ratio=round(_safe(sortino), 4),
    )