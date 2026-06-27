"""
PerformanceEngine — structured performance and risk report generator.

Data sources
────────────
- ``FillTracker.session_summary()``  — cumulative fill/P&L state snapshot.
- ``OrderManager.history()``         — list of ManagedOrder objects.
- ``Topic.RISK_EVENT``               — DrawdownBreakerEvent stream.
- ``Topic.SESSION_FLAT``             — SessionFlatEvent stream.
- ``runner.RunResult.session_summaries`` — per-session delta dicts for
                                          backtest reports.

Per-strategy attribution
────────────────────────
Attribution in ``PerformanceReport`` comes from ``BacktestMetrics.per_strategy``,
which is computed from ``FillEvent`` objects by ``MetricsEngine``.  The
``session_summary["per_strategy"]`` dicts are included in the report's
``session_summary`` field for display/journal purposes only — they are NOT
summed for metrics computation.

JSON safety
───────────
``to_json()`` uses ``_json_fallback`` which handles ``float("inf")``,
``float("nan")``, and other non-serialisable types.
``BacktestMetrics.to_dict()`` additionally sanitises ratio fields via
``_safe_float()`` before they reach the serialiser.

session_date propagation
────────────────────────
- ``generate_report()``:          injects ``session_date`` into the
                                  single-session summary dict.
- ``generate_backtest_report()``: reads ``session_date`` from runner-
                                  produced delta dicts.  Equity curve
                                  labels are always populated.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import DrawdownBreakerEvent, Topic
from intraday_bot.backtesting.metrics import BacktestMetrics, MetricsEngine
from intraday_bot.execution.fill_tracker import FillEvent, FillTracker
from intraday_bot.execution.order_manager import ManagedOrder, OrderManager
from intraday_bot.reporting.trade_journal import TradeJournal

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# JSON fallback serialiser
# ---------------------------------------------------------------------------


def _json_fallback(obj: Any) -> Any:
    """
    ``json.dump`` ``default`` handler for non-serialisable values.

    Converts ``float("inf")`` and ``float("nan")`` to ``None``.
    All other non-serialisable types fall back to ``str(obj)``.
    """
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return str(obj)


# ---------------------------------------------------------------------------
# PerformanceReport
# ---------------------------------------------------------------------------


@dataclass
class PerformanceReport:
    """
    Structured performance report for one session or a full backtest run.

    Attributes:
        session_date:    ISO date string or run label (e.g. ``"BACKTEST"``).
        session_summary: Combined session summary dict (for display only).
        metrics:         Computed ``BacktestMetrics``.
        risk_events:     Serialised ``DrawdownBreakerEvent`` dicts.
        order_history:   Lightweight order summary dicts.
        equity_curve:    ``[{"session": str, "equity": float}, ...]``.
        generated_at:    UTC Unix timestamp of report creation.
    """

    session_date: str
    session_summary: dict
    metrics: BacktestMetrics
    risk_events: list[dict]
    order_history: list[dict]
    equity_curve: list[dict]
    generated_at: float

    def to_dict(self) -> dict:
        """Serialize the full report to a plain dict."""
        return {
            "session_date": self.session_date,
            "generated_at": self.generated_at,
            "session_summary": self.session_summary,
            "metrics": self.metrics.to_dict(),
            "risk_events": self.risk_events,
            "order_count": len(self.order_history),
            "equity_curve": self.equity_curve,
            "per_strategy": self.metrics.per_strategy,
        }

    def to_json(self, path: str | Path) -> None:
        """
        Write the report to *path* as formatted JSON.

        Safe for ``float("inf")``, ``float("nan")``, and other
        non-serialisable values via ``_json_fallback``.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_fallback)
        logger.info("performance_report_written", path=str(path))

    def to_text(self) -> str:
        """Render the report as human-readable plain text."""
        m = self.metrics
        lines = [
            f"══ Performance Report: {self.session_date} ══",
            "",
            "── P&L ──",
            f"  Gross P&L      : {m.gross_pnl:>12.2f}",
            f"  Commission      : {m.total_commission:>12.2f}",
            f"  Net P&L         : {m.net_pnl:>12.2f}",
            f"  Return          : {m.return_pct * 100:>11.2f}%",
            f"  Final Equity    : {m.final_equity:>12.2f}",
            "",
            "── Trade Statistics ──",
            f"  Round Trips     : {m.total_round_trips:>12d}",
            f"  Win Rate        : {m.win_rate * 100:>11.1f}%",
            f"  Avg Win         : {m.avg_win:>12.2f}",
            f"  Avg Loss        : {m.avg_loss:>12.2f}",
            f"  Profit Factor   : {_fmt_ratio(m.profit_factor):>12}",
            f"  Largest Win     : {m.largest_win:>12.2f}",
            f"  Largest Loss    : {m.largest_loss:>12.2f}",
            "",
            "── Risk-Adjusted ──",
            f"  Sharpe Ratio    : {_fmt_ratio(m.sharpe_ratio):>12}",
            f"  Sortino Ratio   : {_fmt_ratio(m.sortino_ratio):>12}",
            f"  Calmar Ratio    : {_fmt_ratio(m.calmar_ratio):>12}",
            "",
            "── Drawdown ──",
            f"  Max Drawdown    : {m.max_drawdown:>12.2f}",
            f"  Max DD %        : {m.max_drawdown_pct * 100:>11.2f}%",
            f"  Max DD Duration : {m.max_drawdown_duration:>9d} sessions",
            "",
            f"── Sessions: {m.total_sessions} │ Profitable: {m.profitable_sessions} ──",
        ]
        if self.risk_events:
            lines += [
                "",
                f"── Risk Events ({len(self.risk_events)}) ──",
            ]
            for re in self.risk_events:
                lines.append(
                    f"  [{re.get('trigger', '?')}] "
                    f"PnL={re.get('realised_pnl', 0.0):.2f}  "
                    f"Threshold={re.get('threshold', 0.0):.2f}"
                )
        if m.per_strategy:
            lines += ["", "── Per-Strategy ──"]
            for sid, s in m.per_strategy.items():
                lines.append(
                    f"  {sid}: fills={s.get('fill_count', 0)}"
                    f"  net={s.get('net_pnl', 0.0):.2f}"
                    f"  syms={','.join(s.get('symbols_traded', []))}"
                )
        lines.append("══")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# PerformanceEngine
# ---------------------------------------------------------------------------


class PerformanceEngine:
    """
    Consumes fill, order, and risk event data to produce performance reports.

    Args:
        fill_tracker:  Phase 9 ``FillTracker``.
        order_manager: Phase 9 ``OrderManager``.
        trade_journal: Phase 10 ``TradeJournal``.
        event_bus:     Shared ``EventBus``.
    """

    def __init__(
        self,
        fill_tracker: FillTracker,
        order_manager: OrderManager,
        trade_journal: TradeJournal,
        event_bus: EventBus,
    ) -> None:
        self._ft = fill_tracker
        self._om = order_manager
        self._journal = trade_journal
        self._bus = event_bus
        self._risk_events: list[DrawdownBreakerEvent] = []
        logger.info("performance_engine_created")

    # ------------------------------------------------------------------
    # Event bus subscription
    # ------------------------------------------------------------------

    def subscribe(self) -> None:
        """
        Register ``Topic.RISK_EVENT`` and ``Topic.SESSION_FLAT`` handlers.

        Must be called once during system initialisation before any events
        are published.
        """
        self._bus.subscribe(Topic.RISK_EVENT, self._on_risk_event)
        self._bus.subscribe(Topic.SESSION_FLAT, self._on_session_flat)
        logger.info(
            "performance_engine_subscribed",
            topics=[Topic.RISK_EVENT.value, Topic.SESSION_FLAT.value],
        )

    def _on_risk_event(self, event: DrawdownBreakerEvent) -> None:
        """Buffer a received ``DrawdownBreakerEvent`` and persist it."""
        self._risk_events.append(event)
        self._journal.record_risk_event(event)
        logger.warning(
            "performance_engine_risk_event_received",
            trigger=event.trigger.value,
            realised_pnl=event.realised_pnl,
            threshold=event.threshold,
        )

    def _on_session_flat(self, event: object) -> None:
        """Handle ``SessionFlatEvent`` — log session end."""
        session_date = getattr(event, "session_date", "unknown")
        logger.info(
            "performance_engine_session_flat",
            session_date=session_date,
        )

    # ------------------------------------------------------------------
    # Report generation — single session (paper trading / live)
    # ------------------------------------------------------------------

    def generate_report(
        self,
        session_date: str,
        initial_capital: float = 100_000.0,
    ) -> PerformanceReport:
        """
        Generate a ``PerformanceReport`` for the current session.

        For paper trading this reflects all fills accumulated since the last
        ``FillTracker`` reset.  For backtesting, use ``generate_backtest_report()``
        with the runner-produced session delta summaries instead.

        Args:
            session_date:    ISO date string (``"YYYY-MM-DD"``).
            initial_capital: Starting equity.

        Returns:
            ``PerformanceReport``.
        """
        raw_summary = self._ft.session_summary()
        # Inject session_date so equity-curve labels are populated
        session_summary = {**raw_summary, "session_date": session_date}

        fills = self._ft.fills()
        order_history = self._build_order_summary(self._om.history())

        metrics = MetricsEngine.compute(
            fills=fills,
            session_summaries=[session_summary],
            initial_capital=initial_capital,
        )

        equity_curve = [
            {
                "session": session_date,
                "equity": round(
                    initial_capital + session_summary.get("session_net_pnl", 0.0),
                    4,
                ),
            }
        ]

        report = PerformanceReport(
            session_date=session_date,
            session_summary=session_summary,
            metrics=metrics,
            risk_events=self._risk_events_as_dicts(),
            order_history=order_history,
            equity_curve=equity_curve,
            generated_at=time.time(),
        )
        logger.info(
            "performance_report_generated",
            session_date=session_date,
            net_pnl=metrics.net_pnl,
            total_fills=len(fills),
            risk_events=len(self._risk_events),
        )
        return report

    # ------------------------------------------------------------------
    # Report generation — full backtest run
    # ------------------------------------------------------------------

    def generate_backtest_report(
        self,
        session_summaries: list[dict],
        fills: list[FillEvent],
        initial_capital: float = 100_000.0,
        run_label: str = "BACKTEST",
    ) -> PerformanceReport:
        """
        Generate a ``PerformanceReport`` from a completed backtest run.

        ``session_summaries`` MUST be the per-session DELTA dicts produced
        by ``BacktestRunner._replay_session()`` — not raw cumulative
        ``FillTracker.session_summary()`` snapshots.

        Each delta dict must contain:
          ``session_date``, ``session_net_pnl``, ``session_realised_pnl``,
          ``session_commission``, ``total_fills``.

        Args:
            session_summaries: Per-session delta dicts from ``RunResult``.
            fills:             All fill events from the run.
            initial_capital:   Starting equity.
            run_label:         Display label for the report.

        Returns:
            ``PerformanceReport``.
        """
        metrics = MetricsEngine.compute(
            fills=fills,
            session_summaries=session_summaries,
            initial_capital=initial_capital,
        )

        # Build equity curve from delta summaries.
        # Each delta dict has "session_date" (injected by runner).
        equity_curve: list[dict] = []
        running = initial_capital
        for s in session_summaries:
            running += s.get("session_net_pnl", 0.0)
            equity_curve.append(
                {
                    "session": s.get("session_date", ""),
                    "equity": round(running, 4),
                }
            )

        order_history = self._build_order_summary(self._om.history())
        risk_dicts = self._risk_events_as_dicts()

        combined_summary = {
            "session_date": run_label,
            "total_fills": sum(s.get("total_fills", 0) for s in session_summaries),
            "session_realised_pnl": round(
                sum(s.get("session_realised_pnl", 0.0) for s in session_summaries), 4
            ),
            "session_commission": round(
                sum(s.get("session_commission", 0.0) for s in session_summaries), 4
            ),
            "session_net_pnl": round(
                sum(s.get("session_net_pnl", 0.0) for s in session_summaries), 4
            ),
        }

        report = PerformanceReport(
            session_date=run_label,
            session_summary=combined_summary,
            metrics=metrics,
            risk_events=risk_dicts,
            order_history=order_history,
            equity_curve=equity_curve,
            generated_at=time.time(),
        )
        logger.info(
            "backtest_report_generated",
            run_label=run_label,
            sessions=len(session_summaries),
            net_pnl=metrics.net_pnl,
            sharpe=_safe_float_log(metrics.sharpe_ratio),
        )
        return report

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Clear buffered risk events.

        Call between backtest runs or at session start for paper trading.
        Does NOT reset ``FillTracker`` or ``OrderManager``.
        """
        self._risk_events.clear()
        logger.info("performance_engine_reset")

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    def _risk_events_as_dicts(self) -> list[dict]:
        """Serialize buffered ``DrawdownBreakerEvent`` objects to dicts."""
        return [
            {
                "trigger": re.trigger.value,
                "realised_pnl": re.realised_pnl,
                "unrealised_pnl": re.unrealised_pnl,
                "threshold": re.threshold,
                "tripped_at": re.tripped_at,
                "message": re.message,
            }
            for re in self._risk_events
        ]

    @staticmethod
    def _build_order_summary(orders: list[ManagedOrder]) -> list[dict]:
        """
        Convert ``ManagedOrder`` objects to lightweight report dicts.

        Accesses only fields confirmed present on ``ManagedOrder``:
        ``order_id``, ``symbol``, ``strategy_id``, ``side``, ``intent``,
        ``status``, ``requested_qty``, ``filled_qty``, ``total_commission``,
        ``fills``, ``created_at``, ``updated_at``.

        ``avg_fill_price`` is computed locally from ``fills`` if not present
        as a pre-computed property, to avoid ``AttributeError`` on Phase 9
        ``ManagedOrder`` implementations that do not cache this value.
        """
        result = []
        for o in orders:
            # Compute avg_fill_price defensively from fill records
            avg_fill_price = getattr(o, "avg_fill_price", None)
            if avg_fill_price is None:
                fills = getattr(o, "fills", [])
                total_qty = sum(getattr(f, "qty", 0.0) for f in fills)
                total_notional = sum(
                    getattr(f, "price", 0.0) * getattr(f, "qty", 0.0)
                    for f in fills
                )
                avg_fill_price = (
                    total_notional / total_qty if total_qty > 0.0 else 0.0
                )

            result.append(
                {
                    "order_id": o.order_id,
                    "symbol": o.symbol,
                    "strategy_id": getattr(o, "strategy_id", None),
                    "side": o.side.value,
                    "intent": o.intent.value,
                    "status": o.status.value,
                    "requested_qty": o.requested_qty,
                    "filled_qty": round(o.filled_qty, 4),
                    "avg_fill_price": round(avg_fill_price, 4),
                    "total_commission": round(o.total_commission, 4),
                    "fill_count": len(getattr(o, "fills", [])),
                    "created_at": o.created_at,
                    "updated_at": o.updated_at,
                }
            )
        return result


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def _fmt_ratio(v: float) -> str:
    """Format a float ratio that may be NaN or inf."""
    if math.isnan(v):
        return "     N/A"
    if math.isinf(v):
        return "     inf"
    return f"{v:.4f}"


def _safe_float_log(v: float) -> Optional[float]:
    """Return ``None`` for inf/nan; used for structured log fields."""
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, 4)