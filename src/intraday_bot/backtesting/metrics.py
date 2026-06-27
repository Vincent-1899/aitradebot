"""
MetricsEngine — trading performance metric computation.

Input
─────
  fills:             list[FillEvent]   from FillTracker.fills()
  session_summaries: list[dict]        per-session DELTA dicts from runner
  initial_capital:   float

Per-strategy attribution
────────────────────────
Attribution is driven entirely from ``FillEvent`` objects, not from
``session_summary["per_strategy"]`` dicts.  This avoids double-counting
from cumulative summary values.  Each closing fill (REDUCE/EXIT) carries
``strategy_id``, ``symbol``, ``realised_pnl``, and ``commission`` — all
fields required for accurate per-strategy reporting.

JSON safety
───────────
``BacktestMetrics.to_dict()`` sanitises ``inf``/``nan`` via ``_safe_float()``.
All ratio fields pass through this filter before reaching ``json.dumps``.

Round-trip P&L
──────────────
Closing fills carry non-zero ``realised_pnl`` computed by ``FillTracker``.
Each such fill is one round trip.  For positions scaled out across multiple
partial reduces, each partial counts as one round trip with its partial P&L.
This over-counts round-trip count but P&L totals remain exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import structlog

from intraday_bot.execution.fill_tracker import FillEvent
from intraday_bot.strategies.base_strategy import TradeIntent

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# JSON-safe float helper
# ---------------------------------------------------------------------------


def _safe_float(v: float) -> Optional[float]:
    """
    Convert ``inf`` and ``nan`` to ``None`` for JSON serialisation safety.

    Returns:
        ``None`` if *v* is infinite or NaN; otherwise ``round(v, 4)``.
    """
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, 4)


# ---------------------------------------------------------------------------
# BacktestMetrics
# ---------------------------------------------------------------------------


@dataclass
class BacktestMetrics:
    """
    Aggregated performance metrics for a backtest or paper-trading session.

    Monetary values are in base currency.
    Percentage fields are in [0.0, 1.0] range (0.05 = 5%).
    Ratio fields (Sharpe, Sortino, Calmar, profit_factor) may be
    ``float("inf")`` or ``float("nan")`` when undefined.
    ``to_dict()`` converts these to ``None`` for JSON safety.
    """

    # P&L
    gross_pnl: float
    total_commission: float
    net_pnl: float
    return_pct: float

    # Trade stats
    total_round_trips: int
    total_fills: int
    win_count: int
    loss_count: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_trade_pnl: float
    largest_win: float
    largest_loss: float

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown
    max_drawdown: float
    max_drawdown_pct: float
    max_drawdown_duration: int

    # Session
    total_sessions: int
    profitable_sessions: int
    avg_session_net_pnl: float

    # Execution
    initial_capital: float
    final_equity: float
    avg_commission_per_trade: float

    # Attribution (keyed by strategy_id)
    per_strategy: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """
        Serialize to a plain dict safe for JSON export.

        ``float("inf")`` and ``float("nan")`` are converted to ``None``.
        """
        return {
            "gross_pnl": round(self.gross_pnl, 4),
            "total_commission": round(self.total_commission, 4),
            "net_pnl": round(self.net_pnl, 4),
            "return_pct": round(self.return_pct * 100, 4),
            "total_round_trips": self.total_round_trips,
            "total_fills": self.total_fills,
            "win_rate": round(self.win_rate * 100, 2),
            "avg_win": round(self.avg_win, 4),
            "avg_loss": round(self.avg_loss, 4),
            "profit_factor": _safe_float(self.profit_factor),
            "avg_trade_pnl": round(self.avg_trade_pnl, 4),
            "largest_win": round(self.largest_win, 4),
            "largest_loss": round(self.largest_loss, 4),
            "sharpe_ratio": _safe_float(self.sharpe_ratio),
            "sortino_ratio": _safe_float(self.sortino_ratio),
            "calmar_ratio": _safe_float(self.calmar_ratio),
            "max_drawdown": round(self.max_drawdown, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct * 100, 4),
            "max_drawdown_duration": self.max_drawdown_duration,
            "total_sessions": self.total_sessions,
            "profitable_sessions": self.profitable_sessions,
            "avg_session_net_pnl": round(self.avg_session_net_pnl, 4),
            "initial_capital": self.initial_capital,
            "final_equity": round(self.final_equity, 4),
            "avg_commission_per_trade": round(self.avg_commission_per_trade, 4),
            "per_strategy": self.per_strategy,
        }


# ---------------------------------------------------------------------------
# MetricsEngine
# ---------------------------------------------------------------------------


class MetricsEngine:
    """Stateless performance metrics computation engine."""

    @classmethod
    def compute(
        cls,
        fills: list[FillEvent],
        session_summaries: list[dict],
        initial_capital: float = 100_000.0,
        risk_free_rate_annual: float = 0.0,
        trading_days_per_year: int = 252,
    ) -> BacktestMetrics:
        """
        Compute all metrics from fill events and per-session delta summaries.

        Args:
            fills:                   All ``FillEvent`` objects for the run.
            session_summaries:       Per-session DELTA summary dicts.
                                     Each must have ``session_net_pnl``,
                                     ``session_realised_pnl``,
                                     ``session_commission``, ``total_fills``.
                                     (runner-produced delta dicts, not raw
                                     FillTracker cumulative snapshots.)
            initial_capital:         Starting equity.
            risk_free_rate_annual:   Annual risk-free rate for Sharpe/Sortino.
            trading_days_per_year:   Annualisation factor.

        Returns:
            ``BacktestMetrics``.
        """
        total_fills = len(fills)
        total_sessions = len(session_summaries)

        # Session-level P&L series (per-session deltas, not cumulative)
        session_net_pnls = [s.get("session_net_pnl", 0.0) for s in session_summaries]
        session_gross_pnls = [
            s.get("session_realised_pnl", 0.0) for s in session_summaries
        ]
        session_commissions = [
            s.get("session_commission", 0.0) for s in session_summaries
        ]

        gross_pnl = sum(session_gross_pnls)
        total_commission = sum(session_commissions)
        net_pnl = sum(session_net_pnls)
        return_pct = net_pnl / initial_capital if initial_capital > 0 else 0.0

        # Round-trip stats from closing fills
        round_trips = cls._extract_round_trips(fills)
        total_round_trips = len(round_trips)
        wins = [rt for rt in round_trips if rt > 0.0]
        losses = [rt for rt in round_trips if rt <= 0.0]
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = win_count / total_round_trips if total_round_trips > 0 else 0.0
        avg_win = sum(wins) / win_count if wins else 0.0
        avg_loss = sum(losses) / loss_count if losses else 0.0
        sum_wins = sum(wins)
        sum_losses = abs(sum(losses))

        if sum_losses > 0.0:
            profit_factor = sum_wins / sum_losses
        elif sum_wins > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        avg_trade_pnl = net_pnl / total_round_trips if total_round_trips > 0 else 0.0
        largest_win = max(wins) if wins else 0.0
        largest_loss = min(losses) if losses else 0.0

        # Drawdown on cumulative equity curve
        equity_curve = cls._build_equity_curve(session_net_pnls, initial_capital)
        max_dd, max_dd_pct, max_dd_dur = cls._compute_drawdown(equity_curve)

        # Risk-adjusted returns
        daily_rf = risk_free_rate_annual / trading_days_per_year
        daily_returns = [p / initial_capital for p in session_net_pnls]
        sharpe = cls._sharpe(daily_returns, daily_rf, trading_days_per_year)
        sortino = cls._sortino(daily_returns, daily_rf, trading_days_per_year)

        annualised_return = (
            (1.0 + return_pct) ** (trading_days_per_year / max(total_sessions, 1)) - 1.0
            if total_sessions > 0
            else 0.0
        )
        calmar = (
            annualised_return / max_dd_pct if max_dd_pct > 0.0 else float("nan")
        )

        # Session stats
        profitable_sessions = sum(1 for p in session_net_pnls if p > 0.0)
        avg_session_net = net_pnl / total_sessions if total_sessions > 0 else 0.0

        # Per-strategy attribution from FillEvents (not from summary dicts)
        per_strategy = cls._aggregate_per_strategy_from_fills(fills)

        avg_commission_per_trade = (
            total_commission / total_round_trips if total_round_trips > 0 else 0.0
        )

        return BacktestMetrics(
            gross_pnl=gross_pnl,
            total_commission=total_commission,
            net_pnl=net_pnl,
            return_pct=return_pct,
            total_round_trips=total_round_trips,
            total_fills=total_fills,
            win_count=win_count,
            loss_count=loss_count,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            avg_trade_pnl=avg_trade_pnl,
            largest_win=largest_win,
            largest_loss=largest_loss,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_drawdown=max_dd,
            max_drawdown_pct=max_dd_pct,
            max_drawdown_duration=max_dd_dur,
            total_sessions=total_sessions,
            profitable_sessions=profitable_sessions,
            avg_session_net_pnl=avg_session_net,
            initial_capital=initial_capital,
            final_equity=initial_capital + net_pnl,
            avg_commission_per_trade=avg_commission_per_trade,
            per_strategy=per_strategy,
        )

    # ------------------------------------------------------------------
    # Round-trip extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_round_trips(fills: list[FillEvent]) -> list[float]:
        """
        Extract per-round-trip realised P&L from closing fills.

        Only fills with ``intent`` in ``{REDUCE, EXIT}`` carry non-zero
        ``realised_pnl``.  Opening fills (ENTER/SCALE) are excluded.
        """
        closing_intents = {TradeIntent.REDUCE, TradeIntent.EXIT}
        return [
            fe.realised_pnl
            for fe in fills
            if fe.intent in closing_intents and fe.realised_pnl != 0.0
        ]

    # ------------------------------------------------------------------
    # Per-strategy attribution from FillEvents
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_per_strategy_from_fills(
        fills: list[FillEvent],
    ) -> dict[str, dict]:
        """
        Aggregate per-strategy metrics from ``FillEvent`` objects.

        Driven entirely from fills — not from session_summary per_strategy
        dicts — to avoid cumulative double-counting across sessions.
        """
        agg: dict[str, dict] = {}
        closing_intents = {TradeIntent.REDUCE, TradeIntent.EXIT}

        for fe in fills:
            sid = fe.strategy_id or "unknown"
            if sid not in agg:
                agg[sid] = {
                    "strategy_id": sid,
                    "fill_count": 0,
                    "gross_realised_pnl": 0.0,
                    "total_commission": 0.0,
                    "net_pnl": 0.0,
                    "symbols_traded": set(),
                }
            b = agg[sid]
            b["fill_count"] += 1
            b["symbols_traded"].add(fe.symbol)
            b["total_commission"] += fe.commission
            if fe.intent in closing_intents:
                b["gross_realised_pnl"] += fe.realised_pnl
                b["net_pnl"] += fe.realised_pnl - fe.commission

        return {
            sid: {
                "strategy_id": sid,
                "fill_count": d["fill_count"],
                "gross_realised_pnl": round(d["gross_realised_pnl"], 4),
                "total_commission": round(d["total_commission"], 4),
                "net_pnl": round(d["net_pnl"], 4),
                "symbols_traded": sorted(d["symbols_traded"]),
            }
            for sid, d in sorted(agg.items())
        }

    # ------------------------------------------------------------------
    # Equity curve and drawdown
    # ------------------------------------------------------------------

    @staticmethod
    def _build_equity_curve(
        session_pnls: list[float],
        initial_capital: float,
    ) -> list[float]:
        """Build cumulative equity curve from per-session net P&L deltas."""
        curve = [initial_capital]
        running = initial_capital
        for pnl in session_pnls:
            running += pnl
            curve.append(running)
        return curve

    @staticmethod
    def _compute_drawdown(
        equity_curve: list[float],
    ) -> tuple[float, float, int]:
        """
        Compute maximum drawdown from a cumulative equity curve.

        Returns:
            ``(max_drawdown, max_drawdown_pct, max_duration_sessions)``
        """
        if len(equity_curve) < 2:
            return 0.0, 0.0, 0

        max_dd = 0.0
        max_dd_pct = 0.0
        max_dur = 0
        peak = equity_curve[0]
        peak_idx = 0

        for i, equity in enumerate(equity_curve):
            if equity > peak:
                peak = equity
                peak_idx = i
            dd = peak - equity
            dd_pct = dd / peak if peak > 0.0 else 0.0
            dur = i - peak_idx
            if dd > max_dd:
                max_dd = dd
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
            if dur > max_dur:
                max_dur = dur

        return max_dd, max_dd_pct, max_dur

    # ------------------------------------------------------------------
    # Risk-adjusted metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _sharpe(
        daily_returns: list[float],
        daily_rf: float,
        annualisation: int,
    ) -> float:
        """Annualised Sharpe ratio. Returns NaN for fewer than 2 data points."""
        if len(daily_returns) < 2:
            return float("nan")
        excess = [r - daily_rf for r in daily_returns]
        mean = sum(excess) / len(excess)
        variance = sum((r - mean) ** 2 for r in excess) / (len(excess) - 1)
        std = math.sqrt(variance)
        if std == 0.0:
            return float("nan")
        return (mean / std) * math.sqrt(annualisation)

    @staticmethod
    def _sortino(
        daily_returns: list[float],
        daily_rf: float,
        annualisation: int,
    ) -> float:
        """Annualised Sortino ratio (downside deviation denominator)."""
        if len(daily_returns) < 2:
            return float("nan")
        excess = [r - daily_rf for r in daily_returns]
        mean = sum(excess) / len(excess)
        downside = [r for r in excess if r < 0.0]
        if not downside:
            return float("inf")
        # Use full-sample denominator (not downside-only N) per Sortino convention
        down_var = sum(r ** 2 for r in downside) / len(excess)
        down_std = math.sqrt(down_var)
        if down_std == 0.0:
            return float("nan")
        return (mean / down_std) * math.sqrt(annualisation)