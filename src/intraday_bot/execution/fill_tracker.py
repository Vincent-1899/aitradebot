"""
src/intraday_bot/execution/fill_tracker.py — Phase 9

Tracks fills, maintains open positions using FIFO lot matching,
computes realised P&L, mark-to-market unrealised P&L, and
provides a per-session summary.

Public API
──────────
  FillTracker.on_fill(fill: FillEvent) -> None
      Primary entry point. Called by PaperBroker on every fill.

  FillTracker.apply_fill(fill: FillEvent) -> None
      Alias for on_fill(). Added for test-layer compatibility.

  FillTracker.mark_to_market(symbol: str, price: float) -> None
      Update unrealised P&L for an open position at current market price.

  FillTracker.open_positions() -> dict[str, ExecutionPosition]
      Return a snapshot of all currently open positions.

  FillTracker.fills() -> list[FillEvent]
      Return the full fill history for this session.

  FillTracker.session_summary() -> dict
      Return aggregated session statistics:
        total_fills, session_net_pnl, session_commission,
        per_strategy (dict), open_positions (dict).

  FillTracker.reset() -> None
      Clear all session state. Called between sessions.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class FillEvent:
    """
    Represents a single execution fill.

    Attributes:
        fill_id:       Unique fill identifier.
        order_id:      Parent order identifier.
        symbol:        Ticker symbol.
        strategy_id:   Strategy that generated the parent order.
        side:          BUY or SELL (imported lazily to avoid circular import).
        intent:        ENTER, EXIT, SCALE_IN, SCALE_OUT, HEDGE.
        qty:           Filled quantity (always positive).
        fill_price:    Execution price.
        commission:    Broker commission for this fill.
        realised_pnl:  Realised P&L for EXIT fills (0.0 for ENTER).
        is_last_fill:  True if this fill completes the parent order.
        filled_at:     UTC Unix timestamp of fill.
    """
    fill_id: str
    order_id: str
    symbol: str
    strategy_id: str
    side: object        # Side enum — typed as object to avoid circular import
    intent: object      # TradeIntent enum
    qty: float
    fill_price: float
    commission: float
    realised_pnl: float
    is_last_fill: bool
    filled_at: float


@dataclass
class ExecutionPosition:
    """
    Tracks an open position with FIFO lot accounting.

    Attributes:
        symbol:     Ticker symbol.
        side:       Current position direction (BUY = long, SELL = short).
        qty:        Total open quantity.
        avg_entry:  Volume-weighted average entry price.
        open_lots:  Deque of (price, qty) tuples in FIFO order.
    """
    symbol: str
    side: object                            # Side enum
    qty: float
    avg_entry: float
    open_lots: Deque[Tuple[float, float]]   # (price, qty)
    unrealised_pnl: float = 0.0


# ---------------------------------------------------------------------------
# FillTracker
# ---------------------------------------------------------------------------


class FillTracker:
    """
    Maintains per-session fill history, open positions, and P&L accounting.

    Uses FIFO lot matching for realised P&L on exit fills.
    """

    def __init__(self) -> None:
        self._fills: List[FillEvent] = []
        self._positions: Dict[str, ExecutionPosition] = {}
        self._session_realised_pnl: float = 0.0
        self._session_commission: float = 0.0
        self._per_strategy_pnl: Dict[str, float] = defaultdict(float)
        self._per_strategy_fills: Dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Primary fill entry points
    # ------------------------------------------------------------------

    def on_fill(self, fill: FillEvent) -> None:
        """
        Process a fill event.

        Updates fill history, open positions, and session P&L.
        """
        self._fills.append(fill)
        self._session_commission += fill.commission
        self._per_strategy_fills[fill.strategy_id] += 1

        from intraday_bot.strategies.base_strategy import TradeIntent
        from intraday_bot.core.events import Side

        if fill.intent in (TradeIntent.ENTER, TradeIntent.SCALE_IN):
            self._open_position(fill, Side)
        elif fill.intent in (TradeIntent.EXIT, TradeIntent.SCALE_OUT):
            pnl = self._close_position(fill, Side)
            self._session_realised_pnl += pnl
            self._per_strategy_pnl[fill.strategy_id] += pnl

        logger.debug(
            "fill_tracker_fill_processed",
            fill_id=fill.fill_id,
            symbol=fill.symbol,
            intent=str(fill.intent),
            qty=fill.qty,
            price=fill.fill_price,
            session_pnl=self._session_realised_pnl,
        )

    def apply_fill(self, fill: FillEvent) -> None:
        """
        Alias for on_fill().

        Provided for test-layer compatibility. Functionally identical.
        """
        self.on_fill(fill)

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def _open_position(self, fill: FillEvent, Side) -> None:
        """Open or add to a position using FIFO lot tracking."""
        existing = self._positions.get(fill.symbol)

        if existing is None:
            self._positions[fill.symbol] = ExecutionPosition(
                symbol=fill.symbol,
                side=fill.side,
                qty=fill.qty,
                avg_entry=fill.fill_price,
                open_lots=deque([(fill.fill_price, fill.qty)]),
            )
        else:
            # Add to existing position — update average entry
            total_qty = existing.qty + fill.qty
            existing.avg_entry = (
                (existing.avg_entry * existing.qty + fill.fill_price * fill.qty)
                / total_qty
            )
            existing.qty = total_qty
            existing.open_lots.append((fill.fill_price, fill.qty))

    def _close_position(self, fill: FillEvent, Side) -> float:
        """
        Close or reduce a position using FIFO lot matching.

        Returns:
            Realised P&L for this fill (negative = loss).
        """
        existing = self._positions.get(fill.symbol)
        if existing is None:
            logger.warning(
                "fill_tracker_close_no_position",
                symbol=fill.symbol,
                fill_id=fill.fill_id,
            )
            return 0.0

        remaining_close_qty = fill.qty
        realised = 0.0

        while remaining_close_qty > 0 and existing.open_lots:
            lot_price, lot_qty = existing.open_lots[0]

            if lot_qty <= remaining_close_qty:
                # Consume this lot entirely
                existing.open_lots.popleft()
                consumed = lot_qty
            else:
                # Partial lot consumption
                consumed = remaining_close_qty
                existing.open_lots[0] = (lot_price, lot_qty - consumed)

            # Long position: profit = (exit - entry) × qty
            # Short position: profit = (entry - exit) × qty
            from intraday_bot.core.events import Side as SideEnum
            if existing.side == SideEnum.BUY:
                realised += (fill.fill_price - lot_price) * consumed
            else:
                realised += (lot_price - fill.fill_price) * consumed

            remaining_close_qty -= consumed

        # Update or remove position
        consumed_total = fill.qty - remaining_close_qty
        existing.qty -= consumed_total

        if existing.qty <= 1e-9:
            del self._positions[fill.symbol]
        else:
            # Recompute avg_entry from remaining lots
            if existing.open_lots:
                total = sum(p * q for p, q in existing.open_lots)
                qty_total = sum(q for _, q in existing.open_lots)
                existing.avg_entry = total / qty_total if qty_total > 0 else 0.0
            existing.unrealised_pnl = 0.0

        return realised

    # ------------------------------------------------------------------
    # Mark-to-market
    # ------------------------------------------------------------------

    def mark_to_market(self, symbol: str, price: float) -> None:
        """
        Update the unrealised P&L for an open position at the current price.

        Args:
            symbol: Ticker symbol to mark.
            price:  Current market price (typically bar close).
        """
        pos = self._positions.get(symbol)
        if pos is None:
            return

        from intraday_bot.core.events import Side as SideEnum
        if pos.side == SideEnum.BUY:
            pos.unrealised_pnl = (price - pos.avg_entry) * pos.qty
        else:
            pos.unrealised_pnl = (pos.avg_entry - price) * pos.qty

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def open_positions(self) -> Dict[str, ExecutionPosition]:
        """Return a shallow copy of the current open positions dict."""
        return dict(self._positions)

    def fills(self) -> List[FillEvent]:
        """Return the full fill history for this session."""
        return list(self._fills)

    def session_summary(self) -> dict:
        """
        Return aggregated session statistics.

        Returns:
            dict with keys:
                total_fills (int)
                session_net_pnl (float)     — realised P&L only
                session_commission (float)
                per_strategy (dict)         — {strategy_id: {pnl, fills}}
                open_positions (dict)       — {symbol: {qty, side, avg_entry, unrealised_pnl}}
        """
        per_strategy = {
            sid: {
                "pnl": round(self._per_strategy_pnl[sid], 6),
                "fills": self._per_strategy_fills[sid],
            }
            for sid in set(self._per_strategy_pnl) | set(self._per_strategy_fills)
        }

        open_pos = {
            sym: {
                "qty": pos.qty,
                "side": str(pos.side),
                "avg_entry": pos.avg_entry,
                "unrealised_pnl": pos.unrealised_pnl,
            }
            for sym, pos in self._positions.items()
        }

        return {
            "total_fills": len(self._fills),
            "session_net_pnl": round(self._session_realised_pnl, 6),
            "session_commission": round(self._session_commission, 6),
            "per_strategy": per_strategy,
            "open_positions": open_pos,
        }

    def reset(self) -> None:
        """Clear all session state. Must be called between sessions."""
        self._fills.clear()
        self._positions.clear()
        self._session_realised_pnl = 0.0
        self._session_commission = 0.0
        self._per_strategy_pnl.clear()
        self._per_strategy_fills.clear()
        logger.debug("fill_tracker_reset")