"""
PortfolioRiskManager — enforces per-symbol and portfolio-level exposure limits.

Tracked state
─────────────
- Open positions register: {symbol → PositionRecord}
- Per-symbol notional exposure
- Total portfolio notional exposure
- Per-group exposure (optional; symbol → group_id mapping injected at init)

Constraints enforced
────────────────────
1. Per-symbol max notional cap (``max_notional_per_symbol``).
2. Per-symbol max open position count (``max_positions_per_symbol``).
   Default is 1 (intraday best-practice: one position per symbol).
   SCALE intents may be allowed by setting this > 1.
3. Total portfolio notional cap (``max_total_notional``).
4. Max number of open symbols simultaneously (``max_open_symbols``).
5. Per-group notional cap (``max_notional_per_group``).
   Group membership is a simple ``{symbol: group_id}`` dict.
   Use groups for sector exposure control (e.g. "tech", "energy").

Position lifecycle
──────────────────
- ``check_enter(symbol, side, qty, entry_price)``
  → returns ``(allowed: bool, reason: str)``
- ``record_fill(symbol, side, qty, fill_price)``
  → called by execution layer after a confirmed fill
- ``record_close(symbol, qty, close_price)``
  → called by execution layer after a position is closed or reduced
- ``reset()``
  → clears all state (used between backtest runs or at session open)

TOCTOU note
───────────
The gap between ``check_enter`` approval and ``record_fill`` is inherent
in any pre-trade gate architecture where the order submission is async.
This implementation is designed for single-threaded execution loops
(Phase 9 intent) where check → submit → fill-callback happens
sequentially.  For multi-asset parallel strategies, pending-notional
tracking should be added in a future patch.

Thread safety
─────────────
All state mutations are protected by a ``threading.Lock``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import structlog

from intraday_bot.core.events import Side

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_MAX_NOTIONAL_PER_SYMBOL: float = 25_000.0
_DEFAULT_MAX_TOTAL_NOTIONAL: float = 100_000.0
_DEFAULT_MAX_POSITIONS_PER_SYMBOL: int = 1
_DEFAULT_MAX_OPEN_SYMBOLS: int = 10
_DEFAULT_MAX_NOTIONAL_PER_GROUP: float = 40_000.0


@dataclass
class PositionRecord:
    """
    Tracks a single open position.

    Attributes:
        symbol:     Normalised ticker.
        side:       ``Side.LONG`` or ``Side.SHORT``.
        qty:        Current open quantity (always >= 0).
        avg_price:  Volume-weighted average entry price.
    """
    symbol: str
    side: Side
    qty: float
    avg_price: float

    @property
    def notional(self) -> float:
        """Current notional value: qty × avg_price."""
        return self.qty * self.avg_price

    def add_fill(self, qty: float, fill_price: float) -> None:
        """
        Apply an additional fill (scale-in) to this position.

        Updates the VWAP average price.
        """
        if qty <= 0:
            return
        total_qty = self.qty + qty
        self.avg_price = (
            (self.qty * self.avg_price + qty * fill_price) / total_qty
        )
        self.qty = total_qty

    def reduce(self, qty: float) -> float:
        """
        Reduce position by *qty*.

        Returns the quantity actually removed (may be less than requested
        if the position is smaller than *qty*).
        """
        removed = min(qty, self.qty)
        self.qty = max(self.qty - removed, 0.0)
        return removed


class PortfolioRiskManager:
    """
    Portfolio-level exposure and concentration risk manager.

    Args:
        max_notional_per_symbol:   Max notional for any single symbol.
        max_total_notional:        Max combined portfolio notional.
        max_positions_per_symbol:  Max open fills per symbol.
                                   Typically 1 (intraday).  Set > 1 to
                                   allow scale-ins.
        max_open_symbols:          Max distinct symbols with open positions.
        symbol_groups:             Optional ``{symbol: group_id}`` mapping
                                   for group-level exposure control.
        max_notional_per_group:    Max combined notional per group.
    """

    def __init__(
        self,
        max_notional_per_symbol: float = _DEFAULT_MAX_NOTIONAL_PER_SYMBOL,
        max_total_notional: float = _DEFAULT_MAX_TOTAL_NOTIONAL,
        max_positions_per_symbol: int = _DEFAULT_MAX_POSITIONS_PER_SYMBOL,
        max_open_symbols: int = _DEFAULT_MAX_OPEN_SYMBOLS,
        symbol_groups: Optional[dict[str, str]] = None,
        max_notional_per_group: float = _DEFAULT_MAX_NOTIONAL_PER_GROUP,
    ) -> None:
        self._max_notional_per_symbol = max_notional_per_symbol
        self._max_total_notional = max_total_notional
        self._max_positions_per_symbol = max_positions_per_symbol
        self._max_open_symbols = max_open_symbols
        self._symbol_groups: dict[str, str] = symbol_groups or {}
        self._max_notional_per_group = max_notional_per_group
        # symbol → PositionRecord (only symbols with qty > 0 are kept meaningful)
        self._positions: dict[str, PositionRecord] = {}
        # fill_counts tracks how many scale-in fills are open per symbol
        self._fill_counts: dict[str, int] = {}
        self._lock = threading.Lock()
        logger.info(
            "portfolio_risk_manager_created",
            max_notional_per_symbol=max_notional_per_symbol,
            max_total_notional=max_total_notional,
            max_positions_per_symbol=max_positions_per_symbol,
            max_open_symbols=max_open_symbols,
        )

    # ------------------------------------------------------------------
    # Pre-trade check (called by PreTradeGate)
    # ------------------------------------------------------------------

    def check_enter(
        self,
        symbol: str,
        side: Side,
        qty: float,
        entry_price: float,
    ) -> tuple[bool, str]:
        """
        Check whether a new ENTER (or SCALE) order is within exposure limits.

        Args:
            symbol:      Normalised ticker.
            side:        ``Side.LONG`` or ``Side.SHORT``.
            qty:         Proposed quantity.
            entry_price: Estimated entry price.

        Returns:
            ``(allowed, reason)`` — ``reason`` is empty string if allowed.
        """
        proposed_notional = qty * entry_price

        with self._lock:
            pos = self._positions.get(symbol)
            fill_count = self._fill_counts.get(symbol, 0)

            # Existing position: enforce side consistency and fill count
            if pos is not None and pos.qty > 0:
                if pos.side != side:
                    return False, (
                        "opposite_side_position_open|"
                        f"open_side={pos.side.value}|proposed={side.value}"
                    )
                # fill_count reflects how many fills are open for this symbol
                if fill_count >= self._max_positions_per_symbol:
                    return False, (
                        f"max_positions_per_symbol_reached|"
                        f"open_fills={fill_count}|"
                        f"cap={self._max_positions_per_symbol}"
                    )

            # Per-symbol notional: include existing + proposed
            current_symbol_notional = pos.notional if pos is not None else 0.0
            if current_symbol_notional + proposed_notional > self._max_notional_per_symbol:
                return False, (
                    f"symbol_notional_cap_exceeded|"
                    f"current={current_symbol_notional:.2f}|"
                    f"proposed={proposed_notional:.2f}|"
                    f"cap={self._max_notional_per_symbol:.2f}"
                )

            # Total portfolio notional
            total_notional = sum(
                p.notional for p in self._positions.values() if p.qty > 0
            )
            if total_notional + proposed_notional > self._max_total_notional:
                return False, (
                    f"total_notional_cap_exceeded|"
                    f"current={total_notional:.2f}|"
                    f"proposed={proposed_notional:.2f}|"
                    f"cap={self._max_total_notional:.2f}"
                )

            # Max open symbols (only applies when opening a brand-new symbol)
            is_new_symbol = pos is None or pos.qty <= 0
            if is_new_symbol:
                open_symbols = sum(
                    1 for p in self._positions.values() if p.qty > 0
                )
                if open_symbols >= self._max_open_symbols:
                    return False, (
                        f"max_open_symbols_reached|"
                        f"open={open_symbols}|cap={self._max_open_symbols}"
                    )

            # Group exposure
            group_id = self._symbol_groups.get(symbol)
            if group_id is not None:
                group_notional = self._compute_group_notional_locked(group_id)
                if group_notional + proposed_notional > self._max_notional_per_group:
                    return False, (
                        f"group_notional_cap_exceeded|"
                        f"group={group_id}|"
                        f"current={group_notional:.2f}|"
                        f"proposed={proposed_notional:.2f}|"
                        f"cap={self._max_notional_per_group:.2f}"
                    )

        return True, ""

    # ------------------------------------------------------------------
    # State update interface (called by execution layer, Phase 9)
    # ------------------------------------------------------------------

    def record_fill(
        self,
        symbol: str,
        side: Side,
        qty: float,
        fill_price: float,
    ) -> None:
        """
        Record a confirmed fill.  Updates the open position register.

        Called by the execution layer after order confirmation.
        Increments the fill count for the symbol to enforce
        ``max_positions_per_symbol``.
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos is None or pos.qty <= 0:
                self._positions[symbol] = PositionRecord(
                    symbol=symbol,
                    side=side,
                    qty=qty,
                    avg_price=fill_price,
                )
                self._fill_counts[symbol] = 1
            else:
                pos.add_fill(qty, fill_price)
                self._fill_counts[symbol] = self._fill_counts.get(symbol, 0) + 1

        logger.info(
            "portfolio_fill_recorded",
            symbol=symbol,
            side=side.value,
            qty=qty,
            fill_price=fill_price,
        )

    def record_close(
        self,
        symbol: str,
        qty: float,
        close_price: float,
    ) -> float:
        """
        Record a partial or full position close.

        Args:
            symbol:      Ticker of the closed position.
            qty:         Quantity being closed (positive value).
            close_price: Fill price of the closing order.

        Returns:
            Approximate realised P&L for this close (based on avg_price).
            Positive = profit, negative = loss.
        """
        with self._lock:
            pos = self._positions.get(symbol)
            if pos is None or pos.qty <= 0:
                logger.warning(
                    "portfolio_close_no_open_position",
                    symbol=symbol,
                    qty=qty,
                )
                return 0.0

            avg_price_at_close = pos.avg_price
            direction = 1.0 if pos.side == Side.LONG else -1.0
            removed = pos.reduce(qty)

            # Reset fill count fully on a full close; partial close keeps count
            if pos.qty <= 0:
                self._fill_counts[symbol] = 0
            else:
                # Partial close: reduce fill count proportionally (floor to 1)
                self._fill_counts[symbol] = max(
                    self._fill_counts.get(symbol, 1) - 1, 1
                )

            realised_pnl = removed * direction * (close_price - avg_price_at_close)

        logger.info(
            "portfolio_close_recorded",
            symbol=symbol,
            qty_closed=removed,
            close_price=close_price,
            realised_pnl=round(realised_pnl, 4),
        )
        return realised_pnl

    # ------------------------------------------------------------------
    # Query interface
    # ------------------------------------------------------------------

    def get_position(self, symbol: str) -> Optional[PositionRecord]:
        """Return the current ``PositionRecord`` for *symbol*, or ``None``."""
        with self._lock:
            pos = self._positions.get(symbol)
            return pos if pos is not None and pos.qty > 0 else None

    def open_positions(self) -> dict[str, PositionRecord]:
        """Return a shallow copy of all open position records (qty > 0)."""
        with self._lock:
            return {
                sym: pos
                for sym, pos in self._positions.items()
                if pos.qty > 0
            }

    def total_notional(self) -> float:
        """Return the current total portfolio notional."""
        with self._lock:
            return sum(
                p.notional for p in self._positions.values() if p.qty > 0
            )

    def symbol_notional(self, symbol: str) -> float:
        """Return the current notional for *symbol*."""
        with self._lock:
            pos = self._positions.get(symbol)
            return pos.notional if pos is not None else 0.0

    def snapshot(self) -> dict:
        """Return a dict snapshot suitable for the Phase 10 reporting layer."""
        with self._lock:
            return {
                "total_notional": round(
                    sum(
                        p.notional
                        for p in self._positions.values()
                        if p.qty > 0
                    ),
                    2,
                ),
                "open_symbols": [
                    sym
                    for sym, p in self._positions.items()
                    if p.qty > 0
                ],
                "positions": {
                    sym: {
                        "side": p.side.value,
                        "qty": p.qty,
                        "avg_price": round(p.avg_price, 4),
                        "notional": round(p.notional, 2),
                        "fill_count": self._fill_counts.get(sym, 0),
                    }
                    for sym, p in self._positions.items()
                    if p.qty > 0
                },
            }

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all position and fill-count state. Used between backtest runs."""
        with self._lock:
            self._positions.clear()
            self._fill_counts.clear()
        logger.info("portfolio_risk_manager_reset")

    # ------------------------------------------------------------------
    # Internal helpers (must only be called while holding _lock)
    # ------------------------------------------------------------------

    def _compute_group_notional_locked(self, group_id: str) -> float:
        """
        Return total notional for all symbols in *group_id*.

        MUST be called while ``self._lock`` is held.
        """
        return sum(
            pos.notional
            for sym, pos in self._positions.items()
            if self._symbol_groups.get(sym) == group_id and pos.qty > 0
        )