"""
RegimeStateStore — single source of truth for current market regime state.

Maintains the current ``RegimeLabel`` and associated metadata per
``(symbol, resolution)`` pair, plus an optional market-wide aggregate
regime (keyed ``"MARKET"``).

Design:
  - The store is the single writer-controlled state boundary between the
    ``RegimeClassifier`` (writer) and the strategy layer (reader).
  - Updates are atomic at the Python GIL level (dict assignment).  Since the
    system runs on a single event-loop thread, no locking is required.
  - Readers receive a snapshot copy of the ``RegimeSnapshot`` dataclass;
    they cannot mutate stored state.
  - History: the last ``history_maxlen`` regime transitions per
    ``(symbol, resolution)`` are stored as an ordered list of
    ``RegimeSnapshot`` objects.  This enables strategies to observe how
    many bars the current regime has persisted without querying the
    ``FeatureStore``.
  - Market-wide aggregate: after each per-symbol update, the store
    recomputes an aggregate regime across all tracked symbols using a simple
    majority-vote rule.  If no majority exists, ``RegimeLabel.UNKNOWN`` is
    used.  This aggregate is readable via ``get_market_regime()``.

Concurrency:
  All methods are synchronous.  They are safe to call from within the
  event-loop thread (handlers, strategies) but must not be called from
  a different thread.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import structlog

from intraday_bot.core.events import RegimeLabel, Resolution

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_HISTORY_MAXLEN: int = 50
_MARKET_SYMBOL: str = "MARKET"


# ---------------------------------------------------------------------------
# State snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeSnapshot:
    """
    Immutable snapshot of a regime classification result.

    Attributes:
        symbol:      Normalised ticker symbol, or ``"MARKET"`` for aggregate.
        resolution:  Bar resolution.
        regime:      Classified ``RegimeLabel``.
        confidence:  Classifier confidence ∈ [0, 1].
        updated_at:  UTC-aware timestamp of the last update.
        bar_count:   Number of completed bars since the regime was entered.
                     Incremented on each ``update()`` call while the label
                     remains unchanged.
    """

    symbol: str
    resolution: Resolution
    regime: RegimeLabel
    confidence: float
    updated_at: datetime
    bar_count: int = 0


# ---------------------------------------------------------------------------
# RegimeStateStore
# ---------------------------------------------------------------------------


class RegimeStateStore:
    """
    Thread-safe (single-loop) regime state store.

    Args:
        history_maxlen: Maximum number of past ``RegimeSnapshot`` objects
                        retained per ``(symbol, resolution)`` key.
                        Set to 0 to disable history.
    """

    def __init__(self, history_maxlen: int = _DEFAULT_HISTORY_MAXLEN) -> None:
        self._history_maxlen = max(history_maxlen, 0)
        # Current snapshot per (symbol, resolution)
        self._current: dict[tuple[str, Resolution], RegimeSnapshot] = {}
        # Transition history per (symbol, resolution)
        self._history: dict[
            tuple[str, Resolution], deque[RegimeSnapshot]
        ] = defaultdict(lambda: deque(maxlen=self._history_maxlen))
        # Market-wide aggregate snapshot per resolution
        self._market: dict[Resolution, RegimeSnapshot] = {}
        logger.info(
            "regime_state_store_created",
            history_maxlen=self._history_maxlen,
        )

    # ------------------------------------------------------------------
    # Write interface (called by RegimeClassifier only)
    # ------------------------------------------------------------------

    def update(
        self,
        symbol: str,
        resolution: Resolution,
        regime: RegimeLabel,
        confidence: float,
        updated_at: Optional[datetime] = None,
    ) -> None:
        """
        Update the regime state for ``(symbol, resolution)``.

        If the new regime label differs from the current one, the current
        snapshot is pushed to history and a new snapshot is created with
        ``bar_count=1``.  If the label is unchanged, only ``bar_count``
        and ``confidence`` are updated.

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            regime:     New ``RegimeLabel``.
            confidence: Classifier confidence ∈ [0, 1].
            updated_at: Timestamp of the update.  Defaults to ``datetime.now(UTC)``.
        """
        ts = updated_at or datetime.now(timezone.utc)
        key = (symbol, resolution)
        current = self._current.get(key)

        if current is not None and current.regime == regime:
            # Same regime — increment bar count, refresh confidence and timestamp
            new_snapshot = RegimeSnapshot(
                symbol=symbol,
                resolution=resolution,
                regime=regime,
                confidence=confidence,
                updated_at=ts,
                bar_count=current.bar_count + 1,
            )
        else:
            # Regime transition — push old snapshot to history
            if current is not None and self._history_maxlen > 0:
                self._history[key].append(current)
                logger.debug(
                    "regime_transition_recorded",
                    symbol=symbol,
                    resolution=resolution.value,
                    from_regime=current.regime.value,
                    bars_persisted=current.bar_count,
                )
            new_snapshot = RegimeSnapshot(
                symbol=symbol,
                resolution=resolution,
                regime=regime,
                confidence=confidence,
                updated_at=ts,
                bar_count=1,
            )

        self._current[key] = new_snapshot
        self._recompute_market_aggregate(resolution, ts)

    # ------------------------------------------------------------------
    # Read interface (called by strategies, risk manager, dashboard)
    # ------------------------------------------------------------------

    def get(
        self,
        symbol: str,
        resolution: Resolution,
    ) -> RegimeLabel:
        """
        Return the current ``RegimeLabel`` for ``(symbol, resolution)``.

        Returns ``RegimeLabel.UNKNOWN`` if no classification has been made yet.
        """
        key = (symbol, resolution)
        snapshot = self._current.get(key)
        return snapshot.regime if snapshot is not None else RegimeLabel.UNKNOWN

    def get_snapshot(
        self,
        symbol: str,
        resolution: Resolution,
    ) -> Optional[RegimeSnapshot]:
        """
        Return the full ``RegimeSnapshot`` for ``(symbol, resolution)``.

        Returns ``None`` if no classification has been made.
        """
        return self._current.get((symbol, resolution))

    def get_market_regime(self, resolution: Resolution) -> RegimeLabel:
        """
        Return the market-wide aggregate regime for *resolution*.

        Computed as the majority vote across all tracked symbols at
        *resolution*.  Returns ``RegimeLabel.UNKNOWN`` if no aggregate exists.
        """
        snapshot = self._market.get(resolution)
        return snapshot.regime if snapshot is not None else RegimeLabel.UNKNOWN

    def get_market_snapshot(self, resolution: Resolution) -> Optional[RegimeSnapshot]:
        """Return the full market-wide ``RegimeSnapshot`` for *resolution*."""
        return self._market.get(resolution)

    def bars_in_regime(self, symbol: str, resolution: Resolution) -> int:
        """
        Return the number of consecutive bars the current regime has persisted.

        Returns 0 if no classification has been made.
        """
        snapshot = self._current.get((symbol, resolution))
        return snapshot.bar_count if snapshot is not None else 0

    def history(
        self,
        symbol: str,
        resolution: Resolution,
    ) -> list[RegimeSnapshot]:
        """
        Return the transition history for ``(symbol, resolution)``,
        oldest transition first.

        Returns an empty list if no history exists.
        """
        key = (symbol, resolution)
        return list(self._history.get(key, deque()))

    def last_transition_at(
        self,
        symbol: str,
        resolution: Resolution,
    ) -> Optional[datetime]:
        """
        Return the ``updated_at`` timestamp of the most recent regime
        transition for ``(symbol, resolution)``, or ``None`` if only one
        regime has ever been seen.
        """
        hist = self._history.get((symbol, resolution))
        if not hist:
            return None
        return hist[-1].updated_at

    def all_symbols(self, resolution: Optional[Resolution] = None) -> list[str]:
        """
        Return all tracked symbols.

        Args:
            resolution: If provided, only return symbols tracked at this
                        resolution.  If ``None``, return all symbols.
        """
        if resolution is not None:
            return [sym for sym, res in self._current if res == resolution]
        return list({sym for sym, _ in self._current})

    def all_snapshots(
        self,
        resolution: Optional[Resolution] = None,
    ) -> list[RegimeSnapshot]:
        """
        Return all current ``RegimeSnapshot`` objects.

        Args:
            resolution: Filter by resolution if provided.
        """
        snapshots = list(self._current.values())
        if resolution is not None:
            snapshots = [s for s in snapshots if s.resolution == resolution]
        return snapshots

    # ------------------------------------------------------------------
    # Market-wide aggregate
    # ------------------------------------------------------------------

    def _recompute_market_aggregate(
        self, resolution: Resolution, ts: datetime
    ) -> None:
        """
        Recompute the market-wide majority-vote regime for *resolution*.

        Called after every ``update()``.  O(n_symbols) per call — acceptable
        for typical intraday universes (10–200 symbols).

        Majority vote: the regime with the most votes wins.  On a tie,
        the regime with the highest average confidence wins.  If still
        tied, ``RegimeLabel.UNKNOWN`` is used.
        """
        snapshots = [
            snap
            for (_, res), snap in self._current.items()
            if res == resolution and snap.regime != RegimeLabel.UNKNOWN
        ]

        if not snapshots:
            self._market[resolution] = RegimeSnapshot(
                symbol=_MARKET_SYMBOL,
                resolution=resolution,
                regime=RegimeLabel.UNKNOWN,
                confidence=0.0,
                updated_at=ts,
            )
            return

        # Tally votes and confidence per regime
        vote_counts: dict[RegimeLabel, int] = defaultdict(int)
        confidence_sums: dict[RegimeLabel, float] = defaultdict(float)
        for snap in snapshots:
            vote_counts[snap.regime] += 1
            confidence_sums[snap.regime] += snap.confidence

        max_votes = max(vote_counts.values())
        leaders = [r for r, v in vote_counts.items() if v == max_votes]

        if len(leaders) == 1:
            winner = leaders[0]
        else:
            # Break tie by highest average confidence
            winner = max(
                leaders,
                key=lambda r: confidence_sums[r] / vote_counts[r],
            )

        avg_confidence = confidence_sums[winner] / vote_counts[winner]

        existing = self._market.get(resolution)
        bar_count = (
            existing.bar_count + 1
            if (existing is not None and existing.regime == winner)
            else 1
        )

        self._market[resolution] = RegimeSnapshot(
            symbol=_MARKET_SYMBOL,
            resolution=resolution,
            regime=winner,
            confidence=avg_confidence,
            updated_at=ts,
            bar_count=bar_count,
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def clear_symbol(self, symbol: str) -> None:
        """Remove all state for *symbol* across all resolutions."""
        keys = [k for k in self._current if k[0] == symbol]
        for key in keys:
            del self._current[key]
            self._history.pop(key, None)
        logger.debug("regime_state_store_symbol_cleared", symbol=symbol)

    def clear_all(self) -> None:
        """Remove all state.  Called at end-of-session."""
        self._current.clear()
        self._history.clear()
        self._market.clear()
        logger.info("regime_state_store_cleared")

    def __repr__(self) -> str:
        return (
            f"RegimeStateStore("
            f"symbols={len(self.all_symbols())}, "
            f"history_maxlen={self._history_maxlen})"
        )