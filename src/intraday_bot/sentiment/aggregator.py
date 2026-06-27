"""
SentimentAggregator — rolling time-decayed sentiment state per symbol.

Maintains a continuously updated sentiment score per symbol by aggregating
individual ``SentimentScore`` objects from the ``SentimentScorer``.

Aggregation model
─────────────────
Each new score is incorporated into a weighted rolling average where older
scores decay exponentially:

    S(t) = α_eff × score_new + (1 - α_eff) × S(t - Δt)

The effective alpha for an observation arriving Δt seconds after the
previous one is:

    α_eff(Δt) = 1 - exp(-Δt / half_life × ln(2))

A score arriving immediately (Δt ≈ 0) has near-zero impact.  A score
arriving after one half-life contributes ~50%.  A score arriving after
many half-lives resets the state to the new value.

The new score's contribution is further scaled by its confidence, so
low-confidence scores have reduced impact on the aggregate.

State per symbol
────────────────
- ``aggregate_score``   — current decayed aggregate ∈ [-1, 1]
- ``aggregate_conf``    — exponentially decayed confidence aggregate
- ``last_updated``      — Unix timestamp of last update
- ``observation_count`` — total number of scores incorporated
- ``seen_event_ids``    — bounded deque of recently seen IDs (max 500)

Public interface (consumed by EnsembleScorer, Phase 6)
───────────────────────────────────────────────────────
    get_score(symbol, max_age_seconds) -> tuple[float, float, bool]
        Returns (aggregate_score, aggregate_conf, reliable) where
        ``reliable`` is True when:
          - observation_count >= min_observations
          - last_updated is within max_age_seconds of now

Thread safety
─────────────
``ingest()`` may be called from a ``ThreadPoolExecutor`` worker thread
(FinBERT inference callback path).  Per-symbol state is protected by a
per-symbol ``threading.Lock``.  The global ``_states`` dict is protected
by ``_global_lock``.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Topic
from intraday_bot.sentiment.scorer import SentimentScore

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_HALF_LIFE_SECONDS: float = 1800.0
_DEFAULT_MIN_CONFIDENCE: float = 0.3
_MAX_SEEN_IDS: int = 500
_DEFAULT_MIN_OBSERVATIONS: int = 1


# ---------------------------------------------------------------------------
# SentimentUpdateEvent
# ---------------------------------------------------------------------------


class SentimentUpdateEvent:
    """
    Published on ``Topic.SENTIMENT_UPDATE`` after each aggregate update.

    Attributes:
        symbol:            Normalised ticker symbol.
        aggregate_score:   Current decayed aggregate sentiment ∈ [-1, 1].
        aggregate_conf:    Confidence-weighted aggregate confidence ∈ [0, 1].
        observation_count: Total number of scores incorporated so far.
        updated_at:        UTC-aware timestamp of this update.
        last_headline:     Headline of the most recently scored item.
    """
    __slots__ = (
        "symbol",
        "aggregate_score",
        "aggregate_conf",
        "observation_count",
        "updated_at",
        "last_headline",
    )

    def __init__(
        self,
        symbol: str,
        aggregate_score: float,
        aggregate_conf: float,
        observation_count: int,
        updated_at: datetime,
        last_headline: str = "",
    ) -> None:
        self.symbol = symbol
        self.aggregate_score = aggregate_score
        self.aggregate_conf = aggregate_conf
        self.observation_count = observation_count
        self.updated_at = updated_at
        self.last_headline = last_headline


# ---------------------------------------------------------------------------
# Per-symbol state — plain class (not @dataclass) to avoid Lock __eq__ issues
# ---------------------------------------------------------------------------


class _SymbolSentimentState:
    """
    Mutable rolling sentiment state for one symbol.

    Implemented as a plain class to prevent auto-generated ``__eq__`` from
    comparing ``threading.Lock`` instances by identity, which would cause
    all equality assertions to fail in unit tests.
    """

    __slots__ = (
        "aggregate_score",
        "aggregate_conf",
        "last_updated",
        "observation_count",
        "last_headline",
        "seen_event_ids",
        "lock",
    )

    def __init__(self) -> None:
        self.aggregate_score: float = 0.0
        self.aggregate_conf: float = 0.0
        self.last_updated: float = 0.0
        self.observation_count: int = 0
        self.last_headline: str = ""
        self.seen_event_ids: deque[str] = deque(maxlen=_MAX_SEEN_IDS)
        self.lock: threading.Lock = threading.Lock()

    def is_seen(self, event_id: str) -> bool:
        return event_id in self.seen_event_ids

    def mark_seen(self, event_id: str) -> None:
        self.seen_event_ids.append(event_id)


# ---------------------------------------------------------------------------
# SentimentAggregator
# ---------------------------------------------------------------------------


class SentimentAggregator:
    """
    Rolling time-decayed sentiment aggregator.

    Receives ``SentimentScore`` objects via the ``ingest()`` callback
    (registered with ``SentimentScorer.on_scored``) and maintains per-symbol
    decayed aggregate state.

    Publishes ``SentimentUpdateEvent`` on ``Topic.SENTIMENT_UPDATE`` after
    each successful update.

    Args:
        event_bus:           Shared ``EventBus``.
        half_life_seconds:   Exponential decay half-life in seconds.
        min_confidence:      Minimum ``SentimentScore.confidence`` to accept.
        min_observations:    Minimum accepted scores before the aggregate is
                             considered reliable (affects ``get_score``
                             ``reliable`` flag).
    """

    def __init__(
        self,
        event_bus: EventBus,
        half_life_seconds: float = _DEFAULT_HALF_LIFE_SECONDS,
        min_confidence: float = _DEFAULT_MIN_CONFIDENCE,
        min_observations: int = _DEFAULT_MIN_OBSERVATIONS,
    ) -> None:
        if half_life_seconds <= 0:
            raise ValueError(
                f"half_life_seconds must be positive; got {half_life_seconds}."
            )
        self._bus = event_bus
        self._half_life = half_life_seconds
        self._min_confidence = min_confidence
        self._min_observations = min_observations
        self._states: dict[str, _SymbolSentimentState] = {}
        self._global_lock = threading.Lock()
        logger.info(
            "sentiment_aggregator_created",
            half_life_seconds=half_life_seconds,
            min_confidence=min_confidence,
            min_observations=min_observations,
        )

    # ------------------------------------------------------------------
    # Primary ingestion interface
    # ------------------------------------------------------------------

    def ingest(self, scored: SentimentScore) -> None:
        """
        Incorporate a ``SentimentScore`` into the per-symbol aggregates.

        Called from ``SentimentScorer`` via the registered ``on_scored``
        callback.  May be called from a worker thread (FinBERT path).

        Skips scores below ``min_confidence`` and duplicate event IDs.
        Updates the aggregate for every ticker in ``scored.tickers``.
        """
        if scored.confidence < self._min_confidence:
            logger.debug(
                "sentiment_score_below_min_confidence",
                event_id=scored.event_id,
                confidence=scored.confidence,
                min_required=self._min_confidence,
            )
            return

        for ticker in scored.tickers:
            self._update_symbol(ticker, scored)

    def _update_symbol(self, symbol: str, scored: SentimentScore) -> None:
        """Update aggregate state for *symbol* with *scored*."""
        state = self._get_or_create(symbol)

        with state.lock:
            if state.is_seen(scored.event_id):
                return
            state.mark_seen(scored.event_id)

            now = scored.scored_at
            dt = now - state.last_updated if state.last_updated > 0.0 else 0.0

            # Continuous-time exponential decay effective alpha.
            # For the first observation (dt == 0), alpha_eff = 1.0 so the
            # new score fully initialises the aggregate.
            if dt > 0.0:
                alpha_eff = 1.0 - math.exp(
                    -dt / self._half_life * math.log(2.0)
                )
            else:
                alpha_eff = 1.0

            # Scale contribution by confidence so low-confidence scores
            # move the aggregate less than high-confidence ones.
            effective_score = scored.score * scored.confidence
            effective_conf = scored.confidence

            if state.observation_count == 0:
                # First observation — initialise directly.
                state.aggregate_score = effective_score
                state.aggregate_conf = effective_conf
            else:
                state.aggregate_score = (
                    alpha_eff * effective_score
                    + (1.0 - alpha_eff) * state.aggregate_score
                )
                state.aggregate_conf = (
                    alpha_eff * effective_conf
                    + (1.0 - alpha_eff) * state.aggregate_conf
                )

            # Clamp to valid range
            state.aggregate_score = max(-1.0, min(1.0, state.aggregate_score))
            state.aggregate_conf = max(0.0, min(1.0, state.aggregate_conf))

            state.last_updated = now
            state.observation_count += 1
            state.last_headline = scored.headline

            # Snapshot for event publication (taken inside lock)
            agg_score = state.aggregate_score
            agg_conf = state.aggregate_conf
            obs_count = state.observation_count
            headline = state.last_headline

        # Publish outside the lock
        self._publish_update(symbol, agg_score, agg_conf, obs_count, headline)

    def _publish_update(
        self,
        symbol: str,
        agg_score: float,
        agg_conf: float,
        obs_count: int,
        headline: str,
    ) -> None:
        """Publish ``SentimentUpdateEvent`` on ``Topic.SENTIMENT_UPDATE``."""
        event = SentimentUpdateEvent(
            symbol=symbol,
            aggregate_score=round(agg_score, 4),
            aggregate_conf=round(agg_conf, 4),
            observation_count=obs_count,
            updated_at=datetime.now(tz=timezone.utc),
            last_headline=headline,
        )
        try:
            self._bus.publish(Topic.SENTIMENT_UPDATE, event)
        except Exception:
            logger.exception(
                "sentiment_aggregator_publish_failed",
                symbol=symbol,
            )

    # ------------------------------------------------------------------
    # Public read interface — consumed by EnsembleScorer (Phase 6)
    # ------------------------------------------------------------------

    def get_score(
        self,
        symbol: str,
        max_age_seconds: float = 3600.0,
    ) -> tuple[float, float, bool]:
        """
        Return the current decayed aggregate sentiment for *symbol*.

        Args:
            symbol:          Normalised ticker symbol.
            max_age_seconds: Maximum acceptable age of the last update.
                             If the last update is older than this, ``reliable``
                             is ``False``.

        Returns:
            ``(aggregate_score, aggregate_conf, reliable)`` where:
              - ``aggregate_score`` ∈ [-1, 1] — decayed sentiment.
              - ``aggregate_conf``  ∈ [0, 1] — decayed confidence.
              - ``reliable`` — ``True`` when ``observation_count >=
                min_observations`` AND the last update is within
                ``max_age_seconds``.

            Returns ``(0.0, 0.0, False)`` if the symbol has no state yet.
        """
        state = self._get_state(symbol)

        if state is None:
            return 0.0, 0.0, False

        with state.lock:
            agg_score = state.aggregate_score
            agg_conf = state.aggregate_conf
            obs_count = state.observation_count
            last_updated = state.last_updated

        now = time.time()
        age = now - last_updated if last_updated > 0.0 else float("inf")

        reliable = (
            obs_count >= self._min_observations
            and age <= max_age_seconds
        )

        return float(agg_score), float(agg_conf), reliable

    # ------------------------------------------------------------------
    # Maintenance interface
    # ------------------------------------------------------------------

    def decay_all(self) -> None:
        """
        Apply time decay to all symbol states without a new observation.

        Call this periodically (e.g. every minute) to ensure stale sentiment
        scores drift toward zero rather than remaining at their last value.

        This does NOT publish ``SentimentUpdateEvent`` — it is a background
        maintenance operation.
        """
        now = time.time()

        with self._global_lock:
            symbols = list(self._states.keys())

        for symbol in symbols:
            state = self._get_state(symbol)
            if state is None:
                continue

            with state.lock:
                if state.last_updated <= 0.0:
                    continue

                dt = now - state.last_updated
                if dt <= 0.0:
                    continue

                decay = math.exp(-dt / self._half_life * math.log(2.0))
                state.aggregate_score *= decay
                state.aggregate_conf *= decay
                state.aggregate_score = max(-1.0, min(1.0, state.aggregate_score))
                state.aggregate_conf = max(0.0, min(1.0, state.aggregate_conf))

    def reset_symbol(self, symbol: str) -> None:
        """
        Reset the aggregate state for *symbol* to zero.

        Used at session start (end-of-day cleanup) or during backtesting
        between runs.
        """
        state = self._get_state(symbol)
        if state is None:
            return

        with state.lock:
            state.aggregate_score = 0.0
            state.aggregate_conf = 0.0
            state.last_updated = 0.0
            state.observation_count = 0
            state.last_headline = ""
            state.seen_event_ids.clear()

        logger.info("sentiment_aggregator_symbol_reset", symbol=symbol)

    def reset_all(self) -> None:
        """
        Reset all symbol states. Used between backtest runs.
        """
        with self._global_lock:
            symbols = list(self._states.keys())

        for symbol in symbols:
            self.reset_symbol(symbol)

        logger.info("sentiment_aggregator_all_reset", symbol_count=len(symbols))

    def get_aggregate_state(self, symbol: str) -> Optional[dict]:
        """
        Return a snapshot of the full aggregate state for *symbol*.

        Returns ``None`` if the symbol has no state.  Useful for reporting
        and the performance dashboard (Phase 10).

        Returns:
            Dict with keys: ``symbol``, ``aggregate_score``,
            ``aggregate_conf``, ``last_updated``, ``observation_count``,
            ``last_headline``.
        """
        state = self._get_state(symbol)
        if state is None:
            return None

        with state.lock:
            return {
                "symbol": symbol,
                "aggregate_score": round(state.aggregate_score, 4),
                "aggregate_conf": round(state.aggregate_conf, 4),
                "last_updated": state.last_updated,
                "observation_count": state.observation_count,
                "last_headline": state.last_headline,
            }

    def all_symbols(self) -> list[str]:
        """Return all symbols that have an active state."""
        with self._global_lock:
            return list(self._states.keys())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create(self, symbol: str) -> _SymbolSentimentState:
        """Return existing state or create a new one for *symbol*."""
        with self._global_lock:
            if symbol not in self._states:
                self._states[symbol] = _SymbolSentimentState()
                logger.debug(
                    "sentiment_aggregator_symbol_created",
                    symbol=symbol,
                )
            return self._states[symbol]

    def _get_state(self, symbol: str) -> Optional[_SymbolSentimentState]:
        """Return existing state for *symbol*, or ``None`` if absent."""
        with self._global_lock:
            return self._states.get(symbol)