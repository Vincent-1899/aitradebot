"""
EnsembleScorer — combines multiple model outputs into a final signal.

Subscribes to ``Topic.FEATURE_READY`` on the ``EventBus``. On each event:
  1. Fetches the feature window from the ``FeatureStore``.
  2. Reads current regime from ``RegimeStateStore``.
  3. Reads current sentiment from ``SentimentAggregator`` (optional).
  4. Queries active models from ``ModelRegistry`` for this regime.
  5. Runs inference on each model.
  6. Combines per-class probabilities using regime-conditional weights
     and an optional sentiment adjustment.
  7. Publishes a ``SignalEvent`` on ``Topic.SIGNAL``.

Ensemble combination
────────────────────
Each model contributes a per-class probability dict. The ensemble
computes a weighted average:

    P_ensemble(class) = Σ_i (w_i × P_i(class)) / Σ_i w_i

Sentiment adjustment (optional):
  If a reliable sentiment score ``s ∈ [-1, 1]`` is available:
    P(long)  *= (1 + alpha × s)
    P(short) *= (1 - alpha × s)
  Then re-normalised.

Minimum confidence guard:
  Ensemble confidence below ``min_confidence`` overrides direction to FLAT.

Session guard:
  ``set_session_active(True/False)`` must be called by ``SessionGuard``
  at market open/close. Direct ``score()`` calls (backtest) bypass the
  session gate entirely — session state is NOT checked in ``score()``.
"""

from __future__ import annotations

import time
from threading import Lock
from typing import Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    FeatureReadyEvent,
    RegimeLabel,
    Resolution,
    Topic,
)
from intraday_bot.features.feature_store import FeatureStore
from intraday_bot.regime.state_store import RegimeStateStore
from intraday_bot.sentiment.aggregator import SentimentAggregator
from intraday_bot.signals.base_model import (
    ModelBackend,
    SignalDirection,
    SignalEvent,
    SignalScore,
    _direction_to_proba,
    proba_to_direction,
)
from intraday_bot.signals.model_registry import ModelRegistry

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_FLAT_THRESHOLD: float = 0.42
_DEFAULT_SENTIMENT_ALPHA: float = 0.15
_DEFAULT_SENTIMENT_MAX_AGE: float = 900.0
_DEFAULT_WARMUP_BARS: int = 30


class EnsembleScorer:
    """
    Multi-model ensemble signal scorer.

    Subscribes to ``Topic.FEATURE_READY`` and publishes ``SignalEvent``
    on ``Topic.SIGNAL`` after combining all active model scores.

    Args:
        event_bus:          Shared ``EventBus``.
        feature_store:      Shared ``FeatureStore`` (Phase 3).
        regime_store:       Shared ``RegimeStateStore`` (Phase 4).
        model_registry:     Shared ``ModelRegistry``.
        aggregator:         Optional ``SentimentAggregator`` (Phase 5).
                            If ``None``, sentiment adjustment is disabled.
        resolutions:        Bar resolutions to score on. ``None`` = all.
        warmup_bars:        Minimum bars before any signal is emitted.
        flat_threshold:     Minimum ensemble probability for directional signal.
        sentiment_alpha:    Maximum fractional shift from sentiment (default 0.15).
        sentiment_max_age:  Max age of sentiment data in seconds.
        min_confidence:     Ensemble confidence below this → override to FLAT.
    """

    def __init__(
        self,
        event_bus: EventBus,
        feature_store: FeatureStore,
        regime_store: RegimeStateStore,
        model_registry: ModelRegistry,
        aggregator: Optional[SentimentAggregator] = None,
        resolutions: Optional[list[Resolution]] = None,
        warmup_bars: int = _DEFAULT_WARMUP_BARS,
        flat_threshold: float = _DEFAULT_FLAT_THRESHOLD,
        sentiment_alpha: float = _DEFAULT_SENTIMENT_ALPHA,
        sentiment_max_age: float = _DEFAULT_SENTIMENT_MAX_AGE,
        min_confidence: float = 0.45,
    ) -> None:
        self._bus = event_bus
        self._store = feature_store
        self._regime_store = regime_store
        self._registry = model_registry
        self._aggregator = aggregator
        self._resolutions: frozenset[Resolution] = frozenset(
            resolutions or list(Resolution)
        )
        self._warmup_bars = warmup_bars
        self._flat_threshold = flat_threshold
        self._sentiment_alpha = sentiment_alpha
        self._sentiment_max_age = sentiment_max_age
        self._min_confidence = min_confidence

        self._session_active: bool = False
        self._session_lock = Lock()

        logger.info(
            "ensemble_scorer_created",
            resolutions=[r.value for r in self._resolutions],
            flat_threshold=flat_threshold,
            sentiment_alpha=sentiment_alpha,
            min_confidence=min_confidence,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def register(self) -> None:
        """Subscribe to ``Topic.FEATURE_READY`` on the ``EventBus``."""
        self._bus.subscribe(Topic.FEATURE_READY, self._handle_feature_ready)
        logger.info("ensemble_scorer_registered")

    def unregister(self) -> None:
        """Unsubscribe from the ``EventBus``."""
        self._bus.unsubscribe(Topic.FEATURE_READY, self._handle_feature_ready)
        logger.info("ensemble_scorer_unregistered")

    def set_session_active(self, active: bool) -> None:
        """
        Enable or disable signal emission via the event bus.

        Called by ``SessionGuard`` (Phase 8) at market open and close.
        Has no effect on direct ``score()`` calls used in backtesting.
        """
        with self._session_lock:
            self._session_active = active
        logger.info("ensemble_scorer_session_active", active=active)

    # ------------------------------------------------------------------
    # EventBus handler
    # ------------------------------------------------------------------

    def _handle_feature_ready(self, event: FeatureReadyEvent) -> None:
        """
        Synchronous bus handler for ``Topic.FEATURE_READY``.

        Checks session gate first, then runs the full ensemble pipeline.
        All exceptions are caught to prevent propagation to the bus loop.
        """
        with self._session_lock:
            if not self._session_active:
                return

        if event.resolution not in self._resolutions:
            return

        try:
            signal = self.score(
                event.symbol,
                event.resolution,
                bar_close=event.bar_close,
            )
            if signal is not None:
                self._bus.publish(Topic.SIGNAL, signal)
        except Exception:
            logger.exception(
                "ensemble_scorer_handle_error",
                symbol=event.symbol,
                resolution=event.resolution.value,
            )

    # ------------------------------------------------------------------
    # Public scoring interface — bus-independent, usable in backtesting
    # ------------------------------------------------------------------

    def score(
        self,
        symbol: str,
        resolution: Resolution,
        bar_close: object = None,
    ) -> Optional[SignalEvent]:
        """
        Produce an ensemble ``SignalEvent`` for ``(symbol, resolution)``.

        Callable directly in backtesting replay loops without the event bus.
        Does NOT check ``_session_active`` — session management is the
        caller's responsibility in backtesting contexts.

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            bar_close:  UTC-aware datetime of the triggering bar.

        Returns:
            ``SignalEvent``, or ``None`` if warm-up is incomplete, the
            registry has no active models, or the ensemble produces no
            directional conviction after the confidence guard.
        """
        # Resolve active models first — needed for max_window and early exit
        active_models = self._registry.get_active_models()
        if not active_models:
            return None

        # Warm-up guard
        if not self._store.warmup_ready(symbol, resolution, self._warmup_bars):
            return None

        # Fetch window large enough for the widest model
        max_window = max(m.metadata.window_size for m in active_models)
        df = self._store.get(symbol, resolution, n=max_window)
        if df.empty:
            return None

        # Resolve regime
        regime_label: RegimeLabel = self._regime_store.get(symbol, resolution)
        regime_str: Optional[str] = (
            regime_label.value
            if regime_label not in (RegimeLabel.UNKNOWN, None)
            else None
        )

        # Resolve sentiment
        sentiment_score: Optional[float] = None
        if self._aggregator is not None:
            s, _, reliable = self._aggregator.get_score(
                symbol, max_age_seconds=self._sentiment_max_age
            )
            if reliable:
                sentiment_score = float(s)

        # Filter models by regime; fall back to all active if none match
        regime_models = self._registry.get_active_models(regime=regime_str)
        if not regime_models:
            regime_models = active_models

        # Accumulate weighted per-class probabilities
        weighted_proba: dict[str, float] = {"long": 0.0, "short": 0.0, "flat": 0.0}
        total_weight: float = 0.0
        member_scores: list[SignalScore] = []

        for model in regime_models:
            # Trim to this model's required window depth
            w = model.metadata.window_size
            model_df = df.iloc[-w:] if len(df) >= w else df

            score = model.predict(model_df)
            member_scores.append(score)

            w_regime = self._registry.get_regime_weight(model.model_id, regime_str)
            if w_regime <= 0.0:
                continue

            # Expand to probability dict (uses module-level import — no hot path re-import)
            if score.raw_scores:
                proba = score.raw_scores
            else:
                proba = _direction_to_proba(score.direction, score.confidence)

            for cls in weighted_proba:
                weighted_proba[cls] += w_regime * proba.get(cls, 0.0)
            total_weight += w_regime

        if total_weight == 0.0:
            return None

        # Normalise
        ensemble_proba: dict[str, float] = {
            cls: weighted_proba[cls] / total_weight
            for cls in weighted_proba
        }

        # Sentiment adjustment
        if sentiment_score is not None and self._sentiment_alpha > 0.0:
            ensemble_proba = self._apply_sentiment(ensemble_proba, sentiment_score)

        # Direction + confidence
        direction, confidence = proba_to_direction(
            ensemble_proba, self._flat_threshold
        )

        # Minimum confidence guard
        if confidence < self._min_confidence:
            direction = SignalDirection.FLAT
            confidence = float(ensemble_proba.get("flat", 1.0 - confidence))

        return SignalEvent(
            symbol=symbol,
            resolution=resolution,
            direction=direction,
            confidence=round(confidence, 4),
            raw_scores={k: round(v, 4) for k, v in ensemble_proba.items()},
            member_scores=tuple(member_scores),
            regime=regime_str,
            sentiment_score=(
                round(float(sentiment_score), 4)
                if sentiment_score is not None else None
            ),
            bar_close=bar_close,
            scored_at=time.time(),
        )

    # ------------------------------------------------------------------
    # Sentiment adjustment
    # ------------------------------------------------------------------

    def _apply_sentiment(
        self,
        proba: dict[str, float],
        sentiment: float,
    ) -> dict[str, float]:
        """
        Adjust ensemble probabilities by the sentiment score.

        Formula (applied before final normalisation):
            P(long)  *= (1 + alpha × s)
            P(short) *= (1 - alpha × s)
            P(flat) unchanged
        Then renormalise to sum to 1.

        Args:
            proba:     Ensemble probability dict (summing to ~1.0).
            sentiment: Aggregate sentiment ∈ [-1, 1].

        Returns:
            Adjusted and renormalised probability dict.
        """
        alpha = self._sentiment_alpha
        adjusted = {
            "long":  max(0.0, proba.get("long",  0.0) * (1.0 + alpha * sentiment)),
            "short": max(0.0, proba.get("short", 0.0) * (1.0 - alpha * sentiment)),
            "flat":  max(0.0, proba.get("flat",  0.0)),
        }
        total = sum(adjusted.values())
        if total <= 0.0:
            return {"long": 0.0, "short": 0.0, "flat": 1.0}
        return {cls: v / total for cls, v in adjusted.items()}