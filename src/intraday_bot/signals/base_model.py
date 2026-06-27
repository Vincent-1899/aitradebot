"""
Base interfaces and shared data structures for the ML signal modeling layer.

Defines the abstract contract that all signal models must satisfy, along with
the ``SignalScore`` and ``SignalEvent`` dataclasses consumed by the
``EnsembleScorer`` and downstream strategy modules.

Signal contract
───────────────
Every model ingests a feature window (``pd.DataFrame``, shape ``[T, F]``) and
produces a ``SignalScore`` containing:

  - ``direction``:  ``SignalDirection.LONG``, ``SHORT``, or ``FLAT``.
  - ``confidence``: Float ∈ [0, 1] representing model certainty.
  - ``raw_scores``: Optional dict of per-class probabilities for auditability,
                    e.g. ``{"long": 0.7, "short": 0.2, "flat": 0.1}``.
  - ``model_id``:   Unique model identifier for tracing back to the registry.
  - ``scored_at``:  Unix timestamp of inference completion.

Fallback contract
─────────────────
Every concrete model must implement ``_fallback_score(df)`` for use when
the underlying library is unavailable or the artifact is not loaded. The
fallback must be a lightweight rule-based signal (no external dependencies)
that produces a valid ``SignalScore`` with ``backend=ModelBackend.FALLBACK``.
The fallback is used automatically by ``predict()`` — subclasses never call
it directly.

``SignalEvent`` is published on ``Topic.SIGNAL`` by the ``EnsembleScorer``
and consumed by strategy modules in Phase 7.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional

import pandas as pd
import structlog

# Avoid circular imports: Resolution and datetime are only used in type
# annotations inside SignalEvent. With ``from __future__ import annotations``
# these are treated as strings at runtime and never evaluated, so no import
# cycle occurs.
if TYPE_CHECKING:
    from datetime import datetime
    from intraday_bot.core.events import Resolution

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Signal enumerations
# ---------------------------------------------------------------------------


class SignalDirection(str, Enum):
    """
    Directional signal output.

    LONG  — model predicts upward price movement; enter long.
    SHORT — model predicts downward price movement; enter short.
    FLAT  — model has no directional conviction; stay out.
    """
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class ModelBackend(str, Enum):
    """Identifies which inference engine produced the score."""
    XGBOOST = "xgboost"
    LSTM = "lstm"
    FALLBACK = "fallback"
    ENSEMBLE = "ensemble"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalScore:
    """
    Immutable output of a single model's inference pass.

    Attributes:
        direction:   Predicted trade direction.
        confidence:  Model confidence ∈ [0, 1].
        raw_scores:  Per-class probability dict, e.g.
                     ``{"long": 0.65, "short": 0.20, "flat": 0.15}``.
                     ``None`` if the model does not expose class probabilities.
        model_id:    Unique model identifier from the ``ModelRegistry``.
        backend:     Inference backend that produced this score.
        scored_at:   Unix timestamp when inference completed.
        regime_used: ``RegimeLabel.value`` string at inference time (for audit).
    """
    direction: SignalDirection
    confidence: float
    model_id: str
    backend: ModelBackend
    scored_at: float
    raw_scores: Optional[dict[str, float]] = None
    regime_used: Optional[str] = None


@dataclass(frozen=True)
class SignalEvent:
    """
    Published on ``Topic.SIGNAL`` by the ``EnsembleScorer`` after combining
    all member model scores for a given bar.

    Attributes:
        symbol:            Normalised ticker symbol.
        resolution:        Bar resolution that triggered this signal.
        direction:         Ensemble directional signal.
        confidence:        Ensemble confidence ∈ [0, 1].
        raw_scores:        Per-class ensemble probabilities.
        member_scores:     Individual ``SignalScore`` objects from each model.
        regime:            Market regime string at signal time.
        sentiment_score:   Aggregated sentiment at signal time, or ``None``.
        bar_close:         UTC-aware datetime of the bar that triggered this.
        scored_at:         Unix timestamp of ensemble completion.
    """
    symbol: str
    resolution: "Resolution"
    direction: SignalDirection
    confidence: float
    member_scores: tuple[SignalScore, ...]
    regime: Optional[str]
    bar_close: "Optional[datetime]"
    scored_at: float
    raw_scores: Optional[dict[str, float]] = None
    sentiment_score: Optional[float] = None


@dataclass
class ModelMetadata:
    """
    Descriptor for a registered model artifact.

    Attributes:
        model_id:       Unique identifier, e.g. ``"xgb_momentum_v3"``.
        backend:        ``ModelBackend`` enum value.
        artifact_path:  Filesystem path to the serialised model artifact.
                        ``None`` for models that use only rule-based fallback.
        feature_cols:   Ordered list of feature column names the model expects.
        window_size:    Number of bars in the feature window.
        regime_weights: Optional dict mapping ``RegimeLabel.value`` strings to
                        scalar weights for this model in the ensemble.
        version:        Semantic version string for audit and hot-swap.
        description:    Human-readable description or JSON metadata string.
        active:         If ``False``, registered but not used in ensemble.
    """
    model_id: str
    backend: ModelBackend
    feature_cols: list[str]
    window_size: int
    version: str = "0.0.1"
    artifact_path: Optional[str] = None
    regime_weights: dict[str, float] = field(default_factory=dict)
    description: str = ""
    active: bool = True


# ---------------------------------------------------------------------------
# Abstract base model
# ---------------------------------------------------------------------------


class BaseSignalModel(ABC):
    """
    Abstract base class for all signal models.

    Subclasses implement:
      - ``load()``:              Load the model artifact from disk.
      - ``_predict_internal()``: Run inference on the feature window.
      - ``_fallback_score()``:   Rule-based score when the model is unloaded.

    ``predict()`` is the public interface.  It dispatches to
    ``_predict_internal`` when the model is loaded, or ``_fallback_score``
    otherwise.  Subclasses must never override ``predict()``.

    Args:
        metadata: ``ModelMetadata`` describing this model instance.
    """

    def __init__(self, metadata: ModelMetadata) -> None:
        self._meta = metadata
        self._is_loaded: bool = False
        self._log = structlog.get_logger(__name__).bind(
            model_id=metadata.model_id,
            backend=metadata.backend.value,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def metadata(self) -> ModelMetadata:
        """Return the model's ``ModelMetadata`` descriptor."""
        return self._meta

    @property
    def model_id(self) -> str:
        """Unique model identifier."""
        return self._meta.model_id

    @property
    def is_loaded(self) -> bool:
        """``True`` if the model artifact has been successfully loaded."""
        return self._is_loaded

    def predict(self, df: pd.DataFrame) -> SignalScore:
        """
        Produce a ``SignalScore`` from *df*.

        Routes to ``_predict_internal`` if the model is loaded, or
        ``_fallback_score`` otherwise. Catches all exceptions from
        ``_predict_internal`` and falls back gracefully.

        Args:
            df: Feature window DataFrame of shape ``[T, F]`` where ``T`` is
                the number of bars and ``F`` includes all columns in
                ``metadata.feature_cols``.

        Returns:
            ``SignalScore`` — never raises.
        """
        if not self._is_loaded:
            return self._fallback_score(df)

        try:
            return self._predict_internal(df)
        except Exception:
            self._log.exception("signal_model_predict_error_using_fallback")
            return self._fallback_score(df)

    def predict_proba(self, df: pd.DataFrame) -> dict[str, float]:
        """
        Return raw per-class probabilities.

        Calls ``predict()`` and returns ``score.raw_scores`` if available,
        otherwise synthesises probabilities from ``direction`` and
        ``confidence``.
        """
        score = self.predict(df)
        if score.raw_scores:
            return score.raw_scores
        return _direction_to_proba(score.direction, score.confidence)

    # ------------------------------------------------------------------
    # Abstract methods
    # ------------------------------------------------------------------

    @abstractmethod
    def load(self) -> None:
        """
        Load the model artifact from ``metadata.artifact_path``.

        Must set ``self._is_loaded = True`` on success.
        Must not raise — log the error and leave ``_is_loaded = False``.
        """
        ...

    @abstractmethod
    def _predict_internal(self, df: pd.DataFrame) -> SignalScore:
        """
        Run inference on *df*.  Called only when ``_is_loaded`` is ``True``.

        Raises:
            Any exception — caught by ``predict()`` which falls back.
        """
        ...

    @abstractmethod
    def _fallback_score(self, df: pd.DataFrame) -> SignalScore:
        """
        Produce a rule-based ``SignalScore`` when the model is not loaded
        or ``_predict_internal`` raises.

        Must never raise. Must return a valid ``SignalScore`` with
        ``backend=ModelBackend.FALLBACK``.
        """
        ...

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------

    def _make_score(
        self,
        direction: SignalDirection,
        confidence: float,
        raw_scores: Optional[dict[str, float]] = None,
        backend: Optional[ModelBackend] = None,
    ) -> SignalScore:
        """Convenience factory for ``SignalScore`` instances."""
        return SignalScore(
            direction=direction,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            raw_scores=raw_scores,
            model_id=self._meta.model_id,
            backend=backend or self._meta.backend,
            scored_at=time.time(),
        )

    def _slice_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Slice *df* to the model's required feature columns.

        Fills missing columns with 0.0 and logs a warning so the model
        degrades gracefully rather than raising ``KeyError``.
        """
        missing = [c for c in self._meta.feature_cols if c not in df.columns]
        if missing:
            self._log.warning(
                "signal_model_missing_feature_cols",
                missing=missing,
            )
            df = df.copy()
            for col in missing:
                df[col] = 0.0
        return df[self._meta.feature_cols].copy()


# ---------------------------------------------------------------------------
# Shared utilities (module-level — imported by ensemble_scorer directly)
# ---------------------------------------------------------------------------


def _direction_to_proba(
    direction: SignalDirection,
    confidence: float,
) -> dict[str, float]:
    """
    Synthesise a probability dict from a direction + confidence scalar.

    The predicted class receives ``confidence``; the remaining
    ``1 - confidence`` is split evenly between the other two classes.
    """
    residual = (1.0 - confidence) / 2.0
    proba = {
        SignalDirection.LONG.value.lower(): residual,
        SignalDirection.SHORT.value.lower(): residual,
        SignalDirection.FLAT.value.lower(): residual,
    }
    proba[direction.value.lower()] = confidence
    return proba


def proba_to_direction(
    proba: dict[str, float],
    flat_threshold: float = 0.4,
) -> tuple[SignalDirection, float]:
    """
    Convert a per-class probability dict to a ``(direction, confidence)`` pair.

    Args:
        proba:          Dict with keys ``"long"``, ``"short"``, ``"flat"``.
        flat_threshold: If the highest probability is below this threshold,
                        ``FLAT`` is returned regardless of which class won.

    Returns:
        ``(SignalDirection, confidence)`` tuple.
    """
    p_long = float(proba.get("long", 0.0))
    p_short = float(proba.get("short", 0.0))
    p_flat = float(proba.get("flat", max(0.0, 1.0 - p_long - p_short)))

    best_prob = max(p_long, p_short, p_flat)

    if best_prob < flat_threshold:
        return SignalDirection.FLAT, round(p_flat, 4)

    if p_long >= p_short and p_long >= p_flat:
        return SignalDirection.LONG, round(p_long, 4)
    if p_short >= p_long and p_short >= p_flat:
        return SignalDirection.SHORT, round(p_short, 4)
    return SignalDirection.FLAT, round(p_flat, 4)