"""
LSTMSignalModel — sequence model for intraday temporal pattern recognition.

Wraps a pre-trained Keras/TensorFlow LSTM model for directional signal
classification over a rolling bar window.

Model contract:
  Input:  3-D numpy array of shape ``[1, window_size, n_features]``.
  Output: Softmax probability vector of shape ``[3]`` for classes
          defined by ``_class_order``.

Fallback:
  When TensorFlow/Keras is not installed or no artifact is loaded, a
  price-vs-VWAP / volume-ratio rule produces a valid ``SignalScore``.

Thread safety:
  TensorFlow graph execution is not thread-safe. All inference must occur
  on the same thread (the main event loop thread). Do not call
  ``_predict_internal`` from a thread pool.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import structlog

from intraday_bot.signals.base_model import (
    BaseSignalModel,
    ModelBackend,
    ModelMetadata,
    SignalDirection,
    SignalScore,
    proba_to_direction,
)

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

try:
    import tensorflow as tf  # type: ignore[import]
    from tensorflow import keras  # type: ignore[import]
    _TF_AVAILABLE = True
except ImportError:
    tf = None  # type: ignore[assignment]
    keras = None  # type: ignore[assignment]
    _TF_AVAILABLE = False
    logger.info("tensorflow_not_available_using_rule_based_fallback")

_DEFAULT_CLASS_ORDER: list[str] = ["long", "short", "flat"]
_FLAT_THRESHOLD: float = 0.40


class LSTMSignalModel(BaseSignalModel):
    """
    Keras LSTM-based directional signal classifier.

    Args:
        metadata:       ``ModelMetadata`` descriptor. ``artifact_path`` must
                        point to a Keras ``SavedModel`` directory or ``.keras``
                        file.
        flat_threshold: Minimum probability to assign LONG or SHORT.
        class_order:    Class names matching the model's softmax output
                        positions. Defaults to ``["long", "short", "flat"]``.
    """

    def __init__(
        self,
        metadata: ModelMetadata,
        flat_threshold: float = _FLAT_THRESHOLD,
        class_order: Optional[list[str]] = None,
    ) -> None:
        super().__init__(metadata)
        self._flat_threshold = flat_threshold
        self._class_order: list[str] = class_order or list(_DEFAULT_CLASS_ORDER)
        self._model = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Load the Keras model from ``metadata.artifact_path``.

        Supports ``SavedModel`` directory format and ``.keras`` single-file
        format. Performs a warm-up forward pass to force graph compilation.
        Sets ``_is_loaded = True`` on success.
        """
        if not _TF_AVAILABLE:
            self._log.warning("tensorflow_not_installed_cannot_load_artifact")
            return

        if not self._meta.artifact_path:
            self._log.warning("lstm_no_artifact_path_using_fallback")
            return

        artifact = Path(self._meta.artifact_path)
        if not artifact.exists():
            self._log.error(
                "lstm_artifact_path_not_found",
                artifact_path=str(artifact),
            )
            return

        try:
            model = keras.models.load_model(str(artifact))
            self._model = model

            # Parse class order from description JSON if present
            if self._meta.description:
                try:
                    desc = json.loads(self._meta.description)
                    if "class_order" in desc:
                        self._class_order = [
                            str(c).lower() for c in desc["class_order"]
                        ]
                except (json.JSONDecodeError, KeyError):
                    pass

            # Warm-up: force graph compilation before first live bar
            n_features = len(self._meta.feature_cols)
            dummy = np.zeros(
                (1, self._meta.window_size, n_features),
                dtype=np.float32,
            )
            self._model.predict(dummy, verbose=0)

            self._is_loaded = True
            self._log.info(
                "lstm_model_loaded",
                artifact_path=self._meta.artifact_path,
                class_order=self._class_order,
                input_shape=(1, self._meta.window_size, n_features),
            )
        except Exception:
            self._log.exception(
                "lstm_load_failed",
                artifact_path=self._meta.artifact_path,
            )
            self._model = None
            self._is_loaded = False

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _predict_internal(self, df: pd.DataFrame) -> SignalScore:
        """
        Run LSTM inference on the last ``window_size`` rows of *df*.

        Args:
            df: Feature window DataFrame. Must have ≥ ``window_size`` rows.

        Returns:
            ``SignalScore`` with per-class probabilities.

        Raises:
            ValueError: If fewer bars than ``window_size`` are available.
        """
        w = self._meta.window_size
        sliced = self._slice_features(df)

        if len(sliced) < w:
            raise ValueError(
                f"LSTM requires {w} bars; only {len(sliced)} available."
            )

        window = sliced.iloc[-w:].values.astype(np.float32)
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
        x = window[np.newaxis, :, :]  # shape: [1, window_size, n_features]

        proba_array: np.ndarray = self._model.predict(x, verbose=0)[0]

        proba: dict[str, float] = {
            cls: float(proba_array[i])
            for i, cls in enumerate(self._class_order)
        }

        direction, confidence = proba_to_direction(proba, self._flat_threshold)

        return self._make_score(
            direction=direction,
            confidence=confidence,
            raw_scores=proba,
            backend=ModelBackend.LSTM,
        )

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    def _fallback_score(self, df: pd.DataFrame) -> SignalScore:
        """
        Rule-based fallback using price-vs-VWAP and volume ratio.

        Rules:
          - price_vs_vwap > 0.003  AND  volume_ratio > 1.2  → LONG
          - price_vs_vwap < -0.003 AND  volume_ratio > 1.2  → SHORT
          - else                                              → FLAT
        """
        try:
            if df.empty:
                return self._flat_fallback()

            last = df.iloc[-1]
            pvwap = _safe_val(last.get("price_vs_vwap"))
            volr = _safe_val(last.get("volume_ratio"))

            if pvwap is not None and volr is not None:
                if pvwap > 0.003 and volr > 1.2:
                    return self._make_score(
                        SignalDirection.LONG, 0.52,
                        backend=ModelBackend.FALLBACK,
                    )
                if pvwap < -0.003 and volr > 1.2:
                    return self._make_score(
                        SignalDirection.SHORT, 0.52,
                        backend=ModelBackend.FALLBACK,
                    )
        except Exception:
            self._log.exception("lstm_fallback_error")

        return self._flat_fallback()

    def _flat_fallback(self) -> SignalScore:
        return self._make_score(
            SignalDirection.FLAT, 0.34,
            backend=ModelBackend.FALLBACK,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_val(val) -> float | None:
    """Return float if *val* is finite, else ``None``."""
    import math
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None