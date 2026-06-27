"""
XGBoostSignalModel — gradient-boosted tree signal classifier.

Wraps a pre-trained ``XGBClassifier`` artifact for intraday directional
signal classification.

Model contract:
  Input:  Last row of the feature window as a 2-D array ``[1, F]``.
  Output: Per-class probabilities for {LONG, SHORT, FLAT}.

Class order:
  After loading, ``clf.classes_`` is read directly to determine the mapping
  between ``predict_proba`` output columns and class names. This is the
  canonical approach for any sklearn-API classifier and avoids the silent
  mis-mapping that occurs when class order is hardcoded. [web:92]

  If ``clf.classes_`` contains integer labels (e.g. ``[0, 1, 2]``), a
  ``label_map`` must be provided at construction time mapping integers to
  ``"long"``, ``"short"``, or ``"flat"``.

Fallback:
  When ``xgboost`` is not installed or no artifact is loaded, a rule-based
  EMA-cross / RSI heuristic produces a valid ``SignalScore``.

Serialisation:
  Artifacts are saved/loaded with ``joblib``.
"""

from __future__ import annotations

import json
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
    from xgboost import XGBClassifier as _XGBClassifier  # type: ignore[import]
    _XGB_AVAILABLE = True
except ImportError:
    _XGBClassifier = None  # type: ignore[assignment]
    _XGB_AVAILABLE = False
    logger.info("xgboost_not_available_using_rule_based_fallback")

try:
    import joblib as _joblib  # type: ignore[import]
    _JOBLIB_AVAILABLE = True
except ImportError:
    _joblib = None  # type: ignore[assignment]
    _JOBLIB_AVAILABLE = False

_FLAT_THRESHOLD: float = 0.40


class XGBoostSignalModel(BaseSignalModel):
    """
    XGBoost-based directional signal classifier.

    Args:
        metadata:       ``ModelMetadata`` descriptor. ``artifact_path`` must
                        point to a ``joblib``-serialised ``XGBClassifier``.
        flat_threshold: Minimum probability to assign LONG or SHORT.
        label_map:      Optional mapping from ``clf.classes_`` values to
                        canonical class name strings (``"long"``, ``"short"``,
                        ``"flat"``). Required when the classifier was trained
                        with integer labels (e.g. ``{0: "long", 1: "short",
                        2: "flat"}``). If ``None`` and ``clf.classes_``
                        contains strings, they are used directly.
    """

    def __init__(
        self,
        metadata: ModelMetadata,
        flat_threshold: float = _FLAT_THRESHOLD,
        label_map: Optional[dict] = None,
    ) -> None:
        super().__init__(metadata)
        self._flat_threshold = flat_threshold
        self._label_map: Optional[dict] = label_map
        self._clf = None
        # Resolved after load() — ordered list matching predict_proba columns
        self._class_order: list[str] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """
        Load the XGBClassifier artifact from ``metadata.artifact_path``.

        Reads ``clf.classes_`` to resolve the canonical class order.
        Sets ``_is_loaded = True`` on success.
        """
        if not _XGB_AVAILABLE:
            self._log.warning("xgboost_not_installed_cannot_load_artifact")
            return

        if not _JOBLIB_AVAILABLE:
            self._log.warning("joblib_not_installed_cannot_load_artifact")
            return

        if not self._meta.artifact_path:
            self._log.warning("xgboost_no_artifact_path_using_fallback")
            return

        try:
            clf = _joblib.load(self._meta.artifact_path)
            if not isinstance(clf, _XGBClassifier):
                raise TypeError(
                    f"Expected XGBClassifier; got {type(clf).__name__}."
                )

            self._clf = clf
            self._class_order = self._resolve_class_order(clf)
            self._is_loaded = True

            self._log.info(
                "xgboost_model_loaded",
                artifact_path=self._meta.artifact_path,
                n_estimators=getattr(clf, "n_estimators", "?"),
                class_order=self._class_order,
            )
        except Exception:
            self._log.exception(
                "xgboost_load_failed",
                artifact_path=self._meta.artifact_path,
            )
            self._is_loaded = False

    def _resolve_class_order(self, clf) -> list[str]:
        """
        Build a canonical ``["long", "short", "flat"]``-normalised class order
        list from ``clf.classes_``.

        Priority:
          1. ``description`` JSON ``"class_order"`` key (explicit override).
          2. ``clf.classes_`` mapped through ``self._label_map`` if provided.
          3. ``clf.classes_`` used directly if they are already string labels
             matching ``{"long", "short", "flat"}``.

        Raises:
            ValueError: If the resolved class names do not cover the required
                        set ``{"long", "short", "flat"}``.
        """
        required = {"long", "short", "flat"}

        # Priority 1: explicit JSON override in description
        if self._meta.description:
            try:
                desc = json.loads(self._meta.description)
                if "class_order" in desc:
                    order = [str(c).lower() for c in desc["class_order"]]
                    if set(order) == required:
                        return order
                    self._log.warning(
                        "xgboost_class_order_json_invalid",
                        got=order,
                        required=list(required),
                    )
            except (json.JSONDecodeError, KeyError):
                pass

        raw_classes = list(clf.classes_)

        # Priority 2: integer labels with a label_map
        if self._label_map is not None:
            try:
                order = [
                    str(self._label_map[c]).lower() for c in raw_classes
                ]
            except KeyError as exc:
                raise ValueError(
                    f"label_map is missing entry for class {exc}. "
                    f"clf.classes_={raw_classes}"
                ) from exc
            if set(order) != required:
                raise ValueError(
                    f"Mapped class names {order} do not match required "
                    f"set {required}."
                )
            return order

        # Priority 3: direct string labels from clf.classes_
        order = [str(c).lower() for c in raw_classes]
        if set(order) != required:
            raise ValueError(
                f"clf.classes_ = {raw_classes} does not map to {required}. "
                "Provide a label_map or set description JSON 'class_order'."
            )
        return order

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _predict_internal(self, df: pd.DataFrame) -> SignalScore:
        """
        Run XGBoost inference on the last row of *df*.

        Uses ``clf.classes_``-derived ``_class_order`` to correctly map
        ``predict_proba`` output columns to class names.
        """
        sliced = self._slice_features(df)
        last_row = sliced.iloc[[-1]].values.astype(np.float32)
        last_row = np.nan_to_num(last_row, nan=0.0, posinf=0.0, neginf=0.0)

        proba_array: np.ndarray = self._clf.predict_proba(last_row)[0]

        proba: dict[str, float] = {
            cls: float(proba_array[i])
            for i, cls in enumerate(self._class_order)
        }

        direction, confidence = proba_to_direction(proba, self._flat_threshold)

        return self._make_score(
            direction=direction,
            confidence=confidence,
            raw_scores=proba,
            backend=ModelBackend.XGBOOST,
        )

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    def _fallback_score(self, df: pd.DataFrame) -> SignalScore:
        """
        Rule-based fallback using EMA cross and RSI.

        Rules:
          - ema_cross > 0  AND  rsi < 70  → LONG
          - ema_cross < 0  AND  rsi > 30  → SHORT
          - else                           → FLAT
        """
        try:
            if df.empty:
                return self._flat_fallback()

            last = df.iloc[-1]
            ema_cross = _safe_val(last.get("ema_cross"))
            rsi = _safe_val(last.get("rsi"))

            if ema_cross is not None and rsi is not None:
                if ema_cross > 0 and rsi < 70.0:
                    return self._make_score(
                        SignalDirection.LONG, 0.52,
                        backend=ModelBackend.FALLBACK,
                    )
                if ema_cross < 0 and rsi > 30.0:
                    return self._make_score(
                        SignalDirection.SHORT, 0.52,
                        backend=ModelBackend.FALLBACK,
                    )
        except Exception:
            self._log.exception("xgboost_fallback_error")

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