"""
RegimeClassifier — market regime classification for intraday data.

Classifies the current market regime for a given ``(symbol, resolution)``
into one of the ``RegimeLabel`` categories defined in ``src.core.events``:

    TRENDING_BULL   — price trending upward with momentum confirmation
    TRENDING_BEAR   — price trending downward with momentum confirmation
    MEAN_REVERTING  — oscillating around a mean (range-bound market)
    HIGH_VOLATILITY — volatility substantially above rolling baseline
    LOW_VOLATILITY  — volatility substantially below rolling baseline
    UNKNOWN         — insufficient warm-up data or no classification possible

Classification modes
────────────────────
1. Rule-based (always available):
   A deterministic multi-factor rule system using features from the
   ``FeatureStore``.  Decision hierarchy:

     a. Volatility regime check (HIGH_VOL / LOW_VOL) — takes priority
        when vol is extreme, as volatility regime dominates signal quality.
     b. Trend vs. mean-reversion check:
        - Trend: EMA cross direction + price position relative to VWAP
          + ADX proxy (rolling directional movement).
        - Range: price oscillating within Bollinger Band thresholds.

   The rule-based classifier requires no model artifacts and is active
   from the first bar after warm-up.

2. HMM-backed (optional):
   A Hidden Markov Model trained offline maps a feature observation to a
   hidden regime state.  ``hmmlearn.hmm.GaussianHMM`` is used when
   available and a trained model artifact is loaded via ``load_hmm()``.
   Falls back to rule-based if ``hmmlearn`` is not installed or no model
   is loaded.

   Inference uses ``model.predict_proba(obs)`` in a single forward-backward
   pass — this returns posterior state probabilities with shape
   ``[n_samples, n_components]``.  The most probable state for the last
   observation is ``posteriors[-1].argmax()``, and the confidence is
   ``posteriors[-1, last_state]``.

   Training contract:
     - Input feature matrix: ``[realized_vol, ema_cross_norm, bb_pct_b,
       price_vs_vwap, volume_ratio]``  (5 features, shape: [T, 5])
     - Trained externally (offline script); serialised via ``joblib``.
     - HMM hidden states are mapped to ``RegimeLabel`` values by a
       ``state_label_map: dict[int, RegimeLabel]`` provided at load time.

State mutation contract
───────────────────────
``classify(symbol, resolution)`` is a **pure read-compute** method.  It
reads from ``FeatureStore`` and ``_vol_estimators`` but does **not** mutate
any state.  All state mutations (vol estimator updates, ``RegimeStateStore``
writes, event bus publications) are confined to ``_handle_feature_ready``.

This separation guarantees that calling ``classify()`` multiple times on the
same bar (e.g. from a backtest debug loop) produces the same result without
corrupting rolling vol state.

Integration
───────────
``RegimeClassifier`` subscribes to ``Topic.FEATURE_READY`` on the
``EventBus``.  On each event it:
  1. Updates both vol estimators with the latest close price.
  2. Calls ``classify()`` using the updated (but not double-incremented) vol.
  3. Writes to ``RegimeStateStore`` and publishes ``RegimeUpdateEvent`` on
     regime change.

It also exposes ``classify()`` for direct use in backtesting replay loops.
In that case the caller is responsible for updating vol estimators via
``update_volatility(symbol, resolution, close_price)`` before calling
``classify()`` if fresh vol estimates are needed.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    FeatureReadyEvent,
    RegimeLabel,
    RegimeUpdateEvent,
    Resolution,
    Topic,
)
from intraday_bot.features.feature_store import FeatureStore
from intraday_bot.regime.state_store import RegimeStateStore
from intraday_bot.regime.volatility import RollingVolatilityEstimator

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional HMM import — soft dependency
# ---------------------------------------------------------------------------

try:
    from hmmlearn.hmm import GaussianHMM as _GaussianHMM  # type: ignore[import]
    _HMM_AVAILABLE = True
except ImportError:
    _GaussianHMM = None  # type: ignore[assignment,misc]
    _HMM_AVAILABLE = False
    logger.info("hmmlearn_not_available_using_rule_based_regime_classifier")

try:
    import joblib as _joblib  # type: ignore[import]
    _JOBLIB_AVAILABLE = True
except ImportError:
    _joblib = None  # type: ignore[assignment]
    _JOBLIB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Default classification thresholds
# ---------------------------------------------------------------------------

_DEFAULT_FEATURE_WINDOW: int = 30
_DEFAULT_WARMUP_BARS: int = 30
_DEFAULT_VOL_HIGH_MULT: float = 1.5
_DEFAULT_VOL_LOW_MULT: float = 0.5
_DEFAULT_VOL_BASELINE_WINDOW: int = 60
_DEFAULT_TREND_EMA_THRESHOLD: float = 0.002
_DEFAULT_TREND_VWAP_THRESHOLD: float = 0.002
_DEFAULT_ADX_THRESHOLD: float = 0.4
_DEFAULT_BB_RANGE_LOWER: float = 0.05   # symmetric lower bound (was 0.1 — too restrictive)
_DEFAULT_BB_RANGE_UPPER: float = 0.95


# ---------------------------------------------------------------------------
# Rule-based regime classification helpers
# ---------------------------------------------------------------------------


def _safe_float(val: Any) -> float:
    """Convert *val* to float, returning NaN on any failure including pd.NA."""
    if val is None:
        return float("nan")
    try:
        # pd.isna handles pd.NA, np.nan, None, and float nan uniformly
        if pd.isna(val):
            return float("nan")
    except (TypeError, ValueError):
        pass
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _directional_movement_proxy(close_series: np.ndarray) -> float:
    """
    Compute a simple directional movement proxy (ADX surrogate).

    Returns the ratio of net price change to total absolute movement:
      - Near 1.0: prices move consistently in one direction (strong trend).
      - Near 0.0: prices oscillate with little net movement (range-bound).

    Args:
        close_series: 1-D numpy array of close prices, oldest first,
                      length >= 2.

    Returns:
        Float in [0, 1] or ``np.nan`` if the series is too short.
    """
    if len(close_series) < 2:
        return float("nan")
    net_change = abs(float(close_series[-1]) - float(close_series[0]))
    total_movement = float(np.sum(np.abs(np.diff(close_series.astype(float)))))
    if total_movement == 0.0:
        return 0.0
    return min(net_change / total_movement, 1.0)


def _classify_rule_based(
    latest: dict[str, float],
    close_series: np.ndarray,
    current_vol: float,
    baseline_vol: float,
    vol_high_mult: float,
    vol_low_mult: float,
    ema_threshold: float,
    vwap_threshold: float,
    adx_threshold: float,
    bb_range_lower: float,
    bb_range_upper: float,
) -> tuple[RegimeLabel, float]:
    """
    Core rule-based regime classification function.

    Decision hierarchy:
      1. Volatility regime (HIGH/LOW) — pre-empts trend/range detection.
      2. Trend (≥2 of 3 trend signals fire) → TRENDING_BULL or TRENDING_BEAR.
      3. Range (bb_pct_b within symmetric band, weak trend signals) → MEAN_REVERTING.
      4. Fallback → UNKNOWN.

    Args:
        latest:          Latest feature values as a plain dict.
        close_series:    Numpy array of close prices, oldest first.
        current_vol:     Current rolling realised vol (annualised).
        baseline_vol:    Longer-window baseline vol (annualised).
        vol_high_mult:   Ratio above baseline → HIGH_VOLATILITY.
        vol_low_mult:    Ratio below baseline → LOW_VOLATILITY.
        ema_threshold:   Minimum |ema_cross_norm| for trend signal.
        vwap_threshold:  Minimum |price_vs_vwap| for trend signal.
        adx_threshold:   Minimum directional movement proxy for trend.
        bb_range_lower:  BB %b lower bound for ranging check (symmetric).
        bb_range_upper:  BB %b upper bound for ranging check.

    Returns:
        Tuple of (``RegimeLabel``, confidence ∈ [0, 1]).
    """
    # ------------------------------------------------------------------
    # 1. Volatility regime — highest priority
    # ------------------------------------------------------------------
    if (
        math.isfinite(current_vol)
        and math.isfinite(baseline_vol)
        and baseline_vol > 0.0
    ):
        vol_ratio = current_vol / baseline_vol
        if vol_ratio >= vol_high_mult:
            # Scale confidence: starts at 0.5 at threshold, approaches 1.0
            confidence = min(0.5 + 0.5 * (vol_ratio - vol_high_mult) / vol_high_mult, 1.0)
            return RegimeLabel.HIGH_VOLATILITY, round(confidence, 4)
        if vol_ratio <= vol_low_mult:
            confidence = min(0.5 + 0.5 * (vol_low_mult - vol_ratio) / vol_low_mult, 1.0)
            return RegimeLabel.LOW_VOLATILITY, round(confidence, 4)

    # ------------------------------------------------------------------
    # 2. Extract and normalise features
    # ------------------------------------------------------------------
    ema_cross = _safe_float(latest.get("ema_cross"))
    ema_fast = _safe_float(latest.get("ema_fast"))
    price_vs_vwap = _safe_float(latest.get("price_vs_vwap"))
    bb_pct_b = _safe_float(latest.get("bb_pct_b"))

    # Normalise ema_cross relative to price — scale-invariant
    ema_cross_norm = (
        ema_cross / ema_fast
        if (math.isfinite(ema_cross) and math.isfinite(ema_fast) and ema_fast > 0.0)
        else float("nan")
    )

    adx_proxy = (
        _directional_movement_proxy(close_series)
        if len(close_series) >= 2
        else float("nan")
    )

    # ------------------------------------------------------------------
    # 3. Trend detection (need ≥2 of 3 signals)
    # ------------------------------------------------------------------
    ema_trend = (
        math.isfinite(ema_cross_norm) and abs(ema_cross_norm) > ema_threshold
    )
    vwap_trend = (
        math.isfinite(price_vs_vwap) and abs(price_vs_vwap) > vwap_threshold
    )
    adx_trend = math.isfinite(adx_proxy) and adx_proxy > adx_threshold

    trend_signals = sum([ema_trend, vwap_trend, adx_trend])

    if trend_signals >= 2:
        # Determine direction by majority vote of directional indicators
        up_votes = 0
        down_votes = 0
        if math.isfinite(ema_cross_norm):
            if ema_cross_norm > 0:
                up_votes += 1
            else:
                down_votes += 1
        if math.isfinite(price_vs_vwap):
            if price_vs_vwap > 0:
                up_votes += 1
            else:
                down_votes += 1
        if len(close_series) >= 2:
            if float(close_series[-1]) > float(close_series[0]):
                up_votes += 1
            else:
                down_votes += 1

        label = (
            RegimeLabel.TRENDING_BULL
            if up_votes >= down_votes
            else RegimeLabel.TRENDING_BEAR
        )
        confidence = round(0.5 + 0.5 * (trend_signals / 3.0), 4)
        return label, confidence

    # ------------------------------------------------------------------
    # 4. Range detection
    #    bb_pct_b within symmetric band → MEAN_REVERTING
    #    Use a symmetric 5–95% band to avoid excluding valid lower-band
    #    ranging behaviour.
    # ------------------------------------------------------------------
    bb_ranging = (
        math.isfinite(bb_pct_b)
        and bb_range_lower < bb_pct_b < bb_range_upper
        and trend_signals <= 1
    )
    if bb_ranging:
        adx_component = (
            (1.0 - adx_proxy) * 0.25
            if math.isfinite(adx_proxy) and adx_proxy <= 1.0
            else 0.0
        )
        confidence = round(min(0.5 + adx_component, 0.9), 4)
        return RegimeLabel.MEAN_REVERTING, confidence

    return RegimeLabel.UNKNOWN, 0.0


# ---------------------------------------------------------------------------
# HMM feature extraction
# ---------------------------------------------------------------------------


def _build_hmm_features(
    df_window: pd.DataFrame,
    current_vol: float,
) -> Optional[np.ndarray]:
    """
    Build the 5-feature observation matrix for HMM inference.

    Feature vector per row:
        ``[realized_vol, ema_cross_norm, bb_pct_b, price_vs_vwap, volume_ratio]``

    ``realized_vol`` is set to ``current_vol`` (the rolling estimator value)
    for all rows — the scalar is broadcast across the window so the HMM
    can condition on the current volatility environment.

    Returns:
        Float64 numpy array of shape ``[n_rows, 5]``, or ``None`` if required
        columns are missing or the result contains unresolvable NaNs.
    """
    required = {"ema_fast", "ema_cross", "bb_pct_b", "price_vs_vwap", "volume_ratio"}
    if not required.issubset(df_window.columns):
        return None

    df = df_window[list(required)].copy()
    df["realized_vol"] = current_vol
    df["ema_cross_norm"] = (
        df["ema_cross"] / df["ema_fast"].replace(0.0, np.nan)
    ).fillna(0.0)

    feature_cols = [
        "realized_vol",
        "ema_cross_norm",
        "bb_pct_b",
        "price_vs_vwap",
        "volume_ratio",
    ]
    obs = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    # Impute column-wise with mean; if entire column is NaN the guard below catches it
    col_means = obs.mean(numeric_only=True)
    obs = obs.fillna(col_means)

    if obs.empty or obs.isnull().values.any():
        return None

    return obs.values.astype(np.float64)


# ---------------------------------------------------------------------------
# RegimeClassifier
# ---------------------------------------------------------------------------


class RegimeClassifier:
    """
    Market regime classifier that subscribes to ``Topic.FEATURE_READY``.

    Combines a rule-based fallback with an optional HMM-backed model.

    State mutation contract:
        - ``update_volatility()`` — mutates vol estimator state.  Called by
          ``_handle_feature_ready`` once per bar before classification.
        - ``classify()`` — pure read-compute.  Never mutates state.  Safe to
          call multiple times per bar with identical results.
        - ``_handle_feature_ready`` — the only method that both mutates state
          AND publishes events.

    Args:
        event_bus:           Shared ``EventBus``.
        feature_store:       Shared ``FeatureStore`` (Phase 3).
        regime_state_store:  ``RegimeStateStore`` to update.
        resolutions:         Resolutions to classify.
        warmup_bars:         Bars required before any classification.
        feature_window:      Number of recent bars fed to the classifier.
        vol_baseline_window: Bars for computing the vol baseline.
        vol_high_mult:       Vol ratio above baseline → HIGH_VOLATILITY.
        vol_low_mult:        Vol ratio below baseline → LOW_VOLATILITY.
        ema_threshold:       Normalised EMA cross magnitude for trend signal.
        vwap_threshold:      VWAP deviation magnitude for trend signal.
        adx_threshold:       Directional movement proxy threshold.
        bb_range_lower:      BB %b lower bound for ranging classification.
        bb_range_upper:      BB %b upper bound for ranging classification.
    """

    def __init__(
        self,
        event_bus: EventBus,
        feature_store: FeatureStore,
        regime_state_store: RegimeStateStore,
        resolutions: list[Resolution],
        warmup_bars: int = _DEFAULT_WARMUP_BARS,
        feature_window: int = _DEFAULT_FEATURE_WINDOW,
        vol_baseline_window: int = _DEFAULT_VOL_BASELINE_WINDOW,
        vol_high_mult: float = _DEFAULT_VOL_HIGH_MULT,
        vol_low_mult: float = _DEFAULT_VOL_LOW_MULT,
        ema_threshold: float = _DEFAULT_TREND_EMA_THRESHOLD,
        vwap_threshold: float = _DEFAULT_TREND_VWAP_THRESHOLD,
        adx_threshold: float = _DEFAULT_ADX_THRESHOLD,
        bb_range_lower: float = _DEFAULT_BB_RANGE_LOWER,
        bb_range_upper: float = _DEFAULT_BB_RANGE_UPPER,
    ) -> None:
        self._bus = event_bus
        self._store = feature_store
        self._regime_store = regime_state_store
        self._resolutions: frozenset[Resolution] = frozenset(resolutions)
        self._warmup_bars = warmup_bars
        self._feature_window = feature_window
        self._vol_baseline_window = vol_baseline_window
        self._vol_high_mult = vol_high_mult
        self._vol_low_mult = vol_low_mult
        self._ema_threshold = ema_threshold
        self._vwap_threshold = vwap_threshold
        self._adx_threshold = adx_threshold
        self._bb_range_lower = bb_range_lower
        self._bb_range_upper = bb_range_upper

        # Per (symbol, resolution) rolling vol estimators.
        # Short window tracks current volatility regime.
        # Long window provides the stable baseline for relative comparison.
        self._vol_estimators: dict[
            tuple[str, Resolution], RollingVolatilityEstimator
        ] = {}
        self._baseline_vol_estimators: dict[
            tuple[str, Resolution], RollingVolatilityEstimator
        ] = {}

        # Optional HMM model artifacts.
        # Key: (symbol, resolution) — use ("*", resolution) for a global model.
        # Value: {"model": GaussianHMM, "state_map": dict[int, RegimeLabel]}
        self._hmm_artifacts: dict[
            tuple[str, Resolution], dict[str, Any]
        ] = {}

        self._use_hmm = _HMM_AVAILABLE

        logger.info(
            "regime_classifier_created",
            resolutions=[r.value for r in resolutions],
            warmup_bars=warmup_bars,
            hmm_available=_HMM_AVAILABLE,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def register(self) -> None:
        """Subscribe to ``Topic.FEATURE_READY`` on the ``EventBus``."""
        self._bus.subscribe(Topic.FEATURE_READY, self._handle_feature_ready)
        logger.info("regime_classifier_registered")

    def unregister(self) -> None:
        """
        Unsubscribe from the ``EventBus``.

        Called by ``SessionGuard`` at end-of-session so the classifier
        can be cleanly shut down and restarted for the next session.
        """
        self._bus.unsubscribe(Topic.FEATURE_READY, self._handle_feature_ready)
        logger.info("regime_classifier_unregistered")

    # ------------------------------------------------------------------
    # EventBus handler — the only state-mutating + event-publishing path
    # ------------------------------------------------------------------

    def _handle_feature_ready(self, event: FeatureReadyEvent) -> None:
        """
        Synchronous handler dispatched by the bus consumer loop.

        Execution order (all mutations here; classify() is pure):
          1. Guard resolution filter.
          2. Update vol estimators with the latest close (state mutation).
          3. Call classify() to get the label (pure read).
          4. Update RegimeStateStore (state mutation).
          5. Publish RegimeUpdateEvent on regime change (side effect).
        """
        if event.resolution not in self._resolutions:
            return

        # Step 1: obtain latest close for vol estimator update
        latest_row = self._store.latest(event.symbol, event.resolution)
        if latest_row is None:
            return

        current_close = _safe_float(latest_row.get("close"))
        if not math.isfinite(current_close) or current_close <= 0.0:
            return

        # Step 2: update vol estimators (state mutation — done here, not in classify)
        current_vol, baseline_vol = self.update_volatility(
            event.symbol, event.resolution, current_close
        )

        # Step 3: fetch previous regime before classification
        prev_label = self._regime_store.get(event.symbol, event.resolution)

        # Step 4: classify (pure — uses the vol values we just computed)
        new_label, confidence = self._classify_with_vol(
            event.symbol, event.resolution, current_vol, baseline_vol
        )

        # Step 5: update store
        self._regime_store.update(
            event.symbol,
            event.resolution,
            new_label,
            confidence,
            updated_at=event.bar_close,
        )

        # Step 6: publish only on regime change
        if new_label != prev_label:
            regime_event = RegimeUpdateEvent(
                symbol=event.symbol,
                resolution=event.resolution,
                regime=new_label,
                prev_regime=prev_label,
                confidence=confidence,
                detected_at=event.bar_close,
            )
            self._bus.publish(Topic.REGIME_UPDATE, regime_event)
            logger.info(
                "regime_changed",
                symbol=event.symbol,
                resolution=event.resolution.value,
                prev=prev_label.value,
                new=new_label.value,
                confidence=confidence,
            )

    # ------------------------------------------------------------------
    # Vol estimator update — explicit public method for backtest callers
    # ------------------------------------------------------------------

    def update_volatility(
        self,
        symbol: str,
        resolution: Resolution,
        close_price: float,
    ) -> tuple[float, float]:
        """
        Update the rolling vol estimators for ``(symbol, resolution)``
        with a new close price.

        Returns:
            ``(current_vol, baseline_vol)`` — both annualised floats,
            ``np.nan`` during warm-up.

        Called by ``_handle_feature_ready`` once per bar.  In backtesting,
        the replay loop must call this before calling ``classify()`` if
        fresh vol estimates are required.
        """
        key = (symbol, resolution)

        if key not in self._vol_estimators:
            self._vol_estimators[key] = RollingVolatilityEstimator(
                window=self._feature_window,
                resolution=resolution,
                min_periods=max(self._feature_window // 3, 5),
            )
        if key not in self._baseline_vol_estimators:
            self._baseline_vol_estimators[key] = RollingVolatilityEstimator(
                window=self._vol_baseline_window,
                resolution=resolution,
                min_periods=max(self._vol_baseline_window // 3, 10),
            )

        current_vol = self._vol_estimators[key].update(close_price)
        baseline_vol = self._baseline_vol_estimators[key].update(close_price)
        return current_vol, baseline_vol

    # ------------------------------------------------------------------
    # Public synchronous classify — pure read, no state mutation
    # ------------------------------------------------------------------

    def classify(
        self,
        symbol: str,
        resolution: Resolution,
    ) -> tuple[RegimeLabel, float]:
        """
        Classify the current regime for ``(symbol, resolution)``.

        **Pure read — does not mutate any state.**

        Uses the current values of the vol estimators (as last updated by
        ``update_volatility()`` or ``_handle_feature_ready``).

        In backtesting, call ``update_volatility(symbol, resolution, close)``
        before this method if you need the vol estimators to reflect the
        current bar.

        Returns:
            ``(RegimeLabel, confidence ∈ [0, 1])``
            ``(RegimeLabel.UNKNOWN, 0.0)`` during warm-up or on error.
        """
        if not self._store.warmup_ready(symbol, resolution, self._warmup_bars):
            return RegimeLabel.UNKNOWN, 0.0

        key = (symbol, resolution)
        current_vol = (
            self._vol_estimators[key].current()
            if key in self._vol_estimators
            else float("nan")
        )
        baseline_vol = (
            self._baseline_vol_estimators[key].current()
            if key in self._baseline_vol_estimators
            else float("nan")
        )

        return self._classify_with_vol(symbol, resolution, current_vol, baseline_vol)

    # ------------------------------------------------------------------
    # Internal classification dispatch
    # ------------------------------------------------------------------

    def _classify_with_vol(
        self,
        symbol: str,
        resolution: Resolution,
        current_vol: float,
        baseline_vol: float,
    ) -> tuple[RegimeLabel, float]:
        """
        Run HMM (if available) or rule-based classification given pre-computed
        vol estimates.  Pure — reads FeatureStore but does not mutate state.
        """
        df_window = self._store.get(symbol, resolution, n=self._feature_window)
        if df_window.empty or len(df_window) < self._warmup_bars:
            return RegimeLabel.UNKNOWN, 0.0

        key = (symbol, resolution)

        # HMM path — single forward-backward pass via predict_proba
        if self._use_hmm and (
            key in self._hmm_artifacts or ("*", resolution) in self._hmm_artifacts
        ):
            label, confidence = self._classify_hmm(key, df_window, current_vol)
            if label != RegimeLabel.UNKNOWN:
                return label, confidence
            # Fall through to rule-based on HMM failure

        # Rule-based path
        latest_row = self._store.latest(symbol, resolution)
        if latest_row is None:
            return RegimeLabel.UNKNOWN, 0.0

        latest_dict = {
            str(k): _safe_float(v) for k, v in latest_row.items()
        }

        close_col: np.ndarray = (
            df_window["close"].dropna().values
            if "close" in df_window.columns
            else np.array([], dtype=float)
        )

        return _classify_rule_based(
            latest=latest_dict,
            close_series=close_col,
            current_vol=current_vol,
            baseline_vol=baseline_vol,
            vol_high_mult=self._vol_high_mult,
            vol_low_mult=self._vol_low_mult,
            ema_threshold=self._ema_threshold,
            vwap_threshold=self._vwap_threshold,
            adx_threshold=self._adx_threshold,
            bb_range_lower=self._bb_range_lower,
            bb_range_upper=self._bb_range_upper,
        )

    # ------------------------------------------------------------------
    # HMM model management
    # ------------------------------------------------------------------

    def load_hmm(
        self,
        symbol: str,
        resolution: Resolution,
        model_path: str,
        state_label_map: dict[int, RegimeLabel],
    ) -> None:
        """
        Load a pre-trained ``GaussianHMM`` model artifact from disk.

        The model must have been trained on the 5-feature observation vector
        described in ``_build_hmm_features``.

        Args:
            symbol:          Normalised ticker, or ``"*"`` for a global model
                             applied to all symbols at this resolution.
            resolution:      Bar resolution the model was trained on.
            model_path:      Path to the ``joblib``-serialised model file.
            state_label_map: Maps HMM hidden state integer → ``RegimeLabel``.

        Raises:
            RuntimeError:    If ``hmmlearn`` or ``joblib`` is not installed.
            TypeError:       If the loaded object is not a ``GaussianHMM``.
            FileNotFoundError: If ``model_path`` does not exist.
        """
        if not _HMM_AVAILABLE:
            raise RuntimeError(
                "hmmlearn is not installed.  Install with: pip install hmmlearn"
            )
        if not _JOBLIB_AVAILABLE:
            raise RuntimeError(
                "joblib is not installed.  Install with: pip install joblib"
            )

        model = _joblib.load(model_path)
        if not isinstance(model, _GaussianHMM):
            raise TypeError(
                f"Expected hmmlearn.hmm.GaussianHMM; got {type(model).__name__}."
            )

        key = (symbol, resolution)
        self._hmm_artifacts[key] = {
            "model": model,
            "state_map": state_label_map,
        }
        logger.info(
            "hmm_model_loaded",
            symbol=symbol,
            resolution=resolution.value,
            model_path=model_path,
            n_states=model.n_components,
        )

    def _classify_hmm(
        self,
        key: tuple[str, Resolution],
        df_window: pd.DataFrame,
        current_vol: float,
    ) -> tuple[RegimeLabel, float]:
        """
        Run HMM inference using a single ``predict_proba`` forward-backward pass.

        ``predict_proba(X)`` returns posterior state probabilities with shape
        ``[n_samples, n_components]``.  The most probable state for the last
        observation is ``posteriors[-1].argmax()``.  Confidence is
        ``posteriors[-1, last_state]``.

        Returns ``(RegimeLabel.UNKNOWN, 0.0)`` on any error — the caller
        falls through to rule-based classification.
        """
        artifact = self._hmm_artifacts.get(key)
        if artifact is None:
            # Try global symbol wildcard
            global_key = ("*", key[1])
            artifact = self._hmm_artifacts.get(global_key)
        if artifact is None:
            return RegimeLabel.UNKNOWN, 0.0

        obs = _build_hmm_features(df_window, current_vol)
        if obs is None or len(obs) == 0:
            return RegimeLabel.UNKNOWN, 0.0

        try:
            model: _GaussianHMM = artifact["model"]
            state_map: dict[int, RegimeLabel] = artifact["state_map"]

            # Single forward-backward pass — returns posteriors [n_samples, n_components]
            posteriors: np.ndarray = model.predict_proba(obs)

            # Most probable state for the last observation
            last_state = int(posteriors[-1].argmax())
            confidence = float(posteriors[-1, last_state])
            label = state_map.get(last_state, RegimeLabel.UNKNOWN)

            return label, round(confidence, 4)

        except Exception:
            logger.exception(
                "hmm_classification_error",
                symbol=key[0],
                resolution=key[1].value,
            )
            return RegimeLabel.UNKNOWN, 0.0

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def reset_symbol(self, symbol: str) -> None:
        """
        Remove all vol estimator state for *symbol* across all resolutions.

        Called by ``SessionGuard`` at end-of-session.  Does NOT clear
        ``RegimeStateStore`` — that is the store's own responsibility.
        """
        for container in (self._vol_estimators, self._baseline_vol_estimators):
            for k in [k for k in container if k[0] == symbol]:
                del container[k]
        logger.debug("regime_classifier_symbol_reset", symbol=symbol)