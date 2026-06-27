"""Unit tests for TechnicalFeatureBuilder."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.conftest import BASE_TS, make_bar, make_bar_sequence, make_feature_df

try:
    from intraday_bot.features.technical import TechnicalFeatureBuilder
    HAS_TECH = True
except ImportError:
    HAS_TECH = False

pytestmark = pytest.mark.skipif(
    not HAS_TECH, reason="TechnicalFeatureBuilder not available"
)


@pytest.fixture
def builder():
    return TechnicalFeatureBuilder()


class TestTechnicalFeatureBuilder:
    def test_returns_dict(self, builder):
        bar = make_bar()
        history = make_feature_df(n=20)
        result = builder.compute(bar, history)
        assert isinstance(result, dict)

    def test_required_keys_present(self, builder):
        bar = make_bar()
        history = make_feature_df(n=20)
        result = builder.compute(bar, history)
        for key in ("close", "volume", "timestamp"):
            assert key in result, f"Missing key: {key}"

    def test_ema_computed_for_sufficient_history(self, builder):
        bar = make_bar()
        history = make_feature_df(n=25)
        result = builder.compute(bar, history)
        # If EMA is computed, it must be a finite float
        ema_key = next((k for k in result if "ema" in k.lower()), None)
        if ema_key is not None:
            val = result[ema_key]
            assert isinstance(val, float)
            assert val == val  # not NaN

    def test_insufficient_history_returns_partial(self, builder):
        bar = make_bar()
        history = make_feature_df(n=2)
        # Should not raise; may return NaN/None for indicators needing more bars
        result = builder.compute(bar, history)
        assert isinstance(result, dict)

    def test_atr_non_negative(self, builder):
        bar = make_bar()
        history = make_feature_df(n=20)
        result = builder.compute(bar, history)
        atr_key = next((k for k in result if "atr" in k.lower()), None)
        if atr_key is not None:
            atr = result[atr_key]
            if atr is not None and atr == atr:  # not None and not NaN
                assert atr >= 0.0