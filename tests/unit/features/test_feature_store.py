"""Unit tests for FeatureStore."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.conftest import BASE_TS, make_feature_df

try:
    from intraday_bot.features.feature_store import FeatureStore
    HAS_FEATURE_STORE = True
except ImportError:
    HAS_FEATURE_STORE = False

pytestmark = pytest.mark.skipif(
    not HAS_FEATURE_STORE, reason="FeatureStore not available"
)


@pytest.fixture
def store():
    return FeatureStore(max_window=50)


class TestFeatureStore:
    def test_empty_store_returns_empty(self, store):
        result = store.get_window("AAPL", 10)
        assert result.empty

    def test_append_and_retrieve(self, store):
        store.append("AAPL", {"close": 150.0, "volume": 1000.0, "timestamp": BASE_TS})
        result = store.get_window("AAPL", 1)
        assert len(result) == 1
        assert result.iloc[0]["close"] == pytest.approx(150.0)

    def test_window_respects_n(self, store):
        for i in range(10):
            store.append("AAPL", {"close": 150.0 + i, "timestamp": BASE_TS + i * 60})
        result = store.get_window("AAPL", 5)
        assert len(result) == 5

    def test_max_window_enforced(self, store):
        for i in range(60):
            store.append("AAPL", {"close": float(i), "timestamp": BASE_TS + i * 60})
        result = store.get_window("AAPL", 60)
        assert len(result) == 50  # capped at max_window

    def test_independent_per_symbol(self, store):
        store.append("AAPL", {"close": 150.0, "timestamp": BASE_TS})
        store.append("MSFT", {"close": 300.0, "timestamp": BASE_TS})
        aapl = store.get_window("AAPL", 10)
        msft = store.get_window("MSFT", 10)
        assert aapl.iloc[0]["close"] == pytest.approx(150.0)
        assert msft.iloc[0]["close"] == pytest.approx(300.0)
        assert len(aapl) == 1
        assert len(msft) == 1

    def test_window_returns_most_recent_n(self, store):
        for i in range(10):
            store.append("AAPL", {"close": float(i), "timestamp": BASE_TS + i * 60})
        result = store.get_window("AAPL", 3)
        assert list(result["close"]) == pytest.approx([7.0, 8.0, 9.0])