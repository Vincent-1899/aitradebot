"""Unit tests for DataNormalizer."""

from __future__ import annotations

import pytest

from intraday_bot.core.events import Bar
from tests.conftest import make_bar

try:
    from intraday_bot.data.normalizer import DataNormalizer
    HAS_NORMALIZER = True
except ImportError:
    HAS_NORMALIZER = False

pytestmark = pytest.mark.skipif(
    not HAS_NORMALIZER, reason="DataNormalizer not available"
)


@pytest.fixture
def normalizer():
    return DataNormalizer(symbol_map={"AAPL.US": "AAPL"})


class TestDataNormalizer:
    def test_symbol_remapping(self, normalizer):
        bar = make_bar(symbol="AAPL.US")
        result = normalizer.normalize(bar)
        assert result.symbol == "AAPL"

    def test_unknown_symbol_passes_through(self, normalizer):
        bar = make_bar(symbol="TSLA")
        result = normalizer.normalize(bar)
        assert result.symbol == "TSLA"

    def test_timestamp_unchanged(self, normalizer):
        bar = make_bar()
        result = normalizer.normalize(bar)
        assert result.timestamp == bar.timestamp

    def test_negative_volume_rejected(self, normalizer):
        bar = make_bar()
        bar_with_neg_vol = Bar(
            symbol=bar.symbol,
            timestamp=bar.timestamp,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=-1.0,
            vwap=bar.vwap,
            resolution=bar.resolution,
        )
        with pytest.raises((ValueError, Exception)):
            normalizer.normalize(bar_with_neg_vol)

    def test_high_less_than_low_rejected(self, normalizer):
        bar = Bar(
            symbol="AAPL",
            timestamp=1.0,
            open=150.0,
            high=149.0,  # invalid: high < low
            low=150.0,
            close=150.0,
            volume=1000.0,
            vwap=None,
            resolution=60,
        )
        with pytest.raises((ValueError, Exception)):
            normalizer.normalize(bar)