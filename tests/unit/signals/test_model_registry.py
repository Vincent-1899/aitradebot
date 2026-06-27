"""Unit tests for ModelRegistry."""

from __future__ import annotations

import pytest

from intraday_bot.core.events import Regime

try:
    from intraday_bot.signals.model_registry import ModelRegistry
    HAS_REGISTRY = True
except ImportError:
    HAS_REGISTRY = False

pytestmark = pytest.mark.skipif(
    not HAS_REGISTRY, reason="ModelRegistry not available"
)


@pytest.fixture
def registry():
    return ModelRegistry()


class TestModelRegistry:
    def test_get_model_unknown_returns_none(self, registry):
        result = registry.get_model("unknown_strategy", Regime.TRENDING_BULL)
        assert result is None

    def test_register_and_retrieve_model(self, registry):
        mock_model = object()
        registry.register(
            strategy_id="momentum",
            regime=Regime.TRENDING_BULL,
            model=mock_model,
            version="1.0",
        )
        result = registry.get_model("momentum", Regime.TRENDING_BULL)
        assert result is mock_model

    def test_register_different_regimes_independently(self, registry):
        m1, m2 = object(), object()
        registry.register("momentum", Regime.TRENDING_BULL, m1, "1.0")
        registry.register("momentum", Regime.MEAN_REVERTING, m2, "1.0")
        assert registry.get_model("momentum", Regime.TRENDING_BULL) is m1
        assert registry.get_model("momentum", Regime.MEAN_REVERTING) is m2

    def test_overwrite_model_version(self, registry):
        m1, m2 = object(), object()
        registry.register("momentum", Regime.TRENDING_BULL, m1, "1.0")
        registry.register("momentum", Regime.TRENDING_BULL, m2, "2.0")
        result = registry.get_model("momentum", Regime.TRENDING_BULL)
        assert result is m2

    def test_list_registered_strategies(self, registry):
        registry.register("strat_a", Regime.TRENDING_BULL, object(), "1.0")
        registry.register("strat_b", Regime.MEAN_REVERTING, object(), "1.0")
        strategies = registry.list_strategies()
        assert "strat_a" in strategies
        assert "strat_b" in strategies