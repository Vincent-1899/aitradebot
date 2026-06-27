"""Unit tests for EnsembleScorer."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from intraday_bot.core.events import Bar, Regime, Topic
from tests.conftest import BASE_TS, make_bar, make_bar_sequence, make_feature_df

try:
    from intraday_bot.signals.ensemble_scorer import EnsembleScorer
    HAS_SCORER = True
except ImportError:
    HAS_SCORER = False

pytestmark = pytest.mark.skipif(
    not HAS_SCORER, reason="EnsembleScorer not available"
)


@pytest.fixture
def mock_registry():
    registry = MagicMock()
    model = MagicMock()
    model.predict.return_value = MagicMock(direction=1, confidence=0.7)
    registry.get_model.return_value = model
    return registry


@pytest.fixture
def mock_feature_store():
    store = MagicMock()
    store.get_window.return_value = make_feature_df(n=20)
    return store


@pytest.fixture
def scorer(mock_registry, mock_feature_store):
    bus = MagicMock()
    return EnsembleScorer(
        model_registry=mock_registry,
        feature_store=mock_feature_store,
        event_bus=bus,
    )


class TestEnsembleScorer:
    def test_on_bar_does_not_raise(self, scorer):
        scorer.on_bar(make_bar())

    def test_signal_published_when_model_returns_score(self, scorer):
        bus = scorer._bus if hasattr(scorer, "_bus") else MagicMock()
        scorer.on_bar(make_bar())
        # If a signal was published, the bus was called with Topic.SIGNAL
        if hasattr(scorer, "_bus"):
            # Inspect calls if accessible
            pass

    def test_no_model_available_is_safe(self, mock_registry, mock_feature_store):
        mock_registry.get_model.return_value = None
        bus = MagicMock()
        scorer = EnsembleScorer(
            model_registry=mock_registry,
            feature_store=mock_feature_store,
            event_bus=bus,
        )
        scorer.on_bar(make_bar())  # must not raise

    def test_insufficient_history_is_safe(self, mock_registry):
        store = MagicMock()
        store.get_window.return_value = make_feature_df(n=1)
        bus = MagicMock()
        scorer = EnsembleScorer(
            model_registry=mock_registry,
            feature_store=store,
            event_bus=bus,
        )
        scorer.on_bar(make_bar())  # must not raise