"""
Integration test: BacktestRunner end-to-end historical replay.

Uses temporary Parquet files so no real data vendor is required.

RunResult field names (canonical from runner.py):
    .fills              — list[FillEvent]
    .session_summaries  — list[dict]
    .bars_processed     — int
    .sessions_run       — int
    .metrics.net_pnl    — float
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Bar, Side
from intraday_bot.strategies.base_strategy import TradeIntent
from intraday_bot.backtesting.backtest_clock import BacktestClock
from intraday_bot.backtesting.historical_loader import HistoricalDataLoader
from intraday_bot.backtesting.runner import BacktestRunner, RunResult
from intraday_bot.execution.fill_tracker import FillTracker
from intraday_bot.execution.order_manager import OrderManager
from intraday_bot.reporting.trade_journal import TradeJournal
from tests.conftest import make_order_request

try:
    from intraday_bot.execution.brokers.paper_broker import PaperBroker
    HAS_PAPER = True
except ImportError:
    HAS_PAPER = False

pytestmark = pytest.mark.skipif(not HAS_PAPER, reason="PaperBroker not available")

SESSION_DATE = "2024-01-15"
SYMBOL = "AAPL"


def _write_test_parquet(data_dir: Path, symbol: str, session_date: str):
    """Write a minimal 1-minute bar Parquet file for testing."""
    # 14:30 UTC = NYSE open
    base_ts = datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc).timestamp()
    n = 30
    rows = []
    for i in range(n):
        price = 150.0 + i * 0.05
        rows.append({
            "timestamp": base_ts + i * 60,
            "open": price,
            "high": price + 0.5,
            "low": price - 0.3,
            "close": price + 0.1,
            "volume": 10_000.0 + i * 100,
        })
    df = pd.DataFrame(rows)
    file_dir = data_dir / symbol / "60s"
    file_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(file_dir / f"{session_date}.parquet", index=False)


def _build_runner(tmp_path, trade_journal=None):
    """Build a BacktestRunner with stub pipeline and real execution components."""
    _write_test_parquet(tmp_path, SYMBOL, SESSION_DATE)

    loader = HistoricalDataLoader(data_dir=str(tmp_path))
    clock = BacktestClock()
    bus = EventBus()
    ft = FillTracker()
    om = OrderManager()
    broker = PaperBroker(fill_tracker=ft, order_manager=om)
    journal = trade_journal or MagicMock()

    # Stub strategy: submits one BUY on the first bar
    submitted = {"done": False}

    class StubStrategy:
        def on_bar(self, bar: Bar):
            if submitted["done"]:
                return
            submitted["done"] = True
            req = make_order_request(symbol=bar.symbol, qty=50.0)
            broker.submit(req)

    stub_strategy = StubStrategy()

    session_guard = MagicMock()
    session_guard.force_flat = MagicMock()
    session_guard.force_close_position = MagicMock()

    runner = BacktestRunner(
        loader=loader,
        clock=clock,
        event_bus=bus,
        feature_engine=stub_strategy,   # on_bar() submits order on first bar
        regime_classifier=MagicMock(),
        ensemble_scorer=MagicMock(),
        strategy_router=MagicMock(),
        pre_trade_gate=MagicMock(),
        paper_broker=broker,
        order_manager=om,
        fill_tracker=ft,
        session_guard=session_guard,
        trade_journal=journal,
        close_window_minutes=15,
    )
    return runner, ft, om


class TestBacktestRunnerEndToEnd:
    def test_run_returns_run_result(self, tmp_path):
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        assert isinstance(result, RunResult)

    def test_run_processes_all_bars(self, tmp_path):
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        # 30 bars written to parquet
        assert result.bars_processed == 30

    def test_run_produces_fills(self, tmp_path):
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        assert len(result.fills) >= 1

    def test_session_summaries_contain_session_date(self, tmp_path):
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        assert len(result.session_summaries) >= 1
        for s in result.session_summaries:
            assert "session_date" in s
            assert s["session_date"] != ""

    def test_metrics_net_pnl_is_finite(self, tmp_path):
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        assert math.isfinite(result.metrics.net_pnl)

    def test_per_session_pnl_sums_to_net_pnl(self, tmp_path):
        """
        Core regression test for the Phase 10 P&L delta bug.
        Sum of per-session net PnLs must equal metrics.net_pnl.
        """
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        session_total = sum(s["session_net_pnl"] for s in result.session_summaries)
        assert session_total == pytest.approx(result.metrics.net_pnl, abs=0.01)

    def test_sessions_run_count(self, tmp_path):
        runner, ft, om = _build_runner(tmp_path)
        result = runner.run(
            symbols=[SYMBOL],
            start=SESSION_DATE,
            end=SESSION_DATE,
            resolution=60,
            initial_capital=100_000.0,
        )
        # One session date with data = sessions_run of 1
        assert result.sessions_run == 1

    def test_no_data_raises_runtime_error(self, tmp_path):
        """BacktestRunner must raise RuntimeError when no data is found."""
        loader = HistoricalDataLoader(data_dir=str(tmp_path))
        clock = BacktestClock()
        ft = FillTracker()
        om = OrderManager()
        broker = PaperBroker(fill_tracker=ft, order_manager=om)
        runner = BacktestRunner(
            loader=loader,
            clock=clock,
            event_bus=EventBus(),
            feature_engine=MagicMock(),
            regime_classifier=MagicMock(),
            ensemble_scorer=MagicMock(),
            strategy_router=MagicMock(),
            pre_trade_gate=MagicMock(),
            paper_broker=broker,
            order_manager=om,
            fill_tracker=ft,
            session_guard=MagicMock(),
            trade_journal=MagicMock(),
        )
        with pytest.raises(RuntimeError, match="no data loaded"):
            runner.run(["ZZZZ"], "2024-01-15", "2024-01-15")