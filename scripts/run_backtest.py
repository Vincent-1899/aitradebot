#!/usr/bin/env python3
"""
run_backtest.py — CLI entrypoint for historical backtesting.

Usage:
    python scripts/run_backtest.py \\
        --symbols AAPL MSFT \\
        --start 2024-01-02 \\
        --end 2024-01-31 \\
        --data-dir /data/bars \\
        --capital 100000 \\
        --resolution 60 \\
        --output-dir reports/

    python scripts/run_backtest.py --config config/backtest.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import structlog

# Ensure project root is on sys.path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
    )


def _load_yaml_config(path: str) -> dict:
    try:
        import yaml
    except ImportError:
        print("PyYAML is required for --config. Install with: pip install pyyaml")
        sys.exit(1)
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _build_paper_broker(ft, om):
    from intraday_bot.execution.brokers.paper_broker import PaperBroker
    return PaperBroker(fill_tracker=ft, order_manager=om)


def run_backtest(
    symbols: list[str],
    start: str,
    end: str,
    data_dir: str,
    capital: float,
    resolution: int,
    output_dir: str,
    verbose: bool = False,
) -> int:
    """
    Execute a backtest and write a JSON report.

    Returns:
        0 on success, 1 on error.
    """
    _configure_logging(verbose)
    logger = structlog.get_logger("run_backtest")

    logger.info(
        "backtest_start",
        symbols=symbols,
        start=start,
        end=end,
        data_dir=data_dir,
        capital=capital,
    )

    try:
        from intraday_bot.core.event_bus import EventBus
        from intraday_bot.backtesting.backtest_clock import BacktestClock
        from intraday_bot.backtesting.historical_loader import HistoricalDataLoader
        from intraday_bot.backtesting.runner import BacktestRunner
        from intraday_bot.execution.fill_tracker import FillTracker
        from intraday_bot.execution.order_manager import OrderManager
        from intraday_bot.reporting.performance_engine import PerformanceEngine
        from intraday_bot.reporting.trade_journal import TradeJournal
        from intraday_bot.risk.session_guard import SessionGuard

        bus = EventBus()
        ft = FillTracker()
        om = OrderManager()
        broker = _build_paper_broker(ft, om)
        clock = BacktestClock()
        loader = HistoricalDataLoader(data_dir=data_dir)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        journal = TradeJournal(db_path=str(output_path / "journal.db"))

        # SessionGuard wired to PaperBroker as the order router
        guard = SessionGuard(
            fill_tracker=ft,
            order_router=broker,
            event_bus=bus,
        )

        # PerformanceEngine subscribes to risk events
        perf = PerformanceEngine(
            fill_tracker=ft,
            order_manager=om,
            trade_journal=journal,
            event_bus=bus,
        )
        perf.subscribe()

        # Stub pipeline components — replace with real wiring for production
        from unittest.mock import MagicMock
        stub = MagicMock()

        runner = BacktestRunner(
            loader=loader,
            clock=clock,
            event_bus=bus,
            feature_engine=stub,
            regime_classifier=stub,
            ensemble_scorer=stub,
            strategy_router=stub,
            pre_trade_gate=stub,
            paper_broker=broker,
            order_manager=om,
            fill_tracker=ft,
            session_guard=guard,
            trade_journal=journal,
            close_window_minutes=15,
        )

        result = runner.run(
            symbols=symbols,
            start=start,
            end=end,
            resolution=resolution,
            initial_capital=capital,
        )

        # Generate report
        report = perf.generate_backtest_report(
            session_summaries=result.session_summaries,
            fills=result.fill_events,
            initial_capital=capital,
        )

        report_path = output_path / f"backtest_{start}_{end}.json"
        report.to_json(str(report_path))

        text_path = output_path / f"backtest_{start}_{end}.txt"
        text_path.write_text(report.to_text())

        logger.info(
            "backtest_complete",
            net_pnl=result.metrics.net_pnl,
            total_sessions=result.total_sessions,
            total_fills=len(result.fill_events),
            report=str(report_path),
        )
        print(report.to_text())
        return 0

    except Exception:
        logger.exception("backtest_failed")
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run intraday backtest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--symbols", nargs="+", default=["AAPL"],
        help="Ticker symbols to backtest"
    )
    parser.add_argument("--start", default="2024-01-02", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2024-01-31", help="End date YYYY-MM-DD")
    parser.add_argument(
        "--data-dir", default="data/bars", help="Root directory for bar data"
    )
    parser.add_argument(
        "--capital", type=float, default=100_000.0, help="Initial capital"
    )
    parser.add_argument(
        "--resolution", type=int, default=60, help="Bar resolution in seconds"
    )
    parser.add_argument(
        "--output-dir", default="reports", help="Directory for output reports"
    )
    parser.add_argument(
        "--config", default=None, help="Path to YAML config file"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    kwargs: dict = {
        "symbols": args.symbols,
        "start": args.start,
        "end": args.end,
        "data_dir": args.data_dir,
        "capital": args.capital,
        "resolution": args.resolution,
        "output_dir": args.output_dir,
        "verbose": args.verbose,
    }

    if args.config:
        cfg = _load_yaml_config(args.config)
        kwargs.update({k: v for k, v in cfg.items() if k in kwargs})

    sys.exit(run_backtest(**kwargs))


if __name__ == "__main__":
    main()