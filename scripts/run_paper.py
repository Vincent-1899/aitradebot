#!/usr/bin/env python3
"""
run_paper.py — CLI entrypoint for paper trading (simulated live execution).

Runs the full pipeline against a real market data feed (or replay)
with PaperBroker as the execution backend.  No real orders are placed.

Usage:
    python scripts/run_paper.py \\
        --symbols AAPL MSFT \\
        --capital 100000 \\
        --data-source alpaca \\
        --session-date 2024-03-01 \\
        --output-dir reports/paper/

    python scripts/run_paper.py --config config/paper.yaml
"""

from __future__ import annotations

import argparse
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _configure_logging(verbose: bool = False) -> None:
    import logging
    level = logging.DEBUG if verbose else logging.INFO
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
    )


def run_paper(
    symbols: list[str],
    capital: float,
    session_date: str,
    output_dir: str,
    data_source: str = "stub",
    verbose: bool = False,
) -> int:
    """
    Start a paper trading session.

    Uses the TradingEngine for wiring.  Listens for SIGINT/SIGTERM to
    trigger a graceful flat-all-positions shutdown.

    Returns:
        0 on clean exit, 1 on error.
    """
    _configure_logging(verbose)
    logger = structlog.get_logger("run_paper")

    logger.info(
        "paper_session_start",
        symbols=symbols,
        capital=capital,
        session_date=session_date,
    )

    try:
        from intraday_bot.core.event_bus import EventBus
        from intraday_bot.engine.trading_engine import TradingEngine
        from intraday_bot.execution.brokers.paper_broker import PaperBroker
        from intraday_bot.execution.fill_tracker import FillTracker
        from intraday_bot.execution.order_manager import OrderManager
        from intraday_bot.reporting.performance_engine import PerformanceEngine
        from intraday_bot.reporting.trade_journal import TradeJournal
        from intraday_bot.risk.session_guard import SessionGuard

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        bus = EventBus()
        ft = FillTracker()
        om = OrderManager()
        broker = PaperBroker(fill_tracker=ft, order_manager=om)
        journal = TradeJournal(db_path=str(output_path / f"paper_{session_date}.db"))
        guard = SessionGuard(fill_tracker=ft, order_router=broker, event_bus=bus)
        perf = PerformanceEngine(
            fill_tracker=ft, order_manager=om,
            trade_journal=journal, event_bus=bus
        )
        perf.subscribe()

        engine = TradingEngine(
            symbols=symbols,
            event_bus=bus,
            fill_tracker=ft,
            order_manager=om,
            paper_broker=broker,
            session_guard=guard,
            performance_engine=perf,
            trade_journal=journal,
            initial_capital=capital,
        )

        # Graceful shutdown handler
        shutdown_requested = {"value": False}

        def _handle_signal(signum, frame):
            logger.info("paper_session_shutdown_signal", signum=signum)
            shutdown_requested["value"] = True

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        engine.start()
        logger.info("paper_session_running", hint="Press Ctrl+C to stop")

        # Main loop: in a real deployment this would be driven by market data
        # callbacks.  Here we poll the engine's running state.
        try:
            while engine.is_running() and not shutdown_requested["value"]:
                import time
                time.sleep(0.1)
        finally:
            engine.stop()

        # End-of-session report
        report = perf.generate_report(
            session_date=session_date,
            initial_capital=capital,
        )
        report_path = output_path / f"paper_{session_date}.json"
        report.to_json(str(report_path))
        print(report.to_text())
        logger.info("paper_session_complete", report=str(report_path))
        return 0

    except Exception:
        structlog.get_logger("run_paper").exception("paper_session_failed")
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paper trading session",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--symbols", nargs="+", default=["AAPL"])
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument(
        "--session-date",
        default=datetime.now(tz=timezone.utc).date().isoformat(),
    )
    parser.add_argument("--output-dir", default="reports/paper")
    parser.add_argument("--data-source", default="stub")
    parser.add_argument("--config", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    sys.exit(
        run_paper(
            symbols=args.symbols,
            capital=args.capital,
            session_date=args.session_date,
            output_dir=args.output_dir,
            data_source=args.data_source,
            verbose=args.verbose,
        )
    )


if __name__ == "__main__":
    main()