#!/usr/bin/env python3
"""
export_report.py — Export a structured performance report from a journal DB.

Reads fill and session data from a TradeJournal SQLite file and writes
a JSON performance report and plain-text summary.

Usage:
    python scripts/export_report.py \\
        --journal reports/journal.db \\
        --output reports/report.json \\
        --capital 100000 \\
        --session-date 2024-01-15

    # Export all sessions (full backtest report):
    python scripts/export_report.py \\
        --journal reports/journal.db \\
        --output reports/report_full.json \\
        --capital 100000 \\
        --mode backtest
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def export_report(
    journal_path: str,
    output_path: str,
    capital: float,
    session_date: str | None,
    mode: str = "backtest",
    verbose: bool = False,
) -> int:
    """
    Load journal data and export a performance report.

    Returns:
        0 on success, 1 on error.
    """
    import logging
    level = logging.DEBUG if verbose else logging.INFO
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
    )
    logger = structlog.get_logger("export_report")

    try:
        from intraday_bot.core.event_bus import EventBus
        from intraday_bot.core.events import Side
        # TradeIntent canonical location: strategies layer
        from intraday_bot.strategies.base_strategy import TradeIntent
        from intraday_bot.execution.fill_tracker import FillEvent, FillTracker
        from intraday_bot.execution.order_manager import OrderManager
        from intraday_bot.reporting.performance_engine import PerformanceEngine
        from intraday_bot.reporting.trade_journal import TradeJournal

        if not Path(journal_path).exists():
            logger.error("export_journal_not_found", path=journal_path)
            return 1

        journal = TradeJournal(db_path=journal_path)
        ft = FillTracker()
        om = OrderManager()
        bus = EventBus()

        perf = PerformanceEngine(
            fill_tracker=ft,
            order_manager=om,
            trade_journal=journal,
            event_bus=bus,
        )

        if mode == "backtest":
            sessions = journal.query_session_summaries()
            fills_dicts = journal.query_fills()

            if not sessions:
                logger.warning("export_no_sessions_found")
                return 1

            reconstructed_fills = _reconstruct_fills(fills_dicts, Side, TradeIntent)

            report = perf.generate_backtest_report(
                session_summaries=sessions,
                fills=reconstructed_fills,
                initial_capital=capital,
                run_label=(
                    f"BACKTEST ({sessions[0].get('session_date', '')} "
                    f"→ {sessions[-1].get('session_date', '')})"
                ),
            )

        elif mode == "session":
            if not session_date:
                logger.error("export_session_date_required_for_session_mode")
                return 1

            fills_dicts = journal.query_fills(session_date=session_date)
            reconstructed_fills = _reconstruct_fills(fills_dicts, Side, TradeIntent)

            for fe in reconstructed_fills:
                ft.on_fill(fe)

            report = perf.generate_report(
                session_date=session_date,
                initial_capital=capital,
            )

        else:
            logger.error("export_unknown_mode", mode=mode)
            return 1

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        report.to_json(str(output))

        txt_path = output.with_suffix(".txt")
        txt_path.write_text(report.to_text())

        print(report.to_text())
        logger.info(
            "export_report_written",
            json=str(output),
            txt=str(txt_path),
            net_pnl=report.metrics.net_pnl,
        )
        return 0

    except Exception:
        structlog.get_logger("export_report").exception("export_failed")
        return 1


def _reconstruct_fills(
    fills_dicts: list[dict],
    Side,
    TradeIntent,
) -> list:
    """
    Reconstruct FillEvent objects from journal query results.

    Side and TradeIntent are passed explicitly to avoid re-importing
    in the inner loop.
    """
    from intraday_bot.execution.fill_tracker import FillEvent

    results = []
    for d in fills_dicts:
        try:
            side_str = d.get("side", "BUY").upper()
            side = Side[side_str] if side_str in Side.__members__ else Side.BUY

            intent_str = d.get("intent", "ENTER").upper()
            intent = (
                TradeIntent[intent_str]
                if intent_str in TradeIntent.__members__
                else TradeIntent.ENTER
            )

            fe = FillEvent(
                fill_id=d.get("fill_id") or str(uuid.uuid4()),
                order_id=d.get("order_id") or str(uuid.uuid4()),
                symbol=d.get("symbol", "UNKNOWN"),
                strategy_id=d.get("strategy_id", "unknown"),
                side=side,
                intent=intent,
                qty=float(d.get("qty", 0.0)),
                fill_price=float(d.get("fill_price", 0.0)),
                commission=float(d.get("commission", 0.0)),
                realised_pnl=float(d.get("realised_pnl", 0.0)),
                is_last_fill=bool(d.get("is_last_fill", True)),
                filled_at=float(d.get("filled_at", 0.0)),
            )
            results.append(fe)
        except Exception as exc:
            structlog.get_logger("export_report").warning(
                "export_fill_reconstruction_failed",
                error=str(exc),
                row=d,
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export performance report from trade journal",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--journal", required=True, help="Path to TradeJournal SQLite file"
    )
    parser.add_argument(
        "--output", required=True, help="Output JSON report path"
    )
    parser.add_argument(
        "--capital", type=float, default=100_000.0, help="Initial capital"
    )
    parser.add_argument(
        "--session-date", default=None,
        help="ISO date for single-session export (required for --mode session)"
    )
    parser.add_argument(
        "--mode", choices=["session", "backtest"], default="backtest",
        help="Export mode"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    sys.exit(
        export_report(
            journal_path=args.journal,
            output_path=args.output,
            capital=args.capital,
            session_date=args.session_date,
            mode=args.mode,
            verbose=args.verbose,
        )
    )


if __name__ == "__main__":
    main()