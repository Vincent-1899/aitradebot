"""
TradeJournal — durable, structured append-only trade and event journal.

Storage
───────
SQLite via Python stdlib ``sqlite3``.  Designed for zero-dependency
development and paper-trading use.  The schema is forward-compatible
with TimescaleDB: the ``fills`` and ``risk_events`` tables use UTC
Unix timestamps as the time dimension, which maps directly to
TimescaleDB hypertables.

Tables
──────
fills            — one row per fill event (FillEvent)
risk_events      — one row per DrawdownBreakerEvent
session_summaries — one row per session date

Usage
─────
  journal = TradeJournal(db_path="data/journal.db")
  journal.record_fill(fill_event, session_date="2024-01-15")
  journal.record_risk_event(event)
  journal.write_session_summary("2024-01-15", summary_dict)

  # Querying (for PerformanceEngine / Dashboard)
  fills_df = journal.query_fills(start="2024-01-01", end="2024-01-31")
  risk_df  = journal.query_risk_events(start="2024-01-01", end="2024-01-31")

Idempotency
───────────
``record_fill()`` uses ``INSERT OR IGNORE`` on ``fill_id`` — safe to call
multiple times per fill (e.g. if the runner flushes on every bar).
``record_risk_event()`` uses an auto-increment primary key — not idempotent
by fill_id but risk events are low-frequency and duplicates are harmless.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional

import structlog

from intraday_bot.core.events import DrawdownBreakerEvent
from intraday_bot.execution.fill_tracker import FillEvent

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_CREATE_FILLS = """
CREATE TABLE IF NOT EXISTS fills (
    fill_id         TEXT PRIMARY KEY,
    order_id        TEXT NOT NULL,
    strategy_id     TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    intent          TEXT NOT NULL,
    qty             REAL NOT NULL,
    fill_price      REAL NOT NULL,
    commission      REAL NOT NULL,
    realised_pnl    REAL NOT NULL,
    fill_timestamp  REAL NOT NULL,
    session_date    TEXT NOT NULL
);
"""

_CREATE_RISK_EVENTS = """
CREATE TABLE IF NOT EXISTS risk_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger         TEXT NOT NULL,
    realised_pnl    REAL NOT NULL,
    unrealised_pnl  REAL NOT NULL,
    threshold       REAL NOT NULL,
    tripped_at      REAL NOT NULL,
    message         TEXT
);
"""

_CREATE_SESSION_SUMMARIES = """
CREATE TABLE IF NOT EXISTS session_summaries (
    session_date        TEXT PRIMARY KEY,
    total_fills         INTEGER NOT NULL,
    session_realised_pnl REAL NOT NULL,
    session_commission  REAL NOT NULL,
    session_net_pnl     REAL NOT NULL,
    summary_json        TEXT NOT NULL
);
"""

_INSERT_FILL = """
INSERT OR IGNORE INTO fills
    (fill_id, order_id, strategy_id, symbol, side, intent, qty,
     fill_price, commission, realised_pnl, fill_timestamp, session_date)
VALUES
    (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""

_INSERT_RISK = """
INSERT INTO risk_events
    (trigger, realised_pnl, unrealised_pnl, threshold, tripped_at, message)
VALUES
    (?, ?, ?, ?, ?, ?);
"""

_UPSERT_SESSION = """
INSERT OR REPLACE INTO session_summaries
    (session_date, total_fills, session_realised_pnl,
     session_commission, session_net_pnl, summary_json)
VALUES (?, ?, ?, ?, ?, ?);
"""


class TradeJournal:
    """
    SQLite-backed append-only trade and risk event journal.

    Args:
        db_path: Path to the SQLite database file.
                 Use ``":memory:"`` for in-memory operation (testing/backtest).
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn: Optional[sqlite3.Connection] = None
        self._connect()
        logger.info("trade_journal_created", db_path=self._db_path)

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """Open the SQLite connection and create tables if needed."""
        self._conn = sqlite3.connect(
            self._db_path,
            check_same_thread=False,
            isolation_level=None,  # autocommit
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(_CREATE_FILLS)
        self._conn.execute(_CREATE_RISK_EVENTS)
        self._conn.execute(_CREATE_SESSION_SUMMARIES)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fills_symbol "
            "ON fills(symbol);"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fills_strategy "
            "ON fills(strategy_id);"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fills_ts "
            "ON fills(fill_timestamp);"
        )

    def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            logger.info("trade_journal_closed")

    def __enter__(self) -> "TradeJournal":
        return self

    def __exit__(self, *_: object) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------
    # Write interface
    # ------------------------------------------------------------------

    def record_fill(self, fill: FillEvent, session_date: str) -> None:
        """
        Persist a ``FillEvent`` to the journal.

        Idempotent: duplicate ``fill_id`` is silently ignored.

        Args:
            fill:         Execution fill event.
            session_date: ISO date string (``"YYYY-MM-DD"``).
        """
        assert self._conn is not None
        try:
            self._conn.execute(
                _INSERT_FILL,
                (
                    fill.fill_id,
                    fill.order_id,
                    fill.strategy_id,
                    fill.symbol,
                    fill.side.value,
                    fill.intent.value,
                    fill.qty,
                    fill.fill_price,
                    fill.commission,
                    fill.realised_pnl,
                    fill.fill_timestamp,
                    session_date,
                ),
            )
        except sqlite3.Error:
            logger.exception(
                "trade_journal_fill_write_error", fill_id=fill.fill_id
            )

    def record_risk_event(self, event: DrawdownBreakerEvent) -> None:
        """
        Persist a ``DrawdownBreakerEvent`` to the journal.

        Args:
            event: Risk breaker event from ``Topic.RISK_EVENT``.
        """
        assert self._conn is not None
        try:
            self._conn.execute(
                _INSERT_RISK,
                (
                    event.trigger.value,
                    event.realised_pnl,
                    event.unrealised_pnl,
                    event.threshold,
                    event.tripped_at,
                    event.message,
                ),
            )
            logger.info(
                "trade_journal_risk_event_recorded",
                trigger=event.trigger.value,
                realised_pnl=event.realised_pnl,
            )
        except sqlite3.Error:
            logger.exception("trade_journal_risk_event_write_error")

    def write_session_summary(
        self, session_date: str, summary: dict
    ) -> None:
        """
        Persist a session summary dict.

        Called by the runner at session end.  Upserts on ``session_date``.

        Args:
            session_date: ISO date string (``"YYYY-MM-DD"``).
            summary:      Output of ``FillTracker.session_summary()``.
        """
        assert self._conn is not None
        try:
            self._conn.execute(
                _UPSERT_SESSION,
                (
                    session_date,
                    summary.get("total_fills", 0),
                    summary.get("session_realised_pnl", 0.0),
                    summary.get("session_commission", 0.0),
                    summary.get("session_net_pnl", 0.0),
                    json.dumps(summary, default=str),
                ),
            )
        except sqlite3.Error:
            logger.exception(
                "trade_journal_session_summary_write_error",
                session_date=session_date,
            )

    # ------------------------------------------------------------------
    # Query interface (for PerformanceEngine and Dashboard)
    # ------------------------------------------------------------------

    def query_fills(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        symbol: Optional[str] = None,
        strategy_id: Optional[str] = None,
    ) -> list[dict]:
        """
        Query fills with optional filters.

        Args:
            start:       Start date ``"YYYY-MM-DD"`` (inclusive).
            end:         End date ``"YYYY-MM-DD"`` (inclusive).
            symbol:      Filter by symbol.
            strategy_id: Filter by strategy.

        Returns:
            List of fill row dicts.
        """
        assert self._conn is not None
        conditions: list[str] = []
        params: list[object] = []
        if start:
            conditions.append("session_date >= ?")
            params.append(start)
        if end:
            conditions.append("session_date <= ?")
            params.append(end)
        if symbol:
            conditions.append("symbol = ?")
            params.append(symbol)
        if strategy_id:
            conditions.append("strategy_id = ?")
            params.append(strategy_id)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM fills {where} ORDER BY fill_timestamp ASC;"
        cursor = self._conn.execute(sql, params)
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, row)) for row in cursor.fetchall()]

    def query_risk_events(
        self,
        start_ts: Optional[float] = None,
        end_ts: Optional[float] = None,
    ) -> list[dict]:
        """
        Query risk events within a timestamp range.

        Args:
            start_ts: Start UTC Unix timestamp.
            end_ts:   End UTC Unix timestamp.

        Returns:
            List of risk event row dicts.
        """
        assert self._conn is not None
        conditions: list[str] = []
        params: list[object] = []
        if start_ts is not None:
            conditions.append("tripped_at >= ?")
            params.append(start_ts)
        if end_ts is not None:
            conditions.append("tripped_at <= ?")
            params.append(end_ts)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT * FROM risk_events {where} ORDER BY tripped_at ASC;"
        cursor = self._conn.execute(sql, params)
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, row)) for row in cursor.fetchall()]

    def query_session_summaries(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> list[dict]:
        """
        Query session summaries.

        Returns:
            List of dicts with parsed ``summary_json``.
        """
        assert self._conn is not None
        conditions: list[str] = []
        params: list[object] = []
        if start:
            conditions.append("session_date >= ?")
            params.append(start)
        if end:
            conditions.append("session_date <= ?")
            params.append(end)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = (
            f"SELECT session_date, total_fills, session_net_pnl, "
            f"summary_json FROM session_summaries {where} "
            f"ORDER BY session_date ASC;"
        )
        cursor = self._conn.execute(sql, params)
        rows = []
        for row in cursor.fetchall():
            d = {
                "session_date": row[0],
                "total_fills": row[1],
                "session_net_pnl": row[2],
                "summary": json.loads(row[3]),
            }
            rows.append(d)
        return rows