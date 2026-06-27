"""
NewsFilter — pre-scoring news quality and relevance filter.

Filters incoming ``RawNewsEvent`` objects before they reach the
``SentimentScorer``.  The filter chain runs synchronously in the bus
dispatch loop and rejects articles that would waste model inference time
or corrupt the sentiment aggregate.

Filter chain (applied in order — first rejection wins):

  1. Staleness:       Rejects articles older than ``max_age_seconds``
                      relative to the ingestion timestamp.
  2. Symbol relevance: If ``tracked_symbols`` is set, rejects articles
                       with no overlap with the tracked universe.
                       Articles with empty ``tickers`` pass only if
                       ``allow_untagged=True``.
  3. Source blocklist: Rejects articles from configured low-quality sources.
  4. Headline length:  Rejects headlines shorter than ``min_headline_chars``.
  5. Deduplication:    Rejects articles whose normalised headline fingerprint
                       was seen within ``dedup_window_seconds``.  The dedup
                       store is pruned before each check (not inside
                       ``_is_duplicate`` — see note below).
  6. Keyword blocklist: Rejects headlines matching any blocked substring.

Deduplication note:
  Pruning of expired entries and the duplicate check are separated into
  ``_prune_dedup(now)`` and ``_is_duplicate(fp)`` respectively.  Both are
  called from ``accept()`` in order, which keeps side-effects explicit and
  makes the methods individually testable.

Thread safety:
  ``accept()`` is called synchronously from the bus dispatch loop — single-
  threaded by design.  The dedup store is not protected by a lock.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from typing import Callable, Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import RawNewsEvent, Topic

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_MAX_AGE_SECONDS: float = 600.0
_DEFAULT_DEDUP_WINDOW: float = 300.0
_DEFAULT_MIN_HEADLINE_CHARS: int = 10
_DEFAULT_MAX_DEDUP_ENTRIES: int = 2000

_DEFAULT_HEADLINE_BLOCKLIST: frozenset[str] = frozenset({
    "ex-dividend",
    "going ex-dividend",
    "dividend date",
    "shares outstanding",
    "form 4",
    "insider transaction",
    "scheduled maintenance",
    "trading halt resumed",
})

_DEFAULT_SOURCE_BLOCKLIST: frozenset[str] = frozenset()


def _normalise_headline(headline: str) -> str:
    """Lowercase, strip punctuation and extra whitespace for fingerprinting."""
    normalised = re.sub(r"[^\w\s]", "", headline.lower())
    return re.sub(r"\s+", " ", normalised).strip()


def _fingerprint(headline: str) -> str:
    """SHA-256 hex digest of the normalised headline (first 16 chars)."""
    return hashlib.sha256(
        _normalise_headline(headline).encode("utf-8")
    ).hexdigest()[:16]


class NewsFilter:
    """
    Pre-scoring news quality and relevance filter.

    Can be used in two modes:

    Mode 1 — Bus-integrated (``register()``):
        Subscribes to ``Topic.RAW_NEWS``.  Accepted articles are forwarded
        to all callbacks registered via ``on_accepted()``.

    Mode 2 — Direct (``accept(event)``):
        Caller invokes ``accept()`` synchronously.  Used in backtesting.

    Args:
        event_bus:            Shared ``EventBus``.
        tracked_symbols:      Set of normalised tickers to track.
                              ``None`` means accept all symbols.
        max_age_seconds:      Maximum article age in seconds.
        dedup_window_seconds: Window within which duplicate headlines are
                              rejected.
        min_headline_chars:   Minimum headline length in characters.
        allow_untagged:       If ``True``, accept articles with no tickers.
        source_blocklist:     Source identifiers to reject (case-insensitive).
        headline_blocklist:   Headline substrings to reject (case-insensitive).
    """

    def __init__(
        self,
        event_bus: EventBus,
        tracked_symbols: Optional[set[str]] = None,
        max_age_seconds: float = _DEFAULT_MAX_AGE_SECONDS,
        dedup_window_seconds: float = _DEFAULT_DEDUP_WINDOW,
        min_headline_chars: int = _DEFAULT_MIN_HEADLINE_CHARS,
        allow_untagged: bool = False,
        source_blocklist: frozenset[str] = _DEFAULT_SOURCE_BLOCKLIST,
        headline_blocklist: frozenset[str] = _DEFAULT_HEADLINE_BLOCKLIST,
    ) -> None:
        self._bus = event_bus
        self._tracked: Optional[frozenset[str]] = (
            frozenset(tracked_symbols) if tracked_symbols is not None else None
        )
        self._max_age = max_age_seconds
        self._dedup_window = dedup_window_seconds
        self._min_headline_chars = min_headline_chars
        self._allow_untagged = allow_untagged
        self._source_blocklist = frozenset(s.lower() for s in source_blocklist)
        self._headline_blocklist = frozenset(s.lower() for s in headline_blocklist)
        self._callbacks: list[Callable[[RawNewsEvent], None]] = []

        # Dedup store: ordered deque of (fingerprint, timestamp) pairs.
        # Bounded to prevent unbounded memory growth in long sessions.
        # Pruning and lookup are separated — see ``_prune_dedup`` and
        # ``_is_duplicate``.
        self._dedup_store: deque[tuple[str, float]] = deque(
            maxlen=_DEFAULT_MAX_DEDUP_ENTRIES
        )

        # Session metrics
        self._accepted: int = 0
        self._rejected: int = 0
        self._rejection_reasons: dict[str, int] = {}

        logger.info(
            "news_filter_created",
            tracked_symbols=len(tracked_symbols) if tracked_symbols else "all",
            max_age_seconds=max_age_seconds,
            dedup_window_seconds=dedup_window_seconds,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def register(self) -> None:
        """Subscribe to ``Topic.RAW_NEWS`` on the ``EventBus``."""
        self._bus.subscribe(Topic.RAW_NEWS, self._handle_news)
        logger.info("news_filter_registered")

    def unregister(self) -> None:
        """Unsubscribe from the ``EventBus``."""
        self._bus.unsubscribe(Topic.RAW_NEWS, self._handle_news)
        logger.info("news_filter_unregistered")

    def on_accepted(self, callback: Callable[[RawNewsEvent], None]) -> None:
        """
        Register a callback to receive accepted ``RawNewsEvent`` objects.

        Typically wired to ``SentimentScorer._handle_news`` so the scorer
        only receives pre-filtered events.

        Args:
            callback: Callable accepting a single ``RawNewsEvent`` argument.
        """
        self._callbacks.append(callback)

    # ------------------------------------------------------------------
    # Filter chain
    # ------------------------------------------------------------------

    def accept(self, event: RawNewsEvent) -> bool:
        """
        Run the full filter chain on *event*.

        Side effects:
          - On pass: appends the article's fingerprint to the dedup store.
          - Always: prunes expired entries from the dedup store.

        Args:
            event: Incoming ``RawNewsEvent``.

        Returns:
            ``True`` if the article passes all filters.
        """
        now = time.time()

        # 1. Staleness
        ingested_ts = event.ingested_at.timestamp()
        if (now - ingested_ts) > self._max_age:
            self._reject("stale", event)
            return False

        # 2. Symbol relevance
        if self._tracked is not None:
            if not event.tickers:
                if not self._allow_untagged:
                    self._reject("no_tickers", event)
                    return False
            elif not (set(event.tickers) & self._tracked):
                self._reject("irrelevant_tickers", event)
                return False

        # 3. Source blocklist
        if event.source.lower() in self._source_blocklist:
            self._reject("blocked_source", event)
            return False

        # 4. Headline length
        if len(event.headline.strip()) < self._min_headline_chars:
            self._reject("headline_too_short", event)
            return False

        # 5. Deduplication — prune expired entries first, then check
        fp = _fingerprint(event.headline)
        self._prune_dedup(now)
        if self._is_duplicate(fp):
            self._reject("duplicate", event)
            return False
        self._dedup_store.append((fp, now))

        # 6. Keyword blocklist
        headline_lower = event.headline.lower()
        for blocked in self._headline_blocklist:
            if blocked in headline_lower:
                self._reject("blocked_keyword", event)
                return False

        self._accepted += 1
        return True

    def _prune_dedup(self, now: float) -> None:
        """
        Remove expired entries from the dedup store.

        Entries older than ``_dedup_window`` seconds are discarded.
        The deque is ordered by insertion time (oldest first), so we only
        need to pop from the left until a non-expired entry is found.

        Separated from ``_is_duplicate`` so that side-effect-free duplicate
        checking and expiry pruning can be tested and reasoned about
        independently.
        """
        cutoff = now - self._dedup_window
        while self._dedup_store and self._dedup_store[0][1] < cutoff:
            self._dedup_store.popleft()

    def _is_duplicate(self, fingerprint: str) -> bool:
        """
        Check if *fingerprint* exists in the current (already-pruned) dedup
        store.  Pure read — does not modify state.

        Must be called after ``_prune_dedup`` for accurate results.
        """
        return any(fp == fingerprint for fp, _ in self._dedup_store)

    def _reject(self, reason: str, event: RawNewsEvent) -> None:
        """Log rejection and update counters."""
        self._rejected += 1
        self._rejection_reasons[reason] = (
            self._rejection_reasons.get(reason, 0) + 1
        )
        logger.debug(
            "news_filtered_out",
            reason=reason,
            source=event.source,
            tickers=event.tickers,
            headline=event.headline[:60],
        )

    # ------------------------------------------------------------------
    # Bus handler
    # ------------------------------------------------------------------

    def _handle_news(self, event: RawNewsEvent) -> None:
        """Filter and forward accepted articles to registered callbacks."""
        if self.accept(event):
            for cb in self._callbacks:
                try:
                    cb(event)
                except Exception:
                    logger.exception(
                        "news_filter_callback_error",
                        headline=event.headline[:60],
                    )

    # ------------------------------------------------------------------
    # Symbol tracking updates
    # ------------------------------------------------------------------

    def add_symbol(self, symbol: str) -> None:
        """Add *symbol* to the tracked universe at runtime."""
        if self._tracked is not None:
            self._tracked = self._tracked | {symbol}

    def remove_symbol(self, symbol: str) -> None:
        """Remove *symbol* from the tracked universe at runtime."""
        if self._tracked is not None:
            self._tracked = self._tracked - {symbol}

    def set_symbols(self, symbols: set[str]) -> None:
        """Replace the tracked universe with *symbols*."""
        self._tracked = frozenset(symbols)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @property
    def accepted_count(self) -> int:
        """Total articles accepted since creation or last ``reset_metrics()``."""
        return self._accepted

    @property
    def rejected_count(self) -> int:
        """Total articles rejected since creation or last ``reset_metrics()``."""
        return self._rejected

    @property
    def rejection_breakdown(self) -> dict[str, int]:
        """Per-reason rejection counts."""
        return dict(self._rejection_reasons)

    def reset_metrics(self) -> None:
        """Reset acceptance/rejection counters.  Called at session open."""
        self._accepted = 0
        self._rejected = 0
        self._rejection_reasons.clear()

    def reset_dedup(self) -> None:
        """Clear the dedup store.  Called at session open."""
        self._dedup_store.clear()