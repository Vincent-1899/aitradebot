"""
FeatureStore — in-process rolling feature window store.

Maintains a bounded ring buffer of computed feature vectors per
``(symbol, Resolution)`` pair.  The buffer is backed by a
``collections.deque`` of ``pd.Series`` objects, assembled into a
``pd.DataFrame`` on demand.

Primary interface used by EnsembleScorer (Phase 6):
  - ``get(symbol, resolution, n)``         → ``pd.DataFrame``  (shape [n, F])
  - ``warmup_ready(symbol, resolution, n)``→ ``bool``

Legacy interface (used by Phase 3 internal callers):
  - ``get_window(symbol, n, resolution)``  → ``pd.DataFrame``  (same result,
                                             different argument order)
  Both names are supported simultaneously for backward compatibility.

Thread safety:
  ``append()`` and reads are protected by a per-key ``threading.Lock``.
  The global key-creation path is protected by ``_global_lock``.

Buffer sizing:
  ``max_bars`` controls the maximum number of bars retained per
  ``(symbol, resolution)`` pair.  Default 2000 (sufficient for a full
  intraday session at 1-minute resolution).
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Optional

import pandas as pd
import structlog

from intraday_bot.core.events import Resolution

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_MAX_BARS: int = 2000


class FeatureStore:
    """
    Rolling feature window store, keyed by ``(symbol, Resolution)``.

    Args:
        max_bars: Maximum number of bars to retain per key.
    """

    def __init__(self, max_bars: int = _DEFAULT_MAX_BARS) -> None:
        self._max_bars = max_bars
        # key → deque of pd.Series (each Series = one bar's features)
        self._buffers: dict[tuple[str, Resolution], deque] = {}
        self._locks: dict[tuple[str, Resolution], threading.Lock] = {}
        self._global_lock = threading.Lock()
        logger.info("feature_store_created", max_bars=max_bars)

    # ------------------------------------------------------------------
    # Write interface
    # ------------------------------------------------------------------

    def append(
        self,
        symbol: str,
        resolution: Resolution,
        features: pd.Series,
    ) -> None:
        """
        Append a feature vector (one bar's computed features) to the store.

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            features:   ``pd.Series`` where the index is feature column names
                        and values are computed feature scalars.
        """
        key = (symbol, resolution)
        buf, lock = self._get_or_create(key)

        with lock:
            buf.append(features)

        logger.debug(
            "feature_store_appended",
            symbol=symbol,
            resolution=resolution.value,
            n_features=len(features),
            buffer_len=len(buf),
        )

    # ------------------------------------------------------------------
    # Primary read interface (EnsembleScorer / Phase 6+)
    # ------------------------------------------------------------------

    def get(
        self,
        symbol: str,
        resolution: Resolution,
        n: int,
    ) -> pd.DataFrame:
        """
        Return the last *n* bars as a ``pd.DataFrame`` of shape ``[n, F]``.

        If fewer than *n* bars are available, returns all available bars
        (the caller should check ``warmup_ready()`` beforehand if a minimum
        is required).

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            n:          Number of recent bars to retrieve.

        Returns:
            ``pd.DataFrame`` with feature columns.  Empty DataFrame if no
            data is available for this ``(symbol, resolution)`` pair.
        """
        return self.get_window(symbol, n, resolution)

    def warmup_ready(
        self,
        symbol: str,
        resolution: Resolution,
        n: int,
    ) -> bool:
        """
        Return ``True`` if at least *n* bars are available for
        ``(symbol, resolution)``.

        Used by ``EnsembleScorer`` to suppress signals during warm-up.

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            n:          Minimum bar count required.

        Returns:
            ``True`` if ``len(buffer) >= n``.
        """
        key = (symbol, resolution)
        with self._global_lock:
            buf = self._buffers.get(key)

        if buf is None:
            return False

        lock = self._locks[key]
        with lock:
            return len(buf) >= n

    # ------------------------------------------------------------------
    # Legacy read interface (Phase 3 internal callers)
    # ------------------------------------------------------------------

    def get_window(
        self,
        symbol: str,
        n: int,
        resolution: Resolution,
    ) -> pd.DataFrame:
        """
        Return the last *n* bars as a ``pd.DataFrame``.

        Legacy method with argument order ``(symbol, n, resolution)``
        used by Phase 3 internal callers.  Prefer ``get(symbol,
        resolution, n)`` in new code (Phase 6+).

        Returns an empty ``pd.DataFrame`` if no data is available.
        """
        key = (symbol, resolution)

        with self._global_lock:
            buf = self._buffers.get(key)

        if buf is None:
            return pd.DataFrame()

        lock = self._locks[key]
        with lock:
            snapshot = list(buf)

        if not snapshot:
            return pd.DataFrame()

        rows = snapshot[-n:] if len(snapshot) >= n else snapshot
        return pd.DataFrame(rows).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def bar_count(self, symbol: str, resolution: Resolution) -> int:
        """Return the number of bars currently buffered for ``(symbol, resolution)``."""
        key = (symbol, resolution)
        with self._global_lock:
            buf = self._buffers.get(key)
        if buf is None:
            return 0
        lock = self._locks[key]
        with lock:
            return len(buf)

    def clear(self, symbol: str, resolution: Resolution) -> None:
        """Clear the buffer for ``(symbol, resolution)``. Used in backtesting."""
        key = (symbol, resolution)
        with self._global_lock:
            buf = self._buffers.get(key)
        if buf is None:
            return
        lock = self._locks[key]
        with lock:
            buf.clear()
        logger.info(
            "feature_store_cleared",
            symbol=symbol,
            resolution=resolution.value,
        )

    def clear_all(self) -> None:
        """Clear all buffers. Used between backtest runs."""
        with self._global_lock:
            keys = list(self._buffers.keys())
        for key in keys:
            lock = self._locks[key]
            with lock:
                self._buffers[key].clear()
        logger.info("feature_store_all_cleared")

    def available_symbols(self, resolution: Resolution) -> list[str]:
        """Return all symbols that have data at *resolution*."""
        with self._global_lock:
            return [sym for sym, res in self._buffers if res == resolution]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_or_create(
        self,
        key: tuple[str, Resolution],
    ) -> tuple[deque, threading.Lock]:
        """Return the buffer and lock for *key*, creating them if needed."""
        with self._global_lock:
            if key not in self._buffers:
                self._buffers[key] = deque(maxlen=self._max_bars)
                self._locks[key] = threading.Lock()
                logger.debug(
                    "feature_store_key_created",
                    symbol=key[0],
                    resolution=key[1].value,
                    max_bars=self._max_bars,
                )
            return self._buffers[key], self._locks[key]