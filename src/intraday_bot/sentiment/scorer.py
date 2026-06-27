"""
SentimentScorer — financial news sentiment scoring with FinBERT and lexicon fallback.

Scores a ``RawNewsEvent`` on a continuous scale ∈ [-1.0, 1.0] where:
  -1.0 = maximally negative
   0.0 = neutral
  +1.0 = maximally positive

Two scoring backends:

1. FinBERT (primary, optional):
   ``ProsusAI/finbert`` is a BERT model fine-tuned on financial phrases.
   It classifies text into {positive, negative, neutral} with softmax
   probabilities.  The pipeline is instantiated with ``top_k=None``,
   which returns ALL class probabilities as a nested list:
       ``[[{"label": "positive", "score": 0.9}, ...]]``
   The continuous score is: score = P(positive) - P(negative).
   Confidence is ``max(P(positive), P(negative), P(neutral))``.

   Inference is CPU/GPU-bound (~50–200ms per article).  The scorer
   dispatches each inference call to a ``ThreadPoolExecutor`` worker and
   registers a done callback to deliver the result — the EventBus
   dispatch loop is never blocked.

2. Financial lexicon (fallback, always available):
   A curated word list of ~200 positive and ~200 negative financial terms
   produces a fast O(n_tokens) score.  Used when ``transformers`` is not
   installed, no GPU is available, or the user selects ``backend="lexicon"``.

Scored output: ``SentimentScore`` frozen dataclass.

Thread safety:
  ``SentimentScorer`` is not thread-safe for mutations (``load_model``,
  ``set_backend``).  All mutations must occur before ``register()`` is
  called.  Inference workers only read model state — safe under the GIL
  for attribute access, and safe for PyTorch/TensorFlow inference.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import RawNewsEvent, Topic

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional transformer imports
# ---------------------------------------------------------------------------

try:
    from transformers import pipeline as _hf_pipeline  # type: ignore[import]
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _hf_pipeline = None  # type: ignore[assignment]
    _TRANSFORMERS_AVAILABLE = False
    logger.info("transformers_not_available_using_lexicon_scorer")

# ---------------------------------------------------------------------------
# SentimentScore dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SentimentScore:
    """
    Immutable sentiment scoring result for a single news item.

    Attributes:
        event_id:    SHA-256 hex digest (first 16 chars) of the source article.
                     Computed from headline + published_at + source.
                     Used for deduplication in the aggregator.
        tickers:     Ticker symbols this score applies to.
        score:       Sentiment score ∈ [-1.0, 1.0].
        confidence:  Model/lexicon confidence ∈ [0.0, 1.0].
        backend:     ``"finbert"``, ``"lexicon"``, or ``"lexicon_fallback"``.
        scored_at:   Unix timestamp (seconds) when scoring completed.
        headline:    Original headline text (stored for audit trail).
    """
    event_id: str
    tickers: tuple[str, ...]
    score: float
    confidence: float
    backend: str
    scored_at: float
    headline: str


# ---------------------------------------------------------------------------
# Financial lexicon (fallback)
# ---------------------------------------------------------------------------

_POSITIVE_TERMS: frozenset[str] = frozenset({
    "beat", "beats", "exceeded", "exceeds", "surpassed", "outperformed",
    "record", "record-high", "record-breaking", "growth", "grew", "growing",
    "profit", "profitable", "profitability", "earnings", "gain", "gains",
    "surge", "surged", "surging", "rally", "rallied", "rallying",
    "upgrade", "upgraded", "upgrades", "buy", "overweight", "outperform",
    "strong", "strength", "robust", "solid", "positive", "optimistic",
    "upside", "upbeat", "improved", "improvement", "recovery", "recovered",
    "expansion", "expanding", "accelerating", "acceleration", "milestone",
    "breakthrough", "innovation", "partnership", "contract", "won", "awarded",
    "raised", "raise", "increase", "increased", "increasing", "higher",
    "above", "ahead", "guidance", "dividend", "buyback",
    "acquisition", "merger", "deal", "approved", "approval", "cleared",
    "launched", "launch", "momentum", "confident", "confidence", "bullish",
    "opportunity", "new product", "market share", "leadership",
})

_NEGATIVE_TERMS: frozenset[str] = frozenset({
    "miss", "missed", "misses", "disappointing", "disappointed",
    "disappoints", "below", "shortfall", "underperformed",
    "downgrade", "downgraded", "downgrades", "sell", "underweight",
    "underperform", "weak", "weakness", "decline", "declined", "declining",
    "loss", "losses", "losing", "deficit", "negative", "pessimistic",
    "downside", "lowered", "lower", "cut", "cuts", "reduced", "reduction",
    "decreased", "decrease", "falling", "fell", "slump", "slumped",
    "plunge", "plunged", "crash", "crashed", "collapse", "collapsed",
    "warning", "warned", "risk", "risks", "concern", "concerns", "uncertain",
    "uncertainty", "headwind", "headwinds", "delay", "delayed", "cancelled",
    "rejected", "failed", "failure", "investigation", "lawsuit", "charged",
    "fine", "penalty", "fraud", "recall", "breach", "hack", "cyberattack",
    "layoff", "layoffs", "restructuring", "bankruptcy", "default", "debt",
    "pressure", "bearish", "overvalued", "bubble",
})

_STRONG_POSITIVE_PHRASES: tuple[str, ...] = (
    "record profit", "blowout", "massive beat", "exceptional", "outstanding",
    "accelerating growth", "explosive growth",
)

_STRONG_NEGATIVE_PHRASES: tuple[str, ...] = (
    "bankruptcy", "fraud", "accounting scandal", "massive miss", "blowout loss",
    "emergency", "halted", "suspended trading", "delisted",
)


def _tokenise(text: str) -> list[str]:
    """Lowercase and split *text* into word tokens."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def _lexicon_score(text: str) -> tuple[float, float]:
    """
    Score *text* using the financial term lexicon.

    Returns:
        ``(score ∈ [-1, 1], confidence ∈ [0, 1])``

    Score formula:
        raw = (n_positive - n_negative) / max(n_total_matched, 1)
        score = tanh(raw * 2)   # soft-saturating to [-1, 1]
        confidence = min(n_matched / 5, 1.0)  # saturates at 5 matches
    """
    lower = text.lower()
    tokens = _tokenise(text)
    token_set = set(tokens)

    strong_pos = sum(1 for phrase in _STRONG_POSITIVE_PHRASES if phrase in lower)
    strong_neg = sum(1 for phrase in _STRONG_NEGATIVE_PHRASES if phrase in lower)

    pos_count = len(token_set & _POSITIVE_TERMS) + strong_pos * 2
    neg_count = len(token_set & _NEGATIVE_TERMS) + strong_neg * 2
    total = pos_count + neg_count

    if total == 0:
        return 0.0, 0.1  # neutral, low confidence

    raw = (pos_count - neg_count) / total
    score = math.tanh(raw * 2.0)
    confidence = min(total / 5.0, 1.0)
    return round(score, 4), round(confidence, 4)


def _news_event_id(event: RawNewsEvent) -> str:
    """Compute a stable SHA-256 ID for *event* for deduplication."""
    key = f"{event.headline}|{event.published_at.isoformat()}|{event.source}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# SentimentScorer
# ---------------------------------------------------------------------------


class SentimentScorer:
    """
    Financial news sentiment scorer.

    Subscribes to ``Topic.RAW_NEWS`` and scores each incoming article.
    Scoring results are delivered to all registered ``on_scored`` callbacks.

    Args:
        event_bus:   Shared ``EventBus``.
        backend:     ``"finbert"`` — use FinBERT if available, else lexicon.
                     ``"lexicon"`` — always use lexicon.
        model_name:  HuggingFace model identifier.
        device:      PyTorch device string: ``"cpu"``, ``"cuda"``, ``"mps"``.
                     ``None`` → auto-detect.
        max_workers: Thread pool size for async FinBERT inference.
        max_length:  Maximum token length for the transformer.
        score_body:  If ``True``, score headline + first 256 chars of body.
    """

    def __init__(
        self,
        event_bus: EventBus,
        backend: str = "finbert",
        model_name: str = "ProsusAI/finbert",
        device: Optional[str] = None,
        max_workers: int = 2,
        max_length: int = 128,
        score_body: bool = False,
    ) -> None:
        self._bus = event_bus
        self._backend = backend
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._score_body = score_body
        self._pipeline = None
        self._active_backend: str = "lexicon"
        self._callbacks: list[Callable[[SentimentScore], None]] = []
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="finbert_worker",
        )

        if backend == "finbert" and _TRANSFORMERS_AVAILABLE:
            self._try_load_model()
        else:
            logger.info(
                "sentiment_scorer_using_lexicon",
                requested_backend=backend,
                transformers_available=_TRANSFORMERS_AVAILABLE,
            )

    def _try_load_model(self) -> None:
        """Attempt to load the FinBERT pipeline. Falls back to lexicon on failure."""
        try:
            import torch  # type: ignore[import]

            if self._device is None:
                if torch.cuda.is_available():
                    device_id: int | str = 0
                elif (
                    hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                ):
                    device_id = "mps"
                else:
                    device_id = -1  # CPU in HuggingFace convention
            else:
                device_id = self._device

            self._pipeline = _hf_pipeline(
                task="text-classification",
                model=self._model_name,
                device=device_id,
                max_length=self._max_length,
                truncation=True,
                top_k=None,  # returns nested list: [[{"label": ..., "score": ...}, ...]]
            )
            self._active_backend = "finbert"
            logger.info(
                "finbert_model_loaded",
                model=self._model_name,
                device=device_id,
            )
        except Exception:
            logger.warning(
                "finbert_load_failed_falling_back_to_lexicon",
                model=self._model_name,
                exc_info=True,
            )
            self._pipeline = None
            self._active_backend = "lexicon"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def register(self) -> None:
        """Subscribe to ``Topic.RAW_NEWS`` on the ``EventBus``."""
        self._bus.subscribe(Topic.RAW_NEWS, self._handle_news)
        logger.info("sentiment_scorer_registered", backend=self._active_backend)

    def unregister(self) -> None:
        """Unsubscribe from the ``EventBus``."""
        self._bus.unsubscribe(Topic.RAW_NEWS, self._handle_news)
        logger.info("sentiment_scorer_unregistered")

    def on_scored(self, callback: Callable[[SentimentScore], None]) -> None:
        """
        Register a callback to receive ``SentimentScore`` objects.

        Callbacks are invoked from the bus dispatch thread (lexicon) or
        from a ThreadPoolExecutor worker thread (FinBERT).
        Callbacks must be thread-safe.
        """
        self._callbacks.append(callback)

    def shutdown(self) -> None:
        """Shut down the thread pool executor gracefully."""
        self._executor.shutdown(wait=True)
        logger.info("sentiment_scorer_executor_shutdown")

    # ------------------------------------------------------------------
    # Handler
    # ------------------------------------------------------------------

    def _handle_news(self, event: RawNewsEvent) -> None:
        """
        Synchronous bus handler.

        FinBERT path: submits inference to the thread pool; returns immediately.
        Lexicon path: scores synchronously (< 1ms) and delivers inline.
        """
        if self._active_backend == "finbert" and self._pipeline is not None:
            event_id = _news_event_id(event)
            text = self._build_text(event)
            future = self._executor.submit(
                self._score_finbert, event_id, event.tickers, text
            )
            future.add_done_callback(self._on_finbert_done)
        else:
            self._score_and_deliver_lexicon(event)

    def _build_text(self, event: RawNewsEvent) -> str:
        """Construct the text to score from the event."""
        body = getattr(event, "body", None)
        if self._score_body and body:
            return event.headline + " " + body[:256]
        return event.headline

    def _score_finbert(
        self,
        event_id: str,
        tickers: list[str],
        text: str,
    ) -> SentimentScore:
        """
        Run FinBERT inference in a worker thread.

        ``pipeline(text)`` with ``top_k=None`` returns:
            ``[[{"label": "positive", "score": 0.9}, {"label": "negative", ...}, ...]]``
        i.e. a list of length 1, whose single element is a list of class dicts.

        Score:      P(positive) - P(negative)
        Confidence: max(P(positive), P(negative), P(neutral))
        """
        try:
            raw_output = self._pipeline(text)

            # top_k=None always returns a nested list: outer[0] = list of label dicts
            label_dicts: list[dict] = raw_output[0]
            probs: dict[str, float] = {
                d["label"].lower(): float(d["score"])
                for d in label_dicts
            }

            p_pos = probs.get("positive", 0.0)
            p_neg = probs.get("negative", 0.0)
            p_neu = probs.get("neutral", max(0.0, 1.0 - p_pos - p_neg))

            score = round(p_pos - p_neg, 4)
            confidence = round(max(p_pos, p_neg, p_neu), 4)
            backend = "finbert"

        except Exception:
            logger.exception(
                "finbert_inference_error",
                event_id=event_id,
                text_preview=text[:80],
            )
            score, confidence = _lexicon_score(text)
            backend = "lexicon_fallback"

        return SentimentScore(
            event_id=event_id,
            tickers=tuple(tickers),
            score=score,
            confidence=confidence,
            backend=backend,
            scored_at=time.time(),
            headline=text,
        )

    def _on_finbert_done(
        self, future: concurrent.futures.Future
    ) -> None:
        """
        Thread pool done callback — delivers the scored result to all callbacks.

        Called from the worker thread after FinBERT inference completes.
        All registered callbacks must be thread-safe.
        """
        try:
            scored: SentimentScore = future.result()
            self._deliver(scored)
        except Exception:
            logger.exception("finbert_done_callback_error")

    def _score_and_deliver_lexicon(self, event: RawNewsEvent) -> None:
        """Score *event* synchronously with the lexicon and deliver."""
        event_id = _news_event_id(event)
        text = self._build_text(event)
        score, confidence = _lexicon_score(text)
        scored = SentimentScore(
            event_id=event_id,
            tickers=tuple(event.tickers),
            score=score,
            confidence=confidence,
            backend="lexicon",
            scored_at=time.time(),
            headline=event.headline,
        )
        self._deliver(scored)

    def _deliver(self, scored: SentimentScore) -> None:
        """Invoke all registered callbacks with *scored*."""
        for cb in self._callbacks:
            try:
                cb(scored)
            except Exception:
                logger.exception(
                    "sentiment_score_callback_error",
                    event_id=scored.event_id,
                )

    # ------------------------------------------------------------------
    # Direct scoring — backtest / testing use
    # ------------------------------------------------------------------

    def score_text(
        self,
        text: str,
        tickers: Optional[list[str]] = None,
    ) -> SentimentScore:
        """
        Score *text* synchronously regardless of the current backend.

        Useful in backtesting where news events are replayed without the
        bus.  Uses FinBERT if loaded and available, otherwise lexicon.

        Args:
            text:    Headline or combined headline+body text.
            tickers: Optional list of ticker symbols to attach.

        Returns:
            ``SentimentScore`` instance.
        """
        tickers = tickers or []
        event_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

        if self._active_backend == "finbert" and self._pipeline is not None:
            return self._score_finbert(event_id, tickers, text)

        score, confidence = _lexicon_score(text)
        return SentimentScore(
            event_id=event_id,
            tickers=tuple(tickers),
            score=score,
            confidence=confidence,
            backend="lexicon",
            scored_at=time.time(),
            headline=text,
        )

    @property
    def active_backend(self) -> str:
        """Return the currently active scoring backend."""
        return self._active_backend