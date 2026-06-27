"""
signals — ML signal modeling and scoring package.

Public surface for Phase 7 strategy modules:

    from intraday_bot.signals.base_model import SignalEvent, SignalDirection
    from intraday_bot.signals.ensemble_scorer import EnsembleScorer
    from intraday_bot.signals.model_registry import ModelRegistry

Phase 7 note — SignalDirection.FLAT handling:
    The EnsembleScorer publishes a SignalEvent on Topic.SIGNAL only when it
    has produced a scored result (even if the direction is FLAT).  It returns
    None (and publishes nothing) when warm-up is incomplete, the registry has
    no active models, or total_weight is zero.

    Strategy modules MUST treat SignalDirection.FLAT as a valid, non-error
    state.  It means the ensemble scored the bar but found insufficient
    directional conviction.  Strategies may use FLAT signals to:
      - Hold current position unchanged.
      - Trigger early exit from an existing position if confidence was
        previously high and has dropped below min_confidence.
      - Log the signal for post-session performance analysis.

    A FLAT signal is NOT an error. Do not raise or log a warning on FLAT.
"""