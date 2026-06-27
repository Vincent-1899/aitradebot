"""
strategies — intraday strategy layer (Phase 7).

Modules
───────
base_strategy       Abstract base class, OrderRequest, StrategyContext,
                    TradeIntent, and the shared in_no_entry_window utility.
momentum_strategy   Trend-following strategy active in TRENDING_* regimes.
mean_reversion_strategy  Mean-reversion strategy active in MEAN_REVERTING /
                    LOW_VOLATILITY regimes.
strategy_router     Routes SignalEvents, FeatureReadyEvents, and
                    RegimeUpdateEvents to registered strategies.
signal_aggregator   Thread-safe OrderRequest queue consumed by the Phase 8
                    risk layer.
"""