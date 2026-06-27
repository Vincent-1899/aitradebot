"""
execution — Phase 9 execution layer.

Modules
───────
order_router        Abstract ``OrderRouter`` interface and routing contract.
order_manager       Order lifecycle state machine (PENDING → FILLED/CANCELLED).
slippage_model      Slippage estimation utilities for paper and live trading.
fill_tracker        Execution-side position and fill state tracker for reporting.
brokers/
  paper_broker      Bar-based paper trading and backtest fill simulator.
"""