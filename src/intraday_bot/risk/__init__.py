"""
risk — Phase 8 risk management layer.

Modules
───────
session_guard           Enforces strict intraday-only constraints and
                        flat-by-close logic.
position_sizer          Fixed-fractional position sizing with confidence
                        scaling and ATR stop guard.
portfolio_risk_manager  Per-symbol and portfolio-level notional exposure
                        controls.
drawdown_breaker        Intraday P&L monitor that halts new entries on
                        threshold breach.
pre_trade_gate          Composite pre-trade gate — assembles all risk checks
                        into a single approval / rejection flow.  Produces
                        ``ApprovedOrder`` objects for the Phase 9 execution
                        layer.
"""