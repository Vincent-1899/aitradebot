"""Unit tests for BacktestClock."""

from __future__ import annotations

import time as real_time

import pytest

from intraday_bot.backtesting.backtest_clock import BacktestClock
from tests.conftest import BASE_TS


class TestBacktestClockBasic:
    def test_initial_time(self):
        clock = BacktestClock(initial_time=BASE_TS)
        assert clock.now() == BASE_TS

    def test_set_advances_time(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.set(BASE_TS + 60)
        assert clock.now() == BASE_TS + 60

    def test_set_equal_timestamp_is_allowed(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.set(BASE_TS)  # equal — must not raise
        assert clock.now() == BASE_TS

    def test_set_past_timestamp_raises(self):
        clock = BacktestClock(initial_time=BASE_TS)
        with pytest.raises(ValueError, match="non-monotonic"):
            clock.set(BASE_TS - 1)

    def test_set_unchecked_allows_backwards(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.set_unchecked(BASE_TS - 3600)
        assert clock.now() == BASE_TS - 3600

    def test_advance(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.advance(120)
        assert clock.now() == BASE_TS + 120


class TestBacktestClockInstall:
    def test_install_patches_time_time(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.install()
        try:
            assert real_time.time() == BASE_TS
        finally:
            clock.uninstall()

    def test_uninstall_restores_real_time(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.install()
        clock.uninstall()
        # Real time.time() should now return a value close to actual wall time
        assert real_time.time() > BASE_TS

    def test_double_install_raises(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.install()
        try:
            with pytest.raises(RuntimeError):
                clock.install()
        finally:
            clock.uninstall()

    def test_uninstall_idempotent(self):
        clock = BacktestClock(initial_time=BASE_TS)
        clock.uninstall()  # not installed — must not raise
        clock.uninstall()

    def test_context_manager(self):
        clock = BacktestClock(initial_time=BASE_TS)
        with clock:
            assert clock.is_installed
            assert real_time.time() == BASE_TS
        assert not clock.is_installed

    def test_context_manager_restores_on_exception(self):
        clock = BacktestClock(initial_time=BASE_TS)
        try:
            with clock:
                raise ValueError("test error")
        except ValueError:
            pass
        assert not clock.is_installed

    def test_set_while_installed_is_reflected(self):
        clock = BacktestClock(initial_time=BASE_TS)
        with clock:
            clock.set(BASE_TS + 300)
            assert real_time.time() == BASE_TS + 300