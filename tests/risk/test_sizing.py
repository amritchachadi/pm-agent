import math

import pytest

from pm_agent.config import Limits
from pm_agent.models import Instrument, ThesisMemo
from pm_agent.risk.sizing import size_trade

NAV = 5000.0
LIMITS = Limits()


def memo(expression="stock", entry=100.0, stop=95.0, mlpu=None, symbol="AAPL"):
    return ThesisMemo(
        symbol=symbol, thesis="t", priced_in="p", catalyst="c", horizon_days=10,
        expression=expression, entry=entry, stop=stop, max_loss_per_unit=mlpu,
        target=entry * 1.1, confidence="medium",
    )


STK = Instrument(kind="STK", symbol="AAPL")
SPREAD = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100)
MES = Instrument(kind="FUT", symbol="MES", multiplier=5, exchange="CME")


def test_stock_size_from_stop():
    r = size_trade(memo(), STK, NAV, LIMITS)
    assert (r.qty, r.max_loss_usd, r.exposure_usd, r.reason) == (10, 50.0, 1000.0, None)


def test_stock_capped_by_position_pct():
    r = size_trade(memo(entry=50, stop=49.5), STK, NAV, LIMITS)
    assert r.qty == 20
    assert r.exposure_usd == 1000.0
    assert r.max_loss_usd == pytest.approx(10.0)


def test_debit_spread_size():
    r = size_trade(memo("call_debit_spread", 1, None, 0.45), SPREAD, NAV, LIMITS)
    assert r.qty == 1
    assert r.max_loss_usd == pytest.approx(45.0)
    assert r.exposure_usd == pytest.approx(45.0)


def test_spread_too_expensive_zero():
    r = size_trade(memo("call_debit_spread", 1, None, 0.80), SPREAD, NAV, LIMITS)
    assert r.qty == 0
    assert r.reason == "risk per contract 80.00 > budget 50.00"


def test_micro_future_tight_stop():
    r = size_trade(memo("micro_future", 6000, 5990), MES, NAV, LIMITS)
    assert r.qty == 1
    assert r.max_loss_usd == 50.0


def test_micro_future_wide_stop_zero():
    r = size_trade(memo("micro_future", 6000, 5980), MES, NAV, LIMITS)
    assert r.qty == 0 and r.reason


def test_futures_capped_by_max_contracts():
    big = NAV * 10
    r = size_trade(memo("micro_future", 6000, 5990), MES, big, LIMITS)
    assert r.qty == 1  # raw 10, cap 1


@pytest.mark.parametrize("stop", [100.0, 105.0, None])
def test_stop_on_wrong_side_zero(stop):
    r = size_trade(memo(stop=stop), STK, NAV, LIMITS)
    assert r.qty == 0 and "stop" in r.reason


@pytest.mark.parametrize("mlpu", [None, 0, -1.0, float("nan")])
def test_option_bad_max_loss_zero(mlpu):
    r = size_trade(memo("long_call", 1, None, mlpu), SPREAD, NAV, LIMITS)
    assert r.qty == 0 and r.reason


@pytest.mark.parametrize("nav", [0.0, -5.0, float("nan"), float("inf")])
def test_bad_nav_zero(nav):
    r = size_trade(memo(), STK, nav, LIMITS)
    assert r.qty == 0 and r.reason and not math.isnan(r.max_loss_usd)


def test_nonfinite_entry_zero():
    r = size_trade(memo(entry=float("nan")), STK, NAV, LIMITS)
    assert r.qty == 0 and r.reason
