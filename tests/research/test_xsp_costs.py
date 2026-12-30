"""The XSP cost recorder: when it measures, what counts as usable, and the verdict."""

import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from pm_agent.research import xsp_costs as xc
from pm_agent.scheduler import NY

WED = date(2026, 12, 16)


def at(h, m, day=WED):
    return datetime(day.year, day.month, day.day, h, m, tzinfo=NY)


def test_slots_on_a_normal_day():
    assert xc.slots(WED) == [at(10, 15), at(12, 30), at(15, 0)]


def test_slots_after_an_early_close_are_dropped():
    eve = date(2026, 12, 24)  # closes 13:00 ET
    assert xc.slots(eve) == [at(10, 15, eve), at(12, 30, eve)]


def test_no_slots_on_a_closed_day():
    assert xc.slots(date(2026, 12, 25)) == []


def test_next_slot_skips_done_ones_and_weekends():
    assert xc.next_slot(at(9, 0), set()) == at(10, 15)
    assert xc.next_slot(at(9, 0), {at(10, 15).isoformat()}) == at(12, 30)
    fri = date(2026, 12, 18)
    assert xc.next_slot(at(16, 0, fri), set()) == at(10, 15, date(2026, 12, 21))


def test_a_slot_stays_open_for_its_window():
    assert xc.next_slot(at(10, 15) + xc.WINDOW - timedelta(minutes=1), set()) == at(10, 15)
    assert xc.next_slot(at(10, 15) + xc.WINDOW, set()) == at(12, 30)


def leg(bid, ask):
    return SimpleNamespace(bid=bid, ask=ask)


def test_leg_costs_in_dollars():
    r = xc.leg_costs(leg(30.0, 30.2), leg(28.3, 28.4))
    assert r["usable"] is True
    assert r["slippage"] == pytest.approx(0.075)
    assert r["debit"] == pytest.approx(1.75)


@pytest.mark.parametrize("lo, hi", [
    (leg(None, 30.2), leg(28.3, 28.4)), (leg(30.0, float("nan")), leg(28.3, 28.4)),
    (leg(-1, -1), leg(28.3, 28.4)), (leg(30.0, 30.2), leg(28.5, 28.4))])
def test_one_sided_or_crossed_leg_is_unusable_not_free(lo, hi):
    r = xc.leg_costs(lo, hi)
    assert r["usable"] is False
    assert r["slippage"] is None


def rows(n_days, slip, *, usable=True):
    out, day = [], WED
    while n_days:
        ss = xc.slots(day)
        out += [{"slot": s.isoformat(), "usable": usable, "slippage": slip if usable else None,
                 "debit": 1.75 if usable else None, "open_interest": 40} for s in ss]
        n_days -= bool(ss)
        day += timedelta(days=1)
    return out


def test_sessions_counted_from_the_file():
    assert xc.sessions(rows(4, 0.05)) == 4


def test_report_verdicts():
    assert "PASS" in xc.report(rows(10, 0.05))
    assert "FAIL" in xc.report(rows(10, 0.07))
    assert "NOT ENOUGH DATA" in xc.report(rows(3, 0.05))


def test_report_counts_misses_and_needs_enough_usable_quotes():
    text = xc.report(rows(10, 0.05, usable=False))
    assert "0 of 29 usable" in text  # 24 December closes early: two slots, not three
    assert "NOT ENOUGH DATA" in text


def test_rows_survive_a_restart(tmp_path):
    p = tmp_path / "c.jsonl"
    r = rows(1, 0.05)
    for x in r:
        xc.append(p, x)
    assert xc.load(p) == r
    assert xc.load(tmp_path / "none.jsonl") == []


class StubIB:
    """Just enough of IB for ``measure``: one XSP chain, quotes that arrive late."""

    def __init__(self, strikes, quotes):
        self.strikes, self.quotes, self.cancelled = strikes, quotes, []

    async def qualifyContractsAsync(self, c):
        c.conId = 1
        return [c]

    async def reqTickersAsync(self, c):
        return [SimpleNamespace(last=float("nan"), close=689.4)]

    async def reqSecDefOptParamsAsync(self, *a):
        return [SimpleNamespace(exchange="SMART", expirations=["20270115", "20270319"])]

    async def reqContractDetailsAsync(self, c):
        assert c.lastTradeDateOrContractMonth == "20270319"
        return [SimpleNamespace(
            contract=SimpleNamespace(strike=k, tradingClass="XSP"), minTick=Decimal("0.01"),
            realExpirationDate="20270319", lastTradeTime="16:00") for k in self.strikes]

    def reqMktData(self, c, *a):
        bid, ask = self.quotes[c.strike]
        return SimpleNamespace(bid=bid, ask=ask, callOpenInterest=12.0)

    def cancelMktData(self, c):
        self.cancelled.append(c.strike)


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(xc, "QUOTE_WAIT_S", 0)


async def test_measure_prices_the_rules_contract(fast):
    ib = StubIB([687.0, 688.0, 691.0], {688.0: (30.0, 30.2), 691.0: (28.3, 28.4)})
    r = await xc.measure(ib, at(10, 15))
    assert (r["expiry"], r["days"], r["long"], r["short"]) == ("2027-03-19", 93, 688.0, 691.0)
    assert (r["usable"], r["slippage"], r["open_interest"]) == (True, 0.075, 12)
    assert ib.cancelled == [688.0, 691.0]
    assert json.loads(json.dumps(r))["min_tick"] == 0.01  # IB sends Decimals


async def test_measure_reports_a_missing_contract(fast):
    with pytest.raises(LookupError, match="strikes"):
        await xc.measure(StubIB([600.0, 700.0], {}), at(10, 15))


async def test_gateway_down_is_a_recorded_miss(monkeypatch):
    async def down():
        raise ConnectionRefusedError("gateway down")

    monkeypatch.setattr(xc, "_measure_once", down)
    r = await xc._fill_slot(at(10, 15, date(2020, 1, 2)))  # its window closed long ago
    assert r["usable"] is False
    assert "gateway down" in r["error"]
    assert r["slot"].startswith("2020-01-02T10:15")
