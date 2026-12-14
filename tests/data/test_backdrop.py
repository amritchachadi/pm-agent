from datetime import date

import pytest

from pm_agent.data.backdrop import build_backdrop
from tests.bars import make_bars, trend
from tests.fakes import FakeBroker

TODAY = date(2026, 12, 8)


async def _no_econ(today):
    return ["FOMC decision"]


async def _no_earn(symbols, today):
    return {"AAA": date(2026, 12, 10)}


def _broker():
    fb = FakeBroker()
    fb.set_bars("SPY", make_bars(trend(260, 0.001, 500)))
    fb.set_index_bars("VIX", make_bars([15.0] * 20 + [18.5]))
    fb.set_index_bars("TNX", make_bars([42.0, 43.5]))
    return fb


async def test_breadth_pct():
    fb = _broker()
    for s, d in (("A", 0.003), ("B", 0.003), ("C", 0.003), ("D", -0.003)):
        fb.set_bars(s, make_bars(trend(260, d)))
    bd = await build_backdrop(fb, ["A", "B", "C", "D"], TODAY,
                              econ_fn=_no_econ, earnings_fn=_no_earn)
    assert bd.breadth_above_ma50_pct == pytest.approx(75.0)
    assert bd.vix == 18.5 and bd.us10y == pytest.approx(4.35)
    assert bd.us2y is None and bd.dxy is None
    assert bd.spx_close > bd.spx_ma50 > bd.spx_ma200
    assert bd.econ_events == ["FOMC decision"]
    assert bd.earnings == {"AAA": date(2026, 12, 10)}


async def test_backdrop_survives_missing_vix():
    fb = _broker()
    fb.index_bar_frames.pop("VIX")  # empty frame
    bd = await build_backdrop(fb, [], TODAY, econ_fn=_no_econ, earnings_fn=_no_earn)
    assert bd.vix is None and bd.us10y is not None


async def test_backdrop_survives_raising_broker_and_calendars():
    class Boom(FakeBroker):
        async def bars(self, symbol, days, kind="STK"):
            if kind == "IND":
                raise TimeoutError("no index data")
            return await super().bars(symbol, days, kind)

    async def bad(*a):
        raise RuntimeError("calendar down")

    fb = Boom()
    fb.set_bars("SPY", make_bars(trend(260, 0.001, 500)))
    bd = await build_backdrop(fb, [], TODAY, econ_fn=bad, earnings_fn=bad)
    assert (bd.vix, bd.us10y, bd.dxy) == (None, None, None)
    assert bd.econ_events == [] and bd.earnings == {}
    assert bd.spx_close > 0  # fell back to SPY


async def test_spx_falls_back_to_spy_only_when_index_missing():
    fb = _broker()
    fb.set_index_bars("SPX", make_bars(trend(260, 0.0, 5000)))
    bd = await build_backdrop(fb, [], TODAY, econ_fn=_no_econ, earnings_fn=_no_earn)
    assert bd.spx_close == pytest.approx(5000, rel=0.01)


async def test_no_data_at_all_gives_none_not_raise():
    bd = await build_backdrop(FakeBroker(), [], TODAY, econ_fn=_no_econ, earnings_fn=_no_earn)
    assert bd.spx_close is None and bd.spx_ma50 is None and bd.spx_ma200 is None
    assert bd.breadth_above_ma50_pct is None


async def test_earnings_fn_receives_today():
    got = []

    async def earn(symbols, today):
        got.append(today)
        return {}

    await build_backdrop(_broker(), ["A"], TODAY, econ_fn=_no_econ, earnings_fn=earn)
    assert got == [TODAY]


async def test_backdrop_keeps_how_far_earnings_were_checked():
    from pm_agent.data.calendars import EarningsDates
    ed = EarningsDates({"AAA": date(2026, 12, 10)}, through=date(2026, 12, 22))

    async def earn(universe, today):
        return ed

    bd = await build_backdrop(_broker(), ["AAA"], TODAY, econ_fn=_no_econ, earnings_fn=earn)
    assert bd.earnings_through == date(2026, 12, 22)


async def test_backdrop_earnings_through_unknown_for_a_plain_dict():
    bd = await build_backdrop(_broker(), ["AAA"], TODAY, econ_fn=_no_econ,
                              earnings_fn=_no_earn)
    assert bd.earnings_through is None
