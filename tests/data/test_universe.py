from pathlib import Path

from pm_agent.data.universe import fetch_bars, load_universe
from tests.bars import make_bars, trend
from tests.fakes import FakeBroker

CFG = Path(__file__).parents[2] / "config"


def test_load_universe_sp100():
    u = load_universe(CFG, allow_us_etfs=True)
    assert 95 <= len(u) <= 105 and "AAPL" in u and len(set(u)) == len(u)


def test_load_universe_removes_etfs_when_disallowed(tmp_path):
    (tmp_path / "sp100.txt").write_text("# c\nAAPL\nSPY  # etf\n\nmsft\n")
    (tmp_path / "us_etfs.txt").write_text("SPY\n")
    assert load_universe(tmp_path, allow_us_etfs=False) == ["AAPL", "MSFT"]
    assert load_universe(tmp_path, allow_us_etfs=True) == ["AAPL", "SPY", "MSFT"]


async def test_fetch_bars_skips_failures_and_limits_concurrency():
    live = peak = 0

    class B(FakeBroker):
        async def bars(self, symbol, days, kind="STK"):
            nonlocal live, peak
            live += 1
            peak = max(peak, live)
            try:
                import asyncio
                await asyncio.sleep(0.01)
                if symbol == "BAD":
                    raise TimeoutError("pacing")
                return await super().bars(symbol, days, kind)
            finally:
                live -= 1

    b = B()
    syms = [f"S{i}" for i in range(12)] + ["BAD"]
    for s in syms:
        b.set_bars(s, make_bars(trend(30, 0.001)))
    out = await fetch_bars(b, syms, 30, max_concurrency=3)
    assert set(out) == set(syms) - {"BAD"} and peak <= 3
