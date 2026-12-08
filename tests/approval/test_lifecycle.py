import asyncio
import math
from datetime import UTC, date, datetime, timedelta

import pytest

from pm_agent.approval.lifecycle import Approvals
from pm_agent.config import Limits, Mandate, Schedule, Settings
from pm_agent.models import Instrument, OptionLeg, Portfolio, Position, Proposal
from pm_agent.risk.limits import Liquidity
from pm_agent.store import Store
from tests.fakes import FakeBroker

OWNER = 4242
NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
STK = Instrument(kind="STK", symbol="AAPL")
EXP = date(2027, 1, 15)
OPT = Instrument(kind="OPT", symbol="AAPL", multiplier=100,
                 legs=(OptionLeg(right="C", strike=100, expiry=EXP, ratio=1),))
GOOD_STK_LIQ = Liquidity(adv=5_000_000, spread_pct=None, open_interest=None)
GOOD_OPT_LIQ = Liquidity(adv=None, spread_pct=2.0, open_interest=2000)


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


class Notes:
    def __init__(self) -> None:
        self.proposals: list[Proposal] = []
        self.texts: list[str] = []

    async def send_proposal(self, p: Proposal) -> None:
        self.proposals.append(p)

    async def send(self, text: str) -> None:
        self.texts.append(text)


def portfolio(positions=(), nav=5000.0) -> Portfolio:
    return Portfolio(nav_usd=nav, start_of_day_nav_usd=nav, high_water_usd=nav,
                     positions=list(positions), as_of=NOW)


def stock_prop(**kw) -> Proposal:
    d = dict(created_at=NOW, kind="entry", instrument=STK, side="BUY", qty=5,
             limit_price=100.0, stop_price=95.0, max_loss_usd=25.0, exposure_usd=500.0,
             memo=None, verdict=None, regime="risk_on")
    d.update(kw)
    return Proposal(**d)


class Env:
    def __init__(self, slow_quote: float = 0.0, halted: bool = False) -> None:
        self.halted = halted
        self.store = Store(":memory:")
        self.broker = FakeBroker()
        self.notes = Notes()
        self.clock = Clock(NOW + timedelta(minutes=1))
        self.pf = portfolio()
        self.approved: list[str] = []
        self.settings = Settings(mandate=Mandate(), limits=Limits(), schedule=Schedule(),
                                 watchlist=[])
        if slow_quote:
            orig = self.broker.quote

            async def slow(inst):
                await asyncio.sleep(slow_quote)
                return await orig(inst)

            self.broker.quote = slow  # type: ignore[method-assign]

        async def pf_fn() -> Portfolio:
            return self.pf

        async def on_approved(pid: str) -> None:
            self.approved.append(pid)

        self.ap = Approvals(self.store, self.broker, self.settings, self.notes, self.clock,
                            pf_fn, frozenset({"SPY"}), on_approved, owner_chat_id=OWNER,
                            is_halted=lambda: self.halted)

    def quote(self, inst, bid, ask):
        self.broker.set_quote(inst, bid=bid, ask=ask, last=(bid + ask) / 2, ts=self.clock())


@pytest.fixture
def env() -> Env:
    e = Env()
    e.broker.set_liquidity(STK, GOOD_STK_LIQ)
    e.broker.set_liquidity(OPT, GOOD_OPT_LIQ)
    e.quote(STK, 99.95, 100.05)
    return e


async def test_submit_saves_pending_and_notifies(env):
    p = stock_prop()
    await env.ap.submit(p)
    assert env.store.get_proposal(p.id).state == "pending"
    assert [x.id for x in env.notes.proposals] == [p.id]


async def test_double_approve_places_once(env):
    p = stock_prop()
    await env.ap.submit(p)
    assert await env.ap.on_decision(p.id, True, OWNER) == "approved"
    assert await env.ap.on_decision(p.id, True, OWNER) == "ignored"
    await env.ap.drain()
    assert env.store.get_proposal(p.id).state == "approved"
    assert env.approved == [p.id]


async def test_concurrent_double_tap_approves_once():
    e = Env(slow_quote=0.05)
    e.broker.set_liquidity(STK, GOOD_STK_LIQ)
    e.quote(STK, 99.95, 100.05)
    p = stock_prop()
    await e.ap.submit(p)
    results = await asyncio.gather(e.ap.on_decision(p.id, True, OWNER),
                                   e.ap.on_decision(p.id, True, OWNER))
    assert sorted(results) == ["approved", "ignored"]
    await e.ap.drain()
    assert e.approved == [p.id]


async def test_approve_after_expiry_rejected(env):
    p = stock_prop()
    await env.ap.submit(p)
    env.clock.t = NOW + timedelta(minutes=30, seconds=1)
    env.quote(STK, 99.95, 100.05)
    assert await env.ap.on_decision(p.id, True, OWNER) == "expired"
    assert env.store.get_proposal(p.id).state == "expired"
    assert env.approved == []
    assert env.notes.texts  # owner told it expired


async def test_other_chat_ignored(env):
    p = stock_prop()
    await env.ap.submit(p)
    assert await env.ap.on_decision(p.id, True, OWNER + 1) == "ignored"
    assert await env.ap.on_decision(p.id, False, OWNER + 1) == "ignored"
    assert env.store.get_proposal(p.id).state == "pending"
    assert env.approved == [] and env.notes.texts == []


async def test_unknown_proposal_ignored(env):
    assert await env.ap.on_decision("nope", True, OWNER) == "ignored"


async def test_reject(env):
    p = stock_prop()
    await env.ap.submit(p)
    assert await env.ap.on_decision(p.id, False, OWNER) == "rejected"
    assert env.store.get_proposal(p.id).state == "rejected"
    assert await env.ap.on_decision(p.id, True, OWNER) == "ignored"
    assert env.approved == []


async def test_price_drift_requotes(env):
    p = stock_prop()
    await env.ap.submit(p)
    env.quote(STK, 100.55, 100.65)  # mid 100.60: +0.6% > 0.5%
    assert await env.ap.on_decision(p.id, True, OWNER) == "requoted"
    assert env.store.get_proposal(p.id).state == "expired"
    pending = env.store.list_proposals({"pending"})
    assert len(pending) == 1
    new = pending[0]
    assert new.id != p.id
    assert new.limit_price == pytest.approx(100.60)
    assert new.qty == 5
    assert new.exposure_usd == pytest.approx(503.0)
    assert env.notes.proposals[-1].id == new.id
    assert env.approved == []


async def test_small_drift_does_not_requote(env):
    p = stock_prop()
    await env.ap.submit(p)
    env.quote(STK, 100.35, 100.45)  # +0.4%
    assert await env.ap.on_decision(p.id, True, OWNER) == "approved"


async def test_option_drift_requotes_with_new_max_loss(env):
    p = stock_prop(instrument=OPT, limit_price=2.0, stop_price=None, qty=1,
                   max_loss_usd=200.0, exposure_usd=200.0)
    env.pf = portfolio(nav=50_000)
    await env.ap.submit(p)
    env.quote(OPT, 2.15, 2.25)  # mid 2.20: +10% > 5%
    assert await env.ap.on_decision(p.id, True, OWNER) == "requoted"
    new = env.store.list_proposals({"pending"})[0]
    assert new.limit_price == pytest.approx(2.20)
    assert new.max_loss_usd == pytest.approx(220.0)
    assert new.exposure_usd == pytest.approx(220.0)


async def test_option_small_drift_approves(env):
    p = stock_prop(instrument=OPT, limit_price=2.0, stop_price=None, qty=1,
                   max_loss_usd=200.0, exposure_usd=200.0)
    env.pf = portfolio(nav=50_000)
    await env.ap.submit(p)
    env.quote(OPT, 2.02, 2.10)  # mid 2.06: +3%
    assert await env.ap.on_decision(p.id, True, OWNER) == "approved"


async def test_limits_rechecked_on_approve(env):
    p = stock_prop()
    await env.ap.submit(p)
    # Since the proposal, the owner opened 5 positions by hand: max_open_positions breaks.
    others = [Instrument(kind="STK", symbol=s) for s in ("MSFT", "NVDA", "AMZN", "META", "JPM")]
    env.pf = portfolio([Position(instrument=i, qty=1, avg_cost=10, market_value_usd=10,
                                 risk_usd=1) for i in others])
    assert await env.ap.on_decision(p.id, True, OWNER) == "blocked"
    stored = env.store.get_proposal(p.id)
    assert stored.state == "blocked"
    assert "open positions" in stored.block_reason
    assert any("open positions" in t for t in env.notes.texts)
    assert env.approved == []


async def test_missing_quote_blocks_not_requotes(env):
    p = stock_prop()
    await env.ap.submit(p)
    env.broker.set_quote(STK, bid=None, ask=None, ts=env.clock())
    assert await env.ap.on_decision(p.id, True, OWNER) == "blocked"
    assert env.store.list_proposals({"pending"}) == []
    assert "quote" in env.store.get_proposal(p.id).block_reason


async def test_nan_quote_blocks(env):
    p = stock_prop()
    await env.ap.submit(p)
    env.quote(STK, math.nan, math.nan)
    assert await env.ap.on_decision(p.id, True, OWNER) == "blocked"
    assert env.store.list_proposals({"pending"}) == []


async def test_on_approved_error_is_contained(env):
    async def boom(pid: str) -> None:
        raise RuntimeError("executor exploded")

    env.ap._on_approved = boom
    p = stock_prop()
    await env.ap.submit(p)
    assert await env.ap.on_decision(p.id, True, OWNER) == "approved"
    await env.ap.drain()
    assert any("executor exploded" in t for t in env.notes.texts)


async def test_expire_due(env):
    old, fresh = stock_prop(), stock_prop(created_at=NOW + timedelta(minutes=20))
    await env.ap.submit(old)
    await env.ap.submit(fresh)
    env.clock.t = NOW + timedelta(minutes=31)
    await env.ap.expire_due()
    assert env.store.get_proposal(old.id).state == "expired"
    assert env.store.get_proposal(fresh.id).state == "pending"
    assert len(env.notes.texts) == 1
    await env.ap.expire_due()
    assert len(env.notes.texts) == 1


async def test_expiry_rechecked_after_slow_quote(env):
    """C1: the quote fetch takes us past expiry -> expired, never approved."""
    p = stock_prop()
    await env.ap.submit(p)
    orig = env.broker.quote

    async def slow_quote(inst):
        env.clock.t = NOW + timedelta(minutes=30, seconds=5)
        return await orig(inst)

    env.broker.quote = slow_quote  # type: ignore[method-assign]
    assert await env.ap.on_decision(p.id, True, OWNER) == "expired"
    await env.ap.drain()
    assert env.store.get_proposal(p.id).state == "expired"
    assert env.approved == []
    assert env.notes.texts


async def test_slow_liquidity_does_not_age_quote(env):
    """C1: liquidity/portfolio are read before the quote, and now is taken after."""
    p = stock_prop()
    await env.ap.submit(p)
    orig_liq = env.broker.liquidity

    async def slow_liq(inst):
        env.clock.t += timedelta(seconds=90)  # > max_quote_age_s
        return await orig_liq(inst)

    async def live_quote(inst):  # a real quote is stamped when fetched
        from pm_agent.models import Quote
        return Quote(bid=99.95, ask=100.05, last=100.0, ts=env.clock())

    env.broker.liquidity = slow_liq  # type: ignore[method-assign]
    env.broker.quote = live_quote  # type: ignore[method-assign]
    assert await env.ap.on_decision(p.id, True, OWNER) == "approved"
    await env.ap.drain()
    assert env.approved == [p.id]


async def test_halt_blocks_entry_approval(env):
    env.halted = True
    p = stock_prop()
    await env.ap.submit(p)
    assert await env.ap.on_decision(p.id, True, OWNER) == "blocked"
    stored = env.store.get_proposal(p.id)
    assert stored.state == "blocked" and stored.block_reason == "trading halted by owner"
    assert any("trading halted by owner" in t for t in env.notes.texts)
    assert env.approved == []


async def test_halt_does_not_block_exit(env):
    env.halted = True
    env.pf = portfolio([Position(instrument=STK, qty=5, avg_cost=90, market_value_usd=500,
                                 risk_usd=25)])
    p = stock_prop(kind="exit", side="SELL", stop_price=None)
    await env.ap.submit(p)
    assert await env.ap.on_decision(p.id, True, OWNER) == "approved"
    await env.ap.drain()
    assert env.approved == [p.id]


async def test_on_approved_runs_in_background(env):
    """The decision returns before execution finishes (bot stays responsive)."""
    gate = asyncio.Event()

    async def slow_exec(pid: str) -> None:
        await gate.wait()
        env.approved.append(pid)

    env.ap._on_approved = slow_exec
    p = stock_prop()
    await env.ap.submit(p)
    assert await asyncio.wait_for(env.ap.on_decision(p.id, True, OWNER), 1) == "approved"
    assert env.approved == []
    gate.set()
    await env.ap.drain()
    assert env.approved == [p.id]


# --- final review fixes -------------------------------------------------------------------

async def test_requoted_entry_with_stop_above_new_limit_is_blocked(env):
    """I5: the price fell through the memo's stop: the requote keeps stop 95 with a new
    limit of 94.50. Approving it would buy with the stop already triggered."""
    p = stock_prop()
    await env.ap.submit(p)
    env.quote(STK, 94.45, 94.55)
    assert await env.ap.on_decision(p.id, True, OWNER) == "requoted"
    (new,) = env.store.list_proposals({"pending"})
    assert new.limit_price == pytest.approx(94.50) and new.stop_price == 95.0
    assert await env.ap.on_decision(new.id, True, OWNER) == "blocked"
    assert "must be below the limit" in env.store.get_proposal(new.id).block_reason
    await env.ap.drain()
    assert env.approved == []


async def test_exit_approval_never_fetches_liquidity(env):
    """M4: an exit must not be blocked because the liquidity read failed."""
    env.pf = portfolio([Position(instrument=STK, qty=5, avg_cost=90, market_value_usd=500,
                                 risk_usd=25)])

    async def broken(inst):
        raise TimeoutError("liquidity")

    env.broker.liquidity = broken  # type: ignore[method-assign]
    x = stock_prop(kind="exit", side="SELL", stop_price=None)
    await env.ap.submit(x)
    assert await env.ap.on_decision(x.id, True, OWNER) == "approved"
    e = stock_prop()  # an entry still needs it: fails closed
    await env.ap.submit(e)
    assert await env.ap.on_decision(e.id, True, OWNER) == "blocked"
