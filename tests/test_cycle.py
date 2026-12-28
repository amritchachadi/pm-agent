"""PM daily cycle (Task 11). FakeBroker + a schema-keyed FakeLLM; no network, no IBKR."""

import json
from datetime import UTC, date, datetime

import pytest

from pm_agent.approval.lifecycle import Approvals
from pm_agent.broker import ib
from pm_agent.brain.pm import JournalNote, ReviewAction
from pm_agent.config import Limits, Mandate, Schedule, Settings
from pm_agent.cycle import PMCycle
from pm_agent.execution.executor import Executor
from pm_agent.models import (
    Instrument,
    OptionLeg,
    Position,
    Proposal,
    RegimeView,
    RiskVerdict,
    ThesisMemo,
)
from pm_agent.risk.limits import Liquidity
from pm_agent.store import Store
from tests.bars import make_bars, trend
from tests.fakes import FakeBroker

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)  # 10:00 New York
TODAY = date(2026, 12, 8)
NAV = 5_000.0
EXP = date(2027, 1, 15)
GOOD_STK_LIQ = Liquidity(adv=5_000_000, spread_pct=None, open_interest=None)
GOOD_OPT_LIQ = Liquidity(adv=None, spread_pct=5.0, open_interest=1_000)


def stk(sym: str) -> Instrument:
    return Instrument(kind="STK", symbol=sym)


CALL = OptionLeg(right="C", strike=100, expiry=EXP, ratio=1)
OPT = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(CALL,))


# ---------- fakes ----------


class FakeLLM:
    """Answers by schema. A handler is a value, a list (popped in order; None when
    empty) or a callable taking the decoded user payload."""

    def __init__(self, **handlers) -> None:
        self.handlers = {
            RegimeView: handlers.get("regime"),
            ThesisMemo: handlers.get("thesis"),
            RiskVerdict: handlers.get("risk"),
            ReviewAction: handlers.get("review"),
            JournalNote: handlers.get("journal"),
        }
        self.calls: list[tuple[type, dict]] = []

    def of(self, schema: type) -> list[dict]:
        return [u for s, u in self.calls if s is schema]

    async def parse(self, *, system, user, schema, effort):
        payload = json.loads(user)
        self.calls.append((schema, payload))
        h = self.handlers.get(schema)
        if callable(h) and not isinstance(h, type):
            return h(payload)
        if isinstance(h, list):
            return h.pop(0) if h else None
        return h


class Notes:
    def __init__(self) -> None:
        self.proposals: list[Proposal] = []
        self.texts: list[str] = []

    async def send_proposal(self, p: Proposal) -> None:
        self.proposals.append(p)

    async def send(self, text: str) -> None:
        self.texts.append(text)


class BrokenNotes(Notes):
    async def send(self, text: str) -> None:
        raise RuntimeError("telegram down")


def stock_memo(sym: str, **kw) -> ThesisMemo:
    d = dict(symbol=sym, thesis="trend intact", priced_in="little", catalyst="earnings",
             horizon_days=20, expression="stock", entry=100.0, stop=95.0,
             max_loss_per_unit=None, target=115.0, confidence="medium")
    d.update(kw)
    return ThesisMemo(**d)


def call_memo(sym: str = "AAPL", **kw) -> ThesisMemo:
    # LLM's premium (3.00) is deliberately far from the live quote (0.40).
    d = dict(symbol=sym, thesis="breakout", priced_in="little", catalyst="product",
             horizon_days=30, expression="long_call", entry=3.0, stop=92.0,
             max_loss_per_unit=3.0, target=120.0, confidence="medium",
             option_legs=[CALL])
    d.update(kw)
    return ThesisMemo(**d)


def thesis_by_idea(fn):
    """Thesis handler: ``fn(symbol)`` for the idea's symbol (watchlist string or hit)."""
    def h(payload):
        idea = payload["idea"]
        sym = idea if isinstance(idea, str) else idea["symbol"]
        return fn(sym)
    return h


RISK_ON = RegimeView(regime="risk_on", summary="calm", key_risks=[])
PASS = RiskVerdict(decision="pass", reasons=["fine"])
REJECT = RiskVerdict(decision="reject", reasons=["crowded trade"])


class Env:
    def __init__(self, *, watchlist=("AAA", "BBB", "CCC", "DDD", "EEE"), llm=None,
                 universe=("UUU",), nav=NAV, notes=None, tmp=None) -> None:
        self.store = Store(":memory:")
        self.broker = FakeBroker(nav=nav)
        self.notes = notes or Notes()
        self.settings = Settings(mandate=Mandate(), limits=Limits(), schedule=Schedule(),
                                 watchlist=list(watchlist))
        self.llm = llm or FakeLLM(regime=RISK_ON,
                                  thesis=thesis_by_idea(lambda s: stock_memo(s)),
                                  risk=PASS, journal=JournalNote(text="lessons"))
        cfg = tmp
        (cfg / "sp100.txt").write_text("\n".join(universe) + "\n")
        (cfg / "us_etfs.txt").write_text("SPY\n")
        self.cycle: PMCycle | None = None

        async def pf_fn():
            return await self.cycle.portfolio()  # type: ignore[union-attr]

        clock = lambda: NOW
        self.approvals = Approvals(self.store, self.broker, self.settings, self.notes,
                                   clock, pf_fn, frozenset({"SPY"}), owner_chat_id=1)
        self.executor = Executor(self.broker, self.store, self.notes, self.settings,
                                 self.approvals.submit, clock)

        async def no_econ(d):
            return []

        async def no_earnings(syms, d):
            return {}

        self.sleeps: list[float] = []

        async def sleep(seconds):
            self.sleeps.append(seconds)
            if self.on_sleep:
                self.on_sleep()

        self.on_sleep = None
        self.cycle = PMCycle(self.settings, self.broker, self.llm, self.store,
                             self.approvals, self.executor, clock, notifier=self.notes,
                             cfg_dir=cfg, econ_fn=no_econ, earnings_fn=no_earnings,
                             sleep=sleep)
        for s in list(watchlist) + list(universe):
            self.broker.set_bars(s, make_bars(trend(260, 0.0005)))
            self.stock(s)

    def stock(self, sym, bid=99.95, ask=100.05):
        self.broker.set_quote(stk(sym), bid=bid, ask=ask, last=(bid + ask) / 2, ts=NOW)
        self.broker.set_liquidity(stk(sym), GOOD_STK_LIQ)

    def submitted(self) -> list[Proposal]:
        return self.store.list_proposals({"pending"})

    def dropped(self) -> list[dict]:
        return self.store.list_events("candidate_dropped")

    def agent_entry(self, inst, qty, *, side="BUY", memo=None, fill=True) -> Proposal:
        """A filled agent entry: proposal in the store plus its fill event."""
        p = Proposal(created_at=NOW, kind="entry", instrument=inst, side=side, qty=qty,
                     limit_price=100.0, stop_price=95.0 if inst.kind == "STK" else None,
                     max_loss_usd=25.0, exposure_usd=500.0,
                     memo=memo or stock_memo(inst.symbol), verdict=PASS,
                     regime="risk_on", state="filled")
        self.store.save_proposal(p)
        if fill:
            self.store.log_event("fill", {"id": p.id, "kind": "entry", "order": 1,
                                          "qty": qty, "cum_qty": qty, "price": 100.0,
                                          "ts": NOW})
        return p


@pytest.fixture
def env(tmp_path):
    e = Env(tmp=tmp_path)
    yield e
    e.store.close()


def pos(inst, qty, mv=None, avg=100.0, risk=None) -> Position:
    mv = qty * avg * inst.multiplier if mv is None else mv
    return Position(instrument=inst, qty=qty, avg_cost=avg, market_value_usd=mv,
                    risk_usd=abs(mv) if risk is None else risk)


# ---------- brief tests ----------


async def test_full_day_submits_at_most_three(env):
    await env.cycle.morning()
    assert 0 < len(env.cycle.candidates) <= 6
    await env.cycle.proposals()
    subs = env.submitted()
    assert len(subs) == 3
    assert all(p.kind == "entry" and p.side == "BUY" and p.qty > 0 for p in subs)
    assert len(env.notes.proposals) == 3
    await env.cycle.review()
    await env.cycle.journal()
    assert env.store.latest_journal() is not None
    assert env.store.start_of_day_nav(TODAY) == NAV


async def test_morning_builds_at_most_twice_max_candidates(env):
    await env.cycle.morning()
    # 5 watchlist ideas + screen hits, capped at max_proposals_per_cycle * 2 = 6
    assert len(env.cycle.candidates) <= 6
    assert len(env.store.list_events("candidate")) == len(env.cycle.candidates)


async def test_risk_officer_reject_drops_idea(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s)),
                  risk=REJECT)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    drops = e.dropped()
    assert any(d["symbol"] == "AAA" and "crowded trade" in d["reason"] for d in drops)


async def test_halted_book_proposes_no_entries_but_reviews_run(env):
    env.store.record_nav(TODAY, NAV)
    p = env.agent_entry(stk("AAA"), 5)
    env.broker.add_position(pos(stk("AAA"), 5))
    await env.cycle.morning()
    env.broker.nav = NAV * 0.96  # -4% on the day: daily-loss halt
    env.llm.handlers[ReviewAction] = ReviewAction(action="hold", new_stop=None, reason="ok")
    thesis_calls = len(env.llm.of(ThesisMemo))
    await env.cycle.proposals()
    assert env.submitted() == []
    assert env.llm.of(RiskVerdict) == []
    assert len(env.llm.of(ThesisMemo)) == thesis_calls
    assert env.store.list_events("proposals_skipped")
    await env.cycle.review()
    (rv,) = env.llm.of(ReviewAction)
    assert rv["position"]["qty"] == 5 and rv["memo"]["symbol"] == p.instrument.symbol


async def test_llm_down_regime_defaults_neutral_and_notifies(tmp_path):
    llm = FakeLLM(regime=None, thesis=None)
    e = Env(tmp=tmp_path, llm=llm)
    await e.cycle.morning()
    assert e.cycle.regime is not None and e.cycle.regime.regime == "neutral"
    assert sum("neutral" in t.lower() for t in e.notes.texts) == 1


# ---------- ruling tests ----------


async def test_portfolio_falls_back_to_nav(env):
    pf = await env.cycle.portfolio()
    assert pf.nav_usd == pf.start_of_day_nav_usd == pf.high_water_usd == NAV
    env.store.record_nav(TODAY, 5_200.0)
    pf = await env.cycle.portfolio()
    assert pf.start_of_day_nav_usd == 5_200.0 and pf.high_water_usd == 5_200.0


async def test_spread_reassembled_from_agent_legs(env):
    long_c = OptionLeg(right="C", strike=100, expiry=EXP, ratio=1)
    short_c = OptionLeg(right="C", strike=110, expiry=EXP, ratio=-1)
    spread = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100,
                        legs=(long_c, short_c))
    env.agent_entry(spread, 2, memo=call_memo(expression="call_debit_spread",
                                              option_legs=[long_c, short_c]))
    leg_long = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(long_c,))
    leg_short = Instrument(kind="OPT", symbol="AAPL", multiplier=100,
                           legs=(short_c.model_copy(update={"ratio": 1}),))
    # 3 long calls (1 is the owner's), 2 short calls
    env.broker.add_position(pos(leg_long, 3, mv=1_500.0, avg=5.0))
    env.broker.add_position(pos(leg_short, -2, mv=-400.0, avg=2.0))
    pf = await env.cycle.portfolio()
    by = {p.instrument: p for p in pf.positions}
    assert by[spread].qty == 2
    assert by[spread].market_value_usd == pytest.approx(1_000.0 - 400.0)
    assert by[spread].avg_cost == pytest.approx(3.0)
    assert by[leg_long].qty == 1
    assert by[leg_long].market_value_usd == pytest.approx(500.0)
    assert leg_short not in by


async def test_spread_reassembly_capped_at_agent_qty_and_legs(env):
    long_c = OptionLeg(right="C", strike=100, expiry=EXP, ratio=1)
    short_c = OptionLeg(right="C", strike=110, expiry=EXP, ratio=-1)
    spread = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100,
                        legs=(long_c, short_c))
    env.agent_entry(spread, 3)
    leg_long = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(long_c,))
    leg_short = Instrument(kind="OPT", symbol="AAPL", multiplier=100,
                           legs=(short_c.model_copy(update={"ratio": 1}),))
    env.broker.add_position(pos(leg_long, 3, avg=5.0))
    env.broker.add_position(pos(leg_short, -1, avg=2.0))  # only one complete spread
    pf = await env.cycle.portfolio()
    by = {p.instrument: p for p in pf.positions}
    assert by[spread].qty == 1
    assert by[leg_long].qty == 2


async def test_manual_position_never_reviewed_or_exited(env):
    env.broker.add_position(pos(stk("MSFT"), 10))  # owner's, no agent proposal
    env.llm.handlers[ReviewAction] = ReviewAction(action="exit", new_stop=None, reason="x")
    await env.cycle.review()
    assert env.llm.of(ReviewAction) == []
    assert env.store.list_proposals() == []
    await env.cycle.journal()
    day = env.llm.of(JournalNote)[0]["day"]
    rows = {r["symbol"]: r for r in day["positions"]}
    assert rows["MSFT"]["owner"] == "manual"


async def test_unfilled_agent_proposal_is_not_reviewed(env):
    env.agent_entry(stk("MSFT"), 10, fill=False)
    env.broker.add_position(pos(stk("MSFT"), 10))  # the owner's shares
    env.llm.handlers[ReviewAction] = ReviewAction(action="exit", new_stop=None, reason="x")
    await env.cycle.review()
    assert env.llm.of(ReviewAction) == []


async def test_exit_sized_to_agent_qty_only(env):
    env.agent_entry(stk("AAA"), 5)
    env.broker.add_position(pos(stk("AAA"), 15))  # 10 of these are the owner's
    env.llm.handlers[ReviewAction] = ReviewAction(action="exit", new_stop=None,
                                                  reason="thesis broken")
    await env.cycle.review()
    (x,) = env.submitted()
    assert (x.kind, x.side, x.qty) == ("exit", "SELL", 5)
    assert x.limit_price == pytest.approx(100.0)
    assert x.stop_price is None


async def test_trim_sized_within_agent_qty(env, monkeypatch):
    monkeypatch.setattr(ib, "TRIMS_ENABLED", True)
    env.agent_entry(stk("AAA"), 6)
    env.broker.add_position(pos(stk("AAA"), 16))
    env.llm.handlers[ReviewAction] = ReviewAction(action="trim", new_stop=None, reason="r")
    await env.cycle.review()
    (x,) = env.submitted()
    assert x.kind == "trim" and x.side == "SELL" and 1 <= x.qty <= 6


async def test_no_duplicate_exit_while_one_is_open(env):
    env.agent_entry(stk("AAA"), 5)
    env.broker.add_position(pos(stk("AAA"), 5))
    env.llm.handlers[ReviewAction] = ReviewAction(action="exit", new_stop=None, reason="r")
    await env.cycle.review()
    await env.cycle.review()
    assert len(env.submitted()) == 1


async def test_adjust_stop_is_advisory_only(env):
    env.agent_entry(stk("AAA"), 5)
    env.broker.add_position(pos(stk("AAA"), 5))
    env.llm.handlers[ReviewAction] = ReviewAction(action="adjust_stop", new_stop=97.5,
                                                  reason="lock gains")
    await env.cycle.review()
    assert [p.kind for p in env.store.list_proposals()] == ["entry"]
    assert any("PM suggests moving stop on AAA to 97.5" in t for t in env.notes.texts)
    (adv,) = env.store.list_events("advisory")
    assert adv["symbol"] == "AAA" and adv["new_stop"] == 97.5


async def test_option_price_from_quote_not_memo(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: call_memo(s)),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAPL",), universe=(), llm=llm)
    e.broker.set_quote(OPT, bid=0.39, ask=0.41, last=0.40, ts=NOW)
    e.broker.set_liquidity(OPT, GOOD_OPT_LIQ)
    await e.cycle.morning()
    await e.cycle.proposals()
    (p,) = e.submitted()
    assert p.instrument == OPT
    assert p.limit_price == pytest.approx(0.40)
    assert p.memo.max_loss_per_unit == pytest.approx(0.40)
    assert p.stop_price is None
    assert p.qty == 1  # 1% of 5000 = 50 USD budget / 40 USD per contract
    assert p.max_loss_usd == pytest.approx(40.0)
    # the risk officer saw the live price and liquidity context
    (ro,) = llm.of(RiskVerdict)
    ctx = ro["context"]
    assert ctx["bid"] == 0.39 and ctx["ask"] == 0.41
    assert ctx["open_interest"] == 1_000 and ctx["spread_pct"] == 5.0
    assert "earnings_date" in ctx and "atr" in ctx
    assert ro["memo"]["max_loss_per_unit"] == pytest.approx(0.40)


async def test_option_without_quote_dropped(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: call_memo(s)),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAPL",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    assert any(d["reason"] == "no quote" for d in e.dropped())
    assert llm.of(RiskVerdict) == []


async def test_bars_fetched_once_per_symbol(env):
    calls: list[tuple[str, str]] = []
    orig = env.broker.bars

    async def counting(symbol, days, kind="STK"):
        calls.append((symbol, kind))
        return await orig(symbol, days, kind=kind)

    env.broker.bars = counting  # type: ignore[method-assign]
    await env.cycle.morning()
    stk_calls = [s for s, k in calls if k == "STK" and s != "SPY"]
    assert sorted(stk_calls) == sorted(set(stk_calls))
    assert set(stk_calls) == {"AAA", "BBB", "CCC", "DDD", "EEE", "UUU"}


async def test_limit_breach_drops_with_reason(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.broker.set_liquidity(stk("AAA"), Liquidity(adv=10, spread_pct=None,
                                                 open_interest=None))
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    assert any("average daily volume" in d["reason"] for d in e.dropped())


async def test_memo_symbol_mismatch_dropped(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo("ZZZ")),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    assert e.cycle.candidates == []
    assert any("symbol" in d["reason"] for d in e.dropped())


async def test_candidates_consumed_by_proposals(env):
    await env.cycle.morning()
    await env.cycle.proposals()
    await env.cycle.proposals()
    assert len(env.submitted()) == 3


async def test_notify_failure_never_raises(tmp_path):
    llm = FakeLLM(regime=None)
    e = Env(tmp=tmp_path, llm=llm, notes=BrokenNotes())
    await e.cycle.morning()  # must not raise
    assert e.cycle.regime.regime == "neutral"


async def test_journal_saved_and_sent(env):
    env.agent_entry(stk("AAA"), 5)
    env.broker.add_position(pos(stk("AAA"), 5, mv=550.0))
    await env.cycle.journal()
    assert env.store.latest_journal() == "lessons"
    assert any("lessons" in t for t in env.notes.texts)
    day = env.llm.of(JournalNote)[0]["day"]
    (row,) = day["positions"]
    assert row["owner"] == "agent" and row["pnl_usd"] == pytest.approx(50.0)
    assert day["nav_usd"] == NAV


async def test_journal_llm_down_still_saves(tmp_path):
    llm = FakeLLM(regime=RISK_ON, journal=None)
    e = Env(tmp=tmp_path, llm=llm)
    await e.cycle.journal()
    assert e.store.latest_journal()


# ---------- fix round 1: budgets across proposals, dedupe, minors ----------

NEUTRAL_VIEW = RegimeView(regime="neutral", summary="mixed", key_risks=[])


def entry(inst, qty, state, *, exposure=1_000.0, max_loss=50.0, kind="entry") -> Proposal:
    return Proposal(created_at=NOW, kind=kind, instrument=inst, side="BUY", qty=qty,
                    limit_price=100.0, stop_price=95.0, max_loss_usd=max_loss,
                    exposure_usd=exposure, memo=stock_memo(inst.symbol), verdict=PASS,
                    regime="neutral", state=state)


async def test_gross_budget_counts_earlier_proposals_in_cycle(tmp_path):
    llm = FakeLLM(regime=NEUTRAL_VIEW, thesis=thesis_by_idea(lambda s: stock_memo(s)),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAA", "BBB", "CCC"), universe=(), llm=llm)
    # 1500 manual + 1000 per idea vs a 60% x 5000 = 3000 neutral budget: only one fits
    e.broker.add_position(pos(stk("MSFT"), 15))
    await e.cycle.morning()
    await e.cycle.proposals()
    subs = e.submitted()
    assert [p.instrument.symbol for p in subs] == ["AAA"]
    gross = [d for d in e.dropped() if "gross exposure" in d["reason"]]
    assert {d["symbol"] for d in gross} == {"BBB", "CCC"}


async def test_portfolio_counts_approved_and_working_not_pending(env):
    for sym, state in (("AAA", "approved"), ("BBB", "working"), ("CCC", "pending"),
                       ("DDD", "executing")):
        env.store.save_proposal(entry(stk(sym), 10, state))
    pf = await env.cycle.portfolio()
    by = {p.instrument.symbol: p for p in pf.positions}
    assert set(by) == {"AAA", "BBB", "DDD"}
    assert by["AAA"].qty == 10 and by["AAA"].market_value_usd == pytest.approx(1_000.0)
    assert by["AAA"].risk_usd == pytest.approx(50.0)


async def test_partially_filled_working_entry_counts_remainder_only(env):
    p = entry(stk("AAA"), 10, "working")
    env.store.save_proposal(p)
    env.store.log_event("fill", {"id": p.id, "kind": "entry", "order": 7, "qty": 4,
                                 "cum_qty": 4, "price": 100.0, "ts": NOW})
    env.broker.add_position(pos(stk("AAA"), 4))
    pf = await env.cycle.portfolio()
    aaa = [x for x in pf.positions if x.instrument == stk("AAA")]
    assert sorted(x.qty for x in aaa) == [4, 6]
    syn = next(x for x in aaa if x.qty == 6)
    assert syn.market_value_usd == pytest.approx(600.0)
    assert syn.risk_usd == pytest.approx(30.0)


async def test_approval_blocked_by_earlier_unfilled_approval(env):
    env.broker.add_position(pos(stk("MSFT"), 15))  # 1500 manual
    env.store.save_proposal(entry(stk("AAA"), 10, "approved"))  # 1000 not yet filled
    b = entry(stk("BBB"), 10, "pending")
    await env.approvals.submit(b)
    # 1500 + 1000 + 1000 > 3000 (neutral 60%)
    assert await env.approvals.on_decision(b.id, True, 1) == "blocked"


async def test_review_ignores_unfilled_working_entries(env):
    env.store.save_proposal(entry(stk("AAA"), 10, "working"))
    env.llm.handlers[ReviewAction] = ReviewAction(action="exit", new_stop=None, reason="x")
    await env.cycle.review()
    assert env.llm.of(ReviewAction) == []


@pytest.mark.parametrize("kind,state", [
    ("entry", "pending"), ("entry", "approved"), ("entry", "working"),
    ("exit", "executing"), ("expiry_close", "pending"),
])
async def test_duplicate_open_proposal_drops_candidate(tmp_path, kind, state):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.store.save_proposal(entry(stk("AAA"), 5, state, kind=kind))
    await e.cycle.morning()
    await e.cycle.proposals()
    assert len(e.store.list_proposals()) == 1  # only the seeded one
    assert any(d["stage"] == "duplicate" for d in e.dropped())
    assert e.llm.of(RiskVerdict) == []


async def test_duplicate_agent_holding_drops_candidate(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.agent_entry(stk("AAA"), 5)
    e.broker.add_position(pos(stk("AAA"), 5))
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    assert any(d["stage"] == "duplicate" and "holds" in d["reason"] for d in e.dropped())


async def test_stock_market_run_above_entry_dropped(tmp_path):
    # Market 100, entry 90: buying now would chase an 11% move past the memo's price.
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s, entry=90.0,
                                                                            stop=85.0)),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    assert any("entry far from market" in d["reason"] for d in e.dropped())
    assert llm.of(RiskVerdict) == []


async def test_stock_market_below_entry_buys_at_market(tmp_path):
    # Market 100 sits 3% under the memo's 103 entry, above its 95 stop: a better price
    # for the same idea, so the limit (and the sizing entry) move down to the mid.
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s, entry=103.0,
                                                                            stop=95.0)),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    (p,) = e.submitted()
    assert p.limit_price == pytest.approx(100.0)
    assert p.memo.entry == pytest.approx(100.0)
    assert p.stop_price == pytest.approx(95.0)
    assert p.max_loss_usd == pytest.approx(p.qty * 5.0)


async def test_stock_market_at_or_below_stop_dropped(tmp_path):
    # Market 100 is already under the memo's 101 stop: the idea is invalidated.
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s, entry=106.0,
                                                                            stop=101.0)),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    assert any(d["stage"] == "quote" and "stop" in d["reason"] for d in e.dropped())
    assert llm.of(RiskVerdict) == []


async def test_stock_without_quote_dropped(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.broker.set_quote(stk("AAA"), bid=None, ask=None, ts=NOW)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert any(d["reason"] == "no quote" for d in e.dropped())


async def test_trim_is_advisory_while_trims_disabled(env, monkeypatch):
    monkeypatch.setattr(ib, "TRIMS_ENABLED", False)
    env.agent_entry(stk("AAA"), 6)
    env.broker.add_position(pos(stk("AAA"), 6))
    env.llm.handlers[ReviewAction] = ReviewAction(action="trim", new_stop=None, reason="r")
    await env.cycle.review()
    assert env.submitted() == []
    assert any("PM suggests trimming AAA" in t for t in env.notes.texts)
    (adv,) = env.store.list_events("advisory")
    assert adv["action"] == "trim"


async def test_proposals_without_morning_notifies(env):
    await env.cycle.proposals()
    assert any("morning meeting" in t for t in env.notes.texts)


async def test_review_uses_latest_filled_entry_memo(env):
    env.agent_entry(stk("AAA"), 5, memo=stock_memo("AAA", thesis="filled thesis"))
    env.agent_entry(stk("AAA"), 5, memo=stock_memo("AAA", thesis="later unfilled"),
                    fill=False)
    env.broker.add_position(pos(stk("AAA"), 5))
    env.llm.handlers[ReviewAction] = ReviewAction(action="hold", new_stop=None, reason="ok")
    await env.cycle.review()
    (rv,) = env.llm.of(ReviewAction)
    assert rv["memo"]["thesis"] == "filled thesis"


async def test_exit_above_real_holding_blocked_despite_working_entry(env):
    # agent entry for 10 working, 4 filled; broker holds the 4
    w = entry(stk("AAA"), 10, "working")
    env.store.save_proposal(w)
    env.store.log_event("fill", {"id": w.id, "kind": "entry", "order": 7, "qty": 4,
                                 "cum_qty": 4, "price": 100.0, "ts": NOW})
    env.broker.add_position(pos(stk("AAA"), 4))
    x = Proposal(created_at=NOW, kind="exit", instrument=stk("AAA"), side="SELL", qty=5,
                 limit_price=100.0, stop_price=None, max_loss_usd=0.0, exposure_usd=0.0,
                 memo=None, verdict=None, regime="neutral")
    await env.approvals.submit(x)
    assert await env.approvals.on_decision(x.id, True, 1) == "blocked"
    assert "exceeds the 4 held" in env.store.get_proposal(x.id).block_reason


async def test_synthetic_positions_marked_pending(env):
    env.store.save_proposal(entry(stk("AAA"), 10, "approved"))
    env.broker.add_position(pos(stk("BBB"), 3))
    pf = await env.cycle.portfolio()
    flags = {p.instrument.symbol: p.pending for p in pf.positions}
    assert flags == {"AAA": True, "BBB": False}


async def test_morning_thesis_sees_unfilled_entries_separately(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.store.save_proposal(entry(stk("ZZZ"), 10, "approved"))
    await e.cycle.morning()
    ctx = e.llm.of(ThesisMemo)[0]["context"]
    assert "ZZZ" not in ctx["held_symbols"]
    assert ctx["unfilled_entries"] == ["ZZZ"]


# ---------- final review fixes ----------

async def test_near_expiry_option_candidate_dropped(tmp_path):
    """I4: an LLM-picked contract within expiry_propose_days sessions is dropped before
    the risk officer (it would be expiry-closed at once)."""
    near = OptionLeg(right="C", strike=100, expiry=date(2026, 12, 11), ratio=1)  # 3 sessions
    near_opt = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(near,))
    llm = FakeLLM(regime=RISK_ON,
                  thesis=thesis_by_idea(lambda s: call_memo(s, option_legs=[near])),
                  risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAPL",), universe=(), llm=llm)
    e.broker.set_quote(near_opt, bid=0.39, ask=0.41, last=0.40, ts=NOW)
    e.broker.set_liquidity(near_opt, GOOD_OPT_LIQ)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert e.submitted() == []
    (d,) = [d for d in e.dropped() if d["symbol"] == "AAPL"]
    assert d["stage"] == "expiry" and "too close to expiry" in d["reason"]
    assert llm.of(RiskVerdict) == []


async def test_thesis_prompt_gets_todays_date(env):
    """I4: the LLM picks option expiries, so it must know today's date."""
    await env.cycle.morning()
    ctxs = [u["context"] for u in env.llm.of(ThesisMemo)]
    assert ctxs and all(c["today"] == TODAY.isoformat() for c in ctxs)


# ---------- richer thesis context ----------

async def test_thesis_context_has_technical_snapshot(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    await e.cycle.morning()
    t = e.llm.of(ThesisMemo)[0]["context"]["technicals"]
    for k in ("ma50", "ma200", "ret_6m_pct", "rsi14", "low_20d", "high_52w",
              "realized_vol_20d_pct"):
        assert t[k] is not None, k
    assert len(t["closes_60d"]) == 60


async def test_thesis_context_states_dollar_risk_budget(tmp_path):
    # NAV 5,000 at the default 1% risk and 20% position cap: the memo must know an
    # option's whole premium has to fit in 50 USD, or sizing will drop it.
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    await e.cycle.morning()
    ctx = e.llm.of(ThesisMemo)[0]["context"]
    assert ctx["risk_budget_usd"] == pytest.approx(50.0)
    assert ctx["max_position_usd"] == pytest.approx(1000.0)


async def test_thesis_context_has_relative_strength_vs_spx(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.broker.set_index_bars("SPX", make_bars(trend(260, 0.0001)))
    await e.cycle.morning()
    t = e.llm.of(ThesisMemo)[0]["context"]["technicals"]
    assert t["spx_ret_6m_pct"] is not None and t["rel_strength_6m_pct"] > 0


async def test_thesis_context_ranks_6m_return_in_universe(tmp_path):
    e = Env(tmp=tmp_path, watchlist=(), universe=("AAA", "BBB", "CCC", "DDD", "EEE"))
    for i, s in enumerate(("AAA", "BBB", "CCC", "DDD", "EEE")):
        e.broker.set_bars(s, make_bars(trend(260, 0.0005 + i * 0.0005)))
    await e.cycle.morning()
    ranks = {u["idea"]["symbol"]: u["context"]["technicals"]["ret_6m_universe_rank_pct"]
             for u in e.llm.of(ThesisMemo)}
    assert ranks["EEE"] == 100.0  # the strongest; screen hits are the top 20%


async def test_thesis_context_has_option_chain(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.broker.chains["AAA"] = ([date(2026, 12, 11), date(2026, 12, 18), date(2027, 1, 15),
                               date(2028, 1, 21)], [50.0, 95.0, 97.5, 100.0, 105.0, 200.0])
    e.broker.expiry_strikes[("AAA", date(2026, 12, 18))] = [95.0, 97.5, 100.0]
    e.broker.expiry_strikes[("AAA", date(2027, 1, 15))] = [50.0, 95.0, 100.0, 105.0, 200.0]
    e.broker.ivs["AAA"] = 28.0
    await e.cycle.morning()
    o = e.llm.of(ThesisMemo)[0]["context"]["options"]
    # weeklies (12/11) and expiries past the window (2028) are left out; strikes are
    # the ones listed for that expiry
    assert o["expiries"] == [
        {"expiry": "2026-12-18", "strikes_near_price": [95.0, 97.5, 100.0]},
        {"expiry": "2027-01-15", "strikes_near_price": [95.0, 100.0, 105.0]},
    ]
    assert o["implied_vol_pct"] == 28.0


async def test_option_strikes_failure_skips_that_expiry(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    e.broker.chains["AAA"] = ([date(2026, 12, 18), date(2027, 1, 15)], [100.0])
    real = e.broker.option_strikes

    async def flaky(symbol, expiry):
        if expiry == date(2026, 12, 18):
            raise TimeoutError("slow")
        return await real(symbol, expiry)

    e.broker.option_strikes = flaky
    await e.cycle.morning()
    o = e.llm.of(ThesisMemo)[0]["context"]["options"]
    assert [x["expiry"] for x in o["expiries"]] == ["2027-01-15"]


async def test_thesis_context_options_none_without_chain(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())
    await e.cycle.morning()
    assert e.llm.of(ThesisMemo)[0]["context"]["options"] is None


async def test_option_chain_failure_does_not_stop_the_memo(tmp_path):
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=())

    async def boom(symbol):
        raise TimeoutError("ib slow")

    e.broker.option_chain = boom
    await e.cycle.morning()
    (u,) = e.llm.of(ThesisMemo)
    assert u["context"]["options"] is None
    assert len(e.cycle.candidates) == 1


# ---------- telling the owner when nothing is proposed ----------

async def test_all_dropped_sends_one_summary(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s)),
                  risk=REJECT)
    e = Env(tmp=tmp_path, watchlist=("AAA", "BBB"), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    (text,) = [t for t in e.notes.texts if "No entry proposals" in t]
    assert "2 candidates" in text
    assert "AAA" in text and "BBB" in text and "risk_officer" in text
    assert "crowded trade" in text


async def test_summary_reasons_are_shortened(tmp_path):
    long_reason = RiskVerdict(decision="reject", reasons=["x" * 500])
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s)),
                  risk=long_reason)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    (text,) = [t for t in e.notes.texts if "No entry proposals" in t]
    assert len(text) < 400


async def test_no_candidates_says_so(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=None)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert any("No entry proposals today: the morning meeting found no candidates" in t
               for t in e.notes.texts)


async def test_no_summary_when_something_is_proposed(env):
    await env.cycle.morning()
    await env.cycle.proposals()
    assert env.submitted()
    assert not any("No entry proposals" in t for t in env.notes.texts)


async def test_risk_officer_is_told_the_account_mode(tmp_path):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s)),
                  risk=REJECT)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    (ro,) = e.llm.of(RiskVerdict)
    assert ro["mode"] == e.cycle._settings.mandate.mode


async def test_risk_context_says_how_far_the_earnings_calendar_reaches(tmp_path):
    from pm_agent.data.calendars import EarningsDates
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s)),
                  risk=REJECT)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)

    async def earnings(universe, today):
        return EarningsDates({}, through=date(2026, 12, 22))

    e.cycle._earnings_fn = earnings
    await e.cycle.morning()
    await e.cycle.proposals()
    (ro,) = e.llm.of(RiskVerdict)
    assert ro["context"]["earnings_calendar_through"] == "2026-12-22"


def test_risk_officer_prompt_explains_the_calendar_horizon():
    from pm_agent.brain.prompts import RISK_OFFICER_SYSTEM
    assert "earnings_calendar_through" in RISK_OFFICER_SYSTEM


# ---------- a market that ran a little past the memo's entry ----------
# The memo's entry is a daily-bar level (the last close); the delayed quote is the open.
# Tolerance is 0.5%, but a normal gap is a fraction of the ATR (about 2.3 on these bars),
# so a small run-up re-anchors the entry to the market when the trade still pays 2:1.

async def _run_one(tmp_path, **memo_kw):
    llm = FakeLLM(regime=RISK_ON,
                  thesis=thesis_by_idea(lambda s: stock_memo(s, **memo_kw)), risk=PASS)
    e = Env(tmp=tmp_path, watchlist=("AAA",), universe=(), llm=llm)
    await e.cycle.morning()
    await e.cycle.proposals()
    return e


async def test_stock_small_run_above_entry_reanchors_to_market(tmp_path):
    # mid 100 is 1.0% over the 99 entry (> 0.5% tolerance) but under half an ATR;
    # stop 94 / target 115 still pays 15 for 6 at the market (2.5:1).
    e = await _run_one(tmp_path, entry=99.0, stop=94.0, target=115.0)
    (p,) = e.submitted()
    assert p.limit_price == pytest.approx(100.0)
    assert p.memo.entry == pytest.approx(100.0)
    assert p.stop_price == pytest.approx(94.0) and p.memo.target == pytest.approx(115.0)
    assert p.max_loss_usd == pytest.approx(p.qty * 6.0)  # sized on the real risk per share


async def test_stock_run_above_entry_dropped_when_reward_risk_falls_below_two(tmp_path):
    # Same 1.0% gap, but the target is close: 8 for 6 at the market is 1.3:1.
    e = await _run_one(tmp_path, entry=99.0, stop=94.0, target=108.0)
    assert e.submitted() == []
    (d,) = [d for d in e.dropped() if d["stage"] == "quote"]
    assert "reward" in d["reason"] and "1.3" in d["reason"]
    assert e.llm.of(RiskVerdict) == []


async def test_stock_run_above_entry_beyond_half_an_atr_still_dropped(tmp_path):
    # 2% over the entry is almost a whole ATR: the idea has left without us.
    e = await _run_one(tmp_path, entry=98.0, stop=93.0, target=120.0)
    assert e.submitted() == []
    assert any("entry far from market" in d["reason"] for d in e.dropped())


# ---------- daily fallback idea (paper only) ----------

REVISE = RiskVerdict(decision="revise", reasons=["event risk unverified"])


def fallback_env(tmp_path, *, risk=REJECT, watch=("AAA", "BBB"), mandate=None, **limits):
    llm = FakeLLM(regime=RISK_ON, thesis=thesis_by_idea(lambda s: stock_memo(s)), risk=risk)
    e = Env(tmp=tmp_path, watchlist=watch, universe=(), llm=llm)
    s = e.settings.model_copy(update={
        "limits": Limits(**{"fallback_idea": True, **limits}),
        "mandate": mandate or Mandate()})
    e.settings = e.cycle._settings = e.approvals._settings = s
    return e


async def _propose(e):
    await e.cycle.morning()
    await e.cycle.proposals()
    return e.submitted()


async def test_fallback_sends_one_idea_at_half_size_with_objections(tmp_path):
    (p,) = await _propose(fallback_env(tmp_path, risk=REJECT))
    # 1% of 5,000 over a 5.00 stop distance is 10 shares, capped at 20% of NAV = 10
    assert p.fallback and p.qty == 5
    assert p.max_loss_usd == pytest.approx(25.0) and p.exposure_usd == pytest.approx(500.0)
    assert p.verdict.decision == "reject" and "crowded trade" in p.verdict.reasons


async def test_fallback_prefers_revise_over_reject(tmp_path):
    e = fallback_env(tmp_path, risk=[REJECT, REVISE])
    (p,) = await _propose(e)
    assert p.instrument.symbol == "BBB"


async def test_no_fallback_when_an_idea_passes(tmp_path):
    subs = await _propose(fallback_env(tmp_path, risk=[REJECT, PASS]))
    assert [(p.instrument.symbol, p.fallback) for p in subs] == [("BBB", False)]


async def test_no_second_entry_the_same_day(tmp_path):
    e = fallback_env(tmp_path)
    await _propose(e)
    assert len(await _propose(e)) == 1


@pytest.mark.parametrize("kw", [{"fallback_idea": False},
                                {"mandate": Mandate(mode="live", live_trading=True)},
                                {"mandate": Mandate(mode="dry_run")}])
async def test_fallback_is_off_by_default_and_paper_only(tmp_path, kw):
    assert Limits().fallback_idea is False
    assert await _propose(fallback_env(tmp_path, **kw)) == []


async def test_fallback_never_breaks_a_hard_limit(tmp_path):
    e = fallback_env(tmp_path, regime_budget_pct={"risk_on": 5, "neutral": 5, "risk_off": 5})
    assert await _propose(e) == []
    assert any(d["stage"] == "fallback" and "gross exposure" in d["reason"]
               for d in e.dropped())


async def test_fallback_needs_a_risk_review(tmp_path):
    assert await _propose(fallback_env(tmp_path, risk=None)) == []


async def test_fallback_can_halve_an_idea_that_was_too_big_for_the_budget(tmp_path):
    e = fallback_env(tmp_path, risk=PASS,
                     regime_budget_pct={"risk_on": 12, "neutral": 12, "risk_off": 12})
    (p,) = await _propose(e)
    assert p.fallback and p.exposure_usd == pytest.approx(500.0)


async def test_candidates_survive_a_portfolio_failure(tmp_path):
    e = fallback_env(tmp_path)
    await e.cycle.morning()
    real = e.cycle.portfolio

    async def down():
        raise TimeoutError

    e.cycle.portfolio = down
    with pytest.raises(TimeoutError):
        await e.cycle.proposals()
    e.cycle.portfolio = real
    await e.cycle.proposals()
    assert len(e.submitted()) == 1


@pytest.mark.parametrize("entered, closes", [
    (datetime(2026, 12, 1, 15, 0, tzinfo=UTC), True),    # 5 sessions before Tue 8 Dec
    (datetime(2026, 12, 2, 15, 0, tzinfo=UTC), False)])  # 4 sessions
async def test_fallback_trade_is_closed_after_five_sessions(tmp_path, entered, closes):
    e = fallback_env(tmp_path)
    p = e.agent_entry(stk("AAA"), 5)
    e.store.save_proposal(p.model_copy(update={"created_at": entered, "fallback": True}))
    e.broker.add_position(pos(stk("AAA"), 5))
    e.llm.handlers[ReviewAction] = ReviewAction(action="hold", new_stop=None, reason="ok")
    await e.cycle.review()
    subs = e.submitted()
    assert [(x.kind, x.qty, x.fallback) for x in subs] == ([("exit", 5, True)] if closes else [])


async def test_ordinary_trade_has_no_time_limit(tmp_path):
    e = fallback_env(tmp_path)
    p = e.agent_entry(stk("AAA"), 5)
    e.store.save_proposal(p.model_copy(update={
        "created_at": datetime(2026, 11, 2, 15, 0, tzinfo=UTC)}))
    e.broker.add_position(pos(stk("AAA"), 5))
    e.llm.handlers[ReviewAction] = ReviewAction(action="hold", new_stop=None, reason="ok")
    await e.cycle.review()
    assert e.submitted() == []


# ---------- quote and market-data retries, option alerts ----------


def option_env(tmp_path, *, watchlist=("AAPL",), thesis=None) -> Env:
    llm = FakeLLM(regime=RISK_ON,
                  thesis=thesis_by_idea(thesis or (lambda s: call_memo(s))),
                  risk=PASS)
    return Env(tmp=tmp_path, watchlist=watchlist, universe=(), llm=llm)


def price_option(e, bid=0.39, ask=0.41):
    e.broker.set_quote(OPT, bid=bid, ask=ask, last=None, ts=NOW)


async def test_option_quote_that_arrives_late_is_still_proposed(tmp_path):
    e = option_env(tmp_path)

    def arrive():
        price_option(e)
        e.broker.set_liquidity(OPT, GOOD_OPT_LIQ)

    e.on_sleep = arrive
    await e.cycle.morning()
    await e.cycle.proposals()
    (p,) = e.submitted()
    assert p.instrument == OPT
    assert e.dropped() == []
    assert e.sleeps == [90.0]


async def test_option_with_missing_open_interest_is_retried_before_review(tmp_path):
    e = option_env(tmp_path)
    price_option(e)
    e.broker.set_liquidity(OPT, Liquidity(adv=None, spread_pct=5.0, open_interest=None))
    e.on_sleep = lambda: e.broker.set_liquidity(OPT, GOOD_OPT_LIQ)
    await e.cycle.morning()
    await e.cycle.proposals()
    assert len(e.submitted()) == 1
    assert len(e.llm.of(RiskVerdict)) == 1  # not reviewed until the data was complete


async def test_option_whose_price_moved_during_the_review_is_repriced(tmp_path):
    e = option_env(tmp_path)
    price_option(e)
    e.broker.set_liquidity(OPT, GOOD_OPT_LIQ)

    def review(payload):
        price_option(e, bid=0.44, ask=0.46)
        return PASS

    e.llm.handlers[RiskVerdict] = review
    await e.cycle.morning()
    await e.cycle.proposals()
    (p,) = e.submitted()
    assert p.limit_price == pytest.approx(0.45)
    assert len(e.llm.of(RiskVerdict)) == 2  # the new price was reviewed too


async def test_timeout_while_quoting_is_retried(env):
    calls = []
    orig = env.broker.quote

    async def flaky(inst):
        calls.append(inst)
        if len(calls) == 1:
            raise TimeoutError
        return await orig(inst)

    env.broker.quote = flaky
    await env.cycle.morning()
    env.cycle.candidates = env.cycle.candidates[:1]
    await env.cycle.proposals()
    assert len(env.submitted()) == 1


async def test_data_retries_stop_after_two_waits_and_option_drop_is_alerted(tmp_path):
    e = option_env(tmp_path, watchlist=("AAPL", "BBB"),
                   thesis=lambda s: call_memo(s) if s == "AAPL" else stock_memo(s))
    await e.cycle.morning()
    await e.cycle.proposals()
    assert [p.instrument.symbol for p in e.submitted()] == ["BBB"]
    assert e.sleeps == [90.0, 90.0]
    assert [d["symbol"] for d in e.dropped()] == ["AAPL"]  # logged once, not per try
    (alert,) = [t for t in e.notes.texts if t.startswith("Option ideas not sent")]
    assert "AAPL long call (quote): no quote" in alert


async def test_option_data_failures_in_morning_are_alerted(tmp_path):
    e = option_env(tmp_path, thesis=lambda s: stock_memo(s))

    async def boom(symbol):
        raise TimeoutError

    e.broker.option_chain = boom
    await e.cycle.morning()
    (alert,) = [t for t in e.notes.texts if t.startswith("Option data missing")]
    assert "AAPL: option chain failed (TimeoutError)" in alert
    assert e.sleeps == [5.0]  # asked twice before giving up


async def test_review_alerts_on_unfilled_option_entry(env):
    p = entry(OPT, 1, "working", exposure=40.0, max_loss=40.0)
    env.store.save_proposal(p)
    await env.cycle.review()
    assert any("Option order not filled yet: AAPL" in t for t in env.notes.texts)


async def test_review_alerts_when_an_agent_option_is_missing_at_broker(env):
    env.agent_entry(OPT, 1)
    await env.cycle.review()
    assert any("AAPL option position is not at the broker" in t for t in env.notes.texts)
