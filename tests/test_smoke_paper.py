"""Safety logic of ``scripts/smoke_paper.py`` against FakeBroker and a fake notifier.

The script itself is never run here (it needs a real IB Gateway and Telegram bot); these
tests import its module and drive ``run_smoke`` with test doubles.
"""

import asyncio
import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pm_agent.config import Limits, Mandate, Schedule, Settings
from pm_agent.models import Instrument, Proposal, Quote
from tests.fakes import FakeBroker

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "smoke_paper.py"
_spec = importlib.util.spec_from_file_location("smoke_paper", _PATH)
smoke = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(smoke)  # type: ignore[union-attr]

AAPL = Instrument(kind="STK", symbol="AAPL")
OWNER = 4242


def settings(mode: str = "paper") -> Settings:
    return Settings(mandate=Mandate(mode=mode), limits=Limits(), schedule=Schedule(),
                    watchlist=[])


def broker(account: str = "DU123") -> FakeBroker:
    fb = FakeBroker(account=account, nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    return fb


class FakeNotifier:
    """Answers each proposal with ``decision`` (True approve, False reject, None never)."""

    def __init__(self, decision: bool | None) -> None:
        self.decision = decision
        self.started = self.stopped = False
        self.proposals: list[Proposal] = []
        self.texts: list[str] = []
        self.outcomes: list[str] = []
        self.gate = None

    def attach(self, gate) -> None:
        self.gate = gate

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def send(self, text: str) -> None:
        self.texts.append(text)

    async def send_proposal(self, p: Proposal) -> None:
        self.proposals.append(p)
        if self.decision is not None:
            async def tap() -> None:
                self.outcomes.append(await self.gate.on_decision(p.id, self.decision, OWNER))
            asyncio.get_running_loop().create_task(tap())


async def run(fb, note, mode="paper", **kw):
    out: list[str] = []
    kw.setdefault("timeout_s", 1.0)
    code = await smoke.run_smoke(settings(mode), fb, note, owner_chat_id=OWNER,
                                 out=out.append, poll_s=0.001, wait_s=0.2, **kw)
    return code, "\n".join(out)


# -- refusals ----------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["dry_run", "live"])
async def test_refuses_non_paper_mode_before_connecting(mode):
    fb, note = broker(), FakeNotifier(True)
    code, out = await run(fb, note, mode=mode)
    assert code == smoke.EXIT_REFUSED
    assert "paper" in out and "SMOKE OK" not in out
    assert not fb.connected and not note.started
    assert fb.placed_entries == []


@pytest.mark.parametrize("account", ["U1234567", "", "du123"])
async def test_refuses_non_DU_account_and_disconnects(account):
    fb, note = broker(account), FakeNotifier(True)
    code, out = await run(fb, note)
    assert code == smoke.EXIT_REFUSED
    assert "DU" in out and "SMOKE OK" not in out
    assert not fb.connected
    assert note.proposals == [] and fb.placed_entries == []


def test_check_mode_and_account_helpers():
    smoke.check_mode(settings("paper"))
    for mode in ("dry_run", "live"):
        with pytest.raises(smoke.SmokeRefused):
            smoke.check_mode(settings(mode))
    smoke.check_account("DU999")
    with pytest.raises(smoke.SmokeRefused):
        smoke.check_account("U999")


# -- far-away limit ------------------------------------------------------------------------

def q(bid=None, ask=None, last=None) -> Quote:
    return Quote(bid=bid, ask=ask, last=last, ts=datetime.now(UTC))


def test_far_limit_is_half_the_last_rounded_down_to_the_tick():
    assert smoke.far_limit(q(200.0, 200.1, 200.05)) == 100.02  # 100.025 -> down
    assert smoke.far_limit(q(last=123.45)) == 61.72
    assert smoke.far_limit(q(last=0.03)) == 0.01  # never below one tick


def test_far_limit_falls_back_to_mid_then_bid():
    assert smoke.far_limit(q(99.0, 101.0, float("nan"))) == 50.0
    assert smoke.far_limit(q(bid=80.0, last=None)) == 40.0


def test_far_limit_without_any_price_raises():
    with pytest.raises(smoke.SmokeError):
        smoke.far_limit(q(float("nan"), None, float("nan")))


def test_smoke_proposal_is_clearly_marked_and_far_from_market():
    p = smoke.smoke_proposal(100.02, datetime.now(UTC))
    assert p.id.startswith("SMOKE-") and p.order_ref.startswith("pm-SMOKE-")
    assert (p.kind, p.side, p.qty, p.instrument) == ("entry", "BUY", 1, AAPL)
    assert p.stop_price is None  # one plain limit order: no bracket child to clean up
    assert p.limit_price == 100.02


# -- approve / reject / timeout ------------------------------------------------------------

async def test_approve_places_far_limit_then_cancels_and_prints_smoke_ok():
    fb, note = broker(), FakeNotifier(True)
    code, out = await run(fb, note)
    assert code == 0
    assert out.rstrip().endswith("SMOKE OK")
    assert "DU123" in out and "5,000.00" in out and "AAPL" in out
    (placed,) = fb.placed_entries
    assert placed.id.startswith("SMOKE-") and placed.qty == 1 and placed.side == "BUY"
    assert placed.limit_price == 100.0  # 200.01 * 0.5 rounded down to the cent
    assert fb.cancelled == [1]
    assert await fb.open_orders() == []
    assert note.outcomes == ["approved"]
    assert note.started and note.stopped and not fb.connected


@pytest.mark.parametrize("decision", [False, None])
async def test_reject_or_timeout_places_nothing(decision):
    fb, note = broker(), FakeNotifier(decision)
    code, out = await run(fb, note, timeout_s=0.05)
    assert code == smoke.EXIT_NOT_APPROVED
    assert "SMOKE OK" not in out and "nothing was placed" in out
    assert fb.placed_entries == [] and fb.cancelled == []
    assert len(note.proposals) == 1
    assert note.stopped and not fb.connected


async def test_late_approval_after_timeout_is_ignored():
    fb, note = broker(), FakeNotifier(None)
    code, _ = await run(fb, note, timeout_s=0.01)
    assert code == smoke.EXIT_NOT_APPROVED
    assert await note.gate.on_decision(note.proposals[0].id, True, OWNER) == "expired"
    assert fb.placed_entries == []


async def test_gate_ignores_other_ids_and_second_taps():
    gate = smoke.DecisionGate("SMOKE-abc", datetime.now(UTC))
    assert await gate.on_decision("other", True, OWNER) == "ignored"
    assert await gate.on_decision("SMOKE-abc", False, OWNER) == "rejected"
    assert await gate.on_decision("SMOKE-abc", True, OWNER) == "ignored"
    assert await gate.wait(1.0) is False


# -- cleanup -------------------------------------------------------------------------------

class BreaksAfterPlace(FakeBroker):
    """open_orders raises once, right after the entry is placed."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.armed = True

    async def open_orders(self):
        if self.placed_entries and self.armed:
            self.armed = False
            raise ConnectionError("gateway hiccup")
        return await super().open_orders()


async def test_exception_after_place_still_cancels_the_order():
    fb = BreaksAfterPlace(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    note = FakeNotifier(True)
    code, out = await run(fb, note)
    assert code == smoke.EXIT_FAILED
    assert "SMOKE OK" not in out and "ConnectionError" in out
    assert fb.cancelled == [1] and await fb.open_orders() == []
    assert note.stopped and not fb.connected


class Hangs(FakeBroker):
    """After the entry is placed, open_orders never returns (until cancelled)."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.hang = asyncio.Event()

    async def open_orders(self):
        if self.placed_entries and not self.hang.is_set():
            self.hang.set()
            await asyncio.Event().wait()
        return await super().open_orders()


async def test_ctrl_c_while_order_is_resting_cancels_it():
    fb = Hangs(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    note = FakeNotifier(True)
    task = asyncio.create_task(smoke.run_smoke(settings(), fb, note, owner_chat_id=OWNER,
                                               out=lambda s: None, poll_s=0.001,
                                               wait_s=0.2, timeout_s=1.0))
    await asyncio.wait_for(fb.hang.wait(), 1.0)
    task.cancel()  # what asyncio.run does on Ctrl-C
    with pytest.raises(asyncio.CancelledError):
        await task
    assert fb.cancelled == [1] and await fb.open_orders() == []
    assert note.stopped and not fb.connected


class PlaceRaisesAfterSending(FakeBroker):
    """place_entry sends the order, then raises: the id is never returned."""

    async def place_entry(self, p):
        await super().place_entry(p)
        raise TimeoutError("lost the reply")


async def test_order_placed_but_id_unknown_is_found_by_ref_and_cancelled():
    fb = PlaceRaisesAfterSending(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    note = FakeNotifier(True)
    code, _ = await run(fb, note)
    assert code == smoke.EXIT_FAILED
    assert fb.cancelled == [1] and await fb.open_orders() == []


async def test_cleanup_never_touches_other_orders():
    from pm_agent.broker.base import OpenOrder
    fb, note = broker(), FakeNotifier(True)
    fb.add_open_order(OpenOrder(order_ref="pm-agentlot", ib_order_id=50, instrument=AAPL,
                                side="SELL", qty=5, filled=0, kind="stop", price=150.0))
    code, _ = await run(fb, note)
    assert code == 0
    assert 50 not in fb.cancelled
    assert [o.ib_order_id for o in await fb.open_orders()] == [50]


async def test_order_that_never_shows_as_working_fails_and_is_cleaned_up():
    class Invisible(FakeBroker):
        async def open_orders(self):
            orders = await super().open_orders()
            # hidden from the "working" check, but cleanup still cancels by id
            return [] if not self.cancelled and self.placed_entries and self.hide else orders

        hide = True

    fb = Invisible(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    note = FakeNotifier(True)
    code, out = await run(fb, note)
    assert code == smoke.EXIT_FAILED
    assert "not seen as working" in out
    assert fb.cancelled == [1]


# -- fills (fix round 1) -------------------------------------------------------------------

async def test_fill_between_seen_poll_and_cancel_fails_loudly_without_smoke_ok():
    fb, note = broker(), FakeNotifier(True)
    fb.fill_during_cancel[1] = (1, 100.0)  # IB fills it just before our cancel lands
    state = smoke.SmokeState()
    code, out = await run(fb, note, state=state)
    assert code == smoke.EXIT_FAILED
    assert "SMOKE OK" not in out
    assert "FILLED 1 AAPL: sell by hand" in out
    assert "position may exist" in out.splitlines()[-1]
    assert state.filled == 1 and not state.clean


class FillsAtOnce(FakeBroker):
    """The entry fills (``qty``) before the script's first open-orders poll."""

    fill_qty = 1.0

    async def place_entry(self, p):
        ids = await super().place_entry(p)
        await self.emit_fill(ids[0], qty=self.fill_qty, price=100.0)
        return ids


async def test_fill_before_first_poll_is_reported_as_filled():
    fb = FillsAtOnce(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    code, out = await run(fb, FakeNotifier(True))
    assert code == smoke.EXIT_FAILED
    assert "SMOKE OK" not in out
    assert "FILLED 1 AAPL: sell by hand" in out
    assert "position may exist" in out.splitlines()[-1]


async def test_partial_fill_cancels_rest_and_last_line_says_position_may_exist():
    fb = FillsAtOnce(account="DU123", nav=5_000.0)
    fb.fill_qty = 0.5
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    state = smoke.SmokeState()
    code, out = await run(fb, FakeNotifier(True), state=state)
    assert code == smoke.EXIT_FAILED
    assert fb.cancelled == [1] and await fb.open_orders() == []
    assert "FILLED 0.5 AAPL: sell by hand" in out
    last = out.splitlines()[-1]
    assert "position may exist" in last and "no order left" not in last
    assert state.filled == 0.5 and not state.clean


async def test_success_marks_state_clean():
    state = smoke.SmokeState()
    code, _ = await run(broker(), FakeNotifier(True), state=state)
    assert code == 0 and state.clean and state.filled == 0
    assert state.order_ref.startswith("pm-SMOKE-")


# -- interrupted cleanup (M3) --------------------------------------------------------------

class CannotCancel(FakeBroker):
    async def cancel(self, ib_order_id):
        raise RuntimeError("gateway gone")

    async def open_orders(self):
        if self.placed_entries and not getattr(self, "_failed", False):
            self._failed = True
            raise ConnectionError("hiccup")  # forces the cleanup path
        return await super().open_orders()


async def test_unconfirmed_cleanup_leaves_state_dirty_and_message_warns():
    fb = CannotCancel(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    state = smoke.SmokeState()
    code, out = await run(fb, FakeNotifier(True), state=state)
    assert code == smoke.EXIT_FAILED and "WARNING" in out
    assert not state.clean
    msg = smoke.interrupted_message(state)
    assert "WARNING" in msg and state.order_ref in msg and "by hand" in msg


async def test_ctrl_c_cleanup_marks_state_clean():
    fb = Hangs(account="DU123", nav=5_000.0)
    fb.set_quote(AAPL, bid=199.98, ask=200.02, last=200.01)
    state = smoke.SmokeState()
    task = asyncio.create_task(smoke.run_smoke(settings(), fb, FakeNotifier(True),
                                               owner_chat_id=OWNER, out=lambda s: None,
                                               poll_s=0.001, wait_s=0.2, timeout_s=1.0,
                                               state=state))
    await asyncio.wait_for(fb.hang.wait(), 1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert state.clean
    assert "WARNING" not in smoke.interrupted_message(state)


def test_interrupted_message_cases():
    assert "nothing" in smoke.interrupted_message(smoke.SmokeState())
    dirty = smoke.SmokeState(order_ref="pm-SMOKE-x")
    assert "WARNING" in smoke.interrupted_message(dirty)
    assert "pm-SMOKE-x" in smoke.interrupted_message(dirty)
    filled = smoke.SmokeState(order_ref="pm-SMOKE-x", filled=1, clean=False)
    assert "FILLED 1 AAPL" in smoke.interrupted_message(filled)
    clean = smoke.SmokeState(order_ref="pm-SMOKE-x", clean=True)
    assert "WARNING" not in smoke.interrupted_message(clean)


# -- final review M6: one Claude API call ------------------------------------------------

class PingLLM:
    def __init__(self, answer="ok") -> None:
        self.answer = answer
        self.calls: list[dict] = []

    async def parse(self, *, system, user, schema, effort):
        self.calls.append({"schema": schema, "effort": effort})
        if self.answer == "raise":
            raise RuntimeError("no api key")
        if self.answer is None:
            return None  # ClaudeLLM.parse returns None on any API failure
        return schema(ok=True)


async def test_llm_check_ok_then_smoke_ok():
    fb, note, llm = broker(), FakeNotifier(True), PingLLM()
    code, out = await run(fb, note, llm=llm)
    assert code == smoke.EXIT_OK and out.rstrip().endswith("SMOKE OK")
    assert "LLM CHECK OK" in out
    assert len(llm.calls) == 1 and llm.calls[0]["effort"] == "low"


@pytest.mark.parametrize("answer", [None, "raise"])
async def test_llm_check_failure_is_not_smoke_ok_and_orders_are_unchanged(answer):
    fb, note = broker(), FakeNotifier(True)
    code, out = await run(fb, note, llm=PingLLM(answer))
    assert code == smoke.EXIT_LLM_FAILED and code != 0
    assert "LLM CHECK FAILED" in out and "SMOKE OK" not in out
    # the order part ran exactly as without the check
    (placed,) = fb.placed_entries
    assert placed.id.startswith("SMOKE-") and placed.limit_price == 100.0
    assert fb.cancelled == [1] and await fb.open_orders() == []
    assert any("LLM CHECK FAILED" in t for t in note.texts)
