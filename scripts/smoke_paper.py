"""Paper-account smoke test: IB Gateway + Telegram + one order placed and cancelled.

Run it yourself (the owner), with the agent STOPPED (``launchctl unload``): two programs
polling the same Telegram bot get in each other's way.

    uv run python scripts/smoke_paper.py            # wait up to 300 s for your answer
    uv run python scripts/smoke_paper.py --timeout 600

What it does, in order:

1. Refuses to run unless ``mode: paper`` in ``config/mandate.yaml``.
2. Connects to IB Gateway with the agent's own ``IBBroker`` (its own client id, 93 by
   default, so it does not clash with a running agent) and refuses any account that does
   not start with ``DU`` (paper).
3. Prints the account id, NAV in USD and one AAPL quote.
4. Sends a Telegram TEST proposal: BUY 1 AAPL, limit at half the last price (rounded
   down to the cent), so it cannot fill. Its id starts ``SMOKE-`` and its IB order
   reference ``pm-SMOKE-``: it can't be mistaken for an agent trade.
5. Approve: places the order, checks IB shows it working, cancels it, checks it is
   gone, and checks IB's executions that it never filled (a filled order also vanishes
   from the open orders). Reject or no answer: places nothing.
6. Prints ``SMOKE OK`` only if every step passed. If the order filled it says
   ``FILLED n AAPL: sell by hand`` and exits 1.

Before step 2 it also makes one tiny Claude API call through the agent's own
``ClaudeLLM`` (a structured ``{"ok": true}`` answer, effort low; its token count goes to a
throwaway in-memory store, not the agent's database) and prints ``LLM CHECK OK`` or
``LLM CHECK FAILED``. The IB and Telegram steps run the same either way, but a failed
check is never ``SMOKE OK``: it ends ``LLM CHECK FAILED ... SMOKE NOT OK`` and exits 4.

The ``pm-`` prefix on the order reference is required: ``IBBroker.cancel`` refuses to
touch orders without it (those are treated as the owner's manual orders).

Nothing is written to the agent's database (``data/pm-agent.sqlite``): the proposal lives
only in this process. Whatever happens after the order is sent (an error, Ctrl-C), the
script cancels it before exiting; if it cannot confirm that, it says so loudly and you
must cancel the ``pm-SMOKE-...`` order by hand in TWS or IBKR Mobile.

Exit codes: 0 SMOKE OK, 1 failed, 2 refused (not paper), 3 not approved, 4 everything
passed but the LLM check, 130 Ctrl-C.
"""

import argparse
import asyncio
import contextlib
import logging
import math
import os
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from pm_agent.broker.base import AccountSafetyError, Broker, BrokerModeError, OpenOrder
from pm_agent.config import Settings
from pm_agent.models import Instrument, Portfolio, Proposal, Quote

AAPL = Instrument(kind="STK", symbol="AAPL")
SMOKE_PREFIX = "SMOKE-"
TICK = Decimal("0.01")  # AAPL's tick (US stocks priced at 1 USD or more)
FAR_FRACTION = Decimal("0.5")  # limit = 50% of the last price: cannot fill
SMOKE_CLIENT_ID = 93  # the agent uses 17, the paper tests 91
APPROVAL_TIMEOUT_S = 300.0
WAIT_S = 15.0  # how long IB gets to show the order working / gone
POLL_S = 0.5  # open-orders polling interval (IB pacing)
FILL_LOOKBACK = timedelta(minutes=1)  # executions are read from before placing, minus this

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2
EXIT_NOT_APPROVED = 3
EXIT_LLM_FAILED = 4
EXIT_INTERRUPTED = 130


class SmokeError(RuntimeError):
    """A smoke step failed."""


class SmokeRefused(SmokeError):
    """Not a paper setup: the smoke test will not run."""


@dataclass
class SmokeState:
    """What ``main`` needs to tell the owner after an interrupt."""

    order_ref: str | None = None  # set once the order may have been sent
    clean: bool = False  # confirmed: no smoke order resting AND no smoke fills
    filled: float = 0.0  # AAPL bought by the smoke order (should stay 0)


def filled_message(n: float) -> str:
    return (f"FILLED {n:g} AAPL: sell by hand. The smoke order was executed, so a position "
            f"may exist: the paper account holds {n:g} AAPL from it.")


def interrupted_message(state: SmokeState) -> str:
    if state.order_ref is None:
        return "Interrupted before any order was sent; nothing to clean up."
    if state.filled:
        return f"Interrupted. {filled_message(state.filled)}"
    if state.clean:
        return "Interrupted. Cleanup confirmed: no smoke order is resting and it did not fill."
    return (f"WARNING: interrupted before cleanup was confirmed. Cancel any {state.order_ref} "
            "order by hand in TWS or IBKR Mobile NOW, and check for an AAPL position.")


# --- LLM check -------------------------------------------------------------------------

class LLMPing(BaseModel):
    ok: bool


async def llm_check(llm: Any, out: Callable[[str], None]) -> bool:
    """One tiny structured call through the agent's LLM client. Never raises."""
    try:
        r = await llm.parse(system="Health check of a trading agent's API access. "
                                   "Answer with ok = true.",
                            user='{"ping": true}', schema=LLMPing, effort="low")
    except Exception as e:  # noqa: BLE001 - the check reports, it never aborts the smoke
        out(f"LLM CHECK FAILED: {type(e).__name__}: {e}")
        return False
    if not isinstance(r, LLMPing) or not r.ok:
        out("LLM CHECK FAILED: no valid answer from Claude (API key or login, token "
            "budget, refusal or network: see the warning logged above)")
        return False
    out("LLM CHECK OK")
    return True


# --- pure helpers ---------------------------------------------------------------------

def check_mode(settings: Settings) -> None:
    mode = settings.mandate.mode
    if mode != "paper":
        raise SmokeRefused(f"mode is {mode!r} in config/mandate.yaml; the smoke test only "
                           "runs in paper mode")


def check_account(account: str) -> None:
    if not account.startswith("DU"):
        raise SmokeRefused(f"account {account!r} is not a paper account (paper ids start "
                           "with DU); log IB Gateway in to the paper account")


def _usable(x: float | None) -> bool:
    return x is not None and math.isfinite(x) and x > 0


def far_limit(q: Quote) -> float:
    """Half the last price (else mid, else bid), rounded DOWN to the tick, at least one
    tick. Far below the market, so the BUY cannot fill."""
    ref = next((x for x in (q.last, q.mid, q.bid) if _usable(x)), None)
    if ref is None:
        raise SmokeError("no usable AAPL price (last, mid and bid all missing). Check the "
                         "market-data subscriptions and paper data sharing, and run during "
                         "US market hours")
    steps = (Decimal(str(ref)) * FAR_FRACTION / TICK).to_integral_value(rounding=ROUND_FLOOR)
    return float(max(steps * TICK, TICK))


def smoke_proposal(limit: float, now: datetime) -> Proposal:
    """BUY 1 AAPL at ``limit``, no stop (one plain limit order, no bracket child)."""
    return Proposal(id=f"{SMOKE_PREFIX}{uuid.uuid4().hex[:12]}", created_at=now,
                    kind="entry", instrument=AAPL, side="BUY", qty=1, limit_price=limit,
                    stop_price=None, max_loss_usd=limit, exposure_usd=limit, memo=None,
                    verdict=None, regime="neutral")


class DecisionGate:
    """Stands in for ``Approvals`` behind ``TelegramNotifier``: records the owner's one
    tap on the smoke proposal. No store, no limits, no execution."""

    def __init__(self, proposal_id: str, expires_at: datetime,
                 owner_chat_id: int | None = None) -> None:
        self._id = proposal_id
        self._expires = expires_at
        self._owner = owner_chat_id
        self._event = asyncio.Event()
        self._decision: bool | None = None
        self._closed = False

    def expires_at(self, p: Proposal) -> datetime:
        return self._expires

    async def on_decision(self, proposal_id: str, approve: bool, chat_id: int) -> str:
        if proposal_id != self._id or (self._owner is not None and chat_id != self._owner):
            return "ignored"
        if self._decision is not None:
            return "ignored"
        if self._closed:
            return "expired"
        self._decision = approve
        self._event.set()
        return "approved" if approve else "rejected"

    async def wait(self, timeout_s: float) -> bool | None:
        """True approved, False rejected, None no answer in time (later taps: expired)."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._event.wait(), timeout_s)
        self._closed = True
        return self._decision


# --- the run ----------------------------------------------------------------------------

def _utcnow() -> datetime:
    return datetime.now(UTC)


async def _send(notifier: Any, text: str, out: Callable[[str], None]) -> None:
    try:
        await notifier.send(text)
    except Exception as e:
        out(f"(Telegram message failed: {type(e).__name__}: {e})")


def _mine(orders: list[OpenOrder], p: Proposal, ids: set[int]) -> list[OpenOrder]:
    return [o for o in orders if o.ib_order_id in ids or o.order_ref == p.order_ref]


async def _poll(broker: Broker, until: Callable[[list[OpenOrder]], bool], wait_s: float,
                poll_s: float, tolerate_errors: bool = False) -> list[OpenOrder] | None:
    """Re-read open orders until ``until(orders)``; the last orders, or None on timeout."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_s
    while True:
        try:
            orders = await broker.open_orders()
            if until(orders):
                return orders
        except Exception:
            if not tolerate_errors:
                raise
        if loop.time() >= deadline:
            return None
        await asyncio.sleep(poll_s)


async def _fills(broker: Broker, p: Proposal, since: datetime) -> float:
    """AAPL bought by the smoke order. Needed because open_orders drops Filled orders
    too: an order missing from it may have filled, not been cancelled."""
    return sum(ev.qty for ev in await broker.executions(since)
               if ev.order_ref == p.order_ref)


async def _cleanup(broker: Broker, p: Proposal, placed: list[int], since: datetime,
                   state: SmokeState, out: Callable[[str], None], wait_s: float,
                   poll_s: float) -> None:
    """Cancel every order of the smoke proposal (known ids, plus any open order with its
    ref: place may have sent it and then failed), confirm they are gone, then check for
    fills. Sets ``state.clean`` only when both are confirmed."""
    ids = set(placed)
    try:
        ids |= {o.ib_order_id for o in _mine(await broker.open_orders(), p, set())}
    except Exception as e:
        out(f"cleanup: could not read open orders ({type(e).__name__}: {e})")
    for oid in sorted(ids):
        try:
            await broker.cancel(oid)
            out(f"cleanup: cancel sent for order {oid}")
        except LookupError:
            pass  # not open (any more)
        except Exception as e:
            out(f"cleanup: cancel of order {oid} failed ({type(e).__name__}: {e})")
    gone = await _poll(broker, lambda os: not _mine(os, p, ids), wait_s, poll_s,
                       tolerate_errors=True)
    if gone is None:
        out(f"WARNING: could not confirm that the smoke order {p.order_ref} "
            f"(ids {sorted(ids) or 'unknown'}) is cancelled. Cancel it by hand in TWS or "
            "IBKR Mobile NOW. It may also have filled: check for an AAPL position.")
        return
    try:
        n = await _fills(broker, p, since)
    except Exception as e:
        out(f"cleanup: no smoke order is left resting, but fills could not be checked "
            f"({type(e).__name__}: {e}); a position may exist: check AAPL in TWS.")
        return
    state.filled = n
    if n:
        out(f"cleanup: no smoke order is left resting, but it FILLED. {filled_message(n)}")
        return
    state.clean = True
    out("cleanup: no smoke order is left resting at IB, and it did not fill.")


async def run_smoke(settings: Settings, broker: Broker, notifier: Any, *,
                    owner_chat_id: int | None = None,
                    out: Callable[[str], None] = print,
                    timeout_s: float = APPROVAL_TIMEOUT_S, wait_s: float = WAIT_S,
                    poll_s: float = POLL_S,
                    clock: Callable[[], datetime] = _utcnow,
                    state: SmokeState | None = None, llm: Any | None = None) -> int:
    """The whole smoke test; returns the exit code. See the module docstring.
    ``llm``: the agent's LLM client for the one-call check (None: check skipped)."""
    state = state if state is not None else SmokeState()
    try:
        check_mode(settings)
    except SmokeRefused as e:
        out(f"REFUSED: {e}")
        return EXIT_REFUSED
    llm_ok = True if llm is None else await llm_check(llm, out)
    connected = started = sending = done = False
    placed: list[int] = []
    p: Proposal | None = None
    since = clock()
    try:
        account = await broker.connect()
        connected = True
        check_account(account)
        out(f"Account: {account}")
        nav = await broker.nav_usd()
        out(f"NAV: {nav:,.2f} USD")
        q = await broker.quote(AAPL)
        out(f"AAPL quote: bid {q.bid} ask {q.ask} last {q.last} (at {q.ts:%H:%M:%S} UTC)")
        p = smoke_proposal(far_limit(q), clock())
        out(f"Test proposal {p.id}: BUY 1 AAPL limit {p.limit_price:.2f} (cannot fill)")

        gate = DecisionGate(p.id, clock() + timedelta(seconds=timeout_s), owner_chat_id)
        notifier.attach(gate)
        await notifier.start()
        started = True
        await notifier.send(f"SMOKE TEST from scripts/smoke_paper.py (account {account}). "
                            f"The next proposal ({p.id}) is a test: Approve places BUY 1 "
                            f"AAPL at {p.limit_price:.2f} (far below the market) and "
                            "cancels it at once. Reject places nothing.")
        await notifier.send_proposal(p)
        out(f"Sent to Telegram. Waiting up to {timeout_s:g}s for Approve or Reject...")
        decision = await gate.wait(timeout_s)
        if decision is not True:
            why = "rejected" if decision is False else f"no answer within {timeout_s:g}s"
            out(f"Not approved ({why}): nothing was placed. SMOKE INCOMPLETE "
                "(order placement and cancel were not tested).")
            await _send(notifier, f"Smoke test {p.id}: {why}; nothing was placed.", out)
            return EXIT_NOT_APPROVED

        # A minute of slack: IB's execution times use its own clock.
        since = clock() - FILL_LOOKBACK
        state.order_ref = p.order_ref
        sending = True  # from here on, the finally block cleans up
        placed = list(await broker.place_entry(p))
        out(f"Approved. Placed order(s) {placed} (ref {p.order_ref}).")
        ids = set(placed)
        seen = await _poll(broker, lambda os: bool(_mine(os, p, ids)), wait_s, poll_s)
        if seen is None:
            raise SmokeError(f"order {placed} not seen as working at IB within {wait_s:g}s")
        mine = _mine(seen, p, ids)
        if any(o.filled > 0 for o in mine):
            raise SmokeError(f"the smoke order shows fills {[o.filled for o in mine]}; "
                             "cancelling the rest")
        for o in mine:
            out(f"Working at IB: order {o.ib_order_id} {o.side} {o.qty:g} "
                f"{o.instrument.symbol} limit {o.price}")
        for oid in sorted({o.ib_order_id for o in mine} | ids):
            with contextlib.suppress(LookupError):  # gone already (e.g. just filled)
                await broker.cancel(oid)
        ids |= {o.ib_order_id for o in mine}
        gone = await _poll(broker, lambda os: not _mine(os, p, ids), wait_s, poll_s)
        if gone is None:
            raise SmokeError(f"cancel of order(s) {sorted(ids)} not confirmed within "
                             f"{wait_s:g}s")
        done = True  # nothing resting; whether it filled is checked next
        n = await _fills(broker, p, since)
        state.filled = n
        if n:
            raise SmokeError(filled_message(n))
        state.clean = True
        out("Cancelled: IB no longer lists the order, and it did not fill.")
        if not llm_ok:
            await _send(notifier, f"Smoke test {p.id}: placed, seen working, cancelled; "
                                  "LLM CHECK FAILED. SMOKE NOT OK", out)
            out("LLM CHECK FAILED: IB and Telegram are fine but the agent cannot reach "
                "Claude. SMOKE NOT OK")
            return EXIT_LLM_FAILED
        await _send(notifier, f"Smoke test {p.id}: placed, seen working, cancelled. "
                              "SMOKE OK", out)
        out("SMOKE OK")
        return EXIT_OK
    except (SmokeRefused, AccountSafetyError, BrokerModeError) as e:
        out(f"REFUSED: {e}")
        return EXIT_REFUSED
    except Exception as e:
        out(f"SMOKE FAILED: {type(e).__name__}: {e}")
        if done and state.filled:
            await _send(notifier, f"Smoke test: {filled_message(state.filled)}", out)
        return EXIT_FAILED
    finally:
        # Runs on every exit path, including Ctrl-C (asyncio.run cancels this task).
        if sending and not done and p is not None:
            await _cleanup(broker, p, placed, since, state, out, wait_s, poll_s)
        if started:
            with contextlib.suppress(Exception):
                await notifier.stop()
        if connected:
            with contextlib.suppress(Exception):
                await broker.disconnect()


# --- entry point (real IB Gateway and Telegram; never run by the test suite) --------------

class _NoLLM:
    """Stands in when the Claude client cannot even be built (e.g. no API key)."""

    def __init__(self, err: Exception) -> None:
        self._err = err

    async def parse(self, **kw: Any) -> None:
        raise self._err


def _llm(settings: Settings) -> Any:
    """The agent's own ClaudeLLM over a throwaway in-memory store (the token count of
    the check never touches the agent's database or its daily budget)."""
    try:
        from pm_agent.brain.client import ClaudeLLM
        from pm_agent.store import Store

        return ClaudeLLM(Store(":memory:"), settings)
    except Exception as e:  # noqa: BLE001 - reported by the check itself
        return _NoLLM(e)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paper-account smoke test (see the docstring).")
    ap.add_argument("--timeout", type=float, default=APPROVAL_TIMEOUT_S,
                    help="seconds to wait for Approve/Reject (default %(default)g)")
    ap.add_argument("--client-id", type=int, default=SMOKE_CLIENT_ID,
                    help="IB API client id for this script (default %(default)d)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from pm_agent.app import ROOT
    from pm_agent.config import Secrets, load_settings

    cfg = os.environ.get("PM_AGENT_CONFIG")
    settings = load_settings(Path(cfg).expanduser() if cfg else ROOT / "config")
    try:
        check_mode(settings)  # before touching IB or Telegram
    except SmokeRefused as e:
        print(f"REFUSED: {e}")
        return EXIT_REFUSED

    from pm_agent.approval.telegram_bot import TelegramNotifier
    from pm_agent.broker.ib import IBBroker

    secrets = Secrets(_env_file=ROOT / ".env")  # type: ignore[call-arg]
    broker = IBBroker(settings.mandate.model_copy(update={"ib_client_id": args.client_id}))

    async def portfolio() -> Portfolio:  # only for the % of NAV lines in the message
        nav = await broker.nav_usd()
        return Portfolio(nav_usd=nav, start_of_day_nav_usd=nav, high_water_usd=nav,
                         positions=[], as_of=_utcnow())

    notifier = TelegramNotifier(secrets.telegram_bot_token, secrets.telegram_chat_id, {},
                                portfolio)
    llm = _llm(settings)
    state = SmokeState()
    try:
        return asyncio.run(run_smoke(settings, broker, notifier,
                                     owner_chat_id=secrets.telegram_chat_id,
                                     timeout_s=args.timeout, state=state, llm=llm))
    except KeyboardInterrupt:
        print(interrupted_message(state))
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
