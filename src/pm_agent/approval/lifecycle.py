"""Proposal approval lifecycle (spec §7): the owner's gate on every order.

A proposal becomes ``approved`` at most once, only from the owner's chat, only before
expiry, and only if the hard limits pass on a fresh quote and portfolio. The store's
compare-and-set ``transition`` is the final guard; a per-proposal asyncio.Lock keeps two
simultaneous taps from both running the async quote/limit steps.
"""

import asyncio
import logging
import math
import uuid
import weakref
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from typing import Literal, Protocol

from pm_agent.broker.base import Broker
from pm_agent.config import Settings
from pm_agent.models import Portfolio, Proposal
from pm_agent.risk.limits import Liquidity, check_limits
from pm_agent.store import Store

log = logging.getLogger(__name__)

Outcome = Literal["approved", "rejected", "ignored", "requoted", "blocked", "expired"]
_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}


class Notifier(Protocol):
    async def send_proposal(self, p: Proposal) -> None: ...

    async def send(self, text: str) -> None: ...


class Approvals:
    def __init__(
        self,
        store: Store,
        broker: Broker,
        settings: Settings,
        notifier: Notifier,
        clock: Callable[[], datetime],
        portfolio_fn: Callable[[], Awaitable[Portfolio]],
        us_etfs: frozenset[str],
        on_approved: Callable[[str], Awaitable[None]] | None = None,
        *,
        owner_chat_id: int,
        is_halted: Callable[[], bool] = lambda: False,
    ) -> None:
        self._store = store
        self._broker = broker
        self._settings = settings
        self._notifier = notifier
        self._clock = clock
        self._portfolio_fn = portfolio_fn
        self._us_etfs = us_etfs
        self._on_approved = on_approved
        self._owner = owner_chat_id
        self._is_halted = is_halted
        self._tasks: set[asyncio.Task[None]] = set()
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    # -- helpers -------------------------------------------------------------

    def _lock(self, proposal_id: str) -> asyncio.Lock:
        lock = self._locks.get(proposal_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[proposal_id] = lock
        return lock

    def expires_at(self, p: Proposal) -> datetime:
        return p.created_at + timedelta(minutes=self._settings.mandate.approval_expiry_min)

    def _expired(self, p: Proposal, now: datetime) -> bool:
        return now >= self.expires_at(p)

    async def _notify(self, text: str) -> None:
        try:
            await self._notifier.send(text)
        except Exception:
            log.exception("notification failed")

    def _record(self, proposal_id: str, approve: bool, chat_id: int, outcome: str,
                detail: str = "") -> None:
        self._store.log_event("decision", {"id": proposal_id, "approve": approve,
                                           "chat_id": chat_id, "outcome": outcome,
                                           "detail": detail})

    # -- API -----------------------------------------------------------------

    async def submit(self, p: Proposal) -> None:
        """Save as pending (before anything is sent), then show it to the owner."""
        p = p.model_copy(update={"state": "pending"})
        self._store.save_proposal(p)
        try:
            await self._notifier.send_proposal(p)
        except Exception:
            # Stays pending and will expire; the owner never saw it, so nothing trades.
            log.exception("could not send proposal %s", p.id)

    async def on_decision(self, proposal_id: str, approve: bool, chat_id: int) -> Outcome:
        if chat_id != self._owner:
            log.warning("decision on %s from foreign chat ignored", proposal_id)
            self._record(proposal_id, approve, chat_id, "ignored", "foreign chat")
            return "ignored"
        async with self._lock(proposal_id):
            outcome, detail = await self._decide(proposal_id, approve)
        self._record(proposal_id, approve, chat_id, outcome, detail)
        if outcome == "approved" and self._on_approved is not None:
            # Background task: the Telegram handler returns at once, so /halt and other
            # updates are processed while the order executes.
            task = asyncio.create_task(self._run_on_approved(proposal_id))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return outcome

    async def _run_on_approved(self, proposal_id: str) -> None:
        assert self._on_approved is not None
        try:
            await self._on_approved(proposal_id)
        except Exception as e:
            log.exception("on_approved failed for %s", proposal_id)
            await self._notify(
                f"Proposal {proposal_id[:8]} approved but execution failed: "
                f"{type(e).__name__}: {e}"
            )

    async def drain(self) -> None:
        """Wait for running on_approved tasks (tests, graceful shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def _decide(self, proposal_id: str, approve: bool) -> tuple[Outcome, str]:
        p = self._store.get_proposal(proposal_id)
        if p is None or p.state != "pending":
            return "ignored", "missing or not pending"
        if self._expired(p, self._clock()):
            return await self._expire_late(p)
        if not approve:
            if self._store.transition(p.id, {"pending"}, "rejected", note="owner rejected"):
                return "rejected", ""
            return "ignored", "lost race"
        if p.kind == "entry" and self._is_halted():
            return await self._block(p, ["trading halted by owner"])
        return await self._approve(p)

    async def _expire_late(self, p: Proposal) -> tuple[Outcome, str]:
        if self._store.transition(p.id, {"pending"}, "expired", note="approval too late"):
            await self._notify(f"Proposal {p.id[:8]} ({p.instrument.symbol}) expired "
                               "before your decision; nothing was done.")
            return "expired", ""
        return "ignored", "lost race"

    async def _approve(self, p: Proposal) -> tuple[Outcome, str]:
        limits, mandate = self._settings.limits, self._settings.mandate
        try:
            # Quote last, so slow liquidity/portfolio reads cannot age it. Liquidity is an
            # entry limit only: an exit must never be blocked by its fetch failing.
            liquidity = (await self._broker.liquidity(p.instrument) if p.kind == "entry"
                         else Liquidity(adv=None, spread_pct=None, open_interest=None))
            pf = await self._portfolio_fn()
            quote = await self._broker.quote(p.instrument)
        except Exception as e:
            log.exception("approval data fetch failed for %s", p.id)
            return await self._block(p, [f"could not fetch fresh data: {type(e).__name__}"])
        # Fresh time after the awaits: expiry and quote age are judged as of now.
        now = self._clock()
        if self._expired(p, now):
            return await self._expire_late(p)

        if p.kind != "adjust_stop":  # adjust_stop sends no limit price
            mid = quote.mid
            if mid is None or not math.isfinite(mid):
                return await self._block(
                    p, ["no valid quote (missing, NaN or non-positive bid/ask)"])
            tol = (limits.price_tolerance_option_pct if p.instrument.kind in _OPTION_KINDS
                   else limits.price_tolerance_stock_pct)
            ref = abs(p.limit_price)
            drift = math.inf if ref == 0 else abs(mid - p.limit_price) / ref * 100
            if not (drift <= tol):
                return await self._requote(p, mid, drift)

        res = check_limits(p, pf, quote, now, limits, mandate, liquidity,
                           us_etfs=self._us_etfs)
        if not res.ok:
            return await self._block(p, res.reasons)
        if self._store.transition(p.id, {"pending"}, "approved", note="owner approved"):
            return "approved", ""
        return "ignored", "lost race"

    async def _block(self, p: Proposal, reasons: list[str]) -> tuple[Outcome, str]:
        reason = "; ".join(reasons)
        if not self._store.transition(p.id, {"pending"}, "blocked", note=reason):
            return "ignored", "lost race"
        # save_proposal keeps the stored state (blocked) and records the reason.
        self._store.save_proposal(p.model_copy(update={"block_reason": reason}))
        await self._notify(
            f"Proposal {p.id[:8]} ({p.instrument.symbol}) blocked by hard limits on "
            "approve:\n" + "\n".join(f"- {r}" for r in reasons)
        )
        return "blocked", reason

    async def _requote(self, p: Proposal, mid: float, drift: float) -> tuple[Outcome, str]:
        inst = p.instrument
        price = round(mid, 2)
        update: dict = {
            "id": uuid.uuid4().hex,
            "created_at": self._clock(),
            "limit_price": price,
            "state": "pending",
            "block_reason": None,
        }
        if inst.kind in _OPTION_KINDS:
            cost = p.qty * price * inst.multiplier
            update["max_loss_usd"] = cost
            update["exposure_usd"] = cost
        elif inst.kind == "STK":
            update["exposure_usd"] = p.qty * price
            if p.stop_price is not None:
                update["max_loss_usd"] = abs(price - p.stop_price) * p.qty
        elif inst.kind == "FUT" and p.stop_price is not None:
            at_stop = abs(price - p.stop_price) * p.qty * inst.multiplier
            update["max_loss_usd"] = at_stop
            update["exposure_usd"] = at_stop
        new = p.model_copy(update=update)
        note = f"requoted as {new.id} ({drift:.2f}% drift, new limit {price:.2f})"
        if not self._store.transition(p.id, {"pending"}, "expired", note=note):
            return "ignored", "lost race"
        await self.submit(new)
        return "requoted", note

    async def expire_due(self) -> None:
        now = self._clock()
        for p in self._store.list_proposals({"pending"}):
            if not self._expired(p, now):
                continue
            async with self._lock(p.id):
                if self._store.transition(p.id, {"pending"}, "expired", note="approval timeout"):
                    await self._notify(f"Proposal {p.id[:8]} ({p.instrument.symbol}) expired "
                                       "unanswered; nothing was done.")
