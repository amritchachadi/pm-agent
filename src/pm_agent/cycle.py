"""The PM's daily cycle (spec §5): morning meeting, proposals, reviews, journal.

``morning`` (08:30) snapshots NAV, builds the backdrop, asks for the regime and turns
watchlist names and screen hits into up to ``2 * max_proposals_per_cycle`` candidate
memos. ``proposals`` (09:45) sizes each, asks the risk officer, runs the hard limits and
submits at most ``max_proposals_per_cycle`` for approval. ``review`` (12:30, 15:00)
reviews the agent's own positions. ``journal`` (16:30) writes the day up.

Candidates live in memory; each candidate and every drop reason is logged to the store,
so a restart between ``morning`` and ``proposals`` costs one cycle, not an audit gap.

Ownership (spec §7): the agent's quantity in an instrument is the executor's agent-held
quantity (from recorded fills) capped at what the broker reports. Only that quantity is
reviewed or exited; the owner's manual holdings count toward limits through
``portfolio()`` and are listed in the journal, never reviewed or exited.

Option prices never come from the LLM: an option or spread candidate is priced at the
live quote mid (premium, or net debit for a spread) before sizing, and carries no broker
stop; the memo's stop is an underlying invalidation level used only by reviews.

``adjust_stop`` from a review is advisory: the owner gets a note, nothing is submitted.
"""

import logging
import math
from collections.abc import Awaitable, Callable, Iterable
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import pandas as pd

from pm_agent.approval.format import truncate
from pm_agent.approval.lifecycle import Approvals, Notifier
from pm_agent.brain import pm
from pm_agent.brain.client import LLM
from pm_agent.broker import ib
from pm_agent.broker.base import Broker
from pm_agent.config import Settings
from pm_agent.data.backdrop import Backdrop, build_backdrop, spx_bars
from pm_agent.data.calendars import DEFAULT_CFG, earnings_dates, econ_events
from pm_agent.data.technicals import monthly_expiries, option_context, snapshot
from pm_agent.data.universe import fetch_bars, load_universe
from pm_agent.execution.executor import Executor
from pm_agent.models import (
    Instrument,
    OptionLeg,
    Portfolio,
    Position,
    Proposal,
    Quote,
    RegimeView,
    ThesisMemo,
)
from pm_agent.risk.limits import (
    Liquidity,
    check_limits,
    expiry_reason,
    load_us_etfs,
    trading_halted,
)
from pm_agent.risk.sizing import size_trade
from pm_agent.screens.momentum import ScreenHit, atr_simple, screen
from pm_agent.store import Store

log = logging.getLogger(__name__)

NY = ZoneInfo("America/New_York")
BARS_DAYS = 250  # >= the screens' 210 and the backdrop breadth's 50
OPTION_MULTIPLIER = 100.0
_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_EXIT_KINDS = {"exit", "trim", "expiry_close"}
_OPEN_STATES = {"pending", "approved", "executing", "working"}
NEUTRAL = RegimeView(regime="neutral",
                     summary="Regime LLM unavailable; defaulting to neutral.",
                     key_risks=["regime view unavailable"])


class Candidate(NamedTuple):
    memo: ThesisMemo
    instrument: Instrument
    source: str  # "watchlist" | "momentum" | "pullback"
    atr: float | None


def _dedupe[T](xs: Iterable[T]) -> list[T]:
    """Unique items in first-seen order."""
    out: list[T] = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def _finite(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None


def _ret_6m(df: pd.DataFrame | None) -> float | None:
    """126-session return (the momentum screen's window), or None."""
    if df is None or len(df) <= 126:
        return None
    c = df["close"].astype(float)
    r = float(c.iloc[-1] / c.iloc[-127] - 1)
    return r if math.isfinite(r) else None


def _rank_pct(r: float | None, universe: list[float]) -> float | None:
    """Percent of the universe's returns at or below ``r`` (100 = the strongest)."""
    if r is None or not universe:
        return None
    return 100.0 * sum(1 for u in universe if u <= r) / len(universe)


_DROP_REASON_CHARS = 60


def _no_proposals_text(n: int, drops: list[tuple[str, str, str]]) -> str:
    """One Telegram line per dropped candidate: symbol, stage, shortened reason."""
    lines = [f"No entry proposals today: {n} candidates, all dropped."]
    for sym, stage, reason in drops:
        r = " ".join(reason.split())
        if len(r) > _DROP_REASON_CHARS:
            r = r[:_DROP_REASON_CHARS - 1] + "…"
        lines.append(f"- {sym} ({stage}): {r}")
    return truncate("\n".join(lines))


def _leg_instrument(spread: Instrument, leg: OptionLeg) -> Instrument:
    """How the broker reports one leg of ``spread`` (same rule as the executor)."""
    kind = "OPT" if spread.exchange == "SMART" else "FOP"
    return spread.model_copy(update={"kind": kind,
                                     "legs": (leg.model_copy(update={"ratio": 1}),)})


def _instrument(memo: ThesisMemo) -> tuple[Instrument | None, str | None]:
    """The tradable instrument of a memo, or (None, reason)."""
    e, sym, legs = memo.expression, memo.symbol.upper(), list(memo.option_legs)
    if e == "stock":
        return Instrument(kind="STK", symbol=sym), None
    if e == "micro_future":
        return None, "micro futures are not supported by the daily cycle"
    right = "C" if e in ("long_call", "call_debit_spread") else "P"
    if any(leg.right != right for leg in legs):
        return None, f"{e} legs must all be {right}"
    if e in ("long_call", "long_put"):
        if len(legs) != 1 or legs[0].ratio != 1:
            return None, f"{e} needs exactly one long leg (ratio +1)"
        return Instrument(kind="OPT", symbol=sym, multiplier=OPTION_MULTIPLIER,
                          legs=(legs[0],)), None
    if len(legs) != 2 or sorted(leg.ratio for leg in legs) != [-1, 1]:
        return None, f"{e} needs one long and one short leg (ratios +1/-1)"
    return Instrument(kind="SPREAD", symbol=sym, multiplier=OPTION_MULTIPLIER,
                      legs=tuple(legs)), None


def _scaled(pos: Position, qty: float) -> Position:
    """``pos`` restricted to ``qty`` units (values pro rata)."""
    if pos.qty == qty or pos.qty == 0:
        return pos
    f = qty / pos.qty
    return pos.model_copy(update={"qty": qty, "market_value_usd": pos.market_value_usd * f,
                                  "risk_usd": pos.risk_usd * f})


def _synthetic(p: Proposal, qty: float) -> Position:
    """The unfilled ``qty`` of agent entry ``p`` as a position (values pro rata)."""
    f = qty / p.qty if p.qty else 0.0
    return Position(instrument=p.instrument, qty=qty, avg_cost=p.limit_price,
                    market_value_usd=p.exposure_usd * f, risk_usd=p.max_loss_usd * f,
                    pending=True)


def _pnl(pos: Position) -> float:
    return pos.market_value_usd - pos.qty * pos.avg_cost * pos.instrument.multiplier


class PMCycle:
    def __init__(
        self,
        settings: Settings,
        broker: Broker,
        llm: LLM,
        store: Store,
        approvals: Approvals,
        executor: Executor,
        clock: Callable[[], datetime],
        *,
        notifier: Notifier,
        cfg_dir: Path = DEFAULT_CFG,
        econ_fn: Callable[[date], Awaitable[list[str]]] | None = None,
        earnings_fn: Callable[[list[str], date], Awaitable[dict[str, date]]] = earnings_dates,
    ) -> None:
        self._settings = settings
        self._broker = broker
        self._llm = llm
        self._store = store
        self._approvals = approvals
        self._executor = executor
        self._clock = clock
        self._notifier = notifier
        self._cfg_dir = Path(cfg_dir)
        self._econ_fn = econ_fn or (lambda d: econ_events(d, self._cfg_dir))
        self._earnings_fn = earnings_fn
        self._us_etfs = load_us_etfs(self._cfg_dir)
        self.regime: RegimeView | None = None
        self.backdrop: Backdrop | None = None
        self.candidates: list[Candidate] = []

    # -- helpers -----------------------------------------------------------------------

    def _today(self) -> date:
        return self._clock().astimezone(NY).date()

    async def _notify(self, text: str) -> None:
        try:
            await self._notifier.send(text)
        except Exception:
            log.exception("notification failed")

    def _drop(self, symbol: str, source: str, stage: str, reason: str) -> None:
        log.info("candidate %s (%s) dropped at %s: %s", symbol, source, stage, reason)
        self._store.log_event("candidate_dropped", {
            "date": self._today(), "symbol": symbol, "source": source, "stage": stage,
            "reason": reason})

    def _entry_filled(self) -> dict[str, float]:
        """Entry units filled per proposal id (store fill events; per order the highest
        cum_qty seen, so a re-sent execution never counts twice)."""
        best: dict[tuple[str, int], float] = {}
        for ev in self._store.list_events("fill"):
            if ev.get("kind") == "entry":
                key = (ev["id"], ev["order"])
                best[key] = max(best.get(key, 0.0), float(ev["cum_qty"]))
        out: dict[str, float] = {}
        for (pid, _), cum in best.items():
            out[pid] = out.get(pid, 0.0) + cum
        return out

    def _agent_entries(self) -> dict[Instrument, Proposal]:
        """Per instrument, the latest agent entry that has fills (else the latest)."""
        filled = self._entry_filled()
        out: dict[Instrument, Proposal] = {}
        for p in self._store.list_proposals():
            if p.kind != "entry":
                continue
            cur = out.get(p.instrument)
            if cur is None or filled.get(p.id, 0) > 0 or filled.get(cur.id, 0) <= 0:
                out[p.instrument] = p
        return out

    def _duplicate(self, inst: Instrument) -> str | None:
        """Why a new entry on ``inst`` would duplicate agent exposure, else None."""
        for p in self._store.list_proposals(_OPEN_STATES):
            if p.instrument == inst and p.kind in {"entry"} | _EXIT_KINDS:
                return f"duplicate: open {p.kind} proposal {p.id[:8]} ({p.state})"
        if self._executor.agent_held(inst) > 0:
            return "duplicate: the agent already holds this instrument"
        return None

    def _agent_qty(self, pos: Position) -> int:
        """Agent-held units of ``pos`` (long only), capped at the broker quantity."""
        agent = self._executor.agent_held(pos.instrument)
        if agent <= 0 or pos.qty <= 0:
            return 0
        return min(agent, int(pos.qty))

    def _open_exit(self, inst: Instrument) -> bool:
        return any(p.instrument == inst and p.kind in _EXIT_KINDS
                   for p in self._store.list_proposals(_OPEN_STATES))

    async def _build_backdrop(self, symbols: list[str], today: date,
                              bars: dict[str, pd.DataFrame],
                              spx: pd.DataFrame | None = None) -> Backdrop:
        return await build_backdrop(self._broker, symbols, today, bars=bars,
                                    econ_fn=self._econ_fn, earnings_fn=self._earnings_fn,
                                    spx=spx)

    async def _options(self, sym: str, close: float | None, today: date) -> dict | None:
        """Option chain context for a thesis memo, or None (no chain, or IB failed)."""
        if close is None:
            return None
        try:
            exps, _ = await self._broker.option_chain(sym)
        except Exception as e:  # noqa: BLE001 - the memo goes ahead without it
            log.warning("option chain for %s failed: %r", sym, e)
            return None
        by_expiry: dict[date, list[float]] = {}
        for exp in monthly_expiries(exps, today=today):
            try:
                listed = await self._broker.option_strikes(sym, exp)
            except Exception as e:  # noqa: BLE001 - leave that expiry out
                log.warning("option strikes for %s %s failed: %r", sym, exp, e)
                continue
            if listed:
                by_expiry[exp] = listed
        if not by_expiry:
            return None
        try:
            iv = await self._broker.implied_vol(sym)
        except Exception as e:  # noqa: BLE001
            log.warning("implied vol for %s failed: %r", sym, e)
            iv = None
        return option_context(by_expiry, close=close, implied_vol_pct=iv)

    # -- portfolio ---------------------------------------------------------------------

    async def portfolio(self) -> Portfolio:
        """Book for limit checks: broker positions (agent SPREADs reassembled from their
        legs) plus the unfilled remainder of approved / executing / working agent entries
        as synthetic positions, so earlier approvals count against every budget (pending
        proposals are excluded: approving one must not count it twice). NAV, and the
        store's start-of-day NAV and high-water mark (current NAV if missing)."""
        return await self._portfolio(working=True)

    def _working_entries(self) -> list[Position]:
        filled = self._entry_filled()
        out: list[Position] = []
        for p in self._store.list_proposals({"approved", "executing", "working"}):
            if p.kind != "entry":
                continue
            rem = p.qty - filled.get(p.id, 0.0)
            if rem > 0:
                out.append(_synthetic(p, rem))
        return out

    async def _portfolio(self, *, working: bool) -> Portfolio:
        """``working=False``: what the broker actually holds (reviews, journal)."""
        positions = await self._broker.positions()
        nav = await self._broker.nav_usd()
        sod = self._store.start_of_day_nav(self._today())
        hwm = self._store.high_water()
        return Portfolio(
            nav_usd=nav,
            start_of_day_nav_usd=nav if sod is None else sod,
            high_water_usd=nav if hwm is None else hwm,
            positions=self._reassemble(positions)
            + (self._working_entries() if working else []),
            as_of=self._clock(),
        )

    def _reassemble(self, positions: list[Position]) -> list[Position]:
        """IB reports a spread as its option legs. For each agent SPREAD entry, consume
        up to the agent-held number of complete spreads from the legs; leftover leg
        quantity (e.g. the owner's own contracts) stays as OPT/FOP positions."""
        work: dict[Instrument, Position] = {}
        for p in positions:
            if p.instrument in work:
                q = work[p.instrument]
                work[p.instrument] = q.model_copy(update={
                    "qty": q.qty + p.qty,
                    "market_value_usd": q.market_value_usd + p.market_value_usd,
                    "risk_usd": q.risk_usd + p.risk_usd})
            else:
                work[p.instrument] = p
        spreads = _dedupe(p.instrument for p in self._store.list_proposals()
                               if p.kind == "entry" and p.instrument.kind == "SPREAD")
        for inst in spreads:
            agent = self._executor.agent_held(inst)
            if agent <= 0 or not inst.legs:
                continue
            legs = [(leg, _leg_instrument(inst, leg)) for leg in inst.legs]
            units = [work[li].qty / leg.ratio if li in work else 0.0 for leg, li in legs]
            if any(u <= 0 for u in units):
                continue
            n = min(agent, math.floor(min(units)))
            if n <= 0:
                continue
            mv = cost = 0.0
            for leg, li in legs:
                p = work[li]
                used = n * leg.ratio
                f = used / p.qty
                mv += p.market_value_usd * f
                cost += leg.ratio * p.avg_cost
                left = p.qty - used
                if left == 0:
                    del work[li]
                else:
                    work[li] = p.model_copy(update={
                        "qty": left, "market_value_usd": p.market_value_usd * (1 - f),
                        "risk_usd": p.risk_usd * (1 - f)})
            work[inst] = Position(instrument=inst, qty=n, avg_cost=cost,
                                  market_value_usd=mv, risk_usd=abs(mv))
        return list(work.values())

    # -- 08:30 morning meeting ---------------------------------------------------------

    async def morning(self) -> None:
        s = self._settings
        today = self._today()
        nav = await self._broker.nav_usd()
        self._store.record_nav(today, nav)  # first record of the day is start-of-day
        pf = await self._portfolio(working=False)
        unfilled = sorted({x.instrument.symbol for x in self._working_entries()})

        universe = load_universe(self._cfg_dir, s.mandate.allow_us_etfs)
        watch = _dedupe([w.strip().upper() for w in s.watchlist if w.strip()])
        symbols = _dedupe(watch + universe)
        bars = await fetch_bars(self._broker, symbols, BARS_DAYS)  # once, for all uses
        held = sorted({p.instrument.symbol for p in pf.positions})
        spx = await spx_bars(self._broker)
        backdrop = await self._build_backdrop(_dedupe(symbols + held + unfilled), today,
                                              bars, spx)
        self.backdrop = backdrop

        view = await pm.regime(self._llm, backdrop, self._store.latest_journal())
        if view is None:
            view = NEUTRAL
            await self._notify("Regime LLM unavailable this morning; using a neutral "
                               "regime (60% gross budget by default).")
        self.regime = view
        self._store.log_event("regime", {"date": today, "regime": view.regime,
                                         "summary": view.summary, "fallback": view is NEUTRAL})

        hits = screen({sym: bars[sym] for sym in universe if sym in bars})
        ideas: list[tuple[str | ScreenHit, str, str]] = [(w, w, "watchlist") for w in watch]
        ideas += [(h, h.symbol, h.signal) for h in hits if h.symbol not in watch]

        rets_6m = [r for r in (_ret_6m(bars.get(u)) for u in universe) if r is not None]
        cap = 2 * s.limits.max_proposals_per_cycle
        fe = s.limits.futures_enabled and nav >= s.limits.futures_min_nav_usd
        risk_budget = round(nav * s.limits.risk_per_trade_pct / 100, 2)
        max_position = round(nav * s.limits.max_position_pct / 100, 2)
        self.candidates = []
        for idea, sym, source in ideas:
            if len(self.candidates) >= cap:
                break
            df = bars.get(sym)
            atr = (_finite(atr_simple(df)) if df is not None and len(df) > 20 else None)
            last = float(df["close"].iloc[-1]) if df is not None and len(df) else None
            ctx = {"today": today.isoformat(), "regime": view, "source": source,
                   "last_close": last, "atr20": atr,
                   "earnings_date": backdrop.earnings.get(sym),
                   "earnings_calendar_through": (backdrop.earnings_through.isoformat()
                                                 if backdrop.earnings_through else None),
                   "held_symbols": held,
                   "unfilled_entries": unfilled,
                   "risk_budget_usd": risk_budget, "max_position_usd": max_position,
                   "technicals": snapshot(df, spx=spx,
                                          ret_6m_rank_pct=_rank_pct(_ret_6m(df), rets_6m))
                   if df is not None else {},
                   "options": await self._options(sym, last, today)}
            memo = await pm.thesis(self._llm, idea, ctx, futures_enabled=fe)
            if memo is None:
                self._drop(sym, source, "thesis",
                           "no thesis (LLM failed, refused or option entry inconsistent)")
                continue
            if memo.symbol.upper() != sym:
                self._drop(sym, source, "thesis",
                           f"memo symbol {memo.symbol} does not match idea {sym}")
                continue
            inst, why = _instrument(memo)
            if inst is None:
                self._drop(sym, source, "instrument", why or "no instrument")
                continue
            self.candidates.append(Candidate(memo, inst, source, atr))
            self._store.log_event("candidate", {
                "date": today, "symbol": sym, "source": source,
                "instrument": inst.model_dump(mode="json"),
                "memo": memo.model_dump(mode="json")})

    # -- 09:45 proposals ---------------------------------------------------------------

    async def proposals(self) -> None:
        cands, self.candidates = self.candidates, []
        if self.regime is None:
            log.info("proposals: no regime (morning meeting not run since start)")
            await self._notify("No entry proposals this cycle: the morning meeting has "
                               "not run since the agent started.")
            return
        if not cands:
            log.info("proposals: no candidates")
            await self._notify("No entry proposals today: the morning meeting found no "
                               "candidates.")
            return
        limits = self._settings.limits
        pf = await self.portfolio()
        halt = trading_halted(pf, limits)
        if halt:
            self._store.log_event("proposals_skipped", {"date": self._today(), "reason": halt,
                                                        "candidates": len(cands)})
            await self._notify(f"No entry proposals today: {halt}")
            return
        submitted = 0
        drops: list[tuple[str, str, str]] = []
        for c in cands:
            sym = c.instrument.symbol
            if submitted >= limits.max_proposals_per_cycle:
                self._drop(sym, c.source, "cap", "max proposals per cycle reached")
                continue
            dup = self._duplicate(c.instrument)
            if dup:
                self._drop(sym, c.source, "duplicate", dup)
                drops.append((sym, "duplicate", dup))
                continue
            try:
                out = await self._prepare(c, pf)
            except Exception as e:
                log.exception("proposal for %s failed", sym)
                out = ("error", f"{type(e).__name__}: {e}")
            if isinstance(out, tuple):
                self._drop(sym, c.source, *out)
                drops.append((sym, *out))
                continue
            self._store.log_event("proposal_source", {"id": out.id, "symbol": sym,
                                                      "source": c.source})
            await self._approvals.submit(out)
            submitted += 1
            # Later candidates in this cycle are checked against this one too.
            pf = pf.model_copy(update={"positions": [*pf.positions,
                                                     _synthetic(out, out.qty)]})
        if submitted == 0:
            await self._notify(_no_proposals_text(len(cands), drops))

    async def _prepare(self, c: Candidate, pf: Portfolio) -> Proposal | tuple[str, str]:
        """A proposal ready to submit, or ``(stage, reason)`` for a drop."""
        s, inst, memo = self._settings, c.instrument, c.memo
        if inst.kind in _OPTION_KINDS:
            # The LLM picks the contract: never one the expiry sweep would close at once.
            why = expiry_reason(inst, self._clock(), s.mandate)
            if why:
                return "expiry", why
        quote = await self._broker.quote(inst)
        limit, stop = memo.entry, memo.stop
        if inst.kind in _OPTION_KINDS:
            mid = quote.mid
            if mid is None:
                return "quote", "no quote"
            px = round(mid, 2)
            memo = memo.model_copy(update={"entry": px, "max_loss_per_unit": px})
            limit, stop = px, None
        elif inst.kind == "STK":
            mid = quote.mid
            if mid is None:
                return "quote", "no quote"
            tol = s.limits.price_tolerance_stock_pct
            if memo.stop is not None and mid <= memo.stop:
                return "quote", (f"market at or below the stop: mid {mid:.2f} vs stop "
                                 f"{memo.stop:g}")
            if mid < memo.entry:
                # A cheaper fill for the same idea: buy at the mid, same stop, so the risk
                # per share shrinks. Only a market that has run above the entry is chased.
                px = round(mid, 2)
                memo = memo.model_copy(update={"entry": px})
                limit = px
            elif (mid - memo.entry) / mid * 100 > tol:
                far = (f"entry far from market: {memo.entry:g} vs mid {mid:.2f} "
                       f"(> {tol:g}%)")
                # The entry is last night's close and the quote is the open: a gap of a
                # fraction of the ATR is ordinary. Buy at the market if the trade still pays.
                reach = s.limits.max_chase_atr_frac * (c.atr or 0.0)
                if reach <= 0 or mid - memo.entry > reach or memo.stop is None:
                    return "quote", far
                risk, reward = mid - memo.stop, memo.target - mid
                if reward / risk < s.limits.min_reward_risk:
                    return "quote", (f"{far}; reward:risk at the market is "
                                     f"{max(reward, 0) / risk:.1f}:1, under "
                                     f"{s.limits.min_reward_risk:g}:1 (stop {memo.stop:g}, "
                                     f"target {memo.target:g})")
                px = round(mid, 2)
                memo = memo.model_copy(update={"entry": px})
                limit = px
        size = size_trade(memo, inst, pf.nav_usd, s.limits)
        if size.qty < 1:
            return "sizing", size.reason or "quantity is zero"

        liquidity = await self._broker.liquidity(inst)
        ctx = self._risk_context(c, quote, liquidity)
        verdict = await pm.risk_officer(self._llm, memo, pf, self.regime,  # type: ignore[arg-type]
                                        context=ctx, mode=s.mandate.mode)
        if verdict is None:
            return "risk_officer", "risk officer unavailable (LLM failed or refused)"
        if verdict.decision != "pass":
            return "risk_officer", (f"risk officer {verdict.decision}: "
                                    + "; ".join(verdict.reasons))

        p = Proposal(created_at=self._clock(), kind="entry", instrument=inst, side="BUY",
                     qty=size.qty, limit_price=limit, stop_price=stop,
                     max_loss_usd=size.max_loss_usd, exposure_usd=size.exposure_usd,
                     memo=memo, verdict=verdict, regime=self.regime.regime)  # type: ignore[union-attr]
        # Fresh quote: the risk officer's LLM call may have aged the first one.
        fresh = await self._broker.quote(inst)
        res = check_limits(p, pf, fresh, self._clock(), s.limits, s.mandate, liquidity,
                           us_etfs=self._us_etfs)
        if not res.ok:
            return "limits", "; ".join(res.reasons)
        return p

    def _risk_context(self, c: Candidate, q: Quote, liq: Liquidity) -> dict:
        bid, ask, mid = _finite(q.bid), _finite(q.ask), q.mid
        spread = liq.spread_pct
        if spread is None and bid is not None and ask is not None and mid:
            spread = (ask - bid) / mid * 100
        earnings = self.backdrop.earnings.get(c.instrument.symbol) if self.backdrop else None
        through = self.backdrop.earnings_through if self.backdrop else None
        return {"earnings_date": earnings,
                "earnings_calendar_through": through.isoformat() if through else None,
                "bid": bid, "ask": ask,
                "spread_pct": _finite(spread), "atr": c.atr,
                "open_interest": liq.open_interest}

    # -- 12:30 / 15:00 reviews ---------------------------------------------------------

    async def review(self) -> None:
        """Review the agent's own positions. Runs even when new entries are halted."""
        pf = await self._portfolio(working=False)
        entries = self._agent_entries()
        backdrop = self.backdrop
        for pos in pf.positions:
            e = entries.get(pos.instrument)
            if e is None:
                continue  # the owner's manual position: listed in the journal only
            held = self._agent_qty(pos)
            if held <= 0 or e.memo is None:
                continue
            sym = pos.instrument.symbol
            if self._open_exit(pos.instrument):
                log.info("review: %s already has an open exit; skipped", sym)
                continue
            if backdrop is None:  # restarted after the morning meeting
                backdrop = await self._build_backdrop([sym], self._today(), {})
                self.backdrop = backdrop
            try:
                await self._review_one(pos, held, e, backdrop)
            except Exception as exc:
                log.exception("review of %s failed", sym)
                await self._notify(f"Review of {sym} failed: {type(exc).__name__}: {exc}")

    async def _review_one(self, pos: Position, held: int, e: Proposal,
                          backdrop: Backdrop) -> None:
        inst, sym = pos.instrument, pos.instrument.symbol
        action = await pm.review(self._llm, _scaled(pos, held), e.memo, backdrop)  # type: ignore[arg-type]
        if action is None:
            self._store.log_event("review", {"symbol": sym, "entry": e.id, "action": None,
                                             "reason": "LLM unavailable"})
            return
        self._store.log_event("review", {"symbol": sym, "entry": e.id, "agent_qty": held,
                                         "action": action.action,
                                         "new_stop": action.new_stop,
                                         "reason": action.reason})
        if action.action == "hold":
            return
        if action.action == "adjust_stop":
            self._store.log_event("advisory", {"symbol": sym, "entry": e.id,
                                               "action": "adjust_stop",
                                               "new_stop": action.new_stop,
                                               "reason": action.reason})
            await self._notify(f"PM suggests moving stop on {sym} to {action.new_stop:g} "
                               f"(advisory, nothing sent): {action.reason}")
            return
        if action.action == "trim" and not ib.TRIMS_ENABLED:
            self._store.log_event("advisory", {"symbol": sym, "entry": e.id,
                                               "action": "trim", "new_stop": None,
                                               "reason": action.reason})
            await self._notify(f"PM suggests trimming {sym} (advisory, nothing sent; "
                               f"trims are disabled): {action.reason}")
            return

        qty = held if action.action == "exit" else max(1, held // 2)
        quote = await self._broker.quote(inst)
        if quote.mid is None:
            await self._notify(f"PM wants to {action.action} {sym} but there is no valid "
                               "quote; nothing proposed.")
            return
        p = Proposal(created_at=self._clock(), kind=action.action, instrument=inst,
                     side="SELL", qty=qty, limit_price=round(quote.mid, 2), stop_price=None,
                     max_loss_usd=0.0, exposure_usd=0.0, memo=e.memo, verdict=None,
                     regime=self.regime.regime if self.regime else e.regime)
        s = self._settings
        res = check_limits(p, await self._portfolio(working=False), quote, self._clock(), s.limits,
                           s.mandate, await self._broker.liquidity(inst),
                           us_etfs=self._us_etfs)
        if not res.ok:
            self._store.log_event("review_blocked", {"symbol": sym, "kind": p.kind,
                                                     "reasons": res.reasons})
            await self._notify(f"PM wants to {action.action} {sym} but the proposal is "
                               "blocked:\n" + "\n".join(f"- {r}" for r in res.reasons))
            return
        await self._approvals.submit(p)

    # -- 16:30 journal -----------------------------------------------------------------

    async def journal(self) -> None:
        today = self._today()
        pf = await self._portfolio(working=False)
        entries = self._agent_entries()
        sources = {ev["id"]: ev["source"] for ev in self._store.list_events("proposal_source")}
        rows: list[dict] = []
        by_source: dict[str, float] = {}
        for pos in pf.positions:
            e = entries.get(pos.instrument)
            agent = self._agent_qty(pos) if e is not None else 0
            pnl = _pnl(pos)
            agent_pnl = pnl * agent / pos.qty if pos.qty else 0.0
            owner = "manual" if agent == 0 else ("agent" if agent == pos.qty else "mixed")
            src = sources.get(e.id, "unknown") if e is not None and agent else None
            if agent:
                by_source[src] = by_source.get(src, 0.0) + agent_pnl  # type: ignore[index]
            if agent != pos.qty:
                by_source["manual"] = by_source.get("manual", 0.0) + pnl - agent_pnl
            rows.append({"symbol": pos.instrument.symbol, "kind": pos.instrument.kind,
                         "qty": pos.qty, "agent_qty": agent, "owner": owner,
                         "market_value_usd": round(pos.market_value_usd, 2),
                         "pnl_usd": round(pnl, 2), "source": src})
        props = [p for p in self._store.list_proposals()
                 if p.created_at.astimezone(NY).date() == today]
        summary = {
            "date": today,
            "nav_usd": pf.nav_usd,
            "start_of_day_nav_usd": pf.start_of_day_nav_usd,
            "high_water_usd": pf.high_water_usd,
            "day_pnl_usd": round(pf.nav_usd - pf.start_of_day_nav_usd, 2),
            "regime": self.regime,
            "positions": rows,
            "pnl_by_source": {k: round(v, 2) for k, v in by_source.items()},
            "proposals": [{"id": p.id[:8], "kind": p.kind, "symbol": p.instrument.symbol,
                           "side": p.side, "qty": p.qty, "limit": p.limit_price,
                           "state": p.state, "block_reason": p.block_reason}
                          for p in props],
            "dropped": [d for d in self._store.list_events("candidate_dropped")
                        if d.get("date") == today.isoformat()],
        }
        text = await pm.journal(self._llm, summary)
        if text is None:
            text = (f"(LLM journal unavailable) NAV {pf.nav_usd:,.2f} USD, day P&L "
                    f"{summary['day_pnl_usd']:+,.2f} USD, {len(rows)} positions, "
                    f"{len(props)} proposals, {len(summary['dropped'])} ideas dropped.")
        self._store.save_journal(today, text)
        await self._notify(truncate(f"Journal {today.isoformat()}\n{text}"))
