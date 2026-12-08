"""Hard-limit checks (spec §6). The last code gate before an order.

Fail closed: unknown or non-finite inputs block rather than pass. Every failing
reason is returned (not just the first); reasons are shown to the owner.
"""

import math
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

from pm_agent.config import Limits, Mandate
from pm_agent.models import Instrument, Portfolio, Position, Proposal, Quote
from pm_agent.scheduler import NY, sessions_left

_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_MAX_FUTURE_S = 5
_FUTURES_KINDS = {"FUT", "FOP"}


class LimitCheck(NamedTuple):
    ok: bool
    reasons: list[str]


class Liquidity(NamedTuple):
    adv: float | None
    spread_pct: float | None
    open_interest: int | None


def load_us_etfs(cfg_dir: Path) -> frozenset[str]:
    """One ticker per line; blank lines and '#' comments ignored."""
    out: set[str] = set()
    for line in (Path(cfg_dir) / "us_etfs.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip().upper()
        if line:
            out.add(line)
    return frozenset(out)


def trading_halted(pf: Portfolio, limits: Limits) -> str | None:
    """Reason new entries are halted by daily loss or drawdown, else None."""
    nav, sod, hwm = pf.nav_usd, pf.start_of_day_nav_usd, pf.high_water_usd
    if not (math.isfinite(nav) and nav > 0):
        return "NAV is not a positive finite number; trading halted"
    if not (math.isfinite(sod) and sod > 0 and math.isfinite(hwm) and hwm > 0):
        return "start-of-day NAV or high-water mark is invalid; trading halted"
    daily = (nav - sod) / sod * 100
    if daily <= -limits.daily_loss_halt_pct:
        return (
            f"daily loss {daily:.2f}% reached the -{limits.daily_loss_halt_pct:g}% halt; "
            "no new entries until tomorrow"
        )
    dd = (nav - hwm) / hwm * 100
    if dd <= -limits.drawdown_halt_pct:
        return (
            f"drawdown {dd:.2f}% from high-water mark reached the "
            f"-{limits.drawdown_halt_pct:g}% halt; no new entries until /resume"
        )
    return None


def option_expiry(inst: Instrument) -> date | None:
    """Earliest expiry of an option instrument (its legs', else its own)."""
    if inst.legs:
        return min(leg.expiry for leg in inst.legs)
    return inst.expiry


def expiry_reason(inst: Instrument, now: datetime, mandate: Mandate) -> str | None:
    """Why an option entry on ``inst`` is too close to expiry, else None (fail closed).
    Within ``expiry_propose_days`` NYSE sessions the executor's expiry sweep would close
    it at once (and force it within ``expiry_force_days``)."""
    exp = option_expiry(inst)
    if exp is None:
        return "option expiry unknown; cannot check it is far enough out"
    try:
        today = now.astimezone(NY).date()
        if (exp - today).days > 2 * mandate.expiry_propose_days + 14:
            return None  # surely more sessions than the window: skip the count
        left = sessions_left(today, exp)
    except Exception as e:  # noqa: BLE001 - a limit that cannot be checked blocks
        return f"could not count sessions to expiry {exp} ({type(e).__name__})"
    if left <= mandate.expiry_propose_days:
        return (f"too close to expiry: {left} NYSE session(s) to {exp}, need more than "
                f"{mandate.expiry_propose_days}")
    return None


def _exposure(pos: Position) -> float:
    """Spec §6: stocks by market value; options and futures by loss at stop / max loss."""
    return abs(pos.market_value_usd if pos.instrument.kind == "STK" else pos.risk_usd)


def _same(pos: Position, p: Proposal) -> bool:
    # Per underlying symbol regardless of kind (stock + options on it add up). This is
    # deliberately conservative for the single-position cap.
    return pos.instrument.symbol == p.instrument.symbol


def _check_closing(p: Proposal, pf: Portfolio) -> list[str]:
    # Only real holdings: a pending (unfilled entry) position cannot be sold.
    held = [pos for pos in pf.positions
            if pos.instrument == p.instrument and not pos.pending]
    total = sum(pos.qty for pos in held)
    if not held or not math.isfinite(total) or total == 0:
        return [f"no open position in {p.instrument.symbol} to {p.kind.replace('_', ' ')}"]
    out: list[str] = []
    closing = "SELL" if total > 0 else "BUY"
    if p.side != closing:
        out.append(f"{p.side} would add to the {p.instrument.symbol} position; closing side is {closing}")
    if p.kind != "adjust_stop" and not (p.qty <= abs(total)):
        out.append(f"quantity {p.qty} exceeds the {abs(total):g} held in {p.instrument.symbol}")
    return out


def _effective(p: Proposal, mid: float | None) -> tuple[float, float]:
    """(exposure, max_loss) recomputed from the quote/stop; never below the proposal's claim."""
    inst = p.instrument
    exposure, loss = p.exposure_usd, p.max_loss_usd
    if mid is not None:
        if inst.kind == "STK":
            exposure = max(exposure, p.qty * mid)
        elif inst.kind in _OPTION_KINDS:
            cost = p.qty * mid * inst.multiplier
            exposure, loss = max(exposure, cost), max(loss, cost)
    if p.stop_price is not None and inst.kind in {"STK", "FUT", "FOP"}:
        at_stop = abs(p.limit_price - p.stop_price) * p.qty * inst.multiplier
        if inst.kind in _FUTURES_KINDS:
            exposure = max(exposure, at_stop)
        if inst.kind != "FOP":
            loss = max(loss, at_stop)
    return exposure, loss


def check_limits(
    p: Proposal,
    pf: Portfolio,
    quote: Quote,
    now: datetime,
    limits: Limits,
    mandate: Mandate,
    liquidity: Liquidity,
    *,
    us_etfs: frozenset[str],
) -> LimitCheck:
    reasons: list[str] = []
    inst = p.instrument
    is_entry = p.kind == "entry"

    # Quote validity: every kind except adjust_stop (which sends no limit price).
    mid = quote.mid
    if p.kind != "adjust_stop":
        if mid is None:
            reasons.append("no valid quote (missing, NaN or non-positive bid/ask)")
        if mandate.mode != "dry_run":
            try:
                age = (now - quote.ts).total_seconds()
            except TypeError:
                reasons.append("quote timestamp is invalid (timezone mismatch)")
            else:
                if age < -_MAX_FUTURE_S:
                    reasons.append(f"quote timestamp is {-age:.0f}s in the future")
                elif not (age <= limits.max_quote_age_s):
                    reasons.append(
                        f"quote is stale ({age:.0f}s old, max {limits.max_quote_age_s}s)"
                    )
        if p.kind != "entry" and not (p.qty > 0):
            reasons.append("quantity must be positive")

    if not is_entry:
        # Exits must stay possible (no halt/exposure/liquidity checks), but they may
        # only reduce an existing position: never open, flip or oversize one.
        reasons.extend(_check_closing(p, pf))
        return LimitCheck(not reasons, reasons)

    # --- entry-only checks ---
    if not (p.qty > 0):
        reasons.append("quantity must be positive")

    halt = trading_halted(pf, limits)
    if halt:
        reasons.append(halt)

    nav = pf.nav_usd
    nav_ok = math.isfinite(nav) and nav > 0

    # Inputs the sizing maths relies on must be finite numbers.
    finite = all(
        math.isfinite(x) for x in (p.exposure_usd, p.max_loss_usd, p.limit_price)
    ) and (p.stop_price is None or math.isfinite(p.stop_price))
    if not finite or p.exposure_usd < 0 or p.max_loss_usd < 0:
        reasons.append("proposal price, stop, exposure or max loss is not a valid amount")
    if inst.kind in {"STK", "FUT"} and p.stop_price is None:
        reasons.append(f"{inst.kind} entries require a stop price")
    elif inst.kind in {"STK", "FUT"} and finite:
        # The stop must be on the losing side of the limit: at or through it, it fires
        # at once (a requote can move the limit past the memo's stop).
        stop, limit = p.stop_price, p.limit_price
        if p.side == "BUY" and not (0 < stop < limit):  # type: ignore[operator]
            reasons.append(f"stop {stop:g} must be below the limit {limit:g} "
                           "(and above 0) for a BUY")
        elif p.side == "SELL" and not (stop > limit):  # type: ignore[operator]
            reasons.append(f"stop {stop:g} must be above the limit {limit:g} for a SELL")
    credit_ok = _is_credit_spread(p) and limits.allow_credit_spreads
    if finite and p.limit_price <= 0 and not credit_ok:
        reasons.append("limit price must be positive")

    exposure, max_loss = (
        _effective(p, mid) if finite else (math.inf, math.inf)
    )

    # Count distinct instruments, so adding to a held one is not a new position.
    open_instruments = {pos.instrument for pos in pf.positions}
    if p.instrument not in open_instruments and len(open_instruments) >= limits.max_open_positions:
        reasons.append(
            f"{len(open_instruments)} open positions, max {limits.max_open_positions}"
        )

    if nav_ok:
        risk_cap = nav * limits.risk_per_trade_pct / 100
        if not (max_loss <= risk_cap + 0.01):
            reasons.append(
                f"max loss {max_loss:.2f} USD exceeds risk per trade "
                f"{limits.risk_per_trade_pct:g}% of NAV ({risk_cap:.2f} USD)"
            )
        same = sum(_exposure(pos) for pos in pf.positions if _same(pos, p))
        cap = nav * limits.max_position_pct / 100
        if not (same + exposure <= cap + 1e-9):
            reasons.append(
                f"single position {same + exposure:.2f} USD exceeds max "
                f"{limits.max_position_pct:g}% of NAV ({cap:.2f} USD)"
            )
        pct = limits.regime_budget_pct.get(p.regime)
        if pct is None:
            reasons.append(f"no gross exposure budget for regime '{p.regime}'")
        else:
            budget = nav * pct / 100
            gross = sum(_exposure(pos) for pos in pf.positions) + exposure
            if not (gross <= budget + 1e-9):
                reasons.append(
                    f"gross exposure {gross:.2f} USD exceeds {p.regime} budget "
                    f"{pct:g}% of NAV ({budget:.2f} USD)"
                )

    if inst.kind in _FUTURES_KINDS:
        if not limits.futures_enabled:
            reasons.append("futures are disabled")
        if not (nav >= limits.futures_min_nav_usd):
            reasons.append(
                f"NAV {nav:.0f} USD is below the futures minimum of "
                f"{limits.futures_min_nav_usd:g} USD"
            )
        held = sum(abs(pos.qty) for pos in pf.positions if pos.instrument.kind in _FUTURES_KINDS)
        if not (held + p.qty <= limits.max_futures_contracts):
            reasons.append(
                f"{held + p.qty:g} futures contracts exceeds max {limits.max_futures_contracts}"
            )

    if inst.kind == "STK" and p.side == "SELL" and mandate.long_only_stocks:
        reasons.append("stocks are long-only; short sale blocked")

    if inst.kind in _OPTION_KINDS:
        _check_option(p, mid, limits, reasons)
        why = expiry_reason(inst, now, mandate)
        if why:
            reasons.append(why)

    if inst.kind == "STK":
        adv = liquidity.adv
        if adv is None or not (adv >= limits.min_stock_adv):
            shown = "unknown" if adv is None else f"{adv:,.0f}"
            reasons.append(
                f"average daily volume {shown} is below {limits.min_stock_adv:,} shares"
            )
    elif inst.kind in _OPTION_KINDS:
        sp = liquidity.spread_pct
        if sp is None or not (sp <= limits.max_option_spread_pct):
            shown = "unknown" if sp is None else f"{sp:.1f}%"
            reasons.append(
                f"bid/ask spread {shown} exceeds {limits.max_option_spread_pct:g}% of mid"
            )
        oi = liquidity.open_interest
        if oi is None or not (oi >= limits.min_open_interest):
            shown = "unknown" if oi is None else str(oi)
            reasons.append(f"open interest {shown} is below {limits.min_open_interest}")

    if not mandate.allow_us_etfs and inst.symbol.upper() in us_etfs:
        reasons.append(f"{inst.symbol} is a US ETF and US ETFs are not allowed")

    return LimitCheck(not reasons, reasons)


def _check_option(p: Proposal, mid: float | None, limits: Limits, reasons: list[str]) -> None:
    inst = p.instrument
    sign = 1 if p.side == "BUY" else -1

    # Never trust the LLM's cost estimate: recompute from the live quote.
    if mid is not None:
        expected = p.qty * mid * inst.multiplier
        diff = abs(p.max_loss_usd - expected)
        if not (diff <= expected * limits.price_tolerance_option_pct / 100):
            reasons.append(
                f"option cost mismatch: proposal max loss {p.max_loss_usd:.2f} USD vs "
                f"{expected:.2f} USD from the live quote "
                f"(tolerance {limits.price_tolerance_option_pct:g}%)"
            )

    if not inst.legs:
        reasons.append("option legs are missing; cannot verify the position is covered")
        return
    if inst.kind != "SPREAD" and len(inst.legs) != 1:
        reasons.append(f"{inst.kind} instrument must have exactly one leg")

    longs: dict[tuple, int] = defaultdict(int)
    shorts: dict[tuple, int] = defaultdict(int)
    for leg in inst.legs:
        eff = leg.ratio * sign
        key = (leg.right, leg.expiry)
        if eff > 0:
            longs[key] += eff
        elif eff < 0:
            shorts[key] -= eff
    if any(longs[k] < n for k, n in shorts.items()):
        reasons.append("uncovered short option: every short leg needs a long leg of the same right and expiry")

    if _is_credit_spread(p) and not limits.allow_credit_spreads:
        reasons.append("credit spread blocked: only debit spreads are allowed")


def _is_credit_spread(p: Proposal) -> bool:
    """Legs-based: anything that is not a clearly classified vertical debit spread."""
    inst = p.instrument
    if inst.kind != "SPREAD":
        return False
    if p.side == "SELL":
        return True  # selling a spread to open reverses a debit into a credit
    if len(inst.legs) != 2:
        return True  # cannot classify
    a, b = inst.legs
    if a.right != b.right or a.expiry != b.expiry or a.ratio * b.ratio >= 0 or abs(a.ratio) != abs(b.ratio):
        return True
    long, short = (a, b) if a.ratio > 0 else (b, a)
    if long.right == "C":
        return not (long.strike < short.strike)
    return not (long.strike > short.strike)
