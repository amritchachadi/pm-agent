"""Hard-limit checks (spec §6). The last code gate before an order.

Fail closed: unknown or non-finite inputs block rather than pass. Every failing
reason is returned (not just the first); reasons are shown to the owner.
"""

import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from pm_agent.config import Limits, Mandate
from pm_agent.models import Portfolio, Position, Proposal, Quote

_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_DEBIT_SPREADS = {"call_debit_spread", "put_debit_spread"}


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


def _exposure(pos: Position) -> float:
    """Spec §6: stocks by market value; options and futures by loss at stop / max loss."""
    return abs(pos.market_value_usd if pos.instrument.kind == "STK" else pos.risk_usd)


def _same(pos: Position, p: Proposal) -> bool:
    return pos.instrument.kind == p.instrument.kind and pos.instrument.symbol == p.instrument.symbol


def check_limits(
    p: Proposal,
    pf: Portfolio,
    quote: Quote,
    now: datetime,
    limits: Limits,
    mandate: Mandate,
    liquidity: Liquidity,
    *,
    us_etfs: frozenset[str] = frozenset(),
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
                if not (age <= limits.max_quote_age_s):
                    reasons.append(
                        f"quote is stale ({age:.0f}s old, max {limits.max_quote_age_s}s)"
                    )
        if p.kind != "entry" and not (p.qty > 0):
            reasons.append("quantity must be positive")

    if not is_entry:
        return LimitCheck(not reasons, reasons)

    # --- entry-only checks ---
    if not (p.qty > 0):
        reasons.append("quantity must be positive")

    halt = trading_halted(pf, limits)
    if halt:
        reasons.append(halt)

    nav = pf.nav_usd
    nav_ok = math.isfinite(nav) and nav > 0
    exposure = p.exposure_usd
    if not (math.isfinite(exposure) and exposure >= 0):
        reasons.append("proposal exposure is not a valid amount")
        exposure_ok = False
    else:
        exposure_ok = True

    held_new = not any(_same(pos, p) for pos in pf.positions)
    if held_new and len(pf.positions) >= limits.max_open_positions:
        reasons.append(
            f"{len(pf.positions)} open positions, max {limits.max_open_positions}"
        )

    if nav_ok and exposure_ok:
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

    if inst.kind == "FUT":
        if not limits.futures_enabled:
            reasons.append("futures are disabled")
        if not (nav >= limits.futures_min_nav_usd):
            reasons.append(
                f"NAV {nav:.0f} USD is below the futures minimum of "
                f"{limits.futures_min_nav_usd:g} USD"
            )
        held = sum(pos.qty for pos in pf.positions if pos.instrument.kind == "FUT")
        if not (held + p.qty <= limits.max_futures_contracts):
            reasons.append(
                f"{held + p.qty:g} futures contracts exceeds max {limits.max_futures_contracts}"
            )

    if inst.kind == "STK" and p.side == "SELL" and mandate.long_only_stocks:
        reasons.append("stocks are long-only; short sale blocked")

    if inst.kind in _OPTION_KINDS:
        _check_option(p, mid, limits, reasons)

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

    is_credit = (
        p.side == "SELL"
        or not (p.limit_price >= 0)
        or (
            inst.kind == "SPREAD"
            and p.memo is not None
            and p.memo.expression not in _DEBIT_SPREADS
        )
    )
    if inst.kind == "SPREAD" and is_credit and not limits.allow_credit_spreads:
        reasons.append("credit spread blocked: only debit spreads are allowed")
