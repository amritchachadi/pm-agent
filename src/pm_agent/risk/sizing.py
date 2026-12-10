"""Risk-based position sizing (spec §5.4, §6). Pure function, never raises."""

import math
from typing import NamedTuple

from pm_agent.config import Limits
from pm_agent.models import Instrument, ThesisMemo

_STOP_BASED = {"stock", "micro_future"}
_OPTION_BASED = {"long_call", "long_put", "call_debit_spread", "put_debit_spread"}
_KINDS = {
    "stock": {"STK"},
    "micro_future": {"FUT"},
    "long_call": {"OPT", "FOP"},
    "long_put": {"OPT", "FOP"},
    "call_debit_spread": {"SPREAD"},
    "put_debit_spread": {"SPREAD"},
}
_MIN_PER_UNIT_USD = 0.01
_EPS = 1e-9


class SizeResult(NamedTuple):
    qty: int
    max_loss_usd: float
    exposure_usd: float
    reason: str | None


def _zero(reason: str) -> SizeResult:
    return SizeResult(0, 0.0, 0.0, reason)


def _ok(x: float | None) -> bool:
    return x is not None and math.isfinite(x) and x > 0


def _floor(x: float) -> int:
    return math.floor(x + _EPS)


def size_trade(
    memo: ThesisMemo, instrument: Instrument, nav_usd: float, limits: Limits
) -> SizeResult:
    if not _ok(nav_usd):
        return _zero("NAV is not a positive finite number")
    if not _ok(instrument.multiplier):
        return _zero("instrument multiplier is invalid")
    budget = nav_usd * limits.risk_per_trade_pct / 100
    if not _ok(budget):
        return _zero("risk budget is zero")
    mult = instrument.multiplier

    allowed = _KINDS.get(memo.expression)
    if allowed is None:
        return _zero(f"unsupported expression {memo.expression}")
    if instrument.kind not in allowed:
        return _zero(
            f"instrument kind {instrument.kind} does not match expression {memo.expression}"
        )
    if memo.expression == "stock" and mult != 1:
        return _zero("stock multiplier must be 1")

    if memo.expression in _STOP_BASED:
        if not _ok(memo.entry):
            return _zero("entry price is invalid")
        if memo.stop is None or not math.isfinite(memo.stop):
            return _zero("stop price is required for sizing")
        if memo.stop <= 0 or memo.stop >= memo.entry:
            return _zero(f"stop {memo.stop:.2f} must be below entry {memo.entry:.2f} (long only)")
        per_unit = (memo.entry - memo.stop) * mult
    elif memo.expression in _OPTION_BASED:
        if not _ok(memo.max_loss_per_unit):
            return _zero("max loss per unit is required and must be positive")
        per_unit = memo.max_loss_per_unit * mult  # type: ignore[operator]

    else:
        return _zero(f"unsupported expression {memo.expression}")

    if not math.isfinite(per_unit) or per_unit < _MIN_PER_UNIT_USD:
        return _zero(f"risk per unit {per_unit:.4f} is below the 0.01 USD minimum")
    ratio = budget / per_unit
    if not math.isfinite(ratio):
        return _zero("risk per unit is too small to size")
    qty = _floor(ratio)
    if qty < 1:
        return _zero(f"risk per contract {per_unit:.2f} > budget {budget:.2f}")

    if memo.expression == "stock":
        cap_usd = nav_usd * limits.max_position_pct / 100
        qty = min(qty, _floor(cap_usd / memo.entry))
        if qty < 1:
            return _zero(
                f"one share ({memo.entry:.2f}) exceeds max position {cap_usd:.2f}"
            )
        exposure = qty * memo.entry
    elif memo.expression == "micro_future":
        qty = min(qty, limits.max_futures_contracts)
        if qty < 1:
            return _zero("max_futures_contracts allows no contracts")
        exposure = qty * per_unit
    else:
        exposure = qty * per_unit

    return SizeResult(qty, round(qty * per_unit, 2), round(exposure, 2), None)
