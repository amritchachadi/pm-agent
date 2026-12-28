"""Plain-text proposal message for Telegram (spec §7).

Plain text only (no parse mode): memo and verdict text come from the LLM and must not
be able to break or inject formatting. Output never exceeds Telegram's 4096-char limit.
"""

import math
import textwrap
from datetime import datetime
from zoneinfo import ZoneInfo

from pm_agent.models import Instrument, Portfolio, Proposal

TELEGRAM_MAX = 4096
NY = ZoneInfo("America/New_York")
_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_THESIS_LINES = 5
_TOP_REASONS = 3


def truncate(text: str, limit: int = TELEGRAM_MAX) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _num(x: float) -> str:
    return f"{x:g}"


def describe_instrument(inst: Instrument) -> str:
    out = f"{inst.symbol} ({inst.kind})"
    if inst.legs:
        legs = ", ".join(
            f"{'+' if leg.ratio > 0 else ''}{leg.ratio} {leg.expiry.isoformat()} "
            f"{leg.right}{_num(leg.strike)}"
            for leg in inst.legs
        )
        out += f" {legs}"
    elif inst.expiry is not None:
        out += f" exp {inst.expiry.isoformat()}"
    if inst.multiplier != 1:
        out += f" x{_num(inst.multiplier)}"
    return out


def _pct(x: float, pf: Portfolio | None) -> str:
    nav = pf.nav_usd if pf is not None else math.nan
    if not (math.isfinite(nav) and nav > 0 and math.isfinite(x)):
        return "n/a"
    return f"{x / nav * 100:.2f}%"


def _thesis(text: str) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        para = para.strip()
        if para:
            lines.extend(textwrap.wrap(para, width=90) or [""])
    if len(lines) > _THESIS_LINES:
        lines = lines[:_THESIS_LINES]
        lines[-1] = lines[-1] + " …"
    return lines


def format_proposal(p: Proposal, pf: Portfolio | None, *,
                    expires_at: datetime | None = None) -> str:
    inst = p.instrument
    if p.stop_price is not None:
        stop = f"{p.stop_price:.2f}"
    elif inst.kind in _OPTION_KINDS:
        stop = "none — max loss is the premium"
    else:
        stop = "none"
    exposure_pct = _pct(p.exposure_usd, pf)
    if exposure_pct != "n/a":
        exposure_pct = f"{p.exposure_usd / pf.nav_usd * 100:.1f}%"  # type: ignore[union-attr]

    lines = [
        f"Proposal: {p.kind} (id {p.id[:8]})",
        f"Instrument: {describe_instrument(inst)}",
        f"Side: {p.side}  Qty: {p.qty}",
        f"Limit: {p.limit_price:.2f}",
        f"Stop: {stop}",
        f"Max loss: {p.max_loss_usd:,.2f} USD ({_pct(p.max_loss_usd, pf)} of NAV)",
        f"Exposure: {p.exposure_usd:,.2f} USD ({exposure_pct} of NAV)",
        f"Regime: {p.regime}",
    ]
    if p.fallback:
        lines.insert(1, "DAILY FALLBACK at half size: no idea passed every check today. "
                        "Read the risk officer's view below."
                     if p.kind == "entry" else
                     "Daily fallback trade: its time limit is up.")
    if p.memo is not None:
        lines.append("")
        lines.append("Thesis:")
        lines.extend(_thesis(p.memo.thesis))
        lines.append(f"Catalyst: {p.memo.catalyst}")
        lines.append(f"Horizon: {p.memo.horizon_days} days")
    if p.verdict is not None:
        lines.append("")
        lines.append(f"Risk officer: {p.verdict.decision}")
        for r in p.verdict.reasons[:_TOP_REASONS]:
            lines.append(f"- {truncate(r, 300)}")
    if expires_at is not None:
        lines.append("")
        lines.append(f"Expires: {expires_at.astimezone(NY):%Y-%m-%d %H:%M} ET")
    return truncate("\n".join(lines))
