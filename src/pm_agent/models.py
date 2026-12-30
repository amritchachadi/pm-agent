"""Domain models shared across the agent."""

import math
import uuid
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, computed_field

Regime = Literal["risk_on", "neutral", "risk_off"]


class OptionLeg(BaseModel, frozen=True):
    right: Literal["C", "P"]
    strike: float
    expiry: date
    ratio: int  # +1 long, -1 short


class Instrument(BaseModel, frozen=True):
    kind: Literal["STK", "OPT", "FUT", "FOP", "SPREAD"]
    symbol: str
    multiplier: float = 1
    legs: tuple[OptionLeg, ...] = ()
    expiry: date | None = None
    exchange: str = "SMART"
    currency: str = "USD"


class Quote(BaseModel):
    bid: float | None
    ask: float | None
    last: float | None
    ts: datetime

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        if math.isnan(self.bid) or math.isnan(self.ask):
            return None
        if self.bid <= 0 or self.ask <= 0:
            return None
        return (self.bid + self.ask) / 2


class ThesisMemo(BaseModel):
    symbol: str
    thesis: str
    priced_in: str
    catalyst: str
    horizon_days: int
    expression: Literal[
        "stock",
        "long_call",
        "long_put",
        "call_debit_spread",
        "put_debit_spread",
        "micro_future",
    ]
    entry: float
    stop: float | None
    max_loss_per_unit: float | None
    target: float
    confidence: Literal["low", "medium", "high"]
    option_legs: list[OptionLeg] = []


class RiskVerdict(BaseModel):
    decision: Literal["pass", "revise", "reject"]
    reasons: list[str]


class RegimeView(BaseModel):
    regime: Regime
    summary: str
    key_risks: list[str]


class Position(BaseModel):
    instrument: Instrument
    qty: float
    avg_cost: float
    market_value_usd: float
    risk_usd: float  # loss to stop, or max loss for defined-risk options
    # Synthetic: the unfilled remainder of an approved/working agent entry. Counts toward
    # entry budgets, never as a holding that can be closed.
    pending: bool = False


class Portfolio(BaseModel):
    nav_usd: float
    start_of_day_nav_usd: float
    high_water_usd: float
    positions: list[Position]
    as_of: datetime


ProposalState = Literal[
    "pending",
    "approved",
    "rejected",
    "expired",
    "blocked",
    "executing",
    "working",
    "filled",
    "cancelled",
    "failed",
]


class Proposal(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    created_at: datetime
    kind: Literal["entry", "exit", "trim", "adjust_stop", "expiry_close"]
    instrument: Instrument
    side: Literal["BUY", "SELL"]
    qty: int
    limit_price: float
    stop_price: float | None
    max_loss_usd: float
    exposure_usd: float
    memo: ThesisMemo | None
    verdict: RiskVerdict | None
    regime: Regime
    state: ProposalState = "pending"
    block_reason: str | None = None
    fallback: bool = False  # the day's fallback idea (Limits.fallback_idea), or its exit

    @computed_field  # type: ignore[prop-decorator]
    @property
    def order_ref(self) -> str:
        return f"pm-{self.id}"
