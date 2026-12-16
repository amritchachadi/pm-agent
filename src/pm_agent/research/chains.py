"""End-of-day SPX option chains from HistoricalData.net archives.

An archive is a ZIP with one CSV per trading day and a ``manifest.json`` of SHA-256 sums.
Files are read straight from the ZIP and checked against the manifest first; nothing is
unpacked and no code shipped with the data is run.
"""

import hashlib
import io
import json
import zipfile
from datetime import date
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from pm_agent.strategy.index_spread import target_expiry, target_strikes

_DIR = "day_by_date/"
_SUFFIX = "_options.csv"
_ROOTS = ("SPX", "SPXW")
_XSP_SCALE = 10.0  # XSP is one tenth of SPX
_COLS = {"underlying": "root", "expiration": "expiry", "strike": "strike", "type": "right",
         "bid": "bid", "ask": "ask", "iv": "iv", "delta": "delta",
         "open_interest": "open_interest", "underlying_close": "spot",
         "settlement_time": "settlement"}


class SpreadQuote(NamedTuple):
    """The rule's spread on one day, in XSP points (x $100 per contract)."""

    expiry: date
    long: float
    short: float
    spot: float
    mid: float
    half_widths: tuple[float, float]  # long leg, short leg
    open_interest: int  # the smaller of the two legs

    @property
    def slippage(self) -> float:
        """Expected slippage per leg: half the quoted width, averaged over the legs."""
        return sum(self.half_widths) / 2


def _manifest(z: zipfile.ZipFile) -> dict[date, dict]:
    files = json.loads(z.read(f"{_DIR}manifest.json"))["files"]
    return {date.fromisoformat(f["name"].removesuffix(_SUFFIX)): f for f in files}


def days(archive: Path) -> list[date]:
    with zipfile.ZipFile(archive) as z:
        return sorted(_manifest(z))


def load_day(archive: Path, day: date) -> pd.DataFrame:
    """SPX and SPXW rows of ``day``. KeyError if the archive has no such day, ValueError
    if the file does not match its checksum."""
    with zipfile.ZipFile(archive) as z:
        entry = _manifest(z)[day]
        raw = z.read(_DIR + entry["name"])
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"{entry['name']}: checksum does not match the manifest")
    df = pd.read_csv(io.BytesIO(raw), usecols=list(_COLS), low_memory=False)
    df = df[df["underlying"].isin(_ROOTS)].rename(columns=_COLS).reset_index(drop=True)
    df["expiry"] = [date.fromisoformat(e) for e in df["expiry"]]
    return df[list(_COLS.values())]


def spread_quote(chain: pd.DataFrame, today: date) -> SpreadQuote | None:
    """The rule's call spread priced from PM-settled SPX options at one tenth scale. None
    if the rule finds no contract or a leg lacks a usable two-sided quote."""
    calls = chain[(chain["settlement"] == "PM") & (chain["right"] == "call")]
    expiry = target_expiry(set(calls["expiry"]), today)
    if expiry is None:
        return None
    calls = calls[calls["expiry"] == expiry].drop_duplicates("strike").set_index("strike")
    spot = float(calls["spot"].iloc[0]) / _XSP_SCALE
    pair = target_strikes([k / _XSP_SCALE for k in calls.index], spot)
    if pair is None:
        return None
    legs = [calls.loc[round(k * _XSP_SCALE, 4)] for k in pair]
    if any(not 0 < leg["bid"] <= leg["ask"] for leg in legs):  # also false for NaN
        return None
    lo, hi = legs
    return SpreadQuote(
        expiry=expiry, long=pair[0], short=pair[1], spot=spot,
        mid=(lo["bid"] + lo["ask"] - hi["bid"] - hi["ask"]) / 2 / _XSP_SCALE,
        half_widths=((lo["ask"] - lo["bid"]) / 2 / _XSP_SCALE,
                     (hi["ask"] - hi["bid"]) / 2 / _XSP_SCALE),
        open_interest=int(min(lo["open_interest"], hi["open_interest"])))
