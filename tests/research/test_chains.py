"""Vendor option files: verified, filtered to SPX, and priced with the spread rule."""

import hashlib
import json
import zipfile
from datetime import date

import pytest

from pm_agent.research.chains import days, load_day, spread_quote

DAY = date(2022, 9, 15)
COLS = ("underlying,expiration,type,strike,quote_date,bid,ask,open_interest,"
        "underlying_close,settlement_time,iv,delta")


def row(strike, bid, ask, *, root="SPXW", right="call", exp="2022-12-15", settle="PM"):
    return f"{root},{exp},{right},{strike},2022-09-15,{bid},{ask},700,3901.0,{settle},0.25,0.5"


# The rule on SPX 3901 (XSP 390.1): strikes 3885/3915 are 3 wide, centred on 390.0.
GOOD = [row(3885, 200.0, 202.0), row(3915, 182.0, 183.0)]


def archive(tmp_path, rows, *, tamper=False):
    body = "\n".join([COLS, *rows]) + "\n"
    name = "2022-09-15_options.csv"
    man = {"files": [{"name": name, "rows": len(rows), "bytes": len(body),
                      "sha256": hashlib.sha256(body.encode()).hexdigest()}]}
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("day_by_date/manifest.json", json.dumps(man))
        z.writestr(f"day_by_date/{name}", body[:-40] if tamper else body)
    return p


def test_days_come_from_the_manifest(tmp_path):
    assert days(archive(tmp_path, GOOD)) == [DAY]


def test_only_spx_roots_are_kept(tmp_path):
    df = load_day(archive(tmp_path, [*GOOD, row(400, 1, 2, root="SPY")]), DAY)
    assert list(df["root"]) == ["SPXW", "SPXW"]
    assert list(df["strike"]) == [3885, 3915]
    assert df["expiry"].iloc[0] == date(2022, 12, 15)


def test_altered_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        load_day(archive(tmp_path, GOOD, tamper=True), DAY)


def test_unknown_day_is_refused(tmp_path):
    with pytest.raises(KeyError):
        load_day(archive(tmp_path, GOOD), date(2022, 9, 16))


def test_spread_quote_in_xsp_dollars(tmp_path):
    q = spread_quote(load_day(archive(tmp_path, GOOD), DAY), DAY)
    assert (q.expiry, q.long, q.short, q.spot) == (date(2022, 12, 15), 388.5, 391.5, 390.1)
    assert q.mid == pytest.approx(1.85)            # (201.0 - 182.5) / 10
    assert q.half_widths == pytest.approx((0.10, 0.05))
    assert q.slippage == pytest.approx(0.075)      # mean per leg
    assert q.open_interest == 700


def test_am_settled_and_put_rows_are_ignored(tmp_path):
    am = [row(3885, 200, 202, settle="AM"), row(3915, 182, 183, settle="AM")]
    puts = [row(3885, 200, 202, right="put"), row(3915, 182, 183, right="put")]
    assert spread_quote(load_day(archive(tmp_path, am + puts), DAY), DAY) is None


@pytest.mark.parametrize("bid, ask", [("", 183.0), (182.0, ""), (184.0, 183.0), (0, 183.0)])
def test_unusable_leg_gives_no_quote(tmp_path, bid, ask):
    df = load_day(archive(tmp_path, [GOOD[0], row(3915, bid, ask)]), DAY)
    assert spread_quote(df, DAY) is None
