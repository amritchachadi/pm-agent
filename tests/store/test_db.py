import json
from datetime import UTC, date, datetime

import pytest

from pm_agent.models import Instrument, Proposal
from pm_agent.store import Store


def make_proposal(**kw) -> Proposal:
    defaults = dict(
        created_at=datetime(2026, 12, 8, 14, 30, tzinfo=UTC),
        kind="entry",
        instrument=Instrument(kind="STK", symbol="AAPL"),
        side="BUY",
        qty=10,
        limit_price=200.0,
        stop_price=190.0,
        max_loss_usd=100.0,
        exposure_usd=2000.0,
        memo=None,
        verdict=None,
        regime="neutral",
    )
    defaults.update(kw)
    return Proposal(**defaults)


@pytest.fixture
def s():
    store = Store(":memory:")
    yield store
    store.close()


def test_roundtrip_proposal_json(s):
    p = make_proposal()
    s.save_proposal(p)
    got = s.get_proposal(p.id)
    assert got == p
    assert got.order_ref == f"pm-{p.id}"
    assert s.get_proposal("nope") is None


def test_save_proposal_is_upsert(s):
    p = make_proposal()
    s.save_proposal(p)
    p2 = p.model_copy(update={"state": "blocked", "block_reason": "limit"})
    s.save_proposal(p2)
    assert len(s.list_proposals()) == 1
    got = s.get_proposal(p.id)
    assert got.state == "blocked" and got.block_reason == "limit"


def test_transition_compare_and_set(s):
    p = make_proposal()
    s.save_proposal(p)
    assert s.transition(p.id, {"pending"}, "approved")
    assert not s.transition(p.id, {"pending"}, "approved")  # second tap
    assert s.get_proposal(p.id).state == "approved"


def test_transition_missing_id(s):
    assert not s.transition("nope", {"pending"}, "approved")


def test_transition_updates_json_state_and_logs_event(s):
    p = make_proposal()
    s.save_proposal(p)
    assert s.transition(p.id, {"pending", "blocked"}, "rejected", note="owner said no")
    row = s._conn.execute(
        "SELECT state, json FROM proposals WHERE id=?", (p.id,)
    ).fetchone()
    assert row["state"] == "rejected"
    assert json.loads(row["json"])["state"] == "rejected"
    ev = s._conn.execute(
        "SELECT ts, kind, json FROM events WHERE kind='transition'"
    ).fetchall()
    assert len(ev) == 1
    payload = json.loads(ev[0]["json"])
    assert payload["id"] == p.id
    assert payload["from"] == "pending"
    assert payload["to"] == "rejected"
    assert payload["note"] == "owner said no"
    assert datetime.fromisoformat(ev[0]["ts"]).utcoffset().total_seconds() == 0


def test_failed_transition_logs_nothing(s):
    p = make_proposal()
    s.save_proposal(p)
    assert not s.transition(p.id, {"approved"}, "executing")
    assert s._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_list_proposals_filter(s):
    a, b = make_proposal(), make_proposal(state="approved")
    s.save_proposal(a)
    s.save_proposal(b)
    assert {p.id for p in s.list_proposals()} == {a.id, b.id}
    assert [p.id for p in s.list_proposals({"approved"})] == [b.id]
    assert s.list_proposals(set()) == []


def test_log_event(s):
    s.log_event("verdict", {"decision": "pass", "n": 1})
    r = s._conn.execute("SELECT kind, json FROM events").fetchone()
    assert r["kind"] == "verdict"
    assert json.loads(r["json"]) == {"decision": "pass", "n": 1}


def test_high_water_is_max_nav(s):
    assert s.high_water() is None
    s.record_nav(date(2026, 12, 1), 10_000.0)
    s.record_nav(date(2026, 12, 2), 12_000.0)
    s.record_nav(date(2026, 12, 3), 11_000.0)
    assert s.high_water() == 12_000.0


def test_record_nav_first_of_day_wins(s):
    d = date(2026, 12, 1)
    s.record_nav(d, 10_000.0)
    s.record_nav(d, 9_000.0)
    assert s.start_of_day_nav(d) == 10_000.0
    assert s.start_of_day_nav(date(2026, 12, 2)) is None


def test_journal_latest(s):
    assert s.latest_journal() is None
    s.save_journal(date(2026, 12, 1), "old")
    s.save_journal(date(2026, 12, 2), "new")
    s.save_journal(date(2026, 12, 2), "new2")
    assert s.latest_journal() == "new2"


def test_llm_tokens(s):
    d = date(2026, 12, 1)
    assert s.llm_tokens_today(d) == 0
    s.add_llm_tokens(d, 100)
    s.add_llm_tokens(d, 50)
    assert s.llm_tokens_today(d) == 150
    assert s.llm_tokens_today(date(2026, 12, 2)) == 0


def test_file_db_wal_and_persistence(tmp_path):
    path = tmp_path / "pm.db"
    s1 = Store(path)
    assert s1._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    p = make_proposal()
    s1.save_proposal(p)
    s1.transition(p.id, {"pending"}, "approved")
    s1.close()
    s2 = Store(path)
    assert s2.get_proposal(p.id).state == "approved"
    assert not s2.transition(p.id, {"pending"}, "approved")
    s2.close()
