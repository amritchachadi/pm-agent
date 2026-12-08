"""SQLite audit trail and idempotency primitive.

Synchronous sqlite3, one connection per Store, commit after every write.
Never pass secrets through ``log_event``.
"""

import json
import contextlib
import sqlite3
import threading
from datetime import UTC, date, datetime
from importlib import resources
from pathlib import Path

from pm_agent.models import Proposal, ProposalState


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path | str) -> None:
        self._path = str(path)
        self._lock = threading.RLock()
        # isolation_level=None: autocommit; transactions are explicit (BEGIN/COMMIT).
        self._conn = sqlite3.connect(
            self._path, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        if self._path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(
            resources.files("pm_agent.store").joinpath("schema.sql").read_text()
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- proposals ---------------------------------------------------------

    def save_proposal(self, p: Proposal) -> None:
        """Insert a new proposal, or update an existing one's content.

        An existing id keeps its stored state (column and JSON): state changes
        only via ``transition``, so a stale copy can never revert it. New ids
        are inserted with ``p.state``.
        """
        with self._lock:
            self._conn.execute(
                "INSERT INTO proposals(id, state, json, updated_at)"
                " VALUES (?, ?, ?, ?)"
                " ON CONFLICT(id) DO UPDATE SET"
                " json=json_set(excluded.json, '$.state', proposals.state),"
                " updated_at=excluded.updated_at",
                (p.id, p.state, p.model_dump_json(), _now()),
            )

    def get_proposal(self, id: str) -> Proposal | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT json FROM proposals WHERE id=?", (id,)
            ).fetchone()
            return Proposal.model_validate_json(row["json"]) if row else None

    def list_proposals(
        self, states: set[ProposalState] | None = None
    ) -> list[Proposal]:
        with self._lock:
            if states is None:
                rows = self._conn.execute(
                    "SELECT json FROM proposals ORDER BY updated_at, rowid"
                ).fetchall()
            elif not states:
                return []
            else:
                marks = ",".join("?" * len(states))
                rows = self._conn.execute(
                    f"SELECT json FROM proposals WHERE state IN ({marks})"
                    " ORDER BY updated_at, rowid",
                    tuple(states),
                ).fetchall()
            return [Proposal.model_validate_json(r["json"]) for r in rows]

    def transition(
        self,
        id: str,
        from_states: set[ProposalState],
        to: ProposalState,
        note: str = "",
    ) -> bool:
        """Atomic compare-and-set on state. False if not applied."""
        if not from_states:
            return False
        marks = ",".join("?" * len(from_states))
        now = _now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                prev = self._conn.execute(
                    "SELECT state FROM proposals WHERE id=?", (id,)
                ).fetchone()
                cur = self._conn.execute(
                    "UPDATE proposals SET state=?,"
                    " json=json_set(json, '$.state', ?), updated_at=?"
                    " WHERE id=? AND state IN (" + marks + ")",
                    (to, to, now, id, *from_states),
                )
                applied = cur.rowcount == 1
                if applied:
                    self._conn.execute(
                        "INSERT INTO events(ts, kind, json) VALUES (?, ?, ?)",
                        (
                            now,
                            "transition",
                            json.dumps(
                                {
                                    "id": id,
                                    "from": prev["state"],
                                    "to": to,
                                    "note": note,
                                }
                            ),
                        ),
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.execute("ROLLBACK")
                raise
            return applied

    # -- audit -------------------------------------------------------------

    def log_event(self, kind: str, payload: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(ts, kind, json) VALUES (?, ?, ?)",
                (_now(), kind, json.dumps(payload, default=str)),
            )

    def list_events(self, kind: str) -> list[dict]:
        """Payloads of every event of ``kind``, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT json FROM events WHERE kind=? ORDER BY id", (kind,)
            ).fetchall()
            return [json.loads(r["json"]) for r in rows]

    # -- nav ---------------------------------------------------------------

    def record_nav(self, d: date, nav_usd: float) -> None:
        with self._lock:
            """First record of a day wins."""
            self._conn.execute(
                "INSERT OR IGNORE INTO nav(date, nav_usd) VALUES (?, ?)",
                (d.isoformat(), nav_usd),
            )

    def high_water(self) -> float | None:
        with self._lock:
            row = self._conn.execute("SELECT MAX(nav_usd) AS m FROM nav").fetchone()
            return row["m"]

    def start_of_day_nav(self, d: date) -> float | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT nav_usd FROM nav WHERE date=?", (d.isoformat(),)
            ).fetchone()
            return row["nav_usd"] if row else None

    # -- journal / llm usage ----------------------------------------------

    def save_journal(self, d: date, text: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO journal(date, text) VALUES (?, ?)",
                (d.isoformat(), text),
            )

    def latest_journal(self) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT text FROM journal ORDER BY date DESC LIMIT 1"
            ).fetchone()
            return row["text"] if row else None

    def llm_tokens_today(self, d: date) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT tokens FROM llm_usage WHERE date=?", (d.isoformat(),)
            ).fetchone()
            return row["tokens"] if row else 0

    def add_llm_tokens(self, d: date, n: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO llm_usage(date, tokens) VALUES (?, ?)"
                " ON CONFLICT(date) DO UPDATE SET tokens = tokens + excluded.tokens",
                (d.isoformat(), n),
            )
