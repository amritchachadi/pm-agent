# XSP Spreads Phase 0 Checks: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find out, at no cost, whether the target XSP spread exists as assumed and can be traded for $0.06 per leg or less.

**Architecture:** A pure rule module picks the expiry and strikes. Two offline tools use it: a loader for vendor option files, and a recorder that reads live quotes from the Gateway. Nothing here is imported by the running agent.

**Tech Stack:** Python 3.12, pandas, ib_async, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-16-xsp-index-spreads-design.md` (§5 rule, §6 Phase 0)

## Global Constraints

- Expiry: listed expiry closest to 91 days, between 75 and 110 days.
- Width: $3, else the next wider listed width up to $5, else no trade. Strikes centred on XSP spot.
- Recording times: 10:15, 12:30 and 15:00 ET, for 10 NYSE sessions.
- Expected slippage per leg is half the quoted leg width. Gate: at most $0.06.
- IB access is read-only, on its own client ID (33). The agent's ID is 17.
- Data files stay under `data/` (git-ignored). Never run code shipped with vendor data.
- Sizing (§5) belongs to Phase 1 and is not built here.

## Review Focus

1. Gateway down or restarting at a slot: keep retrying within the slot, then record a miss and carry on.
2. A leg with only one side quoted, or a crossed quote: record it as unusable, never as zero cost.
3. Recorder restarted mid-run: continue the 10-session count from the file, and do not repeat a slot.
4. Early-close sessions: skip slots at or after the close.
5. A truncated or altered vendor file: refuse it rather than load part of it.

---

### Task 1: The contract rule

**Files:** Create `src/pm_agent/strategy/__init__.py`, `src/pm_agent/strategy/index_spread.py`. Test `tests/strategy/test_index_spread.py`.

**Interfaces, produces:**
- `target_expiry(expiries: Iterable[date], today: date) -> date | None`
- `target_strikes(strikes: Iterable[float], spot: float) -> tuple[float, float] | None`, the long then the short strike

- [x] Tests first: picks the expiry closest to 91 days; a tie takes the earlier; bounds 75 and 110 are included; none in range gives `None`. Picks the $3 pair centred nearest spot; falls back to $5 when only $5 strikes exist; prefers $4 over $5; `None` when the narrowest pair is over $5, when the nearest centre is over $2.50 from spot, or when spot is not a positive number.
- [x] Run and see them fail, implement, run and see them pass.

### Task 2: Vendor file loader

**Files:** Create `src/pm_agent/research/__init__.py`, `src/pm_agent/research/chains.py`. Test `tests/research/test_chains.py`.

**Interfaces, produces:**
- `days(archive: Path) -> list[date]`
- `load_day(archive: Path, day: date) -> pd.DataFrame`: SPX and SPXW rows only, columns `root, expiry, strike, right, bid, ask, iv, delta, open_interest, spot, settlement`
- `spread_quote(chain: pd.DataFrame, today: date) -> SpreadQuote | None`: the rule applied at one tenth scale, PM-settled only, in XSP dollars

- [x] Tests first, on a small archive built in the test: other symbols are dropped; a checksum mismatch raises; prices scale by ten; AM expiries are ignored; a leg missing a side gives `None`.
- [x] Run and see them fail, implement, run and see them pass.

### Task 3: Live cost recorder

**Files:** Create `src/pm_agent/research/xsp_costs.py`. Test `tests/research/test_xsp_costs.py`.

**Interfaces, consumes** Task 1. **Produces:**
- `slots(day: date) -> list[datetime]`
- `next_slot(now: datetime, done: set[str]) -> datetime`
- `measure(ib, now: datetime) -> dict`
- `report(rows: list[dict]) -> str`
- Command: `python -m pm_agent.research.xsp_costs record|once|report`

- [x] Tests first: slots on a normal, early-close and closed day; `next_slot` skips recorded slots; one-sided and crossed legs are unusable; the report gives median and 90th-percentile slippage, counts misses and states pass, fail or not enough data.
- [x] Run and see them fail, implement, run and see them pass.
- [ ] Once the Gateway is up, `once` confirms the contract (expiry, strikes, tick, settlement). Then start `record` detached.

### Task 4: Real against modelled prices

- [x] Run `spread_quote` over all 127 sample days. Compare the real mid debit with the modelled one, and report leg widths and open interest. This is a one-off script, not repo code.
