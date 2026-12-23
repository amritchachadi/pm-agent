# Volatility log: how it will be scored

Written 2026-12-23, before the first record. The agent logs one `vol_forecast` event a day
after the journal (`src/pm_agent/research/vol_log.py`). Nothing reads it for decisions.

**Why:** the regression with a one-year term (`log_har_year`) was chosen after seeing
results, so it needs data that did not exist then. Implied volatility on single stocks was
never compared.

**Target:** realised volatility of the next 20 sessions, from daily closes.

**When:** once, after 120 recorded days whose 20 sessions are complete, which is about seven
months. Those days hold only about six separate 20-session windows, so expect wide
intervals; do not stop early because the numbers look good.

**Rules** (QLIKE loss, 95% interval from 40-session blocks, common rows only):

1. The regression replaces the 20-day figure shown to the LLM only if its loss is lower
   with the whole interval below zero. The change itself still needs the owner's approval.
2. If implied volatility beats the regression by the same rule, prefer implied where it is
   available.
3. Otherwise report the result and change nothing.

**Known limits:** implied volatility covers about 30 calendar days and includes a risk
premium, so it tends to sit above what is realised. It is read after the close, on whatever
data the account receives. Days when the agent is down, or IB does not answer within five
minutes, are lost. If fewer than 80% of rows have implied volatility, rule 2 is not
applied.
