"""Offline scoring of volatility and ranking forecasts: no look-ahead, honest baselines."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pm_agent.research import forecast_eval as fe


def _closes(n=300, vols=(0.01, 0.02, 0.03), seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-16", periods=n)
    return pd.DataFrame({f"S{i}": 100 * np.exp(np.cumsum(rng.normal(0, v, n)))
                         for i, v in enumerate(vols)}, index=idx)


def test_realized_vol_uses_only_the_h_returns_after_the_origin():
    c = pd.DataFrame({"A": [100.0, 200.0, 200.0, 200.0, 100.0]},
                     index=pd.bdate_range("2025-02-03", periods=5))
    rv = fe.realized_vol(c, 2)["A"]
    assert rv.iloc[0] == pytest.approx(np.log(2) * np.sqrt(252 / 2))
    assert rv.iloc[1] == 0  # the jump into bar 1 is already past
    assert rv.iloc[2] == pytest.approx(np.log(2) * np.sqrt(252 / 2))
    assert rv.iloc[3:].isna().all()  # window not complete


@pytest.mark.parametrize("name", ["trailing", "ewma", "har", "log_har", "log_har_year"])
def test_baselines_do_not_change_when_the_future_changes(name):
    c = _closes(600)
    cut = 400
    other = c.copy()
    other.iloc[cut + 1:] *= np.linspace(1, 5, len(c) - cut - 1)[:, None]
    f = (fe.BASELINES | fe.EXTRA_BASELINES)[name]
    pd.testing.assert_frame_equal(f(c, 20).iloc[:cut + 1], f(other, 20).iloc[:cut + 1])
    assert f(c, 20).iloc[cut].notna().all()


def test_qlike_is_zero_for_a_perfect_forecast_and_punishes_low_forecasts_more():
    assert fe.qlike(0.2, 0.2) == pytest.approx(0)
    assert fe.qlike(0.2, 0.1) > fe.qlike(0.2, 0.4) > 0


def test_forecasts_at_or_before_the_training_cutoff_are_refused():
    f = pd.DataFrame({"A": [0.2, 0.2]}, index=pd.to_datetime(["2025-01-15", "2025-01-16"]))
    with pytest.raises(ValueError, match="cutoff"):
        fe.require_after_cutoff(f, date(2025, 1, 15))
    fe.require_after_cutoff(f.iloc[1:], date(2025, 1, 15))


def test_score_vol_compares_every_model_on_the_same_rows():
    c = _closes()
    rv = fe.realized_vol(c, 20)
    good, partial = rv * 1.0, rv * 2.0
    partial.iloc[:100] = np.nan
    s = fe.score_vol(c, {"good": good, "partial": partial}, 20, baseline="partial")
    assert s["n"].nunique() == 1
    assert s.loc["good", "qlike"] == pytest.approx(0, abs=1e-12)
    assert s.loc["good", "diff_hi"] < 0  # better than the baseline, CI excludes zero
    assert s.loc["partial", "diff"] == 0


def test_score_vol_with_no_common_rows_raises():
    c = _closes(60)
    with pytest.raises(ValueError, match="common"):
        fe.score_vol(c, {"a": fe.realized_vol(c, 20) * np.nan}, 20, baseline="a")


def test_rank_ic_is_one_for_perfect_ranks_and_skips_thin_dates():
    idx = pd.bdate_range("2025-02-03", periods=2)
    s = pd.DataFrame([[1, 2, 3, 4, 5], [1, 2, np.nan, np.nan, np.nan]], index=idx,
                     columns=list("ABCDE"), dtype=float)
    r = pd.DataFrame([[.1, .2, .3, .4, .5]] * 2, index=idx, columns=list("ABCDE"))
    ic = fe.rank_ic(s, r)
    assert ic.tolist() == [pytest.approx(1.0)]


def test_forward_open_return_enters_the_session_after_the_signal():
    o = pd.DataFrame({"A": [1.0, 10.0, 11.0, 12.0]}, index=pd.bdate_range("2025-02-03", periods=4))
    assert fe.forward_open_return(o, 2)["A"].iloc[0] == pytest.approx(0.2)
    assert fe.forward_open_return(o, 2)["A"].iloc[1:].isna().all()


def test_top_k_charges_turnover_only_on_names_that_change():
    idx = pd.bdate_range("2025-02-03", periods=4)
    s = pd.DataFrame([[3., 2., 1.]] * 4, index=idx, columns=list("ABC"))
    r = pd.DataFrame(0.0, index=idx, columns=list("ABC"))
    t = fe.top_k(s, r, k=1, h=2, cost_bps=10)
    assert t["net"].tolist() == [pytest.approx(-0.001), 0.0]  # buy once, then hold
    s.iloc[2] = [1., 2., 3.]
    t = fe.top_k(s, r, k=1, h=2, cost_bps=10)
    assert t["net"].tolist() == [pytest.approx(-0.001), pytest.approx(-0.002)]


def test_read_forecasts_rejects_duplicates_and_bad_values(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("date,symbol,value\n2025-02-03,A,0.2\n2025-02-03,A,0.3\n")
    with pytest.raises(ValueError, match="duplicate"):
        fe.read_forecasts(p)
    p.write_text("date,symbol,value\n2025-02-03,A,inf\n")
    with pytest.raises(ValueError, match="finite"):
        fe.read_forecasts(p)
    p.write_text("date,symbol,value\n2025-02-03,A,0.2\n2025-02-04,B,0.3\n")
    f = fe.read_forecasts(p)
    assert f.loc["2025-02-03", "A"] == 0.2 and np.isnan(f.loc["2025-02-04", "A"])


def test_atm_iv_takes_the_expiry_and_strike_nearest_and_averages_call_and_put():
    rows = [("2025-03-05", 100, "call", .30), ("2025-03-05", 100, "put", .20),
            ("2025-03-05", 110, "call", .90), ("2025-06-20", 100, "call", .80)]
    ch = pd.DataFrame(rows, columns=["expiration", "strike", "type", "iv"])
    ch["underlying_close"] = 101.0
    assert fe.atm_iv(ch, date(2025, 2, 3)) == pytest.approx(0.25)
    assert fe.atm_iv(ch.assign(iv=np.nan), date(2025, 2, 3)) is None


def test_split_adjust_removes_the_split_jump():
    c = pd.Series([900.0, 300.0, 303.0], index=pd.to_datetime(
        ["2022-08-24", "2022-08-25", "2022-08-26"]))
    assert fe.split_adjust(c, {date(2022, 8, 25): 3}).tolist() == [300.0, 300.0, 303.0]


def test_score_vol_counts_only_scored_rows():
    c = _closes()
    f = fe.realized_vol(c, 20)
    f.iloc[:100] = np.nan
    s = fe.score_vol(c, {"a": f}, 20, baseline="a")
    assert s.loc["a", "dates"] == 300 - 100 - 20
    assert s.loc["a", "n"] == 3 * s.loc["a", "dates"]


def test_top_k_holds_h_sessions_even_when_scores_are_not_daily():
    idx = pd.bdate_range("2025-02-03", periods=12)
    r = pd.DataFrame(0.01, index=idx, columns=list("AB"))
    s = pd.DataFrame(1.0, index=idx[[0, 3, 5, 6, 10]], columns=list("AB"))
    assert list(fe.top_k(s, r, k=1, h=5, cost_bps=0).index) == [idx[0], idx[5], idx[10]]


def test_common_masks_every_model_to_the_same_cells():
    idx = pd.bdate_range("2025-02-03", periods=3)
    a = pd.DataFrame([[1., 2.], [1., np.nan], [1., 2.]], index=idx, columns=list("AB"))
    b = pd.DataFrame([[1., 2., 3.], [1., 2., 3.]], index=idx[:2], columns=list("ABC"))
    out = fe.common({"a": a, "b": b})
    for f in out.values():
        assert list(f.index) == list(idx[:2]) and list(f.columns) == ["A", "B"]
        assert f.notna().to_numpy().tolist() == [[True, True], [True, False]]


@pytest.mark.parametrize("cmd", ["vol", "rank"])
def test_command_line_scores_a_model_and_refuses_one_inside_its_cutoff(cmd, tmp_path, capsys):
    c = _closes(vols=(0.01, 0.012, 0.014, 0.016, 0.018, 0.02))
    c.to_csv(tmp_path / "p.csv", index_label="date")
    f = (c * 0 + 0.2).iloc[200:].stack().rename("value")
    f.rename_axis(["date", "symbol"]).to_csv(tmp_path / "f.csv")
    argv = [cmd, str(tmp_path / "p.csv"), f"m={tmp_path / 'f.csv'}", "--cutoff"]
    if cmd == "rank":  # a constant has no ranking, so score the prices themselves
        c.iloc[200:].stack().rename("value").rename_axis(["date", "symbol"]).to_csv(
            tmp_path / "f.csv")
    assert fe.main([*argv, "2025-01-15"]) == 0
    assert "m" in capsys.readouterr().out
    with pytest.raises(ValueError, match="cutoff"):
        fe.main([*argv, "2026-01-15"])


def test_log_har_lifts_har_to_the_mean_of_the_variance():
    c = _closes()
    plain, fixed = fe.har(c, 20), fe.log_har(c, 20)
    ok = plain.notna()
    assert ((fixed > plain) | ~ok).all().all()  # mean of a lognormal exceeds its median
    s = fe.score_vol(c, {"har": plain, "log_har": fixed}, 20, baseline="har")
    assert s.loc["log_har", "n"] == s.loc["har", "n"]


def test_interval_blocks_span_sessions_not_rows():
    sessions = pd.bdate_range("2025-01-01", periods=500)
    assert fe.block_rows(sessions[::1], sessions, 20) == 40
    assert fe.block_rows(sessions[::5], sessions, 20) == 8
    assert fe.block_rows(sessions[::100], sessions, 20) == 1
    assert fe.block_rows(sessions[:1], sessions, 20) == 1


def test_log_har_year_uses_a_year_of_history():
    c = _closes(600)
    f = fe.log_har_year(c, 20)
    assert f.iloc[:250].isna().all().all() and f.iloc[400:].notna().all().all()


def test_har_last_only_matches_the_full_run():
    rng = np.random.default_rng(3)
    c = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (120, 3)).cumsum(axis=0)),
                     index=pd.bdate_range("2025-01-01", periods=120), columns=list("ABC"))
    full, last = fe.har(c, 5, corrected=True), fe.har(c, 5, corrected=True, last_only=True)
    pd.testing.assert_series_equal(last.iloc[-1], full.iloc[-1])
    assert last.iloc[:-1].isna().all().all()
