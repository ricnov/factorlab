"""Promotion ledger: the evidence path, the budget, the append-only record, error rates under a null with no edge."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from factorlab.research import promotion as pm
from factorlab.research.anytime import betting_log_wealth
from factorlab.research.promotion import (
    DEFAULT_BETS,
    PromotionLedger,
    decay_detector,
    _weighted_e_bh,
    grid_log_evidence,
    plan_budget,
    promotion_odds,
    promotion_scale,
    promotion_scores,
    years_to_promotion,
)

LAM = np.asarray(DEFAULT_BETS)


def _null_scores(rng, shape):
    """Scores with no edge: symmetric around zero, fat-tailed before the cut."""
    return np.clip(rng.standard_t(4, size=shape) / 4.0, -1.0, 1.0)


def _evidence_matrix(scores):
    """Log evidence of every row of ``scores`` at every date, by the formula of the paper."""
    paths = np.cumsum(np.log1p(LAM[:, None, None] * scores[None]), axis=2)
    top = paths.max(axis=0)
    return top + np.log(np.mean(np.exp(paths - top), axis=0))


def _days(n, start="2021-01-04"):
    return pd.bdate_range(start, periods=n)


# --------------------------------------------------------------------------- score and evidence


def test_scale_is_the_larger_of_the_floor_and_the_quantile():
    rng = np.random.default_rng(0)
    quiet = 0.0005 * rng.standard_normal(2000)
    assert promotion_scale(quiet) == 0.005
    wild = 0.02 * rng.standard_normal(2000)
    assert promotion_scale(wild) == pytest.approx(np.quantile(np.abs(wild), 0.995))
    assert promotion_scale(wild, quantile=0.9, floor=0.001) == pytest.approx(np.quantile(np.abs(wild), 0.9))
    assert promotion_scale([]) == 0.005
    with pytest.raises(ValueError):
        promotion_scale(wild, floor=0.0)


def test_scores_are_cut_at_one_and_drop_missing_values():
    r = pd.Series([0.01, -0.05, np.nan, 0.002, np.inf], index=_days(5))
    y = promotion_scores(r, 0.02)
    assert y.tolist() == pytest.approx([0.5, -1.0, 0.1])
    assert list(y.index) == [r.index[0], r.index[1], r.index[3]]
    with pytest.raises(ValueError):
        promotion_scores(r, 0.0)


def test_evidence_is_the_average_capital_of_the_constant_bets():
    rng = np.random.default_rng(1)
    y = _null_scores(rng, 400) + 0.03
    y = np.clip(y, -1.0, 1.0)
    ours = grid_log_evidence(y).to_numpy()
    direct = np.log(np.mean(np.cumprod(1.0 + LAM[:, None] * y[None, :], axis=1), axis=0))
    assert np.allclose(ours, direct, atol=1e-12)
    # the same thing through the betting functions already in the library (a bet of lambda is 2 lambda on [0, 1])
    parts = np.vstack([betting_log_wealth(y, 0.0, np.full(400, 2.0 * k), lower=-1.0, upper=1.0).to_numpy() for k in LAM])
    assert np.allclose(ours, np.log(np.mean(np.exp(parts), axis=0)), atol=1e-12)
    # never more than ln(5) below the best component, never above it
    best = parts.max(axis=0)
    assert np.all(ours <= best + 1e-12) and np.all(ours >= best - math.log(len(LAM)) - 1e-12)


def test_weights_on_the_grid_and_their_checks():
    rng = np.random.default_rng(2)
    y = np.clip(0.05 + _null_scores(rng, 300), -1.0, 1.0)
    one = grid_log_evidence(y, bets=[0.1]).to_numpy()
    assert np.allclose(one, np.cumsum(np.log1p(0.1 * y)), atol=1e-12)
    tilted = grid_log_evidence(y, weights=[0.0, 0.0, 1.0, 0.0, 0.0]).to_numpy()
    assert np.allclose(tilted, one, atol=1e-12)
    with pytest.raises(ValueError):
        grid_log_evidence(y, bets=[0.1, 1.0])
    with pytest.raises(ValueError):
        grid_log_evidence(y, weights=[1.0, 1.0])
    with pytest.raises(ValueError):
        grid_log_evidence(np.r_[y, 1.5])                      # scores outside [-1, 1] are refused, not cut silently
    assert grid_log_evidence([]).empty


def test_growth_bound_of_the_paper_holds():
    """Equation 7 of the paper: log(1 + lambda y) >= lambda y - lambda^2 y^2 / (2 (1 - lambda)) for |y| <= 1."""
    y = np.linspace(-1.0, 1.0, 2001)
    for k in (*DEFAULT_BETS, 0.6, 0.9):
        assert np.all(np.log1p(k * y) >= k * y - k ** 2 * y ** 2 / (2.0 * (1.0 - k)) - 1e-12)


def test_evidence_rarely_reaches_a_level_when_there_is_no_edge():
    """Ville's inequality: without an edge the evidence ever reaches 1/u on at most a share u of the paths."""
    rng = np.random.default_rng(3)
    log_e = _evidence_matrix(_null_scores(rng, (4000, 1200)))
    highest = log_e.max(axis=1)
    for u in (0.2, 0.05):
        share = float((highest >= math.log(1.0 / u)).mean())
        assert share <= u
        assert share >= u / 20.0                               # and the bound is not empty: such paths exist
    # the fixed-sample habit on the same paths: a one-sided 5% t-test read every day
    y = _null_scores(np.random.default_rng(3), (4000, 1200))
    n = np.arange(1, 1201)
    mean = np.cumsum(y, axis=1) / n
    sd = np.sqrt(np.maximum(np.cumsum(y ** 2, axis=1) / n - mean ** 2, 1e-12))
    t = (mean / sd * np.sqrt(n))[:, 60:]
    assert float((t.max(axis=1) > 1.645).mean()) > 0.25


def test_adaptive_births_with_a_budget_keep_false_promotions_below_alpha():
    """Births that react to the data (the stream that looks best so far is registered) do not break the bound."""
    alpha, promoted, listed, naive, births = 0.05, 0, 0, 0, 0
    programs = 300
    for seed in range(programs):
        rng = np.random.default_rng(1000 + seed)
        streams = _null_scores(rng, (8, 500))
        ledger = PromotionLedger(alpha=alpha)
        days = _days(500)
        any_naive = False
        born = []
        for t in range(40, 500, 20):
            trail = streams[:, t - 40:t].sum(axis=1)
            trail[born] = -np.inf
            j = int(np.argmax(trail))
            if trail[j] < 2.5:
                continue
            born.append(j)
            ledger.register(f"s{j}", {"stream": j}, birth=days[t - 1], fraction_of_remaining=0.25, scale=1.0)
            ledger.record(f"s{j}", pd.Series(streams[j, t:], index=days[t:]))
            y = streams[j, t:]
            m = np.arange(1, y.size + 1)
            mean = np.cumsum(y) / m
            sd = np.sqrt(np.maximum(np.cumsum(y ** 2) / m - mean ** 2, 1e-12))
            any_naive = any_naive or bool(((mean / sd * np.sqrt(m))[30:] > 1.645).any())
        births += len(ledger)
        assert ledger.spent <= 1.0 + 1e-12
        promoted += bool(ledger.promoted())
        listed += bool(ledger.shortlist().any())               # no stream has an edge: any entry is a false one
        naive += any_naive
    assert births / programs > 3.0                              # the programs did register candidates
    assert promoted / programs <= alpha
    assert listed / programs <= alpha                           # the shortlist weighs by share, so births may react too
    assert naive / programs > 0.5                               # the same births read with a daily t-test


# --------------------------------------------------------------------------- the ledger


def _ledger_with_one(alpha=0.05, share=0.25, mean=0.0015, n=900, seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    days = _days(300 + n)
    past, live = days[:300], days[300:]
    backtest = pd.Series(0.001 + 0.01 * rng.standard_normal(300), index=past)
    ledger = PromotionLedger(alpha=alpha, **kwargs)
    ledger.register("momentum_v1", {"signal": "mom_12_1", "top": 20}, birth=past[-1], share=share, pre_birth_returns=backtest)
    returns = pd.Series(mean + 0.01 * rng.standard_normal(n), index=live)
    return ledger, returns, backtest


def test_register_freezes_scale_share_and_boundary():
    ledger, returns, backtest = _ledger_with_one()
    c = ledger.candidate("momentum_v1")
    assert c["scale"] == pytest.approx(promotion_scale(backtest))
    assert c["share"] == 0.25 and c["boundary"] == pytest.approx(1.0 / (0.05 * 0.25))
    assert ledger.spent == 0.25 and ledger.remaining == 0.75 and len(ledger) == 1 and "momentum_v1" in ledger
    status = ledger.status()
    assert status.loc["momentum_v1", "state"] == "testing" and status.loc["momentum_v1", "evidence"] == 1.0


def test_budget_is_never_exceeded_and_never_refunded():
    ledger = PromotionLedger(alpha=0.05)
    day = pd.Timestamp("2024-01-02")
    ledger.register("a", {"k": 1}, birth=day, share=0.5, scale=0.02)
    ledger.register("b", {"k": 2}, birth=day, fraction_of_remaining=0.5, scale=0.02)
    assert ledger.candidate("b")["share"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="exceeds what is left"):
        ledger.register("c", {"k": 3}, birth=day, share=0.3, scale=0.02)
    ledger.abandon("a", day + pd.Timedelta(days=30))
    assert ledger.spent == pytest.approx(0.75)                  # abandoning refunds nothing
    with pytest.raises(ValueError, match="exceeds what is left"):
        ledger.register("c", {"k": 3}, birth=day, share=0.3, scale=0.02)
    with pytest.raises(ValueError, match="already in the ledger"):
        ledger.register("a", {"k": 1}, birth=day, share=0.1, scale=0.02)     # an abandoned name is not reused
    ledger.register("a_restart", {"k": 1}, birth=day + pd.Timedelta(days=31), share=0.25, scale=0.02)
    assert ledger.remaining == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        ledger.register("d", {"k": 4}, birth=day, fraction_of_remaining=0.5, scale=0.02)    # nothing is left
    births = ledger.events().query("event == 'birth'").set_index("candidate")
    assert births.loc["a_restart", "same_definition_as"] == ["a"]
    with pytest.raises(ValueError, match="abandoned"):
        ledger.record("a", 0.01, date=day + pd.Timedelta(days=40))


def test_register_argument_checks():
    ledger = PromotionLedger()
    day = pd.Timestamp("2024-01-02")
    with pytest.raises(ValueError, match="exactly one of `share`"):
        ledger.register("a", {}, birth=day, scale=0.02)
    with pytest.raises(ValueError, match="exactly one of `share`"):
        ledger.register("a", {}, birth=day, share=0.1, fraction_of_remaining=0.5, scale=0.02)
    with pytest.raises(ValueError, match="exactly one of `scale`"):
        ledger.register("a", {}, birth=day, share=0.1)
    late = pd.Series(0.01, index=pd.bdate_range("2023-12-01", "2024-01-10"))
    with pytest.raises(ValueError, match="after the birth"):
        ledger.register("a", {}, birth=day, share=0.1, pre_birth_returns=late)     # the scale may not see the test
    with pytest.raises(ValueError):
        PromotionLedger(alpha=1.0)
    with pytest.raises(ValueError):
        PromotionLedger(bets=[0.5, 1.2])
    assert len(ledger) == 0 and ledger.spent == 0.0


def test_only_returns_after_birth_count_and_the_record_is_append_only():
    ledger, returns, backtest = _ledger_with_one()
    with pytest.raises(ValueError, match="not after the birth"):
        ledger.record("momentum_v1", backtest.iloc[-5:])
    with pytest.raises(ValueError, match="not after the birth"):
        ledger.record("momentum_v1", pd.concat([backtest.iloc[-1:], returns.iloc[:5]]))
    assert ledger.candidate("momentum_v1")["dates"] == []       # a refused call records nothing
    ledger.record("momentum_v1", returns.iloc[:100])
    before = ledger.candidate("momentum_v1")
    ledger.record("momentum_v1", returns.iloc[:100])            # the same history again changes nothing
    assert ledger.candidate("momentum_v1") == before
    changed = returns.iloc[:100].copy()
    changed.iloc[40] += 0.001
    with pytest.raises(ValueError, match="append-only"):
        ledger.record("momentum_v1", changed)
    ledger.record("momentum_v1", returns.iloc[100:140].drop(returns.index[120]))
    with pytest.raises(ValueError, match="before the last date"):
        ledger.record("momentum_v1", returns.iloc[[120]])       # a date skipped earlier cannot be filled in later
    assert len(ledger.candidate("momentum_v1")["dates"]) == 139
    with pytest.raises(ValueError, match="same date twice"):
        ledger.record("momentum_v1", pd.Series([0.01, 0.02], index=[returns.index[200]] * 2))
    with pytest.raises(KeyError):
        ledger.record("unknown", 0.01, date=returns.index[0])


def test_recording_day_by_day_equals_recording_at_once_and_the_formula():
    whole, returns, _ = _ledger_with_one(seed=5)
    daily, _, _ = _ledger_with_one(seed=5)
    whole.record("momentum_v1", returns)
    for date, value in returns.iloc[:400].items():
        daily.record("momentum_v1", value, date=date)
    daily.record("momentum_v1", returns.iloc[400:650])
    daily.record_all(returns.index[650], {"momentum_v1": returns.iloc[650], "not_registered": 0.01})
    daily.record("momentum_v1", returns.iloc[651:])
    a, b = whole.candidate("momentum_v1"), daily.candidate("momentum_v1")
    assert a["chain"] == b["chain"] and a["dates"] == b["dates"]
    assert a["log_evidence"] == pytest.approx(b["log_evidence"], abs=1e-10)
    assert a["promoted_on"] == b["promoted_on"]
    path = whole.evidence("momentum_v1")
    assert path.iloc[-1] == pytest.approx(a["log_evidence"], abs=1e-10)
    assert a["max_log_evidence"] == pytest.approx(max(0.0, float(path.max())), abs=1e-10)
    direct = grid_log_evidence(promotion_scores(returns, a["scale"]))
    assert np.allclose(path.to_numpy(), direct.to_numpy(), atol=1e-12)


def test_promotion_happens_on_the_first_crossing_and_is_kept():
    ledger, returns, _ = _ledger_with_one(mean=0.002, n=1500, seed=7)
    ledger.record("momentum_v1", returns)
    c = ledger.candidate("momentum_v1")
    path = ledger.evidence("momentum_v1")
    crossed = path[path >= math.log(c["boundary"]) - 1e-12]
    assert not crossed.empty and pd.Timestamp(c["promoted_on"]) == crossed.index[0]
    status = ledger.status().loc["momentum_v1"]
    assert status["state"] == "promoted" and status["promoted_on"] == crossed.index[0]
    assert status["progress"] == pytest.approx(path.iloc[-1] / math.log(c["boundary"]))
    assert ledger.promoted() == ["momentum_v1"]
    events = ledger.events()
    row = events[events["event"] == "promoted"].iloc[0]
    assert row["evidence"] >= c["boundary"] and row["observations"] == int(path.index.get_loc(crossed.index[0])) + 1
    # a promotion is not taken back by a later loss: evidence can fall, the state stays
    ledger.record("momentum_v1", pd.Series(-0.02, index=pd.bdate_range(returns.index[-1] + pd.Timedelta(days=1), periods=200)))
    after = ledger.status().loc["momentum_v1"]
    assert after["state"] == "promoted" and after["promoted_on"] == crossed.index[0] and after["evidence"] < status["evidence"]


def test_no_edge_is_not_promoted_and_status_reports_the_cut():
    ledger, _, _ = _ledger_with_one(share=1.0)
    days = pd.bdate_range("2022-03-01", periods=600)
    rng = np.random.default_rng(11)
    r = pd.Series(0.01 * rng.standard_normal(600), index=days)
    scale = ledger.candidate("momentum_v1")["scale"]
    r.iloc[100] = -5.0 * scale                                   # a loss five times the scale counts as one scale
    r.iloc[200] = 2.0 * scale
    ledger.record("momentum_v1", r)
    status = ledger.status().loc["momentum_v1"]
    assert status["state"] == "testing" and pd.isna(status["promoted_on"])
    assert status["observations"] == 600 and status["clipped_share"] >= 2 / 600
    cut = promotion_scores(r, scale) * scale
    assert status["clipped_return"] == pytest.approx(float((r - cut).sum()))
    assert status["clipped_return"] < 0.0
    assert status["mean_return"] == pytest.approx(float(r.mean()))
    assert status["sharpe"] == pytest.approx(float(r.mean() / r.std() * np.sqrt(252)))
    assert status["years_left"] > 0.0


def test_definition_hash_ignores_key_order_and_sees_every_change():
    ledger = PromotionLedger()
    day = pd.Timestamp("2024-01-02")
    a = ledger.register("a", {"signal": "mom", "top": 20, "costs": {"bps": 5.0, "min": 1.0}}, birth=day, share=0.1, scale=0.02)
    b = ledger.register("b", {"costs": {"min": 1.0, "bps": 5.0}, "top": 20, "signal": "mom"}, birth=day, share=0.1, scale=0.02)
    c = ledger.register("c", {"signal": "mom", "top": 21, "costs": {"bps": 5.0, "min": 1.0}}, birth=day, share=0.1, scale=0.02)
    assert a["fingerprint"] == b["fingerprint"] != c["fingerprint"]
    assert len(a["fingerprint"]) == 64


def test_file_round_trip_and_refusal_of_an_edited_file(tmp_path):
    path = tmp_path / "ledger" / "promotion.json"
    ledger, returns, _ = _ledger_with_one(path=path, seed=3)
    ledger.record("momentum_v1", returns.iloc[:300])
    assert path.exists()
    again = PromotionLedger(alpha=0.05, path=path)
    pd.testing.assert_frame_equal(again.status(), ledger.status())
    again.record("momentum_v1", returns.iloc[300:])
    ledger.record("momentum_v1", returns.iloc[300:])
    assert again.candidate("momentum_v1") == ledger.candidate("momentum_v1")
    assert PromotionLedger(alpha=0.05, path=path).candidate("momentum_v1") == ledger.candidate("momentum_v1")
    with pytest.raises(ValueError, match="fixed for the life of a ledger"):
        PromotionLedger(alpha=0.10, path=path)
    with pytest.raises(ValueError, match="fixed for the life of a ledger"):
        PromotionLedger(alpha=0.05, path=path, bets=[0.1, 0.2])
    raw = json.loads(path.read_text())
    raw["candidates"]["momentum_v1"]["returns"][10] += 0.01      # a better day written into the past
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="do not match their hash"):
        PromotionLedger(alpha=0.05, path=path)


def test_shortlist_uses_every_candidate_ever_registered_with_its_share():
    ledger = PromotionLedger(alpha=0.05)
    days = _days(400)
    rng = np.random.default_rng(4)
    for k, mean in enumerate([0.004, 0.004, 0.0, 0.0, 0.0, 0.0]):
        ledger.register(f"c{k}", {"k": k}, birth=days[0], share=1 / 12, scale=0.03)
        ledger.record(f"c{k}", pd.Series(mean + 0.01 * rng.standard_normal(399), index=days[1:]))
    ledger.abandon("c5", days[-1])
    status = ledger.status()
    picked = ledger.shortlist()
    assert list(picked.index) == list(status.index) and len(picked) == 6
    assert picked.equals(_weighted_e_bh(status["evidence"].to_dict(), status["share"].to_dict(), 0.05))
    assert picked[["c0", "c1"]].all() and not picked[["c2", "c3", "c4", "c5"]].any()
    # a promotion is the case k = 1 of the list, so what is promoted and still stands is listed
    assert set(ledger.promoted()) <= set(picked.index[picked])


def test_shortlist_weighs_by_share_and_adds_to_the_promotions():
    # 1 / alpha = 20. Shares 1/2, 1/4, 1/8: only b is past its own boundary (90 >= 80; a needs 40, c needs 160)
    shares = {"a": 0.5, "b": 0.25, "c": 0.125}
    evidence = {"a": 30.0, "b": 90.0, "c": 100.0}
    # share * evidence = 15, 22.5, 12.5 against 20 / k: 22.5 >= 20, 15 >= 10, 12.5 >= 6.67
    assert _weighted_e_bh(evidence, shares, 0.05).to_dict() == {"a": True, "b": True, "c": True}
    # two strong candidates are listed together though neither is past its own boundary: 15 >= 20 / 2 and 12.5 >= 20 / 2
    assert _weighted_e_bh({"a": 30.0, "b": 1.0, "c": 100.0}, shares, 0.05).to_dict() == {"a": True, "b": False, "c": True}
    # one of them alone is not: 15 < 20
    assert not _weighted_e_bh({"a": 30.0, "b": 1.0, "c": 1.0}, shares, 0.05).any()
    # the same evidence with equal weights over the three would list on a lower bar than the shares allow
    assert _weighted_e_bh({"a": 1.0, "b": 1.0, "c": 70.0}, {k: 1 / 3 for k in shares}, 0.05).to_dict()["c"]
    assert not _weighted_e_bh({"a": 1.0, "b": 1.0, "c": 70.0}, shares, 0.05).any()
    with pytest.raises(ValueError, match="at most one"):
        _weighted_e_bh(evidence, {"a": 0.6, "b": 0.3, "c": 0.2}, 0.05)
    with pytest.raises(ValueError, match="weight"):
        _weighted_e_bh(evidence, {"a": 0.5, "b": 0.25}, 0.05)


# --------------------------------------------------------------------------- e-BH


def _equal(e):
    return {k: 1.0 / len(e) for k in e}


def test_e_bh_matches_its_definition():
    e = {"a": 100.0, "b": 45.0, "c": 3.0, "d": 0.5}
    # K = 4, 1/alpha = 20: k=1 -> 25 ok; k=2 -> 22.5 ok; k=3 -> 2.25 no; k=4 -> 0.5 no
    assert _weighted_e_bh(e, _equal(e), 0.05).to_dict() == {"a": True, "b": True, "c": False, "d": False}
    e = {"a": 70.0, "b": 1.0, "c": 1.0, "d": 1.0}
    assert not _weighted_e_bh(e, _equal(e), 0.05).any()                                           # 70 / 4 < 20
    assert _weighted_e_bh({"a": 20.0}, {"a": 1.0}, 0.05).all()                                    # one hypothesis: e >= 1/alpha
    # a larger e-value further down can pull in the ones above it (step-up)
    e = {"a": 30.0, "b": 30.0, "c": 30.0, "d": 1.0}
    assert _weighted_e_bh(e, _equal(e), 0.05).to_dict() == {"a": True, "b": True, "c": True, "d": False}
    assert _weighted_e_bh({}, {}, 0.05).empty
    with pytest.raises(ValueError):
        _weighted_e_bh({"a": -1.0}, {"a": 1.0}, 0.05)


def test_e_bh_controls_the_false_discovery_rate_under_dependence():
    rng = np.random.default_rng(8)
    alpha, fdp = 0.1, []
    weights = dict(enumerate(np.r_[np.full(10, 0.08), np.full(10, 0.02)]))     # unequal, summing to one
    for _ in range(400):
        common = rng.standard_normal(600)                                    # the nulls move together
        scores = np.clip((0.7 * common[None, :] + 0.7 * rng.standard_normal((20, 600))) / 3.0, -1.0, 1.0)
        scores[:5] = np.clip(scores[:5] + 0.12, -1.0, 1.0)                   # five with an edge
        e = np.exp(_evidence_matrix(scores)[:, -1])
        picked = _weighted_e_bh(dict(enumerate(e)), weights, alpha).to_numpy()
        fdp.append(picked[5:].sum() / max(1, picked.sum()))
    assert np.mean(fdp) <= alpha


# --------------------------------------------------------------------------- how long


def test_years_to_promotion_shape_and_bounds():
    assert years_to_promotion(0.0) == float("inf") and years_to_promotion(-1.0) == float("inf")
    years = [years_to_promotion(s, 0.25) for s in (0.5, 1.0, 1.5, 2.0, 3.0)]
    assert all(a > b for a, b in zip(years, years[1:]))
    assert years_to_promotion(1.0, 1.0) < years_to_promotion(1.0, 0.25) < years_to_promotion(1.0, 1 / 24)
    assert years_to_promotion(1.0, 0.25, alpha=0.01) > years_to_promotion(1.0, 0.25, alpha=0.05)
    # between the distance over the best growth rate and the same with the whole cost of the grid
    for sharpe in (0.5, 1.0, 2.0):
        growth, _ = pm._score_log_moments(sharpe / math.sqrt(252), 1.0, 3.0, LAM)
        distance = math.log(1.0 / (0.05 * 0.25))
        t = years_to_promotion(sharpe, 0.25) * 252
        assert distance / growth.max() - 1e-6 <= t <= (distance + math.log(5)) / growth.max() + 1e-6
    # for a small edge the best growth rate is near sharpe^2 / 2 a year, at any frequency
    growth, _ = pm._score_log_moments(0.5 / math.sqrt(252), 1.0, 3.0, np.linspace(0.005, 0.2, 400))
    assert growth.max() * 252 == pytest.approx(0.5 ** 2 / 2, rel=0.05)
    assert years_to_promotion(1.0, 0.25, ann_factor=52) == pytest.approx(years_to_promotion(1.0, 0.25), rel=0.2)
    with pytest.raises(ValueError):
        years_to_promotion(1.0, share=0.0)
    with pytest.raises(ValueError, match="goes with `returns`"):
        years_to_promotion(1.0, scale=0.03)


def test_years_to_promotion_from_a_sample_of_returns():
    rng = np.random.default_rng(0)
    normal = 0.01 * rng.standard_normal(200_000)
    assert years_to_promotion(1.5, 0.25, returns=normal, scale=0.03) == pytest.approx(years_to_promotion(1.5, 0.25), rel=0.03)
    # the sample's own mean does not matter, only its shape: it is moved to the Sharpe ratio asked for
    assert years_to_promotion(1.5, 0.25, returns=normal + 0.01, scale=0.03) == pytest.approx(
        years_to_promotion(1.5, 0.25, returns=normal, scale=0.03), rel=1e-9
    )
    # the test is about the cut score: gains beyond the scale are not credited, losses beyond it are not charged
    gains = np.r_[normal[:5000], np.full(50, 0.15)]
    losses = np.r_[normal[:5000], np.full(50, -0.15)]
    assert years_to_promotion(1.5, 0.25, returns=gains, scale=0.03) > years_to_promotion(1.5, 0.25, returns=losses, scale=0.03)
    assert years_to_promotion(1.5, 0.25, returns=normal[:5000]) == pytest.approx(
        years_to_promotion(1.5, 0.25, returns=normal[:5000], scale=promotion_scale(normal[:5000]))
    )
    with pytest.raises(ValueError, match="at least 30"):
        years_to_promotion(1.5, 0.25, returns=normal[:10])


@pytest.mark.parametrize("sharpe, horizon", [(1.5, 30), (2.0, 20)])
def test_years_to_promotion_against_simulation(sharpe, horizon):
    rng = np.random.default_rng(int(sharpe * 10))
    y = np.clip((sharpe / math.sqrt(252) + rng.standard_normal((200, 252 * horizon))) / 3.0, -1.0, 1.0)
    log_e = _evidence_matrix(y)
    hit = log_e >= math.log(1.0 / (0.05 * 0.25))
    assert hit.any(axis=1).all()
    first = (hit.argmax(axis=1) + 1) / 252.0
    assert years_to_promotion(sharpe, 0.25) == pytest.approx(first.mean(), rel=0.15)
    # the simulated odds are the same experiment
    odds = promotion_odds(sharpe, horizon, 0.25, n_paths=1000, random_state=1)
    assert odds["probability"] == 1.0 and odds["expected_years"] == years_to_promotion(sharpe, 0.25)
    assert odds["median"] == pytest.approx(np.median(first), rel=0.12)
    assert odds["q90"] == pytest.approx(np.quantile(first, 0.9), rel=0.15)
    assert odds["q10"] < odds["q25"] < odds["median"] < odds["q75"] < odds["q90"]


def test_promotion_odds_shape_and_fields():
    base = promotion_odds(1.0, 9, 1 / 12, n_paths=1500)
    assert list(base.index) == ["probability", "q10", "q25", "median", "q75", "q90", "expected_years", "paths"]
    assert base.equals(promotion_odds(1.0, 9, 1 / 12, n_paths=1500))                   # the same seed, the same answer
    assert 0.2 < base["probability"] < 0.5                    # a Sharpe ratio of one: about a third within nine years
    assert np.isfinite(base["q10"]) and np.isfinite(base["q25"]) and np.isnan(base["median"]) and np.isnan(base["q90"])
    assert base["q10"] < base["q25"] <= 9.0
    assert promotion_odds(1.0, 9, 1.0, n_paths=1500)["probability"] > base["probability"]
    assert promotion_odds(1.0, 20, 1 / 12, n_paths=1500)["probability"] > base["probability"]
    assert promotion_odds(2.0, 9, 1 / 12, n_paths=1500)["probability"] > 0.95
    none = promotion_odds(0.0, 9, 1 / 12, n_paths=1500)
    assert none["probability"] <= 0.05 / 12 * 3 and none["expected_years"] == float("inf")   # no edge: within the guarantee
    with pytest.raises(ValueError):
        promotion_odds(1.0, 0.0)
    with pytest.raises(ValueError):
        promotion_odds(1.0, 5.0, n_paths=0)


def test_promotion_odds_from_a_sample_of_returns():
    rng = np.random.default_rng(3)
    normal = 0.01 * rng.standard_normal(4000)
    from_sample = promotion_odds(1.5, 6, 0.25, returns=normal, scale=0.03, n_paths=1500)
    assert from_sample["probability"] == pytest.approx(promotion_odds(1.5, 6, 0.25, n_paths=1500)["probability"], abs=0.06)
    gains = np.r_[normal, np.full(40, 0.15)]
    losses = np.r_[normal, np.full(40, -0.15)]
    kw = dict(scale=0.03, n_paths=1500, block=1)
    assert promotion_odds(1.5, 6, 0.25, returns=gains, **kw)["probability"] < promotion_odds(1.5, 6, 0.25, returns=losses, **kw)["probability"]
    # blocks keep the order inside a block: with a block as long as the sample every path is a rotation of it
    whole = promotion_odds(1.5, 4000 / 252, 0.25, returns=normal, scale=0.03, n_paths=50, block=4000)
    assert 0.0 <= whole["probability"] <= 1.0
    with pytest.raises(ValueError, match="at least 30"):
        promotion_odds(1.5, 6, returns=normal[:5])


def test_plan_budget_funds_the_most_candidates_and_spends_the_budget():
    expected = {"a": 2.0, "b": 1.5, "c": 1.0, "d": 0.5, "e": 0.0, "f": float("nan")}
    plan = plan_budget(expected, horizon_years=12, reserve=0.2)
    assert list(plan.index) == list(expected)
    assert plan["funded"].to_dict() == {"a": True, "b": True, "c": True, "d": False, "e": False, "f": False}
    assert plan["share"].sum() == pytest.approx(0.8)
    assert (plan.loc[plan["funded"], "share"] >= plan.loc[plan["funded"], "min_share"] - 1e-12).all()
    assert (plan.loc[plan["funded"], "years"] <= 12 + 1e-6).all()
    assert (plan.loc[~plan["funded"], "share"] == 0).all() and np.isinf(plan.loc[~plan["funded"], "years"]).all()
    assert plan.loc["d", "min_share"] > 1.0 and np.isinf(plan.loc["e", "min_share"])
    assert plan.loc["a", "boundary"] == pytest.approx(1.0 / (0.05 * plan.loc["a", "share"]))
    # the slower the evidence grows, the larger the share (above the minimum, shares go with 1 / growth)
    assert plan.loc["a", "share"] < plan.loc["b", "share"] < plan.loc["c", "share"]
    # a short horizon funds fewer; the minimum share of a candidate is the share at which it just makes the horizon
    short = plan_budget(expected, horizon_years=5)
    assert short["funded"].sum() == 2 and short["share"].sum() == pytest.approx(1.0)
    assert years_to_promotion(1.5, float(short.loc["b", "min_share"])) == pytest.approx(5.0, rel=1e-6)
    none = plan_budget({"x": 0.3}, horizon_years=3)
    assert not none["funded"].any() and none["share"].sum() == 0.0


def test_plan_budget_split_minimises_the_total_expected_time():
    expected = {"a": 2.5, "b": 1.8, "c": 1.2}
    plan = plan_budget(expected, horizon_years=20)
    total = plan["years"].sum()
    rng = np.random.default_rng(0)
    for _ in range(200):                                                    # no other split of the budget does better
        w = rng.dirichlet(np.ones(3))
        if (w < plan["min_share"].to_numpy()).any():
            continue
        other = sum(years_to_promotion(s, p) for s, p in zip(expected.values(), w))
        assert other >= total * (1.0 - 0.01)


# --------------------------------------------------------------------------- decay


def test_detector_recursions_and_order():
    rng = np.random.default_rng(6)
    y = np.clip(0.04 + rng.standard_normal(500) / 3.0, -1.0, 1.0)
    m0 = 0.02
    sr = decay_detector(y, m0, kind="sr")
    cu = decay_detector(y, m0, kind="cusum")
    a = np.zeros(len(LAM))
    b = np.zeros(len(LAM))
    for i, v in enumerate(y):
        factor = 1.0 - LAM * (v - m0)
        assert (factor >= 0.0).all()
        a = factor * (a + 1.0)
        b = factor * np.maximum(b, 1.0)
        assert sr["detector"].iloc[i] == pytest.approx(a.mean(), rel=1e-12)
        assert cu["detector"].iloc[i] == pytest.approx(b.mean(), rel=1e-12)
    assert (sr["detector"] >= cu["detector"] - 1e-12).all()
    assert list(sr.columns) == ["score", "detector", "alarm"]
    with pytest.raises(ValueError):
        decay_detector(y, m0, kind="other")
    with pytest.raises(ValueError):
        decay_detector(np.r_[y, 1.2], m0)
    with pytest.raises(ValueError):
        decay_detector(y, -0.99, bets=[0.6])                    # a bet that could go below zero on a score of one


def test_detector_false_alarms_are_no_more_frequent_than_stated():
    """On a record that is only just healthy the average time to an alarm is at least 1 / alpha observations."""
    alpha = 1.0 / 200.0
    edge = 0.05
    healthy = float(np.clip(edge + np.random.default_rng(1).standard_normal(400_000) / 3.0, -1.0, 1.0).mean())
    runs = {"sr": [], "cusum": []}
    for seed in range(200):
        y = np.clip(edge + np.random.default_rng(10_000 + seed).standard_normal(3000) / 3.0, -1.0, 1.0)
        for kind in runs:
            alarm = decay_detector(y, healthy, alpha=alpha, kind=kind)["alarm"].to_numpy()
            runs[kind].append(int(alarm.argmax()) + 1 if alarm.any() else 3000)
    assert np.mean(runs["sr"]) >= 0.95 / alpha                   # 215 in this sample against a bound of 200
    assert np.mean(runs["cusum"]) >= np.mean(runs["sr"])
    assert all(c >= s for c, s in zip(runs["cusum"], runs["sr"]))


def test_detector_finds_a_lost_edge_and_the_alarm_stays_on():
    delays = {"sr": [], "cusum": []}
    for seed in range(100):
        rng = np.random.default_rng(20_000 + seed)
        y = np.clip(np.r_[0.10 + rng.standard_normal(500) / 3.0, -0.10 + rng.standard_normal(2500) / 3.0], -1.0, 1.0)
        for kind in delays:
            alarm = decay_detector(y, 0.05, kind=kind)["alarm"].to_numpy()
            assert alarm.any() and alarm[int(alarm.argmax()):].all()
            delays[kind].append(int(alarm.argmax()) - 500)
    assert min(delays["sr"]) >= 0 and np.median(delays["sr"]) < 150
    assert np.median(delays["sr"]) <= np.median(delays["cusum"]) < 400


def test_ledger_alarm_after_promotion_and_restart():
    rng = np.random.default_rng(12)
    days = _days(2600)
    ledger = PromotionLedger(alpha=0.05)
    ledger.register("rule", {"k": 1}, birth=days[0], share=1.0, scale=0.03, healthy_mean=0.0015, decay_alpha=1 / 1260, decay_kind="cusum")
    good = pd.Series(0.004 + 0.01 * rng.standard_normal(600), index=days[1:601])
    bad = pd.Series(-0.003 + 0.01 * rng.standard_normal(1999), index=days[601:])
    ledger.record("rule", good)
    c = ledger.candidate("rule")
    assert c["promoted_on"] is not None and c["alarm_on"] is None
    assert c["healthy_score"] == pytest.approx(0.0015 / 0.03)
    promoted_at = good.index.get_loc(pd.Timestamp(c["promoted_on"]))
    ledger.record("rule", bad)
    c = ledger.candidate("rule")
    assert c["alarm_on"] is not None and ledger.status().loc["rule", "state"] == "alarm"
    # the detector of the ledger is `decay_detector` run on the scores after the promotion
    after = promotion_scores(pd.concat([good, bad]).iloc[promoted_at + 1:], 0.03)
    own = decay_detector(after, 0.0015 / 0.03, alpha=1 / 1260, kind="cusum")
    assert pd.Timestamp(c["alarm_on"]) == own.index[int(own["alarm"].to_numpy().argmax())]
    assert pd.Timestamp(c["alarm_on"]) > bad.index[0]
    ledger.restart_monitor("rule", bad.index[-1], healthy_mean=0.001, note="looked into")
    c = ledger.candidate("rule")
    assert c["alarm_on"] is None and c["detector"] == [0.0] * 5 and c["healthy_score"] == pytest.approx(0.001 / 0.03)
    assert ledger.status().loc["rule", "state"] == "promoted"
    assert list(ledger.events()["event"]) == ["birth", "promoted", "alarm", "monitor restarted"]
    plain = PromotionLedger()
    plain.register("x", {}, birth=days[0], share=0.5, scale=0.03)
    with pytest.raises(ValueError, match="no decay monitor"):
        plain.restart_monitor("x", days[5])
    with pytest.raises(ValueError):
        plain.register("y", {}, birth=days[0], share=0.1, scale=0.03, healthy_mean=0.001, decay_kind="other")


def test_exports():
    import factorlab.research as research

    for name in pm.__all__:
        assert getattr(research, name) is getattr(pm, name)
