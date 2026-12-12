"""Tests for selection-bias controls: effective trials, Deflated Sharpe, Sharpe difference test, TrialRegistry."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.portfolio.cost_models import FixedCommissionModel, SpreadCostModel
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.research import (
    TrialRegistry,
    deflated_sharpe_table,
    describe_backtest,
    effective_n_trials,
    expected_max_sharpe,
    sharpe_difference_test,
)
from factorlab.research.overfitting import _describe_obj, _expected_max_iid, _independent_equivalent
from factorlab.strategy.strategy import Strategy

IDX = pd.bdate_range("2020-01-01", periods=750)


def _noise(m=30, seed=0, t=750):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0, 0.01, (t, m)), index=IDX[:t], columns=[f"n{i}" for i in range(m)])


def _blocks(n_blocks=3, per_block=5, rho=0.8, seed=1):
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 0.01, (750, n_blocks))
    lab = np.repeat(np.arange(n_blocks), per_block)
    x = np.sqrt(rho) * common[:, lab] + np.sqrt(1.0 - rho) * rng.normal(0.0, 0.01, (750, n_blocks * per_block))
    return pd.DataFrame(x, index=IDX, columns=[f"b{b}_{i}" for b in range(n_blocks) for i in range(per_block)]), lab


# ------------------------------------------------------------------------------------------------------
def test_expected_max_sharpe_matches_simulation_and_edge_cases():
    rng = np.random.default_rng(0)
    simulated = rng.normal(0.0, 1.0, (20_000, 100)).max(axis=1).mean()
    assert expected_max_sharpe(100, 1.0) == pytest.approx(simulated, abs=0.05)
    assert expected_max_sharpe(100, 0.5) == pytest.approx(0.5 * expected_max_sharpe(100, 1.0))
    assert expected_max_sharpe(1, 1.0) == 0.0 and expected_max_sharpe(0.5, 1.0) == 0.0 and expected_max_sharpe(50, 0.0) == 0.0
    vals = [expected_max_sharpe(n, 1.0) for n in (1.5, 2, 5, 20, 200)]
    assert all(b > a >= 0.0 for a, b in zip(vals, vals[1:]))


def test_exact_expected_maximum_of_independent_trials_and_its_inverse():
    assert _expected_max_iid(1) == 0.0
    assert _expected_max_iid(2) == pytest.approx(1.0 / np.sqrt(np.pi), abs=1e-6)  # known closed forms
    assert _expected_max_iid(3) == pytest.approx(1.5 / np.sqrt(np.pi), abs=1e-6)
    for n in (2.0, 7.5, 40.0, 900.0):
        assert _independent_equivalent(_expected_max_iid(n), 1000) == pytest.approx(n, rel=1e-6)
    assert _independent_equivalent(0.0, 50) == 1.0 and _independent_equivalent(99.0, 50) == 50.0


def test_effective_trials_for_independent_identical_and_clustered_sets():
    indep = effective_n_trials(_noise(12))
    assert indep["method"] == "mc" and indep["n_effective"] == pytest.approx(12.0, abs=0.5)

    rng = np.random.default_rng(2)
    base = rng.normal(0.0, 0.01, (750, 1))
    near_copies = pd.DataFrame(base + 1e-5 * rng.normal(0.0, 1.0, (750, 8)), index=IDX)
    assert effective_n_trials(near_copies)["n_effective"] == pytest.approx(1.0, abs=0.05)
    exact_copies = pd.DataFrame(np.repeat(base, 5, axis=1), index=IDX)
    for method in ("mc", "onc"):
        assert effective_n_trials(exact_copies, method=method)["n_effective"] == pytest.approx(1.0, abs=1e-6)

    blocks, _ = _blocks()  # 3 ideas x 5 variants, correlation 0.8 inside an idea
    eff = effective_n_trials(blocks)
    # More than the 3 ideas, because the best variant inside each idea is itself selected; far fewer than 15
    assert 4.0 < eff["n_effective"] < 10.0 and eff["clusters"] is None and eff["expected_max_sharpe"] > 0.0
    onc = effective_n_trials(blocks, method="onc")
    assert onc["n_effective"] == 3.0 and onc["silhouette"] > 0.5 and np.isnan(onc["expected_max_sharpe"])
    found = sorted(sorted(blocks.columns.get_loc(c) for c in cols) for cols in onc["clusters"].values())
    assert found == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14]]
    assert effective_n_trials(blocks, method="avg_corr")["n_effective"] > 8.0
    assert effective_n_trials(blocks, method="raw")["n_effective"] == 15.0

    assert effective_n_trials(_noise(1))["n_effective"] == 1.0
    assert effective_n_trials(_noise(2), method="onc")["method"] == "avg_corr"  # clustering needs 3 trials
    with pytest.raises(ValueError):
        effective_n_trials(blocks, method="magic")
    with pytest.raises(ValueError):
        effective_n_trials(blocks, n_sims=10)


def test_onc_finds_more_clusters_than_its_kmeans_cap_and_warns_without_structure():
    pairs, _ = _blocks(n_blocks=30, per_block=2, rho=0.9)  # 30 clusters, K-means alone stops at 25
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eff = effective_n_trials(pairs, method="onc", n_init=2)
    assert eff["n_effective"] == 30.0 and eff["silhouette"] > 0.5
    with pytest.warns(RuntimeWarning, match="no clear cluster structure"):
        effective_n_trials(_noise(20), method="onc", n_init=2)


def test_effective_trials_handles_trials_with_different_dates():
    mat = _noise(6)
    mat.iloc[:300, 0] = np.nan
    mat.iloc[450:, 1] = np.nan
    mat.iloc[:740, 2] = np.nan  # almost no overlap with anything: treated as uncorrelated
    eff = effective_n_trials(mat)
    assert np.isfinite(eff["n_effective"]) and 5.0 <= eff["n_effective"] <= 6.0


def test_partial_overlap_weakens_the_dependence_between_trials():
    base = np.random.default_rng(3).normal(0.0, 0.01, 750)
    twins = pd.DataFrame({"a": base, "b": base}, index=IDX)
    assert effective_n_trials(twins)["n_effective"] == pytest.approx(1.0, abs=1e-6)
    twins.iloc[500:, 0] = np.nan  # "a" covers bars 0-499
    twins.iloc[:250, 1] = np.nan  # "b" covers bars 250-749: half of each sample is shared
    # Their Sharpe estimates are then correlated 0.5, and E[max of two] = sqrt((1 - 0.5) / pi)
    expected = _independent_equivalent(np.sqrt(0.5 / np.pi), 2)
    assert 1.2 < expected < 1.9
    assert effective_n_trials(twins)["n_effective"] == pytest.approx(expected, rel=0.03)


def _unskilled_panels(sizes, rho, market, t=500, n=400, seed=0):
    """n panels (T x M) of fat-tailed returns without skill: blocks of trials correlated `rho`, plus a common factor."""
    m = sum(sizes)
    corr, pos = np.zeros((m, m)), 0
    for s in sizes:
        corr[pos:pos + s, pos:pos + s] = rho if s > 1 else 0.0
        pos += s
    corr = market + (1.0 - market) * corr
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr + 1e-12 * np.eye(m))
    return 0.01 * np.random.default_rng(seed).standard_t(5, (n, t, m)) @ chol.T


@pytest.mark.parametrize(
    "sizes, rho, market",
    [
        ([1] * 20, 0.0, 0.0),  # independent trials
        ([1] * 20, 0.0, 0.6),  # every trial correlated with every other
        ([5, 5, 5], 0.8, 0.0),  # few ideas, several variants of each
        ([6, 6, 6, 1, 1, 1, 1, 1, 1], 0.7, 0.0),  # clusters next to unrelated trials
    ],
)
def test_simulated_benchmark_matches_the_realised_best_sharpe_of_unskilled_trials(sizes, rho, market):
    x = _unskilled_panels(sizes, rho, market)
    sr = x.mean(axis=1) / x.std(axis=1, ddof=1)  # per-period Sharpe of every trial in every panel
    # E[max]; subtracting the cross-sectional mean (expectation zero) only removes noise from the estimate
    realised = float((sr.max(axis=1) - sr.mean(axis=1)).mean())
    table = deflated_sharpe_table(pd.DataFrame(x[0]), ann_factor=1)
    assert table.attrs["method"] == "mc"
    assert table.attrs["expected_max_sharpe"] == pytest.approx(realised, rel=0.06)


def test_deflated_sharpe_penalises_the_best_of_many_unskilled_trials():
    table = deflated_sharpe_table(_noise(30), ann_factor=252)
    best = table["sharpe"].idxmax()
    assert table.loc[best, "psr"] > 0.75  # looks convincing on its own
    assert table.loc[best, "dsr"] < 0.7  # not once 30 tries are accounted for (about 0.5 is expected for pure luck)
    assert table.loc[best, "psr"] - table.loc[best, "dsr"] > 0.2
    assert (table["dsr"] <= table["psr"] + 1e-12).all()
    a = table.attrs
    assert a["n_trials"] == 30 and a["method"] == "mc" and a["n_effective"] == pytest.approx(30.0, abs=1.0)
    # Sampling dispersion of a Sharpe estimate whose true value is zero, and the expected maximum of 30 such draws
    assert a["sr_std"] == pytest.approx(np.sqrt(252 / 749))
    assert a["expected_max_sharpe"] == pytest.approx(_expected_max_iid(30) * a["sr_std"], rel=0.03)


def test_deflated_sharpe_keeps_a_genuinely_skilled_strategy():
    rng = np.random.default_rng(5)
    mat = _noise(10, seed=6)
    mat["skill"] = rng.normal(0.01 * 2.5 / np.sqrt(252), 0.01, 750)  # true Sharpe 2.5
    table = deflated_sharpe_table(mat, ann_factor=252)
    assert table.loc["skill", "dsr"] > 0.95
    assert table.drop(index="skill")["dsr"].max() < 0.9


def test_published_shortcuts_use_the_dispersion_of_sharpe_ratios_across_trials():
    blocks, _ = _blocks()
    raw = deflated_sharpe_table(blocks, ann_factor=252, method="raw")
    avg = deflated_sharpe_table(blocks, ann_factor=252, method="avg_corr")
    onc = deflated_sharpe_table(blocks, ann_factor=252, method="onc")
    for tab, n in ((raw, 15.0), (onc, 3.0)):
        assert tab.attrs["n_effective"] == n
        assert tab.attrs["expected_max_sharpe"] == pytest.approx(expected_max_sharpe(n, tab.attrs["sr_std"]))
    assert raw.attrs["sr_std"] == pytest.approx(raw["sharpe"].std(ddof=1)) == pytest.approx(avg.attrs["sr_std"])
    assert 3.0 < avg.attrs["n_effective"] < 15.0
    assert avg.attrs["expected_max_sharpe"] < raw.attrs["expected_max_sharpe"]
    pd.testing.assert_series_equal(onc["psr"], raw["psr"])
    assert (avg["dsr"] >= raw["dsr"] - 1e-12).all()


def test_single_trial_dsr_equals_psr():
    for method in ("mc", "onc", "avg_corr", "raw"):
        one = deflated_sharpe_table(_noise(1), ann_factor=252, method=method)
        assert one.attrs["expected_max_sharpe"] == 0.0
        assert one["dsr"].iloc[0] == pytest.approx(one["psr"].iloc[0])


# ------------------------------------------------------------------------------------------------------
def test_sharpe_difference_detects_a_real_gap_and_is_antisymmetric():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0.002, 0.01, 1000), index=pd.bdate_range("2019-01-01", periods=1000))
    b = pd.Series(rng.normal(0.0, 0.01, 1000), index=a.index)
    hac = sharpe_difference_test(a, b)
    assert hac["p_value"] < 0.01 and hac["difference"] > 0 and hac["n_obs"] == 1000
    assert hac["difference"] == pytest.approx(hac["sharpe_a"] - hac["sharpe_b"])
    assert hac["sharpe_a"] == pytest.approx(a.mean() / a.std(ddof=0) * np.sqrt(252))
    rev = sharpe_difference_test(b, a)
    assert rev["difference"] == pytest.approx(-hac["difference"]) and rev["p_value"] == pytest.approx(hac["p_value"])
    boot = sharpe_difference_test(a, b, method="bootstrap", n_boot=999)
    assert boot["p_value"] < 0.02 and boot["difference"] == pytest.approx(hac["difference"])


def test_sharpe_difference_test_has_roughly_nominal_size_under_the_null():
    rng = np.random.default_rng(11)
    n_sim, rejections = 300, 0
    for _ in range(n_sim):
        x = rng.standard_t(5, (250, 2)) * 0.01  # fat tails
        x[:, 1] = 0.5 * x[:, 0] + np.sqrt(0.75) * x[:, 1]  # correlated strategies, equal true Sharpe (zero)
        rejections += sharpe_difference_test(pd.Series(x[:, 0]), pd.Series(x[:, 1]))["p_value"] < 0.05
    assert 0.01 <= rejections / n_sim <= 0.11


def test_sharpe_difference_test_input_validation():
    s = pd.Series(np.random.default_rng(0).normal(0, 0.01, 100))
    for same in (s, 2.0 * s):  # identical and proportional series have equal Sharpe ratios by construction
        res = sharpe_difference_test(s, same, method="bootstrap", n_boot=100)
        assert res["p_value"] == 1.0 and res["difference"] == 0.0 and res["z_stat"] == 0.0
    with pytest.raises(ValueError, match="at least 20"):
        sharpe_difference_test(s.iloc[:10], s.iloc[:10] * 2)
    with pytest.raises(ValueError, match="variance"):
        sharpe_difference_test(s, pd.Series(0.001, index=s.index))
    with pytest.raises(ValueError):
        sharpe_difference_test(s, s * 2 + 0.001, method="t-test")
    # Misaligned inputs are matched on their common index
    shifted = pd.Series(np.random.default_rng(1).normal(0, 0.01, 100), index=range(40, 140))
    assert sharpe_difference_test(s, shifted)["n_obs"] == 60


# ------------------------------------------------------------------------------------------------------
def test_registry_identifies_trials_by_configuration():
    reg = TrialRegistry()
    mat = _noise(4)
    t1 = reg.log(mat["n0"], name="mom", params={"lookback": 63, "skip": 21})
    assert reg.log(mat["n0"], name="mom", params={"skip": 21, "lookback": 63}) == t1  # key order is irrelevant
    assert len(reg) == 1 and reg.trials.loc[t1, "runs"] == 2
    t2 = reg.log(mat["n1"], name="mom", params={"lookback": 126, "skip": 21})
    t3 = reg.log(mat["n1"], name="value", params={"lookback": 126, "skip": 21})
    assert len({t1, t2, t3}) == 3 and reg.n_trials == 3 and t2 in reg
    # Without a name or parameters the return series itself identifies the trial
    anon = reg.log(mat["n2"])
    assert reg.log(mat["n2"]) == anon and reg.log(mat["n3"]) != anon
    assert reg.n_trials == 5
    assert list(reg.returns_matrix().columns[:3]) == [t1, t2, t3]
    with pytest.raises(ValueError):
        reg.log(mat["n0"].iloc[:2], name="short")


def test_registry_keeps_runs_with_the_same_label_but_different_returns_apart():
    reg = TrialRegistry()
    mat = _noise(3)
    first = reg.log(mat["n0"], name="mom", params={"lookback": 63})
    with pytest.warns(RuntimeWarning, match="different returns"):
        second = reg.log(mat["n1"], name="mom", params={"lookback": 63})
    assert second != first and len(reg) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert reg.log(mat["n1"], name="mom", params={"lookback": 63}) == second  # the same run again
        assert reg.log(mat["n0"], name="mom", params={"lookback": 63}) == first
        # A longer sample of the same run replaces it instead of adding a trial
        short = reg.log(mat["n2"].iloc[:500], name="value")
        assert reg.log(mat["n2"], name="value") == short
        assert reg.log(mat["n2"].iloc[100:400], name="value") == short  # and a shorter one does not shrink it
    assert len(reg) == 3 and reg.trials.loc[short, "n_obs"] == 750 and reg.trials.loc[second, "runs"] == 2
    assert reg.trials.loc[short, "runs"] == 3 and len(reg.returns_matrix()[short].dropna()) == 750
    assert list(reg.returns_matrix().columns) == [first, second, short]
    # Careless logging under one name without parameters still counts every distinct result
    lazy = TrialRegistry()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ids = {lazy.log(mat[c], name="test") for c in mat.columns}
    assert len(ids) == 3 == len(lazy)
    with pytest.raises(ValueError, match="duplicate"):
        reg.log(pd.Series([0.01, 0.02, 0.01, 0.0], index=[1, 2, 2, 3]), name="dup")


def test_fingerprint_sees_nested_settings_and_whether_data_was_supplied():
    spreads = pd.DataFrame({"A": [0.001, 0.002]}, index=IDX[:2])
    assert _describe_obj(SpreadCostModel())["spreads"] is None
    assert _describe_obj(SpreadCostModel(spreads=spreads))["spreads"] == "<DataFrame>"

    class Inner:
        def __init__(self):
            self.alpha, self._cache, self.coef_ = 0.5, object(), 1.0

    class Outer:
        def __init__(self):
            self.model, self.tickers, self.func = Inner(), [f"T{i}" for i in range(100)], np.mean
            self.when, self.grid = pd.Timestamp("2024-01-02"), {"a": (1, 2), "b": None}

    d = _describe_obj(Outer())
    assert d["model"] == {"class": "Inner", "alpha": 0.5}  # private and fitted attributes are left out
    assert d["tickers"].startswith("<list len=100 ") and d["when"] == "2024-01-02 00:00:00"
    assert d["grid"] == {"a": [1, 2], "b": None} and d["func"] == "<function mean>"
    assert _describe_obj(Outer()) == d  # nothing that changes from one instance to the next
    other = Outer()
    other.tickers = other.tickers[:-1] + ["ZZ"]
    assert _describe_obj(other)["tickers"] != d["tickers"]
    json.dumps(d)


def test_fingerprint_is_the_same_for_two_instances_of_a_library_factor_or_target():
    # Every Feature, Factor and Target gets a random id when it is created; it must not make each run a new trial.
    from factorlab.factors.library.trend import PriceMomentum
    from factorlab.targets.forward_returns import ForwardReturns

    f1, f2 = PriceMomentum(), PriceMomentum()
    t1, t2 = ForwardReturns(horizon=5), ForwardReturns(horizon=5)
    assert f1.feature_id != f2.feature_id and t1.target_id != t2.target_id
    assert _describe_obj(f1) == _describe_obj(f2) and _describe_obj(t1) == _describe_obj(t2)
    assert not {"feature_id", "target_id", "transform_id"} & (set(_describe_obj(f1)) | set(_describe_obj(t1)))
    assert _describe_obj(ForwardReturns(horizon=10)) != _describe_obj(t1)   # real settings still tell trials apart

    reg = TrialRegistry()
    ret = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 300), index=pd.bdate_range("2021-01-04", periods=300))
    first = reg.log(ret, name="momentum", params={"factor": _describe_obj(f1), "target": _describe_obj(t1)})
    again = reg.log(ret, name="momentum", params={"factor": _describe_obj(f2), "target": _describe_obj(t2)})
    assert first == again and len(reg.trials) == 1


def test_registry_summary_reports_selection_adjusted_statistics():
    reg = TrialRegistry(ann_factor=252)
    mat = _noise(12, seed=3)
    for i, col in enumerate(mat.columns):
        reg.log(mat[col], name="noise", params={"variant": i})
    rng = np.random.default_rng(4)
    skilled = reg.log(pd.Series(rng.normal(0.01 * 2.5 / np.sqrt(252), 0.01, 750), index=IDX), name="skill")
    summ = reg.summary(n_boot=200)
    assert list(summ.columns) == ["name", "n_obs", "sharpe", "psr", "dsr", "p_val_romano_wolf", "q_val_bhy_hlz"]
    assert summ.index[0] == skilled == reg.best() and summ["sharpe"].is_monotonic_decreasing
    assert summ.loc[skilled, "dsr"] > 0.95 and summ.loc[skilled, "p_val_romano_wolf"] < 0.05
    noise_rows = summ[summ["name"] == "noise"]
    assert noise_rows["dsr"].max() < 0.6 and noise_rows["p_val_romano_wolf"].min() > 0.05
    assert summ.attrs["n_trials"] == 13 and 0.0 <= summ.attrs["pbo"] <= 1.0
    assert summ.attrs["expected_max_sharpe"] > 0.5
    assert reg.pbo(n_splits=6)["n_combinations"] == 20
    assert reg.effective_n_trials()["n_trials"] == 13


def test_registry_needs_trials_and_degrades_gracefully_with_one():
    reg = TrialRegistry()
    with pytest.raises(ValueError):
        reg.summary()
    with pytest.raises(ValueError):
        reg.best()
    reg.log(_noise(1)["n0"], name="only")
    with pytest.raises(ValueError):
        reg.pbo()
    summ = reg.summary(n_boot=100)
    assert len(summ) == 1 and np.isnan(summ.attrs["pbo"]) and summ["dsr"].iloc[0] == pytest.approx(summ["psr"].iloc[0])


def test_registry_round_trips_through_disk(tmp_path):
    path = tmp_path / "study"
    reg = TrialRegistry(path, ann_factor=252)
    mat = _noise(3)
    ids = [reg.log(mat[c], name="x", params={"k": i, "nested": {"a": [1, 2]}}, tags=["draft"], notes="n") for i, c in enumerate(mat.columns)]
    assert (path / "trials.json").exists() and len(list((path / "returns").glob("*.csv"))) == 3
    assert json.loads((path / "trials.json").read_text())["trials"][ids[0]]["params"] == {"k": 0, "nested": {"a": [1, 2]}}

    again = TrialRegistry(path)
    assert len(again) == 3 and list(again.trials.index) == ids
    pd.testing.assert_frame_equal(again.returns_matrix(), reg.returns_matrix(), check_freq=False)
    assert again.trials.loc[ids[1], "tags"] == ["draft"]
    # Re-logging after a reload still maps to the same trial
    assert again.log(mat["n0"], name="x", params={"k": 0, "nested": {"a": [1, 2]}}) == ids[0] and len(again) == 3
    assert again.trials.loc[ids[0], "runs"] == 2

    again.remove(ids[2])
    assert len(TrialRegistry(path)) == 2 and not (path / "returns" / f"{ids[2]}.csv").exists()
    with pytest.raises(KeyError):
        again.remove("missing")


class _PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


def _run_engine(window=5, rate=0.001, signal_lag=0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=80)
    frames = []
    for t in ("A", "B", "C"):
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(dates)))
        frames.append(pd.DataFrame({"date": dates, "ticker": t, "close": close}))
    df = pd.concat(frames).set_index(["date", "ticker"]).sort_index()
    df["ret"] = df["close"].groupby(level=1).pct_change()
    df["signal"] = 1.0
    opt = EqualWeighted()
    opt.window_size = window
    strat = Strategy("ew", _PassThrough(), opt, cost_model=FixedCommissionModel(rate=rate), rebal_freq="w")
    eng = BacktestEngine(strat, df, verbose=False, ann_factor=252, signal_lag=signal_lag)
    eng.run_backtest()
    return eng


def test_registry_fingerprints_backtests_so_reruns_do_not_count_twice():
    reg = TrialRegistry()
    first = reg.log_backtest(_run_engine())
    assert reg.log_backtest(_run_engine()) == first and len(reg) == 1  # new objects, same configuration
    assert reg.trials.loc[first, "name"] == "ew" and reg.trials.loc[first, "runs"] == 2
    assert reg.log_backtest(_run_engine(window=10)) != first  # optimizer setting
    assert reg.log_backtest(_run_engine(rate=0.002)) != first  # cost assumption
    assert reg.log_backtest(_run_engine(signal_lag=1)) != first  # execution assumption
    assert reg.log_backtest(_run_engine(), params={"universe": "large caps"}) != first  # research choice
    assert len(reg) == 5

    desc = describe_backtest(_run_engine())
    assert desc["optimizer"]["class"] == "EqualWeighted" and desc["optimizer"]["window_size"] == 5
    assert desc["cost_model"] == {"class": "FixedCommissionModel", "rate": 0.001}
    assert desc["engine"]["signal_lag"] == 0 and desc["rebal_freq"] == "w"
    assert "transform_id" not in json.dumps(desc)

    opt = EqualWeighted()
    opt.window_size = 5
    unrun = BacktestEngine(Strategy("ew", _PassThrough(), opt), _run_engine().data, verbose=False)
    with pytest.raises(ValueError, match="run_backtest"):
        reg.log_backtest(unrun)


def test_grid_searches_log_every_grid_point_when_given_a_registry():
    from factorlab.learning.param_grid_search import strategy_param_grid_search

    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2022-01-03", periods=400, name="date")
    ret = pd.Series(rng.normal(0.0003, 0.01, 400), index=idx, name="ret")
    grid = {"strategy": ["time_series"], "direction": ["long_short", "long", "short"]}
    plain = strategy_param_grid_search(ret.to_frame("mom"), ret, factor_args=grid, ret_args={})
    reg = TrialRegistry()
    logged = strategy_param_grid_search(ret.to_frame("mom"), ret, factor_args=grid, ret_args={}, registry=reg)
    pd.testing.assert_frame_equal(plain, logged)  # logging does not change the search result
    assert len(reg) == 3 and set(reg.trials["name"]) == {"mom"}
    assert sorted(p["direction"] for p in reg.trials["params"]) == ["long", "long_short", "short"]
    assert all(tags == ["grid_search"] for tags in reg.trials["tags"])
    # The same grid again adds no trials; the registry then deflates the winner for the whole grid
    strategy_param_grid_search(ret.to_frame("mom"), ret, factor_args=grid, ret_args={}, registry=reg, n_jobs=2)
    assert len(reg) == 3 and (reg.trials["runs"] == 2).all()
    assert reg.summary(n_boot=100).attrs["n_trials"] == 3


def test_engine_logs_every_run_when_given_a_registry():
    reg = TrialRegistry()
    template = _run_engine()
    for window in (5, 10, 5):
        opt = EqualWeighted()
        opt.window_size = window
        eng = BacktestEngine(
            Strategy("ew", _PassThrough(), opt), template.data, verbose=False, ann_factor=252,
            registry=reg, trial_params={"universe": "abc"},
        )
        assert eng.trial_id_ is None
        eng.run_backtest()
        assert eng.trial_id_ in reg
    assert len(reg) == 2  # the repeated configuration is one trial
    assert reg.trials.loc[eng.trial_id_, "runs"] == 2
    assert reg.trials.loc[eng.trial_id_, "params"]["universe"] == "abc"
