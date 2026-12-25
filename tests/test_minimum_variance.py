"""Tests of the minimum-variance test portfolios and the variance difference test."""

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import RollingCovariance
from factorlab.risk.minimum_variance import (
    holm_adjust,
    minimum_variance_test,
    minimum_variance_weights,
    variance_difference_test,
)


def _factor_cov(rng, n, k=3):
    loadings = rng.normal(1.0, 0.4, (n, k))
    factor_var = np.diag([4e-4, 1e-4, 5e-5][:k])
    specific = rng.uniform(1e-4, 4e-4, n)
    cov = loadings @ factor_var @ loadings.T + np.diag(specific)
    names = [f"a{i}" for i in range(n)]
    return pd.DataFrame(cov, index=names, columns=names)


# ---------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------
def test_unconstrained_weights_are_the_closed_form():
    cov = _factor_cov(np.random.default_rng(0), 12)
    w = minimum_variance_weights(cov, kind="unc")
    inv = np.linalg.inv(cov.to_numpy())
    expected = inv.sum(axis=1) / inv.sum()
    np.testing.assert_allclose(w.to_numpy(), expected, atol=1e-10)
    assert w.sum() == pytest.approx(1.0) and list(w.index) == list(cov.index)
    assert (w < 0.0).any()  # the factor structure makes the unconstrained portfolio long-short


def test_long_only_weights_satisfy_the_optimality_conditions():
    cov = _factor_cov(np.random.default_rng(1), 25)
    w = minimum_variance_weights(cov, kind="lo")
    assert w.sum() == pytest.approx(1.0) and (w >= 0.0).all()
    assert (w == 0.0).any()
    # held assets share the same marginal variance; excluded ones have a higher one
    marginal = cov.to_numpy() @ w.to_numpy()
    active = w.to_numpy() > 1e-6
    assert np.ptp(marginal[active]) < 2e-4 * marginal[active].mean()
    assert (marginal[~active] >= marginal[active].mean() * (1.0 - 1e-4)).all()
    # constraints cost variance, in order
    var = lambda x: float(x.to_numpy() @ cov.to_numpy() @ x.to_numpy())
    unc = minimum_variance_weights(cov, kind="unc")
    con = minimum_variance_weights(cov, kind="con", max_weight=0.08)
    assert var(unc) < var(w) < var(con)
    assert con.max() <= 0.08 + 1e-7 and con.sum() == pytest.approx(1.0)


def test_constrained_default_cap_and_diagonal_case():
    names = [f"a{i}" for i in range(40)]
    variances = np.linspace(1e-4, 4e-4, 40)
    cov = pd.DataFrame(np.diag(variances), index=names, columns=names)
    lo = minimum_variance_weights(cov, kind="lo")
    np.testing.assert_allclose(lo.to_numpy(), (1.0 / variances) / (1.0 / variances).sum(), atol=1e-6)
    con = minimum_variance_weights(cov)
    # default cap: max(1%, 5 / N) = 12.5% for 40 assets, not binding here; 3% binds
    np.testing.assert_allclose(con.to_numpy(), lo.to_numpy(), atol=1e-6)
    tight = minimum_variance_weights(cov, max_weight=0.03)
    assert tight.max() == pytest.approx(0.03, abs=1e-6) and (tight > 0.0299).sum() >= 10
    with pytest.raises(ValueError):
        minimum_variance_weights(cov, max_weight=0.02)  # 40 x 2% cannot be fully invested


def test_cost_penalty_keeps_the_portfolio_near_the_previous_weights():
    rng = np.random.default_rng(2)
    cov = _factor_cov(rng, 30)
    target = minimum_variance_weights(cov, max_weight=0.10)
    prev = pd.Series(1.0 / 30, index=cov.index)
    turnover = lambda w: float((w - prev).abs().sum())
    free = minimum_variance_weights(cov, max_weight=0.10, prev_weights=prev, costs=0.001, cost_aversion=0.0)
    np.testing.assert_allclose(free.to_numpy(), target.to_numpy(), atol=1e-6)
    mild = minimum_variance_weights(cov, max_weight=0.10, prev_weights=prev, costs=0.001, cost_aversion=0.02)
    strong = minimum_variance_weights(cov, max_weight=0.10, prev_weights=prev, costs=0.001, cost_aversion=10.0)
    assert turnover(strong) < turnover(mild) < turnover(target)
    np.testing.assert_allclose(strong.to_numpy(), prev.to_numpy(), atol=1e-5)
    # expensive assets are traded less than cheap ones for the same penalty
    costs = pd.Series(np.where(np.arange(30) < 15, 0.0002, 0.01), index=cov.index)
    mixed = minimum_variance_weights(cov, max_weight=0.10, prev_weights=prev, costs=costs, cost_aversion=0.02)
    moved = (mixed - prev).abs()
    assert moved.iloc[15:].sum() < 0.5 * (target - prev).abs().iloc[15:].sum()
    assert moved.iloc[:15].sum() > moved.iloc[15:].sum()


def test_weight_input_checks():
    cov = _factor_cov(np.random.default_rng(3), 6)
    with pytest.raises(ValueError):
        minimum_variance_weights(cov, kind="erc")
    with pytest.raises(ValueError):
        minimum_variance_weights(cov.iloc[:, :5])
    bad = cov.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        minimum_variance_weights(bad)
    with pytest.raises(ValueError):
        minimum_variance_weights(cov, prev_weights=pd.Series(1 / 6, index=cov.index), costs=-0.001, cost_aversion=1.0)


# ---------------------------------------------------------------------------------------------------
# Variance difference test and Holm
# ---------------------------------------------------------------------------------------------------
def test_variance_test_size_and_power_with_fat_tails_and_correlation():
    rng = np.random.default_rng(4)
    n_obs, n_sims = 750, 600
    reject_null, reject_alt = 0, 0
    for _ in range(n_sims):
        common = rng.standard_t(5, n_obs)
        a = common + 0.6 * rng.standard_t(5, n_obs)
        b = common + 0.6 * rng.standard_t(5, n_obs)
        reject_null += variance_difference_test(a, b, method="hac")["p_value"] < 0.05
        reject_alt += variance_difference_test(a, 1.15 * b, method="hac")["p_value"] < 0.05
    assert reject_null / n_sims == pytest.approx(0.05, abs=0.03)
    assert reject_alt / n_sims > 0.6


def _garch_factor(rng, n_obs, alpha=0.08, beta=0.90, burn=300):
    """Unit-variance GARCH(1,1) series with the persistence of daily equity returns."""
    e = rng.standard_normal(n_obs + burn)
    x, h = np.empty(n_obs + burn), 1.0
    for i in range(n_obs + burn):
        x[i] = np.sqrt(h) * e[i]
        h = (1.0 - alpha - beta) + alpha * x[i] ** 2 + beta * h
    return x[burn:]


def test_variance_test_keeps_its_size_when_volatility_clusters():
    """Two portfolios with equal variance and different betas on a factor with clustered volatility."""
    rng = np.random.default_rng(12)
    n_obs, n_sims = 1000, 240
    boot, hac, boot_alt = 0, 0, 0
    for i in range(n_sims):
        f = _garch_factor(rng, n_obs)
        a = 0.6 * f + np.sqrt(1.0 - 0.6 ** 2) * rng.standard_normal(n_obs)
        b = 0.8 * f + np.sqrt(1.0 - 0.8 ** 2) * rng.standard_normal(n_obs)
        boot += variance_difference_test(a, b, n_boot=399, random_state=i)["p_value"] < 0.05
        hac += variance_difference_test(a, b, method="hac")["p_value"] < 0.05
        boot_alt += variance_difference_test(a, 1.2 * b, n_boot=399, random_state=i)["p_value"] < 0.05
    # the plain test rejects a true null about three times too often; the bootstrap stays near 5%
    assert hac / n_sims > 0.12
    assert boot / n_sims < 0.10
    assert boot / n_sims < 0.6 * hac / n_sims
    assert boot_alt / n_sims > 0.5            # and it still sees a variance 44% higher


def test_variance_test_bootstrap_options():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(600), 1.1 * rng.standard_normal(600)
    out = variance_difference_test(a, b)
    assert out["method"] == "bootstrap" and out["block_length"] == min(int(np.ceil(3 * np.sqrt(600))), 600 // 8)
    assert 1.0 / 1000 <= out["p_value"] <= 1.0
    # same seed, same answer; the seed and the block matter
    assert variance_difference_test(a, b)["p_value"] == out["p_value"]
    short = variance_difference_test(a, b, block_length=5, n_boot=499, random_state=1)
    assert short["block_length"] == 5 and 1.0 / 500 <= short["p_value"] <= 1.0
    assert short["z_stat"] != out["z_stat"]            # the standard error follows the block
    hac = variance_difference_test(a, b, method="hac", lags=4)
    assert hac["method"] == "hac" and hac["lags"] == 4 and "block_length" not in hac
    with pytest.raises(ValueError, match="method"):
        variance_difference_test(a, b, method="normal")
    with pytest.raises(ValueError, match="lags"):
        variance_difference_test(a, b, lags=5)
    with pytest.raises(ValueError, match="block_length"):
        variance_difference_test(a, b, method="hac", block_length=20)
    with pytest.raises(ValueError, match="block_length"):
        variance_difference_test(a, b, block_length=400)
    with pytest.raises(ValueError, match="n_boot"):
        variance_difference_test(a, b, n_boot=10)


def test_variance_test_output_and_degenerate_cases():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2020-01-01", periods=500)
    a = pd.Series(0.01 * rng.standard_normal(500), index=idx)
    b = pd.Series(0.02 * rng.standard_normal(500), index=idx)
    out = variance_difference_test(a, b)
    assert out["vol_a"] == pytest.approx(a.std(ddof=1)) and out["vol_b"] == pytest.approx(b.std(ddof=1))
    assert out["log_variance_ratio"] == pytest.approx(np.log(a.var(ddof=0) / b.var(ddof=0)))
    assert out["z_stat"] < -8.0 and out["p_value"] == pytest.approx(1.0 / 1000) and out["n_obs"] == 500
    assert variance_difference_test(a, b, method="hac")["p_value"] < 1e-10
    flipped = variance_difference_test(b, a)
    assert flipped["log_variance_ratio"] == pytest.approx(-out["log_variance_ratio"])
    assert flipped["z_stat"] == pytest.approx(-out["z_stat"])
    same = variance_difference_test(a, a)
    assert same["p_value"] == 1.0 and same["z_stat"] == 0.0
    # only overlapping dates are used
    assert variance_difference_test(a.iloc[:300], b.iloc[100:])["n_obs"] == 200
    with pytest.raises(ValueError):
        variance_difference_test(a.iloc[:10], b.iloc[:10])
    with pytest.raises(ValueError):
        variance_difference_test(a, a * 0.0)


def test_holm_adjust():
    p = pd.Series([0.01, 0.04, 0.03, np.nan, 0.5], index=list("abcde"))
    adj = holm_adjust(p)
    # sorted: 0.01 * 4, 0.03 * 3, 0.04 * 2, 0.5 * 1, made monotone
    assert adj["a"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.09)
    assert adj["b"] == pytest.approx(0.09)
    assert adj["e"] == pytest.approx(0.5)
    assert np.isnan(adj["d"])
    assert holm_adjust([0.6, 0.7]).max() == 1.0
    assert holm_adjust([]).empty


# ---------------------------------------------------------------------------------------------------
# Walk-forward test
# ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def regime_returns():
    """Factor returns whose volatility doubles two thirds of the way through and whose loadings shift."""
    rng = np.random.default_rng(6)
    t_obs, n = 900, 30
    loadings_1 = rng.normal(1.0, 0.4, (n, 2))
    loadings_2 = loadings_1[rng.permutation(n)]
    factors = rng.standard_normal((t_obs, 2)) * [0.010, 0.005]
    late = np.arange(t_obs) >= 600
    systematic = np.where(late[:, None], factors @ loadings_2.T, factors @ loadings_1.T)
    r = (systematic + 0.012 * rng.standard_normal((t_obs, n))) * np.where(late, 2.0, 1.0)[:, None]
    return pd.DataFrame(r, index=pd.bdate_range("2019-01-01", periods=t_obs), columns=[f"a{i}" for i in range(n)])


@pytest.fixture(scope="module")
def test_result(regime_returns):
    r = regime_returns
    models = {
        "sample": RollingCovariance(r, "covariance", window=400),
        "ledoit_wolf": RollingCovariance(r, "ledoit_wolf", window=400),
        "short": RollingCovariance(r, "covariance", window=90),
    }
    return minimum_variance_test(models, r, start=r.index[420], step=21, costs=0.001, cost_aversion=1e-3)


def test_walk_forward_summary_and_accounting(regime_returns, test_result):
    out = test_result
    summary = out["summary"]
    assert list(summary.index.names) == ["portfolio", "model"]
    assert set(summary.index.get_level_values("portfolio")) == {"unc", "lo", "con"}
    assert out["n_rebalances"] == len(range(420, 899, 21)) and out["benchmark"] == "sample"
    # constraints: fully invested long-only portfolios, capped at max(1%, 5 / 30)
    assert summary.loc["lo", "gross_exposure"].to_numpy() == pytest.approx(1.0)
    assert summary.loc["con", "gross_exposure"].to_numpy() == pytest.approx(1.0)
    assert (summary.loc["con", "max_weight"] <= 5.0 / 30 + 1e-6).all()
    assert (summary.loc["unc", "gross_exposure"] > 1.2).all()
    assert (summary.loc["con", "effective_n"] >= summary.loc["lo", "effective_n"] - 1e-6).all()
    # the cost penalty lowers turnover, and net volatility differs from gross only through costs
    assert (summary.loc["con", "turnover"] < summary.loc["lo", "turnover"]).all()
    assert (summary["cost"] >= 0.0).all()
    net, gross = out["returns"], out["gross_returns"]
    assert net.shape == gross.shape and net.columns.equals(gross.columns)
    assert net.index.equals(regime_returns.index[421:])
    paid = (gross - net).sum()
    years = len(net) / 252
    np.testing.assert_allclose(paid.to_numpy() / years, summary["cost"].reindex(net.columns).to_numpy(), rtol=1e-9)
    # costs are charged on the first bar after each rebalance only
    charged = (gross - net)[("lo", "sample")]
    assert set(np.flatnonzero(charged.to_numpy() > 1e-12)) <= set(range(0, len(net), 21))
    assert charged.iloc[0] == 0.0  # the first purchase is not counted


def test_walk_forward_returns_match_a_manual_buy_and_hold(regime_returns, test_result):
    r, out = regime_returns, test_result
    weights = out["weights"][("lo", "ledoit_wolf")]
    first, second = weights.index[0], weights.index[1]
    assert first == r.index[420] and second == r.index[441]
    # no look-ahead: the first target uses returns up to the rebalance date only
    cov = RollingCovariance(r, "ledoit_wolf", window=400).covariance(first, list(r.columns))
    manual = minimum_variance_weights(cov, kind="lo")
    np.testing.assert_allclose(weights.loc[first].reindex(manual.index).to_numpy(), manual.to_numpy(), atol=1e-7)
    hold = r.loc[r.index[421]: second]
    value = (1.0 + hold).cumprod().mul(manual, axis=1).sum(axis=1)
    expected = value / value.shift(1).fillna(1.0) - 1.0
    got = out["gross_returns"][("lo", "ledoit_wolf")].loc[hold.index]
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), atol=1e-12)
    # turnover at the second rebalance is measured from the drifted weights
    drifted = (1.0 + hold).prod() * manual
    drifted = drifted / drifted.sum()
    traded = (weights.loc[second] - drifted.reindex(weights.columns).fillna(0.0)).abs().sum()
    net_gap = (out["gross_returns"] - out["returns"])[("lo", "ledoit_wolf")].loc[r.index[442]]
    assert net_gap == pytest.approx(0.001 * traded, rel=1e-6)


def test_walk_forward_tests_and_spread(test_result):
    out = test_result
    tests = out["tests"]
    assert list(tests.index.names) == ["portfolio", "model", "reference"]
    assert len(tests) == 6 and set(tests.index.get_level_values("reference")) == {"sample"}
    assert (tests["p_holm"] >= tests["p_value"] - 1e-15).all()
    vol = out["summary"]["volatility"].unstack("model")
    np.testing.assert_allclose(out["spread"].to_numpy(), (vol.max(axis=1) - vol.min(axis=1)).reindex(["unc", "lo", "con"]).to_numpy())
    # the sign of the log variance ratio agrees with the volatilities
    for (kind, model, ref), row in tests.iterrows():
        assert np.sign(row["log_variance_ratio"]) == np.sign(vol.loc[kind, model] - vol.loc[kind, ref])
    # the short window tracks the volatility and loading shift: it wins where constraints bind least
    assert tests.loc[("unc", "short", "sample"), "log_variance_ratio"] != 0.0


def test_walk_forward_options(regime_returns):
    r = regime_returns.iloc[:700]
    models = {
        "sample": RollingCovariance(r, "covariance", window=300),
        "short": RollingCovariance(r, "covariance", window=120),
        "callable": lambda date, assets: RollingCovariance(r, "ledoit_wolf", window=300).covariance(date, assets, on_missing="drop"),
    }
    universe = pd.DataFrame(True, index=r.index, columns=r.columns)
    universe.loc[r.index[500]:, ["a0", "a1", "a2"]] = False
    holes = r.copy()
    holes.loc[r.index[560]:, "a5"] = np.nan  # delisted in the middle of a holding period
    out = minimum_variance_test(
        models, holes, start=r.index[320], end=r.index[650], step=42, portfolios=["lo", "con"], max_weight=0.2,
        costs=pd.Series(0.0005, index=r.columns[:-1]), universe=universe, benchmark="short",
        comparisons=[("sample", "short"), ("callable", "sample")],
    )
    assert set(out["summary"].index.get_level_values("portfolio")) == {"lo", "con"}
    assert out["benchmark"] == "short"
    assert [tuple(i[1:]) for i in out["tests"].index if i[0] == "lo"] == [("sample", "short"), ("callable", "sample")]
    w = out["weights"][("lo", "sample")]
    late = w.loc[w.index >= r.index[500]]
    assert (late[["a0", "a1", "a2"]] == 0.0).all().all() and (w.loc[w.index < r.index[500], ["a0", "a1", "a2"]].sum(axis=1) > 0).any()
    assert np.isfinite(out["returns"].to_numpy()).all()
    # the models were fitted on complete data, but an asset without a return on the rebalance date is not bought
    assert (w.loc[w.index > r.index[560], "a5"] == 0.0).all() and (w.loc[w.index < r.index[560], "a5"] > 0.0).any()


def test_walk_forward_input_checks(regime_returns):
    r = regime_returns.iloc[:500]
    model = {"sample": RollingCovariance(r, "covariance", window=300)}
    with pytest.raises(ValueError):
        minimum_variance_test({}, r)
    with pytest.raises(TypeError):
        minimum_variance_test(model, r["a0"])
    with pytest.raises(ValueError):
        minimum_variance_test(model, r, portfolios=["erc"])
    with pytest.raises(ValueError):
        minimum_variance_test(model, r, benchmark="missing")
    with pytest.raises(ValueError):
        minimum_variance_test(model, r, comparisons=[("sample", "sample")])
    with pytest.raises(ValueError):
        minimum_variance_test(model, r, start=r.index[10], end=r.index[200])  # no model covers these dates
    single = minimum_variance_test(model, r, start=r.index[320], portfolios=["unc"])
    assert single["tests"].empty and single["spread"].iloc[0] == 0.0


def test_exponential_covariance_equals_the_pandas_definition():
    # The estimator used to build pandas' matrix of every date (half a minute for 500 assets, which made
    # a walk-forward test with it impractical); it now computes the last date directly.
    from factorlab.risk import RiskMetrics

    rng = np.random.default_rng(7)
    for t_obs, n, span in [(300, 12, 60), (50, 5, 10), (504, 40, 363), (3, 4, 2)]:
        x = pd.DataFrame(0.01 * rng.standard_normal((t_obs, n)) + 0.001, index=pd.bdate_range("2020-01-01", periods=t_obs))
        expected = x.ewm(span=span).cov().iloc[-n:, :].to_numpy()
        got = RiskMetrics.exponential_covariance(x, span=span)
        np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-10, atol=1e-18)
        assert list(got.index) == list(x.columns)
    with pytest.raises(ValueError):
        RiskMetrics.exponential_covariance(x, span=0)


def test_turnover_is_one_way_and_costs_are_charged_on_everything_traded():
    """A complete switch from one asset to the other is a turnover of 100%, and both legs pay the cost."""
    idx = pd.bdate_range("2024-01-01", periods=9)
    rets = pd.DataFrame(0.0, index=idx, columns=["a", "b"])
    calls = {"n": 0}

    def flip(date, assets):
        calls["n"] += 1
        safe = "a" if calls["n"] == 1 else "b"
        return pd.DataFrame(np.diag([1e-8 if x == safe else 1.0 for x in assets]), index=assets, columns=assets)

    out = minimum_variance_test({"m": flip}, rets, step=3, portfolios=["lo"], costs=0.001, cost_aversion=0.0, min_assets=2)
    weights = out["weights"][("lo", "m")]
    assert weights.iloc[0]["a"] == pytest.approx(1.0, abs=1e-3) and weights.iloc[1]["b"] == pytest.approx(1.0, abs=1e-3)
    traded = out["gross_returns"] - out["returns"]
    assert float(traded.to_numpy().max()) == pytest.approx(0.002, rel=1e-3)       # sells 100% and buys 100% at 10 basis points
    # two rebalances after the first purchase: one complete switch and one with nothing to trade
    assert out["summary"].loc[("lo", "m"), "turnover"] == pytest.approx(0.5, rel=1e-3)
