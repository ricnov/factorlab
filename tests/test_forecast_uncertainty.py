"""
Standard errors of panel forecasts clustered by date, the uncertainty-averse portfolio and the selection
by false discovery rate (``factorlab.learning.forecast_uncertainty``).
"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factorlab.learning import (
    ForecastUncertainty,
    panel_forecast_uncertainty,
    significant_forecasts,
    uncertainty_averse_weights,
)

THETA = np.array([0.01, -0.005, 0.0])


def simulated_panel(rng, n_dates=80, n_assets=30, horizon=1, persistence=0.0, factor_vol=0.05, idio=0.08):
    """Returns with a shock common to the stocks of a date, loaded through a characteristic; the last ``horizon`` dates have no target."""
    j = len(THETA)
    x = np.empty((n_dates + 1, n_assets, j))
    x[0] = rng.standard_normal((n_assets, j))
    for t in range(1, n_dates + 1):
        x[t] = persistence * x[t - 1] + np.sqrt(1.0 - persistence ** 2) * rng.standard_normal((n_assets, j))
    common = factor_vol * rng.standard_normal(n_dates + 1)
    one_bar = x @ THETA + (1.0 + 0.5 * x[:, :, 0]) * common[:, None] + idio * rng.standard_normal((n_dates + 1, n_assets))
    y = np.full((n_dates + 1, n_assets), np.nan)
    for t in range(n_dates + 1 - horizon):
        y[t] = one_bar[t:t + horizon].sum(axis=0)
    index = pd.MultiIndex.from_product([range(n_dates + 1), [f"s{i}" for i in range(n_assets)]], names=["date", "asset"])
    features = pd.DataFrame(x.reshape(-1, j), index=index, columns=["value", "momentum", "noise"])
    target = pd.Series(y.reshape(-1), index=index, name="forward_return")
    true_coef = THETA * sum(persistence ** k for k in range(horizon))
    live = features.loc[[n_dates]]
    return features, target, live, live.to_numpy() @ true_coef


def coverage(settings, n_sims, seed, **panel_kwargs):
    rng = np.random.default_rng(seed)
    hits = {name: [] for name in settings}
    for _ in range(n_sims):
        features, target, live, truth = simulated_panel(rng, **panel_kwargs)
        for name, kwargs in settings.items():
            table = panel_forecast_uncertainty(features, target, **kwargs).table(live)
            hits[name].append(np.mean(np.abs(table["forecast"].to_numpy() - truth) <= 1.96 * table["forecast_se"].to_numpy()))
    return {name: float(np.mean(v)) for name, v in hits.items()}


# ------------------------------------------------------------------------------------- standard errors
def test_interval_clustered_by_date_covers_the_true_expected_return_and_the_row_wise_one_does_not():
    rng = np.random.default_rng(11)
    clustered, row_wise = [], []
    for _ in range(150):
        features, target, live, truth = simulated_panel(rng, n_assets=60, factor_vol=0.08, idio=0.05)
        table = panel_forecast_uncertainty(features, target).table(live)
        clustered.append(np.mean(np.abs(table["forecast"].to_numpy() - truth) <= 1.96 * table["forecast_se"].to_numpy()))
        keep = target.notna().to_numpy()
        x, y = features.to_numpy()[keep], target.to_numpy()[keep]
        bread = np.linalg.inv(x.T @ x)
        coef = bread @ x.T @ y
        s2 = float(((y - x @ coef) ** 2).sum()) / (len(y) - x.shape[1])
        se = np.sqrt(np.einsum("ij,jk,ik->i", live.to_numpy(), bread * s2, live.to_numpy()))
        row_wise.append(np.mean(np.abs(live.to_numpy() @ coef - truth) <= 1.96 * se))
    assert 0.92 <= np.mean(clustered) <= 0.985
    assert np.mean(row_wise) < 0.80                       # rows treated as independent: far too narrow


def test_overlapping_targets_need_the_lags_of_the_horizon():
    result = coverage({"with_lags": dict(horizon=5), "without": dict(horizon=1), "bartlett": dict(horizon=5, kernel="bartlett")},
                      n_sims=120, seed=5, n_dates=200, horizon=5, persistence=0.95)
    assert 0.90 <= result["with_lags"] <= 0.985
    assert result["without"] < 0.75                       # a 5-bar return observed every bar is not 200 observations
    assert result["without"] < result["bartlett"] < result["with_lags"] + 0.01


def test_fit_residuals_reproduce_equation_2_11_of_the_paper():
    features, target, live, _ = simulated_panel(np.random.default_rng(3))
    fitted = panel_forecast_uncertainty(features, target, residuals="fit")
    keep = target.notna().to_numpy()
    x, y = features.to_numpy()[keep], target.to_numpy()[keep]
    dates = features.index.get_level_values(0).to_numpy()[keep]
    bread = np.linalg.inv(x.T @ x)
    residual = y - x @ (bread @ x.T @ y)
    for row in (0, 7):
        h = bread @ live.to_numpy()[row]
        by_hand = np.sqrt(sum(float(h @ x[dates == d].T @ residual[dates == d]) ** 2 for d in np.unique(dates)))
        assert fitted.standard_errors(live).iloc[row] == pytest.approx(by_hand, rel=1e-10)


def test_leave_date_out_scores_are_those_of_a_refit_without_the_date():
    features, target, live, _ = simulated_panel(np.random.default_rng(4), n_dates=25, n_assets=12)
    for ridge in (0.0, 0.3):
        fitted = panel_forecast_uncertainty(features, target, ridge=ridge)
        keep = target.notna().to_numpy()
        x, y = features.to_numpy()[keep], target.to_numpy()[keep]
        dates = features.index.get_level_values(0).to_numpy()[keep]
        penalty = ridge * np.trace(x.T @ x) / x.shape[1] * np.eye(x.shape[1])
        bread = np.linalg.inv(x.T @ x + penalty)
        meat = np.zeros((x.shape[1], x.shape[1]))
        for d in np.unique(dates):
            inside = dates == d
            coef_without = np.linalg.solve(x[~inside].T @ x[~inside] + penalty, x[~inside].T @ y[~inside])
            score = x[inside].T @ (y[inside] - x[inside] @ coef_without)
            meat += np.outer(score, score)
        np.testing.assert_allclose(fitted.coef_cov.to_numpy(), bread @ meat @ bread, rtol=1e-8, atol=1e-14)
        assert fitted.diagnostics["penalty"] == pytest.approx(ridge * np.trace(x.T @ x) / x.shape[1])


def test_leave_date_out_is_wider_than_the_fit_when_dates_are_few():
    features, target, live, _ = simulated_panel(np.random.default_rng(8), n_dates=12, n_assets=40)
    jackknife = panel_forecast_uncertainty(features, target).standard_errors(live)
    plain = panel_forecast_uncertainty(features, target, residuals="fit").standard_errors(live)
    assert (jackknife > plain).all()


def test_ridge_follows_the_convention_of_the_walk_forward_combination_and_shrinks_the_parameters():
    features, target, live, _ = simulated_panel(np.random.default_rng(6))
    keep = target.notna().to_numpy()
    x, y = features.to_numpy()[keep], target.to_numpy()[keep]
    gram = x.T @ x
    for ridge in (0.1, 2.0):
        fitted = panel_forecast_uncertainty(features, target, ridge=ridge)
        expected = np.linalg.solve(gram + ridge * np.trace(gram) / 3 * np.eye(3), x.T @ y)
        np.testing.assert_allclose(fitted.coef.to_numpy(), expected, rtol=1e-10)
        assert fitted.effective_parameters == pytest.approx(3.0 / (1.0 + ridge), rel=0.05)
    absolute = panel_forecast_uncertainty(features, target, ridge=5.0, relative_ridge=False)
    np.testing.assert_allclose(absolute.coef.to_numpy(), np.linalg.solve(gram + 5.0 * np.eye(3), x.T @ y), rtol=1e-10)


def test_error_covariance_loadings_and_portfolio_error_agree():
    features, target, live, _ = simulated_panel(np.random.default_rng(7))
    fitted = panel_forecast_uncertainty(features, target)
    omega = fitted.error_covariance(live)
    loadings = fitted.error_loadings(live)
    np.testing.assert_allclose(loadings.to_numpy() @ loadings.to_numpy().T, omega.to_numpy(), atol=1e-14)
    np.testing.assert_allclose(np.sqrt(np.diag(omega)), fitted.standard_errors(live).to_numpy(), rtol=1e-10)
    assert np.linalg.matrix_rank(omega.to_numpy(), tol=1e-12 * np.trace(omega.to_numpy())) <= 3
    weights = pd.Series(np.random.default_rng(1).standard_normal(len(live)), index=live.index)
    assert fitted.portfolio_standard_error(weights, live) == pytest.approx(float(np.sqrt(weights.to_numpy() @ omega.to_numpy() @ weights.to_numpy())))
    # the errors of two stocks with the same characteristics are the same error: no diversification
    twin = pd.concat([live.iloc[[0]], live.iloc[[0]]])
    twin.index = pd.MultiIndex.from_tuples([(80, "a"), (80, "b")])
    both = fitted.portfolio_standard_error(pd.Series([0.5, 0.5], index=twin.index), twin)
    assert both == pytest.approx(fitted.standard_errors(twin).iloc[0])


def test_intercept_is_fitted_unpenalized_and_enters_the_standard_error():
    rng = np.random.default_rng(9)
    features, target, live, _ = simulated_panel(rng)
    shifted = target + 0.02
    fitted = panel_forecast_uncertainty(features, shifted, fit_intercept=True, ridge=10.0)
    assert fitted.intercept == pytest.approx(0.02, abs=0.01)
    assert "(intercept)" in fitted.coef_cov.index and "(intercept)" not in fitted.coef.index
    zero_row = pd.DataFrame(np.zeros((1, 3)), columns=features.columns, index=pd.MultiIndex.from_tuples([(80, "z")]))
    assert fitted.predict(zero_row).iloc[0] == pytest.approx(fitted.intercept)
    assert fitted.standard_errors(zero_row).iloc[0] == pytest.approx(np.sqrt(fitted.coef_cov.loc["(intercept)", "(intercept)"]))
    # the common shock makes the intercept the least certain part of the forecast
    assert fitted.standard_errors(zero_row).iloc[0] > 0.05 / np.sqrt(80) * 0.5


def test_missing_values_rows_and_dates():
    features, target, live, _ = simulated_panel(np.random.default_rng(10))
    holes = features.copy()
    holes.iloc[5, 0] = np.nan
    dropped = panel_forecast_uncertainty(holes, target)
    assert dropped.n_obs == int(target.notna().sum()) - 1
    filled = panel_forecast_uncertainty(holes, target, fill_value=0.0)
    assert filled.n_obs == int(target.notna().sum())
    assert np.isnan(dropped.predict(holes.iloc[[5]]).iloc[0]) and np.isfinite(filled.predict(holes.iloc[[5]]).iloc[0])
    # a date without a single usable row keeps its place in the count of lags
    gap = target.copy()
    gap.loc[40] = np.nan
    with_gap = panel_forecast_uncertainty(features, gap, lags=1)
    assert with_gap.n_dates == 79
    shuffled = features.sample(frac=1.0, random_state=0)
    again = panel_forecast_uncertainty(shuffled, target.reindex(shuffled.index))
    np.testing.assert_allclose(again.coef_cov.to_numpy(), panel_forecast_uncertainty(features, target).coef_cov.to_numpy(), rtol=1e-9)


def test_invalid_inputs_are_refused_with_a_reason():
    features, target, live, _ = simulated_panel(np.random.default_rng(12), n_dates=10, n_assets=8)
    with pytest.raises(ValueError, match="kernel"):
        panel_forecast_uncertainty(features, target, kernel="parzen")
    with pytest.raises(ValueError, match="residuals"):
        panel_forecast_uncertainty(features, target, residuals="oos")
    with pytest.raises(ValueError, match="ridge"):
        panel_forecast_uncertainty(features, target, ridge=-1.0)
    with pytest.raises(ValueError, match="date, asset"):
        panel_forecast_uncertainty(features.reset_index(drop=True), target.reset_index(drop=True))
    with pytest.raises(ValueError, match="collinear"):
        panel_forecast_uncertainty(features.assign(copy=features["value"]), target)
    with pytest.raises(ValueError, match="3 dates"):
        panel_forecast_uncertainty(features.loc[[0, 1]], target.loc[[0, 1]])
    with pytest.raises(ValueError, match="lack the columns"):
        panel_forecast_uncertainty(features, target).predict(live.drop(columns="noise"))
    assert isinstance(panel_forecast_uncertainty(features.assign(copy=features["value"]), target, ridge=0.1), ForecastUncertainty)


# ------------------------------------------------------------------------- uncertainty-averse weights
def random_problem(seed, n=12):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    names = [f"s{i}" for i in range(n)]
    cov = pd.DataFrame(a @ a.T / n + 0.3 * np.eye(n), index=names, columns=names)
    alpha = pd.Series(0.02 * rng.standard_normal(n), index=names)
    se = pd.Series(0.004 + 0.01 * rng.random(n), index=names)
    return alpha, se, cov


def kkt_violation(w, alpha, margin, cov, risk_aversion, multiplier=0.0, low=None, high=None):
    """Largest violation of the optimality conditions of  a w'Sw - alpha'w + sum q|w|  with bounds and a budget."""
    gradient = 2.0 * risk_aversion * cov.to_numpy() @ w.to_numpy() - alpha.to_numpy() - multiplier
    worst = 0.0
    for i, (wi, gi, qi) in enumerate(zip(w.to_numpy(), gradient, margin.to_numpy())):
        at_low = low is not None and wi <= low + 1e-12
        at_high = high is not None and wi >= high - 1e-12
        if wi > 1e-12:
            v = gi + qi
            violation = max(v, 0.0) if at_high and v < 0 else (0.0 if at_high and v <= 0 else abs(v))
        elif wi < -1e-12:
            v = gi - qi
            violation = 0.0 if at_low and v >= 0 else abs(v)
        else:
            violation = max(-gi - qi, 0.0) if at_low else max(abs(gi) - qi, 0.0)
        worst = max(worst, violation)
    return worst


def test_without_uncertainty_the_weights_are_mean_variance():
    alpha, se, cov = random_problem(0)
    w = uncertainty_averse_weights(alpha, se, cov, risk_aversion=2.0, confidence=0.0)
    np.testing.assert_allclose(w.to_numpy(), np.linalg.solve(cov.to_numpy(), alpha.to_numpy()) / 4.0, atol=1e-9)
    assert w.attrs["zero_share"] == 0.0


def test_one_asset_is_the_soft_threshold_of_the_papers_corollary():
    cov = pd.DataFrame([[0.04]], index=["a"], columns=["a"])
    z = stats.norm.ppf(0.75)
    for alpha, se in ((0.03, 0.01), (-0.03, 0.01), (0.005, 0.01)):
        w = uncertainty_averse_weights(pd.Series({"a": alpha}), se, cov, risk_aversion=1.5, confidence=0.5)
        gamma = 3.0                                        # the paper's gamma is twice the library's risk aversion
        plain = alpha / (gamma * 0.04)
        expected = np.sign(plain) * max(abs(plain) - z * se / (gamma * 0.04), 0.0)
        assert w["a"] == pytest.approx(expected, abs=1e-12)
    assert uncertainty_averse_weights(pd.Series({"a": 0.005}), 0.01, cov, confidence=0.5)["a"] == 0.0


def test_weights_satisfy_the_optimality_conditions_of_the_lasso_problem():
    for seed in range(6):
        alpha, se, cov = random_problem(seed)
        w = uncertainty_averse_weights(alpha, se, cov, risk_aversion=1.0, confidence=0.5)
        assert w.attrs["converged"]
        assert kkt_violation(w, alpha, w.attrs["margin"], cov, 1.0) < 1e-8
        value = lambda v: float(v @ cov.to_numpy() @ v - alpha.to_numpy() @ v + w.attrs["margin"].to_numpy() @ np.abs(v))
        rng = np.random.default_rng(seed)
        best = value(w.to_numpy())
        assert all(best <= value(w.to_numpy() + 1e-3 * rng.standard_normal(len(w))) + 1e-15 for _ in range(200))


def test_more_confidence_asked_means_fewer_positions_and_a_stock_inside_its_margin_is_not_held():
    alpha, se, cov = random_problem(3, n=40)
    shares = [uncertainty_averse_weights(alpha, se, cov, confidence=c).attrs["zero_share"] for c in (0.0, 0.25, 0.5, 0.75, 0.95)]
    assert shares == sorted(shares) and shares[0] == 0.0 and shares[-1] > 0.3
    diagonal = pd.DataFrame(np.diag(np.diag(cov.to_numpy())), index=cov.index, columns=cov.columns)
    w = uncertainty_averse_weights(alpha, se, diagonal, confidence=0.5)
    inside = alpha.abs() <= w.attrs["margin"]
    assert inside.any() and (w[inside] == 0.0).all() and (w[~inside] != 0.0).all()


def test_budget_long_only_and_cap_hold_and_stay_optimal():
    for seed in range(4):
        alpha, se, cov = random_problem(seed, n=15)
        w = uncertainty_averse_weights(alpha, se, cov, confidence=0.5, budget=1.0, long_only=True, max_weight=0.25)
        assert w.sum() == pytest.approx(1.0, abs=1e-8) and w.min() >= 0.0 and w.max() <= 0.25 + 1e-12
        assert kkt_violation(w, alpha, w.attrs["margin"], cov, 1.0, multiplier=w.attrs["multiplier"], low=0.0, high=0.25) < 1e-6
        neutral = uncertainty_averse_weights(alpha, se, cov, confidence=0.5, budget=0.0)
        assert neutral.sum() == pytest.approx(0.0, abs=1e-8)
        assert kkt_violation(neutral, alpha, neutral.attrs["margin"], cov, 1.0, multiplier=neutral.attrs["multiplier"]) < 1e-6


def test_weights_match_a_cvxpy_solve():
    cp = pytest.importorskip("cvxpy")
    alpha, se, cov = random_problem(5, n=10)
    w = uncertainty_averse_weights(alpha, se, cov, risk_aversion=1.0, confidence=0.5, budget=1.0, long_only=True)
    x = cp.Variable(10)
    q = w.attrs["margin"].to_numpy()
    problem = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(cov.to_numpy())) - alpha.to_numpy() @ x + q @ cp.abs(x)),
                         [cp.sum(x) == 1.0, x >= 0.0])
    problem.solve()
    ours = float(w.to_numpy() @ cov.to_numpy() @ w.to_numpy() - alpha.to_numpy() @ w.to_numpy() + q @ np.abs(w.to_numpy()))
    assert ours <= problem.value + 1e-7
    np.testing.assert_allclose(w.to_numpy(), x.value, atol=2e-4)


def test_portfolio_inputs_are_checked():
    alpha, se, cov = random_problem(1)
    with pytest.raises(ValueError, match="confidence"):
        uncertainty_averse_weights(alpha, se, cov, confidence=1.0)
    with pytest.raises(ValueError, match="covariance lacks"):
        uncertainty_averse_weights(alpha, se, cov.iloc[:5, :5])
    with pytest.raises(ValueError, match="positive definite"):
        uncertainty_averse_weights(alpha, se, cov * 0.0)
    with pytest.raises(ValueError, match="finite"):
        uncertainty_averse_weights(alpha, se.where(se.index != "s0"), cov)
    with pytest.raises(ValueError, match="budget"):
        uncertainty_averse_weights(alpha, se, cov, budget=1.0, long_only=True, max_weight=0.05)
    reordered = uncertainty_averse_weights(alpha.iloc[::-1], se, cov.iloc[::-1, ::-1])
    np.testing.assert_allclose(reordered.reindex(alpha.index).to_numpy(), uncertainty_averse_weights(alpha, se, cov).to_numpy(), atol=1e-8)


# ------------------------------------------------------------------------------------------ selection
def test_selection_controls_false_discoveries_and_finds_the_real_forecasts():
    rng = np.random.default_rng(21)
    false_share, found = [], []
    for _ in range(200):
        truth = np.r_[np.zeros(80), np.full(20, 0.04)]
        se = np.full(100, 0.01)
        alpha = pd.Series(truth + se * rng.standard_normal(100))
        table = significant_forecasts(alpha, se, level=0.10)
        picked = table["selected"].to_numpy()
        false_share.append(picked[:80].sum() / max(picked.sum(), 1))
        found.append(picked[80:].mean())
    assert np.mean(false_share) <= 0.10 and np.mean(found) > 0.9


def test_selection_columns_alternatives_and_the_stricter_correction():
    alpha = pd.Series([0.05, 0.03, 0.001, -0.04, np.nan, 0.02], index=list("abcdef"))
    se = pd.Series([0.01, 0.01, 0.01, 0.01, 0.01, 0.0], index=list("abcdef"))
    greater = significant_forecasts(alpha, se)
    assert list(greater.columns) == ["t_stat", "p_value", "q_value", "selected"]
    assert greater["selected"].tolist() == [True, True, False, False, False, False]
    assert greater.loc["a", "p_value"] == pytest.approx(stats.norm.sf(5.0))
    assert np.isnan(greater.loc["e", "q_value"]) and np.isnan(greater.loc["f", "t_stat"])
    assert significant_forecasts(alpha, se, alternative="less")["selected"].tolist() == [False, False, False, True, False, False]
    assert significant_forecasts(alpha, se, alternative="two-sided")["selected"].tolist() == [True, True, False, True, False, False]
    by = significant_forecasts(alpha, se, method="by")
    assert (by["q_value"].dropna() >= greater["q_value"].dropna()).all()
    assert by.loc["a", "q_value"] == pytest.approx(min(1.0, greater.loc["a", "q_value"] * (1 + 1 / 2 + 1 / 3 + 1 / 4)))
    with pytest.raises(ValueError, match="method"):
        significant_forecasts(alpha, se, method="holm")
