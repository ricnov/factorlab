"""
Tests of the covariance forecasts that adapt to the market (`factorlab.risk.dynamic`): the iterated EWMA,
the combination of several of them by recent likelihood (CM-IEWMA, Johansson, Ogut, Pelger, Schmelzer and
Boyd 2023), the overlay that puts such a forecast in the place of the factor covariance of a fitted
`FactorRiskModel`, and the log-likelihood regret.

Each estimator is compared with something that does not share its code: explicit sums and plain loops
for the iterated EWMA, a textbook construction of the paper's weight problem solved by CVXPY for the
combination, a scalar search for the weight solver, the simulated truth for convergence, and the model's
own exposures and specific variances for the overlay. Every forecast is also checked for look-ahead by
replacing all later data. Thresholds are meant to hold for any seed.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
from factorlab.risk import FactorRiskModel, compare_risk_models, evaluate_risk_model, simulate_factor_panel
from factorlab.risk import dynamic
from factorlab.risk.dynamic import (
    PAPER_HALF_LIVES,
    CombinedIEWMA,
    FactorCovarianceOverlay,
    IteratedEWMA,
    log_likelihood_regret,
)

SEED = 7
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------
def simulated_returns(n_dates, n, seed=SEED, rho=0.3, vol=0.01, breaks=()):
    """Normal returns with one correlation `rho` and volatilities around `vol`; `breaks` = [(row, multiple)]."""
    rng = np.random.default_rng(seed)
    corr = np.full((n, n), rho) + (1.0 - rho) * np.eye(n)
    sd = vol * np.exp(0.3 * rng.normal(size=n))
    cov = corr * np.outer(sd, sd)
    x = rng.normal(size=(n_dates, n)) @ np.linalg.cholesky(cov).T
    for row, multiple in breaks:
        x[row:] *= multiple
    frame = pd.DataFrame(x, index=pd.bdate_range("2012-01-02", periods=n_dates), columns=[f"c{i}" for i in range(n)])
    return frame, cov


def direct_iewma(x, vol_half_life, corr_half_life, clip=4.2, min_periods=3, max_stale=10, shrinkage=0.0):
    """
    The iterated EWMA of the module docstring as plain loops over columns, missing values included.
    Returns one covariance (n x n, NaN where a column is not covered) or None per row.
    """
    n_rows, n = x.shape
    bv, bc = 0.5 ** (1.0 / vol_half_life), 0.5 ** (1.0 / corr_half_life)
    S, W, count, idle = [0.0] * n, [0.0] * n, [0] * n, [0] * n
    C = np.zeros((n, n))
    out, last = [], None
    for t in range(n_rows):
        row = x[t]
        if np.isnan(row).all():
            out.append(last)                                   # a row without any return repeats the forecast
            continue
        z, used = [None] * n, [None] * n
        for i in range(n):
            if np.isnan(row[i]):
                idle[i] += 1
                if idle[i] > max_stale and count[i] > 0:       # forgotten
                    S[i], W[i], count[i] = 0.0, 0.0, 0
                    C[i, :], C[:, i] = 0.0, 0.0
                continue
            idle[i] = 0
            used[i] = row[i]
            if S[i] > 0.0:
                sd = math.sqrt(S[i] / W[i])                    # volatility predicted for this row
                z[i] = row[i] / sd if clip is None else min(max(row[i] / sd, -clip), clip)
                if clip is not None and count[i] >= min_periods:
                    used[i] = min(max(row[i], -clip * sd), clip * sd)
        for i in range(n):
            for j in range(n):
                C[i, j] = bc * C[i, j] + (z[i] * z[j] if z[i] is not None and z[j] is not None else 0.0)
        for i in range(n):
            if used[i] is None:
                S[i], W[i] = bv * S[i], bv * W[i]
            else:
                S[i], W[i], count[i] = bv * S[i] + used[i] ** 2, bv * W[i] + 1.0, count[i] + 1
        covered = [i for i in range(n) if count[i] >= min_periods and idle[i] <= max_stale and S[i] > 0.0 and C[i, i] > 0.0]
        last = None
        if covered:
            last = np.full((n, n), np.nan)
            for i in covered:
                for j in covered:
                    corr = 1.0 if i == j else (1.0 - shrinkage) * C[i, j] / math.sqrt(C[i, i] * C[j, j])
                    last[i, j] = math.sqrt(S[i] / W[i]) * math.sqrt(S[j] / W[j]) * corr
        out.append(last)
    return out


def full_covariances(forecaster):
    """Forecast of every row as a (rows, n, n) array, NaN where a column is not covered."""
    n = len(forecaster.assets_)
    out = np.full((len(forecaster.dates_), n, n), np.nan)
    for t, date in enumerate(forecaster.dates_):
        try:
            cov = forecaster.covariance(date)
        except ValueError:
            continue
        pos = forecaster.assets_.get_indexer(cov.index)
        out[t][np.ix_(pos, pos)] = cov.to_numpy()
    return out


def reference_weight_problem(components, returns, t, lookback, groups=()):
    """
    The paper's weight problem for the forecast of row `t`, built the textbook way: for each of the last
    `lookback` rows j, the Cholesky factor of the inverse of each predictor's covariance of row j - 1,
    its diagonal and its product with the return of row j. Returns (A, B): the objective is
    sum(log(A w)) - 0.5 * ||B w||^2.
    """
    dates = returns.index
    A, B = [], []
    for j in range(t - lookback + 1, t + 1):
        r = returns.iloc[j]
        cols = [c for c in components[0].covariance(dates[j - 1]).index if np.isfinite(r[c])]
        for group in groups:
            first = [c for c in cols if c in group][:1]
            cols = [c for c in cols if c not in first]
        d, a = [], []
        for comp in components:
            low = np.linalg.cholesky(np.linalg.inv(comp.covariance(dates[j - 1], cols).to_numpy()))
            d.append(np.diag(low))
            a.append(low.T @ r[cols].to_numpy())
        A.append(np.column_stack(d))
        B.append(np.column_stack(a))
    return np.vstack(A), np.vstack(B)


def cvxpy_weights(A, B):
    """
    The weight problem solved by CVXPY. Each row of A is divided by its mean first: that changes the
    objective by a constant and keeps the solver away from numbers of the order of 100, on which it
    reported an inexact solve on one machine. If the first solver still does, a second one is tried.
    The callers do not rely on the solver's word: they check the optimality conditions themselves.
    """
    cp = pytest.importorskip("cvxpy")
    scaled = A / A.mean(axis=1, keepdims=True)
    w = cp.Variable(A.shape[1])
    problem = cp.Problem(cp.Maximize(cp.sum(cp.log(scaled @ w)) - 0.5 * cp.sum_squares(B @ w)), [w >= 0, cp.sum(w) == 1])
    for solver in (cp.CLARABEL, cp.SCS):
        problem.solve(solver=solver)
        if problem.status == "optimal":
            break
    assert problem.status in ("optimal", "optimal_inaccurate")
    out = np.clip(np.asarray(w.value, dtype=float), 0.0, None)
    return out / out.sum()


def log_likelihood(A, B, w):
    return float(np.log(A @ w).sum() - 0.5 * np.sum((B @ w) ** 2))


def future_replaced(returns, cut, seed=99):
    """The same returns up to row `cut`, different ones (three times as volatile, other gaps) after it."""
    rng = np.random.default_rng(seed)
    other = returns.copy()
    block = 0.03 * rng.normal(size=(len(returns) - cut - 1, returns.shape[1]))
    block[rng.random(block.shape) < 0.05] = np.nan
    other.iloc[cut + 1:] = block
    return other


@pytest.fixture(scope="module")
def market():
    return simulate_factor_panel(n_dates=420, n_assets=120, n_industries=4, n_styles=3, seed=11)


@pytest.fixture(scope="module")
def model(market):
    return FactorRiskModel(**MODEL).fit(market[0])


@pytest.fixture(scope="module")
def wide(market):
    return market[0]["ret"].unstack()


@pytest.fixture(scope="module")
def overlay(model):
    return FactorCovarianceOverlay(model)


@pytest.fixture(scope="module")
def late_factor_model(market):
    """A model whose third style has no exposures, and so no factor return, on the first 200 dates."""
    panel = market[0].copy()
    dates = panel.index.get_level_values(0)
    panel.loc[dates < dates.unique()[200], "style2"] = np.nan
    return FactorRiskModel(**MODEL).fit(panel)


# ---------------------------------------------------------------------------------------------------
# Iterated EWMA
# ---------------------------------------------------------------------------------------------------
def test_iterated_ewma_equals_the_explicit_sums_of_its_definition_on_a_tiny_panel():
    x = np.array([
        [0.010, -0.020, 0.005],
        [-0.015, 0.010, 0.012],
        [0.020, 0.030, -0.008],
        [0.004, -0.012, 0.020],
        [-0.030, 0.006, 0.015],
        [0.011, 0.090, -0.004],        # 0.09 is about five predicted volatilities
        [0.007, -0.010, 0.009],
        [-0.012, 0.015, -0.011],
    ])
    hv, hc = 2.0, 4.0
    bv, bc = 0.5 ** (1 / hv), 0.5 ** (1 / hc)
    dates = pd.bdate_range("2024-01-01", periods=len(x))
    frame = pd.DataFrame(x, index=dates, columns=list("abc"))
    fitted = IteratedEWMA(frame, hv, hc, min_periods=5, clip=None)

    def variance(t):                                           # EWMA of squared returns up to row t, weights summing to one
        w = bv ** np.arange(t, -1, -1.0)
        return (w[:, None] * x[: t + 1] ** 2).sum(axis=0) / w.sum()

    for t in range(4, len(x)):
        # each return over the volatility predicted for its day; the first row has none
        z = np.array([x[s] / np.sqrt(variance(s - 1)) for s in range(1, t + 1)])
        w = bc ** np.arange(t - 1, -1, -1.0)
        C = (w[:, None, None] * z[:, :, None] * z[:, None, :]).sum(axis=0)
        corr = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
        expected = corr * np.sqrt(np.outer(variance(t), variance(t)))
        assert np.allclose(fitted.covariance(dates[t]).to_numpy(), expected, rtol=1e-12, atol=0.0)
        assert np.allclose(fitted.volatility_.iloc[t], np.sqrt(variance(t)), rtol=1e-12, atol=0.0)
    # the first forecast is made on the row of the min_periods-th return
    assert fitted.first_date() == dates[4] and fitted.volatility_.iloc[:4].isna().all().all()
    with pytest.raises(ValueError, match="No covariance forecast on 2024-01-04"):
        fitted.covariance(dates[3])

    # with a clip of 1.5 the standardized returns are bounded, and from the 5th return on the return that
    # updates the volatility is too: the plain loop is the reference
    clipped = IteratedEWMA(frame, hv, hc, min_periods=5, clip=1.5)
    assert np.abs(x[5, 1]) > 4.0 * clipped.volatility_.iloc[4, 1]
    loop = direct_iewma(x, hv, hc, clip=1.5, min_periods=5)
    for t in range(4, len(x)):
        assert np.allclose(clipped.covariance(dates[t]).to_numpy(), loop[t], rtol=1e-12, atol=0.0)
    assert clipped.volatility_.iloc[5, 1] < 0.6 * fitted.volatility_.iloc[5, 1]
    assert clipped.volatility_.iloc[5, 1] == pytest.approx(
        clipped.volatility_.iloc[4, 1] * math.sqrt((bv * (1 - bv ** 5) + 1.5 ** 2 * (1 - bv)) / (1 - bv ** 6)), rel=1e-12)


def test_iterated_ewma_with_gaps_late_and_ended_columns_equals_a_direct_loop():
    rng = np.random.default_rng(SEED)
    x = 0.01 * rng.standard_t(4, size=(160, 5))
    x[:40, 3] = np.nan                    # a column that starts late
    x[100:, 1] = np.nan                   # one that ends
    x[60:75, 2] = np.nan                  # one that stops for longer than max_stale and comes back
    x[rng.random(x.shape) < 0.04] = np.nan
    x[50] = np.nan                        # a row without any return
    dates = pd.bdate_range("2020-01-01", periods=len(x))
    frame = pd.DataFrame(x, index=dates, columns=list("abcde"))
    for clip, shrinkage in ((4.2, 0.0), (2.0, 0.2), (None, 0.0)):
        fitted = IteratedEWMA(frame, 10, 20, min_periods=12, clip=clip, shrinkage=shrinkage, max_stale=6)
        loop = direct_iewma(x, 10, 20, clip=clip, min_periods=12, max_stale=6, shrinkage=shrinkage)
        got = full_covariances(fitted)
        for t in range(len(x)):
            if loop[t] is None:
                assert np.isnan(got[t]).all()
            else:
                assert np.allclose(got[t], loop[t], rtol=1e-10, atol=0.0, equal_nan=True)
    assert np.allclose(got[50], got[49], equal_nan=True)


def test_iterated_ewma_converges_to_a_constant_covariance_and_finds_no_correlation_in_noise():
    returns, truth = simulated_returns(3000, 6, rho=0.4)
    fitted = IteratedEWMA(returns, vol_half_life=125, corr_half_life=250)
    cov = fitted.covariance(returns.index[-1]).to_numpy()
    sd, true_sd = np.sqrt(np.diag(cov)), np.sqrt(np.diag(truth))
    # about 360 effective observations behind a variance and 720 behind a correlation
    assert np.allclose(sd, true_sd, rtol=0.2)
    assert np.abs(cov / np.outer(sd, sd) - truth / np.outer(true_sd, true_sd)).max() < 0.15
    assert np.allclose(fitted.volatility_.iloc[-1], sd)

    noise, _ = simulated_returns(3000, 6, rho=0.0, seed=SEED + 1)
    corr = IteratedEWMA(noise, 125, 250).covariance(noise.index[-1]).to_numpy()
    corr = corr / np.sqrt(np.outer(np.diag(corr), np.diag(corr)))
    assert np.abs(corr - np.eye(6)).max() < 0.15


def test_forecasts_scale_with_the_columns_and_the_weights_do_not_change():
    returns, _ = simulated_returns(400, 5, breaks=[(250, 2.5)])
    returns.iloc[::17, 2] = np.nan
    scale = np.array([1.0, 100.0, 0.01, 3.0, 0.5])
    kinds = (lambda r: IteratedEWMA(r, 21, 63, min_periods=30), lambda r: CombinedIEWMA(r, "factors", min_periods=30))
    for make in kinds:
        one, two = make(returns), make(returns * scale)
        a, b = full_covariances(one), full_covariances(two)
        assert np.isfinite(a).any()
        assert np.allclose(b, a * np.outer(scale, scale), rtol=1e-8, atol=0.0, equal_nan=True)
        if hasattr(one, "weights_"):
            assert np.allclose(one.weights_, two.weights_, atol=1e-6, equal_nan=True)


def test_forecasts_are_positive_definite_whatever_the_pattern_of_missing_values():
    rng = np.random.default_rng(SEED)
    returns, _ = simulated_returns(500, 8, rho=0.6)
    values = returns.to_numpy().copy()
    values[rng.random(values.shape) < 0.15] = np.nan          # gaps everywhere
    values[:200, 5] = np.nan
    values[:330, 6] = np.nan
    values[380:, 0] = np.nan
    gappy = pd.DataFrame(values, index=returns.index, columns=returns.columns)
    for fitted in (IteratedEWMA(gappy, 21, 63, min_periods=40), CombinedIEWMA(gappy, "factors", min_periods=40)):
        n_matrices = 0
        for cov in full_covariances(fitted):
            keep = np.isfinite(np.diag(cov))
            if keep.any():
                block = cov[np.ix_(keep, keep)]
                assert np.isfinite(block).all() and np.allclose(block, block.T, rtol=1e-12, atol=0.0)
                assert np.linalg.eigvalsh(block / np.sqrt(np.outer(np.diag(block), np.diag(block)))).min() > 1e-8
                n_matrices += 1
        assert n_matrices > 300


def test_iterated_ewma_uses_no_later_data():
    returns, _ = simulated_returns(300, 5)
    returns.iloc[:60, 4] = np.nan
    cut = 180
    one = IteratedEWMA(returns, 21, 63, min_periods=30)
    two = IteratedEWMA(future_replaced(returns, cut), 21, 63, min_periods=30)
    assert np.allclose(one.volatility_.iloc[: cut + 1], two.volatility_.iloc[: cut + 1], rtol=1e-12, atol=0.0, equal_nan=True)
    assert np.allclose(full_covariances(one)[: cut + 1], full_covariances(two)[: cut + 1], rtol=1e-12, atol=0.0, equal_nan=True)
    assert not np.allclose(one.volatility_.iloc[cut + 5], two.volatility_.iloc[cut + 5], rtol=1e-3)
    # a forecast as of a date between two rows, or after the last one, is the forecast of the row before
    date = returns.index[cut]
    assert one.covariance(date + pd.Timedelta(hours=12)).equals(one.covariance(date))
    assert one.covariance("2100-01-01").equals(one.covariance(returns.index[-1]))


def test_a_column_is_covered_from_its_min_periods_th_return_and_on_missing_decides():
    returns, _ = simulated_returns(200, 4)
    returns.iloc[:50, 3] = np.nan                              # c3 starts on row 50
    fitted = IteratedEWMA(returns, 10, 21, min_periods=30)
    dates = returns.index
    assert fitted.min_periods_ == 30 and IteratedEWMA(returns).min_periods_ == 60
    assert fitted.first_date() == dates[29]
    assert list(fitted.covariance(dates[78]).index) == ["c0", "c1", "c2"]          # 29 returns of c3
    assert list(fitted.covariance(dates[79]).index) == ["c0", "c1", "c2", "c3"]    # 30
    assert fitted.volatility_["c3"].first_valid_index() == dates[79]
    with pytest.raises(KeyError, match="no forecast on 2012-04-19"):
        fitted.covariance(dates[78], ["c3", "c0"])
    with pytest.raises(KeyError, match="unknown"):
        fitted.covariance(dates[150], ["c0", "nobody"])
    kept = fitted.covariance(dates[78], ["c3", "c2", "nobody", "c0"], on_missing="drop")
    assert list(kept.index) == ["c2", "c0"] and list(kept.columns) == ["c2", "c0"]
    assert kept.loc["c2", "c0"] == fitted.covariance(dates[78]).loc["c0", "c2"]
    assert fitted.covariance(dates[78], ["c3"], on_missing="drop").shape == (0, 0)
    with pytest.raises(ValueError, match="before the first row"):
        fitted.covariance("2000-01-01")
    with pytest.raises(ValueError, match="No covariance forecast on 2012-01-03"):
        fitted.covariance(dates[1])
    with pytest.raises(ValueError, match="on_missing must be"):
        fitted.covariance(dates[100], on_missing="ignore")
    # the input is left as it was, whatever its order
    shuffled = returns.iloc[::-1]
    copy = shuffled.copy()
    again = IteratedEWMA(min_periods=30, vol_half_life=10, corr_half_life=21).fit(shuffled)
    assert shuffled.equals(copy) and again.volatility_.equals(fitted.volatility_)


def test_a_column_without_returns_is_dropped_after_max_stale_rows_and_starts_again_as_new():
    returns, _ = simulated_returns(260, 4)
    returns.iloc[100:130, 1] = np.nan                          # c1 stops for 30 rows
    returns.iloc[200:, 2] = np.nan                             # c2 ends
    fitted = IteratedEWMA(returns, 10, 21, min_periods=25, max_stale=5)
    vol = fitted.volatility_
    # covered with the volatility of its last return while the gap is at most max_stale rows
    assert vol["c1"].iloc[100:105].notna().all() and np.allclose(vol["c1"].iloc[100:105], vol["c1"].iloc[99])
    assert vol["c1"].iloc[105:154].isna().all()               # forgotten, then 25 new returns needed
    assert vol["c1"].iloc[154:].notna().all()
    assert vol["c2"].iloc[205:].isna().all() and vol["c0"].notna().iloc[24:].all()
    # the others carry on: their forecast is the one of a panel that never had the column
    without = IteratedEWMA(returns.drop(columns="c2"), 10, 21, min_periods=25, max_stale=5)
    last = returns.index[-1]
    assert np.allclose(fitted.covariance(last).loc[["c0", "c3"], ["c0", "c3"]], without.covariance(last).loc[["c0", "c3"], ["c0", "c3"]],
                       rtol=1e-12, atol=0.0)
    # a missing return is not a zero: the variance is the one of the returns that exist
    sparse = returns[["c0"]].copy()
    sparse.iloc[1::2] = np.nan
    dense = sparse.dropna()
    a = IteratedEWMA(sparse, 10_000, 10_000, min_periods=20, clip=None).volatility_["c0"].iloc[-2]
    assert a == pytest.approx(float(np.sqrt((dense["c0"] ** 2).mean())), rel=0.01)


def test_a_young_column_enters_with_correlations_shrunk_by_the_stated_factor():
    # two columns with a correlation of 0.9; the second starts 80 rows before the end
    rng = np.random.default_rng(SEED)
    half_life, young = 80.0, 80
    ratios = []
    for k in range(20):
        base = rng.normal(size=1500)
        x = np.column_stack([base, 0.9 * base + math.sqrt(1 - 0.81) * rng.normal(size=1500)]) * 0.01
        x[: 1500 - young, 1] = np.nan
        frame = pd.DataFrame(x, index=pd.bdate_range("2015-01-01", periods=1500), columns=["old", "young"])
        cov = IteratedEWMA(frame, 40, half_life, min_periods=20).covariance(frame.index[-1]).to_numpy()
        ratios.append(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]) / 0.9)
    # weight of the common rows over the geometric mean of the two columns' weights: sqrt(1 - 2^(-m / H))
    expected = math.sqrt(1.0 - 0.5 ** ((young - 1) / half_life))
    assert expected == pytest.approx(0.70, abs=0.01)
    assert np.mean(ratios) == pytest.approx(expected, abs=0.05)


def test_a_panel_wider_than_its_history_is_an_error_unless_shrinkage_is_set():
    returns, _ = simulated_returns(60, 30)
    with pytest.raises(ValueError, match="not positive definite on 2012-01-13.*shrinkage.*FactorCovarianceOverlay"):
        IteratedEWMA(returns, 10, 21, min_periods=10)
    with pytest.raises(ValueError, match="correlation matrix of the 30 covered columns is not positive definite"):
        CombinedIEWMA(returns, [(5, 10), (10, 21)], min_periods=10)
    # two columns that are the same series
    twin = returns.iloc[:, :3].assign(copy=returns.iloc[:, 0])
    with pytest.raises(ValueError, match="not positive definite"):
        IteratedEWMA(twin, 10, 21, min_periods=10)
    for fitted in (IteratedEWMA(returns, 10, 21, min_periods=10, shrinkage=0.2),
                   CombinedIEWMA(returns, [(5, 10), (10, 21)], min_periods=10, shrinkage=[0.2, 0.3])):
        cov = fitted.covariance(returns.index[12]).to_numpy()
        assert cov.shape == (30, 30) and np.linalg.eigvalsh(cov).min() > 0.0
    # shrinkage keeps the variances and scales the correlations
    plain = IteratedEWMA(returns.iloc[:, :4], 10, 21, min_periods=10).covariance(returns.index[-1]).to_numpy()
    shrunk = IteratedEWMA(returns.iloc[:, :4], 10, 21, min_periods=10, shrinkage=0.25).covariance(returns.index[-1]).to_numpy()
    assert np.allclose(np.diag(shrunk), np.diag(plain)) and np.allclose(shrunk[0, 1:], 0.75 * plain[0, 1:])


# ---------------------------------------------------------------------------------------------------
# The weights of the combination
# ---------------------------------------------------------------------------------------------------
def test_weight_solver_equals_a_scalar_search_for_two_predictors_and_slsqp_for_more():
    rng = np.random.default_rng(SEED)
    corner = 0
    for trial in range(60):
        rows = int(rng.integers(3, 80))
        spread = np.exp(rng.normal(size=2) * rng.choice([0.02, 0.3, 1.0]))
        A = 100.0 * np.exp(0.3 * rng.normal(size=(rows, 1))) * spread * np.exp(0.05 * rng.normal(size=(rows, 2)))
        B = rng.normal(size=(rows, 1)) * spread * (1.0 + 0.1 * rng.normal(size=(rows, 2)))
        w, done = dynamic._likelihood_weights(A, B.T @ B, None)
        best = optimize.minimize_scalar(lambda v: -log_likelihood(A, B, np.array([v, 1.0 - v])), bounds=(0.0, 1.0),
                                        method="bounded", options={"xatol": 1e-10})
        ends = [log_likelihood(A, B, np.array([1.0, 0.0])), log_likelihood(A, B, np.array([0.0, 1.0]))]
        best_value = max(-best.fun, *ends)
        assert done and w.min() >= 0.0 and w.sum() == pytest.approx(1.0, abs=1e-12)
        assert log_likelihood(A, B, w) >= best_value - 1e-8 * (1.0 + abs(best_value))
        if max(ends) < -best.fun - 1e-6:                      # an interior optimum: the weight itself is pinned down
            assert w[0] == pytest.approx(best.x, abs=1e-4)
        else:
            corner += 1
            assert w.max() > 1.0 - 1e-4
    assert 5 < corner < 55                                     # both kinds of solution were tested

    for trial in range(40):
        k, rows = int(rng.integers(3, 8)), int(rng.integers(20, 300))
        spread = np.exp(0.2 * rng.normal(size=k))
        A = 100.0 * np.exp(0.3 * rng.normal(size=(rows, 1))) * spread * np.exp(0.05 * rng.normal(size=(rows, k)))
        B = rng.normal(size=(rows, 1)) * spread * (1.0 + 0.1 * rng.normal(size=(rows, k)))
        start = rng.dirichlet(np.ones(k)) if trial % 2 else None
        w, done = dynamic._likelihood_weights(A, B.T @ B, start)
        other = dynamic._likelihood_weights_slsqp(A, B.T @ B, np.full(k, 1.0 / k))
        assert done and w.min() >= 0.0 and w.sum() == pytest.approx(1.0, abs=1e-12)
        assert log_likelihood(A, B, w) >= log_likelihood(A, B, other) - 1e-7
        # Karush-Kuhn-Tucker: the gradient is equal on the weights in use and no larger on the others
        grad = A.T @ (1.0 / (A @ w)) - B.T @ (B @ w)
        level = grad[w > 0].mean()
        assert np.allclose(grad[w > 0], level, atol=1e-3 * (1.0 + abs(level))) and (grad[w == 0] <= level + 1e-6 * (1.0 + abs(level))).all()
    # one predictor, and two that are the same
    assert dynamic._likelihood_weights(A[:, :1], (B.T @ B)[:1, :1], None)[0].tolist() == [1.0]
    w, done = dynamic._likelihood_weights(A[:, [0, 0]], (B.T @ B)[np.ix_([0, 0], [0, 0])], None)
    assert done and w.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------------
# Combined multiple iterated EWMAs
# ---------------------------------------------------------------------------------------------------
PAIRS = [(5, 10), (10, 21), (21, 63), (63, 125)]
KKT_TOLERANCE = 1e-9          # the weights of the fitted predictors meet the conditions to 3e-14 on the cases below


def _weight_kkt_violation(A, P, w):
    """Largest violation of the optimality conditions of the weight problem, relative to the multiplier."""
    gradient = P @ w - A.T @ (1.0 / (A @ w))
    nu = float(w @ gradient)                                   # the gradient is nu on the support, >= nu elsewhere
    return max(float(np.max(nu - gradient)), float(np.max(np.abs(gradient[w > 0.0] - nu)))) / (1.0 + abs(nu))


def test_weight_solver_brings_in_a_predictor_that_is_nearly_a_mixture_of_two_in_use():
    """The half-life between two in use: almost no curvature along the direction in which they make room for it."""
    rng = np.random.default_rng(106)
    rows = 60
    a1 = 80.0 + 10.0 * rng.random(rows)
    a3 = a1 * (1.15 + 0.05 * rng.random(rows))
    b1 = 0.9 * rng.normal(size=rows)
    b3 = 1.2 * b1 + 0.05 * rng.normal(size=rows)
    a2 = 0.5 * (a1 + a3) * (1.0 + 2e-4 * rng.normal(size=rows))
    b2 = 0.5 * (b1 + b3) + 2e-4 * rng.normal(size=rows)
    A, B = np.column_stack([a1, a2, a3]), np.column_stack([b1, b2, b3])
    P = B.T @ B
    w, done = dynamic._likelihood_weights(A, P, np.array([0.5, 0.0, 0.5]))
    assert done and w.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(w, [0.0, 0.7821, 0.2179], atol=2e-3)       # the optimum (CVXPY); it used to stay at [0.39, 0, 0.61]
    assert _weight_kkt_violation(A, P, w) < 1e-9
    assert _weight_kkt_violation(A, P, np.array([0.391, 0.0, 0.609])) > 1e-7
    other = dynamic._likelihood_weights_slsqp(A, P, np.full(3, 1.0 / 3.0))
    assert dynamic._objective(A, P, w) <= dynamic._objective(A, P, other) + 1e-9
    # many problems with near-mixtures, sparse starts and dust in the start: the conditions hold whenever it says so
    for _ in range(600):
        k, rows = int(rng.integers(2, 7)), int(rng.integers(5, 40))
        base = 50.0 + 50.0 * rng.random(rows)
        A = np.column_stack([base * (1.0 + 0.3 * rng.random()) * (1.0 + 10.0 ** rng.uniform(-5, -1) * rng.normal(size=rows)) for _ in range(k)])
        core = rng.normal(size=rows)
        B = np.column_stack([core * (0.8 + 0.6 * rng.random()) + 10.0 ** rng.uniform(-4, -0.5) * rng.normal(size=rows) for _ in range(k)])
        if k >= 3 and rng.random() < 0.5:
            A[:, 1] = 0.5 * (A[:, 0] + A[:, 2]) * (1.0 + 1e-4 * rng.normal(size=rows))
            B[:, 1] = 0.5 * (B[:, 0] + B[:, 2]) + 1e-4 * rng.normal(size=rows)
        P = B.T @ B
        start = rng.dirichlet(np.ones(k)) * (rng.random(k) < 0.6)
        start[rng.random(k) < 0.2] = 1e-13                       # below the size at which a weight counts as zero
        w, done = dynamic._likelihood_weights(A, P, start if start.sum() > 1e-6 else None)
        assert done and w.sum() == pytest.approx(1.0, abs=1e-12)
        assert not np.any((w > 0.0) & (w <= dynamic._WEIGHT_ZERO))
        assert _weight_kkt_violation(A, P, w) < 1e-8


def test_a_missing_date_is_an_error_and_not_the_last_row(model):
    idx = pd.bdate_range("2020-01-01", periods=120)
    x = pd.DataFrame(0.01 * np.random.default_rng(0).normal(size=(120, 3)), index=idx, columns=list("abc"))
    numbered = x.reset_index(drop=True)
    for forecaster in (IteratedEWMA(x, 10, 21), CombinedIEWMA(x, half_lives=[(5, 10), (21, 63)])):
        for missing in (None, pd.NaT, np.datetime64("NaT", "ns"), float("nan")):
            with pytest.raises(ValueError, match="date is missing"):
                forecaster.covariance(missing)
        assert forecaster.covariance(idx[-1]).shape == (3, 3)
    with pytest.raises(ValueError, match="date is missing"):
        IteratedEWMA(numbered, 10, 21).covariance(float("nan"))
    overlay = FactorCovarianceOverlay(model)
    for missing in (None, pd.NaT):
        with pytest.raises(ValueError, match="date is missing"):
            overlay.covariance(missing)
        with pytest.raises(ValueError, match="date is missing"):
            overlay.factor_covariance(missing)


@pytest.fixture(scope="module")
def combined_case():
    returns, _ = simulated_returns(420, 6, breaks=[(300, 2.5)])
    returns.iloc[:90, 5] = np.nan                              # a late column
    returns.iloc[[150, 151, 320], 1] = np.nan                 # days on which a covered column has no return
    fitted = CombinedIEWMA(returns, PAIRS, lookback=8, min_periods=30)
    components = [IteratedEWMA(returns, hv, hc, min_periods=30) for hv, hc in PAIRS]
    return returns, fitted, components


def test_combined_weights_are_on_the_simplex_and_equal_until_the_lookback_is_full(combined_case):
    returns, fitted, _ = combined_case
    w = fitted.weights_
    assert list(w.columns) == ["5/10", "10/21", "21/63", "63/125"] and fitted.half_lives_ == tuple((float(a), float(b)) for a, b in PAIRS)
    assert w.iloc[:29].isna().all().all() and w.iloc[29:].notna().all().all()
    assert (w.iloc[29:].to_numpy() >= 0.0).all() and np.allclose(w.iloc[29:].sum(axis=1), 1.0, atol=1e-12)
    # the first forecast is on row 29; rows 30 to 37 are the first 8 that can be scored
    assert np.allclose(w.iloc[29:37], 0.25) and not np.allclose(w.iloc[37], 0.25)
    assert fitted.solver_fallbacks_ == 0
    assert np.allclose(fitted.effective_half_life().iloc[29:], w.iloc[29:].to_numpy() @ np.array([10.0, 21.0, 63.0, 125.0]))
    assert fitted.volatility_.iloc[29:, :5].notna().all().all() and fitted.volatility_["c5"].first_valid_index() == returns.index[119]


def test_combined_weights_match_a_cvxpy_solve_of_the_papers_problem_built_from_scratch(combined_case):
    returns, fitted, components = combined_case
    # 152 and 153: the window holds days on which c1 has no return; 125: c5 was covered a few days before
    for t in (60, 125, 152, 153, 250, 305, 322, 419):
        A, B = reference_weight_problem(components, returns, t, lookback=8)
        ours = fitted.weights_.iloc[t].to_numpy()
        theirs = cvxpy_weights(A, B)
        assert log_likelihood(A, B, ours) >= log_likelihood(A, B, theirs) - 1e-6
        assert np.allclose(ours, theirs, atol=2e-3)
        assert _weight_kkt_violation(A, B.T @ B, ours) < KKT_TOLERANCE      # optimal whatever the reference solver says
        # and the forecast is the inverse of L L' with L the weighted sum of the predictors' Cholesky factors
        date = returns.index[t]
        low = sum(wk * np.linalg.cholesky(np.linalg.inv(c.covariance(date).to_numpy())) for wk, c in zip(ours, components))
        assert np.allclose(fitted.covariance(date).to_numpy(), np.linalg.inv(low @ low.T), rtol=1e-8, atol=0.0)
    # the problems of these days are not all solved at a corner
    interior = [(fitted.weights_.iloc[t] > 1e-6).sum() for t in range(40, 420)]
    assert np.mean(np.array(interior) > 1) > 0.3


def test_combined_weights_move_to_the_fast_predictors_after_a_volatility_break_and_rest_on_the_slow_ones_when_calm():
    for seed in (SEED, SEED + 1):
        returns, _ = simulated_returns(1300, 10, seed=seed, breaks=[(1000, 3.0)])
        fitted = CombinedIEWMA(returns)                       # 10/21, 21/63, 63/125, 125/250, 250/500
        w, life = fitted.weights_, fitted.effective_half_life()
        calm, after = w.iloc[500:1000], w.iloc[1003:1025]
        assert calm[["125/250", "250/500"]].sum(axis=1).mean() > 0.6
        assert calm[["10/21", "21/63"]].sum(axis=1).mean() < 0.3
        assert after[["10/21", "21/63"]].sum(axis=1).mean() > 0.7
        assert life.iloc[1003:1025].mean() < 0.4 * life.iloc[500:1000].mean()
        # and the forecast follows: a month after the break the volatility is close to three times what it was
        ratio = fitted.volatility_.iloc[1021] / fitted.volatility_.iloc[999]
        slow = IteratedEWMA(returns, 250, 500)
        assert 2.2 < ratio.median() < 3.6 and (slow.volatility_.iloc[1021] / slow.volatility_.iloc[999]).median() < 1.5


def test_combined_with_one_pair_is_the_iterated_ewma():
    returns, _ = simulated_returns(300, 5)
    returns.iloc[:70, 0] = np.nan
    returns.iloc[::13, 3] = np.nan
    one = CombinedIEWMA(returns, [(21, 63)], min_periods=40)
    plain = IteratedEWMA(returns, 21, 63, min_periods=40)
    assert np.allclose(full_covariances(one), full_covariances(plain), rtol=1e-9, atol=0.0, equal_nan=True)
    assert (one.weights_.dropna() == 1.0).all().all() and one.weights_.notna().sum().iloc[0] == 300 - 39


def test_combined_uses_no_later_data(combined_case):
    returns, fitted, _ = combined_case
    cut = 310                                                  # ten rows after the break in volatility
    other = CombinedIEWMA(future_replaced(returns, cut), PAIRS, lookback=8, min_periods=30)
    assert np.allclose(fitted.weights_.iloc[: cut + 1], other.weights_.iloc[: cut + 1], rtol=1e-12, atol=0.0, equal_nan=True)
    assert np.allclose(full_covariances(fitted)[: cut + 1], full_covariances(other)[: cut + 1], rtol=1e-12, atol=0.0, equal_nan=True)
    assert not np.allclose(fitted.volatility_.iloc[cut + 5], other.volatility_.iloc[cut + 5], rtol=1e-3)


def test_a_constrained_group_keeps_one_of_its_columns_out_of_the_likelihood():
    # four free columns and a fifth that is minus a slowly changing weighted sum of three of them
    rng = np.random.default_rng(SEED)
    returns, _ = simulated_returns(500, 4, rho=0.2)
    share = np.abs(1.0 + 0.3 * np.cumsum(rng.normal(size=(500, 3)), axis=0) / np.sqrt(500))
    returns["c4"] = -(returns[["c0", "c1", "c2"]].to_numpy() * share).sum(axis=1)
    group = ["c0", "c1", "c2", "c4"]
    fitted = CombinedIEWMA(returns, PAIRS, min_periods=40, constrained_groups=[group])
    free = CombinedIEWMA(returns, PAIRS, min_periods=40)
    components = [IteratedEWMA(returns, hv, hc, min_periods=40) for hv, hc in PAIRS]
    for t in (80, 300, 499):
        A, B = reference_weight_problem(components, returns, t, lookback=10, groups=[group])
        assert A.shape[0] == 10 * 4                            # c0 is left out on each of the ten days
        assert np.allclose(fitted.weights_.iloc[t], cvxpy_weights(A, B), atol=2e-3)
    # all five columns are forecast either way; only the weights differ
    assert fitted.covariance(returns.index[-1]).shape == (5, 5)
    assert fitted.volatility_.notna().equals(free.volatility_.notna())
    assert not np.allclose(fitted.weights_.iloc[60:], free.weights_.iloc[60:], atol=0.05)


def test_the_solver_fallback_is_used_and_reported_when_newton_stops_early(monkeypatch):
    returns, _ = simulated_returns(120, 4)
    good = CombinedIEWMA(returns, [(5, 10), (21, 63)], min_periods=30)
    monkeypatch.setattr(dynamic, "_NEWTON_MAX_ITER", 0)
    with pytest.warns(RuntimeWarning, match="iteration limit on 81 date"):
        forced = CombinedIEWMA(returns, [(5, 10), (21, 63)], min_periods=30)
    assert forced.solver_fallbacks_ == 81 and good.solver_fallbacks_ == 0
    assert np.allclose(forced.weights_, good.weights_, atol=1e-4, equal_nan=True)


# ---------------------------------------------------------------------------------------------------
# Bad arguments
# ---------------------------------------------------------------------------------------------------
def test_bad_arguments_are_named():
    returns, _ = simulated_returns(80, 3)
    with pytest.raises(ValueError, match="vol_half_life must be a positive number of bars, got 0"):
        IteratedEWMA(vol_half_life=0)
    with pytest.raises(TypeError, match="corr_half_life must be a number"):
        IteratedEWMA(corr_half_life="slow")
    with pytest.raises(ValueError, match="min_periods must be an integer >= 2"):
        IteratedEWMA(min_periods=1)
    with pytest.raises(ValueError, match="clip must be a positive number"):
        IteratedEWMA(clip=-4.2)
    with pytest.raises(ValueError, match=r"shrinkage must be in \[0, 1\], got 1.5"):
        IteratedEWMA(shrinkage=1.5)
    with pytest.raises(ValueError, match="max_stale must be an integer >= 0"):
        CombinedIEWMA(max_stale=-1)
    with pytest.raises(ValueError, match="half_lives must be one of"):
        CombinedIEWMA(half_lives="bonds")
    with pytest.raises(ValueError, match="non-empty list of"):
        CombinedIEWMA(half_lives=[(10, 21, 63)])
    with pytest.raises(ValueError, match="same pair twice"):
        CombinedIEWMA(half_lives=[(10, 21), (10, 21)])
    with pytest.raises(ValueError, match="H_cor must be a positive number"):
        CombinedIEWMA(half_lives=[(10, -21)])
    with pytest.raises(ValueError, match="lookback must be an integer >= 1, got 0"):
        CombinedIEWMA(lookback=0)
    with pytest.raises(ValueError, match="one per predictor \\(5\\), got 2 values"):
        CombinedIEWMA(shrinkage=[0.1, 0.1])
    with pytest.raises(ValueError, match="without a column in two of them"):
        CombinedIEWMA(constrained_groups=[["c0", "c1"], ["c1", "c2"]])
    with pytest.raises(TypeError, match="list of lists of column names"):
        CombinedIEWMA(constrained_groups=["c0", "c1"])
    with pytest.raises(ValueError, match="columns that returns does not have: \\['zz'\\]"):
        CombinedIEWMA(returns, min_periods=20, constrained_groups=[["c0", "zz"]])
    with pytest.raises(TypeError, match="wide DataFrame"):
        IteratedEWMA(returns["c0"])
    with pytest.raises(TypeError, match="wide DataFrame"):
        CombinedIEWMA(returns.stack().to_frame("ret"))
    with pytest.raises(ValueError, match="repeated column names: \\['c0'\\]"):
        IteratedEWMA(pd.concat([returns, returns[["c0"]]], axis=1))
    with pytest.raises(ValueError, match="repeated dates"):
        IteratedEWMA(pd.concat([returns, returns.iloc[:2]]))
    with pytest.raises(ValueError, match="returns is empty"):
        IteratedEWMA(returns.iloc[:0])
    with pytest.raises(TypeError, match="numbers only"):
        IteratedEWMA(returns.assign(c0="x"))
    for unfitted in (IteratedEWMA(), CombinedIEWMA()):
        with pytest.raises(RuntimeError, match="has no returns yet"):
            unfitted.covariance(returns.index[-1])
        with pytest.raises(RuntimeError, match="has no returns yet"):
            unfitted.first_date()
    with pytest.raises(ValueError, match="No column reaches 60 returns"):
        IteratedEWMA(returns.iloc[:40]).first_date()
    # values that are not finite are missing values, and a column of zeros has no forecast
    odd = returns.copy()
    odd.iloc[5, 0] = np.inf
    odd["flat"] = 0.0
    fitted = IteratedEWMA(odd, 10, 21, min_periods=20)
    assert fitted.volatility_["flat"].isna().all() and fitted.volatility_["c0"].first_valid_index() == returns.index[20]
    assert PAPER_HALF_LIVES["stocks"] == ((10, 21), (21, 63), (63, 125), (125, 250), (250, 500))
    assert CombinedIEWMA().half_lives_ == PAPER_HALF_LIVES["stocks"] and CombinedIEWMA().lookback == 10


# ---------------------------------------------------------------------------------------------------
# With the scorecard of the library
# ---------------------------------------------------------------------------------------------------
def test_the_forecasters_run_through_the_risk_model_scorecard():
    # volatility triples on row 400 and falls back on row 520
    returns, truth = simulated_returns(700, 12, rho=0.4, breaks=[(400, 3.0), (520, 1.0 / 3.0)])
    models = {
        "slow": IteratedEWMA(returns, 250, 500),
        "iewma": IteratedEWMA(returns, 21, 63),
        "combined": CombinedIEWMA(returns),
    }
    table = compare_risk_models(models, returns, baseline="slow", start=returns.index[200], n_random=30)
    assert set(table.index.get_level_values(0)) == set(models)
    for name in models:
        card = table.loc[name]
        assert card.loc["equal_weight", "n_obs"] == 499
        assert {"equal_weight", "random_long_only", "random_long_short", "min_variance"} <= set(card.index)
    # the slow forecast misses the episode: it is the worst by far (t-statistics of -3 to -5 over ten seeds)
    for test in ("equal_weight", "random_long_only", "min_variance"):
        assert table.loc[("combined", test), "qlike"] < table.loc[("slow", test), "qlike"]
        assert table.loc[("combined", test), "qlike_t"] < -2.0
    assert 0.9 < table.loc[("combined", "random_long_only"), "bias"] < 1.15 < table.loc[("slow", "random_long_only"), "bias"]
    # dates before the first forecast are skipped, not scored with something else
    early = evaluate_risk_model(models["combined"], returns, end=returns.index[80], n_random=5)
    assert early.loc["equal_weight", "n_obs"] == 80 - 59 + 1


# ---------------------------------------------------------------------------------------------------
# The overlay on a factor model
# ---------------------------------------------------------------------------------------------------
def test_overlay_covariance_is_the_models_exposures_and_specific_variances_around_the_new_factor_covariance(model, overlay, wide):
    date = wide.index[300]
    B, F, d = overlay.factor_structure(date)
    B0, F0, d0 = model.factor_structure(date)
    assert B.equals(B0) and d.equals(d0)
    assert isinstance(F, pd.DataFrame) and list(F.index) == list(F0.index) == list(F.columns) and isinstance(d, pd.Series)
    assert F.shape == F0.shape and not np.allclose(F, F0, rtol=1e-3)
    assert F.equals(overlay.factor_covariance(date))
    expected = B0.to_numpy() @ F.to_numpy() @ B0.to_numpy().T + np.diag(d0.to_numpy())
    cov = overlay.covariance(date)
    assert cov.index.equals(model.covariance(date).index) and np.allclose(cov.to_numpy(), expected, rtol=1e-12, atol=0.0)
    assert np.linalg.eigvalsh(F.to_numpy()).min() > 0.0
    # a subset of assets, and assets the model does not cover
    some = list(wide.columns[5:25]) + ["nobody"]
    part = overlay.covariance(date, some, on_missing="drop")
    assert list(part.index) == some[:-1] and np.allclose(part, cov.loc[some[:-1], some[:-1]])
    with pytest.raises(KeyError, match="nobody"):
        overlay.covariance(date, some)
    Bs, Fs, ds = overlay.factor_structure(date, some, on_missing="drop")
    assert Bs.equals(model.exposures(date, some[:-1])) and Fs.equals(F) and ds.equals(model.specific_variance(date, some[:-1]))
    # what does not depend on the factor covariance is the model's
    assert overlay.ann_factor == model.ann_factor and overlay.dates_ is model.dates_ and overlay.factors_ == model.factors_
    assert overlay.assets_ is model.assets_ and overlay.factor_groups_ == model.factor_groups_
    assert overlay.pure_factor_portfolios(date).equals(model.pure_factor_portfolios(date))
    assert overlay.exposures(date).equals(B0) and overlay.specific_variance(date).equals(d0)
    assert overlay.first_date() == max(model.first_date(), overlay.forecaster.first_date())
    assert not hasattr(overlay, "precision")
    # the caller may change what it gets
    F.iloc[0, 0] = -1.0
    assert overlay.factor_covariance(date).iloc[0, 0] > 0.0


def test_overlay_default_forecaster_follows_the_paper_and_leaves_one_industry_out_of_the_likelihood(model, overlay):
    forecaster = overlay.forecaster
    assert isinstance(forecaster, CombinedIEWMA) and forecaster.half_lives_ == PAPER_HALF_LIVES["industries"]
    assert forecaster.constrained_groups == [["IND00", "IND01", "IND02", "IND03"]]
    assert forecaster.dates_.equals(model.dates_) and list(forecaster.assets_) == model.factors_
    assert overlay.sampling_error is True                     # as the model: bias_correction is on
    # The capitalization-weighted industry factor returns sum to zero on every date. Scored on all of
    # them, the likelihood is decided by that one direction and the weights go to the fast predictors
    # in a market whose covariance never changes.
    blind = FactorCovarianceOverlay(model, constrained_groups=None).forecaster
    assert blind.constrained_groups == []
    assert blind.effective_half_life().iloc[150:].mean() < 0.6 * forecaster.effective_half_life().iloc[150:].mean()
    assert blind.weights_.iloc[150:, :2].sum(axis=1).mean() > 0.7 > forecaster.weights_.iloc[150:, :2].sum(axis=1).mean()


def test_overlay_takes_the_sampling_error_of_the_factor_returns_out_when_the_model_does(model, overlay, wide):
    raw = FactorCovarianceOverlay(model, sampling_error=False)
    assert np.allclose(raw.forecaster.weights_, overlay.forecaster.weights_, equal_nan=True)
    date = wide.index[300]
    plain = raw.forecaster.covariance(date).reindex(index=model.factors_, columns=model.factors_)
    assert np.allclose(raw.factor_covariance(date), plain, rtol=1e-12, atol=0.0)      # the forecast itself
    # the next bar's estimated factor returns are the true ones plus P e: Var = F + P D P'
    P = model.pure_factor_portfolios(date)
    noise = (P.to_numpy() * model.specific_variance(date, list(P.columns)).to_numpy()) @ P.to_numpy().T
    cleaned = overlay.factor_covariance(date).to_numpy()
    assert np.allclose(cleaned, plain.to_numpy() - noise, rtol=1e-8, atol=1e-18)
    assert (np.diag(cleaned) < np.diag(plain)).all() and np.linalg.eigvalsh(cleaned).min() > 0.0
    # the correction is bounded: no combination of factors loses more than 90% of its variance
    base = plain.to_numpy()
    bounded = dynamic._remove_noise(base, 5.0 * base[:, :1] @ base[:1, :] / base[0, 0] + 0.2 * base)
    ratio = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(base), np.linalg.solve(np.linalg.cholesky(base), bounded).T))
    assert ratio.min() == pytest.approx(0.1) and ratio.max() == pytest.approx(0.8)
    # an estimated factor return carries the specific returns of the stocks behind it. Counted in the
    # factor covariance and again as specific risk, the risk of factor portfolios is over-predicted.
    kwargs = dict(start=wide.index[150], n_random=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with_noise, without = evaluate_risk_model(raw, wide, **kwargs), evaluate_risk_model(overlay, wide, **kwargs)
    # (over seven seeds: bias statistics of 0.83 to 0.91 with the sampling error left in; without it 0.93 to
    # 1.00 for the third of the eigenfactors with most risk and 1.05 to 1.13 for the third with least)
    for row in ("eigenfactors_low", "eigenfactors_high"):
        assert with_noise.loc[row, "bias"] < 0.95 and without.loc[row, "bias"] > with_noise.loc[row, "bias"] + 0.03
    assert abs(without.loc["eigenfactors_high", "bias"] - 1.0) < abs(with_noise.loc["eigenfactors_high", "bias"] - 1.0)
    with pytest.raises(TypeError, match="sampling_error must be True, False or None"):
        FactorCovarianceOverlay(model, sampling_error="yes")


def test_overlay_runs_through_the_scorecard_next_to_the_model(model, overlay, wide):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        table = compare_risk_models({"model": model, "overlay": overlay}, wide, start=wide.index[150], step=2, n_random=20)
    card = table.loc["overlay"]
    assert {"equal_weight", "random_long_only", "random_long_short", "min_variance", "eigenfactors_low", "eigenfactors_high"} <= set(card.index)
    assert card.loc["equal_weight", "n_obs"] == table.loc[("model", "equal_weight"), "n_obs"] == 135
    # a market with a constant covariance: the overlay has nothing to adapt to and must still be calibrated
    assert (card.loc[["equal_weight", "random_long_only", "random_long_short", "min_variance"], "bias"].sub(1.0).abs() < 0.15).all()
    assert 0.85 < table.attrs["precision"].loc["overlay", "mahalanobis_mean"] < 1.15
    # a date has a forecast when the model and the forecaster both have one
    assert overlay.first_date() == model.first_date() == wide.index[60]
    with pytest.raises(ValueError, match="No factor covariance on 2015-03-26"):
        overlay.covariance(wide.index[59])
    patient = FactorCovarianceOverlay(model, min_periods=80)
    assert patient.first_date() == wide.index[80]
    for call in (patient.factor_covariance, patient.covariance, patient.factor_structure):
        with pytest.raises(ValueError, match="forecaster of the factor covariance has no forecast as of 2015-04-10"):
            call(wide.index[70])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        late = evaluate_risk_model(patient, wide, end=wide.index[100], n_random=5)
    assert late.loc["equal_weight", "n_obs"] == 21


def test_constrained_optimizer_accepts_the_overlay_in_the_place_of_the_model(model, overlay, wide):
    date = wide.index[300]
    window = wide.loc[:date].iloc[-5:]
    kwargs = dict(min_weight=-1.0, max_weight=1.0, fully_invested=True)
    opt = ConstrainedMeanVarianceOptimizer(risk_model=overlay, **kwargs)
    assert opt.ann_factor == model.ann_factor
    assert opt.window_size == overlay.dates_.get_loc(overlay.first_date()) + 1
    weights = opt.fit(window).transform(None, None)
    # without alphas it is the minimum-variance portfolio of the overlay's covariance
    cov = overlay.covariance(date, list(weights.index))
    x = np.linalg.solve(cov.to_numpy(), np.ones(len(cov)))
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(weights.to_numpy(), x / x.sum(), atol=2e-5)
    theirs = ConstrainedMeanVarianceOptimizer(risk_model=model, **kwargs).fit(window).transform(None, None)
    assert not np.allclose(weights.to_numpy(), theirs.reindex(weights.index).to_numpy(), atol=1e-4)
    # factor limits use the model's exposures through the overlay
    bounded = ConstrainedMeanVarianceOptimizer(risk_model=overlay, factor_bounds={"style0": (0.1, 0.2)}, **kwargs).fit(window).transform(None, None)
    exposure = float(overlay.exposures(date, list(bounded.index))["style0"] @ bounded)
    assert 0.1 - 1e-5 <= exposure <= 0.2 + 1e-5


def test_overlay_keeps_the_models_variance_and_no_correlation_for_a_factor_without_enough_history(late_factor_model):
    late = late_factor_model
    returns = late.factor_returns_
    start = returns.index.get_loc(returns["style2"].first_valid_index())
    assert start > 150
    # the plain recipe, so that the covered block is the forecaster's own matrix; the default follows below
    over = FactorCovarianceOverlay(late, sampling_error=False)
    covered_from = start + over.forecaster.min_periods_ - 1
    others = [f for f in late.factors_ if f != "style2"]
    for t in (start + 5, covered_from - 1):
        date = late.dates_[t]
        F, F0 = over.factor_covariance(date), late.factor_covariance(date)
        assert F.loc["style2", "style2"] == F0.loc["style2", "style2"] > 0.0
        assert (F.loc["style2", others] == 0.0).all() and (F.loc[others, "style2"] == 0.0).all()
        assert np.allclose(F.loc[others, others], over.forecaster.covariance(date, others), rtol=1e-12, atol=0.0)
        assert "style2" not in over.forecaster.covariance(date).index
        assert np.linalg.eigvalsh(F.to_numpy()).min() > 0.0
        assert np.linalg.eigvalsh(FactorCovarianceOverlay(late).factor_covariance(date).to_numpy()).min() > 0.0
    # from its 60th return on the factor is the forecaster's, with correlations of its own
    date = late.dates_[covered_from]
    F = over.factor_covariance(date)
    assert np.allclose(F, over.forecaster.covariance(date, late.factors_), rtol=1e-12, atol=0.0)
    assert (F.loc["style2", others] != 0.0).all()
    # before the factor has any return the model gives it no variance, and neither does the overlay
    F = over.factor_covariance(late.dates_[start - 20])
    assert F.loc["style2", "style2"] == 0.0 and (F.loc["style2"] == 0.0).all()
    assert over.covariance(late.dates_[start - 20]).notna().all().all()


def test_overlay_uses_no_later_data(market, model):
    panel = market[0]
    dates = panel.index.get_level_values(0)
    cut = dates.unique()[330]
    rng = np.random.default_rng(99)
    other = panel.copy()
    later = dates > cut
    other.loc[later, "ret"] = 2.0 * panel.loc[later, "ret"] + 0.01 * rng.normal(size=int(later.sum()))
    one, two = FactorCovarianceOverlay(model), FactorCovarianceOverlay(FactorRiskModel(**MODEL).fit(other))
    before = model.dates_ <= cut
    assert np.allclose(one.forecaster.weights_[before], two.forecaster.weights_[before], rtol=1e-10, atol=1e-12, equal_nan=True)
    assert not np.allclose(one.forecaster.volatility_.iloc[-1], two.forecaster.volatility_.iloc[-1], rtol=0.05)
    for date in (model.dates_[100], model.dates_[329], cut):
        assert np.allclose(one.factor_covariance(date), two.factor_covariance(date), rtol=1e-10, atol=0.0)
        assert np.allclose(one.covariance(date), two.covariance(date), rtol=1e-10, atol=0.0)


def test_overlay_accepts_other_forecasters_and_rejects_what_cannot_work(model, wide):
    date = wide.index[300]
    template = IteratedEWMA(vol_half_life=21, corr_half_life=63)
    over = FactorCovarianceOverlay(model, template, sampling_error=False)
    assert not template._fitted and isinstance(over.forecaster, IteratedEWMA) and over.forecaster is not template
    direct = IteratedEWMA(model.factor_returns_, 21, 63)
    assert np.allclose(over.factor_covariance(date), direct.covariance(date, model.factors_), rtol=1e-12, atol=0.0)
    assert FactorCovarianceOverlay(model, direct).forecaster is direct                 # a fitted one is used as it is
    options = FactorCovarianceOverlay(model, half_lives=[(10, 21), (63, 125)], lookback=5, min_periods=80)
    assert list(options.forecaster.weights_.columns) == ["10/21", "63/125"] and options.first_date() == wide.index[80]

    class Constant:
        """Any object with covariance(date, assets, on_missing) will do: here the model's own factors, uncorrelated."""
        def covariance(self, when, assets=None, on_missing="raise"):
            return pd.DataFrame(np.eye(len(assets)) * 1e-4, index=assets, columns=assets)

    F = FactorCovarianceOverlay(model, Constant(), sampling_error=False).factor_covariance(date)
    assert np.allclose(F, np.eye(len(F)) * 1e-4) and FactorCovarianceOverlay(model, Constant()).first_date() == model.first_date()
    with pytest.raises(TypeError, match="fitted FactorRiskModel"):
        FactorCovarianceOverlay(FactorRiskModel(**MODEL))
    with pytest.raises(TypeError, match="forecaster must have covariance"):
        FactorCovarianceOverlay(model, object())
    with pytest.raises(ValueError, match="only used when forecaster is None"):
        FactorCovarianceOverlay(model, direct, lookback=5)
    with pytest.raises(ValueError, match="only used when forecaster is None"):
        FactorCovarianceOverlay(model, direct, half_lives="stocks")


# ---------------------------------------------------------------------------------------------------
# Log-likelihood regret
# ---------------------------------------------------------------------------------------------------
def test_log_likelihood_regret_of_the_truth_and_of_a_wrong_scale_have_their_known_values():
    n = 5
    returns, truth = simulated_returns(2600, n, rho=0.4)
    names = list(returns.columns)

    def constant(scale):
        return lambda date, assets: pd.DataFrame(scale * truth, index=names, columns=names).loc[assets, assets]

    table = log_likelihood_regret({"truth": constant(1.0), "double": constant(2.0)}, returns)
    assert list(table.columns) == ["truth", "double"] and table.index.name == "period"
    assert len(table) == 40 and str(table.index[0]) == "2012Q1"
    counts = table.attrs["n_obs"]
    assert counts.sum() == 2599 and counts.min() > 50
    # the sample covariance of a quarter fits its own returns better than the truth by n(n+1)/2 parameters:
    # twice the gap, times the number of days, is chi-squared with 15 degrees of freedom
    assert table["truth"].mean() == pytest.approx(n * (n + 1) / 4.0 / counts.mean(), rel=0.2)
    assert (table["truth"] > 0.0).all()
    # twice the true covariance costs 0.5 * n * (log 2 - 1/2) per day
    assert (table["double"] - table["truth"]).mean() == pytest.approx(0.5 * n * (math.log(2.0) - 0.5), abs=0.06)
    summary = table.attrs["summary"]
    assert list(summary.columns) == ["mean", "std", "max"] and summary.loc["truth", "max"] == table["truth"].max()
    assert np.allclose(table.attrs["log_likelihood"]["truth"] + table["truth"], table.attrs["log_likelihood"]["double"] + table["double"])
    # the log-likelihood is the Gaussian one
    first = returns.index[returns.index.to_period("Q") == table.index[0]][1:]
    r = returns.loc[first].to_numpy()
    direct = -0.5 * (n * math.log(2 * math.pi) + np.linalg.slogdet(truth)[1] + np.einsum("ti,ij,tj->t", r, np.linalg.inv(truth), r))
    assert table.attrs["log_likelihood"].iloc[0]["truth"] == pytest.approx(direct.mean(), rel=1e-12)


def test_log_likelihood_regret_scores_the_forecasters_on_common_dates_and_names_bad_input():
    returns, _ = simulated_returns(700, 5, breaks=[(400, 3.0)])
    slow, fast = IteratedEWMA(returns, 250, 500), CombinedIEWMA(returns, "factors")
    table = log_likelihood_regret({"slow": slow, "combined": fast}, returns, period=50)
    # both have their first forecast on row 59, so 640 bars are scored: 12 full periods of 50 and one of 40
    assert table.attrs["n_obs"].tolist() == [50] * 12 + [40]
    # period 7 holds rows 410 to 459, just after volatility tripled on row 400: the slow forecast has not
    # noticed (a regret of 6 to 10 nats a day over eight seeds), the combination has (0.4 to 1.1)
    assert table.loc[7, "slow"] > table.loc[7, "combined"] + 3.0
    summary = table.attrs["summary"]
    assert summary.loc["combined", "max"] < 0.5 * summary.loc["slow", "max"] and summary.loc["combined", "mean"] < summary.loc["slow", "mean"]
    by_month = log_likelihood_regret({"slow": slow}, returns, start=returns.index[300], end=returns.index[500], period="M", assets=["c0", "c1", "c3"])
    assert by_month.attrs["n_obs"].sum() <= 201 and len(by_month) >= 9
    with pytest.raises(ValueError, match="non-empty mapping"):
        log_likelihood_regret({}, returns)
    with pytest.raises(TypeError, match="wide DataFrame"):
        log_likelihood_regret({"slow": slow}, returns["c0"])
    with pytest.raises(KeyError, match="assets not in returns"):
        log_likelihood_regret({"slow": slow}, returns, assets=["c0", "zz"])
    with pytest.raises(ValueError, match="period must be a pandas period alias or an integer >= 2"):
        log_likelihood_regret({"slow": slow}, returns, period=1)
    with pytest.raises(ValueError, match="No period has more scored bars than assets"):
        log_likelihood_regret({"slow": slow}, returns, period=4)
    with pytest.raises(ValueError, match="No bar could be scored"):
        log_likelihood_regret({"slow": slow}, returns, end=returns.index[40])
