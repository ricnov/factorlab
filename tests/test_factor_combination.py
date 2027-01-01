"""
Tests of `factorlab.research.factor_combination`: closed forms on small examples, planted effects that must be
found, and for every method that a change in the future never changes a score of the past.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.research.factor_combination import (
    nonlinear_rff_sdf_combination,
    cost_aware_sdf_combination, equal_weight_composite, factor_momentum_composite, oriented_ranks,
    principal_portfolios, rank_factor_returns, walk_forward_combination,
)


def planted(n_dates: int = 500, n_assets: int = 40, seed: int = 0, flip_at: int = None):
    """Factor ``a`` is paid, ``b`` costs (twice as weakly), ``c`` is noise. ``flip_at``: the premia change sign there."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_dates)
    names = [f"A{i:02d}" for i in range(n_assets)]
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])

    def slow() -> np.ndarray:
        x = rng.normal(size=(n_dates, n_assets))
        for t in range(1, n_dates):
            x[t] = 0.97 * x[t - 1] + np.sqrt(1 - 0.97 ** 2) * x[t]
        return x

    a, b, c = slow(), slow(), slow()
    premium = np.full(n_dates, 1.0)
    if flip_at is not None:
        premium[flip_at:] = -1.0
    r = np.zeros((n_dates, n_assets))
    r[1:] = premium[1:, None] * (0.004 * a[:-1] - 0.002 * b[:-1]) + rng.normal(0, 0.02, (n_dates - 1, n_assets))
    factors = pd.DataFrame({"a": a.ravel(), "b": b.ravel(), "c": c.ravel()}, index=index)
    return factors, pd.Series(r.ravel(), index=index, name="ret")


def unchanged_before(function, factors, returns, cut: int, **kwargs) -> bool:
    """Scores up to date number ``cut`` are the same after everything later has been replaced."""
    dates = factors.index.get_level_values(0).unique()
    later = factors.index.get_level_values(0) > dates[cut]
    rng = np.random.default_rng(99)
    factors2, returns2 = factors.copy(), returns.copy()
    factors2.loc[later] = rng.normal(size=(int(later.sum()), factors.shape[1]))
    returns2.loc[later] = rng.normal(0, 0.05, int(later.sum()))
    one, two = function(factors, returns, **kwargs), function(factors2, returns2, **kwargs)
    return bool(np.allclose(one[~later].to_numpy(), two[~later].to_numpy(), equal_nan=True))


# ---------------------------------------------------------------------------------------------------------------
def small_panel():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    index = pd.MultiIndex.from_product([dates, list("wxyz")], names=["date", "ticker"])
    x = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 1.0, 5.0, 9.0], [2.0, np.nan, 1.0, 3.0]])
    y = np.array([[9.0, 1.0, 5.0, 2.0], [1.0, 2.0, 3.0, 4.0], [3.0, 1.0, 2.0, 0.0], [5.0, 6.0, 7.0, 8.0]])
    r = np.array([[0.0, 0.0, 0.0, 0.0], [0.01, 0.02, -0.01, 0.0], [0.03, -0.02, 0.01, 0.04], [-0.01, 0.0, 0.02, 0.01]])
    return pd.DataFrame({"x": x.ravel(), "size": y.ravel()}, index=index), pd.Series(r.ravel(), index=index)


def test_oriented_ranks_closed_form_signs_and_universe():
    factors, _ = small_panel()
    ranks = oriented_ranks(factors)
    first = ranks.xs(pd.Timestamp("2024-01-02"))
    assert np.allclose(first["x"], [-0.375, -0.125, 0.125, 0.375])          # (rank - 2.5) / 4
    assert np.allclose(first["size"], [-0.375, 0.375, -0.125, 0.125])       # the catalogue says small is good
    third = ranks.xs(pd.Timestamp("2024-01-04"))["x"]
    assert np.allclose(third, [-0.25, -0.25, 0.125, 0.375])                 # ties share the average rank
    last = ranks.xs(pd.Timestamp("2024-01-05"))["x"]
    assert np.isnan(last["x"]) and np.allclose(last.dropna(), [0.0, -1 / 3, 1 / 3])
    assert np.allclose(oriented_ranks(factors, signs={"x": -1})["x"], -ranks["x"], equal_nan=True)
    members = pd.Series(factors.index.get_level_values(1) != "z", index=factors.index)
    inside = oriented_ranks(factors, universe=members).xs(pd.Timestamp("2024-01-02"))["x"]
    assert np.isnan(inside["z"]) and np.allclose(inside.dropna(), [-1 / 3, 0.0, 1 / 3])
    with pytest.raises(ValueError, match=r"\+1 or -1"):
        oriented_ranks(factors, signs={"x": 0})
    with pytest.raises(ValueError, match="indexed by"):
        oriented_ranks(factors.reset_index(drop=True))


def test_rank_factor_returns_closed_form():
    factors, returns = small_panel()
    earned = rank_factor_returns(factors[["x"]], returns, lag=1)
    assert earned["x"].iloc[:2].isna().all()                                 # ranks of day 0 are held on day 2
    weights = np.array([-0.375, -0.125, 0.125, 0.375])
    day2 = np.array([0.03, -0.02, 0.01, 0.04])
    assert earned["x"].iloc[2] == pytest.approx(2 * (weights * day2).sum() / np.abs(weights).sum())
    weights1 = -weights                                                      # day 1 has the opposite order
    assert earned["x"].iloc[3] == pytest.approx(2 * (weights1 * np.array([-0.01, 0.0, 0.02, 0.01])).sum() / 1.0)
    same_day = rank_factor_returns(factors[["x"]], returns, lag=0)
    assert same_day["x"].iloc[1] == pytest.approx(2 * (weights * np.array([0.01, 0.02, -0.01, 0.0])).sum())


def test_equal_weight_composite_is_the_mean_of_the_oriented_ranks():
    factors, _ = planted(n_dates=60)
    factors.iloc[::7, 0] = np.nan
    signs = {"a": 1, "b": -1, "c": 1}
    ranks = oriented_ranks(factors, signs)
    composite = equal_weight_composite(factors, signs)
    assert composite.name == "equal_weight_composite"
    assert np.allclose(composite, ranks.mean(axis=1), equal_nan=True)        # the mean of those present
    strict = equal_weight_composite(factors, signs, min_factors=3)
    assert strict.isna().sum() == ranks.isna().any(axis=1).sum() > 0


def test_factor_momentum_learns_the_direction_and_follows_a_reversal():
    factors, returns = planted(n_dates=700, flip_at=400)
    scores, weights = factor_momentum_composite(factors, returns, lookback=120, return_weights=True)
    assert (weights.iloc[:60] == 0).all().all() and scores.loc[weights.index[:60]].isna().all()
    assert (weights["a"].iloc[150:400] == 1).all() and (weights["b"].iloc[150:400] == -1).mean() > 0.9
    assert (weights["a"].iloc[560:] == -1).all()                             # a year later it has turned
    truth = pd.Series(np.where(weights.index < weights.index[400], 1.0, -1.0), index=weights.index)
    signal = (0.004 * factors["a"] - 0.002 * factors["b"]) * truth.reindex(factors.index.get_level_values(0)).to_numpy()
    by_day = pd.DataFrame({"score": scores, "signal": signal}).groupby(level=0).corr().xs("signal", level=1)["score"]
    assert by_day.iloc[150:400].mean() > 0.7 and by_day.iloc[560:].mean() > 0.7
    assert by_day.iloc[405:470].mean() < 0                                   # until it has seen the change
    assert unchanged_before(factor_momentum_composite, factors, returns, cut=350, lookback=120)
    with pytest.raises(ValueError, match="lookback"):
        factor_momentum_composite(factors, returns, lookback=1)


def test_walk_forward_ridge_recovers_the_planted_combination():
    factors, returns = planted(n_dates=600)
    scores, weights = walk_forward_combination(factors, returns, horizon=5, min_train=200, refit_every=20,
                                               return_weights=True)
    dates = factors.index.get_level_values(0).unique()
    first = scores.dropna().index.get_level_values(0).min()
    assert first == weights.index[0] and dates.get_loc(first) >= 200 + 5 + 1
    assert scores.loc[dates[: dates.get_loc(first)]].isna().all()
    late = weights.iloc[-5:]
    assert (late["a"] > 0).all() and (late["b"] < 0).all()
    assert (late["a"] / -late["b"]).mean() == pytest.approx(2.0, rel=0.35)   # the premia are 0.004 and -0.002
    assert (late["c"].abs() < 0.3 * late["a"]).all()
    truth = 0.004 * factors["a"] - 0.002 * factors["b"]
    by_day = pd.DataFrame({"score": scores, "truth": truth}).dropna().groupby(level=0).corr(method="spearman")
    assert by_day.xs("truth", level=1)["score"].mean() > 0.9
    assert scores.name == "walk_forward_combination"


def test_walk_forward_ridge_is_least_squares_on_the_days_it_may_use():
    factors, returns = planted(n_dates=160, n_assets=25)
    horizon, embargo, refit = 5, 1, 40
    _, weights = walk_forward_combination(factors, returns, horizon=horizon, ridge=0.0, min_train=60, refit_every=refit,
                                          embargo=embargo, return_weights=True)
    ranks = oriented_ranks(factors, signs={"a": 1, "b": 1, "c": 1})
    wide = returns.unstack()
    ahead = np.log1p(wide).shift(-1).iloc[::-1].rolling(horizon, min_periods=horizon).sum().iloc[::-1]
    target = ahead.rank(axis=1).sub((ahead.notna().sum(axis=1) + 1) / 2, axis=0).div(ahead.notna().sum(axis=1), axis=0)
    dates = wide.index
    for stamp in weights.index:
        last = dates[dates.get_loc(stamp) - horizon - embargo]
        rows = ranks.index.get_level_values(0) <= last
        y = target.stack().reindex(ranks.index[rows])
        ok = y.notna().to_numpy()
        beta = np.linalg.lstsq(ranks[rows][ok].to_numpy(), y[ok].to_numpy(), rcond=None)[0]
        assert np.allclose(weights.loc[stamp].to_numpy(), beta, atol=1e-8)
    assert list(weights.index) == [dates[80], dates[120]]                    # refits at 0, 40, 80, 120; 60 days needed


def test_walk_forward_never_sees_the_future():
    factors, returns = planted(n_dates=420, n_assets=25)
    kwargs = dict(horizon=10, min_train=150, refit_every=15)
    assert unchanged_before(walk_forward_combination, factors, returns, cut=330, **kwargs)
    assert unchanged_before(walk_forward_combination, factors, returns, cut=300, max_train=120, **kwargs)
    # with a refit on day 300 and an embargo of one bar, the newest target used ends on day 299: the return of
    # day 300 itself plays no part in the scores of day 300. Without the embargo it does.
    dates = factors.index.get_level_values(0).unique()
    day300 = returns.index.get_level_values(0) == dates[300]
    changed = returns.copy()
    changed.loc[day300] = 0.5 * np.sign(factors.loc[day300, "c"])
    for embargo, same in ((1, True), (0, False)):
        scores = walk_forward_combination(factors, returns, embargo=embargo, **kwargs)
        again = walk_forward_combination(factors, changed, embargo=embargo, **kwargs)
        assert np.allclose(scores[day300], again[day300], equal_nan=True) is same


def test_rolling_window_forgets_and_universe_limits_the_scores():
    factors, returns = planted(n_dates=700, flip_at=350)
    _, expanding = walk_forward_combination(factors, returns, horizon=5, min_train=150, refit_every=25, return_weights=True)
    _, rolling = walk_forward_combination(factors, returns, horizon=5, min_train=150, max_train=150, refit_every=25,
                                          return_weights=True)
    assert rolling["a"].iloc[-1] < 0 < rolling["a"].loc[: factors.index.get_level_values(0).unique()[340]].iloc[-1]
    assert abs(expanding["a"].iloc[-1]) < abs(rolling["a"].iloc[-1])         # the full history averages both regimes
    members = pd.Series(factors.index.get_level_values(1) < "A20", index=factors.index)
    inside = walk_forward_combination(factors, returns, horizon=5, min_train=150, universe=members)
    assert inside[~members].isna().all() and inside[members].notna().any()
    with pytest.raises(ValueError, match="positive"):
        walk_forward_combination(factors, returns, horizon=0)
    with pytest.raises(ValueError, match="ridge"):
        walk_forward_combination(factors, returns, ridge=-1.0)


def test_walk_forward_with_scikit_learn_estimators():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline

    factors, returns = planted(n_dates=330, n_assets=30)
    factors.iloc[::11, 2] = np.nan
    kwargs = dict(horizon=5, min_train=120, refit_every=60)
    closed = walk_forward_combination(factors, returns, ridge=0.0, **kwargs)
    linear = make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), LinearRegression(fit_intercept=False))
    fitted = walk_forward_combination(factors, returns, estimator=linear, **kwargs)
    assert np.allclose(closed, fitted, atol=1e-8, equal_nan=True)            # the same model, two ways
    trees = HistGradientBoostingRegressor(max_iter=40, max_depth=2, learning_rate=0.1, random_state=0)
    boosted = walk_forward_combination(factors, returns, estimator=trees, train_step=3, **kwargs)
    truth = 0.004 * factors["a"] - 0.002 * factors["b"]
    by_day = pd.DataFrame({"score": boosted, "truth": truth}).dropna().groupby(level=0).corr(method="spearman")
    assert by_day.xs("truth", level=1)["score"].mean() > 0.5
    assert boosted.notna().sum() == closed.notna().sum()
    assert unchanged_before(walk_forward_combination, factors, returns, cut=250, estimator=trees, train_step=3, **kwargs)


# ---------------------------------------------------------------------------------------------------------------
def predictable(matrix: np.ndarray, n_dates: int = 1500, noise: float = 1.0, seed: int = 3):
    """Returns that follow ``matrix @ signal`` of the day before."""
    rng = np.random.default_rng(seed)
    n = matrix.shape[0]
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    signals = rng.normal(size=(n_dates, n))
    r = np.zeros((n_dates, n))
    r[1:] = (signals[:-1] @ matrix.T + rng.normal(0, noise, (n_dates - 1, n))) * 0.01
    cols = [f"P{i}" for i in range(n)]
    return pd.DataFrame(signals, index=dates, columns=cols), pd.DataFrame(r, index=dates, columns=cols)


def pnl(positions: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    return (positions.shift(1) * returns).sum(axis=1, min_count=1).dropna()


def test_principal_portfolios_trade_cross_predictability_that_own_signals_miss():
    lead_lag = np.zeros((6, 6))
    for i in range(6):                                    # each asset follows the signal of the next one,
        lead_lag[i, (i + 1) % 6] = 1.0                     # and falls after the signal of the previous one
        lead_lag[i, (i - 1) % 6] = -1.0
    signals, returns = predictable(lead_lag)
    kwargs = dict(horizon=1, window=500, min_obs=250, refit_every=50, rank_signals=False, demean=False)
    everything = principal_portfolios(signals, returns, **kwargs)
    alpha = principal_portfolios(signals, returns, part="antisymmetric", **kwargs)
    exposure = principal_portfolios(signals, returns, part="symmetric", **kwargs)
    own = signals.div(signals.abs().sum(axis=1), axis=0)                     # trade each asset on its own signal
    t_stat = lambda x: x.mean() / x.std() * np.sqrt(len(x))
    assert t_stat(pnl(everything, returns)) > 8 and t_stat(pnl(alpha, returns)) > 8
    assert abs(t_stat(pnl(own.loc[everything.dropna().index], returns))) < 3
    assert abs(t_stat(pnl(exposure, returns))) < 3                           # nothing symmetric was planted
    # the alpha portfolios carry no exposure to the signals themselves
    live = alpha.dropna()
    assert np.abs((live * signals.loc[live.index]).sum(axis=1)).max() < 1e-10
    assert np.allclose(everything.dropna().abs().sum(axis=1), 1.0)
    first = everything.dropna().index[0]
    assert signals.index.get_loc(first) == 300                                # 250 days, known at a refit date


def test_principal_portfolios_find_own_momentum_in_the_symmetric_part():
    signals, returns = predictable(np.eye(5), noise=0.5)
    kwargs = dict(horizon=1, window=600, min_obs=300, refit_every=100, rank_signals=False, demean=False)
    exposure = principal_portfolios(signals, returns, part="symmetric", **kwargs).dropna()
    for stamp in exposure.index[::97]:
        assert np.corrcoef(exposure.loc[stamp], signals.loc[stamp])[0, 1] > 0.9
    top = principal_portfolios(signals, returns, part="all", n_components=2, **kwargs).dropna()
    assert pnl(top, returns).mean() > 0
    ranked = principal_portfolios(signals, returns, horizon=5, window=600, min_obs=300, refit_every=100).dropna()
    assert np.allclose(ranked.abs().sum(axis=1), 1.0) and pnl(ranked, returns).mean() > 0


def test_principal_portfolios_never_see_the_future_and_check_their_input():
    signals, returns = predictable(np.eye(4), n_dates=700)
    kwargs = dict(horizon=5, window=300, min_obs=150, refit_every=20)
    one = principal_portfolios(signals, returns, **kwargs)
    rng = np.random.default_rng(5)
    signals2, returns2 = signals.copy(), returns.copy()
    signals2.iloc[501:] = rng.normal(size=signals2.iloc[501:].shape)
    returns2.iloc[501:] = rng.normal(0, 0.05, returns2.iloc[501:].shape)
    two = principal_portfolios(signals2, returns2, **kwargs)
    assert np.allclose(one.iloc[:501], two.iloc[:501], equal_nan=True)
    assert not np.allclose(one.iloc[560:], two.iloc[560:], equal_nan=True)
    with pytest.raises(ValueError, match="part"):
        principal_portfolios(signals, returns, part="diagonal")
    with pytest.raises(ValueError, match="same columns"):
        principal_portfolios(signals, returns.iloc[:, :3])


# ---------------------------------------------------------------------------------------------------------------
def test_cost_aware_sdf_reduces_to_walk_forward_ridge_when_penalties_are_zero():
    factors, returns = planted(n_dates=420, n_assets=30, seed=11)
    factors.iloc[::13, 1] = np.nan
    kwargs = dict(horizon=10, ridge=0.4, min_train=140, refit_every=20, embargo=1, lag=1, return_weights=True)
    ridge_scores, ridge_w = walk_forward_combination(factors, returns, **kwargs)
    sdf_scores, sdf_w = cost_aware_sdf_combination(
        factors,
        returns,
        cost_aversion=0.0,
        prior_shrinkage=0.0,
        pc_momentum_weight=0.0,
        **kwargs,
    )
    assert np.allclose(ridge_scores.to_numpy(), sdf_scores.to_numpy(), atol=1e-10, equal_nan=True)
    assert np.allclose(ridge_w.to_numpy(), sdf_w.to_numpy(), atol=1e-10, equal_nan=True)


def test_cost_aware_sdf_never_sees_the_future_including_series_cost_bps():
    factors, returns = planted(n_dates=420, n_assets=25, seed=17)
    dates = factors.index.get_level_values(0).unique()
    rng = np.random.default_rng(71)
    cost_series = pd.Series(rng.uniform(3.0, 45.0, len(factors)), index=factors.index)
    # Leave early dates NaN so causal imputation is exercised against future extreme cost changes
    cost_series.loc[factors.index.get_level_values(0) < dates[30]] = np.nan

    kwargs = dict(
        horizon=10,
        ridge=0.25,
        cost_aversion=1.2,
        prior_shrinkage=0.20,
        pc_momentum_weight=0.15,
        signs={"a": 1, "b": -1, "c": 1},
        min_train=150,
        refit_every=15,
    )
    assert unchanged_before(cost_aware_sdf_combination, factors, returns, cut=315, cost_bps=cost_series, **kwargs)
    assert unchanged_before(
        cost_aware_sdf_combination, factors, returns, cut=300, max_train=120, cost_bps=cost_series, **kwargs
    )

    # Mutating future cost_bps after cut=300 must not alter a single historical score or weight up to dates[300]
    later = factors.index.get_level_values(0) > dates[300]
    cost2 = cost_series.copy()
    cost2.loc[later] = 950.0
    s1, w1 = cost_aware_sdf_combination(factors, returns, cost_bps=cost_series, return_weights=True, **kwargs)
    s2, w2 = cost_aware_sdf_combination(factors, returns, cost_bps=cost2, return_weights=True, **kwargs)
    assert np.allclose(s1[~later].to_numpy(), s2[~later].to_numpy(), atol=1e-12, equal_nan=True)
    early_refits = w1.index[w1.index <= dates[300]]
    assert np.allclose(w1.loc[early_refits].to_numpy(), w2.loc[early_refits].to_numpy(), atol=1e-12)

    # Embargo check on day 300 return & factor changes
    day300 = returns.index.get_level_values(0) == dates[300]
    changed_ret = returns.copy()
    changed_ret.loc[day300] = 0.5 * np.sign(factors.loc[day300, "c"])
    for embargo, same in ((1, True), (0, False)):
        sc_base = cost_aware_sdf_combination(factors, returns, cost_bps=20.0, embargo=embargo, **kwargs)
        sc_pert = cost_aware_sdf_combination(factors, changed_ret, cost_bps=20.0, embargo=embargo, **kwargs)
        assert np.allclose(sc_base[day300], sc_pert[day300], equal_nan=True) is same

    with pytest.raises(ValueError, match="cost_aversion"):
        cost_aware_sdf_combination(factors, returns, cost_aversion=-0.1)
    with pytest.raises(ValueError, match="prior_shrinkage"):
        cost_aware_sdf_combination(factors, returns, prior_shrinkage=0.7, pc_momentum_weight=0.5)


def test_cost_aware_sdf_prefers_trade_canceling_pairs_and_cuts_turnover():
    rng = np.random.default_rng(42)
    n_dates, n_assets = 520, 40
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"S{i:02d}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    slow = np.zeros((n_dates, n_assets))
    slow[0] = rng.normal(size=n_assets)
    for t in range(1, n_dates):
        slow[t] = 0.985 * slow[t - 1] + np.sqrt(1.0 - 0.985 ** 2) * rng.normal(size=n_assets)

    churn_pair = rng.normal(size=(n_dates, n_assets))
    churn_solo = rng.normal(size=(n_dates, n_assets))
    # pair_a + pair_b cancels high-frequency churn to recover 2 * slow; fast_solo has equal gross alpha + un-canceled churn
    pair_a = 0.75 * slow + 0.85 * churn_pair
    pair_b = 0.75 * slow - 0.85 * churn_pair
    fast_solo = 0.75 * slow + 0.85 * churn_solo
    pure_churn = rng.normal(size=(n_dates, n_assets))

    r = np.zeros((n_dates, n_assets))
    r[1:] = 0.0025 * slow[:-1] + 0.0022 * churn_solo[:-1] + rng.normal(0.0, 0.018, (n_dates - 1, n_assets))

    factors = pd.DataFrame(
        {
            "pair_a": pair_a.ravel(),
            "pair_b": pair_b.ravel(),
            "fast_solo": fast_solo.ravel(),
            "pure_churn": pure_churn.ravel(),
        },
        index=idx,
    )
    rets = pd.Series(r.ravel(), index=idx, name="ret")

    sc_ridge, w_ridge = walk_forward_combination(
        factors, rets, horizon=1, ridge=0.25, min_train=180, refit_every=20, lag=0, return_weights=True
    )
    sc_sdf, w_sdf = cost_aware_sdf_combination(
        factors,
        rets,
        horizon=1,
        cost_bps=35.0,
        ridge=0.25,
        cost_aversion=2.0,
        prior_shrinkage=0.10,
        pc_momentum_weight=0.0,
        signs={"pair_a": 1, "pair_b": 1, "fast_solo": 1, "pure_churn": 1},
        min_train=180,
        refit_every=20,
        lag=0,
        return_weights=True,
    )
    # Trade-canceling pair receives much larger combined weight share relative to standalone churner fast_solo
    ridge_ratio = float((w_ridge["pair_a"] + w_ridge["pair_b"]).iloc[-5:].mean() / w_ridge["fast_solo"].iloc[-5:].mean())
    sdf_ratio = float((w_sdf["pair_a"] + w_sdf["pair_b"]).iloc[-5:].mean() / max(w_sdf["fast_solo"].iloc[-5:].mean(), 1e-9))
    assert sdf_ratio > 1.8 * ridge_ratio
    assert float(w_sdf["pure_churn"].iloc[-5:].abs().mean()) < 0.08 * float(w_sdf["pair_a"].iloc[-5:].mean())

    # Realized rank-portfolio turnover is strictly lower and net return is strictly higher under 35 bps one-way cost
    def _rank_weights(scores: pd.Series) -> pd.DataFrame:
        wide = scores.unstack("ticker").dropna(how="all")
        rk = wide.rank(axis=1)
        n_ok = wide.notna().sum(axis=1)
        centered = rk.sub((n_ok + 1.0) / 2.0, axis=0)
        return centered.div(centered.abs().sum(axis=1), axis=0).fillna(0.0)

    wr_ridge = _rank_weights(sc_ridge)
    wr_sdf = _rank_weights(sc_sdf).reindex_like(wr_ridge)
    to_ridge = float(wr_ridge.diff().abs().sum(axis=1).iloc[1:].mean())
    to_sdf = float(wr_sdf.diff().abs().sum(axis=1).iloc[1:].mean())
    assert to_sdf < 0.75 * to_ridge

    ret_wide = rets.unstack("ticker").reindex_like(wr_ridge)
    net_ridge = float(((wr_ridge.shift(1) * ret_wide).sum(axis=1) - 0.0035 * wr_ridge.diff().abs().sum(axis=1)).iloc[1:].mean())
    net_sdf = float(((wr_sdf.shift(1) * ret_wide).sum(axis=1) - 0.0035 * wr_sdf.diff().abs().sum(axis=1)).iloc[1:].mean())
    assert net_sdf > net_ridge


def test_cost_aware_sdf_late_warmup_factor_and_holiday_carry():
    rng = np.random.default_rng(77)
    n_dates, n_assets = 420, 30
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"T{i:02d}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    sig_early = rng.normal(size=(n_dates, n_assets))
    sig_late = rng.normal(size=(n_dates, n_assets))
    r = np.zeros((n_dates, n_assets))
    r[1:] = 0.0030 * sig_early[:-1] + 0.0030 * sig_late[:-1] + rng.normal(0.0, 0.015, (n_dates - 1, n_assets))

    # Late-starting fundamental factor is NaN for the first 375 bars and active only for the last 45 bars
    sig_late_masked = sig_late.copy()
    sig_late_masked[:375, :] = np.nan

    factors = pd.DataFrame(
        {"early": sig_early.ravel(), "late_fund": sig_late_masked.ravel()},
        index=idx,
    )
    rets = pd.Series(r.ravel(), index=idx, name="ret")
    _, w_tbl = cost_aware_sdf_combination(
        factors,
        rets,
        horizon=5,
        min_train=150,
        refit_every=20,
        mom_lookback=126,
        pc_momentum_weight=0.35,
        prior_shrinkage=0.10,
        cost_aversion=1.0,
        min_features=1,
        signs={"early": 1, "late_fund": 1},
        return_weights=True,
    )
    last_w = w_tbl.iloc[-1]
    assert last_w["early"] > 0.0 and last_w["late_fund"] > 0.0
    # Solving PC momentum on exact G_rec prevents n_tr / n_rec (~3x..10x) inflation on late-starting columns
    assert float(last_w["late_fund"]) < 2.2 * float(last_w["early"])

    # Closed-exchange 1-day holiday on half the universe with allow_closed_bars=3 does not penalize slow constant signal
    const_sig = np.tile(np.linspace(-1.0, 1.0, n_assets), (n_dates, 1))
    const_hol = const_sig.copy()
    ret_hol = r.copy()
    for h_day in (120, 180, 240, 300):
        const_hol[h_day, :15] = np.nan
        ret_hol[h_day, :15] = np.nan
    f_hol = pd.DataFrame({"const_slow": const_hol.ravel(), "noisy": sig_early.ravel()}, index=idx)
    r_hol = pd.Series(ret_hol.ravel(), index=idx, name="ret")
    _, w_hol_carry = cost_aware_sdf_combination(
        f_hol,
        r_hol,
        horizon=5,
        cost_bps=45.0,
        cost_aversion=2.0,
        allow_closed_bars=3,
        min_features=1,
        min_train=150,
        refit_every=50,
        return_weights=True,
    )
    _, w_no_carry = cost_aware_sdf_combination(
        f_hol,
        r_hol,
        horizon=5,
        cost_bps=45.0,
        cost_aversion=2.0,
        allow_closed_bars=0,
        min_features=1,
        min_train=150,
        refit_every=50,
        return_weights=True,
    )
    assert float(w_hol_carry["const_slow"].abs().iloc[-1]) >= float(w_no_carry["const_slow"].abs().iloc[-1])


def test_nonlinear_rff_sdf_combination_captures_xor_interaction_cost_shrinkage_and_causality():
    from factorlab.research.factor_combination import nonlinear_rff_sdf_combination
    from factorlab.research import cross_sectional_ic

    rng = np.random.default_rng(123)
    n_dates, n_assets = 260, 40
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"S{i:02d}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    # Plant pure nonlinear interaction: next-day return follows +f1 * f2 (marginal linear slope on f1 and f2 is ~0)
    f1 = rng.uniform(-1.0, 1.0, size=(n_dates, n_assets))
    f2 = rng.uniform(-1.0, 1.0, size=(n_dates, n_assets))
    # Persist signals across 5-day blocks so realistic cost penalty perceives tradable persistence
    for d in range(1, n_dates):
        if d % 5 != 0:
            f1[d] = 0.85 * f1[d - 1] + 0.15 * f1[d]
            f2[d] = 0.85 * f2[d - 1] + 0.15 * f2[d]
    f1 = f1 - f1.mean(axis=1, keepdims=True)
    f2 = f2 - f2.mean(axis=1, keepdims=True)

    r = rng.normal(0.0, 0.008, size=(n_dates, n_assets))
    for d in range(n_dates - 1):
        inter = np.sign(f1[d]) * np.sign(f2[d])
        r[d + 1] += 0.012 * (inter - inter.mean())

    factors = pd.DataFrame({"f1": f1.ravel(), "f2": f2.ravel()}, index=idx)
    returns = pd.Series(r.ravel(), index=idx, name="ret")

    lin_scores = walk_forward_combination(
        factors, returns, horizon=1, lag=0, min_train=80, refit_every=10, ridge=0.5, embargo=1
    )
    rff_low_cost, w_low = nonlinear_rff_sdf_combination(
        factors,
        returns,
        horizon=1,
        lag=0,
        min_train=80,
        refit_every=10,
        n_rff=48,
        gamma=(1.0, 2.5, 4.0),
        ridge=0.5,
        cost_bps=2.0,
        cost_aversion=0.2,
        embargo=1,
        return_weights=True,
    )
    _, w_high = nonlinear_rff_sdf_combination(
        factors,
        returns,
        horizon=1,
        lag=0,
        min_train=80,
        refit_every=10,
        n_rff=48,
        gamma=(1.0, 2.5, 4.0),
        ridge=0.5,
        cost_bps=45.0,
        cost_aversion=3.0,
        embargo=1,
        return_weights=True,
    )

    fwd_1 = returns.groupby(level=1).shift(-1)
    oos_mask = idx.get_level_values(0) >= dates[100]
    ic_rff = float(cross_sectional_ic(rff_low_cost[oos_mask], fwd_1[oos_mask], min_names=10).iloc[:, 0].mean())
    ic_lin = float(cross_sectional_ic(lin_scores[oos_mask], fwd_1[oos_mask], min_names=10).iloc[:, 0].mean())
    assert ic_rff > 0.15 and ic_rff > ic_lin + 0.12
    assert np.linalg.norm(w_high.iloc[-1].to_numpy()) < np.linalg.norm(w_low.iloc[-1].to_numpy())

    # Strict causality: corrupting future returns after bar 180 leaves scores on bars <= 180 bitwise identical
    ret_corrupt = returns.copy()
    ret_corrupt.loc[idx.get_level_values(0) > dates[180]] = -0.25
    rff_corrupt = nonlinear_rff_sdf_combination(
        factors,
        ret_corrupt,
        horizon=1,
        lag=0,
        min_train=80,
        refit_every=10,
        n_rff=48,
        gamma=(1.0, 2.5, 4.0),
        ridge=0.5,
        cost_bps=2.0,
        cost_aversion=0.2,
        embargo=1,
    )
    past_mask = idx.get_level_values(0) <= dates[180]
    pd.testing.assert_series_equal(rff_low_cost[past_mask], rff_corrupt[past_mask])





def test_nonlinear_rff_takes_counts_given_as_floats_and_one_bandwidth():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2021-01-01", periods=220)
    idx = pd.MultiIndex.from_product([dates, [f"S{i:02d}" for i in range(25)]], names=["date", "ticker"])
    factors = pd.DataFrame(rng.standard_normal((len(idx), 4)), index=idx, columns=list("abcd"))
    returns = pd.Series(0.01 * rng.standard_normal(len(idx)), index=idx)
    kw = dict(min_train=80, refit_every=10, n_rff=8, ridge=0.5, cost_bps=5.0)
    base = nonlinear_rff_sdf_combination(factors, returns, horizon=5, gamma=(1.5,), **kw)
    assert base.notna().sum() > 1000
    # before the fix a float horizon raised IndexError and a single number for gamma raised TypeError
    as_float = nonlinear_rff_sdf_combination(factors, returns, horizon=5.0, gamma=1.5, **{**kw, "min_train": 80.0, "refit_every": 10.0})
    pd.testing.assert_series_equal(base, as_float)


FROZEN_SDF = {"lin_n": 3370, "rff_n": 3370, "lin_abs": 15.523835275631217, "rff_abs": 14.739817401204016,
              "lin_last": 0.005273572857360732, "rff_last": 0.002400606866142186}


def test_sdf_combinations_built_one_date_at_a_time_give_the_frozen_values():
    # The trade penalty is built one date at a time (the copies of the dates x assets x factors cube it used to
    # make did not fit in memory on the S&P 500 with 132 factors). The frozen values below come from the code
    # before that change: the streaming version gives the same numbers.
    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2019-01-01", periods=260)
    assets = [f"S{i:02d}" for i in range(20)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    x = rng.standard_normal((260, 20, 5))
    for d in range(1, 260):
        x[d] = 0.9 * x[d - 1] + np.sqrt(0.19) * x[d]
    factors = pd.DataFrame(x.reshape(-1, 5), index=idx, columns=list("abcde"))
    factors.loc[idx.get_level_values(0) < dates[60], "c"] = np.nan                 # a factor that starts late
    returns = pd.Series(0.02 * rng.standard_normal(len(idx)), index=idx)
    closed = idx.get_level_values(0).isin(dates[[100, 101, 180]]) & idx.get_level_values(1).isin(assets[:10])
    factors, returns = factors[~closed], returns[~closed]                           # half the market closed
    cost = pd.Series(5.0 + 20.0 * rng.random(len(factors)), index=factors.index)
    lin = cost_aware_sdf_combination(factors, returns, cost_bps=cost, horizon=5, min_train=80, refit_every=10,
                                     allow_closed_bars=2)
    rff = nonlinear_rff_sdf_combination(factors, returns, cost_bps=cost, horizon=5, min_train=80, refit_every=10,
                                        n_rff=8, allow_closed_bars=2)
    assert int(lin.notna().sum()) == FROZEN_SDF["lin_n"] and int(rff.notna().sum()) == FROZEN_SDF["rff_n"]
    assert float(lin.abs().sum()) == pytest.approx(FROZEN_SDF["lin_abs"], rel=1e-10)
    assert float(rff.abs().sum()) == pytest.approx(FROZEN_SDF["rff_abs"], rel=1e-10)
    assert float(lin.dropna().iloc[-1]) == pytest.approx(FROZEN_SDF["lin_last"], rel=1e-9, abs=1e-12)
    assert float(rff.dropna().iloc[-1]) == pytest.approx(FROZEN_SDF["rff_last"], rel=1e-9, abs=1e-12)


def test_composites_do_not_depend_on_the_block_size_of_the_average(monkeypatch):
    # The average over the factors is taken a block of dates at a time (in one piece its temporary arrays were the
    # memory peak of the factor zoo on the S&P 500). Any block size gives the same numbers, and they are the plain
    # average of the oriented ranks present.
    import factorlab.research.factor_combination as fc

    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2018-01-01", periods=180)
    assets = [f"A{i:02d}" for i in range(25)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    factors = pd.DataFrame(rng.standard_normal((len(idx), 6)), index=idx, columns=list("abcdef"))
    factors = factors.mask(rng.random(factors.shape) < 0.1)
    factors.loc[idx.get_level_values(0) < dates[40], "d"] = np.nan                  # a factor that starts late
    returns = pd.Series(0.02 * rng.standard_normal(len(idx)), index=idx)
    universe = pd.Series(rng.random(len(idx)) > 0.05, index=idx)

    def both():
        return (equal_weight_composite(factors, universe=universe, min_factors=2),
                factor_momentum_composite(factors, returns, universe=universe, lookback=60))

    whole = both()
    for cells in (1, 25 * 6 * 7, 25 * 6 * 180):                                      # one date, seven dates, all dates
        monkeypatch.setattr(fc, "_BLEND_BLOCK_CELLS", cells)
        for one, other in zip(whole, both()):
            pd.testing.assert_series_equal(one, other, check_exact=True)
    ranks = oriented_ranks(factors, universe=universe)
    expected = ranks.mean(axis=1).where(ranks.notna().sum(axis=1) >= 2)
    np.testing.assert_allclose(whole[0].to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12, equal_nan=True)


def test_the_combiners_keep_their_first_names_and_draws_of_features_can_be_averaged():
    import factorlab.research as research
    from factorlab.research.factor_combination import cost_aware_ridge_combination, random_feature_ridge_combination

    # the names of the first release are the same functions
    assert cost_aware_sdf_combination is cost_aware_ridge_combination is research.cost_aware_ridge_combination
    assert nonlinear_rff_sdf_combination is random_feature_ridge_combination is research.random_feature_ridge_combination

    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2019-01-01", periods=220)
    assets = [f"S{i:02d}" for i in range(30)]
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "ticker"])
    factors = pd.DataFrame(rng.standard_normal((len(idx), 12)), index=idx, columns=[f"f{k:02d}" for k in range(12)])
    returns = pd.Series(0.02 * rng.standard_normal(len(idx)), index=idx)
    kw = dict(horizon=5, min_train=80, refit_every=20, n_rff=8, cost_bps=10.0)

    one = random_feature_ridge_combination(factors, returns, random_state=7, **kw)
    pd.testing.assert_series_equal(one, random_feature_ridge_combination(factors, returns, random_state=7, n_draws=1, **kw))
    singles = [random_feature_ridge_combination(factors, returns, random_state=7 + d, **kw) for d in range(3)]
    mean3, weights = random_feature_ridge_combination(factors, returns, random_state=7, n_draws=3, return_weights=True, **kw)
    np.testing.assert_allclose(mean3.to_numpy(), (singles[0] + singles[1] + singles[2]).to_numpy() / 3.0, rtol=1e-12,
                               atol=1e-15, equal_nan=True)
    assert mean3.name == one.name and list(weights.columns.names) == ["draw", "feature"]
    assert sorted(set(weights.columns.get_level_values("draw"))) == [0, 1, 2] and weights.shape[1] == 3 * 16

    # on noise the scores of two seeds have little in common, and averaging draws brings two sets of seeds closer
    def agreement(a, b):
        both = a.notna() & b.notna()
        return float(a[both].rank().corr(b[both].rank()))

    one_draw = agreement(singles[0], random_feature_ridge_combination(factors, returns, random_state=107, **kw))
    six_draws = agreement(random_feature_ridge_combination(factors, returns, random_state=7, n_draws=6, **kw),
                          random_feature_ridge_combination(factors, returns, random_state=107, n_draws=6, **kw))
    assert six_draws > one_draw + 0.1
    with pytest.raises(ValueError, match="n_draws"):
        random_feature_ridge_combination(factors, returns, n_draws=0, **kw)


def test_supervised_pca_recovers_weak_signal_amidst_high_variance_noise_and_is_causal():
    from factorlab.research import cross_sectional_ic, supervised_pca_combination

    rng = np.random.default_rng(2026)
    n_dates, n_assets = 260, 35
    dates = pd.bdate_range("2022-01-03", periods=n_dates)
    tickers = [f"A{i:02d}" for i in range(n_assets)]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    # Classic Huang, Jiang, Li, Tong & Zhou (2022) / Giglio, Xiu & Zhang (2025) weak-factor setup:
    # 8 correlated pure-noise factors dominate standard unsupervised PCA variance,
    # while 2 quieter signal factors actually drive next-period cross-sectional returns.
    z_noise_common = rng.normal(0.0, 1.0, size=(n_dates, n_assets))
    noise_cols = {f"noise_{k}": z_noise_common + rng.normal(0.0, 0.35, size=(n_dates, n_assets)) for k in range(8)}
    sig1 = rng.normal(0.0, 1.0, size=(n_dates, n_assets))
    sig2 = rng.normal(0.0, 1.0, size=(n_dates, n_assets))
    for d in range(1, n_dates):
        sig1[d] = 0.80 * sig1[d - 1] + 0.60 * sig1[d]
        sig2[d] = 0.80 * sig2[d - 1] + 0.60 * sig2[d]

    r = rng.normal(0.0, 0.012, size=(n_dates, n_assets))
    r[1:] += 0.0045 * sig1[:-1] + 0.0040 * sig2[:-1]

    factors = pd.DataFrame(
        {"sig1": sig1.ravel(), "sig2": sig2.ravel(), **{k: v.ravel() for k, v in noise_cols.items()}}, index=idx
    )
    returns = pd.Series(r.ravel(), index=idx, name="ret")

    spca_scores, spca_w = supervised_pca_combination(
        factors,
        returns,
        horizon=1,
        lag=0,
        n_components=2,
        t_threshold=1.5,
        cost_bps=10.0,
        cost_aversion=0.5,
        ridge=0.5,
        min_train=90,
        refit_every=15,
        embargo=1,
        return_weights=True,
    )
    last_w = spca_w.dropna(how="all").iloc[-1]
    sig_share = float((last_w[["sig1", "sig2"]].abs().sum()) / max(float(last_w.abs().sum()), 1e-12))
    assert last_w["sig1"] > 0.0 and last_w["sig2"] > 0.0
    assert sig_share > 0.70

    ew_scores = equal_weight_composite(factors, signs={c: 1 for c in factors.columns})
    fwd_1 = returns.groupby(level=1).shift(-1)
    oos = idx.get_level_values(0) >= dates[110]
    mean_ic = float(cross_sectional_ic(spca_scores[oos], fwd_1[oos], min_names=10).iloc[:, 0].mean())
    mean_ic_ew = float(cross_sectional_ic(ew_scores[oos], fwd_1[oos], min_names=10).iloc[:, 0].mean())
    assert mean_ic > 0.25
    assert mean_ic > mean_ic_ew + 0.12

    # Strict causality: corrupting future returns after date 170 does not alter scores <= date 170
    ret_bad = returns.copy()
    ret_bad.loc[idx.get_level_values(0) > dates[170]] = 0.45
    spca_bad = supervised_pca_combination(
        factors,
        ret_bad,
        horizon=1,
        lag=0,
        n_components=2,
        t_threshold=1.5,
        cost_bps=10.0,
        cost_aversion=0.5,
        ridge=0.5,
        min_train=90,
        refit_every=15,
        embargo=1,
    )
    past = idx.get_level_values(0) <= dates[170]
    pd.testing.assert_series_equal(spca_scores[past], spca_bad[past])

    # Custom target look-ahead guard
    bad_target = returns.copy()
    bad_target.attrs["horizon"] = 21
    bad_target.attrs["lag"] = 1
    with pytest.raises(ValueError, match="target was made with horizon=21"):
        supervised_pca_combination(factors, returns, horizon=1, min_train=90, target=bad_target)

