"""
Tests of `factorlab.research.factor_combination`: closed forms on small examples, planted effects that must be
found, and for every method that a change in the future never changes a score of the past.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.research.factor_combination import (
    equal_weight_composite, factor_momentum_composite, oriented_ranks, principal_portfolios, rank_factor_returns,
    walk_forward_combination,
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
