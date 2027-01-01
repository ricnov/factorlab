"""
The audit of ridge models with many features (``factorlab.learning.complexity_audit``): forecasts as weights
on past targets, the volatility-timed momentum benchmark and the reversal placebo of Nagel (2025).
"""
import numpy as np
import pandas as pd
import pytest

from factorlab.learning import (
    RandomFourierFeaturesRidge,
    add_reversal,
    complexity_audit,
    forecast_weight_profile,
    rff_effective_parameters,
    rff_forecast_weights,
    ridge_effective_parameters,
    ridge_forecast_weights,
    volatility_timed_momentum,
)


# --------------------------------------------------------------------------------------------- weights
@pytest.mark.parametrize("n, p", [(30, 8), (12, 200)])
@pytest.mark.parametrize("penalty", [0.0, 0.7])
def test_forecast_is_the_weights_times_the_targets(n, p, penalty):
    rng = np.random.default_rng(n + p)
    phi, query, y = rng.standard_normal((n, p)), rng.standard_normal((5, p)), rng.standard_normal(n)
    weights = ridge_forecast_weights(phi, query, penalty=penalty)
    if penalty == 0.0:
        coef = np.linalg.pinv(phi) @ y
    else:
        coef = np.linalg.solve(phi.T @ phi + penalty * np.eye(p), phi.T @ y)
    np.testing.assert_allclose(weights @ y, query @ coef, atol=1e-10)
    assert weights.shape == (5, n)


def test_ridgeless_weights_with_more_features_than_observations_interpolate_and_are_a_regression_on_past_features():
    rng = np.random.default_rng(1)
    phi, query = rng.standard_normal((12, 300)), rng.standard_normal((1, 300))
    np.testing.assert_allclose(ridge_forecast_weights(phi, phi), np.eye(12), atol=1e-9)        # fitted values are the targets
    # Nagel's equation 3: the weights are the coefficients of the query's features regressed on the training rows' features
    by_regression = np.linalg.lstsq(phi.T, query[0], rcond=None)[0]
    np.testing.assert_allclose(ridge_forecast_weights(phi, query)[0], by_regression, atol=1e-9)


def test_intercept_adds_what_is_missing_to_a_sum_of_one():
    rng = np.random.default_rng(2)
    phi, query, y = rng.standard_normal((20, 6)), rng.standard_normal((3, 6)), rng.standard_normal(20)
    weights = ridge_forecast_weights(phi, query, penalty=0.4, fit_intercept=True)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)
    coef = np.linalg.solve(phi.T @ phi + 0.4 * np.eye(6), phi.T @ (y - y.mean()))
    np.testing.assert_allclose(weights @ y, y.mean() + query @ coef, atol=1e-10)
    with pytest.raises(ValueError, match="same number of columns"):
        ridge_forecast_weights(phi, query[:, :3])
    with pytest.raises(ValueError, match="penalty"):
        ridge_forecast_weights(phi, query, penalty=-1.0)


def test_effective_parameters_are_the_trace_of_the_hat_matrix():
    rng = np.random.default_rng(3)
    for n, p in ((40, 6), (10, 50)):
        phi = rng.standard_normal((n, p))
        assert ridge_effective_parameters(phi) == pytest.approx(min(n, p))
        for penalty in (0.5, 50.0):
            hat = phi @ np.linalg.solve(phi.T @ phi + penalty * np.eye(p), phi.T)
            assert ridge_effective_parameters(phi, penalty) == pytest.approx(np.trace(hat), rel=1e-9)
            np.testing.assert_allclose(np.trace(ridge_forecast_weights(phi, phi, penalty=penalty)), np.trace(hat), rtol=1e-9)
    assert ridge_effective_parameters(phi, 1e9) < 1e-5
    frame = panel()
    loose = RandomFourierFeaturesRidge(feature_cols=["a", "b", "c"], n_random_features=64, shrinkage=1e-8).fit(frame)
    tight = RandomFourierFeaturesRidge(feature_cols=["a", "b", "c"], n_random_features=64, shrinkage=2.0).fit(frame)
    assert rff_effective_parameters(loose, frame) > 50.0 and rff_effective_parameters(tight, frame) < 1.0


def panel(seed=0, n_dates=40, n_assets=6):
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=n_dates, freq="B"), [f"s{i}" for i in range(n_assets)]],
                                       names=["date", "ticker"])
    frame = pd.DataFrame(rng.standard_normal((len(index), 3)), index=index, columns=["a", "b", "c"])
    # a characteristic that hardly moves makes a stock's own past its nearest neighbour
    frame["c"] = np.repeat(rng.standard_normal(n_assets)[None, :], n_dates, axis=0).ravel() * 3.0
    frame["fwd_ret"] = 0.01 * frame["a"] + 0.02 * rng.standard_normal(len(index))
    return frame


@pytest.mark.parametrize("n_features, fit_intercept", [(16, True), (16, False), (600, True)])
def test_weights_of_the_librarys_random_feature_model_reproduce_its_forecasts(n_features, fit_intercept):
    frame = panel()
    dates = frame.index.get_level_values(0).unique()
    train, query = frame.loc[:dates[29]].copy(), frame.loc[dates[35]:].copy()
    train.iloc[3, 0] = np.nan                                              # a row the model cannot use
    model = RandomFourierFeaturesRidge(feature_cols=["a", "b", "c"], n_random_features=n_features, shrinkage=1e-3,
                                       fit_intercept=fit_intercept, random_state=3).fit(train)
    weights = rff_forecast_weights(model, train, query)
    assert weights.shape == (len(query), len(train) - 1)
    forecasts = weights.to_numpy() @ train.loc[weights.columns, "fwd_ret"].to_numpy()
    np.testing.assert_allclose(forecasts, model.predict(query).to_numpy(), atol=1e-9)
    with pytest.raises(ValueError, match="fitted"):
        rff_forecast_weights(RandomFourierFeaturesRidge(feature_cols=["a"]), train, query)


def test_profile_counts_lags_in_training_dates_and_finds_the_own_asset_share():
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    columns = pd.MultiIndex.from_product([dates[:3], ["x", "y"]])
    index = pd.MultiIndex.from_tuples([(dates[3], "x"), (dates[3], "y")])
    values = np.array([[0.0, 0.0, 0.1, 0.0, 0.6, 0.3],                      # x: lag 3, 2, 1
                       [0.0, 0.0, 0.0, -0.2, 0.2, 0.6]])
    profile = forecast_weight_profile(pd.DataFrame(values, index=index, columns=columns), recent=1)
    np.testing.assert_allclose(profile["by_lag"]["weight"].to_numpy(), [(0.9 + 0.8) / 2, (0.1 - 0.2) / 2, 0.0])
    np.testing.assert_allclose(profile["by_lag"]["abs_weight"].to_numpy(), [0.85, 0.15, 0.0])
    assert profile["recent_share"] == pytest.approx(0.85)
    assert profile["mean_lag"] == pytest.approx(1.15)
    assert profile["own_share"] == pytest.approx((0.1 + 0.6 + 0.2 + 0.6) / 2.0)
    assert profile["own_share_if_uniform"] == pytest.approx(0.5)
    np.testing.assert_allclose(profile["total_weight"].to_numpy(), [1.0, 0.6])
    assert profile["effective_observations"].iloc[0] == pytest.approx(1.0 / (0.01 + 0.36 + 0.09))
    assert profile["weight_outside_the_past"] == 0.0


def test_profile_of_the_fitted_model_shows_a_stocks_forecast_resting_on_its_own_history():
    frame = panel(seed=4)
    rng = np.random.default_rng(4)
    for name in ("a", "b"):                                                # characteristics that persist: each stock stays near its own level
        frame[name] = np.repeat(rng.standard_normal(6)[None, :], 40, axis=0).ravel() + 0.2 * rng.standard_normal(len(frame))
    dates = frame.index.get_level_values(0).unique()
    train, query = frame.loc[:dates[29]], frame.loc[[dates[32]]]
    model = RandomFourierFeaturesRidge(feature_cols=["a", "b", "c"], n_random_features=800, gamma=1.0, shrinkage=1e-4,
                                       fit_intercept=False, random_state=0).fit(train)
    profile = forecast_weight_profile(rff_forecast_weights(model, train, query))
    assert profile["own_share"] > 2.0 * profile["own_share_if_uniform"]
    assert profile["weight_outside_the_past"] == 0.0 and len(profile["by_lag"]) == 30


# ------------------------------------------------------------------------------------ benchmark, placebo
def timing_data(seed=0, n=420, momentum=0.10):
    """Persistent predictors with changing volatility that say nothing about returns, and returns with a little momentum."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("1990-01-31", periods=n, freq="ME") if n <= 1000 else pd.date_range("1990-01-01", periods=n, freq="B")
    volatility = np.exp(0.5 * np.cumsum(0.08 * rng.standard_normal(n)))
    x = np.zeros((n, 8))
    for t in range(1, n):
        x[t] = 0.95 * x[t - 1] + 0.2 * volatility[t] / volatility.mean() * rng.standard_normal(8)
    r = np.zeros(n)
    noise = 0.045 * rng.standard_normal(n)
    for t in range(1, n):
        r[t] = 0.004 + momentum * r[t - 1] + noise[t]
    returns = pd.Series(r, index=index, name="market")
    predictors = pd.DataFrame(x, index=index, columns=[f"p{j}" for j in range(8)])
    predictors["own_return"] = returns
    return returns, predictors


def test_benchmark_is_equation_14_with_the_last_known_return_first():
    returns, predictors = timing_data(n=60)
    out = volatility_timed_momentum(returns, predictors, window=12)
    t = 40
    momentum = sum((12 - k) / 78.0 * returns.iloc[t - k] for k in range(12))
    variance = predictors.iloc[t - 12:t].var(ddof=1).mean()
    assert out.iloc[t] == pytest.approx(0.05 * momentum / variance, rel=1e-12)
    assert out.iloc[:12].isna().all() and out.iloc[12:].notna().all()
    later = returns.copy()
    later.iloc[t + 1:] += 1.0
    assert volatility_timed_momentum(later, predictors, window=12).iloc[t] == pytest.approx(out.iloc[t], rel=1e-12)


def test_reversal_component_has_the_papers_moments_and_leaves_the_input_alone():
    returns, _ = timing_data(n=4000)
    before = returns.copy()
    artificial = add_reversal(returns, random_state=1)
    pd.testing.assert_series_equal(returns, before)
    extra = (artificial - returns).to_numpy()
    assert extra.std() == pytest.approx(2.0 * returns.std() * np.sqrt(1.08), rel=0.05)
    assert np.corrcoef(extra[1:], extra[:-1])[0, 1] == pytest.approx(-0.16 / 1.08, abs=0.04)      # (-0.2 + 0.04) / (1 + 0.04 + 0.04)
    assert np.corrcoef(extra[2:], extra[:-2])[0, 1] == pytest.approx(-0.2 / 1.08, abs=0.04)
    assert not artificial.equals(add_reversal(returns, random_state=2))
    assert add_reversal(returns, innovation_std=0.1, random_state=1).std() > artificial.std()


def test_audit_finds_the_mechanism_of_the_paper_on_data_built_to_have_it():
    returns, predictors = timing_data()
    out = complexity_audit(returns, predictors, window=12, n_features=400, seeds=3, own_return_predictor="own_return",
                           placebo_draws=5, random_state=0)
    by_lag = out["weights_by_lag"]
    assert by_lag.index[0] == "lag_1" and by_lag.iloc[0] == by_lag.max() and by_lag.iloc[0] > 5 * by_lag.iloc[3:].abs().max()
    assert out["weight_vs_predictor_variance"] > 0.4                      # less weight when the predictors were volatile
    assert out["placebo"]["weights_by_lag_correlation"] > 0.95            # the same weights on data with the opposite sign
    assert out["placebo"]["share_negative_alpha"] == 1.0 and out["placebo"]["alpha_t"] < -1.0
    verdict = out["verdict"]
    assert set(verdict) == {"weights_sit_on_the_latest_returns", "weight_follows_inverse_predictor_variance",
                            "alpha_survives_the_benchmark", "loses_on_reversal_data"}
    assert verdict["weights_sit_on_the_latest_returns"] and verdict["loses_on_reversal_data"]
    after = out["spanning"].loc["model on market and benchmark", "alpha_t"]
    assert verdict["alpha_survives_the_benchmark"] == bool(after > 1.96)
    assert list(out["spanning"].index) == ["model on market", "benchmark on market", "model on market and benchmark", "benchmark on market and model"]
    assert out["spanning"].loc["model on market and benchmark", "r2"] > out["spanning"].loc["model on market", "r2"]


def test_audit_forecasts_use_nothing_later_than_their_date_and_match_a_direct_fit():
    returns, predictors = timing_data(n=80)
    kwargs = dict(window=12, n_features=60, seeds=[5], placebo_draws=0)
    out = complexity_audit(returns, predictors, **kwargs)
    t = 50
    changed_r, changed_x = returns.copy(), predictors.copy()
    changed_r.iloc[t + 1:] += 0.3
    changed_x.iloc[t + 1:] += 1.0
    again = complexity_audit(changed_r, changed_x, **kwargs)
    np.testing.assert_allclose(again["forecasts"].iloc[:t + 1].to_numpy(), out["forecasts"].iloc[:t + 1].to_numpy(), equal_nan=True, atol=1e-12)
    # the forecast made at t is a ridgeless fit of the returns t-11..t on the feature rows t-12..t-1, applied to row t
    omega = np.random.default_rng(5).standard_normal((predictors.shape[1], 30)) * 2.0
    features = lambda v: np.hstack([np.cos(v @ omega), np.sin(v @ omega)]) / np.sqrt(30)
    z = features(predictors.to_numpy()[t - 12:t + 1])
    coef = np.linalg.pinv(z[:-1]) @ returns.to_numpy()[t - 11:t + 1]
    assert out["forecasts"]["model"].iloc[t] == pytest.approx(float(z[-1] @ coef), abs=1e-10)
    assert np.isnan(out["placebo"]["alpha_ann"]) and out["verdict"]["loses_on_reversal_data"] is None
    # the strategy return of a date is the position decided the period before times that date's return
    assert out["strategy_returns"]["model"].iloc[-1] == pytest.approx(out["forecasts"]["model"].iloc[-2] * returns.iloc[-1])


def test_model_earns_nothing_when_returns_have_no_memory():
    alphas = []
    for seed in range(8):
        returns, predictors = timing_data(seed=seed, n=300, momentum=0.0)
        out = complexity_audit(returns, predictors, window=12, n_features=200, seeds=2, placebo_draws=0)
        alphas.append(out["spanning"].loc["model on market", "alpha_t"])
        assert out["placebo"]["weights_by_lag_correlation"] == 1.0         # no predictor is built from returns: the weights cannot move
    assert abs(np.mean(alphas)) < 1.0 and np.max(np.abs(alphas)) < 3.5


def test_audit_refuses_what_it_cannot_run():
    returns, predictors = timing_data(n=60)
    with pytest.raises(ValueError, match="window"):
        complexity_audit(returns, predictors, window=2)
    with pytest.raises(ValueError, match="own_return_predictor"):
        complexity_audit(returns, predictors, own_return_predictor="missing")
    with pytest.raises(ValueError, match="seed"):
        complexity_audit(returns, predictors, seeds=[])
