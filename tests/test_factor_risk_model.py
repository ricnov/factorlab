"""
Tests of the fundamental factor risk model and of the risk-model scorecard.

They run on simulated markets (`factorlab.risk.simulate_factor_panel`) where the exposures, the factor
covariance and the specific volatilities that generated the returns are known, so every claim of the
model can be compared with the truth. Thresholds were chosen to hold for any random seed, not only
for `SEED`.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import factor_model as factor_model_module
from factorlab.risk import (
    FactorRiskModel,
    RiskMetrics,
    RollingCovariance,
    bias_statistic,
    compare_risk_models,
    evaluate_risk_model,
    qlike,
    simulate_factor_panel,
)

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")


@pytest.fixture(scope="module")
def market():
    return simulate_factor_panel(n_dates=420, n_assets=120, n_industries=4, n_styles=3, seed=SEED)


@pytest.fixture(scope="module")
def model(market):
    return FactorRiskModel(**MODEL).fit(market[0])


@pytest.fixture(scope="module")
def wide(market):
    return market[0]["ret"].unstack()


@pytest.fixture(scope="module")
def caps(market):
    return market[0]["mkt_cap"].unstack()


def _true_covariance(truth, caps, date):
    """Covariance of the next bar's returns implied by the simulation, given what is known on `date`."""
    t = caps.index.get_loc(date)
    B = truth["exposures"][t]
    F = truth["factor_cov"].to_numpy()
    inds = [i for i, name in enumerate(truth["factors"]) if name.startswith("IND")]
    # the simulator removes the cap-weighted mean of the industry factor returns
    share = B[:, inds].T @ caps.iloc[t].to_numpy()
    M = np.eye(len(F))
    M[np.ix_(inds, inds)] -= np.outer(np.ones(len(inds)), share / share.sum())
    return B @ M @ F @ M.T @ B.T + np.diag(truth["specific_vol"].to_numpy() ** 2)


# ---------------------------------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------------------------------
def test_simulated_returns_follow_the_stated_factor_structure():
    panel, truth = simulate_factor_panel(n_dates=120, n_assets=60, n_industries=3, n_styles=2, seed=SEED, ic=0.2)
    ret = panel["ret"].unstack().to_numpy()
    cap = panel["mkt_cap"].unstack().to_numpy()
    B, f, eps = truth["exposures"], truth["factor_returns"].to_numpy(), truth["specific_returns"].to_numpy()
    assert truth["factors"] == ["market", "IND00", "IND01", "IND02", "style0", "style1"]
    assert np.isnan(ret[0]).all()
    for t in (1, 17, 119):
        assert np.allclose(ret[t], B[t - 1] @ f[t] + eps[t], atol=1e-14)
        assert np.allclose(cap[t], cap[t - 1] * (1.0 + ret[t]))
        # style exposures: capitalization-weighted mean 0 and unit standard deviation
        assert np.allclose(cap[t] @ B[t][:, 4:] / cap[t].sum(), 0.0, atol=1e-12)
        assert np.allclose(B[t][:, 4:].std(axis=0), 1.0)
        # one industry per stock, and the cap-weighted industry factor returns sum to zero
        assert np.allclose(B[t][:, 1:4].sum(axis=1), 1.0)
        share = B[t - 1][:, 1:4].T @ cap[t - 1]
        assert abs(f[t, 1:4] @ share) < 1e-12 * share.sum()
    # the signal has the stated correlation with the next bar's standardized specific return
    z_next = (truth["specific_returns"] / truth["specific_vol"]).shift(-1).iloc[:-1].to_numpy().ravel()
    signal = panel["signal"].unstack().iloc[:-1].to_numpy().ravel()
    assert np.corrcoef(signal, z_next)[0, 1] == pytest.approx(0.2, abs=0.05)


def test_simulator_options_and_validation():
    panel, truth = simulate_factor_panel(n_dates=200, n_assets=40, n_industries=2, n_styles=1, seed=SEED,
                                         regime=(100, 50, 3.0), t_dof=5, late_assets=4, delisted_assets=3)
    present = panel["close"].unstack().notna()
    assert (~present.iloc[0]).sum() == 4 and (~present.iloc[-1]).sum() == 3
    assert truth["vol_scale"].iloc[100:150].eq(3.0).all() and truth["vol_scale"].drop(truth["vol_scale"].index[100:150]).eq(1.0).all()
    calm = truth["specific_returns"].iloc[1:100].std().mean()
    crisis = truth["specific_returns"].iloc[100:150].std().mean()
    assert crisis / calm == pytest.approx(3.0, rel=0.25)
    no_ind, t2 = simulate_factor_panel(n_dates=30, n_assets=10, n_industries=0, n_styles=0, seed=SEED)
    assert "industry" not in no_ind.columns and t2["factors"] == ["market"] and t2["industry"] is None
    with pytest.raises(ValueError, match="two assets per industry"):
        simulate_factor_panel(n_assets=10, n_industries=6)
    with pytest.raises(ValueError, match="ic must be"):
        simulate_factor_panel(ic=1.0)
    with pytest.raises(ValueError, match="t_dof"):
        simulate_factor_panel(n_dates=10, n_assets=10, n_industries=0, t_dof=2.0)


# ---------------------------------------------------------------------------------------------------
# Cross-sectional regressions
# ---------------------------------------------------------------------------------------------------
def test_factor_returns_are_recovered_when_specific_risk_is_small():
    panel, truth = simulate_factor_panel(n_dates=150, n_assets=120, n_industries=4, n_styles=3, seed=SEED, specific_vol=0.0002)
    model = FactorRiskModel(exposure_clip=None, return_clip=None, **MODEL).fit(panel)
    assert model.factors_ == truth["factors"]
    assert model.factor_groups_ == {"market": ["market"], "industry": truth["factors"][1:5], "style": STYLES}
    est, true = model.factor_returns_.iloc[1:], truth["factor_returns"].iloc[1:]
    assert est.notna().all().all() and model.factor_returns_.iloc[0].isna().all()
    assert ((est - true).abs().max() < 0.1 * true.std()).all()
    assert (model.r2_.iloc[1:] > 0.97).all()
    assert (model.n_obs_.iloc[1:] == 120).all()
    # the capitalization-weighted industry factor returns sum to zero on every date
    share = panel["mkt_cap"].unstack().T.groupby(truth["industry"]).sum().T.shift(1)
    weighted = (est[share.columns] * share.iloc[1:]).sum(axis=1)
    assert (weighted.abs() < 1e-12 * share.iloc[1:].sum(axis=1)).all()
    # the default winsorization of exposures and returns barely moves the estimates on clean data
    clipped = FactorRiskModel(**MODEL).fit(panel)
    assert ((clipped.factor_returns_.iloc[1:] - true).abs().max() < 0.25 * true.std()).all()


def test_the_regression_uses_lagged_exposures():
    panel, _ = simulate_factor_panel(n_dates=100, n_assets=60, n_industries=0, n_styles=0, seed=SEED)
    panel = panel.assign(peek=panel["ret"])  # a "characteristic" that is the return of the same bar
    kw = dict(style_factors=["peek"], exposure_clip=None, return_clip=None, min_history=20)
    lagged = FactorRiskModel(exposure_lag=1, **kw).fit(panel)
    same_bar = FactorRiskModel(exposure_lag=0, **kw).fit(panel)
    assert (same_bar.r2_.dropna() > 0.999).all()        # explaining a return with itself
    assert lagged.r2_.dropna().median() < 0.2           # yesterday's return says nothing about today's
    # bar 0 has no return, so the characteristic is unknown for bar 1: that day is explained by the market alone
    assert lagged.factor_returns_["peek"].iloc[:2].isna().all() and lagged.factor_returns_["peek"].iloc[2:].notna().all()
    assert lagged.factor_returns_["market"].iloc[1:].notna().all()


def test_forecasts_do_not_change_when_later_data_is_added(market, model):
    panel = market[0]
    cut = model.dates_[300]
    short = FactorRiskModel(**MODEL).fit(panel[panel.index.get_level_values(0) <= cut])
    assert short.first_date() == model.first_date()
    for date in (model.first_date(), model.dates_[180], cut):
        assert np.allclose(short.covariance(date).to_numpy(), model.covariance(date).to_numpy(), rtol=1e-10, atol=0.0)
        assert np.allclose(short.exposures(date).to_numpy(), model.exposures(date).to_numpy(), rtol=1e-10, atol=1e-14)
    assert np.allclose(short.factor_returns_.iloc[1:], model.factor_returns_.loc[:cut].iloc[1:], rtol=1e-10, atol=1e-16)
    assert np.allclose(short.regime_multiplier_, model.regime_multiplier_.loc[:cut], rtol=1e-10)
    # a date between two model dates, or after the last one, gets the latest forecast before it
    weekend = cut + pd.Timedelta(days=1) if (cut + pd.Timedelta(days=1)) not in model.dates_ else cut
    assert np.array_equal(short.covariance(weekend).to_numpy(), short.covariance(cut).to_numpy())
    assert np.array_equal(short.covariance("2100-01-01").to_numpy(), short.covariance(cut).to_numpy())


def test_simple_configurations_reduce_to_cross_sectional_averages():
    panel, truth = simulate_factor_panel(n_dates=120, n_assets=60, n_industries=3, n_styles=1, seed=SEED)
    wide = panel["ret"].unstack()
    market_only = FactorRiskModel(regression_weights="equal", return_clip=None).fit(panel)
    assert market_only.factors_ == ["market"]
    assert np.allclose(market_only.factor_returns_["market"].iloc[1:], wide.mean(axis=1).iloc[1:])
    cov = market_only.covariance(market_only.dates_[-1])
    var_m = market_only.factor_covariance(market_only.dates_[-1]).iloc[0, 0]
    assert np.allclose(cov.to_numpy() - np.diag(np.diag(cov.to_numpy())), var_m * (1.0 - np.eye(60)))

    industries = FactorRiskModel(industry_col="industry", market_factor=False, regression_weights="equal", return_clip=None).fit(panel)
    by_industry = wide.T.groupby(truth["industry"]).mean().T
    assert np.allclose(industries.factor_returns_.iloc[1:], by_industry[industries.factors_].iloc[1:])

    weight = np.sqrt(panel["mkt_cap"].unstack().shift(1))
    sqrt_cap = FactorRiskModel(weight_col="mkt_cap", return_clip=None).fit(panel)
    assert np.allclose(sqrt_cap.factor_returns_["market"].iloc[1:], ((wide * weight).sum(axis=1) / weight.sum(axis=1)).iloc[1:])


def test_returns_are_computed_from_prices_when_there_is_no_return_column(market, model):
    from_prices = FactorRiskModel(**MODEL).fit(market[0].drop(columns="ret"))
    assert np.allclose(from_prices.factor_returns_.iloc[1:], model.factor_returns_.iloc[1:], rtol=1e-6, atol=1e-10)
    date = model.dates_[-1]
    assert np.allclose(from_prices.covariance(date), model.covariance(date), rtol=1e-6)


def test_pure_factor_portfolios_have_the_documented_exposures(market, model, caps):
    date, following = model.dates_[-2], model.dates_[-1]
    P = model.pure_factor_portfolios(date)
    X = model.exposures(date, list(P.columns))
    E = pd.DataFrame(P.to_numpy() @ X.to_numpy(), index=model.factors_, columns=model.factors_)
    inds = model.factor_groups_["industry"]
    # styles: unit exposure to their own style, none to other styles, industries or the market
    assert np.allclose(E.loc[STYLES, STYLES], np.eye(3), atol=1e-9)
    assert np.allclose(E.loc[STYLES].drop(columns=STYLES), 0.0, atol=1e-9)
    assert np.allclose(E.drop(index=STYLES)[STYLES], 0.0, atol=1e-9)
    assert np.allclose(P.loc[STYLES].sum(axis=1), 0.0, atol=1e-9)
    # market: fully invested, industries in capitalization proportions; industries: long the industry, short the market
    share = caps.loc[date].groupby(market[1]["industry"]).sum() / caps.loc[date].sum()
    assert E.loc["market", "market"] == pytest.approx(1.0)
    assert np.allclose(E.loc["market", inds], share[inds], atol=1e-9)
    assert np.allclose(E.loc[inds, "market"], 0.0, atol=1e-9)
    assert np.allclose(E.loc[inds, inds], np.eye(4) - np.tile(share[inds].to_numpy(), (4, 1)), atol=1e-9)
    # their return over the next bar is that bar's factor return
    r_next = market[0]["ret"].unstack().loc[following, P.columns]
    assert np.allclose(P.to_numpy() @ r_next.to_numpy(), model.factor_returns_.loc[following], atol=1e-12)


# ---------------------------------------------------------------------------------------------------
# Covariance forecasts against the truth
# ---------------------------------------------------------------------------------------------------
def test_risk_forecasts_are_calibrated_out_of_sample(market, model, wide, caps):
    card = evaluate_risk_model(model, wide, start=model.first_date(), caps=caps, n_random=50)
    assert list(card.index) == ["equal_weight", "cap_weight", "random_long_only", "random_long_short",
                                "eigenfactors_low", "eigenfactors_high", "min_variance"]
    n_dates = len(model.dates_) - 1 - model.dates_.get_loc(model.first_date())
    assert card.attrs["n_dates"] == n_dates and (card["n_obs"] == n_dates).all()
    assert card.attrs["mean_assets"] == 120
    lo, hi = card.attrs["bias_band"]
    assert hi - 1.0 == pytest.approx(np.sqrt(2.0 / n_dates)) and 1.0 - lo == pytest.approx(np.sqrt(2.0 / n_dates))
    assert card["bias"].between(0.85, 1.2).all()
    assert (card["predicted_vol"] / card["realized_vol"]).between(0.8, 1.2).all()
    assert card.attrs["mahalanobis_mean"] == pytest.approx(1.0, abs=0.1)
    assert card.attrs["mahalanobis_var"] < 2.5 * card.attrs["mahalanobis_var_ideal"]


def test_predicted_risk_matches_the_true_covariance(market, model, caps):
    truth = market[1]
    rng = np.random.default_rng(SEED)
    ratios = {"long": [], "long_short": [], "specific": []}
    for date in model.dates_[200::20]:
        true = _true_covariance(truth, caps, date)
        pred = model.covariance(date).reindex(index=caps.columns, columns=caps.columns).to_numpy()
        w = rng.dirichlet(np.ones(120))
        x = rng.normal(size=120)
        x -= x.mean()
        ratios["long"].append(np.sqrt((w @ pred @ w) / (w @ true @ w)))
        ratios["long_short"].append(np.sqrt((x @ pred @ x) / (x @ true @ x)))
        ratios["specific"].append(float(np.median(np.sqrt(model.specific_variance(date) / truth["specific_vol"] ** 2))))
    # single dates carry the sampling error of about a year of data; the averages must be close to 1
    assert np.mean(ratios["long"]) == pytest.approx(1.0, abs=0.12)
    assert np.mean(ratios["long_short"]) == pytest.approx(1.0, abs=0.06)
    assert np.mean(ratios["specific"]) == pytest.approx(1.0, abs=0.06)
    assert 0.7 < min(ratios["long"]) and max(ratios["long"]) < 1.4


def test_factor_model_gives_better_optimized_portfolios_than_the_sample_covariance(model, wide):
    models = {"factor": model, "sample": RollingCovariance(wide, "covariance", window=200)}
    table = compare_risk_models(models, wide, start=wide.index[210], step=3, n_random=20)
    assert set(table.index.get_level_values("model")) == {"factor", "sample"}
    precision = table.attrs["precision"]
    assert (precision["n_dates"] == precision["n_dates"].iloc[0]).all()
    # 120 assets from 200 observations: the sample covariance badly understates the risk of the portfolio it
    # optimizes, and that portfolio is riskier out of sample than the factor model's
    assert precision.loc["sample", "min_variance_bias"] > 1.6
    assert precision.loc["factor", "min_variance_bias"] < 1.3
    assert precision.loc["factor", "min_variance_realized_vol"] < 0.85 * precision.loc["sample", "min_variance_realized_vol"]
    assert precision.loc["factor", "mahalanobis_mean"] == pytest.approx(1.0, abs=0.15)
    assert precision.loc["sample", "mahalanobis_mean"] > 1.5
    # on plain diversified portfolios both are fine, which is why those tests alone are not enough
    assert table.loc[("sample", "equal_weight"), "bias"] == pytest.approx(1.0, abs=0.35)


def test_bias_correction_removes_the_noise_of_estimated_factor_returns(market):
    panel, truth = market
    inds = truth["factors"][1:5]
    realized = truth["factor_returns"].iloc[1:].var()
    ratio = {}
    for label, flag in (("corrected", True), ("raw", False)):
        fitted = FactorRiskModel(bias_correction=flag, regime_half_life=None, **MODEL).fit(panel)
        predicted = np.mean([np.diag(fitted.factor_covariance(d).to_numpy()) for d in fitted.dates_[200::5]], axis=0)
        ratio[label] = np.sqrt(pd.Series(predicted, index=fitted.factors_) / realized)
    # an industry factor return estimated from 30 stocks is noisy: without the correction that noise
    # is counted as factor risk
    assert ratio["raw"][inds].mean() > 1.15
    assert ratio["corrected"][inds].mean() == pytest.approx(1.0, abs=0.12)
    assert ratio["corrected"][STYLES].mean() == pytest.approx(1.0, abs=0.12)
    assert ratio["raw"][STYLES].mean() > ratio["corrected"][STYLES].mean() + 0.1
    assert ratio["corrected"]["market"] == pytest.approx(1.0, abs=0.15)


def test_regime_adjustment_follows_a_volatility_shock():
    panel, _ = simulate_factor_panel(n_dates=420, n_assets=120, n_industries=4, n_styles=3, seed=SEED, regime=(250, 100, 2.5))
    wide = panel["ret"].unstack()
    bias = {}
    for label, half_life in (("adjusted", 42.0), ("plain", None)):
        fitted = FactorRiskModel(regime_half_life=half_life, **MODEL).fit(panel)
        card = evaluate_risk_model(fitted, wide, start=wide.index[250], end=wide.index[300], n_random=50)
        bias[label] = card.loc["random_long_short", "bias"]
        regime = fitted.regime_multiplier_[["factor", "specific"]]    # "market" is the market factor's own forecast
        if half_life is None:
            assert (regime == 1.0).all().all()
        else:
            assert regime.iloc[:240].max().max() < 1.5
            assert (regime.iloc[250:350].max() > 1.5).all()
    # in the first 50 bars of the crisis both under-predict, the adjusted model clearly less
    assert bias["adjusted"] < bias["plain"] - 0.2


@pytest.mark.parametrize(
    "options",
    [
        {"regression_weights": "inv_specific_var"},
        {"regression_weights": "equal"},
        {"nw_lags": 2},
        {"shrinkage": 0.5},
        {"standardize": False},
        {"exposure_lag": 2},
        {"dof_adjust": False, "specific_shrinkage": 0.0, "regime_half_life": None, "bias_correction": False},
    ],
    ids=lambda o: ",".join(o),
)
def test_every_option_gives_a_valid_covariance_close_to_the_default(market, model, options):
    alt = FactorRiskModel(**{**MODEL, **options}).fit(market[0])
    date = alt.dates_[-1]
    cov = alt.covariance(date)
    assert cov.shape == (120, 120)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > 0.0
    w = np.full(120, 1.0 / 120)
    ratio = np.sqrt((w @ cov.to_numpy() @ w) / (w @ model.covariance(date).to_numpy() @ w))
    assert 0.8 < ratio < 1.25
    if "standardize" not in options:    # with exposures that are not centred, "market" is a different portfolio
        assert alt.factor_returns_["market"].corr(model.factor_returns_["market"]) > 0.95


def test_shrinkage_of_one_removes_factor_correlations(market):
    fitted = FactorRiskModel(shrinkage=1.0, **MODEL).fit(market[0])
    F = fitted.factor_covariance(fitted.dates_[-1]).to_numpy()
    assert np.allclose(F - np.diag(np.diag(F)), 0.0, atol=1e-18)
    assert (np.diag(F) > 0.0).all()


# ---------------------------------------------------------------------------------------------------
# Sampling error of the factor covariance: bounded noise correction and eigenfactor adjustment
# ---------------------------------------------------------------------------------------------------
def _smallest_kept_share(cov, reference):
    """Smallest share of its variance under `reference` that any combination of factors keeps under `cov`."""
    vals, vecs = np.linalg.eigh(reference)
    whitened = vecs / np.sqrt(vals)
    return float(np.linalg.eigvalsh(whitened.T @ cov @ whitened).min())


def test_the_noise_correction_leaves_no_combination_of_factors_without_risk(monkeypatch):
    # 12 industries of about 12 stocks each: industry returns are estimated with as much noise as signal.
    # Without a market factor no combination of factors is redundant, so every one of them has risk.
    panel, _ = simulate_factor_panel(n_dates=130, n_assets=150, n_industries=12, n_styles=3, seed=SEED)
    options = dict(MODEL, market_factor=False, regime_half_life=None)
    raw = FactorRiskModel(bias_correction=False, eigen_adjust=False, **options).fit(panel)
    dates = raw.dates_[raw.dates_.get_loc(raw.first_date())::5]

    def smallest_share(fitted):
        return min(
            _smallest_kept_share(fitted.factor_covariance(d).to_numpy(), raw.factor_covariance(d).to_numpy()) for d in dates
        )

    # the correction removes at most about 90% of the variance of the estimated factor returns, in any direction
    assert smallest_share(FactorRiskModel(eigen_adjust=False, **options).fit(panel)) > 0.05
    assert smallest_share(FactorRiskModel(**options).fit(panel)) > 0.05
    # an unbounded correction is clipped at zero: some combinations of factors are then predicted to be
    # riskless although their returns vary
    monkeypatch.setattr(factor_model_module, "_bounded_noise", lambda base, noise: noise)
    assert smallest_share(FactorRiskModel(eigen_adjust=False, **options).fit(panel)) < 1e-6


def test_eigenfactor_adjustment_changes_correlations_not_volatilities(market, model):
    # the property is one of the covariance before it is scaled to the market factor's own forecast
    own = FactorRiskModel(market_vol=None, **MODEL).fit(market[0])
    plain = FactorRiskModel(eigen_adjust=False, market_vol=None, **MODEL).fit(market[0])
    assert plain.eigen_bias_ is None and own.eigen_bias_.equals(model.eigen_bias_)
    bias = model.eigen_bias_
    first, last = model.first_date(), model.dates_[-1]
    assert bias.shape == (len(model.dates_), len(model.factors_)) and bias.columns.name == "rank"
    assert bias.loc[:first].iloc[:-1].isna().all().all() and bias.loc[first:].notna().all().all()
    # Sampling error spreads the eigenvalues of the correlations: small ones are too small and large ones
    # too large, the more so the shorter the history. Rank 0 is the redundant combination of a model
    # with a market factor and industries.
    assert bias.loc[first, 1] > bias.loc[last, 1] + 0.05 and bias.loc[last, 1] > 1.02
    assert bias.loc[first].iloc[-1] < 0.97 and bias.loc[last].iloc[-1] < 1.0
    assert bias.loc[first:].min().min() > 1.0 / 3.0 - 1e-12 and bias.loc[first:].max().max() < 3.0 + 1e-12
    for date in (first, model.dates_[250], last):
        adjusted, raw = own.factor_covariance(date).to_numpy(), plain.factor_covariance(date).to_numpy()
        assert np.allclose(np.diag(adjusted), np.diag(raw), rtol=1e-12, atol=0.0)   # every factor keeps its volatility
        assert np.linalg.eigvalsh(adjusted).min() > 0.0
        sd = np.sqrt(np.diag(raw))
        spread = [np.linalg.eigvalsh(m / np.outer(sd, sd))[1:].std() for m in (adjusted, raw)]
        assert spread[0] < 0.97 * spread[1]
    # The scaling to the market factor's forecast (the default) comes afterwards. The market factor then has the
    # variance of the forecast with or without the adjustment, and every other factor keeps its sensitivity to
    # the market factor, which the adjusted correlations changed a little: its volatility moves by a fraction of 1%.
    scaled = model.factor_covariance(last).to_numpy()
    unadjusted = FactorRiskModel(eigen_adjust=False, **MODEL).fit(market[0]).factor_covariance(last).to_numpy()
    assert model.market_vol == "garch" and scaled[0, 0] == pytest.approx(unadjusted[0, 0], rel=1e-12)
    assert np.allclose(np.diag(scaled), np.diag(unadjusted), rtol=0.01) and not np.array_equal(np.diag(scaled), np.diag(unadjusted))
    assert np.linalg.eigvalsh(scaled).min() > 0.0
    # the regime adjustment is measured on single factors, so it is the same for both, and with the market forecast
    assert own.regime_multiplier_.equals(plain.regime_multiplier_)
    assert model.regime_multiplier_[["factor", "specific"]].equals(plain.regime_multiplier_)


def test_eigenfactor_adjustment_options(market, model):
    panel = market[0]
    date = model.dates_[-1]
    simulated = model.eigen_bias_.loc[date].to_numpy()
    plain = FactorRiskModel(eigen_adjust=False, **MODEL).fit(panel)

    off = FactorRiskModel(eigen_scale=0.0, **MODEL).fit(panel)
    assert (off.eigen_bias_.loc[date] == 1.0).all()
    assert np.allclose(off.factor_covariance(date), plain.factor_covariance(date), rtol=1e-9, atol=1e-18)
    half = FactorRiskModel(eigen_scale=0.5, **MODEL).fit(panel)
    assert np.allclose(half.eigen_bias_.loc[date], 1.0 + 0.5 * (simulated - 1.0))
    # a scale above 1 amplifies only the corrections that add risk
    double = FactorRiskModel(eigen_scale=2.0, **MODEL).fit(panel)
    assert np.allclose(double.eigen_bias_.loc[date], np.where(simulated > 1.0, 1.0 + 2.0 * (simulated - 1.0), simulated))

    # the simulations are seeded: the same seed repeats the forecast, another one stays close to it
    again = FactorRiskModel(**MODEL).fit(panel)
    assert again.eigen_bias_.equals(model.eigen_bias_)
    assert np.array_equal(again.factor_covariance(date).to_numpy(), model.factor_covariance(date).to_numpy())
    other = FactorRiskModel(random_state=7, **MODEL).fit(panel)
    assert not other.eigen_bias_.equals(model.eigen_bias_)
    assert np.allclose(other.eigen_bias_.loc[date], simulated, atol=0.1)
    coarse = FactorRiskModel(eigen_simulations=10, eigen_refresh=5, **MODEL).fit(panel)
    assert np.allclose(coarse.eigen_bias_.loc[date], simulated, atol=0.15)

    for bad in ({"eigen_scale": -0.1}, {"eigen_simulations": 0}, {"eigen_refresh": 0}, {"random_state": -1}):
        with pytest.raises(ValueError, match="eigen_|random_state"):
            FactorRiskModel(**MODEL, **bad)


def test_eigenfactor_adjustment_removes_the_bias_of_hedged_factor_portfolios():
    # 17 factors, scored from the 60th bar on: the correlations of the factors are estimated from few
    # observations per parameter
    panel, _ = simulate_factor_panel(n_dates=420, n_assets=200, n_industries=8, n_styles=8, seed=SEED)
    wide = panel["ret"].unstack()
    options = dict(style_factors=[f"style{k}" for k in range(8)], industry_col="industry", weight_col="mkt_cap")
    bias = {}
    for label, flag in (("adjusted", True), ("plain", False)):
        fitted = FactorRiskModel(eigen_adjust=flag, **options).fit(panel)
        bias[label] = evaluate_risk_model(fitted, wide, start=fitted.first_date(), step=2, n_random=20)["bias"]
    adjusted, plain = bias["adjusted"], bias["plain"]
    # the combinations of factors that look safest, and the portfolio an optimizer builds from them
    assert plain["eigenfactors_low"] > 1.08
    assert adjusted["eigenfactors_low"] < plain["eigenfactors_low"] - 0.05
    assert adjusted["eigenfactors_low"] == pytest.approx(1.0, abs=0.15)
    assert adjusted["min_variance"] < plain["min_variance"] - 0.03
    assert adjusted["min_variance"] == pytest.approx(1.0, abs=0.12)
    # the combinations that look riskiest are over-predicted without the adjustment
    assert plain["eigenfactors_high"] < adjusted["eigenfactors_high"] < 1.05
    # portfolios that are not chosen with the model do not depend on it
    assert adjusted["equal_weight"] == pytest.approx(plain["equal_weight"], abs=0.04)
    assert adjusted["random_long_short"] == pytest.approx(plain["random_long_short"], abs=0.01)


# ---------------------------------------------------------------------------------------------------
# Universe, missing data, listings and delistings
# ---------------------------------------------------------------------------------------------------
def test_estimation_universe_limits_the_regression_not_the_coverage(market, model, caps):
    panel = market[0].copy()
    big = caps.rank(axis=1, ascending=False) <= 80
    panel["in_universe"] = big.stack().reindex(panel.index)
    sub = FactorRiskModel(universe_col="in_universe", **MODEL).fit(panel)
    assert (sub.n_obs_.iloc[1:] == 80).all()
    date = sub.dates_[-1]
    small = big.columns[~big.loc[date]]
    assert len(small) == 40 and set(small) <= set(sub.covariance(date).index)
    assert sub.specific_returns_.loc[date, small].notna().all()
    assert set(sub.pure_factor_portfolios(date).columns) == set(big.columns[big.loc[date]])
    assert sub.factor_returns_["market"].corr(model.factor_returns_["market"]) > 0.9
    w = np.full(120, 1.0 / 120)
    ratio = np.sqrt((w @ sub.covariance(date).loc[caps.columns, caps.columns].to_numpy() @ w)
                    / (w @ model.covariance(date).loc[caps.columns, caps.columns].to_numpy() @ w))
    assert 0.85 < ratio < 1.15


def test_missing_characteristics_capitalizations_and_industries(market):
    panel = market[0].copy()
    tickers = panel.index.get_level_values(1)
    no_style, no_cap, no_industry = "A0003", "A0007", "A0011"
    panel.loc[tickers == no_style, "style0"] = np.nan
    panel.loc[tickers == no_cap, "mkt_cap"] = np.nan
    panel["industry"] = panel["industry"].where(tickers != no_industry)
    fitted = FactorRiskModel(**MODEL).fit(panel)
    date = fitted.dates_[-1]
    covered = fitted.covariance(date).index
    # a missing characteristic is a neutral exposure
    assert fitted.exposures(date, [no_style]).loc[no_style, "style0"] == 0.0
    assert fitted.exposures(date, [no_style]).loc[no_style, "style1"] != 0.0
    # without a capitalization the stock has no regression weight, but it still gets a forecast
    assert no_cap not in fitted.pure_factor_portfolios(date).columns
    assert no_cap in covered and fitted.specific_returns_[no_cap].notna().sum() > 400
    # without an industry the model cannot place the stock
    assert no_industry not in covered and len(covered) == 119
    with pytest.raises(KeyError, match="no exposures or specific risk"):
        fitted.exposures(date, [no_industry])
    assert fitted.exposures(date, [no_industry, no_cap], on_missing="drop").index.tolist() == [no_cap]
    assert (fitted.n_obs_.iloc[1:] == 118).all()


def test_new_listings_get_a_forecast_and_departed_assets_lose_it():
    panel, _ = simulate_factor_panel(n_dates=300, n_assets=100, n_industries=3, n_styles=2, seed=SEED, late_assets=8, delisted_assets=8)
    fitted = FactorRiskModel(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap").fit(panel)
    present = panel["close"].unstack().notna()
    late, gone = present.columns[~present.iloc[0]], present.columns[~present.iloc[-1]]
    assert len(late) == 8 and len(gone) == 8

    for asset in late:
        first = present.index[present[asset]][0]
        variances = fitted.specific_variance(first)
        # on its first day the listing has no specific return yet: it gets the typical risk of its size group
        assert np.isnan(fitted.specific_returns_.loc[first, asset])
        assert variances.min() <= variances[asset] <= variances.max()
        assert asset not in fitted.covariance(present.index[present.index.get_loc(first) - 1]).index
    for asset in gone:
        last = present.index[present[asset]][-1]
        after = present.index[present.index.get_loc(last) + 1]
        assert asset in fitted.covariance(last).index
        assert asset not in fitted.covariance(after).index
        with pytest.raises(KeyError, match="no exposures or specific risk"):
            fitted.specific_variance(after, [asset])
        assert fitted.specific_variance(after, [asset], on_missing="drop").empty
    final = fitted.covariance(fitted.dates_[-1])
    assert final.shape == (92, 92) and np.linalg.eigvalsh(final.to_numpy()).min() > 0.0
    card = evaluate_risk_model(fitted, panel["ret"].unstack(), start=fitted.first_date(), n_random=20)
    assert card["bias"].between(0.8, 1.25).all()


def _market_with_a_late_factor(kind, quiet=False):
    """One factor starts on bar 150: 8 factors before, 9 after. Its first return is that of bar 151 (exposures are lagged)."""
    panel, _ = simulate_factor_panel(n_dates=260, n_assets=150, n_industries=5, n_styles=3, seed=SEED)
    panel = panel.copy()
    dates = panel.index.get_level_values("date")
    days = panel.index.levels[0]
    if kind == "industry":      # the fifth industry is split off from the fourth
        panel.loc[(dates < days[150]) & (panel["industry"] == "IND04"), "industry"] = "IND03"
    else:                       # the third characteristic has no data yet
        panel.loc[dates < days[150], "style2"] = np.nan
    if quiet:                   # prices hardly move on the bar of the new factor's first return
        panel.loc[dates == days[151], "ret"] *= 1e-6
    return panel


@pytest.mark.parametrize(
    "kind, new, peers",
    [("industry", "IND04", ["IND00", "IND01", "IND02", "IND03"]), ("style", "style2", ["style0", "style1"])],
)
def test_a_factor_that_starts_late_is_phased_in(kind, new, peers):
    panel = _market_with_a_late_factor(kind, quiet=True)
    fitted = FactorRiskModel(**MODEL).fit(panel)
    days = fitted.dates_
    assert fitted.factor_returns_[new].first_valid_index() == days[151]

    def variances_and_correlations(bar):
        cov = fitted.factor_covariance(days[bar])
        var = pd.Series(np.diag(cov), index=cov.index)
        return var, (cov / np.sqrt(np.outer(var, var)))[new].drop(new)

    assert (fitted.factor_covariance(days[149])[new] == 0.0).all()
    # as soon as assets load on it, the factor has the median variance of the established factors of its group
    var, corr = variances_and_correlations(150)
    assert var[new] == pytest.approx(var[peers].median(), rel=1e-9)
    assert corr.abs().max() < 1e-9
    # its own estimates take over in proportion to its history: 1/60 after the first return, half after 30
    var, corr = variances_and_correlations(151)
    assert var[new] == pytest.approx(59 / 60 * var[peers].median(), rel=1e-6)
    assert corr.abs().max() < 1.001 / 60
    assert variances_and_correlations(180)[1].abs().max() < 0.501

    # The first return was almost zero. Taken as a variance forecast, it would make the next return look
    # like a huge rise in volatility and the regime adjustment would rescale every factor for months.
    for options in ({}, {"eigen_adjust": False}, {"bias_correction": False}, {"nw_lags": 2, "shrinkage": 0.2}):
        other = FactorRiskModel(**MODEL, **options).fit(panel)
        assert other.regime_multiplier_["factor"].iloc[150:].between(0.7, 1.5).all()
        for bar in (150, 151, 152, 180, 210, 259):
            assert np.linalg.eigvalsh(other.covariance(days[bar]).to_numpy()).min() > 0.0

    # the portfolio that mimics the new factor has the right risk from its first day
    mimic = pd.DataFrame({day: fitted.pure_factor_portfolios(day).loc[new] for day in days[150:]}).T.fillna(0.0)
    card = evaluate_risk_model(fitted, panel["ret"].unstack(), start=days[150], portfolios={"new_factor": mimic}, n_random=10)
    assert 0.85 < card.loc["new_factor", "bias"] < 1.25
    assert card["bias"].between(0.75, 1.3).all()


def test_dates_without_enough_assets_are_reported(market):
    panel = market[0].copy()
    dates = panel.index.get_level_values(0)
    panel["in_universe"] = dates > dates.unique()[100]
    with pytest.warns(RuntimeWarning, match="have no cross-sectional regression"):
        fitted = FactorRiskModel(universe_col="in_universe", **MODEL).fit(panel)
    assert fitted.factor_returns_.iloc[:102].isna().all().all()
    assert fitted.factor_returns_.iloc[102:].notna().all().all()
    assert fitted.first_date() == dates.unique()[161]       # 60 regressions later
    with pytest.raises(ValueError, match="No factor covariance"):
        fitted.covariance(dates.unique()[150])


# ---------------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------------
def test_precision_decomposition_and_beta_are_consistent(market, model, caps):
    date = model.dates_[-1]
    cov = model.covariance(date)
    B, F, d = model.factor_structure(date)
    assert np.allclose(cov.to_numpy(), B.to_numpy() @ F.to_numpy() @ B.to_numpy().T + np.diag(d.to_numpy()))
    assert np.allclose(model.precision(date).to_numpy() @ cov.to_numpy(), np.eye(len(cov)), atol=1e-8)
    assert F.equals(model.factor_covariance(date)) and d.equals(model.specific_variance(date))
    some = ["A0005", "A0001"]
    assert model.covariance(date, some).index.tolist() == some
    assert np.allclose(model.covariance(date, some), cov.loc[some, some])

    rng = np.random.default_rng(SEED)
    w = pd.Series(rng.dirichlet(np.ones(len(cov))), index=cov.index)
    out = model.decompose(w, date)
    assert out["date"] == date
    assert out["total_vol"] == pytest.approx(float(np.sqrt(w @ cov @ w * 252)))
    assert out["total_vol"] ** 2 == pytest.approx(out["factor_vol"] ** 2 + out["specific_vol"] ** 2)
    assert out["factor_contribution"].sum() + out["specific_share"] == pytest.approx(1.0)
    assert out["asset_contribution"].sum() == pytest.approx(1.0)
    assert out["group_contribution"].sum() == pytest.approx(1.0)
    assert set(out["group_contribution"].index) == {"market", "industry", "style", "specific"}
    assert out["exposures"]["market"] == pytest.approx(1.0)
    assert out["uncovered"] == []

    bench = caps.loc[date] / caps.loc[date].sum()
    active = model.decompose(w, date, benchmark=bench)
    assert active["exposures"]["market"] == pytest.approx(0.0, abs=1e-12)
    assert active["total_vol"] == pytest.approx(float(np.sqrt((w - bench) @ cov @ (w - bench) * 252)))
    assert active["total_vol"] < out["total_vol"]
    beta = model.predicted_beta(date, bench)
    assert float(bench @ beta) == pytest.approx(1.0)
    assert np.allclose(beta, cov.to_numpy() @ bench.to_numpy() / float(bench @ cov @ bench))
    with pytest.raises(ValueError, match="no non-zero weight"):
        model.decompose(bench, date, benchmark=bench)
    with pytest.raises(ValueError, match="no weight on assets"):
        model.predicted_beta(date, pd.Series({"NOT_THERE": 1.0}))
    assert model.decompose(pd.Series({"A0000": 0.5, "NOT_THERE": 0.5}), date)["uncovered"] == ["NOT_THERE"]


def test_summary_reports_every_factor(model):
    table = model.summary()
    assert list(table.index) == model.factors_
    assert table["group"].tolist() == ["market"] + ["industry"] * 4 + ["style"] * 3
    assert (table["n_obs"] == 419).all()
    assert table.loc["market", "ann_vol"] == pytest.approx(0.010 * np.sqrt(252), rel=0.2)
    assert table.loc["market", "share_abs_t_above_2"] > 0.5     # the market moves every day
    assert 0.0 < table.attrs["mean_r2"] < 1.0 and table.attrs["mean_n_assets"] == 120
    assert model.t_stats_.shape == model.factor_returns_.shape
    assert model.specific_returns_.shape == (420, 120)
    assert model.regime_multiplier_.columns.tolist() == ["factor", "specific", "market"]


def test_input_validation(market):
    panel = market[0]
    with pytest.raises(ValueError, match="at least one factor"):
        FactorRiskModel(market_factor=False)
    with pytest.raises(ValueError, match="duplicates"):
        FactorRiskModel(style_factors=["a", "a"])
    with pytest.raises(ValueError, match="regression_weights"):
        FactorRiskModel(regression_weights="cap")
    with pytest.raises(ValueError, match="needs weight_col"):
        FactorRiskModel(regression_weights="sqrt_cap")
    with pytest.raises(ValueError, match="vol_half_life"):
        FactorRiskModel(vol_half_life=0)
    with pytest.raises(ValueError, match="shrinkage"):
        FactorRiskModel(shrinkage=1.5)
    with pytest.raises(ValueError, match="exposure_lag"):
        FactorRiskModel(exposure_lag=-1)
    with pytest.raises(RuntimeError, match="fitted first"):
        FactorRiskModel().covariance("2020-01-01")
    with pytest.raises(TypeError, match="indexed by"):
        FactorRiskModel().fit(panel.reset_index())
    with pytest.raises(ValueError, match="missing column"):
        FactorRiskModel(style_factors=["nope"]).fit(panel)
    with pytest.raises(ValueError, match="column of returns or"):
        FactorRiskModel().fit(panel[["mkt_cap"]])
    with pytest.raises(ValueError, match="duplicate"):
        FactorRiskModel().fit(pd.concat([panel.iloc[:500], panel.iloc[:500]]))
    with pytest.raises(ValueError, match="collide"):
        FactorRiskModel(style_factors=["IND00"], industry_col="industry").fit(panel.assign(IND00=1.0))
    with pytest.raises(ValueError, match="No cross-sectional regression"):
        FactorRiskModel(min_assets=500).fit(panel)
    fitted = FactorRiskModel().fit(panel)
    with pytest.raises(ValueError, match="before the first date"):
        fitted.covariance("2000-01-01")
    # a missing date sorts after every date: it must not return the newest forecast
    for missing in (None, pd.NaT, np.nan, np.datetime64("NaT")):
        for read in (fitted.covariance, fitted.exposures, fitted.factor_covariance, fitted.specific_variance,
                     fitted.factor_structure):
            with pytest.raises(ValueError, match="The date is missing"):
                read(missing)
    assert fitted.exposures(fitted.dates_[-1] + pd.Timedelta(days=30)).equals(fitted.exposures(fitted.dates_[-1]))
    with pytest.raises(ValueError, match="No factor covariance"):
        fitted.covariance(fitted.dates_[5])
    with pytest.raises(ValueError, match="on_missing"):
        fitted.covariance(fitted.dates_[-1], on_missing="skip")
    short = FactorRiskModel(min_history=500).fit(panel)
    with pytest.raises(ValueError, match="fewer than 500 regressions"):
        short.first_date()


# ---------------------------------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------------------------------
def test_qlike_and_bias_statistic_on_known_cases():
    rng = np.random.default_rng(SEED)
    r = rng.normal(0.0, 0.02, size=20000)
    assert bias_statistic(r, 0.02) == pytest.approx(1.0, abs=0.03)
    assert bias_statistic(r, 0.01) == pytest.approx(2.0, abs=0.06)
    # the true variance has the lowest loss, and under-prediction costs more than over-prediction
    true, low, high = qlike(r, 0.02 ** 2), qlike(r, (0.02 / 1.5) ** 2), qlike(r, (0.02 * 1.5) ** 2)
    assert true < high < low
    assert true == pytest.approx(1.27, abs=0.05)                 # E[z^2 - log z^2 - 1] for a normal z
    assert qlike([0.1, -0.1], [0.01, 0.01]) == pytest.approx(0.0, abs=1e-12)
    assert qlike([0.1, np.nan, 0.0, 0.2], [0.01, 0.01, 0.01, np.nan]) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(qlike([0.0], [0.01])) and np.isnan(bias_statistic([0.1], [0.1]))


def test_scorecard_recognizes_the_true_covariance_and_a_wrong_one(market, wide, caps):
    truth = market[1]

    def true_model(scale):
        def covariance(date, assets):
            cov = pd.DataFrame(scale * _true_covariance(truth, caps, date), index=wide.columns, columns=wide.columns)
            return cov.loc[assets, assets]
        return covariance

    right = evaluate_risk_model(true_model(1.0), wide, step=2, caps=caps, n_random=30)
    n = right.attrs["n_dates"]
    assert n == 210
    assert (right["bias"] - 1.0).abs().max() < 3.0 / np.sqrt(2.0 * n)        # three standard errors
    assert right.attrs["mahalanobis_mean"] == pytest.approx(1.0, abs=0.03)
    assert right.attrs["mahalanobis_var"] == pytest.approx(right.attrs["mahalanobis_var_ideal"], rel=0.4)
    assert right.attrs["mahalanobis_var_ideal"] == pytest.approx(2.0 / 120)
    assert (right["predicted_vol"] / right["realized_vol"]).between(0.85, 1.15).all()

    too_high = evaluate_risk_model(true_model(4.0), wide, step=2, caps=caps, n_random=30)
    assert np.allclose(too_high["bias"], right["bias"] / 2.0)
    assert np.allclose(too_high["predicted_vol"], 2.0 * right["predicted_vol"])
    assert (too_high["qlike"] > right["qlike"]).all() and (too_high["mse"] > right["mse"]).all()
    assert too_high.attrs["mahalanobis_mean"] == pytest.approx(right.attrs["mahalanobis_mean"] / 4.0)


def test_scorecard_options(model, wide, caps):
    fixed = pd.Series(0.1, index=wide.columns[:10])
    moving = caps.div(caps.sum(axis=1), axis=0).iloc[::20]
    universe = caps.rank(axis=1, ascending=False) <= 60
    card = evaluate_risk_model(model, wide, start=model.first_date(), step=5, horizon=5, universe=universe,
                               portfolios={"ten_names": fixed, "cap_mix": moving}, n_random=10)
    assert list(card.index) == ["equal_weight", "ten_names", "cap_mix", "random_long_only", "random_long_short", "min_variance"]
    assert card.attrs["mean_assets"] == 60
    assert card.attrs["n_dates"] == 71
    assert card["bias"].between(0.7, 1.4).all()
    daily = evaluate_risk_model(model, wide, start=model.first_date(), step=5, universe=universe, n_random=10)
    assert card.loc["equal_weight", "predicted_vol"] == pytest.approx(daily.loc["equal_weight", "predicted_vol"], rel=0.05)
    with pytest.raises(ValueError, match="step and horizon"):
        evaluate_risk_model(model, wide, step=0)
    with pytest.raises(ValueError, match="No forecast date"):
        evaluate_risk_model(model, wide, end=wide.index[10])
    with pytest.raises(TypeError, match="wide DataFrame"):
        evaluate_risk_model(model, wide.stack())
    with pytest.raises(ValueError, match="models is empty"):
        compare_risk_models({}, wide)


def test_scorecard_scores_eigenfactor_portfolios_of_factor_models(model, wide, caps):
    start = wide.index[300]
    card = evaluate_risk_model(model, wide, start=start, n_random=10)
    rows = ["eigenfactors_low", "eigenfactors_high"]
    assert (card.loc[rows, "n_obs"] == card.attrs["n_dates"]).all()
    assert card.loc[rows, "bias"].between(0.8, 1.25).all()
    # ranked by predicted factor risk
    assert card.loc["eigenfactors_high", "predicted_vol"] > card.loc["eigenfactors_low", "predicted_vol"]
    assert card.loc["eigenfactors_high", "realized_vol"] > card.loc["eigenfactors_low", "realized_vol"]

    # only for factor models, only on request, and only when the tested assets hold the pure factor portfolios
    sample = RollingCovariance(wide, "ledoit_wolf", window=200)
    assert "eigenfactors_low" not in evaluate_risk_model(sample, wide, start=start, step=10, n_random=10).index
    assert "eigenfactors_low" not in evaluate_risk_model(model, wide, start=start, step=10, n_random=10, eigenfactors=False).index
    narrow = caps.rank(axis=1, ascending=False) <= 60
    assert "eigenfactors_low" not in evaluate_risk_model(model, wide, start=start, step=10, n_random=10, universe=narrow).index
    table = compare_risk_models({"factor": model, "sample": sample}, wide, start=start, step=10, n_random=10)
    assert ("factor", "eigenfactors_low") in table.index and ("sample", "eigenfactors_low") not in table.index


def test_scorecard_and_adjustment_follow_a_factor_that_appears_later():
    panel = _market_with_a_late_factor("industry")
    fitted = FactorRiskModel(**MODEL).fit(panel)
    # the adjustment covers the factors with a full history: the new one joins with its 60th return
    adjusted = fitted.eigen_bias_.notna().sum(axis=1)
    assert adjusted.iloc[209] == 8 and adjusted.iloc[210] == 9
    # two eigenfactors per third while there are 8 factors, three afterwards
    card = evaluate_risk_model(fitted, panel["ret"].unstack(), start=fitted.first_date(), n_random=10)
    rows = ["eigenfactors_low", "eigenfactors_high"]
    assert np.isfinite(card.loc[rows].to_numpy()).all()
    assert (card.loc[rows, "n_obs"] == card.attrs["n_dates"]).all()
    assert card.loc[rows, "bias"].between(0.7, 1.4).all()


def test_scorecard_by_period_scores_the_eigenfactor_portfolios_of_each_period():
    panel = _market_with_a_late_factor("industry")
    fitted = FactorRiskModel(**MODEL).fit(panel)
    wide_returns, days = panel["ret"].unstack(), fitted.dates_
    # the eigenfactor families are two portfolios wide in the first period and three in the second
    periods = {"eight factors": (fitted.first_date(), days[149]), "nine factors": (days[150], None)}
    card = evaluate_risk_model(fitted, wide_returns, start=fitted.first_date(), n_random=10, periods=periods)
    assert list(card.index.get_level_values("period").unique()) == ["all", *periods]
    for name, (first, last) in periods.items():
        alone = evaluate_risk_model(fitted, wide_returns, start=first, end=last, n_random=10)
        part = card.xs(name, level="period")
        assert list(part.index) == list(alone.index) and {"eigenfactors_low", "eigenfactors_high"} <= set(part.index)
        assert np.allclose(part.to_numpy(dtype=float), alone.to_numpy(dtype=float), rtol=1e-9, atol=0.0)
        assert card.attrs["periods"][name]["n_dates"] == alone.attrs["n_dates"]
    without = evaluate_risk_model(fitted, wide_returns, start=fitted.first_date(), n_random=10, periods=periods, eigenfactors=False)
    assert not without.index.get_level_values("test").str.startswith("eigenfactors").any()
    assert np.allclose(without.to_numpy(dtype=float), card.loc[without.index].to_numpy(dtype=float))


def test_rolling_covariance_uses_only_the_window_up_to_the_date(wide):
    rolling = RollingCovariance(wide, estimator="covariance", window=100)
    date = wide.index[200]
    cov = rolling.covariance(date)
    assert np.allclose(cov, wide.loc[:date].iloc[-100:].cov())
    later = wide.copy()
    later.iloc[201:] *= 3.0
    assert np.allclose(RollingCovariance(later, estimator="covariance", window=100).covariance(date), cov)
    shrunk = RollingCovariance(wide, estimator="ledoit_wolf", window=100).covariance(date, ["A0002", "A0001"])
    assert shrunk.index.tolist() == ["A0002", "A0001"]
    assert np.allclose(shrunk, RiskMetrics.ledoit_wolf(wide.loc[:date, ["A0002", "A0001"]].iloc[-100:]))

    holes = wide.copy()
    holes.loc[wide.index[150:160], "A0000"] = np.nan
    strict = RollingCovariance(holes, estimator="covariance", window=100)
    with pytest.raises(KeyError, match="lack 100 returns"):
        strict.covariance(date)
    assert "A0000" not in strict.covariance(date, on_missing="drop").index
    lenient = RollingCovariance(holes, estimator="covariance", window=100, min_periods=80)
    assert "A0000" in lenient.covariance(date).index
    with pytest.raises(ValueError, match="Fewer than 100 bars"):
        rolling.covariance(wide.index[50])
    with pytest.raises(ValueError, match="no estimator named"):
        RollingCovariance(wide, estimator="not_an_estimator")
    with pytest.raises(TypeError, match="wide DataFrame"):
        RollingCovariance(wide.stack())
