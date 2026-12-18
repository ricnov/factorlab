"""
Tests of what the factor risk model does for assets it knows little about: fitted values for missing style
exposures (USE4 methodology notes, section 2.2) and the structural specific risk of short histories
(section 5.1).

They run on simulated markets (`factorlab.risk.simulate_factor_panel`) where the exposures and the specific
volatilities that generated the returns are known. Thresholds were chosen to hold for any random seed, not
only for `SEED`.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, simulate_factor_panel
from factorlab.risk.factor_model import _fitted_exposures

SEED = 11
STYLES = ["style0", "style1", "style2"]
MODEL = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
N_LATE = 60


def _hide_start(panel, assets, bars):
    """The panel with the style characteristics of `assets` unknown for their first `bars` rows."""
    out = panel.copy()
    order = out.groupby(level=1).cumcount().to_numpy()
    mine = np.isin(out.index.get_level_values(1).to_numpy(), assets)
    out.loc[mine & (order < bars), STYLES] = np.nan
    return out


def _bias(fitted, assets, first, last):
    """Bias statistic of the specific returns number `first` to `last - 1` of every asset, pooled."""
    z = fitted.standardized_specific_returns()[assets]
    age = fitted.specific_returns_[assets].notna().cumsum()
    picked = z.where((age >= first) & (age < last)).to_numpy()
    return float(np.sqrt(np.nanmean(picked ** 2)))


@pytest.fixture(scope="module")
def young():
    """
    A market where 60 stocks are listed late and get their style characteristics only after 100 bars, with
    style factors volatile enough for that to matter; and three models of it.
    """
    panel, truth = simulate_factor_panel(n_dates=700, n_assets=300, n_industries=6, n_styles=3, seed=SEED, late_assets=N_LATE,
                                         style_vol=0.008, specific_vol=0.015, style_structure=0.5, specific_vol_style=0.3)
    late = panel.index.get_level_values(1).unique().to_numpy()[-N_LATE:]
    short = _hide_start(panel, late, 100)
    models = {
        "old": FactorRiskModel(specific_structural=False, **MODEL).fit(short),
        "new": FactorRiskModel(**MODEL).fit(short),
        "fit": FactorRiskModel(missing_exposures="fit", **MODEL).fit(short),
    }
    return short, truth, late, models


def test_fitted_exposures_follow_the_industry_and_the_size():
    rng = np.random.default_rng(3)
    codes = np.repeat([0, 1], 20)
    cap = np.exp(rng.normal(9.0, 1.0, size=40))
    line = np.where(codes == 0, 1.0, -0.5) + 0.3 * np.log(cap)          # two industries, the same slope on size
    Z = np.column_stack([line, -2.0 * line])
    Z[[3, 25], 0] = np.nan
    Z[7, 1] = np.nan
    everyone = np.ones(40, dtype=bool)
    fit = _fitted_exposures(Z, everyone, cap, codes, 2)
    assert fit.shape == Z.shape
    assert np.allclose(fit[:, 0], line) and np.allclose(fit[:, 1], -2.0 * line)     # also where the value was missing

    # the estimation universe supplies the line: values outside it are not used, and are fitted all the same
    wild = Z.copy()
    wild[30:, 0] += 5.0
    inside = everyone.copy()
    inside[30:] = False
    assert np.allclose(_fitted_exposures(wild, inside, cap, codes, 2)[:, 0], line)

    # an asset without capitalization gets the mean of its industry (weighted like the regressions)
    blind = cap.copy()
    blind[3] = np.nan
    w = np.sqrt(cap)
    peers = (codes == 0) & (np.arange(40) != 3)
    assert _fitted_exposures(Z, everyone, blind, codes, 2)[3, 0] == pytest.approx(float(w[peers] @ line[peers] / w[peers].sum()))

    # an industry with fewer than three values, and an asset without an industry, fall back on the whole cross-section
    thin = codes.copy()
    thin[:2], thin[2] = 2, -1
    flat = np.full((40, 1), 0.7)
    flat[0, 0] = np.nan
    out = _fitted_exposures(flat, everyone, cap, thin, 3)
    assert out[0, 0] == pytest.approx(0.7) and out[2, 0] == pytest.approx(0.7)

    # without capitalizations: the plain mean of the industry
    plain = np.where(codes == 0, 2.0, -1.0)[:, None] + rng.normal(0.0, 0.1, size=(40, 1))
    out = _fitted_exposures(plain, everyone, None, codes, 2)
    assert out[5, 0] == pytest.approx(float(plain[:20, 0].mean())) and out[35, 0] == pytest.approx(float(plain[20:, 0].mean()))

    # fewer than three values: nothing to fit
    few = np.full((40, 2), np.nan)
    few[:2, 0] = 1.0
    few[:, 1] = line
    out = _fitted_exposures(few, everyone, cap, codes, 2)
    assert np.isnan(out[:, 0]).all() and np.allclose(out[:, 1], line)


def test_fit_changes_nothing_when_nothing_is_missing():
    panel, _ = simulate_factor_panel(n_dates=200, n_assets=60, n_industries=3, n_styles=3, seed=SEED)
    date = panel.index.get_level_values(0).unique()[-1]
    zero = FactorRiskModel(**MODEL).fit(panel)
    fit = FactorRiskModel(missing_exposures="fit", **MODEL).fit(panel)
    assert np.array_equal(zero.exposures(date).to_numpy(), fit.exposures(date).to_numpy())
    assert np.array_equal(zero.covariance(date).to_numpy(), fit.covariance(date).to_numpy())
    with pytest.raises(ValueError, match="missing_exposures"):
        FactorRiskModel(missing_exposures="mean", **MODEL)


def test_a_fitted_exposure_is_no_value_that_no_asset_has():
    panel, _ = simulate_factor_panel(n_dates=160, n_assets=60, n_industries=3, n_styles=3, seed=SEED, style_structure=0.6)
    tickers = panel.index.get_level_values(1)
    tiny = tickers.unique()[0]
    panel.loc[tickers == tiny, "mkt_cap"] *= 1e-6          # far below every other company: the slope on size would run away
    short = _hide_start(panel, [tiny], 160)
    date = panel.index.get_level_values(0).unique()[-1]
    # exposures the model standardizes are clipped like every exposure
    clipped = FactorRiskModel(missing_exposures="fit", **MODEL).fit(short).exposures(date)[STYLES]
    assert (clipped.loc[tiny].abs() <= 3.0 + 1e-9).all() and (clipped.loc[tiny].abs() > 2.9).any()
    # exposures used as they are, here on a scale of their own, stay within the values the others have
    short[STYLES] = 100.0 * short[STYLES]
    own = FactorRiskModel(missing_exposures="fit", standardize=False, **MODEL).fit(short).exposures(date)[STYLES]
    others = own.drop(index=tiny)
    assert ((own.loc[tiny] >= others.min() - 1e-9) & (own.loc[tiny] <= others.max() + 1e-9)).all()
    at_edge = np.isclose(own.loc[tiny], others.min()) | np.isclose(own.loc[tiny], others.max())
    assert at_edge.any() and (own.loc[tiny].abs() > 50.0).any()


@pytest.mark.parametrize("structure", [0.6, 0.0])
def test_missing_exposures_are_fitted_from_industry_and_size(structure):
    panel, truth = simulate_factor_panel(n_dates=200, n_assets=300, n_industries=6, n_styles=3, seed=SEED, style_structure=structure)
    assets = panel.index.get_level_values(1).unique().to_numpy()
    hidden = np.random.default_rng(SEED).choice(assets, size=60, replace=False)
    short = panel.copy()
    short.loc[np.isin(short.index.get_level_values(1).to_numpy(), hidden), STYLES] = np.nan
    date = short.index.get_level_values(0).unique()[-1]
    true = pd.DataFrame(truth["exposures"][-1][:, -3:], index=assets, columns=STYLES).loc[hidden]

    zero = FactorRiskModel(**MODEL).fit(short).exposures(date).loc[hidden, STYLES]
    fitted_model = FactorRiskModel(missing_exposures="fit", **MODEL).fit(short)
    fit = fitted_model.exposures(date).loc[hidden, STYLES]
    assert (zero.to_numpy() == 0.0).all()                              # a missing exposure reads as the average stock
    assert np.isfinite(fit.to_numpy()).all() and np.abs(fit.to_numpy()).max() <= fitted_model.exposure_clip
    ratio = float(((fit - true) ** 2).to_numpy().mean() / ((zero - true) ** 2).to_numpy().mean())
    if structure:
        assert ratio < 0.6                                             # industry and size explain 60% of a characteristic
        assert np.corrcoef(fit.to_numpy().ravel(), true.to_numpy().ravel())[0, 1] > 0.6
    else:
        assert 0.85 < ratio < 1.2                                      # nothing to find: no better than zero, and hardly worse
    # the stocks that have their characteristics keep them
    others = [a for a in assets if a not in set(hidden)]
    assert np.array_equal(fitted_model.exposures(date).loc[others, STYLES].to_numpy(),
                          FactorRiskModel(**MODEL).fit(short).exposures(date).loc[others, STYLES].to_numpy())


def test_young_stocks_without_exposures_get_a_calibrated_specific_risk(young):
    _, _, late, models = young
    # The old stand-in is the typical variance of stocks whose exposures are known. A stock without its exposures
    # has more left unexplained: what the factors it cannot be placed on do to it.
    assert _bias(models["old"], late, 1, 20) > 1.12
    assert _bias(models["old"], late, 1, 20) - _bias(models["new"], late, 1, 20) > 0.12
    for name in ("new", "fit"):
        assert 0.85 < _bias(models[name], late, 1, 20) < 1.12
        assert 0.88 < _bias(models[name], late, 20, 60) < 1.10
        assert 0.90 < _bias(models[name], late, 60, 100) < 1.12

    def qlike(fitted):
        v = fitted.specific_variances()[late].shift(1)
        e = fitted.specific_returns_[late]
        age = e.notna().cumsum()
        loss = (e ** 2 / v + np.log(v)).where((age >= 2) & (age < 60))
        return float(np.nanmean(loss.to_numpy()))

    assert qlike(models["new"]) < qlike(models["old"])
    assert qlike(models["fit"]) < qlike(models["old"]) - 0.05


def test_fitted_exposures_leave_less_factor_risk_in_the_specific_returns(young):
    _, _, late, models = young
    # the same stocks on the same days: with fitted exposures the regressions explain more of their returns
    def mean_square(fitted):
        e = fitted.specific_returns_[late]
        age = e.notna().cumsum()
        return float(np.nanmean((e.where(age <= 100) ** 2).to_numpy()))

    assert mean_square(models["fit"]) < 0.93 * mean_square(models["new"])
    # and the model adds less for what the missing exposures leave open
    first = models["new"].specific_returns_[late].notna().cumsum() == 1
    added_zero = float(np.nanmean(models["new"].specific_variances()[late].where(first).to_numpy()))
    added_fit = float(np.nanmean(models["fit"].specific_variances()[late].where(first).to_numpy()))
    assert added_fit < added_zero


def test_structural_specific_risk_reads_the_exposures():
    panel, truth = simulate_factor_panel(n_dates=700, n_assets=300, n_industries=6, n_styles=3, seed=SEED, late_assets=N_LATE,
                                         specific_vol_style=0.5)
    late = panel.index.get_level_values(1).unique().to_numpy()[-N_LATE:]
    true = truth["specific_volatility"][late].shift(-1)                # the volatility of the next bar
    error = {}
    for name, kwargs in (("old", {"specific_structural": False}), ("new", {})):
        fitted = FactorRiskModel(**MODEL, **kwargs).fit(panel)
        age = fitted.specific_returns_[late].notna().cumsum()
        log_error = (0.5 * np.log(fitted.specific_variances()[late]) - np.log(true)).where((age >= 1) & (age < 10))
        error[name] = float(np.sqrt(np.nanmean(log_error.to_numpy() ** 2)))
        if name == "new":
            assert 0.85 < _bias(fitted, late, 2, 21) < 1.10
    # a stock's specific volatility rises with its first style: the median of its size group cannot know, a regression can
    assert error["new"] < 0.85 * error["old"]


def test_own_history_gains_weight_with_every_return():
    model = FactorRiskModel(specific_min_obs=60, **MODEL)
    counts = np.array([0, 5, 40, 120, 252, 600])
    # against the typical variance of the size group: a straight line to `specific_min_obs` returns
    assert np.allclose(model._history_weight(counts), [0.0, 5 / 60, 40 / 60, 1.0, 1.0, 1.0])
    # against the structural variance: sooner at first, and the stand-in keeps a say for a year
    w = model._history_weight(counts, 252.0)
    assert w[0] == 0.0 and w[2] == pytest.approx(0.5 * 292 / 252) and w[4] == pytest.approx(1.0) and w[5] == 1.0
    assert w[1] > 5 / 60 and w[3] < 1.0
    assert (np.diff(model._history_weight(np.arange(0, 300), 252.0)) >= 0.0).all()
    # in a model that is 120 bars old, an asset with 120 returns lacks nothing
    early = model._history_weight(counts, 120.0)
    assert early[2] == pytest.approx(0.5 * 160 / 120) and early[3] == pytest.approx(1.0) and early[4] == 1.0


def test_a_panel_without_short_histories_does_not_change():
    panel, _ = simulate_factor_panel(n_dates=400, n_assets=120, n_industries=4, n_styles=3, seed=SEED)
    dates = panel.index.get_level_values(0).unique()
    new = FactorRiskModel(**MODEL).fit(panel)
    old = FactorRiskModel(specific_structural=False, **MODEL).fit(panel)
    # every asset is as old as the model: also in the model's first year, each keeps its own variance
    assert np.array_equal(new.specific_variances().to_numpy(), old.specific_variances().to_numpy(), equal_nan=True)
    for date in (dates[100], dates[-1]):
        assert np.array_equal(new.covariance(date).to_numpy(), old.covariance(date).to_numpy())


def test_assets_with_a_full_history_keep_their_risk(young):
    short, _, late, models = young
    new, old = models["new"], models["old"]
    dates = new.dates_
    # the factors never differ: their returns and their covariance do not depend on the specific risk of short histories
    pd.testing.assert_frame_equal(new.factor_returns_, old.factor_returns_)
    pd.testing.assert_frame_equal(new.specific_returns_, old.specific_returns_)
    for date in (dates[200], dates[400], dates[-1]):
        assert np.array_equal(new.factor_covariance(date).to_numpy(), old.factor_covariance(date).to_numpy())
    # Without the two steps that look across assets (the regime adjustment and the shrinkage towards the size
    # group), the variance of an asset with a full history is the same number under both rules ...
    plain = dict(regime_half_life=None, specific_shrinkage=0.0, **MODEL)
    before = FactorRiskModel(specific_structural=False, **plain).fit(short).specific_variances()
    after = FactorRiskModel(**plain).fit(short).specific_variances()
    age = new.specific_returns_.notna().cumsum()
    seasoned = (age >= 252).to_numpy()
    assert np.isfinite(after.to_numpy()[seasoned]).sum() > 50_000
    assert np.array_equal(after.to_numpy()[seasoned], before.to_numpy()[seasoned])
    # ... while the young assets get another one
    fresh = (after / before)[late].where((age[late] >= 1) & (age[late] < 60)).to_numpy()
    assert np.nanmean(np.abs(fresh - 1.0)) > 0.10
    # with both steps on, assets with a full history stay calibrated
    for fitted in (new, old):
        z = fitted.standardized_specific_returns().to_numpy()[seasoned]
        assert 0.96 < float(np.sqrt(np.nanmean(z ** 2))) < 1.06


def _stand_in_times_four(monkeypatch):
    """Every structural variance four times what the regression says: a stand-in that is plainly wrong."""
    original = FactorRiskModel._structural_variance
    monkeypatch.setattr(FactorRiskModel, "_structural_variance", lambda self, *args: 4.0 * original(self, *args))


def test_the_regime_adjustment_is_read_from_full_histories(young, monkeypatch):
    short, _, late, _ = young
    settings = dict(specific_shrinkage=0.0, **MODEL)
    fitted = FactorRiskModel(**settings).fit(short)
    _stand_in_times_four(monkeypatch)
    wrong = FactorRiskModel(**settings).fit(short)
    age = fitted.specific_returns_.notna().cumsum()
    ratio = wrong.specific_variances() / fitted.specific_variances()
    # the young assets take the wrong stand-in ...
    assert np.nanmean(ratio[late].where((age[late] >= 1) & (age[late] < 20)).to_numpy()) > 1.5
    # ... and it is no news about the volatility regime: with capitalization weights one large young asset would
    # otherwise move the specific risk of every other. Not one digit of the others changes.
    assert np.array_equal(wrong.regime_multiplier_["specific"].to_numpy(), fitted.regime_multiplier_["specific"].to_numpy())
    seasoned = (age >= 252).to_numpy()
    assert np.array_equal(wrong.specific_variances().to_numpy()[seasoned], fitted.specific_variances().to_numpy()[seasoned])


def test_few_full_histories_and_every_asset_counts_in_the_regime_adjustment(monkeypatch):
    # 20 stocks from the start, 80 listed together at bar 300
    panel, _ = simulate_factor_panel(n_dates=600, n_assets=100, n_industries=2, n_styles=2, seed=SEED)
    dates = panel.index.get_level_values(0)
    assets = panel.index.get_level_values(1)
    short = panel[(dates >= dates.unique()[300]) | assets.isin(assets.unique()[:20])]
    settings = dict(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", specific_shrinkage=0.0)
    fitted = FactorRiskModel(**settings).fit(short)
    _stand_in_times_four(monkeypatch)
    wrong = FactorRiskModel(**settings).fit(short)
    right, moved = fitted.regime_multiplier_["specific"].to_numpy(), wrong.regime_multiplier_["specific"].to_numpy()
    # until the 80 have the 60 returns the structural model asks of the stocks it is fitted on, there is no structural value
    assert np.array_equal(moved[:361], right[:361]) and moved[361] != right[361]
    # From then on they lean on it for the rest of their first year. Twenty full histories are too few to read the
    # regime from, so every stock counts, against its whole forecast: a stand-in that is too high shows.
    assert (moved[400:540] < right[400:540]).all() and moved[420] < 0.90 * right[420]
    # once the 80 have a full history (bar 552) the stand-in has no say, and what it left in the adjustment fades
    assert abs(moved[-1] / right[-1] - 1.0) < 0.5 * abs(moved[552] / right[552] - 1.0)


def test_small_universe_keeps_the_typical_variance():
    # too few stocks for the regression of the structural model: nothing changes, to the last digit
    panel, _ = simulate_factor_panel(n_dates=400, n_assets=24, n_industries=2, n_styles=2, seed=SEED, late_assets=4)
    late = panel.index.get_level_values(1).unique().to_numpy()[-4:]
    short = panel.copy()
    order = short.groupby(level=1).cumcount().to_numpy()
    short.loc[np.isin(short.index.get_level_values(1).to_numpy(), late) & (order < 50), ["style0", "style1"]] = np.nan
    small = dict(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", missing_exposures="fit")
    fitted = FactorRiskModel(**small).fit(short)
    plain = FactorRiskModel(specific_structural=False, **small).fit(short)
    variances = fitted.specific_variances()
    assert np.array_equal(variances.to_numpy(), plain.specific_variances().to_numpy(), equal_nan=True)
    date = short.index.get_level_values(0).unique()[-1]
    assert np.array_equal(fitted.covariance(date).to_numpy(), plain.covariance(date).to_numpy())
    last = variances.iloc[-1]
    assert np.isfinite(last.to_numpy()).all() and (last > 0.0).all()
    age = fitted.specific_returns_[late].notna().cumsum()
    first = variances[late].where((age >= 1) & (age < 5)).to_numpy()
    assert np.isfinite(first).sum() > 0 and np.nanmin(first) > 0.0
    typical = float(np.sqrt(np.nanmedian(variances.iloc[-1].to_numpy())))
    assert 0.3 * typical < float(np.sqrt(np.nanmean(first))) < 3.0 * typical


def test_simulator_ties_characteristics_to_industry_and_size():
    kwargs = dict(n_dates=120, n_assets=300, n_industries=6, n_styles=3, seed=SEED)
    plain_panel, plain = simulate_factor_panel(**kwargs)
    tied_panel, tied = simulate_factor_panel(style_structure=0.6, **kwargs)

    def explained(panel, truth):
        """Share of the variance of the true style exposures, on the last date, that industry and size explain."""
        last = panel.xs(panel.index.get_level_values(0).unique()[-1], level=0)
        X = np.column_stack([pd.get_dummies(last["industry"]).to_numpy(dtype=float), np.log(last["mkt_cap"].to_numpy())])
        y = truth["exposures"][-1][:, -3:]
        residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        return 1.0 - residual.var(axis=0) / y.var(axis=0)

    assert (explained(plain_panel, plain) < 0.12).all()
    assert (explained(tied_panel, tied) > 0.4).all() and (explained(tied_panel, tied) < 0.8).all()
    # the shocks are the same: only the characteristics, and what follows from them, differ
    pd.testing.assert_frame_equal(plain["specific_returns"], tied["specific_returns"])
    assert np.array_equal(plain["factor_returns"]["market"].to_numpy(), tied["factor_returns"]["market"].to_numpy(), equal_nan=True)
    assert not np.allclose(plain_panel["style0"].to_numpy(), tied_panel["style0"].to_numpy())
    with pytest.raises(ValueError, match="style_structure"):
        simulate_factor_panel(style_structure=1.0, **kwargs)


def test_simulator_ties_specific_volatility_to_the_first_style():
    kwargs = dict(n_dates=400, n_assets=200, n_industries=4, n_styles=3, seed=SEED)
    _, plain = simulate_factor_panel(**kwargs)
    base = np.outer(plain["vol_scale"].to_numpy(), plain["specific_vol"].to_numpy())
    path = plain["specific_volatility"].to_numpy()
    assert np.isnan(path[0]).all() and np.allclose(path[1:], base[1:])   # the first bar has no return

    slope = 0.4
    _, tilted = simulate_factor_panel(specific_vol_style=slope, **kwargs)
    path = tilted["specific_volatility"].to_numpy()
    exposure = tilted["exposures"][:, :, -3]                             # row t drives the returns of t + 1
    tilt = np.log(path[1:] / base[1:]) - slope * exposure[:-1]
    assert np.allclose(tilt, tilt[:, :1])                                # one constant per date beside the slope ...
    assert np.allclose(((path[1:] / base[1:]) ** 2).mean(axis=1), 1.0)   # ... which keeps the mean variance of the date
    standardized = tilted["specific_returns"].to_numpy()[1:] / path[1:]
    assert standardized.std() == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError, match="specific_vol_style"):
        simulate_factor_panel(n_dates=50, n_assets=20, n_industries=2, n_styles=0, specific_vol_style=0.3)
