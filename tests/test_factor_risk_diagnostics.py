"""Stability and collinearity diagnostics of the style exposures of the factor risk model."""
import numpy as np
import pytest

from factorlab.risk import FactorRiskModel, simulate_factor_panel

SEED = 11
STYLES = ["style0", "style1", "style2", "fast", "twin", "sparse"]


@pytest.fixture(scope="module")
def market():
    panel, _ = simulate_factor_panel(n_dates=260, n_assets=160, n_industries=4, n_styles=3, seed=SEED)
    rng = np.random.default_rng(SEED + 100)
    panel = panel.copy()
    assets = panel.index.get_level_values(1)
    panel["fast"] = rng.normal(size=len(panel))                               # a new value every day
    panel["twin"] = panel["style0"] + 0.15 * rng.normal(size=len(panel))      # almost a copy of style0
    names = assets.unique()
    without = set(names[rng.permutation(len(names))[: int(0.3 * len(names))]])
    panel["sparse"] = panel["style2"].where(~assets.isin(without))            # missing for three stocks in ten
    model = FactorRiskModel(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap").fit(panel)
    return panel, model


def weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    a, b = a - np.sum(w * a) / w.sum(), b - np.sum(w * b) / w.sum()
    return float(np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))


def test_layout_and_what_the_numbers_say(market):
    panel, model = market
    diag = model.exposure_diagnostics()
    assert list(diag.index) == STYLES and diag.index.name == "style"
    assert list(diag.columns) == ["coverage", "stability", "stability_min", "vif", "vif_max"]
    assert diag.attrs["step"] == 21
    by_date = diag.attrs["stability"]
    assert list(by_date.columns) == STYLES and by_date.index.equals(diag.attrs["vif"].index)
    dates = panel.index.get_level_values(0).unique().sort_values()
    assert by_date.index.equals(dates[::21])
    assert np.allclose(diag["stability"], by_date.mean()) and np.allclose(diag["stability_min"], by_date.min())
    assert np.allclose(diag["vif"], diag.attrs["vif"].mean()) and np.allclose(diag["vif_max"], diag.attrs["vif"].max())
    # the last sampled date has no date a month later to compare with
    assert by_date.iloc[-1].isna().all() and by_date.iloc[:-1].notna().all().all()

    # a characteristic redrawn every day is not stable; the simulated styles drift slowly
    assert abs(diag.loc["fast", "stability"]) < 0.15
    assert (diag.loc[["style0", "style1", "style2", "twin"], "stability"] > 0.8).all()
    assert (diag["stability_min"] <= diag["stability"]).all()
    # a near copy inflates both members of the pair, and nobody else
    assert diag.loc["style0", "vif"] > 10.0 and diag.loc["twin", "vif"] > 10.0
    assert 1.0 <= diag.loc["fast", "vif"] < 1.2 and 1.0 <= diag.loc["style1", "vif"] < 1.5
    assert (diag["vif_max"] >= diag["vif"]).all()
    # share of the universe with a value
    assert diag.loc["sparse", "coverage"] == pytest.approx(0.7, abs=0.01)
    assert np.allclose(diag.loc[["style0", "style1", "style2", "fast", "twin"], "coverage"], 1.0)


def test_against_a_direct_computation_on_one_date(market):
    panel, model = market
    diag = model.exposure_diagnostics()
    dates = panel.index.get_level_values(0).unique().sort_values()
    first, second = dates[5 * 21], dates[6 * 21]
    now, later = model.exposures(first), model.exposures(second)
    cap = panel["mkt_cap"].xs(first, level=0).reindex(now.index).to_numpy()
    w = np.sqrt(cap)
    for style in STYLES:
        want = weighted_corr(now[style].to_numpy(), later[style].reindex(now.index).to_numpy(), w)
        assert diag.attrs["stability"].loc[first, style] == pytest.approx(want, abs=1e-9)
        # regress the style on every other factor of the model, with the weights of the regression
        y = now[style].to_numpy()
        others = now.drop(columns=[style]).to_numpy()
        coef = np.linalg.lstsq(others * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        left = float(np.sum(w * (y - others @ coef) ** 2))
        total = float(np.sum(w * (y - np.sum(w * y) / w.sum()) ** 2))
        assert diag.attrs["vif"].loc[first, style] == pytest.approx(total / left, rel=1e-6)


def test_dates_step_and_thin_dates(market):
    panel, model = market
    dates = panel.index.get_level_values(0).unique().sort_values()
    diag = model.exposure_diagnostics(step=5, start=dates[100], end=dates[160])
    assert diag.attrs["vif"].index.equals(dates[100:161:5]) and diag.attrs["step"] == 5
    assert diag.attrs["stability"].notna().all().all()
    # a week apart exposures are closer than a month apart
    month = model.exposure_diagnostics(start=dates[100], end=dates[160])
    assert diag.loc["style0", "stability"] > month.loc["style0", "stability"]
    # a date with too few stocks in the estimation universe has no value, and the rest is unaffected
    thin = panel.assign(member=panel.index.get_level_values(0) >= dates[40])
    with pytest.warns(RuntimeWarning, match="no cross-sectional regression"):
        model2 = FactorRiskModel(style_factors=STYLES[:3], industry_col="industry", weight_col="mkt_cap", universe_col="member").fit(thin)
    diag2 = model2.exposure_diagnostics()
    assert diag2.attrs["vif"].loc[dates[21]].isna().all() and diag2.attrs["vif"].loc[dates[42]].notna().all()
    assert np.isfinite(diag2[["stability", "vif"]].to_numpy()).all()
    with pytest.raises(ValueError, match="step"):
        model.exposure_diagnostics(step=0)


def test_other_model_shapes():
    panel, _ = simulate_factor_panel(n_dates=200, n_assets=120, n_industries=3, n_styles=3, seed=SEED)
    styles = ["style0", "style1", "style2"]
    # styles only: no constant among the other factors, the uncentred sums are used
    bare = FactorRiskModel(style_factors=styles, market_factor=False).fit(panel)
    diag = bare.exposure_diagnostics()
    assert (diag["vif"] >= 1.0 - 1e-9).all() and (diag["vif"] < 1.5).all() and (diag["stability"] > 0.8).all()
    # equal regression weights
    plain = FactorRiskModel(style_factors=styles, industry_col="industry").fit(panel)
    diag = plain.exposure_diagnostics()
    dates = panel.index.get_level_values(0).unique().sort_values()
    now, later = plain.exposures(dates[42]), plain.exposures(dates[63])
    want = float(np.corrcoef(now["style1"], later["style1"].reindex(now.index))[0, 1])
    assert diag.attrs["stability"].loc[dates[42], "style1"] == pytest.approx(want, abs=1e-9)
    # nothing to diagnose without a style
    with pytest.raises(ValueError, match="no style factor"):
        FactorRiskModel(industry_col="industry", weight_col="mkt_cap").fit(panel).exposure_diagnostics()
    with pytest.raises(RuntimeError):
        FactorRiskModel(style_factors=styles).exposure_diagnostics()
