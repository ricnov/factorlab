"""Principal components of the specific returns as further factors of a risk model (``ResidualFactorOverlay``)."""
import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
from factorlab.risk import FactorRiskModel, ResidualFactorOverlay, simulate_factor_panel


@pytest.fixture(scope="module")
def world():
    """120 stocks in 3 industries with 4 narrow groups each; the model knows the industries only."""
    panel, truth = simulate_factor_panel(n_assets=120, n_dates=700, n_industries=3, n_styles=2, seed=5, n_subindustries=4,
                                         subindustry_vol=0.012, specific_vol=0.015, group_skew=0.0)
    model = FactorRiskModel(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", eigen_simulations=5,
                            market_vol=None).fit(panel)
    return panel, truth, model


def test_each_stock_keeps_its_risk_and_only_the_common_part_is_new(world):
    _, _, model = world
    overlay = ResidualFactorOverlay(model, n_factors=8)
    day = model.dates_[-1]
    old, new = model.covariance(day), overlay.covariance(day)
    assert np.allclose(np.diag(new), np.diag(old)) and np.linalg.eigvalsh(new).min() > 0.0
    b, f, own = overlay.factor_structure(day)
    assert list(f.columns) == overlay.factors_ == [*model.factors_, *(f"residual_{k}" for k in range(1, 9))]
    pd.testing.assert_frame_equal(f, overlay.factor_covariance(day))
    assert np.allclose(b.to_numpy() @ f.to_numpy() @ b.to_numpy().T + np.diag(own), new)
    share = (overlay.residual_loadings(day) ** 2).sum(axis=1)
    assert share.between(0.0, 0.95 + 1e-12).all() and (own > 0.0).all()


def test_the_components_are_the_narrow_groups_the_model_does_not_know(world):
    panel, _, model = world
    day = model.dates_[-1]
    overlay = ResidualFactorOverlay(model, n_factors=9, half_life=1e6, lookback=700)
    group = panel.xs(day, level=0)["subindustry"]
    pairs = overlay.pairs(day, top=200)
    same = group.reindex(pairs["asset_1"]).to_numpy() == group.reindex(pairs["asset_2"]).to_numpy()
    assert same.mean() > 0.95 and pairs["correlation"].is_monotonic_decreasing
    few = list(group.index[group == group.iloc[0]][:3]) + list(group.index[group != group.iloc[0]][:2])
    assert set(overlay.pairs(day, assets=few, top=1).loc[0, ["asset_1", "asset_2"]]) <= set(few[:3])


def test_concentrated_lists_get_the_risk_they_turn_out_to_have(world):
    panel, _, model = world
    overlay = ResidualFactorOverlay(model, n_factors=9)
    returns = panel["ret"].unstack()
    group = panel["subindustry"].groupby(level=1).last()
    ratio = {"model": [], "overlay": []}
    for t in range(420, 690, 15):
        day = model.dates_[t]
        ahead = returns.loc[model.dates_[t + 1]: model.dates_[min(t + 15, 699)]]
        for name, m in (("model", model), ("overlay", overlay)):
            cov = m.covariance(day)
            for g in group.unique():
                names = [a for a in group.index[group == g] if a in cov.index]
                w = np.full(len(names), 1 / len(names))
                ratio[name].append(((ahead[names] @ w) ** 2).mean() / (w @ cov.loc[names, names].to_numpy() @ w))
    found = {k: float(np.mean(v)) for k, v in ratio.items()}
    assert found["model"] > 1.15 and abs(found["overlay"] - 1.0) < 0.15, found


def test_nothing_later_is_used_and_young_stocks_stay_independent(world):
    panel, _, model = world
    day = model.dates_[600]
    short = panel[panel.index.get_level_values(0) <= day].copy()
    listed = short.index.get_level_values(0) >= model.dates_[450]
    short = short[(short.index.get_level_values(1) != "A0003") | listed]
    early = FactorRiskModel(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", eigen_simulations=5,
                            market_vol=None).fit(panel[panel.index.get_level_values(0) <= day])
    pd.testing.assert_frame_equal(ResidualFactorOverlay(model).covariance(day), ResidualFactorOverlay(early).covariance(day))
    young = FactorRiskModel(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", eigen_simulations=5,
                            market_vol=None).fit(short)
    overlay = ResidualFactorOverlay(young)
    assert "A0003" not in overlay.residual_loadings(day).index
    b, _, own = overlay.factor_structure(day)
    assert not b.loc["A0003", [c for c in b.columns if c.startswith("residual_")]].any()
    assert own["A0003"] == pytest.approx(young.factor_structure(day)[2]["A0003"])


def test_a_score_is_worth_what_it_is_worth_with_the_model_alone(world):
    _, _, model = world
    overlay, day = ResidualFactorOverlay(model, n_factors=8), model.dates_[-1]
    b, f, own = model.factor_structure(day)
    got = overlay.score_volatility(day)
    assert np.allclose(got["specific"] ** 2, own) and np.allclose(got["total"] ** 2, np.diag(model.covariance(day)))
    names = list(b.index[:20])
    score = pd.Series(np.linspace(-1, 1, 20), names)
    kw = dict(ic=0.05, alpha_uncertainty=1.0, min_weight=0.0, max_weight=0.2, risk_aversion=5.0)
    penalty = {}
    for key, risk in (("model", model), ("overlay", overlay)):
        opt = ConstrainedMeanVarianceOptimizer(risk_model=risk, **kw)
        returns = pd.DataFrame(0.0, index=model.dates_, columns=names)
        w = opt.fit(returns).transform(score, None)
        x = w - (own[names] @ w) / own[names].sum()
        penalty[key] = opt.diagnostics_["alpha_uncertainty_penalty"] / (0.05 * np.sqrt((own[names] * x**2).sum()))
    assert penalty["model"] == pytest.approx(1.0, rel=1e-6) and penalty["overlay"] == pytest.approx(1.0, rel=1e-6)


def test_an_event_of_one_company_is_not_shared_with_its_peers():
    panel, _ = simulate_factor_panel(n_assets=100, n_dates=700, n_industries=2, n_styles=2, seed=5, n_subindustries=4, subindustry_vol=0.012,
                                     specific_vol=0.015, group_skew=0.0, event_every=63, event_multiple=16.0)
    model = FactorRiskModel(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", eigen_simulations=5,
                            market_vol=None, event_col="bars_to_event").fit(panel)
    overlay, table = ResidualFactorOverlay(model, n_factors=8), model.event_multipliers()
    day = table.iloc[-60:].max(axis=1).idxmax()                                               # a company reports on the next bar
    multiple = table.loc[day]
    b, _, left = overlay.factor_structure(day)
    own, q = model.specific_variance(day), overlay.residual_loadings(day)
    assert multiple.max() > 4.0 and (multiple < 1.05).sum() > 50 and (left > 0.0).all()
    extra = b[q.columns]
    assert np.allclose((extra**2).sum(axis=1) + left, own)                                    # the stock's own risk is the model's
    assert np.allclose(extra, q.mul(np.sqrt(own / multiple.clip(lower=1.0)), axis=0))         # what it shares is that of an ordinary day


def test_the_first_date_and_the_loadings_can_be_used_safely(world):
    _, _, model = world
    overlay = ResidualFactorOverlay(model, n_factors=8)
    first = overlay.first_date()
    assert first > model.first_date() and overlay.factor_structure(first)[0].shape[1] == len(overlay.factors_)
    with pytest.raises(ValueError, match="specific returns before"):
        overlay.factor_structure(model.dates_[model.dates_.get_loc(first) - 1])
    day = model.dates_[-1]
    before = overlay.covariance(day)
    mine = overlay.residual_loadings(day)
    mine.loc[:, :] = 0.0
    pd.testing.assert_frame_equal(overlay.covariance(day), before)
    for missing in (None, pd.NaT):
        with pytest.raises(ValueError, match="missing"):
            overlay.residual_loadings(missing)


def test_bad_settings_are_refused(world):
    _, _, model = world
    with pytest.raises(TypeError, match="fitted factor risk model"):
        ResidualFactorOverlay(object())
    for options, words in (({"n_factors": 0}, "n_factors"), ({"half_life": 0}, "half_life"), ({"min_obs": 600}, "min_obs")):
        with pytest.raises(ValueError, match=words):
            ResidualFactorOverlay(model, **options)
    with pytest.raises(ValueError, match="specific returns before"):
        ResidualFactorOverlay(model).covariance(model.dates_[200])
