"""The crowding exposure of the risk model: its value by hand, what is missing, no future data, and what the model gains from it when crowded
stocks do move together."""
import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, evaluate_risk_model, fund_crowding, tilt_portfolios


def holdings_panel(n_dates: int = 80, n_assets: int = 5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=n_dates), [f"S{i}" for i in range(n_assets)]], names=["date", "asset"])
    return pd.DataFrame({"fund_ownership": rng.uniform(0.01, 0.1, len(index)), "mkt_cap": rng.uniform(1e9, 5e9, len(index)),
                         "dollar_volume": rng.uniform(1e6, 9e6, len(index))}, index=index)


def test_the_value_is_the_log_of_the_days_to_sell():
    panel = holdings_panel()
    out = fund_crowding(panel, window=20)
    assert out.name == "fund_crowding" and out.index.equals(panel.index)
    wide = panel["dollar_volume"].unstack()
    want = np.log(panel["fund_ownership"].unstack() * panel["mkt_cap"].unstack() / wide.rolling(20, min_periods=14).mean())      # two thirds of 20
    pd.testing.assert_frame_equal(out.unstack(), want, check_names=False)
    one_day = panel.assign(fund_ownership=0.01, mkt_cap=1e8, dollar_volume=1e6)
    assert np.allclose(fund_crowding(one_day).unstack().iloc[41:], 0.0) and fund_crowding(one_day).unstack().iloc[:41].isna().all().all()
    # the order of the rows does not matter
    pd.testing.assert_series_equal(fund_crowding(panel.sample(frac=1.0, random_state=1), window=20).sort_index(), out)


def test_nobody_holds_it_is_missing_and_so_is_a_stock_without_volume():
    panel = holdings_panel()
    assets = panel.index.get_level_values(1)
    panel.loc[assets == "S0", "fund_ownership"] = 0.0
    panel.loc[assets == "S1", "fund_ownership"] = np.nan
    panel.loc[assets == "S2", "dollar_volume"] = 0.0
    panel.loc[assets == "S3", "mkt_cap"] = np.nan
    out = fund_crowding(panel, window=10).unstack()
    assert out[["S0", "S1", "S2", "S3"]].isna().all().all() and out["S4"].iloc[7:].notna().all()


def test_no_value_changes_when_later_days_are_added():
    panel = holdings_panel()
    cut = panel.index.get_level_values(0).unique()[59]
    early = panel[panel.index.get_level_values(0) <= cut]
    pd.testing.assert_series_equal(fund_crowding(panel, window=20).loc[early.index], fund_crowding(early, window=20), rtol=1e-9)


def test_wrong_input_is_refused():
    panel = holdings_panel(5)
    with pytest.raises(TypeError, match="indexed by"):
        fund_crowding(panel.reset_index())
    with pytest.raises(ValueError, match="'fund_ownership'"):
        fund_crowding(panel.drop(columns="fund_ownership"))
    with pytest.raises(ValueError, match="duplicate"):
        fund_crowding(pd.concat([panel, panel.iloc[:1]]))
    with pytest.raises(ValueError, match="min_periods"):
        fund_crowding(panel, window=5, min_periods=6)


def test_the_model_sees_the_common_risk_of_crowded_stocks():
    # crowded stocks share a shock that no other exposure describes: the model without it underestimates their tilt
    rng = np.random.default_rng(5)
    T, N = 700, 120
    dates, assets = pd.bdate_range("2020-01-01", periods=T), [f"S{i:03d}" for i in range(N)]
    crowd, size = rng.normal(size=N), rng.normal(size=N)
    ret = 0.008 * rng.normal(size=(T, 1)) + 0.004 * rng.normal(size=(T, 1)) * size + 0.006 * rng.normal(size=(T, 1)) * crowd + 0.012 * rng.normal(size=(T, N))
    cap = np.exp(23 + size)
    panel = pd.DataFrame({"ret": ret.ravel(), "mkt_cap": np.tile(cap, T), "fund_ownership": np.tile(0.02 * np.exp(0.5 * crowd), T),
                          "dollar_volume": np.tile(0.005 * cap, T), "size": np.tile(size, T)},
                         index=pd.MultiIndex.from_product([dates, assets], names=["date", "asset"]))
    panel = panel.join(fund_crowding(panel))
    returns, start = panel["ret"].unstack(), dates[400]
    tilt = tilt_portfolios(panel["fund_crowding"], start=start)
    bias = {}
    for name, styles in {"without": ["size"], "with": ["size", "fund_crowding"]}.items():
        model = FactorRiskModel(style_factors=styles, weight_col="mkt_cap").fit(panel)
        card = evaluate_risk_model(model, returns, start=start, portfolios={"tilt": tilt}, n_random=5, eigenfactors=False)
        bias[name] = float(card.loc["tilt", "bias"])
    assert bias["without"] > 1.8 and bias["with"] == pytest.approx(1.0, abs=0.15)
