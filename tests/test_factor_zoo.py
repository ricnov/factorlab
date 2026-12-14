"""
Tests of `factorlab.research.factor_zoo`: a planted factor is found, noise is not, a factor traded in the wrong
direction fails, and costs, corrections and the trial registry behave as documented.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.analysis.net_of_cost import net_factor_returns
from factorlab.research import TrialRegistry
from factorlab.research.factor_zoo import (VERDICTS, bhy_floor, bootstrap_draws, evaluate_factor_zoo, forward_returns,
                                            spanning_alpha)

# small bootstraps keep these tests fast; the warning about them has its own test
pytestmark = pytest.mark.filterwarnings("ignore:evaluate_factor_zoo:RuntimeWarning")


def market(n_dates: int = 500, n_assets: int = 60, n_noise: int = 8, premium: float = 0.0015, seed: int = 0):
    """Returns with a daily premium on one slow characteristic ("true"); the other columns are noise."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    names = [f"A{i:02d}" for i in range(n_assets)]
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])

    def slow() -> np.ndarray:
        x = rng.normal(size=(n_dates, n_assets))
        for t in range(1, n_dates):
            x[t] = 0.98 * x[t - 1] + np.sqrt(1 - 0.98 ** 2) * x[t]
        return x

    true = slow()
    r = np.zeros((n_dates, n_assets))
    r[1:] = premium * true[:-1] + rng.normal(0, 0.02, (n_dates - 1, n_assets)) + rng.normal(0, 0.008, (n_dates - 1, 1))
    factors = {"true": true.ravel(), "fast_noise": rng.normal(size=n_dates * n_assets)}
    for k in range(n_noise):
        factors[f"noise{k}"] = slow().ravel()
    return pd.DataFrame(factors, index=index), pd.Series(r.ravel(), index=index, name="ret")


@pytest.fixture(scope="module")
def result():
    factors, returns = market()
    periods = {"first": ("2020-01-01", "2020-12-31"), "second": ("2021-01-01", None)}
    return evaluate_factor_zoo(factors, returns, cost_bps=5.0, holding_bars=10, start="2020-03-02", periods=periods,
                               controls=["noise0", "noise1"], market=returns.groupby(level=0).mean())


def test_planted_factor_holds_and_noise_does_not(result):
    table = result.table
    assert table.index[0] == "true" and table.loc["true", "verdict"] == "holds"
    assert table.loc["true", "q_bhy"] <= 0.10 and table.loc["true", "p_romano_wolf"] <= 0.10
    assert table.loc["true", "alpha_t"] > 3 and table.loc["true", "ic"] > 0.02 and table.loc["true", "ic_t"] > 3
    assert table.loc["true", "positive_periods"] == "2/2"
    others = table.drop(index="true")
    assert not others["verdict"].isin(VERDICTS[:2]).any()
    assert result.holding() == ["true"]
    assert result.verdicts().sum() == len(table) and set(table["verdict"]) <= set(VERDICTS)
    # fast noise turns its book over every bar and pays for it
    assert table.loc["fast_noise", "ann_net"] < table.loc["fast_noise", "ann_gross"]
    assert table.loc["fast_noise", "verdict"] in VERDICTS[3:]


def test_no_false_discoveries_on_pure_noise():
    holds = 0
    for seed in range(4):
        factors, returns = market(n_dates=400, n_noise=10, premium=0.0, seed=10 + seed)
        res = evaluate_factor_zoo(factors, returns, cost_bps=2.0, holding_bars=10)
        holds += len(res.holding())
    assert holds <= 1                                   # 48 noise factors, false discovery rate 10%


def test_a_factor_traded_in_the_wrong_direction_fails():
    factors, returns = market(n_noise=2)
    res = evaluate_factor_zoo(factors[["true", "noise0", "noise1"]], returns, signs={"true": -1}, cost_bps=5.0,
                              holding_bars=10, n_boot=100)
    assert res.table.loc["true", "verdict"] == "fails" and res.table.loc["true", "sign"] == -1
    assert res.table.loc["true", "ann_net"] < 0 and res.table.loc["true", "ic"] < 0
    with pytest.raises(ValueError, match=r"\+1 or -1"):
        evaluate_factor_zoo(factors[["true"]], returns, signs={"true": 2})


def test_table_agrees_with_the_net_of_cost_engine(result):
    factors, returns = market()
    direct = net_factor_returns(factors["true"], returns, quantiles=5, cost_bps=5.0, holding_period=10, lag=1)
    window = result.net_returns.index
    gross = direct["gross_series"].reindex(window)
    assert np.allclose(result.gross_returns["true"], gross.fillna(0.0))
    net = direct["net_series"].reindex(window) - 30.0 / 1e4 / 252          # the default fee for borrowing the short side
    assert np.allclose(result.net_returns["true"], net.fillna(0.0))
    row = result.table.loc["true"]
    assert np.isclose(row["ann_gross"], gross.dropna().mean() * 252)
    assert np.isclose(row["ann_net"], net.dropna().mean() * 252)
    assert row["ann_gross"] - row["ann_net"] > 30.0 / 1e4
    assert np.isclose(row["breakeven_bps"], gross.dropna().mean() / direct["turnover_series"].reindex(window).dropna().mean() * 1e4)
    assert row["holding_bars"] == 10 and row["coverage"] == 1.0
    assert result.settings["n_dates"] == len(window) and result.settings["controls"] == ["noise0", "noise1"]
    assert np.isclose(result.settings["sharpe_for_t3"], 3 / np.sqrt(len(window) / 252))
    assert list(result.by_period.columns) == ["all", "first", "second"]
    assert np.isclose(result.by_period.loc["true", "all"], row["net_sharpe"])


def test_higher_costs_lower_the_net_return_only():
    factors, returns = market(n_noise=1)
    cheap = evaluate_factor_zoo(factors, returns, cost_bps=1.0, borrow_bps=0.0, holding_bars=5, n_boot=50).table
    dear = evaluate_factor_zoo(factors, returns, cost_bps=30.0, borrow_bps=100.0, holding_bars=5, n_boot=50).table
    assert np.allclose(cheap["ann_gross"].sort_index(), dear["ann_gross"].sort_index())
    assert (dear["ann_net"].sort_index() < cheap["ann_net"].sort_index()).all()
    per_asset = pd.Series(30.0, index=returns.index)
    same = evaluate_factor_zoo(factors, returns, cost_bps=per_asset, borrow_bps=100.0, holding_bars=5, n_boot=50).table
    assert np.allclose(same["ann_net"].sort_index(), dear["ann_net"].sort_index())


def test_every_trial_is_logged_once(tmp_path):
    factors, returns = market(n_noise=3)
    registry = TrialRegistry(tmp_path / "zoo")
    first = evaluate_factor_zoo(factors, returns, cost_bps=5.0, holding_bars=10, registry=registry, n_boot=50,
                                trial_params={"universe": "simulated"})
    assert len(registry) == factors.shape[1] and first.registry is registry
    assert set(registry.trials["name"]) == set(factors.columns)
    assert registry.trials["params"].iloc[0]["universe"] == "simulated"
    evaluate_factor_zoo(factors, returns, cost_bps=5.0, holding_bars=10, registry=registry, n_boot=50,
                        trial_params={"universe": "simulated"})
    assert len(registry) == factors.shape[1]             # the same run again is not a new trial
    more = evaluate_factor_zoo(factors, returns, cost_bps=5.0, holding_bars=21, registry=registry, n_boot=50,
                               trial_params={"universe": "simulated"})
    assert len(registry) == 2 * factors.shape[1]         # another holding period is
    assert more.settings["n_trials_registry"] == 2 * factors.shape[1]
    reloaded = TrialRegistry(tmp_path / "zoo")
    assert len(reloaded) == len(registry)


def test_more_trials_make_the_same_result_harder_to_pass():
    factors, returns = market(n_noise=0, premium=0.0009, seed=5)
    alone = evaluate_factor_zoo(factors[["true"]], returns, cost_bps=5.0, holding_bars=10, n_boot=200).table.loc["true"]
    wide_factors, _ = market(n_noise=40, premium=0.0009, seed=5)
    crowd = evaluate_factor_zoo(wide_factors, returns, cost_bps=5.0, holding_bars=10, n_boot=200).table.loc["true"]
    assert np.isclose(alone["net_sharpe"], crowd["net_sharpe"])
    assert crowd["dsr"] < alone["dsr"] and crowd["q_bhy"] >= alone["q_bhy"] and crowd["p_romano_wolf"] >= alone["p_romano_wolf"]


def test_late_factors_count_as_not_invested_and_universe_masks():
    factors, returns = market(n_noise=1)
    late = factors.copy()
    dates = late.index.get_level_values(0)
    late.loc[dates < pd.Timestamp("2021-01-01"), "true"] = np.nan
    res = evaluate_factor_zoo(late, returns, cost_bps=5.0, holding_bars=10, n_boot=50)
    assert 0.3 < res.table.loc["true", "coverage"] < 0.6
    assert (res.net_returns.loc[:"2020-12-31", "true"] == 0).all() and res.net_returns["true"].abs().sum() > 0
    members = pd.Series(late.index.get_level_values(1) < "A30", index=late.index)
    half = evaluate_factor_zoo(factors, returns, universe=members, cost_bps=5.0, holding_bars=10, n_boot=50)
    direct = net_factor_returns(factors["true"].where(members), returns, cost_bps=5.0, holding_period=10, lag=1)
    assert np.allclose(half.gross_returns["true"], direct["gross_series"].reindex(half.gross_returns.index).fillna(0.0))


def test_catalogue_supplies_sign_and_holding_period():
    factors, returns = market(n_noise=0)
    renamed = factors.rename(columns={"true": "asset_growth", "fast_noise": "short_term_reversal"})
    table = evaluate_factor_zoo(renamed, returns, cost_bps=5.0, n_boot=50).table
    assert table.loc["asset_growth", "sign"] == -1 and table.loc["asset_growth", "holding_bars"] == 63
    assert table.loc["short_term_reversal", "holding_bars"] == 5
    assert table.loc["asset_growth", "theme"] == "investment" and table.loc["asset_growth", "origin"] == "published"
    assert table.loc["asset_growth", "verdict"] == "fails"          # the planted premium has the other sign
    scores = factors.rename(columns={"true": "piotroski_f"})
    assert evaluate_factor_zoo(scores, returns, cost_bps=5.0, n_boot=50).table.loc["piotroski_f", "weighting"] == "rank"


def test_forward_returns_and_spanning_alpha():
    dates = pd.bdate_range("2021-01-01", periods=6)
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "ticker"])
    r = pd.Series([0.0, 0.0, 0.01, 0.02, 0.03, -0.01, 0.02, 0.0, np.nan, 0.01, 0.05, 0.02], index=index)
    ahead = forward_returns(r, 2)
    assert np.isclose(ahead[(dates[0], "A")], 1.01 * 1.03 - 1) and np.isclose(ahead[(dates[1], "B")], 0.99 * 1.0 - 1)
    assert np.isnan(ahead[(dates[2], "A")]) and np.isnan(ahead[(dates[3], "A")])       # a missing bar inside the horizon
    assert np.isnan(ahead[(dates[5], "A")]) and np.isnan(ahead[(dates[4], "B")])       # not yet realised
    assert ahead.index.equals(r.index)

    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.normal(0, 0.01, (800, 2)), columns=["a", "b"])
    y = 0.0004 + 2.0 * x["a"] - 1.0 * x["b"] + rng.normal(0, 0.002, 800)
    fit = spanning_alpha(y, x)
    assert np.isclose(fit["alpha_ann"], 0.0004 * 252, rtol=0.25) and fit["alpha_t"] > 3 and fit["r2"] > 0.9
    spanned = spanning_alpha(2.0 * x["a"] + rng.normal(0, 0.002, 800), x)
    assert abs(spanned["alpha_t"]) < 2.5
    assert np.isnan(spanning_alpha(y.iloc[:5], x.iloc[:5])["alpha_t"])


def test_input_checks():
    factors, returns = market(n_dates=60, n_noise=0)
    with pytest.raises(ValueError, match="one column per factor"):
        evaluate_factor_zoo(factors.iloc[:, :0], returns)
    with pytest.raises(ValueError, match="fewer than 30 dates"):
        evaluate_factor_zoo(factors, returns, start="2020-03-10")
    with pytest.raises(ValueError, match="fdr"):
        evaluate_factor_zoo(factors, returns, fdr=1.5)


def test_bootstrap_is_sized_so_that_a_real_factor_can_pass():
    # 60 trials and 500 draws: the best possible q-value is 60 * 4.68 / 501 = 0.56, so nothing could ever hold
    assert bhy_floor(60, 500) == pytest.approx(60 * np.sum(1 / np.arange(1, 61)) / 501)
    assert bhy_floor(60, 500) > 0.5 and bhy_floor(1, 99) == pytest.approx(0.01)
    for m in (1, 10, 60, 200):
        assert bhy_floor(m, bootstrap_draws(m, 0.10)) <= 0.10 / 4 + 1e-9 or bootstrap_draws(m, 0.10) == 20000
    assert bootstrap_draws(3) == 1000 and bootstrap_draws(10 ** 6) == 20000
    factors, returns = market(n_noise=8)
    with pytest.warns(RuntimeWarning, match="no factor can be reported as holding"):
        res = evaluate_factor_zoo(factors, returns, cost_bps=5.0, holding_bars=10, n_boot=100)
    assert res.settings["q_floor"] > 0.10 and not res.holding()
    assert res.settings["n_boot"] == 100
