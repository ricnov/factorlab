"""
How many factors a universe can carry: ``factorlab.risk.size_factor_structure``.

A factor return is estimated from one day's cross-section of stocks, so the number of stocks sets
the number of factors. These tests pin down the rule on panels whose answer can be counted by hand:
the budget of one free parameter per three stocks, the industries and countries that become factors
and those that are pooled or dropped, the styles that are known and last a month, and what the
function reports about everything it left out. Nothing in them depends on a random seed but the
returns of the simulated panels, which the rule does not read beyond whether they exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import (
    STYLE_PRIORITY,
    FactorRiskModel,
    FactorStructure,
    simulate_factor_panel,
    size_factor_structure,
    style_stability,
)

SEED = 5
N_DATES = 300


# ------------------------------------------------------------------------------------------ helpers
def _panel(n_assets, industries=None, countries=None, seed=SEED, n_dates=N_DATES):
    """
    A simulated panel of `n_assets` stocks whose industry and country labels are set by hand:
    `industries` and `countries` are lists of `(label, number of stocks)` handed out in the order of the stocks.
    """
    panel, _ = simulate_factor_panel(n_dates=n_dates, n_assets=n_assets, n_industries=2, n_styles=3, seed=seed)
    assets = panel.index.get_level_values(1)
    names = list(assets.unique())
    for col, spec in (("industry", industries), ("country", countries)):
        if spec is None:
            panel = panel.drop(columns=[col], errors="ignore")
            continue
        labels = [label for label, count in spec for _ in range(count)]
        assert len(labels) == n_assets, (col, len(labels), n_assets)
        panel[col] = assets.map(dict(zip(names, labels)))
    return panel


def _styles(panel, names, seed=SEED):
    """
    One lasting characteristic per name (a fixed draw per stock plus a little noise that moves slowly),
    but `reversal`, which is drawn anew every day as a 21-day reversal nearly is.
    """
    rng = np.random.default_rng(seed)
    dates = panel.index.get_level_values(0).unique()
    assets = panel.index.get_level_values(1).unique()
    out = {}
    for name in names:
        if name == "reversal":
            wide = rng.standard_normal((len(dates), len(assets)))
        else:
            wide = rng.standard_normal(len(assets))[None, :] + 0.02 * rng.standard_normal((len(dates), len(assets))).cumsum(axis=0)
        out[name] = pd.DataFrame(wide, index=dates, columns=assets).stack()
    return pd.DataFrame(out).reindex(panel.index)


def _dates(panel):
    return panel.index.get_level_values(0).unique().sort_values()


# ------------------------------------------------------------------------------------------- budget
def test_twenty_stocks_carry_the_market_and_five_styles():
    """20 stocks at three per factor have room for six parameters; without a sector of five stocks they go to the market and five styles."""
    panel = _panel(20, industries=[("A", 4), ("B", 4), ("C", 4), ("D", 4), ("E", 4)])
    names = ["size", "momentum", "beta", "reversal", "leverage", "long_term_reversal", "residual_volatility", "liquidity"]
    structure = size_factor_structure(panel, _styles(panel, names), industry_col="industry", weight_col="mkt_cap")

    assert isinstance(structure, FactorStructure)
    assert (structure.n_names, structure.max_free_factors, structure.n_free_factors) == (20, 6, 6)
    # the order of the priority list, whatever the order of the columns; the reversal does not last a month
    assert structure.style_factors == ["beta", "momentum", "size", "leverage", "long_term_reversal"]
    assert structure.groups == {} and structure.group_info == {}
    assert structure.left_out["industry"] == "no industry has 5 stocks"
    assert structure.left_out["reversal"].startswith("unstable: its values a month apart correlate ")
    assert structure.left_out["reversal"].endswith("across stocks, below 0.80")
    assert structure.left_out["residual_volatility"] == "no room: 20 stocks carry 6 free factors"
    assert structure.left_out["liquidity"] == "no room: 20 stocks carry 6 free factors"
    assert structure.min_assets == 15                           # 2.5 stocks for each of the 6 parameters
    assert structure.weights_known
    assert structure.as_of == _dates(panel)[-1]
    assert structure.describe() == "market, 5 styles"


def test_one_free_parameter_per_names_per_factor_stocks():
    panel = _panel(30)
    styles = _styles(panel, list(STYLE_PRIORITY[:3]) + list(STYLE_PRIORITY[4:14]))
    chosen = {k: size_factor_structure(panel, styles, names_per_factor=k) for k in (2, 3, 5, 7.5, 16)}
    assert {k: s.max_free_factors for k, s in chosen.items()} == {2: 15, 3: 10, 5: 6, 7.5: 4, 16: 1}
    assert {k: len(s.style_factors) for k, s in chosen.items()} == {2: 13, 3: 9, 5: 5, 7.5: 3, 16: 0}
    assert {k: s.n_free_factors for k, s in chosen.items()} == {2: 14, 3: 10, 5: 6, 7.5: 4, 16: 1}
    assert {k: s.min_assets for k, s in chosen.items()} == {2: 30, 3: 25, 5: 15, 7.5: 10, 16: 3}
    assert chosen[16].describe() == "market"
    with pytest.raises(ValueError, match="names_per_factor must be at least 2"):
        size_factor_structure(panel, styles, names_per_factor=1.9)


def test_a_universe_too_small_for_a_second_factor_gets_the_market_alone():
    """With fewer than six stocks there is room for the market only, and a model with the market only can be fitted."""
    panel = _panel(5, industries=[("A", 3), ("B", 2)])
    styles = _styles(panel, ["beta", "size"])
    structure = size_factor_structure(panel, styles, industry_col="industry", weight_col="mkt_cap")
    assert (structure.n_names, structure.max_free_factors, structure.n_free_factors, structure.min_assets) == (5, 1, 1, 3)
    assert structure.style_factors == [] and structure.groups == {}
    assert structure.left_out["beta"] == "no room: 5 stocks carry 1 free factors"

    risk_panel, chosen = structure.apply(panel, styles)
    assert chosen == {"style_factors": [], "industry_col": None, "country_col": None, "min_assets": 3}
    model = FactorRiskModel(**chosen, weight_col="mkt_cap").fit(risk_panel)
    assert list(model.factor_returns_.columns) == ["market"]
    covariance = model.covariance(_dates(panel)[-1])
    assert covariance.shape == (5, 5) and np.isfinite(covariance.to_numpy()).all()


# ------------------------------------------------------------------------------------------- groups
def test_groups_with_enough_stocks_are_factors_and_thin_ones_are_pooled():
    panel = _panel(
        60,
        industries=[("Banks", 20), ("Energy", 15), ("Tech", 14), ("Media", 4), ("Mining", 4), ("Paper", 3)],
        countries=[("FR", 30), ("DE", 19), ("NL", 7), ("FI", 4)],
    )
    styles = _styles(panel, ["beta", "momentum", "size"])
    structure = size_factor_structure(panel, styles, industry_col="industry", country_col="country", weight_col="mkt_cap")

    industry, country = structure.group_info["industry"], structure.group_info["country"]
    assert industry["labels"] == ["Banks", "Energy", "Other industries", "Tech"]
    assert industry["names"] == {"Banks": 20, "Energy": 15, "Tech": 14, "Other industries": 11}
    assert industry["pooled"] == ["Media", "Mining", "Paper"]
    assert country["labels"] == ["DE", "FR", "NL", "Other countries"]
    assert country["names"] == {"FR": 30, "DE": 19, "NL": 7, "Other countries": 4}
    assert country["pooled"] == ["FI"]
    # the market, three free industries, three free countries and the three styles
    assert (structure.max_free_factors, structure.n_free_factors, structure.min_assets) == (20, 10, 25)
    assert structure.describe() == "market, 4 industries, 4 countries, 3 styles"
    assert "industry" not in structure.left_out and "country" not in structure.left_out

    # the labels are point in time and line up with the panel
    last = _dates(panel)[-1]
    assert structure.groups["industry"].index.equals(panel.index)
    today = pd.DataFrame({"own": panel["industry"], "factor": structure.groups["industry"]}).xs(last, level=0)
    assert set(today.loc[today["factor"] == "Other industries", "own"]) == {"Media", "Mining", "Paper"}
    assert (today.loc[today["factor"] != "Other industries", "own"] == today.loc[today["factor"] != "Other industries", "factor"]).all()

    # ... and the model fitted on them has exactly these factors
    risk_panel, chosen = structure.apply(panel, styles)
    assert chosen == {"style_factors": ["beta", "momentum", "size"], "industry_col": "risk_industry",
                      "country_col": "risk_country", "min_assets": 25}
    assert {"risk_industry", "risk_country", "beta", "momentum", "size"} <= set(risk_panel.columns)
    assert "risk_industry" not in panel.columns                   # the panel that was passed is left as it was
    model = FactorRiskModel(**chosen, weight_col="mkt_cap").fit(risk_panel)
    assert list(model.factor_returns_.columns) == (
        ["market"] + industry["labels"] + country["labels"] + ["beta", "momentum", "size"]
    )


def test_pool_labels_and_the_prefix_of_the_columns_can_be_chosen():
    panel = _panel(30, industries=[("Banks", 13), ("Energy", 13), ("Media", 4)])
    structure = size_factor_structure(panel, industry_col="industry", pool_labels={"industry": "Other sectors"})
    assert structure.group_info["industry"]["labels"] == ["Banks", "Energy", "Other sectors"]
    risk_panel, chosen = structure.apply(panel, prefix="model_")
    assert chosen["industry_col"] == "model_industry" and chosen["country_col"] is None
    assert set(risk_panel["model_industry"].unique()) == {"Banks", "Energy", "Other sectors"}
    assert structure.style_factors == [] and structure.describe() == "market, 3 industries"


def test_a_single_label_gives_no_factor():
    """One sector with enough stocks and a pool: two labels, a factor. No sector with enough stocks: one label, the market again."""
    panel = _panel(20, industries=[("Tech", 8), ("A", 4), ("B", 4), ("C", 4)], countries=[("US", 20)])
    structure = size_factor_structure(panel, industry_col="industry", country_col="country")
    assert structure.group_info["industry"]["labels"] == ["Other industries", "Tech"]
    assert "country" not in structure.group_info and "country" not in structure.left_out      # one country is no choice
    structure = size_factor_structure(panel, industry_col="industry", min_group_names=9)
    assert structure.groups == {} and structure.left_out["industry"] == "no industry has 9 stocks"


def test_groups_that_exceed_the_budget_are_dropped_countries_first():
    panel = _panel(
        30,
        industries=[("Banks", 8), ("Energy", 8), ("Tech", 7), ("Media", 7)],
        countries=[("FR", 12), ("DE", 10), ("NL", 8)],
    )
    styles = _styles(panel, ["beta", "momentum", "size", "leverage"])
    kwargs = dict(industry_col="industry", country_col="country", weight_col="mkt_cap")

    roomy = size_factor_structure(panel, styles, **kwargs)                              # 10 parameters
    assert roomy.describe() == "market, 4 industries, 3 countries, 4 styles" and roomy.n_free_factors == 10

    tight = size_factor_structure(panel, styles, names_per_factor=6, **kwargs)          # 5 parameters
    assert tight.left_out["country"] == "30 stocks leave no room for 3 more factors"
    assert "industry" not in tight.left_out and list(tight.groups) == ["industry"]
    assert tight.style_factors == ["beta"] and tight.n_free_factors == 5
    assert tight.left_out["momentum"] == "no room: 30 stocks carry 5 free factors"

    tighter = size_factor_structure(panel, styles, names_per_factor=10, **kwargs)       # 3 parameters
    assert tighter.left_out["country"] == "30 stocks leave no room for 3 more factors"
    assert tighter.left_out["industry"] == "30 stocks leave no room for 4 more factors"
    assert tighter.groups == {} and tighter.style_factors == ["beta", "momentum"] and tighter.n_free_factors == 3
    _, chosen = tighter.apply(panel, styles)
    assert chosen["industry_col"] is None and chosen["country_col"] is None


# ------------------------------------------------------------------------------------------- styles
def test_a_style_has_to_be_known_for_most_stocks_on_the_dates_that_are_checked():
    panel = _panel(20)
    dates = _dates(panel)
    middle, last = dates[len(dates) // 2], dates[-1]
    assets = panel.index.get_level_values(1)
    level = panel.index.get_level_values(0)
    names = list(assets.unique())
    styles = _styles(panel, ["beta", "momentum", "size", "leverage", "liquidity"])
    styles.loc[assets.isin(names[:6]) & (level >= dates[-5]), "momentum"] = np.nan       # 70% of the stocks today
    styles.loc[assets.isin(names[:10]) & (level <= dates[200]), "size"] = np.nan         # 50% in the first two thirds
    styles.loc[level < dates[-10], "leverage"] = np.nan                                  # ten days old
    styles.loc[assets.isin(names[:4]), "liquidity"] = np.nan                             # 80%: enough

    structure = size_factor_structure(panel, styles)
    assert structure.style_factors == ["beta", "liquidity"]
    assert structure.left_out["momentum"] == f"known for 70% of the stocks on {last:%Y-%m-%d}"
    assert structure.left_out["size"] == f"known for 50% of the stocks on {middle:%Y-%m-%d}"
    assert structure.left_out["leverage"] == f"known for 0% of the stocks on {middle:%Y-%m-%d}"
    assert structure.coverage.round(2).to_dict() == {"beta": 1.0, "momentum": 0.7, "size": 0.5, "leverage": 0.0, "liquidity": 0.8}

    # the dates and the bar are the caller's to choose
    assert size_factor_structure(panel, styles, check_dates=[last]).style_factors == ["beta", "size", "liquidity"]
    assert size_factor_structure(panel, styles, min_coverage=0.7).style_factors == ["beta", "momentum", "liquidity"]
    # a style that is known today but has no two cross-sections a month apart cannot be judged yet
    young = size_factor_structure(panel, styles[["leverage"]], check_dates=[last])
    assert young.style_factors == []
    assert young.left_out["leverage"] == f"too little history before {last:%Y-%m-%d} to tell whether its values last a month"
    with pytest.raises(ValueError, match="check_dates is empty"):
        size_factor_structure(panel, styles, check_dates=[])


def test_a_style_has_to_last_a_month():
    panel = _panel(40)
    styles = _styles(panel, ["beta", "reversal", "size"])
    lasting = style_stability(styles)
    assert lasting["beta"] > 0.9 and lasting["size"] > 0.9 and abs(lasting["reversal"]) < 0.1

    structure = size_factor_structure(panel, styles)
    assert structure.style_factors == ["beta", "size"]
    assert structure.stability.round(6).to_dict() == lasting.round(6).to_dict()
    assert structure.left_out["reversal"] == (
        f"unstable: its values a month apart correlate {round(float(lasting['reversal']), 2) + 0.0:.2f} across stocks, below 0.80"
    )
    # the bar can be moved or taken away
    assert size_factor_structure(panel, styles, min_stability=None).style_factors == ["beta", "size", "reversal"]
    assert size_factor_structure(panel, styles, min_stability=-1.0).style_factors == ["beta", "size", "reversal"]
    assert size_factor_structure(panel, styles, min_stability=0.999).style_factors == []


def test_style_stability_reads_ranks_a_month_apart():
    panel = _panel(30)
    dates = _dates(panel)
    assets = panel.index.get_level_values(1)
    order = pd.Series(np.arange(30.0), index=assets.unique())
    fixed = pd.Series(assets.map(order).to_numpy(dtype=float), index=panel.index)
    flipped = fixed.where(panel.index.get_level_values(0) < dates[150], -fixed)          # the ranking turns over once
    styles = pd.DataFrame({"fixed": fixed, "flipped": flipped})

    lasting = style_stability(styles)
    assert lasting["fixed"] == pytest.approx(1.0)
    # 21 of the 279 pairs of cross-sections straddle the day the ranking turned over
    assert lasting["flipped"] == pytest.approx((258 - 21) / 279)
    assert style_stability(styles, until=dates[149])["flipped"] == pytest.approx(1.0)
    assert style_stability(styles, step=1)["flipped"] == pytest.approx((298 - 1) / 299)
    assert np.isnan(style_stability(styles, until=dates[20])["fixed"])                   # no two cross-sections 21 bars apart


def test_the_priority_orders_the_styles_and_other_columns_follow():
    panel = _panel(30)
    styles = _styles(panel, ["quality", "size", "sentiment", "beta"])
    assert size_factor_structure(panel, styles).style_factors == ["beta", "size", "quality", "sentiment"]
    assert size_factor_structure(panel, styles, priority=("sentiment",)).style_factors == ["sentiment", "quality", "size", "beta"]
    tight = size_factor_structure(panel, styles, names_per_factor=10)                    # the market and two styles
    assert tight.style_factors == ["beta", "size"]
    assert tight.left_out["quality"] == "no room: 30 stocks carry 3 free factors"
    # a name of the priority list that the table lacks is reported too
    assert tight.left_out["momentum"] == "the table of characteristics has no such column"
    assert "beta" not in tight.left_out


def test_use_styles_takes_the_styles_as_they_are_given():
    panel = _panel(12)
    styles = _styles(panel, ["beta", "reversal", "size", "momentum", "leverage"])
    structure = size_factor_structure(panel, styles, use_styles=["reversal", "size", "momentum", "beta"])
    # neither the budget (four parameters for 12 stocks) nor the stability test is applied to them
    assert structure.style_factors == ["reversal", "size", "momentum", "beta"]
    assert (structure.max_free_factors, structure.n_free_factors, structure.min_assets) == (4, 5, 12)
    assert structure.left_out["leverage"] == "not among the styles asked for"
    with pytest.raises(ValueError, match="cannot give the style"):
        size_factor_structure(panel, styles, use_styles=["beta", "quality"])


def test_without_styles_the_structure_has_groups_only():
    panel = _panel(30, industries=[("Banks", 15), ("Energy", 15)])
    structure = size_factor_structure(panel, industry_col="industry")
    assert structure.style_factors == [] and structure.describe() == "market, 2 industries"
    assert structure.n_free_factors == 2 and structure.coverage.empty and structure.stability.empty
    risk_panel, chosen = structure.apply(panel)
    assert chosen["style_factors"] == [] and chosen["industry_col"] == "risk_industry"


# -------------------------------------------------------------------------------- stocks that count
def test_only_members_with_a_return_and_a_weight_count():
    panel = _panel(40)
    dates = _dates(panel)
    assets = panel.index.get_level_values(1)
    level = panel.index.get_level_values(0)
    names = list(assets.unique())
    assert size_factor_structure(panel).n_names == 40

    # ten stocks are not members of the estimation universe
    panel["member"] = ~assets.isin(names[:10])
    assert size_factor_structure(panel, universe_col="member").n_names == 30
    assert size_factor_structure(panel, universe_col="member").max_free_factors == 10

    # four members have no capitalization: they have no weight in a regression
    capped = panel.copy()
    capped.loc[assets.isin(names[10:14]), "mkt_cap"] = np.nan
    structure = size_factor_structure(capped, weight_col="mkt_cap", universe_col="member")
    assert structure.weights_known and structure.n_names == 26
    # ... but when capitalizations are missing for most stocks the regressions cannot be weighted by them
    capped.loc[assets.isin(names[10:35]), "mkt_cap"] = np.nan
    structure = size_factor_structure(capped, weight_col="mkt_cap", universe_col="member")
    assert not structure.weights_known and structure.n_names == 30

    # a stock without a return is not counted, and the count is the median of the last year
    halted = panel.copy()
    halted.loc[assets.isin(names[30:36]) & (level >= dates[-200]), "ret"] = np.nan
    assert size_factor_structure(halted, universe_col="member").n_names == 24
    halted = panel.copy()
    halted.loc[assets.isin(names[30:36]) & (level >= dates[-100]), "ret"] = np.nan
    assert size_factor_structure(halted, universe_col="member").n_names == 30


def test_styles_are_judged_on_the_members():
    """The coverage of a style is its share among the members, so stocks outside the universe do not hide a gap."""
    panel = _panel(40)
    assets = panel.index.get_level_values(1)
    names = list(assets.unique())
    panel["member"] = ~assets.isin(names[:20])
    styles = _styles(panel, ["beta", "size"])
    styles.loc[assets.isin(names[20:30]), "size"] = np.nan          # half of the members, a quarter of all stocks
    structure = size_factor_structure(panel, styles, universe_col="member")
    assert structure.style_factors == ["beta"]
    assert structure.left_out["size"].startswith("known for 50% of the stocks on ")
    assert size_factor_structure(panel, styles).style_factors == ["beta"]               # 75% of all stocks: not enough either
    styles.loc[assets.isin(names[:20]), "size"] = np.nan            # no value outside the universe, every member has one
    styles.loc[assets.isin(names[20:30]), "size"] = 1.0 + np.arange(int(assets.isin(names[20:30]).sum())) % 10
    assert size_factor_structure(panel, styles, universe_col="member").style_factors == ["beta", "size"]


def test_a_market_on_several_exchanges_looks_back_over_a_holiday():
    """On the latest date half of the stocks have no bar; with `lookback_bars` their latest label still counts."""
    panel = _panel(20, industries=[("Banks", 10), ("Energy", 10)])
    dates = _dates(panel)
    assets = panel.index.get_level_values(1)
    names = list(assets.unique())
    closed = assets.isin(names[:10]) & (panel.index.get_level_values(0) == dates[-1])
    holiday = panel[~closed]                                         # the exchange of the banks is closed today
    one = size_factor_structure(holiday, industry_col="industry")
    assert one.group_info["industry"]["names"] == {"Energy": 10}
    two = size_factor_structure(holiday, industry_col="industry", lookback_bars=2)
    assert two.group_info["industry"]["names"] == {"Banks": 10, "Energy": 10}
    assert two.n_names == 20 and two.as_of == dates[-1]


# ------------------------------------------------------------------------------------------- inputs
def test_inputs_are_checked():
    panel = _panel(10)
    with pytest.raises(TypeError, match="indexed by"):
        size_factor_structure(panel.reset_index())
    with pytest.raises(ValueError, match="missing column"):
        size_factor_structure(panel, industry_col="sector")
    with pytest.raises(ValueError, match="lookback_bars"):
        size_factor_structure(panel, lookback_bars=0)
    with pytest.raises(ValueError, match="min_group_names"):
        size_factor_structure(panel, min_group_names=0)
    with pytest.raises(ValueError, match="no return"):
        size_factor_structure(panel.assign(ret=np.nan))
    structure = size_factor_structure(panel, _styles(panel, ["beta"]))
    with pytest.raises(ValueError, match="neither in the panel nor in `styles`"):
        structure.apply(panel)


def test_the_default_priority_is_the_library_styles():
    from factorlab.risk.characteristics import STYLE_CHARACTERISTICS

    assert len(STYLE_PRIORITY) == 18 and len(set(STYLE_PRIORITY)) == 18
    assert set(STYLE_PRIORITY) == set(STYLE_CHARACTERISTICS)
    assert STYLE_PRIORITY[:3] == ("beta", "momentum", "size")


# ------------------------------------------------------------------- industries inside the sectors
def _fine_panel():
    """64 stocks in four sectors, one of them thin, with finer labels that three stocks do not have."""
    panel = _panel(64, industries=[("Tech", 30), ("Money", 20), ("Utils", 10), ("Media", 4)])
    fine = ([("Chips", 12), ("Softw", 11), ("Hardw", 4), (None, 3)]            # Tech
            + [("Banks", 10), ("Insur", 6), ("RlEst", 4)]                       # Money
            + [("Power", 6), ("Gas", 4)]                                        # Utils: no industry of ten
            + [("Fun", 4)])                                                     # Media: too thin to be a sector
    labels = [label for label, count in fine for _ in range(count)]
    assets = panel.index.get_level_values(1)
    panel["fine"] = assets.map(dict(zip(list(assets.unique()), labels))).astype(object)
    return panel


def test_large_industries_leave_their_sector_and_the_rest_stays_together():
    panel = _fine_panel()
    styles = _styles(panel, ["beta", "momentum", "size", "leverage"])
    kwargs = dict(industry_col="industry", weight_col="mkt_cap")
    sectors = size_factor_structure(panel, styles, **kwargs)
    assert sectors.group_info["industry"]["labels"] == ["Money", "Other industries", "Tech", "Utils"]
    assert not sectors.fine_industries and "fine industries" not in sectors.left_out

    structure = size_factor_structure(panel, styles, fine_industry_col="fine", **kwargs)
    info = structure.group_info["industry"]
    assert structure.fine_industries and "fine industries" not in structure.left_out
    # an industry of ten stocks is a factor; the rest of its sector stays one group under the sector's bar of five;
    # a sector without such an industry keeps its name, and a sector that was too thin stays in the common pool
    assert info["labels"] == ["Banks", "Chips", "Money: other", "Other industries", "Softw", "Tech: other", "Utils"]
    assert info["names"] == {"Chips": 12, "Softw": 11, "Tech: other": 7, "Banks": 10, "Money: other": 10, "Utils": 10, "Other industries": 4}
    assert info["pooled"] == ["Fun", "Gas", "Hardw", "Insur", "Power", "RlEst"]
    assert structure.describe() == "market, 7 industries, 4 styles" and structure.n_free_factors == 1 + 6 + 4
    assert structure.style_factors == sectors.style_factors

    # the three stocks without a finer label stay with their sector
    last = _dates(panel)[-1]
    today = structure.groups["industry"].xs(last)
    unlabelled = panel["fine"].xs(last).isna()
    assert int(unlabelled.sum()) == 3 and set(today[unlabelled]) == {"Tech: other"}

    # and a model can be fitted on it
    risk_panel, chosen = structure.apply(panel, styles)
    model = FactorRiskModel(**chosen, weight_col="mkt_cap").fit(risk_panel)
    assert list(model.factor_returns_.columns) == ["market"] + info["labels"] + ["beta", "momentum", "size", "leverage"]


def test_finer_labels_are_not_used_when_none_is_large_enough_or_the_styles_need_the_room():
    panel = _fine_panel()
    styles = _styles(panel, ["beta", "momentum", "size", "leverage"])
    kwargs = dict(industry_col="industry", weight_col="mkt_cap")
    sectors = size_factor_structure(panel, styles, **kwargs)

    none = size_factor_structure(panel, styles, fine_industry_col="fine", min_fine_names=13, **kwargs)
    assert not none.fine_industries and none.left_out["fine industries"] == "no label of fine has 13 stocks"
    assert none.groups["industry"].equals(sectors.groups["industry"]) and none.group_info == sectors.group_info
    assert none.style_factors == sectors.style_factors and none.n_free_factors == sectors.n_free_factors

    # 64 stocks at seven per factor carry nine parameters: the market, four sectors and four styles fill them, and
    # an industry never takes the place of a style that describes every stock
    kwargs["names_per_factor"] = 7
    tight_sectors = size_factor_structure(panel, styles, **kwargs)
    tight = size_factor_structure(panel, styles, fine_industry_col="fine", **kwargs)
    assert tight.left_out["fine industries"] == "64 stocks leave no room for 7 industries beside 4 styles"
    assert not tight.fine_industries and tight.group_info == tight_sectors.group_info
    assert tight.style_factors == ["beta", "momentum", "size", "leverage"] and tight.n_free_factors == 8

    # the styles asked for by name count in the same way
    asked = size_factor_structure(panel, styles, fine_industry_col="fine", use_styles=["beta"], **kwargs)
    assert asked.fine_industries and asked.n_free_factors == 1 + 6 + 1

    with pytest.raises(ValueError, match="fine_industry_col needs industry_col"):
        size_factor_structure(panel, styles, fine_industry_col="fine")
    with pytest.raises(ValueError, match="min_fine_names must be at least min_group_names"):
        size_factor_structure(panel, styles, fine_industry_col="fine", min_fine_names=4, industry_col="industry")
    with pytest.raises(ValueError, match="min_fine_names must be at least 2"):
        size_factor_structure(panel, styles, fine_industry_col="fine", min_fine_names=1, min_group_names=1, industry_col="industry")
    with pytest.raises(ValueError, match="missing column"):
        size_factor_structure(panel, styles, fine_industry_col="finer", industry_col="industry")


def test_the_finer_structure_reads_the_risk_of_one_industry():
    """A market with industries inside its sectors: a portfolio of one industry against its sector is forecast too low by sectors alone."""
    from factorlab.risk import evaluate_risk_model

    panel, truth = simulate_factor_panel(n_dates=420, n_assets=300, n_industries=5, n_styles=3, n_subindustries=15, seed=SEED)
    names = ["style0", "style1", "style2"]
    kwargs = dict(industry_col="industry", weight_col="mkt_cap", use_styles=names)
    coarse = size_factor_structure(panel, panel[names], **kwargs)
    fine = size_factor_structure(panel, panel[names], fine_industry_col="subindustry", **kwargs)
    assert fine.fine_industries and len(fine.group_info["industry"]["labels"]) > len(coarse.group_info["industry"]["labels"])

    sizes = truth["subindustry"].value_counts()
    sector_size = truth["industry"].value_counts()
    wide, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    first = panel.xs(_dates(panel)[0], level=0)
    sub, sector = first["subindustry"].reindex(caps.columns), first["industry"].reindex(caps.columns)
    portfolios = {}
    for name, n in sizes.items():
        parent = truth["subindustry_parent"][name]
        if n < 10 or n == sector_size[parent]:
            continue
        inside, base = (sub == name).to_numpy(), (sector == parent).to_numpy()
        long, short = caps * inside[None, :], caps * base[None, :]
        portfolios[f"in:{name}"] = long.div(long.sum(axis=1), axis=0) - short.div(short.sum(axis=1), axis=0)
    assert len(portfolios) >= 5

    cards = {}
    for key, structure in (("sectors", coarse), ("fine", fine)):
        risk_panel, chosen = structure.apply(panel)
        model = FactorRiskModel(**chosen, weight_col="mkt_cap").fit(risk_panel)
        cards[key] = evaluate_risk_model(model, wide, start=model.first_date(), caps=caps, portfolios=portfolios, n_random=20)
    rows = list(portfolios)
    assert cards["sectors"].loc[rows, "bias"].mean() > 1.07
    assert 0.90 < cards["fine"].loc[rows, "bias"].mean() < 1.07
    assert cards["fine"].loc[rows, "qlike"].mean() < cards["sectors"].loc[rows, "qlike"].mean()
    for test in ("cap_weight", "random_long_short", "min_variance"):
        assert 0.85 < cards["fine"].loc[test, "bias"] < 1.15, test
