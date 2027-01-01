"""
Tests of the wider factor structure of the risk model: countries next to industries, and thin
industries or countries folded into larger groups.

The model tests run on simulated markets (`factorlab.risk.simulate_factor_panel`) with countries and
with finer industries of unequal size, where the factor returns behind the prices are known.
Thresholds were chosen to hold for any random seed, not only for `SEED`.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import FactorRiskModel, evaluate_risk_model, fold_thin_groups, simulate_factor_panel

SEED = 11
STYLES = ["style0", "style1", "style2"]


# ------------------------------------------------------------------------------------------ helpers
def _labels(schedule, parent=None):
    """
    A `(date, asset)` panel with a `label` column and, with `parent`, a `parent` column.

    `schedule` maps a date to `{label: number of stocks}`; the stocks of a label are named
    `<label>_00`, `<label>_01`, ... and have a row on a date when their number is below the count.
    """
    rows = []
    for date, counts in schedule.items():
        for label, n in counts.items():
            for i in range(n):
                rows.append((pd.Timestamp(date), f"{label}_{i:02d}", label, None if parent is None else parent[label]))
    return pd.DataFrame(rows, columns=["date", "asset", "label", "parent"]).set_index(["date", "asset"]).sort_index()


def _folded_of(folded, date, label):
    """Folded labels, on `date`, of the stocks whose original label is `label`."""
    day = folded.xs(pd.Timestamp(date), level=0)
    return sorted(set(day[[a.rsplit("_", 1)[0] == label for a in day.index]]))


def _relative(panel, col, caps, parent_col=None):
    """Cap-weighted portfolio of every label of `col` minus the market (or minus the label's parent), by date."""
    first = panel.xs(panel.index.get_level_values(0)[0], level=0)
    labels = first[col].reindex(caps.columns)
    parents = None if parent_col is None else first[parent_col].reindex(caps.columns)
    out = {}
    for name in sorted(labels.dropna().unique()):
        inside = (labels == name).to_numpy()
        base = np.ones(len(inside), dtype=bool) if parents is None else (parents == parents[inside].iloc[0]).to_numpy()
        long, short = caps * inside[None, :], caps * base[None, :]
        out[name] = long.div(long.sum(axis=1), axis=0) - short.div(short.sum(axis=1), axis=0)
    return out


def _cap_share(caps, labels, names):
    """Share of each label in the capitalization of the market, by date (labels fixed over time)."""
    share = pd.DataFrame({name: caps.loc[:, (labels == name).to_numpy()].sum(axis=1) for name in names})
    return share.div(caps.sum(axis=1), axis=0)


# ---------------------------------------------------------------------------------------- simulator
def test_simulator_adds_countries_and_finer_industries_without_touching_the_rest():
    kw = dict(n_dates=120, n_assets=200, n_industries=5, n_styles=3, seed=SEED)
    plain, truth0 = simulate_factor_panel(**kw)
    panel, truth = simulate_factor_panel(n_subindustries=15, n_countries=4, **kw)

    assert list(panel.columns) == ["ret", "close", "mkt_cap", "industry", "subindustry", "country"] + STYLES + ["signal"]
    assert "subindustry" not in plain.columns and "country" not in plain.columns
    assert truth0["subindustry"] is None and truth0["country"] is None and truth0["subindustry_parent"] is None
    names = truth["factors"]
    assert names[:6] == ["market"] + [f"IND{j:02d}" for j in range(5)]
    assert names[6:21] == list(truth["subindustry_parent"].index) and names[21:25] == [f"CTY{c:02d}" for c in range(4)]
    assert names[25:] == STYLES
    assert truth["factor_cov"].shape == (28, 28) and truth["exposures"].shape == (120, 200, 28)
    # the random streams of the plain panel are untouched: same market, styles, specific returns, characteristics
    same = ["market"] + STYLES
    pd.testing.assert_frame_equal(truth["factor_returns"][same], truth0["factor_returns"][same])
    pd.testing.assert_frame_equal(truth["specific_returns"], truth0["specific_returns"])
    pd.testing.assert_frame_equal(panel[STYLES], plain[STYLES])

    # every finer industry sits in one industry, sizes fall with the rank, nobody is alone
    sub, ind, cty = truth["subindustry"], truth["industry"], truth["country"]
    assert (truth["subindustry_parent"].reindex(sub.to_numpy()).to_numpy() == ind.to_numpy()).all()
    sizes = sub.value_counts()
    assert sizes.min() >= 2 and sizes.max() >= 5 * sizes.min() and sizes.sum() == 200
    by_country = cty.value_counts().reindex([f"CTY{c:02d}" for c in range(4)])
    assert by_country.is_monotonic_decreasing and by_country.iloc[0] >= 3 * by_country.iloc[-1]

    # returns are B f + e, and the 0/1 factor returns obey the constraints of the model
    B, f = truth["exposures"], truth["factor_returns"].to_numpy()
    ret, caps = panel["ret"].unstack().to_numpy(), panel["mkt_cap"].unstack().to_numpy()
    eps = truth["specific_returns"].to_numpy()
    for t in (1, 60, 119):
        np.testing.assert_allclose(ret[t], B[t - 1] @ f[t] + eps[t], atol=1e-12)
        w = caps[t - 1] / caps[t - 1].sum()
        expo = w @ B[t - 1]
        assert abs(expo[1:6] @ f[t, 1:6]) < 1e-12              # industries
        assert abs(expo[21:25] @ f[t, 21:25]) < 1e-12          # countries
        for j in range(5):                                      # finer industries inside each industry
            cols = [6 + k for k in range(15) if k % 5 == j]
            assert abs(expo[cols] @ f[t, cols]) < 1e-12


def test_simulator_equal_groups_and_validation():
    _, truth = simulate_factor_panel(n_dates=10, n_assets=120, n_industries=3, n_styles=0, n_countries=4, group_skew=0.0, seed=SEED)
    assert truth["country"].value_counts().tolist() == [30, 30, 30, 30]
    with pytest.raises(ValueError, match="at least two assets"):
        simulate_factor_panel(n_dates=10, n_assets=20, n_countries=11)
    with pytest.raises(ValueError, match="n_subindustries needs"):
        simulate_factor_panel(n_dates=10, n_assets=60, n_industries=0, n_subindustries=4)
    with pytest.raises(ValueError, match="n_subindustries needs"):
        simulate_factor_panel(n_dates=10, n_assets=60, n_industries=6, n_subindustries=4)
    with pytest.raises(ValueError, match="group_skew"):
        simulate_factor_panel(n_dates=10, n_assets=60, n_countries=3, group_skew=-1.0)


# ------------------------------------------------------------------------------------------ folding
PARENT = {"A1": "A", "A2": "A", "A3": "A", "B1": "B", "B2": "B", "C1": "C"}


def test_thin_labels_join_the_rest_of_their_parent():
    panel = _labels({"2020-01-02": {"A1": 12, "A2": 6, "A3": 5, "B1": 10, "B2": 2, "C1": 4}}, PARENT)
    with pytest.warns(RuntimeWarning, match="'Other' holds fewer than 5 stocks"):
        folded, table = fold_thin_groups(panel, "label", parent_col="parent", min_names=10, return_table=True)
    assert folded.index.equals(panel.index) and folded.name == "label"
    d = "2020-01-02"
    assert _folded_of(folded, d, "A1") == ["A1"]                       # enough stocks: a factor of its own
    assert _folded_of(folded, d, "A2") == ["A: other"]                 # 6 + 5 stocks: the rest of sector A
    assert _folded_of(folded, d, "A3") == ["A: other"]
    assert _folded_of(folded, d, "B1") == ["B1"]
    assert _folded_of(folded, d, "B2") == ["B1"]                       # a pool of 2 joins the kept label of its sector
    assert _folded_of(folded, d, "C1") == ["Other"]                    # no kept label in sector C

    assert list(table.columns) == ["review_date", "parent", "label", "n_names", "folded"]
    assert len(table) == 6 and (table["review_date"] == pd.Timestamp(d)).all()
    got = table.set_index("label")
    assert got["n_names"].to_dict() == {"A1": 12, "A2": 6, "A3": 5, "B1": 10, "B2": 2, "C1": 4}
    assert got["folded"].to_dict() == {"A1": "A1", "A2": "A: other", "A3": "A: other", "B1": "B1", "B2": "B1", "C1": "Other"}
    assert got["parent"].to_dict() == PARENT


def test_the_rest_of_a_sector_can_have_a_lower_bar_than_its_industries():
    """An industry needs ten stocks; what is left of its sector is a broad group and needs five, as a sector does."""
    parent = {**PARENT, "D1": "D"}
    panel = _labels({
        "2020-01-02": {"A1": 12, "A2": 6, "B1": 10, "B2": 2, "C1": 7, "D1": 4},
        "2021-01-04": {"A1": 12, "A2": 6, "B1": 10, "B2": 2, "C1": 3, "D1": 4},
        "2022-01-03": {"A1": 12, "A2": 6, "B1": 10, "B2": 2, "C1": 2, "D1": 4},
    }, parent)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        same_bar = fold_thin_groups(panel, "label", parent_col="parent", min_names=10)
        lower = fold_thin_groups(panel, "label", parent_col="parent", min_names=10, min_pool_names=5)
    d = "2020-01-02"
    assert _folded_of(same_bar, d, "A2") == ["A1"] and _folded_of(same_bar, d, "C1") == ["Other"]
    assert _folded_of(lower, d, "A1") == ["A1"] and _folded_of(lower, d, "B1") == ["B1"]
    assert _folded_of(lower, d, "A2") == ["A: other"]                  # six stocks: the rest of sector A stands alone
    assert _folded_of(lower, d, "B2") == ["B1"]                        # two stocks still join the industry of their sector
    assert _folded_of(lower, d, "C1") == ["C: other"]                  # a sector without a large industry keeps its seven stocks together
    assert _folded_of(lower, d, "D1") == ["Other"]                     # four stocks are below the bar of a sector as well
    assert _folded_of(lower, "2021-01-04", "C1") == ["C: other"]       # it stays down to three stocks
    assert _folded_of(lower, "2022-01-03", "C1") == ["Other"]
    with pytest.raises(ValueError, match="min_pool_names"):
        fold_thin_groups(panel, "label", parent_col="parent", min_names=10, min_pool_names=0)


def test_without_parents_thin_labels_share_one_pool():
    panel = _labels({"2020-01-02": {"X": 12, "Y": 3, "Z": 2}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                  # five stocks in the pool: nothing to warn about
        folded = fold_thin_groups(panel, "label", min_names=5, other="Rest")
    assert folded.value_counts().to_dict() == {"X": 12, "Rest": 5}


def test_a_label_near_the_limit_does_not_flip_every_year():
    counts = {"2020-01-02": 10, "2020-07-01": 2, "2021-01-04": 7, "2022-01-03": 4, "2023-01-02": 7, "2024-01-02": 10}
    panel = _labels({date: {"BIG": 20, "H": n, "T1": 6, "T2": 6} for date, n in counts.items()})
    folded = fold_thin_groups(panel, "label", min_names=10)            # keeps a factor down to 5 stocks
    assert _folded_of(folded, "2020-01-02", "T1") == _folded_of(folded, "2024-01-02", "T2") == ["Other"]
    got = {date: _folded_of(folded, date, "H") for date in counts}
    assert got == {
        "2020-01-02": ["H"],        # 10 stocks: a factor of its own
        "2020-07-01": ["H"],        # no review in July: the decision of January stands
        "2021-01-04": ["H"],        # 7 stocks: fewer than 10, but it has a factor and keeps it
        "2022-01-03": ["Other"],    # 4 stocks: lost
        "2023-01-02": ["Other"],    # 7 stocks are not enough to get it back
        "2024-01-02": ["H"],        # 10 are
    }
    strict = fold_thin_groups(panel, "label", min_names=10, min_keep=10)
    assert _folded_of(strict, "2021-01-04", "H") == ["Other"]
    twice = fold_thin_groups(panel, "label", min_names=10, review_months=(1, 7))
    assert _folded_of(twice, "2020-07-01", "H") == ["Other"]
    once = fold_thin_groups(panel, "label", min_names=10, review_months=())
    assert all(_folded_of(once, date, "H") == ["H"] for date in counts)


def test_folding_is_point_in_time():
    counts = {"2020-01-02": 10, "2020-07-01": 2, "2021-01-04": 7, "2022-01-03": 4, "2023-01-02": 7, "2024-01-02": 10}
    panel = _labels({date: {"BIG": 20, "H": n, "P1": 3, "P2": 12 - n} for date, n in counts.items()},
                    {"BIG": "S", "H": "S", "P1": "T", "P2": "T"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        full = fold_thin_groups(panel, "label", parent_col="parent", min_names=10)
        for cut in ("2020-07-01", "2022-01-03", "2023-06-30"):
            part = panel[panel.index.get_level_values(0) <= pd.Timestamp(cut)]
            pd.testing.assert_series_equal(fold_thin_groups(part, "label", parent_col="parent", min_names=10), full.loc[part.index])
        # the order of the rows does not matter
        shuffled = panel.sample(frac=1.0, random_state=SEED)
        pd.testing.assert_series_equal(fold_thin_groups(shuffled, "label", parent_col="parent", min_names=10), full.loc[shuffled.index])


def test_only_the_estimation_universe_is_counted():
    panel = _labels({"2020-01-02": {"U": 12, "V": 12}})
    number = panel.index.get_level_values(1).str[-2:].astype(int)
    panel["member"] = ((panel["label"] == "V") | (number < 5)).astype(object)   # 5 of the 12 stocks of U are members
    panel.loc[panel.index[0], "member"] = np.nan                                 # a missing flag counts as outside
    assert fold_thin_groups(panel, "label", min_names=10).value_counts().to_dict() == {"U": 12, "V": 12}
    with pytest.warns(RuntimeWarning, match="'Other' holds fewer than"):
        folded = fold_thin_groups(panel, "label", min_names=10, universe_col="member")
    assert folded.value_counts().to_dict() == {"Other": 12, "V": 12}      # the stocks outside the universe are folded too


def test_parents_are_read_stock_by_stock():
    # the fine label M straddles two sectors: its stocks follow their own sector
    rows = [("A1", "A")] * 12 + [("A2", "A")] * 8 + [("B1", "B")] * 12 + [("M", "A")] * 3 + [("M", "B")] * 3
    panel = pd.DataFrame(
        {"label": [r[0] for r in rows], "parent": [r[1] for r in rows]},
        index=pd.MultiIndex.from_product([[pd.Timestamp("2020-01-02")], [f"S{i:02d}" for i in range(len(rows))]], names=["date", "asset"]),
    )
    folded = fold_thin_groups(panel, "label", parent_col="parent", min_names=10)
    m = folded[panel["label"] == "M"]
    assert m[(panel["parent"] == "A")[m.index]].tolist() == ["A: other"] * 3     # 8 + 3 stocks: sector A has a pool
    assert m[(panel["parent"] == "B")[m.index]].tolist() == ["B1"] * 3           # 3 stocks: they join B1
    assert folded[panel["label"] == "A2"].tolist() == ["A: other"] * 8


def test_missing_labels_and_parents():
    panel = _labels({"2020-01-02": {"A1": 12, "A2": 11, "B2": 3}}, {"A1": "A", "A2": "A", "B2": "B"})
    no_label = panel.index[panel["label"] == "A1"][:2]
    no_parent = panel.index[panel["label"] == "A2"][:1].append(panel.index[panel["label"] == "B2"][:1])
    panel.loc[no_label, "label"] = np.nan
    panel.loc[no_parent, "parent"] = None
    with pytest.warns(RuntimeWarning, match="'Other' holds fewer than"):
        folded = fold_thin_groups(panel, "label", parent_col="parent", min_names=10)
    assert folded[no_label].isna().all() and folded.notna().sum() == len(panel) - 2
    assert folded[no_parent].tolist() == ["A2", "Other"]      # a kept label needs no parent; a thin one without parent joins the common pool
    assert set(folded.dropna()) == {"A1", "A2", "Other"}


def test_one_label_left_and_bad_arguments():
    panel = _labels({"2020-01-02": {"X": 4, "Y": 3}})
    with pytest.warns(RuntimeWarning, match="one label only"):
        folded = fold_thin_groups(panel, "label", min_names=10, min_keep=1)
    assert set(folded) == {"Other"}
    with pytest.raises(TypeError, match="indexed by"):
        fold_thin_groups(panel.reset_index(), "label")
    with pytest.raises(ValueError, match="missing column"):
        fold_thin_groups(panel, "sector")
    with pytest.raises(ValueError, match="same column"):
        fold_thin_groups(panel, "label", parent_col="label")
    with pytest.raises(ValueError, match="min_keep"):
        fold_thin_groups(panel, "label", min_names=5, min_keep=6)
    with pytest.raises(ValueError, match="min_keep"):
        fold_thin_groups(panel, "label", min_names=0)
    with pytest.raises(ValueError, match="review_months"):
        fold_thin_groups(panel, "label", review_months=(0,))
    with pytest.raises(ValueError, match="holds no label"):
        fold_thin_groups(panel.assign(label=np.nan), "label")
    numbered = panel.copy()
    numbered.index = pd.MultiIndex.from_arrays([np.zeros(len(panel), dtype=int), panel.index.get_level_values(1)])
    with pytest.raises(TypeError, match="dates"):
        fold_thin_groups(numbered, "label")
    assert fold_thin_groups(panel, "label", min_names=2).tolist() == panel["label"].tolist()   # default min_keep never exceeds min_names


# ------------------------------------------------------------------------------ model with countries
@pytest.fixture(scope="module")
def world():
    return simulate_factor_panel(n_dates=420, n_assets=240, n_industries=4, n_styles=3, n_countries=4, seed=SEED)


@pytest.fixture(scope="module")
def world_model(world):
    return FactorRiskModel(STYLES, industry_col="industry", country_col="country", weight_col="mkt_cap").fit(world[0])


@pytest.fixture(scope="module")
def world_wide(world):
    return world[0]["ret"].unstack(), world[0]["mkt_cap"].unstack()


def test_countries_are_a_second_group_of_factors(world, world_model, world_wide):
    panel, truth = world
    model = world_model
    countries, industries = [f"CTY{c:02d}" for c in range(4)], [f"IND{j:02d}" for j in range(4)]
    assert model.factors_ == ["market"] + industries + countries + STYLES
    assert list(model.factor_groups_) == ["market", "industry", "country", "style"]
    assert model.factor_groups_["country"] == countries and model.factor_groups_["industry"] == industries
    assert model.summary()["group"].tolist() == ["market"] + ["industry"] * 4 + ["country"] * 4 + ["style"] * 3

    # the estimated factor returns follow the true ones, group by group
    est, true = model.factor_returns_, truth["factor_returns"]
    corr = {group: np.mean([est[name].corr(true[name]) for name in names]) for group, names in model.factor_groups_.items()}
    assert corr["market"] > 0.97 and corr["industry"] > 0.80 and corr["country"] > 0.70 and corr["style"] > 0.85

    # both constraints hold every day: cap-weighted industry and country factor returns sum to zero
    _, caps = world_wide
    for names, labels in ((industries, truth["industry"]), (countries, truth["country"])):
        share = _cap_share(caps, labels, names).shift(1)
        assert float((share * est[names]).sum(axis=1).abs().max()) < 1e-12

    exposures = model.exposures(model.dates_[-1])
    assert (exposures["market"] == 1.0).all()
    assert (exposures[industries].sum(axis=1) == 1.0).all() and (exposures[countries].sum(axis=1) == 1.0).all()
    assert exposures[countries].idxmax(axis=1).equals(truth["country"].reindex(exposures.index))


def test_pure_factor_portfolios_with_countries(world, world_model, world_wide):
    model = world_model
    _, caps = world_wide
    date = model.dates_[-1]
    P = model.pure_factor_portfolios(date)
    B = model.exposures(date, P.columns)
    PB = pd.DataFrame(P.to_numpy() @ B.to_numpy(), index=model.factors_, columns=model.factors_)
    industries, countries = model.factor_groups_["industry"], model.factor_groups_["country"]
    truth = world[1]
    ind_share = _cap_share(caps, truth["industry"], industries).loc[date]
    cty_share = _cap_share(caps, truth["country"], countries).loc[date]

    # the market portfolio is fully invested, holds industries and countries in the proportions of the market, no style
    np.testing.assert_allclose(P.loc["market"].sum(), 1.0, atol=1e-10)
    np.testing.assert_allclose(PB.loc["market", industries], ind_share, atol=1e-10)
    np.testing.assert_allclose(PB.loc["market", countries], cty_share, atol=1e-10)
    np.testing.assert_allclose(PB.loc["market", STYLES], 0.0, atol=1e-10)
    # a country portfolio is long its country and short the market: no net weight, no industry, no style
    for name in countries:
        np.testing.assert_allclose(P.loc[name].sum(), 0.0, atol=1e-10)
        np.testing.assert_allclose(PB.loc[name, industries], 0.0, atol=1e-10)
        np.testing.assert_allclose(PB.loc[name, STYLES], 0.0, atol=1e-10)
        expected = -cty_share
        expected[name] += 1.0
        np.testing.assert_allclose(PB.loc[name, countries], expected, atol=1e-10)
    # and an industry portfolio holds no country
    for name in industries:
        np.testing.assert_allclose(PB.loc[name, countries], 0.0, atol=1e-10)
    # style portfolios: unit exposure to their style and nothing else
    np.testing.assert_allclose(PB.loc[STYLES, STYLES], np.eye(3), atol=1e-10)
    np.testing.assert_allclose(PB.loc[STYLES, ["market"] + industries + countries], 0.0, atol=1e-10)


def test_country_risk_needs_country_factors(world, world_model, world_wide):
    panel, _ = world
    wide, caps = world_wide
    without = FactorRiskModel(STYLES, industry_col="industry", weight_col="mkt_cap").fit(panel)
    portfolios = {f"rel:{name}": w for name, w in _relative(panel, "country", caps).items()}
    kw = dict(start=world_model.first_date(), caps=caps, portfolios=portfolios, n_random=30)
    with_countries, industries_only = evaluate_risk_model(world_model, wide, **kw), evaluate_risk_model(without, wide, **kw)
    rel = list(portfolios)
    # a country against the market: calibrated with country factors, under-predicted without
    assert 0.90 < with_countries.loc[rel, "bias"].mean() < 1.10
    assert with_countries.loc[rel, "bias"].between(0.82, 1.20).all()
    assert industries_only.loc[rel, "bias"].mean() > 1.15
    assert with_countries.loc[rel, "qlike"].mean() < industries_only.loc[rel, "qlike"].mean()
    for test in ("cap_weight", "random_long_short", "min_variance", "eigenfactors_low"):
        assert 0.85 < with_countries.loc[test, "bias"] < 1.15, test

    # the risk of a country bet is reported under its own heading
    weights = portfolios[rel[0]].iloc[-1]
    split = world_model.decompose(weights[weights != 0.0], world_model.dates_[-1])["group_contribution"]
    assert list(split.index) == ["market", "industry", "country", "style", "specific"]
    np.testing.assert_allclose(split.sum(), 1.0, atol=1e-10)
    assert abs(split["market"]) < 1e-6                                 # long the country, short the market
    assert split["country"] > 0.25 and split["country"] > split[["industry", "style"]].max()


def test_without_a_market_factor_only_the_countries_are_constrained(world, world_model):
    panel, _ = world
    model = FactorRiskModel(STYLES, industry_col="industry", country_col="country", weight_col="mkt_cap", market_factor=False).fit(panel)
    assert model.factors_ == world_model.factors_[1:]
    # the same space of exposures, written differently: the specific returns are the same
    np.testing.assert_allclose(model.specific_returns_.to_numpy(), world_model.specific_returns_.to_numpy(), atol=1e-12, equal_nan=True)
    # an industry factor now carries the market: its return is the old market return plus the old industry return
    both = world_model.factor_returns_
    np.testing.assert_allclose(model.factor_returns_["IND01"], both["market"] + both["IND01"], atol=1e-12)
    np.testing.assert_allclose(model.factor_returns_["CTY02"], both["CTY02"], atol=1e-12)


def test_a_single_country_changes_nothing(world):
    panel = world[0].assign(home="XX")
    kw = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap", min_assets=30, min_history=60)
    plain = FactorRiskModel(**kw).fit(panel)
    with_home = FactorRiskModel(country_col="home", **kw).fit(panel)
    assert (with_home.factor_returns_["XX"].dropna() == 0.0).all()
    date = plain.dates_[-1]
    assert float(with_home.factor_covariance(date).loc["XX", "XX"]) == 0.0
    np.testing.assert_allclose(with_home.covariance(date).to_numpy(), plain.covariance(date).to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(with_home.specific_returns_.to_numpy(), plain.specific_returns_.to_numpy(), atol=1e-12, equal_nan=True)


def test_country_arguments_and_missing_labels(world):
    panel = world[0]
    with pytest.raises(ValueError, match="same column"):
        FactorRiskModel(STYLES, industry_col="industry", country_col="industry")
    with pytest.raises(ValueError, match="missing column"):
        FactorRiskModel(STYLES, industry_col="industry", country_col="nation").fit(panel)
    clash = panel.assign(nation=panel["country"].map({"CTY00": "IND00"}).fillna(panel["country"]))
    with pytest.raises(ValueError, match="Factor names collide.*IND00"):
        FactorRiskModel(STYLES, industry_col="industry", country_col="nation").fit(clash)
    assert FactorRiskModel(country_col="country", market_factor=False).fit(panel).factors_ == [f"CTY{c:02d}" for c in range(4)]

    # a stock without a country is left out, like a stock without an industry
    asset = panel.index.get_level_values(1)[0]
    holes = panel.copy()
    holes.loc[holes.index.get_level_values(1) == asset, "country"] = None
    model = FactorRiskModel(STYLES, industry_col="industry", country_col="country", weight_col="mkt_cap").fit(holes)
    assert asset not in model.exposures(model.dates_[-1]).index
    assert model.specific_returns_[asset].isna().all()


def test_two_groups_that_coincide_do_not_break_the_model():
    # every stock of one country is in one industry, and the other way round: the two factors cannot be told apart
    panel, _ = simulate_factor_panel(n_dates=200, n_assets=150, n_industries=3, n_styles=2, n_countries=3, seed=SEED)
    panel = panel.copy()
    twin = (panel["industry"] == "IND00").to_numpy()
    panel["country"] = np.where(twin, "TWIN", np.where(panel["country"] == "CTY00", "CTY01", panel["country"]))
    model = FactorRiskModel(["style0", "style1"], industry_col="industry", country_col="country", weight_col="mkt_cap").fit(panel)
    date = model.dates_[-1]
    cov = model.covariance(date)
    assert np.isfinite(cov.to_numpy()).all() and np.linalg.eigvalsh(cov.to_numpy())[0] > 0.0
    # the split between the twins is arbitrary, their sum is not: it is the industry factor of the model without countries
    merged = FactorRiskModel(["style0", "style1"], industry_col="industry", country_col="country", weight_col="mkt_cap").fit(
        panel.assign(country=np.where(twin, "CTY01", panel["country"]))
    )
    assert np.isfinite(model.factor_returns_[["IND00", "TWIN"]].iloc[1:].to_numpy()).all()
    card = evaluate_risk_model(model, panel["ret"].unstack(), start=model.first_date(), caps=panel["mkt_cap"].unstack(), n_random=20)
    assert 0.85 < card.loc["cap_weight", "bias"] < 1.15 and 0.85 < card.loc["random_long_short", "bias"] < 1.15
    assert np.isfinite(merged.covariance(date).to_numpy()).all()


# ----------------------------------------------------------------------- model with folded industries
@pytest.fixture(scope="module")
def fine_market():
    panel, truth = simulate_factor_panel(n_dates=500, n_assets=360, n_industries=6, n_styles=3, n_subindustries=24, seed=SEED)
    folded, table = fold_thin_groups(panel, "subindustry", parent_col="industry", min_names=10, return_table=True)
    return panel.assign(folded=folded), truth, table


def test_folding_keeps_the_large_industries_and_pools_the_rest(fine_market):
    panel, truth, table = fine_market
    sizes = truth["subindustry"].value_counts()
    first = table[table["review_date"] == table["review_date"].min()].set_index("label")
    assert first["n_names"].to_dict() == sizes.to_dict()
    for label, n in sizes.items():
        if n >= 10:
            assert first.loc[label, "folded"] == label
        else:
            parent = truth["subindustry_parent"][label]
            assert first.loc[label, "folded"] != label
            assert first.loc[label, "folded"] == f"{parent}: other" or truth["subindustry_parent"][first.loc[label, "folded"]] == parent
    # no factor is left with a handful of stocks, and far fewer factors than fine industries
    after = panel.xs(panel.index.get_level_values(0)[0], level=0)["folded"].value_counts()
    assert after.min() >= 10 and len(after) < len(sizes) and after.sum() == sizes.sum()
    assert (sizes < 10).sum() >= 5                                   # the simulated market does have thin industries


def test_finer_industries_explain_risk_inside_sectors(fine_market):
    panel, truth, _ = fine_market
    wide, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    kw = dict(style_factors=STYLES, weight_col="mkt_cap")
    sector = FactorRiskModel(industry_col="industry", **kw).fit(panel)
    folded = FactorRiskModel(industry_col="folded", **kw).fit(panel)
    assert len(folded.factors_) < 1 + 24 + 3 and len(folded.factors_) > len(sector.factors_)

    sizes = truth["subindustry"].value_counts()
    inside = _relative(panel, "subindustry", caps, parent_col="industry")
    large = {f"in:{name}": w for name, w in inside.items() if sizes[name] >= 10 and sizes[name] < sizes[truth["subindustry"][truth["industry"] == truth["subindustry_parent"][name]].unique()].sum()}
    assert len(large) >= 6
    start = max(sector.first_date(), folded.first_date())
    cards = {
        name: evaluate_risk_model(model, wide, start=start, caps=caps, portfolios=large, n_random=30)
        for name, model in (("sector", sector), ("folded", folded))
    }
    rel = list(large)
    # a large fine industry against its sector: the sector model does not see that risk, the folded model does
    assert cards["sector"].loc[rel, "bias"].mean() > 1.07
    assert 0.90 < cards["folded"].loc[rel, "bias"].mean() < 1.07
    assert cards["folded"].loc[rel, "qlike"].mean() < cards["sector"].loc[rel, "qlike"].mean()
    for test in ("cap_weight", "random_long_short", "min_variance"):
        assert 0.85 < cards["folded"].loc[test, "bias"] < 1.15, test

    # the factor of a kept fine industry is the sum of the true sector factor and of its own
    est, true = folded.factor_returns_, truth["factor_returns"]
    kept = [name for name in folded.factor_groups_["industry"] if name in sizes.index and sizes[name] >= 30]
    assert kept
    for name in kept:
        assert est[name].corr(true[name] + true[truth["subindustry_parent"][name]]) > 0.6


# ------------------------------------------------------------------ factors that leave and come back
def test_a_factor_that_was_away_for_long_is_phased_in_again():
    panel, _ = simulate_factor_panel(n_dates=420, n_assets=160, n_industries=4, n_styles=2, seed=SEED)
    dates = panel.index.get_level_values(0)
    days = dates.unique()
    away = (dates >= days[150]) & (dates < days[300])                  # 150 bars: longer than min_history
    relabelled = panel.copy()
    relabelled.loc[away & (panel["industry"] == "IND03").to_numpy(), "industry"] = "IND02"
    kw = dict(style_factors=["style0", "style1"], industry_col="industry", weight_col="mkt_cap", min_history=60)
    model = FactorRiskModel(**kw).fit(relabelled)
    variance = pd.Series({d: model.factor_covariance(d).loc["IND03", "IND03"] for d in days[70:]})
    peers = pd.DataFrame({d: np.diag(model.factor_covariance(d))[1:4] for d in days[70:]}, index=["IND00", "IND01", "IND02"]).T

    assert variance[days[149]] > 0.0                                   # its last day
    assert variance[days[150 + 55]] > 0.0                              # away, not yet forgotten
    assert variance[days[150 + 70]] == 0.0 and variance[days[299]] == 0.0
    corr_gone = model.factor_covariance(days[250]).loc["IND03"]
    assert (corr_gone == 0.0).all()
    # The day the stocks carry the label again, before its first new return: the typical variance of the other
    # industries. Exactly so before the covariance is scaled to the market factor's own forecast, which then moves
    # the other industries by what they share with the market factor, and this one, which shares nothing yet, not.
    unscaled = FactorRiskModel(**kw, market_vol=None).fit(relabelled).factor_covariance(days[300])
    np.testing.assert_allclose(unscaled.loc["IND03", "IND03"], np.median(np.diag(unscaled)[1:4]), rtol=1e-10)
    assert variance[days[300]] == unscaled.loc["IND03", "IND03"]
    np.testing.assert_allclose(variance[days[300]], peers.loc[days[300]].median(), rtol=0.02)
    assert (model.factor_covariance(days[300]).loc["IND03"].drop("IND03") == 0.0).all()
    # then its own estimate takes over, and the forecasts of the stocks stay sensible throughout
    assert variance[days[419]] > 0.0
    cov = model.covariance(days[300]).to_numpy()
    assert np.isfinite(cov).all() and np.linalg.eigvalsh(cov)[0] > 0.0

    # a short absence is not a new start
    short = panel.copy()
    gap = (dates >= days[150]) & (dates < days[180])
    short.loc[gap & (panel["industry"] == "IND03").to_numpy(), "industry"] = "IND02"
    brief = FactorRiskModel(**kw).fit(short)
    assert all(brief.factor_covariance(d).loc["IND03", "IND03"] > 0.0 for d in days[150:185])
