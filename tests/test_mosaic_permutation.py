"""
The mosaic permutation test of a factor model's residuals (Spector, Barber, Hastie, Kahn & Candès 2024).

On panels whose answer is known: the residuals of a tile are those of a regression on its own assets, the
exposures are the ones known before the batch, the p-values are uniform when the specific returns are
independent (with fat tails and a volatility that drifts), and a factor the model lacks is found. When the
exposures move at every bar, tiles of two bars keep the test honest and long tiles refuse a model that is right.
"""

import numpy as np
import pandas as pd
import pytest

from factorlab.risk import (MOSAIC_STATISTICS, FactorRiskModel, mosaic_permutation_test, mosaic_residuals,
                            simulate_factor_panel)


def known_panel(seed, n_dates=121, n_assets=60, n_factors=4, hidden=0.0, share=0.5, hidden_until=None, batch=10):
    """
    Returns with exposures that change at the start of every batch, fat tails and a volatility that drifts.

    `hidden` adds a factor the exposures do not have, on the first `share` of the assets, with that many
    specific volatilities per unit, on every date or on the first `hidden_until` dates.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    exposures, L = {}, rng.normal(size=(n_assets, n_factors))
    L[:, 0] = 1.0
    for b in range((n_dates - 1) // batch + 1):
        if b:
            L = L + 0.2 * rng.normal(size=L.shape)
            L[:, 0] = 1.0
        exposures[dates[b * batch]] = pd.DataFrame(L.copy(), index=assets, columns=[f"f{j}" for j in range(n_factors)])
    vol = 0.01 * np.exp(0.5 * rng.normal(size=n_assets))
    load = np.zeros(n_assets)
    load[: int(round(share * n_assets))] = hidden
    R = np.zeros((n_dates, n_assets))
    for t in range(n_dates):
        b = max(t - 1, 0) // batch
        specific = rng.standard_t(4.0, size=n_assets) * vol * np.exp(0.4 * np.sin(b))
        specific = specific + load * rng.normal() * vol.mean() * (hidden_until is None or t < hidden_until)
        R[t] = exposures[dates[b * batch]].to_numpy() @ (rng.standard_t(5.0, size=n_factors) * 0.01) + specific
    return pd.DataFrame(R, index=dates, columns=assets), exposures


def moving_panel(seed, n_dates=201, n_assets=60, n_factors=4, step=0.03, past=21, hidden=0.0):
    """
    Returns with exposures that change at every bar, fat tails and a volatility that drifts.

    The first exposure is one, the next ones are random walks, and the last is built from the asset's own
    returns of the `past` bars before (their sum with the sign turned, standardized, like a reversal style),
    so that the exposures of a bar hold the specific returns of the bars before it. `hidden` adds a factor
    the exposures do not have, on half of the assets. The mapping returned has the exposures known at each close.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    names = [f"f{j}" for j in range(n_factors)]
    L = rng.normal(size=(n_assets, n_factors))
    L[:, 0] = 1.0
    vol = 0.01 * np.exp(0.5 * rng.normal(size=n_assets))
    load = hidden * vol.mean() * (np.arange(n_assets) < n_assets // 2)
    R, exposures = np.zeros((n_dates, n_assets)), {}
    for t in range(n_dates):
        if t:
            L = L + step * rng.normal(size=L.shape)
            L[:, 0] = 1.0
            if past:
                recent = -R[max(0, t - past):t].sum(axis=0)
                L[:, -1] = (recent - recent.mean()) / (recent.std() + 1e-12)
            specific = rng.standard_t(4.0, size=n_assets) * vol * np.exp(0.4 * np.sin(t / 20.0)) + load * rng.normal()
            R[t] = exposures[dates[t - 1]].to_numpy() @ (rng.standard_t(5.0, size=n_factors) * 0.01) + specific
        exposures[dates[t]] = pd.DataFrame(L.copy(), index=assets, columns=names)
    return pd.DataFrame(R, index=dates, columns=assets), exposures


# ---------------------------------------------------------------------------------------------------- residuals
def test_the_residuals_of_a_tile_are_those_of_a_regression_on_its_own_assets():
    returns, exposures = known_panel(0)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=1)
    tiles, groups, batch_of = residuals.attrs["tiles"], residuals.attrs["groups"], residuals.attrs["batch"]

    assert residuals.shape == (120, 60) and residuals.index[0] == returns.index[1]
    assert len(tiles) == 12 * 3 and set(tiles["n_assets"]) == {20} and set(tiles["rank"]) == {4}
    assert residuals.attrs["bars"] == 10 and list(batch_of.value_counts().sort_index()) == [10] * 12
    for _, tile in tiles.iterrows():
        members = groups.columns[groups.loc[tile["batch"]] == tile["group"]]
        L = exposures[tile["known"]].loc[members].to_numpy()
        block = returns.loc[tile["first"]:tile["last"], members].to_numpy()
        expected = block - (np.linalg.lstsq(L, block.T, rcond=None)[0].T @ L.T)
        got = residuals.loc[tile["first"]:tile["last"], members].to_numpy()
        np.testing.assert_allclose(got, expected, atol=1e-12)
        np.testing.assert_allclose(got @ L, 0.0, atol=1e-12)                     # nothing of the factors is left
        assert tile["known"] == returns.index[returns.index.get_loc(tile["first"]) - 1]


def test_the_exposures_are_the_ones_known_at_the_close_before_the_batch():
    returns, exposures = known_panel(1)
    asked = []

    def source(date):
        asked.append(date)
        return exposures[date]

    first = mosaic_residuals(returns, source, batch=10, n_groups=3, seed=2)
    assert asked == [returns.index[b * 10] for b in range(12)]

    # Exposures published on the first day of a batch, or returns after a batch, change nothing in it.
    later = {date + pd.Timedelta(days=1): frame * 3.0 for date, frame in exposures.items()}
    both = {**exposures, **{date: frame for date, frame in later.items() if date > returns.index[20]}}
    second = mosaic_residuals(returns, both, batch=10, n_groups=3, seed=2)
    pd.testing.assert_frame_equal(first.iloc[:20], second.iloc[:20])
    changed = returns.copy()
    changed.iloc[61:] += 0.01
    third = mosaic_residuals(changed, exposures, batch=10, n_groups=3, seed=2)
    pd.testing.assert_frame_equal(first.iloc[:60], third.iloc[:60])


def test_exposures_that_move_at_every_bar_are_held_through_the_tile():
    returns, exposures = moving_panel(0)
    residuals = mosaic_residuals(returns, exposures, batch=2, n_groups=3, seed=1)
    tiles, groups = residuals.attrs["tiles"], residuals.attrs["groups"]
    assert residuals.shape == (200, 60) and len(tiles) == 100 * 3 and set(tiles["rank"]) == {4}
    for _, tile in tiles.iloc[3:33].iterrows():
        members = groups.columns[groups.loc[tile["batch"]] == tile["group"]]
        got = residuals.loc[tile["first"]:tile["last"], members].to_numpy()
        # nothing is left of the exposures known before the tile; those of its first close were not asked for
        np.testing.assert_allclose(got @ exposures[tile["known"]].loc[members].to_numpy(), 0.0, atol=1e-12)
        assert np.abs(got @ exposures[tile["first"]].loc[members].to_numpy()).max() > 1e-6


def test_an_asset_without_a_return_exposures_or_membership_sits_out_the_batch():
    returns, exposures = known_panel(2)
    returns.iloc[15, 3] = np.nan                                            # second batch: dates 11 to 20
    exposures = dict(exposures)
    exposures[returns.index[20]] = exposures[returns.index[20]].drop(index="A007")
    universe = pd.DataFrame(True, index=returns.index, columns=returns.columns)
    universe.loc[returns.index[30], "A011"] = False
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, universe=universe, seed=0)
    groups = residuals.attrs["groups"]

    assert residuals.iloc[10:20, 3].isna().all() and groups.iloc[1, 3] == -1
    assert residuals.iloc[20:30]["A007"].isna().all() and groups.loc[2, "A007"] == -1
    assert residuals.iloc[30:40]["A011"].isna().all() and groups.loc[3, "A011"] == -1
    assert int(residuals.isna().sum().sum()) == 30
    assert residuals.attrs["tiles"].groupby("batch")["n_assets"].sum().tolist() == [60, 59, 59, 59] + [60] * 8
    # The asset is back in the next batch, and the test runs on the frame with its gaps.
    assert residuals.iloc[20:30, 3].notna().all()
    table = mosaic_permutation_test(residuals, n_permutations=19)
    assert table["n_assets"].iloc[0] == 60 and 0.0 < table["p_value"].iloc[0] <= 1.0


def test_weights_give_the_weighted_regression_of_each_tile():
    returns, exposures = known_panel(3)
    rng = np.random.default_rng(0)
    weights = pd.DataFrame(np.exp(rng.normal(size=returns.shape)), index=returns.index, columns=returns.columns)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=2, weights=weights, seed=0)
    groups = residuals.attrs["groups"]
    for _, tile in residuals.attrs["tiles"].iloc[:6].iterrows():
        members = groups.columns[groups.loc[tile["batch"]] == tile["group"]]
        L = exposures[tile["known"]].loc[members].to_numpy()
        w = weights.loc[tile["known"], members].to_numpy()
        got = residuals.loc[tile["first"]:tile["last"], members].to_numpy()
        np.testing.assert_allclose((got * w) @ L, 0.0, atol=1e-12)
    plain = mosaic_residuals(returns, exposures, batch=10, n_groups=2, seed=0)
    assert not np.allclose(plain.to_numpy(), residuals.to_numpy())


def test_the_split_into_groups_follows_the_seed_and_the_default_number_of_groups():
    returns, exposures = known_panel(4, n_assets=90)
    one = mosaic_residuals(returns, exposures, seed=5)
    assert int(one.attrs["groups"].max().max()) + 1 == 90 // (5 * 4)          # five assets per factor in a group
    pd.testing.assert_frame_equal(one, mosaic_residuals(returns, exposures, seed=5))
    other = mosaic_residuals(returns, exposures, seed=6)
    assert not one.attrs["groups"].equals(other.attrs["groups"])
    constant = mosaic_residuals(returns, exposures[returns.index[0]], batch=5, n_groups=2, start=returns.index[11],
                                end=returns.index[57])
    assert constant.index[0] == returns.index[11] and len(constant) == 45 and constant.attrs["bars"] == 5


# --------------------------------------------------------------------------------------------------------- test
@pytest.mark.parametrize("statistic", ["mean_max_corr", "top_eigenvalue"])
def test_p_values_are_uniform_when_the_specific_returns_are_independent(statistic):
    p_values = []
    for seed in range(40):
        returns, exposures = known_panel(seed)
        residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=seed)
        p_values.append(mosaic_permutation_test(residuals, statistic, n_permutations=99, seed=seed)["p_value"].iloc[0])
    p_values = np.array(p_values)
    # 40 uniform draws: the mean is within 0.14 of a half and at most 9 fall below 0.1 with probability 0.997.
    assert 0.36 < p_values.mean() < 0.64
    assert (p_values <= 0.10).sum() <= 9
    assert p_values.min() >= 0.01 and len(np.unique(p_values)) > 20


@pytest.mark.parametrize("statistic", ["mean_max_corr", "top_eigenvalue"])
def test_exposures_that_move_at_every_bar_want_tiles_of_two_bars(statistic):
    # The model is right, and its exposures move every bar: two of them as random walks, and one with the
    # asset's own returns of the 21 bars before. The test holds the exposures through a tile.
    short, long = [], []
    for seed in range(40):
        returns, exposures = moving_panel(seed)
        for batch, p_values in ((2, short), (10, long)):
            residuals = mosaic_residuals(returns, exposures, batch=batch, n_groups=3, seed=seed)
            p_values.append(mosaic_permutation_test(residuals, statistic, n_permutations=99, seed=seed)["p_value"].iloc[0])
    short, long = np.array(short), np.array(long)
    # tiles of two bars: exposures one bar old on every second bar, and p-values that stay close to uniform
    assert 0.36 < short.mean() < 0.64                           # 0.53 and 0.46
    assert (short <= 0.05).sum() <= 6                           # 1 and 3, where 2 are expected
    # tiles of ten bars: what the exposures moved by is read as a missing factor, and the right model is refused
    assert (long <= 0.05).sum() >= 12                           # 19 and 27
    assert long.mean() < 0.25                                   # 0.13 and 0.12


def test_a_factor_is_found_with_tiles_of_two_bars():
    for seed in range(6):
        returns, exposures = moving_panel(seed, hidden=1.0)
        residuals = mosaic_residuals(returns, exposures, batch=2, n_groups=3, seed=seed)
        table = mosaic_permutation_test(residuals, "top_eigenvalue", n_permutations=99, seed=seed)
        # 12 seeds: p of 0.01 in each, excess 0.25 to 0.45
        assert table["p_value"].iloc[0] == pytest.approx(0.01) and table["excess"].iloc[0] > 0.15


@pytest.mark.parametrize("statistic", ["mean_max_corr", "top_eigenvalue"])
def test_a_factor_the_model_lacks_is_found(statistic):
    for seed in range(6):
        returns, exposures = known_panel(seed, hidden=1.0)
        residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=seed)
        table = mosaic_permutation_test(residuals, statistic, n_permutations=99, seed=seed)
        assert table["p_value"].iloc[0] <= 0.03 and table["excess"].iloc[0] > 0.04
        assert table["statistic"].iloc[0] > table["null_q95"].iloc[0] > table["null_mean"].iloc[0]
        assert table["z_score"].iloc[0] > 1.8


def test_the_quantile_statistic_finds_a_few_assets_that_move_together():
    assert MOSAIC_STATISTICS == ("mean_max_corr", "max_corr_quantile", "top_eigenvalue")
    for seed in range(6):
        returns, exposures = known_panel(seed, hidden=2.0, share=0.2)                   # twelve assets of sixty
        residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=seed)
        few = mosaic_permutation_test(residuals, "max_corr_quantile", n_permutations=99, quantile=0.9, seed=seed)
        mean = mosaic_permutation_test(residuals, "mean_max_corr", n_permutations=99, seed=seed)
        assert few["p_value"].iloc[0] == pytest.approx(0.01) and few["excess"].iloc[0] > 0.2
        assert few["excess"].iloc[0] > mean["excess"].iloc[0] > 0.1            # the mean dilutes what few assets show


def test_a_style_left_out_of_the_risk_model_is_found_and_the_complete_model_passes():
    # The styles of the simulated market move every day, so the tiles are two bars long. Over 24 seeds the
    # complete model is refused at 5% twice by the correlations and once by the eigenvalue, as a valid test
    # does; the three seeds here are not among them.
    for seed in (0, 1, 2):
        panel, _ = simulate_factor_panel(n_dates=400, n_assets=150, n_industries=4, n_styles=3, seed=seed, t_dof=5.0)
        returns = panel["ret"].unstack()
        styles = ["style0", "style1", "style2"]
        settings = dict(industry_col="industry", weight_col="mkt_cap", return_col="ret")
        outcome = {}
        for name, used in (("complete", styles), ("one style less", styles[:-1])):
            model = FactorRiskModel(style_factors=used, **settings).fit(panel)
            residuals = mosaic_residuals(returns, model, batch=2, start=returns.index[150], seed=seed)
            assert residuals.attrs["tiles"]["rank"].max() == 4 + len(used)              # market and industries share one
            for statistic in ("mean_max_corr", "top_eigenvalue"):
                outcome[name, statistic] = mosaic_permutation_test(residuals, statistic, n_permutations=199, seed=seed).iloc[0]
        assert outcome["complete", "mean_max_corr"]["p_value"] > 0.1               # 0.31, 0.40, 0.92
        assert outcome["complete", "top_eigenvalue"]["p_value"] > 0.1              # 0.54, 0.25, 0.29
        assert outcome["one style less", "top_eigenvalue"]["p_value"] == pytest.approx(1 / 200)
        # A style moves every stock a little: the eigenvalue sees it (excess 0.10 to 0.20), the largest
        # pairwise correlations hardly do (-0.01 to 0.04).
        assert outcome["one style less", "top_eigenvalue"]["excess"] > 0.05
        assert outcome["one style less", "top_eigenvalue"]["excess"] > 2 * outcome["one style less", "mean_max_corr"]["excess"]


def test_a_tile_is_shuffled_as_a_whole():
    returns, exposures = known_panel(5, hidden=1.0)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=0)
    found = mosaic_permutation_test(residuals, n_permutations=49)
    # With every asset in one group a shuffle moves all of them together, and no correlation changes.
    together = residuals.copy()
    together.attrs = dict(residuals.attrs, groups=residuals.attrs["groups"] * 0)
    same = mosaic_permutation_test(together, n_permutations=49)
    null = same.attrs["null"].to_numpy()
    np.testing.assert_allclose(null, same["statistic"].iloc[0], rtol=1e-12)
    assert same["p_value"].iloc[0] == 1.0 and found["p_value"].iloc[0] == pytest.approx(1 / 50)
    assert same["statistic"].iloc[0] == pytest.approx(found["statistic"].iloc[0])


def test_a_copy_that_equals_the_statistic_to_rounding_counts_as_reaching_it():
    # Rows in another order sum to the same number only up to rounding, on some platforms a hair below (the
    # check on Python 3.10 with numpy 2.2 read p = 0.42 for copies that cannot differ). The count has a margin.
    returns, exposures = known_panel(6)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=0)
    calls = []

    def a_hair_below(correlations):
        calls.append(1)
        return 0.3 if len(calls) == 1 else 0.3 * (1.0 - 4e-16 * (len(calls) % 3))

    assert mosaic_permutation_test(residuals, a_hair_below, n_permutations=19)["p_value"].iloc[0] == 1.0
    calls.clear()

    def clearly_below(correlations):
        calls.append(1)
        return 0.3 if len(calls) == 1 else 0.3 * (1.0 - 1e-6)

    assert mosaic_permutation_test(residuals, clearly_below, n_permutations=19)["p_value"].iloc[0] == pytest.approx(1 / 20)


def test_a_part_of_the_residuals_is_tested_on_its_own_tiles():
    # pandas keeps attrs on a slice: read by position, the tiles of the first assets would be shuffled in place of those
    # of the assets that were kept, and a model that is right would be refused (24 times in 40 at the 5% level).
    p_values = []
    for seed in range(40):
        returns, exposures = known_panel(seed)
        residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=seed)
        part = residuals[residuals.columns[30:]]
        table = mosaic_permutation_test(part, n_permutations=99, seed=seed)
        p_values.append(table["p_value"].iloc[0])
        if seed < 3:
            sliced = pd.DataFrame(part.to_numpy(), index=part.index, columns=part.columns)
            sliced.attrs = dict(residuals.attrs, groups=residuals.attrs["groups"][part.columns])
            pd.testing.assert_frame_equal(table, mosaic_permutation_test(sliced, n_permutations=99, seed=seed))
    p_values = np.array(p_values)
    assert 0.36 < p_values.mean() < 0.64 and (p_values <= 0.05).sum() <= 6                    # 0.48 and 3 of 40

    # The order of the assets does not matter to which tile each is in.
    backwards = mosaic_permutation_test(residuals[residuals.columns[::-1]], n_permutations=99, seed=1)
    assert backwards["statistic"].iloc[0] == pytest.approx(mosaic_permutation_test(residuals, n_permutations=99, seed=1)["statistic"].iloc[0])
    assert backwards["p_value"].iloc[0] == mosaic_permutation_test(residuals, n_permutations=99, seed=1)["p_value"].iloc[0]


def test_a_stretch_of_the_dates_is_tested_on_its_own_batches():
    returns, exposures = known_panel(6)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=0)
    late = residuals.iloc[50:]
    built = pd.DataFrame(late.to_numpy(), index=late.index, columns=late.columns)
    built.attrs = {"bars": 10, "batch": residuals.attrs["batch"].iloc[50:] - 5,
                   "groups": residuals.attrs["groups"].iloc[5:].reset_index(drop=True)}
    expected = mosaic_permutation_test(built, n_permutations=49)
    pd.testing.assert_frame_equal(mosaic_permutation_test(late, n_permutations=49), expected)
    # a slice that begins or ends inside a batch leaves that batch out
    cut = mosaic_permutation_test(residuals.iloc[43:], n_permutations=49)
    pd.testing.assert_frame_equal(cut, expected)
    assert mosaic_permutation_test(residuals.iloc[:57], n_permutations=49)["n_dates"].iloc[0] == 50
    # a window counts from the first whole batch
    assert list(mosaic_permutation_test(residuals.iloc[43:], n_permutations=9, window=30).index) == [residuals.index[79], residuals.index[109]]

    with pytest.raises(ValueError, match="whole batches of 10 bars"):
        mosaic_permutation_test(residuals.drop(index=residuals.index[35]), n_permutations=9)
    with pytest.raises(ValueError, match="whole batches of 10 bars"):
        mosaic_permutation_test(residuals.iloc[::-1], n_permutations=9)
    with pytest.raises(ValueError, match="no whole batch"):
        mosaic_permutation_test(residuals.iloc[12:19], n_permutations=9)
    with pytest.raises(ValueError, match="dates that mosaic_residuals did not"):
        mosaic_permutation_test(residuals.set_axis(residuals.index + pd.Timedelta(hours=1)), n_permutations=9)
    with pytest.raises(ValueError, match="assets that mosaic_residuals did not"):
        mosaic_permutation_test(residuals.rename(columns={"A000": "B000"}), n_permutations=9)


def test_an_asset_the_exposures_fit_exactly_leaves_no_residual():
    # Three assets with an exposure of their own (a stock alone in its industry): what the regression leaves of them is
    # rounding, 1e-16 and different from machine to machine, and must not be scaled up to assets like the others.
    returns, exposures = known_panel(7)
    alone = {date: frame.assign(**{f"alone{i}": (frame.index == f"A00{i}").astype(float) for i in range(3)})
             for date, frame in exposures.items()}
    residuals = mosaic_residuals(returns, alone, batch=10, n_groups=2, seed=0)
    assert (residuals[["A000", "A001", "A002"]] == 0.0).all().all()
    assert (residuals.drop(columns=["A000", "A001", "A002"]).abs().max() > 1e-6).all()
    table = mosaic_permutation_test(residuals, "top_eigenvalue", n_permutations=49)
    assert table["n_assets"].iloc[0] == 57
    without = mosaic_permutation_test(residuals.drop(columns=["A000", "A001", "A002"]), "top_eigenvalue", n_permutations=49)
    pd.testing.assert_frame_equal(table, without)


def test_a_tile_without_an_exposure_keeps_its_returns():
    # numpy 2.2, the newest for Python 3.10, has no rank for a matrix without columns
    returns, _ = known_panel(8)
    nothing = mosaic_residuals(returns, pd.DataFrame(index=returns.columns), batch=10, n_groups=3)
    pd.testing.assert_frame_equal(nothing, returns.iloc[1:121], check_freq=False)
    assert set(nothing.attrs["tiles"]["rank"]) == {0}
    sparse = pd.DataFrame({"few": (np.arange(60) < 2).astype(float)}, index=returns.columns)       # two assets, five groups
    assert set(mosaic_residuals(returns, sparse, batch=10, n_groups=5).attrs["tiles"]["rank"]) == {0, 1}


def test_a_statistic_no_p_value_can_be_read_from_is_refused():
    returns, exposures = known_panel(9)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=0)

    def fisher(correlations):
        with np.errstate(divide="ignore"):
            return float(np.arctanh(np.clip(np.abs(correlations), 0.0, 1.0)).max())                # the diagonal is 1

    for broken in (fisher, lambda correlations: float("nan")):
        with pytest.raises(ValueError, match="not finite"):
            mosaic_permutation_test(residuals, broken, n_permutations=9)
    calls = []

    def fails_on_a_copy(correlations):
        calls.append(1)
        return float("nan") if len(calls) == 4 else 0.3

    with pytest.raises(ValueError, match="not finite"):
        mosaic_permutation_test(residuals, fails_on_a_copy, n_permutations=9)

    # a count that is zero in every copy has no excess, and a negative statistic has one with the right sign
    count = mosaic_permutation_test(residuals, lambda c: float((np.abs(c - np.diag(np.diag(c))) > 0.99).sum()), n_permutations=9)
    assert np.isnan(count["excess"].iloc[0]) and count["p_value"].iloc[0] == 1.0
    returns, exposures = known_panel(9, hidden=1.0)
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=0)
    fewer = mosaic_permutation_test(residuals, lambda c: -float(np.trace(c) ** 2 / (c ** 2).sum()), n_permutations=19)
    assert fewer["statistic"].iloc[0] < 0.0 < fewer["excess"].iloc[0] and fewer["p_value"].iloc[0] == pytest.approx(0.05)


def test_rolling_windows_and_a_statistic_of_ones_own():
    returns, exposures = known_panel(6, n_dates=241, hidden=1.0, hidden_until=121)        # the factor ends half way
    residuals = mosaic_residuals(returns, exposures, batch=10, n_groups=3, seed=0)
    table = mosaic_permutation_test(residuals, "top_eigenvalue", n_permutations=99, window=64, step=60)
    assert list(table.index) == [residuals.index[i] for i in (59, 119, 179, 239)]
    assert set(table["n_dates"]) == {60} and table.attrs["null"].shape == (4, 99)
    assert table.attrs["statistic"] == "top_eigenvalue"
    assert (table["p_value"].iloc[:2] <= 0.02).all() and (table["p_value"].iloc[2:] > 0.02).all()

    def largest(correlations):
        return float(np.abs(correlations - np.diag(np.diag(correlations))).max())

    own = mosaic_permutation_test(residuals, largest, n_permutations=29, window=120)
    assert len(own) == 2 and own.attrs["statistic"] == "largest"
    np.testing.assert_allclose(own["z_score"], np.maximum(0.0, __import__("scipy.stats").stats.norm.ppf(1 - own["p_value"])))
    again = mosaic_permutation_test(residuals, largest, n_permutations=29, window=120)
    pd.testing.assert_frame_equal(own, again)
    quantile = mosaic_permutation_test(residuals, "max_corr_quantile", n_permutations=29, quantile=0.5)
    mean = mosaic_permutation_test(residuals, "mean_max_corr", n_permutations=29)
    assert quantile["statistic"].iloc[0] != mean["statistic"].iloc[0]


def test_inputs_that_cannot_be_tested_are_refused():
    returns, exposures = known_panel(8)
    with pytest.raises(ValueError, match="at least 2 bars"):
        mosaic_residuals(returns, exposures, batch=1)
    with pytest.raises(ValueError, match="at least 2"):
        mosaic_residuals(returns, exposures, n_groups=1)
    with pytest.raises(ValueError, match="A group needs at least 6 assets"):
        mosaic_residuals(returns, exposures, n_groups=12)
    with pytest.raises(ValueError, match="Fewer than 10 dates"):
        mosaic_residuals(returns.iloc[:8], exposures)
    with pytest.raises(ValueError, match="No exposures on or before"):
        mosaic_residuals(returns, {returns.index[30]: exposures[returns.index[30]]})
    with pytest.raises(TypeError, match="exposures must be"):
        mosaic_residuals(returns, 3.0)
    # an asset listed twice would be in two tiles at once
    static = exposures[returns.index[0]]
    with pytest.raises(ValueError, match=r"list 2 asset\(s\) more than once: \['A000', 'A001'\]"):
        mosaic_residuals(returns, pd.concat([static, static.iloc[:2]]))
    # a universe that is empty on the day the exposures of a batch are read: said as such, not as a group too small
    nobody = pd.DataFrame(True, index=returns.index, columns=returns.columns)
    nobody.iloc[40] = False
    with pytest.raises(ValueError, match=f"no asset has exposures on {returns.index[40].date()}"):
        mosaic_residuals(returns, exposures, universe=nobody)

    residuals = mosaic_residuals(returns, exposures, n_groups=3)
    with pytest.raises(ValueError, match="with its attrs"):
        mosaic_permutation_test(pd.DataFrame(residuals.to_numpy(), index=residuals.index, columns=residuals.columns))
    with pytest.raises(ValueError, match="statistic must be one of"):
        mosaic_permutation_test(residuals, "largest")
    with pytest.raises(ValueError, match="n_permutations"):
        mosaic_permutation_test(residuals, n_permutations=0)
    with pytest.raises(ValueError, match="at least one batch"):
        mosaic_permutation_test(residuals, window=5)
    with pytest.raises(ValueError, match="longer than the residuals"):
        mosaic_permutation_test(residuals, window=500)
    with pytest.raises(ValueError, match="min_share"):
        mosaic_permutation_test(residuals, min_share=0.0)
