"""Tests of the scores with a known information coefficient and of the comparison of portfolio rules on them."""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.research import PlantedSignals, skill_kept


def _returns(n_dates=1500, n_assets=200, seed=0, spread=0.0):
    rng = np.random.default_rng(seed)
    vol = 0.02 * np.exp(spread * rng.standard_normal(n_assets))
    return pd.DataFrame(rng.standard_normal((n_dates, n_assets)) * vol, pd.bdate_range("2015-01-01", periods=n_dates), [f"A{i}" for i in range(n_assets)])


@pytest.mark.parametrize("half_life, horizon", [(21, 21), (63, 21), (63, 5)])
def test_scores_have_the_information_coefficient_and_the_memory_asked_for(half_life, horizon):
    returns = _returns()
    bench = PlantedSignals(returns, half_life=half_life, horizon=horizon)
    values = [bench.realised_ic(bench.scores(0.08, draw), rank=False) for draw in range(6)]
    assert np.mean(values) == pytest.approx(0.08, abs=0.012)
    s = bench.scores(0.08).iloc[130:]
    assert s.mean(axis=1).abs().max() < 1e-12 and s.std(axis=1, ddof=0).to_numpy() == pytest.approx(np.ones(len(s)))
    lagged = np.mean([s.iloc[t].corr(s.iloc[t + half_life]) for t in range(0, len(s) - half_life, 7)])
    assert lagged == pytest.approx(0.5, abs=0.06)


def test_older_scores_add_nothing_to_todays():
    """A score forecasts later returns through its own persistence only; otherwise a rule with memory would look better than it is."""
    returns = _returns(n_dates=2500, n_assets=300)
    bench = PlantedSignals(returns, half_life=21, horizon=21)
    s = bench.scores(0.2).to_numpy()
    now, old, ahead = [], [], []
    for t in range(150, 2450, 3):
        now.append(s[t]), old.append(s[t - 10]), ahead.append(returns.to_numpy()[t + 1:t + 6].sum(0))
    x = np.column_stack([np.concatenate(now), np.concatenate(old)])
    y = np.concatenate(ahead)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    assert beta[0] > 0 and abs(beta[1]) < 0.1 * beta[0]


def test_skill_for_the_next_bar_is_the_same_until_the_last_date():
    """Near the end of the panel less of the future is left; without a correction the next bar would get all of the skill."""
    returns = _returns(n_dates=300, n_assets=4000)
    bench = PlantedSignals(returns, half_life=21, horizon=21, window=60)
    r = returns.to_numpy()

    def next_bar(dates):
        return np.mean([np.corrcoef(bench.scores(0.2, d).to_numpy()[t], r[t + 1])[0, 1] for d in range(2) for t in dates])

    middle, end = next_bar(range(150, 200)), next_bar(range(290, 299))
    assert middle == pytest.approx(bench.loading(0.2) * np.sqrt(1 - 0.5 ** (2 / 21)), abs=0.006)
    assert end == pytest.approx(middle, abs=0.012)
    assert np.corrcoef(bench.scores(0.2).to_numpy()[-1], bench.scores(0.0).to_numpy()[-1])[0, 1] == pytest.approx(1.0)        # nothing left to know


def test_scores_know_the_volatility_of_their_date_only_and_not_its_return():
    returns = _returns(n_dates=700)
    kwargs = dict(half_life=21, horizon=21, window=60)
    bench = PlantedSignals(returns, **kwargs)
    later = returns.copy()
    later.iloc[401:] *= 3
    pd.testing.assert_frame_equal(PlantedSignals(later, **kwargs).volatility.iloc[:401], bench.volatility.iloc[:401])
    vol = bench.volatility
    today = returns.copy()
    today.iloc[400] = np.random.default_rng(5).standard_normal(200) * 0.02
    a, b = (PlantedSignals(x, volatility=vol, **kwargs).scores(0.1).iloc[400] for x in (returns, today))
    assert np.allclose(a, b)
    assert PlantedSignals(returns, volatility=2 * vol, **kwargs).volatility.equals(2 * vol)
    # what a stock returns after it has left the universe still counts, and a jump is cut
    universe = pd.DataFrame(True, returns.index, returns.columns)
    universe.iloc[401:, 0] = False
    left = returns.copy()
    left.iloc[401:420, 0] = 0.03
    assert PlantedSignals(left, universe=universe, volatility=vol, **kwargs)._future[400, 0] > 2
    for sign in (1, -1):
        jump = returns.copy()
        jump.iloc[405, 0] = sign * 5.0
        assert 2.0 < sign * PlantedSignals(jump, volatility=vol, **kwargs)._future[404, 0] < 5.0


@pytest.mark.parametrize("power", [0.0, 2.0])
def test_loading_by_date_by_hand(power):
    """From the bars left and the volatilities of that date and universe, not from later ones."""
    returns = _returns(n_dates=400, n_assets=120, spread=0.6)
    universe = pd.DataFrame(True, returns.index, returns.columns)
    universe.iloc[:, 60:] = False
    change = np.linspace(1, 3, 400)[:, None] ** np.linspace(-1, 1, 120)
    vol = pd.DataFrame(returns.std().to_numpy() * change, returns.index, returns.columns)
    bench = PlantedSignals(returns, 21, 21, universe=universe, volatility=vol, volatility_power=power)
    for t in (100, 390, 395, 398):
        x = vol.iloc[t, :60] ** (power - 1)
        assert bench._share[t] == pytest.approx(np.sqrt(1 - 0.5 ** (2 * (399 - t) / 21)) / (x.mean() / np.sqrt((x ** 2).mean())))


def test_order_of_dates_and_cells_missing_in_the_universe():
    returns = _returns(n_dates=300, n_assets=50)
    pd.testing.assert_frame_equal(PlantedSignals(returns.iloc[::-1], window=60).scores(0.05), PlantedSignals(returns, window=60).scores(0.05))
    universe = pd.DataFrame(True, returns.index, returns.columns[:30])
    s = PlantedSignals(returns, universe=universe, window=60).scores(0.05)
    assert s.iloc[:, 30:].isna().all().all() and s.iloc[100:, :30].notna().all().all()


def test_realised_ic_by_hand():
    returns = _returns(n_dates=400, n_assets=60)
    bench = PlantedSignals(returns, 21, 5, window=60)
    s = bench.scores(0.2)
    by_date = [s.iloc[t].corr(returns.iloc[t + 1:t + 6].sum()) for t in range(0, 395, 5) if s.iloc[t].notna().sum() > 2]
    assert bench.realised_ic(s, rank=False) == pytest.approx(np.mean(by_date))


def test_realised_ic_of_other_returns_and_of_values():
    returns = _returns(n_dates=700)
    bench = PlantedSignals(returns, half_life=21, horizon=21)
    s = bench.scores(0.1)
    assert bench.realised_ic(s, -returns) == pytest.approx(-bench.realised_ic(s))
    assert bench.realised_ic(s) != bench.realised_ic(s, rank=False)


def test_placebo_shares_the_noise_and_has_no_skill():
    bench = PlantedSignals(_returns(), half_life=63)
    skill, placebo = bench.scores(0.03, 4), bench.scores(0.0, 4)
    assert skill.iloc[500].corr(placebo.iloc[500]) > 0.95
    assert skill.iloc[500].corr(bench.scores(0.03, 5).iloc[500]) < 0.3
    pd.testing.assert_frame_equal(skill, bench.scores(0.03, 4))
    assert abs(np.mean([bench.realised_ic(bench.scores(0.0, d)) for d in range(6)])) < 0.012
    assert not bench.scores(0.0, 0).equals(PlantedSignals(_returns(), half_life=63, seed=1).scores(0.0, 0))


def test_noise_is_not_the_random_stream_of_simulated_returns():
    """default_rng([0, 0]) and default_rng(0) are the same stream."""
    returns = pd.DataFrame(np.random.default_rng(0).standard_normal((300, 80)))
    noise = PlantedSignals(returns, half_life=0.01, window=20)._noise(0)
    assert abs(np.corrcoef(noise.ravel(), returns.to_numpy().ravel())[0, 1]) < 0.03


def test_payoff_grows_with_volatility_as_asked():
    returns = _returns(n_dates=2000, spread=0.6)
    vol = returns.std()
    high, low = vol.index[vol > vol.median() * 1.3], vol.index[vol < vol.median() / 1.3]

    def slope(power, names):
        bench = PlantedSignals(returns, half_life=21, horizon=21, volatility_power=power)
        s = np.concatenate([bench.scores(0.25, d)[names].iloc[200:-1].to_numpy().ravel() for d in range(2)])
        y = np.tile(returns[names].iloc[201:].to_numpy().ravel(), 2)
        return float(s @ y / (s @ s))

    ratio = float(vol[high].mean() / vol[low].mean())
    assert slope(1.0, high) / slope(1.0, low) == pytest.approx(ratio, rel=0.35)
    assert slope(0.0, high) / slope(0.0, low) == pytest.approx(1.0, abs=0.35)


@pytest.mark.parametrize("power", [0.0, 2.0])
def test_information_coefficient_does_not_depend_on_how_the_payoff_grows(power):
    returns = _returns(n_dates=2500, n_assets=300, spread=0.6)
    scaled = returns / returns.std()

    def measured(p):
        bench = PlantedSignals(returns, half_life=21, horizon=21, volatility_power=p)
        return np.mean([bench.realised_ic(bench.scores(0.1, d), scaled, rank=False) for d in range(4)])

    assert measured(power) == pytest.approx(0.1, abs=0.012) and measured(1.0) == pytest.approx(0.1, abs=0.012)
    with pytest.raises(ValueError, match="volatilities differ too much"):
        PlantedSignals(_returns(n_dates=400, spread=2.0), half_life=21, volatility_power=3.0).scores(0.35)


def test_universe_missing_returns_and_loading():
    returns = _returns(n_dates=400, n_assets=30)
    returns.iloc[:200, 0] = np.nan
    universe = pd.DataFrame(True, returns.index, returns.columns)
    universe.iloc[300:, 1] = False
    s = PlantedSignals(returns, universe=universe, window=60).scores(0.05)
    assert s.iloc[:229, 0].isna().all() and s.iloc[240:, 0].notna().all() and s.iloc[300:, 1].isna().all() and s.iloc[100:300, 1].notna().all()
    assert s.iloc[:29].isna().all().all()
    bench = PlantedSignals(returns, half_life=63, horizon=21)
    assert bench.loading(0.0) == 0.0 and bench.loading(0.04) == pytest.approx(2 * bench.loading(0.02))
    with pytest.raises(ValueError, match="out of reach"):
        bench.scores(0.9)
    for bad in ({"half_life": 0}, {"horizon": 0}, {"horizon": 2.5}, {"clip": 0}):
        with pytest.raises(ValueError):
            PlantedSignals(returns, **bad)
    with pytest.raises(ValueError, match="shorter than the window"):
        PlantedSignals(returns.iloc[:20])


def test_skill_kept_separates_skill_from_what_a_rule_earns_anyway():
    returns = _returns(n_dates=900, n_assets=100) + 0.0004
    bench = PlantedSignals(returns, half_life=42)

    def run(scores):
        top = scores.rank(axis=1, ascending=False) <= 10
        gross = (returns.shift(-1) * top).sum(axis=1).iloc[130:-1] / 10
        everything = returns.shift(-1).mean(axis=1).iloc[130:-1]
        return {"ten best": gross, "all": everything, "ten best, dear": gross - 0.0002}

    table = skill_kept(run, bench, ics=(0.03, 0.06), draws=5, baseline="ten best")
    assert list(table.columns) == ["growth", "placebo", "kept", "draw_error", "history_error", "volatility", "draws", "ahead", "ahead_draw_error", "ahead_history_error"]
    assert (table.loc[("all", 0.03), ["kept", "draw_error", "history_error"]] == 0.0).all() and (table["draws"] == 5).all()
    best, dear = table.loc[("ten best", 0.06)], table.loc[("ten best, dear", 0.06)]
    assert best["kept"] == pytest.approx(dear["kept"]) and np.log1p(best["placebo"]) - np.log1p(dear["placebo"]) == pytest.approx(0.0002 * 252, abs=0.002)
    assert dear["ahead"] == pytest.approx(-0.0002 * 252) and dear["ahead_draw_error"] < 1e-9 and dear["ahead_history_error"] < 1e-9 and best["ahead"] == 0.0
    assert table.loc[("ten best", 0.03), "kept"] < best["kept"] and best["kept"] > 3 * best["draw_error"] > 0
    single = skill_kept(lambda s: run(s)["ten best"], bench, ics=0.06, draws=[0, 1, 2, 3, 4])
    assert single.loc[("rule", 0.06), "kept"] == pytest.approx(best["kept"]) and "ahead" not in single


def test_skill_kept_by_hand():
    returns = _returns(n_dates=500, n_assets=60)
    bench = PlantedSignals(returns, half_life=21, window=60)

    def run(scores):
        return {"six": (returns.shift(-1) * (scores.rank(axis=1) > 54)).sum(axis=1) / 6, "half": (returns.shift(-1) * (scores.rank(axis=1) > 30)).sum(axis=1) / 30}

    row = skill_kept(run, bench, 0.05, 4, ann_factor=52.0, baseline="half", lags=3).loc[("six", 0.05)]
    skilled, without = [run(bench.scores(0.05, d)) for d in range(4)], [run(bench.scores(0.0, d))["six"] for d in range(4)]
    gaps = [a["six"] - b for a, b in zip(skilled, without)]
    kept = np.array([g.mean() * 52 for g in gaps])
    assert row["kept"] == pytest.approx(kept.mean()) and row["draw_error"] == pytest.approx(kept.std(ddof=1) / 2)
    assert row["growth"] == pytest.approx(np.exp(np.mean([np.log1p(a["six"]).mean() * 52 for a in skilled])) - 1)
    assert row["placebo"] == pytest.approx(np.exp(np.mean([np.log1p(b).mean() * 52 for b in without])) - 1)
    assert row["volatility"] == pytest.approx(np.mean([a["six"].std() * 52 ** 0.5 for a in skilled]))
    u = (sum(gaps) / 4).to_numpy()
    u = u - u.mean()
    long_run = u @ u + 2 * sum((1 - k / 4) * (u[k:] @ u[:-k]) for k in (1, 2, 3))
    assert row["history_error"] == pytest.approx(52 * np.sqrt(long_run) / len(u) / np.sqrt(1 - 4 / len(u)))
    ahead = np.array([(a["six"] - a["half"]).mean() * 52 for a in skilled])
    assert row["ahead"] == pytest.approx(ahead.mean()) and row["ahead_draw_error"] == pytest.approx(ahead.std(ddof=1) / 2)
    assert abs(row["ahead_history_error"] / row["ahead_draw_error"] - 1) > 0.02
    default, half_life, none = (skill_kept(run, bench, 0.05, 2, lags=k).loc[("six", 0.05), "history_error"] for k in (None, 21, 0))
    assert default == half_life and abs(default / none - 1) > 1e-3


def test_growth_is_compound():
    dates = pd.bdate_range("2015-01-01", periods=2520)
    bench = PlantedSignals(_returns(n_dates=300, n_assets=20), window=60)
    daily = pd.Series(1.144 ** (1 / 252) - 1, dates)
    assert skill_kept(lambda s: daily, bench, draws=2)["growth"].iloc[0] == pytest.approx(0.144)


@pytest.mark.parametrize("bars, half_life, least", [(504, 63, 0.87), (504, 252, 0.8), (2520, 63, 0.91)])
def test_error_over_time_covers_the_truth_about_as_often_as_it_says(bars, half_life, least):
    class Bench:
        def __init__(self):
            self.half_life = half_life

        def scores(self, ic, draw):
            return ic, draw

    rng = np.random.default_rng(3)
    inside = []
    for _ in range(300):
        z = 0.006 * rng.standard_normal((2, bars)) + 0.0001
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            row = skill_kept(lambda a: pd.Series(z[a[1]] * bool(a[0])), Bench(), 0.02, 2).iloc[0]
        inside.append(abs(row["kept"] - 0.0001 * 252) < 2 * row["history_error"])
    assert np.mean(inside) > least


def test_skill_kept_refuses_runs_that_cannot_be_compared():
    returns = _returns(n_dates=300, n_assets=40)
    bench = PlantedSignals(returns, half_life=21, window=60)

    def run(scores):
        return (returns.shift(-1) * (scores.rank(axis=1) > 30)).sum(axis=1) / 10

    for kwargs in ({"draws": 1}, {"draws": [3, 3]}, {"ics": 0.0}, {"ics": (0.02, 0.02)}, {"ics": ()}, {"baseline": "rule 2"}, {"ann_factor": 0}, {"lags": -1}):
        with pytest.raises(ValueError):
            skill_kept(run, bench, **{"draws": 2, **kwargs})
    calls = []

    def forgetful(scores):
        calls.append(1)
        return {"a": run(scores), **({"b": run(scores)} if len(calls) != 3 else {})}

    with pytest.raises(ValueError, match="same rules"):
        skill_kept(forgetful, bench, draws=2)
    with pytest.raises(ValueError, match="same rules, each with returns"):
        skill_kept(lambda s: run(s) * np.nan, bench, draws=2)

    for first, second in ((60, 100), (100, 60)):       # with skill the first trade comes later than without, or earlier
        def late(scores):
            calls.append(1)
            return run(scores).iloc[second if len(calls) > 2 else first:]

        calls.clear()
        with pytest.warns(RuntimeWarning, match="only the 200 dates that all runs share"):
            table = skill_kept(late, bench, draws=2, lags=5)
        shared = [[run(bench.scores(ic, d)).iloc[100:] for d in range(2)] for ic in (0.0, 0.02)]
        assert table["kept"].iloc[0] == pytest.approx(np.mean([(b - a).mean() * 252 for a, b in zip(*shared)]))
        assert table["placebo"].iloc[0] == pytest.approx(np.exp(np.mean([np.log1p(a).mean() * 252 for a in shared[0]])) - 1)
    # two rules on different dates are compared on the same ones, also without a baseline
    with pytest.warns(RuntimeWarning, match="dates that all runs share"):
        table = skill_kept(lambda s: {"a": run(s), "b": run(s).iloc[150:]}, bench, draws=2, lags=5)
    assert table["growth"].iloc[0] == pytest.approx(table["growth"].iloc[1])
    with pytest.raises(ValueError, match="fewer than three dates"):
        skill_kept(lambda s: {"a": run(s).iloc[:100], "b": run(s).iloc[150:]}, bench, draws=2)
    with pytest.warns(RuntimeWarning, match="few for errors"):
        skill_kept(run, bench, draws=2, lags=60)
