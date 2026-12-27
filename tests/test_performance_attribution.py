"""Performance attribution of positions: sums, errors with the right size, the nested split and the parts of skill."""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factorlab.analytics import attribute_performance, drifted_weights, factor_day, link_parts, split_day
from factorlab.analytics.performance_attribution import _nested_coefficients, _nested_stages, _possible
from factorlab.risk import FactorRiskModel, simulate_factor_panel


@pytest.fixture(scope="module")
def market():
    panel, truth = simulate_factor_panel(n_dates=420, n_assets=120, seed=3)
    model = FactorRiskModel(style_factors=["style0", "style1", "style2"], industry_col="industry", weight_col="mkt_cap", return_col="ret").fit(panel)
    returns = panel["ret"].unstack()
    caps = panel["mkt_cap"].unstack()
    rng = np.random.default_rng(0)
    w = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    w.iloc[:, rng.choice(120, 25, replace=False)] = np.abs(rng.normal(size=25)) + 0.2
    w = w.div(w.sum(axis=1), axis=0)
    return {
        "model": model,
        "truth": truth,
        "returns": returns,
        "benchmark": caps.div(caps.sum(axis=1), axis=0),
        "weights": w,
        "when": returns.index[250:-1],
    }


def _run(market, **kwargs):
    when = kwargs.pop("when", market["when"])
    weights = kwargs.pop("weights", market["weights"])
    return attribute_performance(weights.loc[when], market["model"], market["returns"], **kwargs)


def test_parts_add_up_to_the_return_of_the_positions(market):
    out = _run(market, benchmark=market["benchmark"].loc[market["when"]])
    active = (market["weights"] - market["benchmark"]).loc[market["when"]]
    earned = market["returns"].index[market["returns"].index.get_indexer(market["when"]) + 1]
    direct = (active.to_numpy() * market["returns"].loc[earned].to_numpy()).sum(axis=1)
    p = out.pnl
    assert (p.index == earned).all()
    np.testing.assert_allclose(p["total"], direct, atol=1e-14)
    np.testing.assert_allclose(p[["factor", "specific", "uncovered"]].sum(axis=1), direct, atol=1e-14)
    np.testing.assert_allclose(p["specific_held"] + p["specific_not_held"], p["specific"], atol=1e-14)
    np.testing.assert_allclose(out.factor_pnl.sum(axis=1), p["factor"], atol=1e-14)
    np.testing.assert_allclose(out.nested_pnl.sum(axis=1), p["factor"], atol=1e-14)
    np.testing.assert_allclose(out.assets["specific"].sum(), p["specific"].sum(), atol=1e-12)
    np.testing.assert_allclose(out.assets["factor"].sum(), p["factor"].sum(), atol=1e-12)
    # the predicted risk is that of the model's own decomposition
    day = market["when"][40]
    split = market["model"].decompose(market["weights"].loc[day], day, benchmark=market["benchmark"].loc[day])
    ann = np.sqrt(252.0)
    assert out.predicted_vol["factor"].iloc[40] * ann == pytest.approx(split["factor_vol"], rel=1e-10)
    assert out.predicted_vol["specific"].iloc[40] * ann == pytest.approx(split["specific_vol"], rel=1e-10)
    np.testing.assert_allclose(out.exposures.iloc[40], split["exposures"], atol=1e-12)


def test_skill_is_an_exact_sum(market):
    out = _run(market)
    s = out.skill
    np.testing.assert_allclose(s["ratio"], s["selection"] * s["breadth"] + s["sizing"], atol=1e-12)
    np.testing.assert_allclose(s["selection_long"] + s["selection_short"], s["selection"], atol=1e-14)
    np.testing.assert_allclose(s["ratio"] * s["risk"], out.pnl["specific"], atol=1e-14)
    table = out.skill_table()
    assert table.loc[["selection", "sizing", "timing"], "return"].sum() == pytest.approx(table.loc["specific", "return"], abs=1e-12)
    assert table.loc["specific", "return"] == pytest.approx(out.pnl["specific"].mean() * 252.0, abs=1e-12)
    assert 1.0 <= table.attrs["breadth"] <= table.attrs["positions"] == 25.0


def test_equal_risk_positions_have_no_sizing_and_full_breadth(market):
    model, when = market["model"], market["when"][:60]
    names = market["returns"].columns[:16]
    sides = np.where(np.arange(16) % 3 == 0, -1.0, 1.0)
    w = pd.DataFrame(0.0, index=when, columns=market["returns"].columns)
    for day in when:
        w.loc[day, names] = 0.001 * sides / np.sqrt(model.specific_variance(day, list(names)).to_numpy())
    s = _run(market, weights=w, when=when).skill
    np.testing.assert_allclose(s["breadth"], 4.0, atol=1e-12)
    np.testing.assert_allclose(s["sizing"], 0.0, atol=1e-12)
    assert (s["selection_short"] != 0.0).all()


def test_nested_split_is_the_conditional_expectation_and_leaves_an_uncorrelated_rest():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6, 6))
    F = A @ A.T
    b = rng.normal(size=6)
    first, second, third = np.array([2]), np.array([0, 4]), np.array([1, 3, 5])
    C = _nested_coefficients(b, F, [first, second, third])
    np.testing.assert_allclose(C.sum(axis=0), b, atol=1e-12)
    # stage one: exposure plus what the other factors' exposures add through the covariance (EQI, eq. 14.6)
    beta = F[:, 2] / F[2, 2]
    np.testing.assert_allclose(C[0], np.eye(6)[2] * (b @ beta), atol=1e-12)
    cov = C @ F @ C.T
    np.testing.assert_allclose(cov, np.diag(np.diag(cov)), atol=1e-9 * np.trace(cov))
    # with one group it is the whole factor return, whatever the covariance
    np.testing.assert_allclose(_nested_coefficients(b, F, [np.arange(6)])[0], b, atol=1e-12)


def test_nested_split_survives_dependent_and_dead_factors():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(5, 3))
    F = np.zeros((6, 6))
    F[:5, :5] = A @ A.T                                         # rank three, and factor 5 has no variance yet
    b = rng.normal(size=6)
    C = _nested_coefficients(b, F, [np.array([0]), np.array([1, 2, 3]), np.array([4, 5])])
    assert np.isfinite(C).all()
    np.testing.assert_allclose(C.sum(axis=0), b, atol=1e-10)
    cov = C @ F @ C.T
    assert abs(cov[0, 1]) < 1e-8 and abs(cov[0, 2]) < 1e-8 and abs(cov[1, 2]) < 1e-8


def test_a_market_bet_is_given_to_the_market():
    """A portfolio long a style that moves with the market: the plain split credits the style, the nested one the market."""
    F = np.array([[4.0, 3.0], [3.0, 4.0]])
    b = np.array([0.0, 1.0])
    C = _nested_coefficients(b, F, [np.array([0]), np.array([1])])
    np.testing.assert_allclose(C, [[0.75, 0.0], [-0.75, 1.0]], atol=1e-12)


def test_split_error_has_the_size_of_the_errors_of_the_split():
    """Against the true factor returns of simulated markets: the standardized error has unit variance."""
    z = []
    for seed in range(6):
        panel, truth = simulate_factor_panel(n_dates=330, n_assets=80, seed=100 + seed)
        model = FactorRiskModel(style_factors=["style0", "style1", "style2"], industry_col="industry", weight_col="mkt_cap").fit(panel)
        returns = panel["ret"].unstack()
        rng = np.random.default_rng(seed)
        w = pd.DataFrame(np.tile(rng.normal(size=80) / 80, (len(returns), 1)), index=returns.index, columns=returns.columns).iloc[200:-1]
        out = attribute_performance(w, model, returns)
        true = (out.exposures * truth["factor_returns"].reindex(index=out.pnl.index, columns=out.exposures.columns)).sum(axis=1)
        z.append(((out.pnl["factor"] - true) / out.split_error["factor"]).to_numpy())
    z = np.concatenate(z)
    assert z.std() == pytest.approx(1.0, abs=0.1)
    assert np.mean(np.abs(z) < 1.96) == pytest.approx(0.95, abs=0.03)


def test_planted_picking_skill_is_found_as_selection():
    panel, truth = simulate_factor_panel(n_dates=700, n_assets=150, seed=11, ic=0.06)
    model = FactorRiskModel(style_factors=["style0", "style1", "style2"], industry_col="industry", weight_col="mkt_cap").fit(panel)
    returns, signal = panel["ret"].unstack(), panel["signal"].unstack()
    best = (signal.rank(axis=1, ascending=False) <= 40).astype(float) / 40 - (signal.rank(axis=1) <= 40).astype(float) / 40
    out = attribute_performance(best.iloc[150:-1], model, returns)
    table = out.skill_table()
    assert table.loc["selection", "t_stat"] > 4.0
    assert abs(table.loc["sizing", "t_stat"]) < 3.0
    assert out.summary().loc["specific", "t_stat"] > 4.0
    assert out.skill["hit_rate"].mean() > 0.51


def test_costs_missing_returns_and_unknown_assets(market):
    when = market["when"][:30]
    plain = _run(market, when=when)
    booked = plain.pnl["total"] - 0.0001
    out = _run(market, when=when, portfolio_returns=booked)
    np.testing.assert_allclose(out.pnl["trading"], -0.0001, atol=1e-15)
    np.testing.assert_allclose(out.pnl["total"], booked, atol=1e-15)
    with pytest.raises(ValueError, match="no value"):
        _run(market, when=when, portfolio_returns=booked.iloc[:5])
    # an asset the model does not know is reported, not dropped
    w = market["weights"].loc[when].copy()
    w["XXX"] = 0.1
    r = market["returns"].copy()
    r["XXX"] = 0.01
    out = attribute_performance(w, market["model"], r)
    np.testing.assert_allclose(out.pnl["uncovered"], 0.001, atol=1e-15)
    np.testing.assert_allclose(out.pnl["total"], plain.pnl["total"] + 0.001, atol=1e-14)
    # a position without a return counts as zero in every part
    r = market["returns"].copy()
    held = market["weights"].columns[market["weights"].iloc[0] > 0.0][0]
    r.loc[plain.pnl.index[3], held] = np.nan
    with pytest.warns(UserWarning, match="no return"):
        out = attribute_performance(market["weights"].loc[when], market["model"], r)
    row = out.pnl.iloc[3]
    assert row["total"] == pytest.approx(row["factor"] + row["specific"], abs=1e-14)
    assert row["total"] == pytest.approx(plain.pnl["total"].iloc[3] - market["weights"].loc[when[3], held] * market["returns"].loc[plain.pnl.index[3], held], abs=1e-14)


def test_order_of_the_nested_split(market):
    when = market["when"][:20]
    out = _run(market, when=when, order=(["style0"], "market", "industry"))
    assert list(out.nested_pnl.columns) == ["style0", "market", "industry", "other"]
    np.testing.assert_allclose(out.nested_pnl.sum(axis=1), out.pnl["factor"], atol=1e-14)
    assert (out.split_error.columns == ["factor", "style0", "market", "industry", "other"]).all()
    with pytest.raises(ValueError, match="does not have"):
        _run(market, when=when, order=(["nothing"],))


def test_input_is_checked(market):
    w = market["weights"].loc[market["when"]]
    with pytest.raises(ValueError, match="one row for every bar"):
        attribute_performance(w.iloc[::5], market["model"], market["returns"])
    with pytest.raises(ValueError, match="benchmark needs a row"):
        attribute_performance(w, market["model"], market["returns"], benchmark=market["benchmark"].iloc[:10])
    with pytest.raises(ValueError, match="not bars of the model"):
        attribute_performance(w.set_axis(w.index + pd.Timedelta(hours=1)), market["model"], market["returns"])
    early = market["weights"].iloc[:-1]
    with pytest.warns(UserWarning, match="left out"):
        out = attribute_performance(early, market["model"], market["returns"])
    assert out.pnl.index[0] > market["model"].first_date()


def test_drifted_weights_follow_the_prices():
    days = pd.bdate_range("2024-01-01", periods=5)
    r = pd.DataFrame({"A": [0.0, 0.10, 0.0, -0.5, 0.0], "B": [0.0, 0.0, np.nan, 0.0, 0.2]}, index=days)
    goal = pd.DataFrame({"A": [0.5, 0.2], "B": [0.3, 0.8]}, index=days[[0, 3]])
    w = drifted_weights(goal, r, cash=0.01)
    # day 2: A grew by 10%, the 20% in cash by 1%
    growth = 1.0 + 0.5 * 0.10 + 0.2 * 0.01
    assert w.loc[days[1], "A"] == pytest.approx(0.55 / growth)
    assert w.loc[days[1], "B"] == pytest.approx(0.30 / growth)
    np.testing.assert_allclose(w.loc[days[3]], [0.2, 0.8])        # traded at the close, whatever the day did
    assert w.loc[days[4], "B"] == pytest.approx(0.8 * 1.2 / 1.16)
    # the return of the drifting weights is that of buy and hold
    value = 0.5 * 1.1 + 0.3 + 0.2 * 1.01 ** 2
    assert np.prod(1.0 + (w.shift().fillna(0.0) * r.fillna(0.0)).sum(axis=1).iloc[1:3] + (1.0 - w.shift().iloc[1:3].sum(axis=1)) * 0.01) == pytest.approx(value)
    with pytest.raises(ValueError, match="No returns"):
        drifted_weights(goal.rename(columns={"A": "Z"}), r)


def test_no_look_ahead(market):
    """A longer history of weights and returns changes no earlier row."""
    when = market["when"]
    long = _run(market)
    short = _run(market, when=when[:50])
    pd.testing.assert_frame_equal(long.pnl.iloc[:50], short.pnl)
    pd.testing.assert_frame_equal(long.nested_pnl.iloc[:50], short.nested_pnl)
    pd.testing.assert_frame_equal(long.split_error.iloc[:50], short.split_error)


def test_empty_days_are_allowed(market):
    w = market["weights"].loc[market["when"][:30]].copy()
    w.iloc[5:10] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = attribute_performance(w, market["model"], market["returns"])
    assert (out.pnl.iloc[5:10] == 0.0).all().all()
    assert len(out.skill) == 25
    assert np.isfinite(out.summary()["return"]).all()


def test_skill_table_agrees_with_the_summary_for_a_portfolio_that_is_often_in_cash():
    panel, _ = simulate_factor_panel(n_dates=320, n_assets=60, seed=4)
    model = FactorRiskModel(style_factors=["style0", "style1", "style2"], industry_col="industry", weight_col="mkt_cap").fit(panel)
    returns = panel["ret"].unstack()
    days = returns.index[200:-1]
    weights = pd.DataFrame(0.0, index=days, columns=returns.columns)
    weights.iloc[:, :8] = 1 / 8
    weights.iloc[np.arange(len(days)) % 4 != 0] = 0.0
    out = attribute_performance(weights, model, returns)
    table, line = out.skill_table(), out.summary().loc["specific"]
    assert table.loc["specific", "return"] == pytest.approx(line["return"])
    assert table.loc[["selection", "sizing", "timing"], "return"].sum() == pytest.approx(line["return"])
    assert table.attrs["invested"] == pytest.approx(0.25, abs=0.01)
    assert table.attrs["needed_years"] == pytest.approx(4.0 / table.loc["specific", "ratio"] ** 2)
    assert table.loc["specific", "ratio"] == pytest.approx(line["sharpe"], rel=0.25)


def test_a_day_with_too_few_stocks_is_booked_as_uncovered():
    panel, _ = simulate_factor_panel(n_dates=320, n_assets=100, seed=3)
    names = panel.index.get_level_values(1).unique()
    dates = panel.index.get_level_values(0).unique()
    bad = dates[250]
    few = panel.index.get_level_values(1).isin(names[:8])
    today = panel.index.get_level_values(0) == bad
    panel.loc[today & few, "ret"] = -0.05
    kwargs = dict(style_factors=["style0", "style1", "style2"], industry_col="industry", weight_col="mkt_cap")
    silent = panel.copy()
    silent.loc[today & ~few, "ret"] = np.nan          # the others are in the panel without a return
    # ... or they are not in the panel at all, and then the next day has no exposures either
    for data, n in ((silent, 1), (panel[~(today & ~few)], 2)):
        model = FactorRiskModel(**kwargs).fit(data)
        returns = data["ret"].unstack()
        weights = pd.DataFrame(0.0, index=returns.index[200:-1], columns=returns.columns)
        weights.iloc[:, :8] = 1 / 8
        with pytest.warns(UserWarning, match="without factor returns"):
            out = attribute_performance(weights, model, returns)
        assert out.pnl.loc[bad, "uncovered"] == pytest.approx(-0.05)
        assert out.pnl.loc[bad, "specific"] == 0.0 and bad not in out.skill.index
        assert np.isfinite(out.summary().loc[["factor", "specific"], "split_error"]).all()
        assert out.notes["bars_without_factor_returns"] == n


# -- one day at a time, for results that are booked elsewhere
def test_the_split_of_one_day_is_that_of_the_whole_history(market):
    model, when = market["model"], market["when"][:25]
    active = (market["weights"] - market["benchmark"]).loc[when]
    whole = attribute_performance(active, model, market["returns"])
    for k, date in enumerate(whole.pnl.index):
        day = factor_day(model, date)
        assert day.date == date and day.before == when[k]
        out = split_day(day, active.iloc[k], market["returns"].loc[date])
        assert out.parts["specific"] == pytest.approx(whole.pnl["specific"].iloc[k], abs=1e-14) and out.parts["uncovered"] == 0.0
        np.testing.assert_allclose(out.parts[list(whole.nested_pnl)], whole.nested_pnl.iloc[k], atol=1e-14)
        assert out.error == pytest.approx(whole.split_error["factor"].iloc[k], rel=1e-9)
        assert out.parts.sum() == pytest.approx(float(active.iloc[k] @ market["returns"].loc[date]), abs=1e-14)
        assert out.factors.sum() == pytest.approx(whole.pnl["factor"].iloc[k], abs=1e-14)
        for name, members in day.groups.items():
            assert out.factors[list(members)].sum() == pytest.approx(out.parts[name], abs=1e-14)
    # a share the model does not know, a missing return, dates without a bar behind them
    more = pd.concat([active.iloc[0], pd.Series({"NEW": 0.5})])
    first = factor_day(model, whole.pnl.index[0])
    out = split_day(first, more, pd.concat([market["returns"].loc[first.date], pd.Series({"NEW": 0.02})]))
    assert out.parts["uncovered"] == pytest.approx(0.01) and "NEW" not in out.specific.index
    with pytest.raises(ValueError, match="No return for"):
        split_day(first, more, market["returns"].loc[first.date])
    assert factor_day(model, model.dates_[0]) is None and factor_day(model, model.first_date()) is None and factor_day(model, "2001-01-01") is None


def test_groups_that_add_up_to_the_market_do_not_blow_up_the_split():
    """The regression sets the weighted sum of the industries to zero, with weights that move; the covariance does not know that."""
    panel, _ = simulate_factor_panel(n_dates=420, n_assets=90, n_industries=4, n_countries=3, seed=11)
    size = panel["mkt_cap"].unstack()
    drift = np.exp(np.linspace(0.0, 1.0, len(size))[:, None] * np.random.default_rng(1).normal(size=size.shape[1]))      # the largest companies change
    panel["mkt_cap"] = (size * drift).stack().reindex(panel.index)
    model = FactorRiskModel(
        style_factors=["style0", "style1", "style2"], industry_col="industry", country_col="country", weight_col="mkt_cap", return_col="ret"
    ).fit(panel)
    for date in model.dates_[200::20]:
        day = factor_day(model, date)
        F = day.covariance.to_numpy()
        used = _possible(F, day.error.to_numpy())
        # what is taken out is a direction in which the factor returns of the day are zero, one for each group
        lam, gone = np.linalg.eigh(used)
        assert (np.abs(lam[:2]) < 1e-12 * lam[-1]).all() and lam[2] > 1e-4 * lam[-1]
        assert np.abs(gone[:, :2].T @ day.returns.to_numpy()).max() < 1e-12 and np.abs(used - F).max() < 0.05 * F.max()

    # Two industries with the weights 0.6 and 0.4 today and other weights in the months behind the covariance: the sliver
    # of variance along their sum happens to move with a style
    draws = np.random.default_rng(2).normal(size=(4000, 3)) * [0.005, 0.0001, 0.004]
    past = np.column_stack([draws[:, 0], -1.5 * draws[:, 0] + draws[:, 1], draws[:, 2] + 12.0 * draws[:, 1]])
    F, portfolios = np.cov(past.T), np.array([[0.4, -0.2, 0.0], [-0.6, 0.3, 0.0], [0.1, 0.0, 0.5]])
    x, stages = np.array([0.1, -0.1, 0.5]), [np.array([0, 1]), np.array([2])]
    plain, used = (max(float(np.abs(c).max()) for c, _ in _nested_stages(x, m, stages)[0]) for m in (F, _possible(F, portfolios @ portfolios.T)))
    assert plain > 5.0 and used < 0.6
    assert all(np.array_equal(_possible(F, noise), F) for noise in (None, np.eye(3), np.zeros((3, 3))))


def test_a_group_that_the_groups_before_explain_gets_nothing():
    """Countries that are the industries, with a missing return: what is left of their variance is rounding, and nothing may be divided by it."""
    panel, _ = simulate_factor_panel(n_dates=420, n_assets=80, n_industries=4, seed=5)
    panel["country"] = panel["industry"].astype(str).radd("c")
    panel.loc[np.random.default_rng(0).random(len(panel)) < 0.01, "ret"] = np.nan
    model = FactorRiskModel(
        style_factors=["style0", "style1", "style2"], industry_col="industry", country_col="country", weight_col="mkt_cap", return_col="ret"
    ).fit(panel)
    returns, size = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    for date in model.dates_[260::10]:
        day = factor_day(model, date)
        some = returns.loc[date].dropna()
        weights = pd.Series(1.0 / 15.0, some.index[:15]).sub(size.loc[date, some.index] / size.loc[date, some.index].sum(), fill_value=0.0)
        together = split_day(day, weights, some)
        assert abs(together.parts["country"]) < 0.002 and together.parts.sum() == pytest.approx(float(weights @ some), abs=1e-14)
        # the industries named one by one leave the same to the others as named together
        single = {k: v for k, v in day.groups.items() if k != "industry"} | {f: [f] for f in day.groups["industry"]}
        apart = split_day(replace(day, groups=single), weights, some, order=["market", *day.groups["industry"], "country", "style"])
        assert apart.parts["country"] == pytest.approx(together.parts["country"], abs=5e-4) and apart.parts["style"] == pytest.approx(together.parts["style"], abs=5e-4)
    # An industry that nobody belongs to any more has a covariance from the past and no error: it takes nothing
    F, noise = np.eye(3) + 0.3, np.diag([1.0, 1.0, 0.0])
    used = _possible(F, noise)
    assert (used[2] == 0.0).all() and (used[:, 2] == 0.0).all() and np.array_equal(used[:2, :2], F[:2, :2])


def test_linked_parts_add_up_to_the_growth():
    rng = np.random.default_rng(4)
    days = pd.bdate_range("2024-01-01", periods=300)
    parts = pd.DataFrame(rng.normal(size=(300, 4)) * 0.01, days, list("abcd"))
    reference = pd.Series(rng.normal(size=300) * 0.01, days)
    portfolio = reference + parts.sum(axis=1)
    out = link_parts(parts, portfolio, reference)
    np.testing.assert_allclose(out.sum(axis=1), (1.0 + portfolio).cumprod() - (1.0 + reference).cumprod(), atol=1e-13)
    own = link_parts(parts, parts.sum(axis=1))
    np.testing.assert_allclose(own.sum(axis=1), (1.0 + parts.sum(axis=1)).cumprod() - 1.0, atol=1e-13)
    with pytest.raises(ValueError, match="every day"):
        link_parts(parts, portfolio.iloc[1:], reference)
