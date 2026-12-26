"""Joining the factor covariances of several markets, and the account risk built on it."""
import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.account import MarketFactors, Sleeve, build_account_risk
from factorlab.risk import link_factor_covariances


def _worlds(days=1500, seed=0, shared=0.8, late=True):
    """Factor returns of two markets that share an industry and a style; the second market closes hours before the first."""
    rng = np.random.default_rng(seed)
    vol = np.array([0.010, 0.006, 0.005, 0.004])
    common = rng.standard_normal((days + 1, 4))
    weight = np.array([0.7, shared, 0.0, shared])            # correlation of market, tech, banks, momentum
    a = np.sqrt(weight) * common + np.sqrt(1 - weight) * rng.standard_normal((days + 1, 4))
    b = np.sqrt(weight) * common + np.sqrt(1 - weight) * rng.standard_normal((days + 1, 4))
    us = a[1:]
    eu = 0.6 * b[1:] + 0.8 * b[:-1] if late else b[1:]       # part of the day's news arrives the next morning
    dates = pd.bdate_range("2018-01-01", periods=days)
    names = ["market", "tech", "banks", "momentum"]
    return pd.DataFrame(us * vol, dates, names), pd.DataFrame(eu * vol, dates, names), np.diag(vol**2), weight


def test_each_market_keeps_its_own_model_and_the_shared_factors_are_found():
    us, eu, cov, weight = _worlds()
    own = pd.DataFrame(cov, us.columns, us.columns)
    joint = link_factor_covariances({"us": own, "eu": 1.7 * own}, {"us": us, "eu": eu}, half_life=2000, lookback=1500)
    assert np.allclose(joint.loc["us", "us"], own) and np.allclose(joint.loc["eu", "eu"], 1.7 * own)
    assert np.linalg.eigvalsh(joint).min() > -1e-12
    sd = np.sqrt(np.diag(joint))
    found = np.diag((joint / np.outer(sd, sd)).loc["us", "eu"])
    ideal = weight * (5 * 0.6 + 4 * 0.8) / np.sqrt(5 * (5 + 8 * 0.48))       # in sums of five days: 0.93 of the true one
    assert np.allclose(found, ideal, atol=0.1)
    daily = link_factor_covariances({"us": own, "eu": own}, {"us": us, "eu": eu}, horizon=1, half_life=2000, lookback=1500)
    assert daily.loc[("us", "tech"), ("eu", "tech")] == pytest.approx(0.6 * weight[1] * own.loc["tech", "tech"], rel=0.15)


def test_strength_scales_the_blocks_between_markets_only():
    us, eu, cov, _ = _worlds(days=400)
    own = pd.DataFrame(cov, us.columns, us.columns)
    full, half, none = (link_factor_covariances({"us": own, "eu": own}, {"us": us, "eu": eu}, strength=s) for s in (1.0, 0.5, 0.0))
    assert np.allclose(half.loc["us", "eu"], 0.5 * full.loc["us", "eu"]) and not none.loc["us", "eu"].to_numpy().any()
    assert np.allclose(half.loc["eu", "eu"], own)
    assert set(full.attrs["change"]) == {"us", "eu"} and full.attrs["change"]["us"] < 0.2


def test_a_block_without_a_model_keeps_the_covariance_of_the_sample():
    us, eu, cov, _ = _worlds(days=600, late=False)
    own = pd.DataFrame(252 * cov, us.columns, us.columns)
    fx = pd.DataFrame({"FX:USD": 0.3 * us["market"] + 0.004 * np.random.default_rng(1).standard_normal(len(us))})
    joint = link_factor_covariances({"us": own, "FX": None}, {"us": us, "FX": fx}, half_life=1e9, lookback=600, ann_factor=252)
    sums = pd.concat([us, fx], axis=1).rolling(5).sum().dropna()
    assert joint.loc[("FX", "FX:USD"), ("FX", "FX:USD")] == pytest.approx(252 / 5 * (sums["FX:USD"] ** 2).mean(), rel=1e-6)
    assert joint.loc[("us", "market"), ("FX", "FX:USD")] == pytest.approx(252 / 5 * (sums["FX:USD"] * sums["market"]).mean(), rel=0.15)


def test_bad_input_is_refused():
    us, eu, cov, _ = _worlds(days=300)
    own = pd.DataFrame(cov, us.columns, us.columns)
    good = {"us": own, "eu": own}
    with pytest.raises(KeyError, match="lacks the market"):
        link_factor_covariances(good, {"us": us})
    with pytest.raises(KeyError, match="lack"):
        link_factor_covariances(good, {"us": us, "eu": eu[["market"]]})
    with pytest.raises(ValueError, match="strength"):
        link_factor_covariances(good, {"us": us, "eu": eu}, strength=1.2)
    with pytest.raises(ValueError, match="days with factor returns"):
        link_factor_covariances(good, {"us": us.iloc[:40], "eu": eu.iloc[:40]})
    with pytest.raises(ValueError, match="empty"):
        link_factor_covariances({}, {})


def test_rows_are_matched_by_calendar_day():
    us, eu, cov, _ = _worlds(days=400)
    own = pd.DataFrame(cov, us.columns, us.columns)
    want = link_factor_covariances({"us": own, "eu": own}, {"us": us, "eu": eu})
    clock = us.set_axis((us.index + pd.Timedelta(hours=16)).tz_localize("America/New_York")).iloc[::-1]
    got = link_factor_covariances({"us": own, "eu": own}, {"us": clock, "eu": eu})
    pd.testing.assert_frame_equal(got, want)
    with pytest.raises(ValueError, match="more than one row"):
        link_factor_covariances({"us": own, "eu": own}, {"us": pd.concat([us, us.iloc[-1:]]), "eu": eu})
    apart = eu.set_axis(eu.index + pd.Timedelta(days=3650))
    with pytest.raises(ValueError, match="days with factor returns of every market, got 0"):
        link_factor_covariances({"us": own, "eu": own}, {"us": us, "eu": apart})


def _account(currencies=("USD", "EUR"), seed=0, strength=1.0, link=True, factors=True, n=(12, 9), specific=(0.2, 0.4)):
    us, eu, cov, _ = _worlds(seed=seed)
    rng = np.random.default_rng(seed + 10)
    sleeves, parts, macro = [], [], {}
    for k, (key, f, ccy) in enumerate((("us", us, currencies[0]), ("eurozone", eu, currencies[1]))):
        names = [f"{key}{i}" for i in range(n[k])]
        b = pd.DataFrame(np.c_[np.ones(n[k]), rng.standard_normal((n[k], 3))], names, f.columns)
        fc = pd.DataFrame(cov * 252 * (1 + k), f.columns, f.columns)
        spec = rng.uniform(*specific, n[k]) ** 2
        c = pd.DataFrame(b.to_numpy() @ fc.to_numpy() @ b.to_numpy().T + np.diag(spec), names, names)
        cap = pd.Series(np.exp(rng.standard_normal(n[k])), names)
        fund = {f"F{key}": cap, f"G{key}": cap.iloc[:3]}
        sleeves.append(Sleeve(key, ccy, [0.6, 0.4][k], c, cap, fund, {f"G{key}": 0.02}, MarketFactors(b, fc, f) if factors else None))
        parts.append((names, b, fc, spec, cap / cap.sum()))
        macro[key] = f @ (b.T @ (cap / cap.sum()))
    for j, ccy in enumerate(sorted({c for c in currencies if c != "EUR"})):
        macro[f"FX:{ccy}"] = 0.3 * us["market"] - 0.4 * us["momentum"] + 0.004 * rng.standard_normal(len(us)) * (1 + j)
    macro = pd.DataFrame(macro)
    return build_account_risk(sleeves, macro, link=link, link_strength=strength), sleeves, parts, macro


@pytest.mark.parametrize("currencies", [("USD", "EUR"), ("EUR", "EUR"), ("USD", "GBP")])
def test_the_account_covariance_is_the_one_of_all_factors_and_currencies_together(currencies):
    risk, sleeves, parts, macro = _account(currencies)
    fx = [c for c in macro.columns if c.startswith("FX:")]
    own = {s.key: s.factors.covariance for s in sleeves}
    returns = {s.key: s.factors.returns for s in sleeves}
    if fx:
        own["FX"], returns["FX"] = None, macro[fx]
    joint = link_factor_covariances(own, returns, ann_factor=252)
    rows, look, spec, ref = [], [], [], []
    for k, (s, (names, b, _, d, w)) in enumerate(zip(sleeves, parts)):
        row = pd.DataFrame(0.0, names, joint.index)
        row[s.key] = b.to_numpy()
        if f"FX:{s.currency}" in fx:
            row[("FX", f"FX:{s.currency}")] = 1.0
        rows.append(row)
        spec.append(d)
        ref.append(w * [0.6, 0.4][k])
        look.append((names, s))
    load = pd.concat(rows)
    true = load.to_numpy() @ joint.to_numpy() @ load.to_numpy().T + np.diag(np.concatenate(spec))
    shares = list(load.index)
    assert risk.linked
    assert np.allclose(risk.covariance.loc[shares, shares], true, atol=1e-12)
    w = pd.concat(ref).reindex(shares).to_numpy()
    assert np.allclose(risk.benchmark_cov[shares], true @ w, atol=1e-12) and risk.benchmark_var == pytest.approx(w @ true @ w)
    # a fund is the shares it holds, and the reference held as funds has no tracking error
    fund = pd.Series(0.0, shares)
    inside = sleeves[1].funds["Geurozone"]
    fund[inside.index] = inside / inside.sum()
    assert np.allclose(risk.covariance.loc["Geurozone", shares], true @ fund.to_numpy(), atol=1e-12)
    assert risk.tracking_error(pd.Series({"Fus": 0.6, "Feurozone": 0.4})) < 1e-6
    assert np.linalg.eigvalsh(risk.covariance).min() > -1e-10
    assert sum(risk.split(pd.Series(1 / len(shares), shares)).values()) == pytest.approx(1.0)


def test_linking_adds_the_risk_that_two_markets_share_and_changes_nothing_inside_one():
    quiet = dict(specific=(0.02, 0.05))
    linked, sleeves, parts, _ = _account(**quiet)
    apart = _account(link=False, **quiet)[0]
    plain = _account(factors=False, **quiet)[0]
    assert not apart.linked and not plain.linked
    pd.testing.assert_frame_equal(apart.covariance, plain.covariance)
    one = parts[1][0]
    assert np.allclose(linked.covariance.loc[one, one], apart.covariance.loc[one, one])
    # the stocks with the highest exposure to the shared industry in both markets
    tech = [p[1]["tech"].idxmax() for p in parts]
    list_ = pd.Series({tech[0]: 0.6, tech[1]: 0.4})
    assert linked.tracking_error(list_) > 1.03 * apart.tracking_error(list_)
    weak = _account(strength=0.0, **quiet)[0]
    assert weak.linked and weak.covariance.loc[tech[0], tech[1]] == pytest.approx(0.0, abs=1e-12)


def test_an_average_of_models_is_the_average_of_the_accounts_made_with_each():
    risk, sleeves, _, macro = _account()
    other = _account(seed=3)[1]

    def with_factors(factors, covariances):
        return [Sleeve(s.key, s.currency, s.weight, c, s.benchmark, s.funds, s.fund_basis, f) for s, f, c in zip(sleeves, factors, covariances)]

    def renamed(f, s, weight):
        k = [f"pc_{i}" for i in range(4)]
        return MarketFactors(f.exposures.set_axis(k, axis=1).set_axis(s.covariance.index), f.covariance.set_axis(k).set_axis(k, axis=1),
                             f.returns.set_axis(k, axis=1), weight)

    second = [renamed(o.factors, s, 1.0) for o, s in zip(other, sleeves)]
    cov2 = [f.exposures @ f.covariance @ f.exposures.T + np.eye(len(f.exposures)) * 0.05 for f in second]
    alone = build_account_risk(with_factors(second, cov2), macro)
    first = [MarketFactors(s.factors.exposures, s.factors.covariance, s.factors.returns, 3.0) for s in sleeves]
    mixed = [0.75 * s.covariance + 0.25 * c for s, c in zip(sleeves, cov2)]
    got = build_account_risk(with_factors([[a, b] for a, b in zip(first, second)], mixed), macro)
    assert got.linked
    pd.testing.assert_frame_equal(got.covariance, 0.75 * risk.covariance + 0.25 * alone.covariance, atol=1e-12)
    pd.testing.assert_series_equal(got.benchmark_cov, 0.75 * risk.benchmark_cov + 0.25 * alone.benchmark_cov, atol=1e-12)
    assert got.benchmark_var == pytest.approx(0.75 * risk.benchmark_var + 0.25 * alone.benchmark_var)
    # a market with one model beside a market with two
    half = [[first[0], second[0]], sleeves[1].factors]
    got = build_account_risk(with_factors(half, [mixed[0], sleeves[1].covariance]), macro)
    names = list(sleeves[1].covariance.index)
    assert got.linked and np.allclose(got.covariance.loc[names, names], risk.covariance.loc[names, names])
    assert np.linalg.eigvalsh(got.covariance).min() > -1e-10
    three = [[first[0]] * 3, [second[1]] * 2]
    with pytest.raises(ValueError, match="give one or 3"):
        build_account_risk(with_factors(three, [mixed[0], mixed[1]]), macro)
    unequal = [[first[0], second[0]], [second[1], second[1]]]
    with pytest.raises(ValueError, match="different weights"):
        build_account_risk(with_factors(unequal, mixed), macro)


def test_a_short_history_or_missing_exposures_do_not_link():
    _, sleeves, _, macro = _account()
    s = sleeves[0]
    short = MarketFactors(s.factors.exposures, s.factors.covariance, s.factors.returns.iloc[-100:])
    young = [Sleeve(s.key, s.currency, s.weight, s.covariance, s.benchmark, s.funds, s.fund_basis, short), sleeves[1]]
    assert not build_account_risk(young, macro).linked
    # long histories that overlap for less than a year, and an exchange rate that begins late
    early = MarketFactors(s.factors.exposures, s.factors.covariance, s.factors.returns.iloc[:1000])
    o = sleeves[1]
    late = MarketFactors(o.factors.exposures, o.factors.covariance, o.factors.returns.iloc[900:])
    pair = [Sleeve(x.key, x.currency, x.weight, x.covariance, x.benchmark, x.funds, x.fund_basis, f) for x, f in ((s, early), (o, late))]
    assert not build_account_risk(pair, macro).linked
    gone = macro.copy()
    gone.iloc[:-200, gone.columns.get_loc("FX:USD")] = np.nan
    assert not build_account_risk(sleeves, gone).linked and build_account_risk(sleeves, macro).linked
    holes = MarketFactors(s.factors.exposures.iloc[1:], s.factors.covariance, s.factors.returns)
    with pytest.raises(ValueError, match="exposures of us lack"):
        build_account_risk([Sleeve(s.key, s.currency, s.weight, s.covariance, s.benchmark, factors=holes), sleeves[1]], macro)
