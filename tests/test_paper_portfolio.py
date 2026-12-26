"""Paper-portfolio ledger: fills, dividends, splits, benchmark account, realised IC and bias statistic."""
import json

import numpy as np
import pandas as pd
import pytest

from factorlab.research import paper_portfolio as pp


def _dates(n, start="2026-01-05"):
    return pd.bdate_range(start, periods=n)


def _orders(shares, price):
    return pd.DataFrame({"trade_shares": pd.Series(shares, dtype=float), "price": pd.Series(price, dtype=float)})


def test_orders_fill_at_next_close_with_commission_spread_and_tax():
    d = _dates(4)
    closes = pd.DataFrame({"AAA": [100.0, 102.0, 101.0, 103.0], "BBB": [50.0, 49.0, 50.0, 51.0]}, index=d)
    rets = closes.pct_change()
    bench = pd.Series([0.0, 0.01, -0.02, 0.03], index=d)
    led = pp.new_ledger("us", "USD", 10_000.0, d[0], benchmark="SPY", portfolio_mode="long_only")

    assert pp.roll_forward(led, closes, rets, bench, d[0])["n_days"] == 0
    n = pp.set_pending_orders(
        led,
        _orders({"AAA": 40, "BBB": 60, "CCC": 0}, {"AAA": 100.0, "BBB": 50.0, "CCC": 9.0}),
        d[0],
        commission_rate=0.0002,
        min_commission=1.0,
        half_spread=pd.Series({"AAA": 0.0005, "BBB": 0.0010}),
        tax_rate=pd.Series({"BBB": 0.002}),
    )
    assert n == 2  # the zero-share row is not an order
    pp.record_run(led, d[0], scores=pd.Series({"AAA": 1.0, "BBB": -1.0}), expected_ic=0.02, held_vol_ann=0.0, held_te_ann=0.0)

    out = pp.roll_forward(led, closes, rets, bench, d[1])
    assert out["n_days"] == 1 and len(out["fills"]) == 2
    # Filled at the close of the next day (102 and 49), not at the decision prices
    v_a, v_b = 40 * 102.0, 60 * 49.0
    cost_a = max(1.0, v_a * 0.0002) + v_a * 0.0005
    cost_b = max(1.0, v_b * 0.0002) + v_b * 0.0010 + v_b * 0.002
    assert led["cash"] == pytest.approx(10_000.0 - v_a - v_b - cost_a - cost_b, abs=1e-6)
    assert led["positions"] == {"AAA": 40.0, "BBB": 60.0}
    assert led["pending_orders"] == []
    row = led["history"][-1]
    assert row["costs"] == pytest.approx(cost_a + cost_b, abs=1e-4)
    assert row["nav"] == pytest.approx(10_000.0 - cost_a - cost_b, abs=1e-4)
    # The benchmark account is invested at the same close: no benchmark return is credited on the fill day
    assert led["benchmark_start_date"] == d[1].strftime("%Y-%m-%d")
    assert row["bench_ret"] is None and led["benchmark_nav"] == pytest.approx(10_000.0)

    pp.roll_forward(led, closes, rets, bench, d[3])
    assert led["benchmark_nav"] == pytest.approx(10_000.0 * 0.98 * 1.03)
    nav = led["cash"] + 40 * 103.0 + 60 * 51.0
    assert led["history"][-1]["nav"] == pytest.approx(nav, abs=1e-4)
    card = pp.paper_scorecard(led)
    assert card["n_invested_days"] == 2 and card["enough_history"] is False
    assert card["total_return"] == pytest.approx(nav / 10_000.0 - 1.0, abs=1e-6)
    assert card["active_return"] == pytest.approx(nav / 10_000.0 - 0.98 * 1.03, abs=1e-6)
    assert card["total_costs"] == pytest.approx(cost_a + cost_b, abs=0.01)


def test_a_buy_is_cut_to_the_cash_available_and_a_sell_to_the_shares_held():
    d = _dates(3)
    closes = pd.DataFrame({"AAA": [100.0, 110.0, 110.0]}, index=d)
    led = pp.new_ledger("us", "USD", 1_000.0, d[0])
    pp.set_pending_orders(led, _orders({"AAA": 10}, {"AAA": 100.0}), d[0], commission_rate=0.001, min_commission=2.0)
    out = pp.roll_forward(led, closes, None, None, d[1])
    # 10 shares at 110 cost 1,100 + 2: only 9 are affordable (990 + 2 minimum commission)
    assert led["positions"] == {"AAA": 9.0}
    assert out["fills"][0]["note"] == "cut to the cash available"
    assert led["cash"] == pytest.approx(1_000.0 - 990.0 - 2.0)
    assert led["cash"] >= 0.0

    pp.set_pending_orders(led, _orders({"AAA": -15}, {"AAA": 110.0}), d[1])
    out = pp.roll_forward(led, closes, None, None, d[2])
    assert led["positions"] == {} and out["fills"][0]["shares"] == pytest.approx(-9.0)
    assert led["cash"] == pytest.approx(8.0 + 990.0)


def test_dividend_is_credited_in_cash_on_the_ex_date():
    d = _dates(3)
    # Close falls from 100 to 98 on the ex-date of a 2.00 dividend: the total return of that day is 0
    closes = pd.DataFrame({"AAA": [100.0, 100.0, 98.0]}, index=d)
    rets = pd.DataFrame({"AAA": [np.nan, 0.0, 0.0]}, index=d)
    led = pp.new_ledger("us", "USD", 10_000.0, d[0])
    pp.set_pending_orders(led, _orders({"AAA": 50}, {"AAA": 100.0}), d[0])
    pp.roll_forward(led, closes, rets, None, d[1])
    cash_before = led["cash"]
    out = pp.roll_forward(led, closes, rets, None, d[2])
    assert out["dividends"] == pytest.approx(100.0)
    assert led["cash"] == pytest.approx(cash_before + 100.0)
    assert led["history"][-1]["ret"] == pytest.approx(0.0, abs=1e-9)
    assert pp.paper_scorecard(led)["total_dividends"] == pytest.approx(100.0)


def test_split_between_two_runs_rescales_shares_and_pending_orders():
    d = _dates(3)
    before = pd.DataFrame({"AAA": [400.0, 404.0], "BBB": [20.0, 20.0]}, index=d[:2])
    led = pp.new_ledger("us", "USD", 100_000.0, d[0])
    pp.set_pending_orders(led, _orders({"AAA": 10}, {"AAA": 400.0}), d[0])
    pp.roll_forward(led, before, None, None, d[1])
    assert led["positions"] == {"AAA": 10.0}
    pp.set_pending_orders(led, _orders({"AAA": 5, "BBB": 7}, {"AAA": 404.0, "BBB": 20.0}), d[1])
    nav_before = led["history"][-1]["nav"]

    # Next run: a 4-for-1 split took effect on d[2]; the whole history is now quoted in the new share basis
    after = pd.DataFrame({"AAA": [100.0, 101.0, 101.0], "BBB": [20.0, 20.0, 20.0]}, index=d)
    out = pp.roll_forward(led, after, None, None, d[2])
    assert [e["kind"] for e in out["events"]] == ["split"]
    assert led["positions"]["AAA"] == pytest.approx(40.0 + 20.0)  # 10 x 4 held, 5 x 4 bought
    assert led["positions"]["BBB"] == pytest.approx(7.0)  # no split: the order is unchanged
    assert led["history"][-1]["nav"] == pytest.approx(nav_before, abs=1e-6)  # no jump in value from the split


def test_a_corrected_close_is_marked_again_and_is_not_a_dividend():
    d = _dates(3)
    first = pd.DataFrame({"AAA": [100.0, 100.0]}, index=d[:2])
    led = pp.new_ledger("us", "USD", 1_000.0, d[0])
    pp.set_pending_orders(led, _orders({"AAA": 5}, {"AAA": 100.0}), d[0])
    pp.roll_forward(led, first, first.pct_change(), None, d[1])
    assert led["history"][-1]["nav"] == pytest.approx(1_000.0)
    # the source corrects yesterday's close from 100 to 99; today it is 100
    fixed = pd.DataFrame({"AAA": [100.0, 99.0, 100.0]}, index=d)
    out = pp.roll_forward(led, fixed, fixed.pct_change(), None, d[2])
    assert out["dividends"] == 0.0 and out["events"] == []
    assert [h["nav"] for h in led["history"]][-2:] == pytest.approx([995.0, 1_000.0])
    assert led["history"][-1]["ret"] == pytest.approx(1_000.0 / 995.0 - 1.0)


def test_a_small_stock_dividend_is_a_split_when_the_event_is_listed():
    d = _dates(3)
    before = pd.DataFrame({"AAA": [104.0, 104.0]}, index=d[:2])
    led = pp.new_ledger("us", "USD", 10_400.0, d[0], fractional=True)
    pp.set_pending_orders(led, _orders({"AAA": 50}, {"AAA": 104.0}), d[0])
    pp.roll_forward(led, before, before.pct_change(), None, d[1])
    # 4% more shares on the third day: every earlier close is restated by 1/1.04, less than a price jump would show
    after = pd.DataFrame({"AAA": [100.0, 100.0, 101.0]}, index=d)
    splits = pd.DataFrame({"AAA": [0.0, 0.0, 1.04]}, index=d)
    out = pp.roll_forward(led, after, after.pct_change(), None, d[2], splits=splits)
    assert led["positions"]["AAA"] == pytest.approx(52.0) and out["dividends"] == 0.0
    assert led["history"][-1]["nav"] == pytest.approx(10_400.0 - 5_200.0 + 52.0 * 101.0)


def test_the_first_purchases_are_not_turnover():
    d = _dates(40)
    closes = pd.DataFrame({"AAA": 100.0, "BBB": 50.0}, index=d)
    led = pp.new_ledger("us", "USD", 10_000.0, d[0])
    pp.set_pending_orders(led, _orders({"AAA": 90}, {"AAA": 100.0}), d[0])
    pp.roll_forward(led, closes, closes.pct_change(), None, d[-1])
    assert pp.paper_scorecard(led)["turnover_one_way_ann"] == pytest.approx(0.0)


def test_ledger_cannot_be_rewound_and_orders_need_the_mark_date():
    d = _dates(3)
    closes = pd.DataFrame({"AAA": [10.0, 11.0, 12.0]}, index=d)
    led = pp.new_ledger("us", "USD", 1_000.0, d[0])
    pp.roll_forward(led, closes, None, None, d[2])
    with pytest.raises(ValueError, match="cannot be rewound"):
        pp.roll_forward(led, closes, None, None, d[1])
    with pytest.raises(ValueError, match="roll_forward"):
        pp.set_pending_orders(led, _orders({"AAA": 1}, {"AAA": 10.0}), d[1])
    with pytest.raises(ValueError, match="capital"):
        pp.new_ledger("us", "USD", 0.0, d[0])


def test_same_day_rerun_replaces_orders_and_forecast():
    d = _dates(2)
    closes = pd.DataFrame({"AAA": [10.0, 11.0]}, index=d)
    led = pp.new_ledger("us", "USD", 1_000.0, d[0])
    for shares, score in ((5, 1.0), (7, 2.0)):
        assert pp.roll_forward(led, closes, None, None, d[0])["n_days"] == 0
        pp.set_pending_orders(led, _orders({"AAA": shares}, {"AAA": 10.0}), d[0])
        pp.record_run(led, d[0], scores=pd.Series({"AAA": score, "BBB": 0.0}), expected_ic=0.01)
    assert len(led["pending_orders"]) == 1 and led["pending_orders"][0]["shares"] == 7.0
    assert len(led["forecasts"]) == 1 and led["forecasts"][0]["scores"]["AAA"] == 2.0
    assert len(led["history"]) == 1


def test_round_trip_through_json_file(tmp_path):
    d = _dates(2)
    led = pp.new_ledger("eurozone", "EUR", 2_500.0, d[0], benchmark="EXW1.DE", portfolio_mode="long_only")
    pp.set_pending_orders(led, _orders({"SAP.DE": 3}, {"SAP.DE": 200.0}), d[0], half_spread=pd.Series({"SAP.DE": np.nan}))
    path = pp.save_ledger(led, tmp_path / "paper_portfolio.json")
    back = pp.load_ledger(path)
    assert back == json.loads(json.dumps(led))
    assert back["pending_orders"][0]["half_spread"] == 0.0  # a missing spread is stored as zero, never NaN
    assert pp.load_ledger(tmp_path / "missing.json") is None
    (tmp_path / "other.json").write_text('{"version": 99}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        pp.load_ledger(tmp_path / "other.json")
    shares, cash = pp.ledger_holdings(back)
    assert shares.empty and cash == pytest.approx(2_500.0)


def test_realised_ic_scores_only_forecasts_whose_horizon_has_passed():
    rng = np.random.default_rng(3)
    d = _dates(40)
    names = [f"S{i:02d}" for i in range(12)]
    skill = pd.Series(np.linspace(-1.0, 1.0, len(names)), index=names)
    # Each stock drifts in proportion to its score: the stored forecasts are right by construction
    daily = pd.DataFrame(0.002 * skill.to_numpy() + rng.normal(0.0, 0.0005, (len(d), len(names))), index=d, columns=names)
    adj = (1.0 + daily).cumprod() * 100.0
    led = pp.new_ledger("us", "USD", 10_000.0, d[0])
    for day in d:
        led["last_mark_date"] = day.strftime("%Y-%m-%d")
        pp.record_run(led, day, scores=skill, expected_ic=0.03)
    ic = pp.realised_forecast_ic(led, adj, horizons=(5, 21))
    assert ic.loc[5, "n_forecasts"] == 35 and ic.loc[21, "n_forecasts"] == 19
    assert ic.loc[5, "realised_ic"] > 0.9 and ic.loc[21, "share_positive"] == 1.0
    assert ic.loc[5, "assumed_ic"] == pytest.approx(0.03)
    # Reversed scores give the mirror image
    led2 = pp.new_ledger("us", "USD", 10_000.0, d[0])
    pp.record_run(led2, d[0], scores=-skill)
    assert pp.realised_forecast_ic(led2, adj, horizons=(5,)).loc[5, "realised_ic"] < -0.9


def test_bias_statistic_reads_one_for_a_calibrated_forecast_and_two_for_half_the_risk():
    rng = np.random.default_rng(11)
    n = 400
    d = _dates(n + 2)
    true_vol_d = 0.012
    # One stock held throughout; its daily return has a known volatility
    r = rng.normal(0.0, true_vol_d, n + 2)
    closes = pd.DataFrame({"AAA": 100.0 * np.cumprod(1.0 + r)}, index=d)
    bench = pd.Series(0.0, index=d)
    cards = {}
    for label, scale in (("calibrated", 1.0), ("half", 0.5)):
        led = pp.new_ledger("us", "USD", 100_000.0, d[0])
        pp.set_pending_orders(led, _orders({"AAA": 990}, {"AAA": 100.0}), d[0])
        for i in range(1, n + 2):
            pp.roll_forward(led, closes, closes.pct_change(), bench, d[i])
            w = 1.0 - led["cash"] / led["history"][-1]["nav"]
            vol_ann = scale * true_vol_d * np.sqrt(252.0) * w
            pp.record_run(led, d[i], held_vol_ann=vol_ann, held_te_ann=vol_ann)
        cards[label] = pp.paper_scorecard(led)
    good, half = cards["calibrated"], cards["half"]
    assert good["bias_total_n"] == n and good["enough_history"] is True
    assert good["bias_band"][0] < good["bias_total"] < good["bias_band"][1]
    assert half["bias_total"] == pytest.approx(2.0 * good["bias_total"], rel=1e-3)
    assert good["bias_active"] == pytest.approx(good["bias_total"], rel=1e-3)  # benchmark return is zero here
    assert good["realised_vol_ann"] == pytest.approx(good["mean_pred_vol_ann"], rel=0.12)
    assert good["max_drawdown"] <= 0.0 and good["turnover_one_way_ann"] is not None


# ---------------------------------------------------------------------------
# Evidence that may be read every day
# ---------------------------------------------------------------------------


def _evidence_market(n_days=90, n_names=30, seed=5):
    rng = np.random.default_rng(seed)
    d = _dates(n_days)
    names = [f"S{i:02d}" for i in range(n_names)]
    rets = pd.DataFrame(0.01 * rng.standard_normal((n_days, n_names)), index=d, columns=names)
    closes = 100.0 * (1.0 + rets).cumprod()
    return d, names, rets, closes, rng


def test_score_portfolio_is_one_unit_long_and_short_and_free_of_beta():
    scores = pd.Series({"A": 2.0, "B": 1.0, "C": 0.0, "D": -1.0, "E": -2.0})
    w = pp.score_portfolio_weights(scores)
    assert w.sum() == pytest.approx(0.0, abs=1e-12) and w.abs().sum() == pytest.approx(2.0)
    assert w["A"] == pytest.approx(2.0 / 3.0) and w["E"] == pytest.approx(-2.0 / 3.0)
    beta = pd.Series({"A": 1.4, "B": 0.7, "C": 1.0, "D": 1.2, "E": 0.6})
    wb = pp.score_portfolio_weights(scores, 3.0 * beta + 2.0)  # any scale
    assert wb.sum() == pytest.approx(0.0, abs=1e-12) and wb.abs().sum() == pytest.approx(2.0)
    assert float((wb * beta).sum()) == pytest.approx(0.0, abs=1e-12)
    assert pp.score_portfolio_weights(pd.Series({"A": 1.0, "B": 1.0, "C": 1.0})) is None
    assert pp.score_portfolio_weights(beta, beta) is None  # nothing is left of a score that is beta itself


def test_each_day_is_scored_against_the_forecasts_stored_before_it():
    d, names, rets, closes, rng = _evidence_market()
    led = pp.new_ledger("us", "USD", 10_000.0, d[30])
    scores = {}
    run_days = list(d[30:62])
    for day in run_days:
        pp.roll_forward(led, closes, rets, None, day)
        # A forecast that "knows" the day it is stored on: it must never be scored against that day
        scores[day] = (100.0 * (rets.loc[day] + 0.002 * rng.standard_normal(len(names)))).round(4)
        pp.record_run(led, day, scores=scores[day], expected_ic=0.04, expected_returns=0.0004 * scores[day])
    rows = led["evidence"]["skill"]
    # One observation per day from the day after the first forecast
    assert [r[0] for r in rows] == [x.strftime("%Y-%m-%d") for x in run_days[1:]]
    # The first of them: the portfolio of the one stored score vector, its return on that day alone, over
    # eight times its own volatility in the days before
    w = pp.score_portfolio_weights(scores[run_days[0]])
    past = rets.iloc[:31]  # the 31 days up to the day before (fewer than the window of 63)
    vol = float((past[w.index] @ w).std(ddof=1))
    day_ret = float((w * rets.loc[run_days[1], w.index]).sum())
    assert rows[0][1] == pytest.approx(day_ret / (8.0 * vol), abs=1e-6)
    assert rows[0][5] == pytest.approx(day_ret, abs=1e-8)
    assert rows[0][2] == pytest.approx(float((w * 0.0004 * scores[run_days[0]]).sum()) / (8.0 * vol), abs=1e-6)
    assert rows[0][3] == 1 and rows[0][4] == len(names)
    assert rows[0][6] == pytest.approx(scores[run_days[0]].rank().corr(rets.loc[run_days[1]].rank()), abs=1e-6)
    # The score vectors of the last 21 days are averaged; older ones have left the window
    assert [r[3] for r in rows] == [min(k, 21) for k in range(1, len(run_days))]
    assert all(-1.0 <= r[1] <= 1.0 for r in rows)
    # Forecasts that only know their own day earn nothing on the days after it
    assert abs(np.mean([r[1] for r in rows])) < 0.05

    # Several missed days are caught up in one run, and a ledger written before this feature gains the record
    old = pp.new_ledger("us", "USD", 10_000.0, run_days[0])
    del old["evidence"]
    pp.record_run(old, run_days[0], scores=scores[run_days[0]], expected_ic=0.04)
    pp.roll_forward(old, closes, rets, None, run_days[5])
    assert [r[0] for r in old["evidence"]["skill"]] == [x.strftime("%Y-%m-%d") for x in run_days[1:6]]
    assert old["evidence"]["skill"][0][1] == pytest.approx(day_ret / (8.0 * vol), abs=1e-6)
    assert old["evidence"]["skill"][0][2] is None  # no expected returns were stored
    json.dumps(old)

    # Without twenty days of returns before it a day has no volatility to be measured against, and is skipped
    short = pp.new_ledger("us", "USD", 10_000.0, d[5])
    pp.record_run(short, d[5], scores=scores[run_days[0]])
    pp.roll_forward(short, closes, rets, None, d[25])
    assert [r[0] for r in short["evidence"]["skill"]] == [x.strftime("%Y-%m-%d") for x in d[20:26]]


def test_a_beta_tilt_is_not_counted_as_skill_when_betas_are_stored():
    d, names, _, _, rng = _evidence_market(n_days=120)
    beta = pd.Series(rng.uniform(0.5, 1.5, len(names)), index=names)
    market = pd.Series(0.02 * np.sign(rng.standard_normal(len(d))), index=d)  # large market moves, up and down
    rets = pd.DataFrame(np.outer(market, beta) + 0.002 * rng.standard_normal((len(d), len(names))), index=d, columns=names)
    closes = 100.0 * (1.0 + rets).cumprod()
    score = (beta + 0.2 * rng.standard_normal(len(names))).round(4)  # a "signal" that is mostly beta
    plain = pp.new_ledger("us", "USD", 10_000.0, d[40])
    adjusted = pp.new_ledger("us", "USD", 10_000.0, d[40])
    for day in d[40:]:
        pp.roll_forward(plain, closes, rets, None, day)
        pp.roll_forward(adjusted, closes, rets, None, day)
        pp.record_run(plain, day, scores=score, expected_ic=0.02)
        pp.record_run(adjusted, day, scores=score, expected_ic=0.02, betas=2.0 * beta + 1.0)  # any scale will do
    raw = pd.Series({r[0]: r[5] for r in plain["evidence"]["skill"]})
    clean = pd.Series({r[0]: r[5] for r in adjusted["evidence"]["skill"]})
    mkt = market.copy()
    mkt.index = mkt.index.strftime("%Y-%m-%d")
    # Unadjusted, the score portfolio is a bet on the market's direction
    assert raw.corr(mkt.reindex(raw.index)) > 0.95
    # With the betas stored it carries no market exposure
    assert abs(clean.corr(mkt.reindex(clean.index))) < 0.3
    assert clean.abs().mean() < 0.2 * raw.abs().mean()
    assert set(adjusted["forecasts"][-1]["betas"]) == set(names)


def test_evidence_summary_reads_skill_active_return_and_under_predicted_risk():
    rng = np.random.default_rng(8)
    days = pd.bdate_range("2021-01-04", periods=1500)
    iso = [x.strftime("%Y-%m-%d") for x in days]
    annual = 8.0 * np.sqrt(252.0)

    def ledger_with(sharpe, assumed_sharpe, vol_ratio, info_ratio):
        led = pp.new_ledger("us", "USD", 10_000.0, days[0])
        z = sharpe / np.sqrt(252.0) + rng.standard_normal(len(days))  # daily return over its volatility
        x = np.clip(z / 8.0, -1.0, 1.0)
        led["evidence"]["skill"] = [
            [t, float(v), assumed_sharpe / annual, 21, 50, float(0.008 * 8.0 * v), 0.01] for t, v in zip(iso, x)
        ]
        led["evidence"]["z_total"] = [[t, float(v)] for t, v in zip(iso, vol_ratio * rng.standard_normal(len(days)))]
        led["evidence"]["z_active"] = [
            [t, float(v)] for t, v in zip(iso, info_ratio / np.sqrt(252.0) + rng.standard_normal(len(days)))
        ]
        return led

    skilled = pp.evidence_summary(ledger_with(2.0, 2.0, 1.4, 1.8))
    assert skilled["threshold"] == 20.0 and skilled["clip_sigmas"] == 8.0
    sk = skilled["skill"]
    assert sk["n"] == 1500 and sk["rejected"] and sk["status"] == "shown" and sk["e_value"] > 20.0
    assert sk["first_rejection"] is not None and sk["first_rejection"] <= iso[-1]
    assert 1.0 < sk["sharpe"] < 3.0 and sk["assumed_sharpe"] == pytest.approx(2.0, abs=1e-3)
    assert 0.0 < sk["sharpe_band"][0] <= 2.0 <= sk["sharpe_band"][1] < 4.5
    # 2 ln(20) / (daily Sharpe)^2 trading days: about 1.5 years for a Sharpe ratio of 2
    assert sk["years_to_decision"] == pytest.approx(2 * np.log(20.0) * 252.0 / 2.0 ** 2 / 252.0, rel=0.15)
    assert sk["mean_rank_ic"] == pytest.approx(0.01) and sk["mean_return_ann"] == pytest.approx(0.008 * 2.0 / np.sqrt(252.0) * 252.0, rel=0.6)
    # The account against its benchmark, and volatility 40% above the forecasts
    assert skilled["active"]["rejected"] and 0.8 < skilled["active"]["information_ratio"] < 2.8
    assert skilled["active"]["information_ratio_band"][0] > 0.0
    assert skilled["risk_total"]["rejected"] and skilled["risk_total"]["first_rejection"] < iso[400]
    assert not skilled["risk_active"]["rejected"] and skilled["risk_active"]["n"] == 1500

    # No skill where the forecasts claim a Sharpe ratio of 4: not shown, and the band falls short of the claim
    none = pp.evidence_summary(ledger_with(0.0, 4.0, 1.0, 0.0))
    assert not none["skill"]["rejected"] and none["skill"]["status"] == "short"
    assert none["skill"]["sharpe_band"][0] < 0.0 < none["skill"]["sharpe_band"][1] < 4.0
    assert not none["active"]["rejected"] and not none["risk_total"]["rejected"]
    # A modest claim is neither shown nor refuted by six years of noise
    assert pp.evidence_summary(ledger_with(0.0, 0.5, 1.0, 0.0))["skill"]["status"] == "open"

    # A new ledger has nothing to say, and says so; a few days give no band yet
    empty = pp.new_ledger("us", "USD", 10_000.0, days[0])
    card = pp.paper_scorecard(empty)
    assert card["evidence"]["skill"] == {"n": 0, "horizon": 21, "status": "open"}
    assert card["evidence"]["active"] == {"n": 0}
    assert card["evidence"]["risk_total"] == {"n": 0} and card["evidence"]["risk_active"] == {"n": 0}
    young = ledger_with(1.0, 1.0, 1.0, 0.0)
    for key in ("skill", "z_total", "z_active"):
        del young["evidence"][key][5:]
    few = pp.evidence_summary(young)
    assert few["skill"]["n"] == 5 and few["skill"]["sharpe_band"] is None and few["skill"]["status"] == "open"
    assert few["skill"]["years_to_decision"] == pytest.approx(2 * np.log(20.0), abs=0.05)  # 6 years at a Sharpe of 1
    json.dumps(card["evidence"])
    json.dumps(skilled)


def test_risk_evidence_is_recorded_on_invested_days_with_the_forecast_of_the_day_before():
    d = _dates(6)
    closes = pd.DataFrame({"AAA": [100.0, 100.0, 102.0, 101.0, 103.0, 103.0]}, index=d)
    rets = closes.pct_change()
    bench = pd.Series([0.0, 0.0, 0.01, 0.0, 0.01, 0.0], index=d)
    led = pp.new_ledger("us", "USD", 10_000.0, d[0])
    pp.set_pending_orders(led, _orders({"AAA": 100}, {"AAA": 100.0}), d[0])
    pp.record_run(led, d[0], held_vol_ann=0.0, held_te_ann=0.0)
    for i in range(1, 6):
        pp.roll_forward(led, closes, rets, bench, d[i])
        pp.record_run(led, d[i], held_vol_ann=0.16, held_te_ann=0.08)
    zt = dict((r[0], r[1]) for r in led["evidence"]["z_total"])
    za = dict((r[0], r[1]) for r in led["evidence"]["z_active"])
    # The fill day itself is not an invested day; the days after it are, each with the forecast made the day before
    assert list(zt) == [x.strftime("%Y-%m-%d") for x in d[2:6]]
    day_vol, day_te = 0.16 / np.sqrt(252.0), 0.08 / np.sqrt(252.0)
    hist = pp.history_frame(led)
    assert zt[d[2].strftime("%Y-%m-%d")] == pytest.approx(hist["ret"].loc[d[2]] / day_vol, abs=1e-4)
    assert za[d[4].strftime("%Y-%m-%d")] == pytest.approx((hist["ret"].loc[d[4]] - 0.01) / day_te, abs=1e-4)


def test_replay_gives_the_record_a_ledger_run_every_day_would_hold():
    d, names, rets, closes, rng = _evidence_market()
    run_days = list(d[30:100])
    scores = pd.DataFrame(rng.standard_normal((len(run_days), len(names))), index=run_days, columns=names).round(4)
    scores.iloc[3, 2] = np.nan  # a stock without a score on one day
    betas = pd.DataFrame(1.0 + 0.3 * rng.standard_normal((len(run_days), len(names))), index=run_days, columns=names)
    expected = 0.0003 * scores
    gappy = rets.copy()
    gappy.loc[run_days[10], names[:3]] = np.nan  # three stocks without a return on one day (a closed exchange)

    led = pp.new_ledger("us", "USD", 10_000.0, run_days[0])
    for day in run_days:
        pp.roll_forward(led, closes, gappy, None, day)
        pp.record_run(led, day, scores=scores.loc[day], betas=betas.loc[day], expected_returns=expected.loc[day])
    rows = led["evidence"]["skill"]

    out = pp.replay_evidence(scores, gappy.loc[: run_days[-1]], betas=betas, expected_returns=expected)
    obs = out["observations"]
    assert [x.strftime("%Y-%m-%d") for x in obs.index] == [r[0] for r in rows]
    for col, k, tol in (("x", 1, 2e-6), ("assumed", 2, 2e-6), ("ret", 5, 2e-8), ("rank_ic", 6, 2e-6)):
        assert obs[col].to_numpy() == pytest.approx(np.array([r[k] for r in rows], dtype=float), abs=tol)
    assert obs["n_forecasts"].tolist() == [r[3] for r in rows] and obs["n_names"].tolist() == [r[4] for r in rows]
    # ... and the same verdict as the ledger's own summary
    live, replayed = pp.evidence_summary(led)["skill"], out["skill"]
    assert replayed["n"] == live["n"] == len(run_days) - 1
    assert replayed["e_value"] == pytest.approx(live["e_value"], rel=1e-3)
    assert replayed["sharpe"] == pytest.approx(live["sharpe"], abs=2e-3)
    assert replayed["assumed_sharpe"] == pytest.approx(live["assumed_sharpe"], abs=2e-3)
    # The day's dispersion is the spread of returns over the stocks last scored
    day = run_days[20]
    assert obs.loc[day, "dispersion"] == pytest.approx(float(gappy.loc[day, names].std(ddof=1)))
    by = out["by_dispersion"]
    assert list(by.index) == [1, 2, 3, 4, 5] and int(by["n"].sum()) == len(obs)
    assert by["dispersion"].is_monotonic_increasing


def test_replay_shows_a_signal_that_works_on_calm_days_only():
    # Scores that rank the next day's returns when stocks move little, and rank them backwards when they move
    # far apart: the mean rank IC is positive, the money is lost on the wide days
    rng = np.random.default_rng(11)
    d = pd.bdate_range("2023-01-02", periods=420)
    names = [f"S{i:02d}" for i in range(20)]
    wide = rng.random(len(d)) < 0.2
    scale = np.where(wide, 0.04, 0.008)
    rets = pd.DataFrame(scale[:, None] * rng.standard_normal((len(d), len(names))), index=d, columns=names)
    sign = pd.Series(np.where(wide, -1.0, 1.0), index=d)
    tomorrow = rets.shift(-1).mul(sign.shift(-1), axis=0)
    scores = (tomorrow / tomorrow.std(axis=1).to_numpy()[:, None] + 2.0 * rng.standard_normal(rets.shape)).iloc[60:-1]
    out = pp.replay_evidence(scores, rets, horizon=1)
    obs, by = out["observations"], out["by_dispersion"]
    assert len(obs) == len(scores) and out["skill"]["horizon"] == 1
    assert obs["rank_ic"].mean() > 0.1  # four days in five are ranked correctly
    assert by.loc[1, "ret"] > 0.0 and by.loc[5, "ret"] < 0.0 and by.loc[5, "rank_ic"] < 0.0
    assert obs["ret"].mean() < 0.0 and out["skill"]["sharpe"] < 0.0  # and yet the scores lose money
    assert not out["skill"]["rejected"] and out["skill"]["e_value"] < 1.0

    # No scores, no observations
    empty = pp.replay_evidence(scores.iloc[:0], rets)
    assert empty["observations"].empty and empty["skill"]["n"] == 0 and empty["by_dispersion"].empty
