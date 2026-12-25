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
