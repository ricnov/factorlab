"""
Daily alpha example: reachable long-only limits, sceptical IC calibration, broker commissions with a
minimum per order, the Treynor-Black sizing guide and the paper portfolio carried from run to run.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.data import EUROZONE_LARGE_CAP, US_SECTOR_LEADERS_50

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
US_SUBSET = ("AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE", "LIN", "PLD")
RUN_DAYS = ("2026-12-09", "2026-12-10", "2026-12-11")


@pytest.fixture(scope="module")
def daily_runner():
    spec = importlib.util.spec_from_file_location("daily_alpha_forecast_and_portfolio", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_forecast_and_portfolio"] = module
    spec.loader.exec_module(module)
    return module


def _run(daily_runner, day, report_dir, **kwargs):
    yahoo = daily_runner.build_offline_yahoo("us_50", seed=7, today=day, split_tickers={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50",
            tickers=US_SUBSET,
            start="2024-01-02",
            as_of=day,
            portfolio_mode="long_only",
            capital=50_000.0,
            yf_module=yahoo,
            report_dir=str(report_dir),
            n_boot=40,
            verbose=False,
            **kwargs,
        )


@pytest.fixture(scope="module")
def paper_runs(daily_runner, tmp_path_factory):
    """Three successive daily runs that share one report folder and its paper-portfolio ledger."""
    report_dir = tmp_path_factory.mktemp("paper_report")
    outs, ledgers = [], []
    for day in RUN_DAYS:
        outs.append(_run(daily_runner, day, report_dir, paper=True))
        ledgers.append(json.loads((report_dir / "paper_portfolio.json").read_text(encoding="utf-8")))
    return report_dir, outs, ledgers


@pytest.fixture(scope="module")
def literature_run(daily_runner, tmp_path_factory):
    return _run(daily_runner, RUN_DAYS[-1], tmp_path_factory.mktemp("literature_report"), ic_prior="literature")


# ---------------------------------------------------------------------------
# 1. Paper portfolio carried from run to run
# ---------------------------------------------------------------------------


def test_paper_portfolio_fills_previous_orders_and_starts_each_run_from_its_positions(paper_runs):
    report_dir, outs, ledgers = paper_runs
    first, second, third = outs

    # Day 1: a new ledger in cash; the orders wait for the next close
    assert first["paper"]["created"] is True and ledgers[0]["positions"] == {}
    orders_1 = first["blotter"]["blotter"]
    orders_1 = orders_1[orders_1["action"] != "HOLD"]
    assert len(orders_1) >= 3 and len(ledgers[0]["pending_orders"]) == len(orders_1)
    assert first["blotter"]["summary"]["cash_before"] == pytest.approx(50_000.0)
    assert "paper portfolio ledger" in first["blotter"]["summary"]["capital_source"]
    assert "paper portfolio ledger" in first["blotter"]["summary"]["cash_source"]
    assert ledgers[0]["simulated"] is True and ledgers[0]["portfolio_mode"] == "long_only"

    # Day 2: yesterday's orders are filled at today's close, not at yesterday's prices
    roll_2 = second["paper"]["roll"]
    assert second["paper"]["created"] is False and roll_2["n_days"] == 1
    assert len(roll_2["fills"]) == len(orders_1)
    close_2 = second["panel"]["raw_close"].xs(pd.Timestamp(RUN_DAYS[1]), level=0)
    for fill in roll_2["fills"]:
        assert fill["price"] == pytest.approx(float(close_2[fill["ticker"]]), abs=1e-3)
        assert fill["decision_date"] == RUN_DAYS[0] and fill["cost"] >= 1.0  # at least the minimum commission
    assert ledgers[1]["benchmark_start_date"] == RUN_DAYS[1]
    # The run starts from the ledger: the order sheet's current shares are the ledger's positions
    held_2 = pd.Series(ledgers[1]["positions"], dtype=float)
    blot_2 = second["blotter"]["blotter"]
    assert (blot_2.loc[held_2.index, "current_shares"].astype(float) == held_2).all()
    nav_2 = float(ledgers[1]["cash"]) + float((held_2 * close_2.reindex(held_2.index)).sum())
    assert ledgers[1]["history"][-1]["nav"] == pytest.approx(nav_2, abs=0.01)
    assert second["blotter"]["summary"]["capital"] == pytest.approx(nav_2, abs=0.01)
    assert second["blotter"]["summary"]["cash_before"] == pytest.approx(float(ledgers[1]["cash"]), abs=0.01)

    # Day 3: one more day marked; the benchmark account and the risk forecast of the holdings are in the row
    assert third["paper"]["roll"]["n_days"] == 1 and len(ledgers[2]["history"]) == 3
    row_3 = ledgers[2]["history"][-1]
    assert row_3["bench_ret"] is not None and row_3["pred_vol_ann"] > 0.02 and row_3["pred_te_ann"] > 0.0
    assert ledgers[2]["benchmark_nav"] == pytest.approx(50_000.0 * (1.0 + row_3["bench_ret"]), rel=1e-9)
    assert all(h["cash"] >= -1e-6 for h in ledgers[2]["history"])  # a cash account never overspends
    assert [f["date"] for f in ledgers[2]["forecasts"]] == list(RUN_DAYS)

    card = third["paper"]["scorecard"]
    assert card["n_invested_days"] == 1 and card["enough_history"] is False
    assert card["nav"] == pytest.approx(row_3["nav"], abs=0.01)
    assert card["total_costs"] > 0.0 and card["forecast_ic"]["5"]["n_forecasts"] == 0

    # Report: section, files and machine-readable block
    paths = third["paths"]
    assert Path(paths["paper_ledger"]) == report_dir / "paper_portfolio.json"
    hist_csv = pd.read_csv(paths["paper_history_csv"])
    assert list(hist_csv["date"]) == list(RUN_DAYS)
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "Paper Portfolio (hypothetical, carried from run to run)" in html
    md = Path(paths["whats_new_md"]).read_text(encoding="utf-8")
    assert "Paper portfolio (since 2026-12-09)" in md and "invested day(s) of the 60 needed" in md
    payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert payload["paper_portfolio"]["nav"] == pytest.approx(card["nav"]) and payload["paper_portfolio"]["started_this_run"] is False
    assert payload["commission"]["min_commission"] == pytest.approx(1.0) and payload["calibration"]["ic_prior"] == "sceptical"


def test_paper_cannot_be_combined_with_a_holdings_file(daily_runner, tmp_path):
    with pytest.raises(ValueError, match="holdings"):
        daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50", paper=True, holdings_path=str(tmp_path / "h.csv"), report_dir=str(tmp_path)
        )
    with pytest.raises(ValueError, match="ic_prior"):
        daily_runner.run_daily_alpha_forecast_and_portfolio(market="us_50", ic_prior="optimistic")
    with pytest.raises(ValueError, match="min_commission"):
        daily_runner.run_daily_alpha_forecast_and_portfolio(market="us_50", min_commission=-1.0)


# ---------------------------------------------------------------------------
# 2. Forecast calibration: the size of a forecast follows the signal's own record
# ---------------------------------------------------------------------------


def test_sceptical_prior_shrinks_toward_zero_and_never_floors_a_forecast(daily_runner, paper_runs, literature_run):
    _, outs, _ = paper_runs
    scept = outs[-1]["forecasts"]
    lit = literature_run["forecasts"]
    assert scept["ic_prior"] == "sceptical" and lit["ic_prior"] == "literature"
    for key in (5, 21, 63, "composite_21"):
        s_rec, l_rec = scept["ic_calibration"][key], lit["ic_calibration"][key]
        # Same data, same measured IC; only the belief it is shrunk toward differs
        assert s_rec["raw_ic"] == pytest.approx(l_rec["raw_ic"]) and s_rec["prior_ic"] == 0.0 and l_rec["prior_ic"] > 0.0
        assert 0.0 < s_rec["evidence_weight"] < 1.0
        assert s_rec["shrunk_ic"] == pytest.approx(s_rec["evidence_weight"] * s_rec["raw_ic"], abs=1e-9)
        used_s = scept["effective_ic_by_horizon"][str(key)]
        used_l = lit["effective_ic_by_horizon"][str(key)]
        assert used_s == pytest.approx(max(s_rec["shrunk_ic"], 0.0)) and used_l >= max(used_s, 0.005)
    ft = scept["forecast_table"]
    ic21, ic_comp = scept["effective_ic_by_horizon"]["21"], scept["effective_ic_by_horizon"]["composite_21"]
    if ic21 == 0.0 and ic_comp == 0.0:
        # No measured skill: no forecast, the ranking falls back on the score, the target is the no-view portfolio
        assert (ft["exp_active_21d_pct"] == 0.0).all()
        assert ft["alpha_composite"].is_monotonic_decreasing
        port = outs[-1]["portfolio"]
        assert port["exp_portfolio_active_21d_pct"] == pytest.approx(0.0, abs=1e-12)
        assert outs[-1]["sizing"]["share_of_account"] == 0.0
    else:
        assert float(ft["exp_active_21d_pct"].abs().max()) > 0.0
    # The literature prior always forecasts
    assert float(lit["forecast_table"]["exp_active_21d_pct"].abs().max()) > 0.0

    # Direct check of the shrinkage on a signal with real skill and on its mirror image
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2024-01-01", periods=260)
    names = [f"S{i:02d}" for i in range(30)]
    idx = pd.MultiIndex.from_product([dates, names])
    score = pd.Series(rng.normal(size=len(idx)), index=idx)
    fwd = 0.05 * score + pd.Series(rng.normal(size=len(idx)), index=idx)
    good = daily_runner._shrunk_oos_ic(score, fwd, horizon=5, prior_ic=0.0)
    bad = daily_runner._shrunk_oos_ic(-score, fwd, horizon=5, prior_ic=0.0)
    assert 0.0 < good["shrunk_ic"] < good["raw_ic"] and good["ic_t"] > 2.0
    assert bad["shrunk_ic"] == pytest.approx(-good["shrunk_ic"]) and bad["shrunk_ic"] < 0.0
    assert daily_runner._shrunk_oos_ic(-score, fwd, horizon=5, prior_ic=0.03)["shrunk_ic"] > bad["shrunk_ic"]


# ---------------------------------------------------------------------------
# 3. Long-only: limits the caps can meet, forecasts that keep their say
# ---------------------------------------------------------------------------


def test_long_only_limits_are_reachable_and_the_tilt_follows_the_forecasts(literature_run):
    port = literature_run["portfolio"]
    diag = port["primary_diagnostics"]
    assert diag["status"] == "optimal" and not diag["relaxed"]
    assert port["gp_diagnostics"]["status"] == "optimal" and port["cmvo_diagnostics"]["status"] == "optimal"
    no_view = port["long_only_no_view"]
    lo, hi = no_view["beta_band"]
    # The band holds +/-0.25 around the exposure of the no-view portfolio and never shrinks the usual +/-0.25
    assert lo <= min(-0.25, no_view["beta_exposure"] - 0.25) + 1e-9 and hi >= max(0.25, no_view["beta_exposure"] + 0.25) - 1e-9
    assert lo - 1e-6 <= port["market_exposure"]["style_beta_z"] <= hi + 1e-6
    w = port["target_weights"]
    assert float(w.min()) >= -1e-9 and float(w.sum()) == pytest.approx(1.0, abs=1e-6)
    # What the forecasts add to the no-view portfolio leans toward the stocks they favour
    ft = literature_run["forecasts"]["forecast_table"]
    tilt = (w - no_view["weights"].reindex(w.index).fillna(0.0)).reindex(ft.index)
    assert float(tilt.abs().sum()) > 1e-4
    assert float((tilt * ft["exp_active_21d_pct"]).sum()) > 0.0
    # Expected active return is measured on active weights
    active = (w - port["benchmark_weights"]).reindex(ft.index)
    assert port["exp_portfolio_active_21d_pct"] == pytest.approx(float((active * ft["exp_active_21d_pct"]).sum()), abs=1e-9)


# ---------------------------------------------------------------------------
# 4. Broker commission with a minimum per order
# ---------------------------------------------------------------------------


def _five_stock_inputs(weights):
    names = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    ft = pd.DataFrame(
        {
            "company": names,
            "sector": ["Tech", "Health", "Energy", "Financials", "Utilities"],
            "country": "US",
            "exchange": "NYSE",
            "price": [20.0, 35.0, 50.0, 80.0, 125.0],
            "sell_cost_bps": 8.5,  # 5 bps commission + 3.5 bps half-spread
            "ftt_bps": 0.0,
            "exp_active_21d_pct": [0.6, 0.3, 0.1, -0.2, -0.5],
            "alpha_composite": [1.5, 0.8, 0.2, -0.6, -1.4],
            "rank": [1, 2, 3, 4, 5],
        },
        index=pd.Index(names, name="ticker"),
    )
    port = {"target_weights": pd.Series(weights, index=names), "benchmark_weights": pd.Series(0.2, index=names)}
    return ft, port, pd.Series(0.0, index=names)


def test_minimum_commission_enters_costs_cash_budget_and_the_smallest_order(daily_runner):
    us_rate, us_min = daily_runner.resolve_commission(US_SECTOR_LEADERS_50)
    ez_rate, ez_min = daily_runner.resolve_commission(EUROZONE_LARGE_CAP)
    assert (us_rate, us_min) == (pytest.approx(0.0002), 1.0) and (ez_rate, ez_min) == (pytest.approx(0.0005), 3.0)
    assert daily_runner.resolve_commission(EUROZONE_LARGE_CAP, 19.0, 2.95) == (pytest.approx(0.0019), 2.95)
    with pytest.raises(ValueError, match="commission_bps"):
        daily_runner.resolve_commission(US_SECTOR_LEADERS_50, commission_bps=-1.0)

    ft, port, zero = _five_stock_inputs([0.2] * 5)
    build = daily_runner.build_holdings_and_order_blotter
    plain = build(ft, port, zero, zero, capital=2_500.0, commission_rate=0.0005)
    charged = build(ft, port, zero, zero, capital=2_500.0, commission_rate=0.0005, min_commission=3.0)
    ps, cs = plain["summary"], charged["summary"]
    n_orders = cs["n_buys"]
    assert n_orders == 5 and ps["total_commission"] == pytest.approx(0.0005 * ps["gross_traded_notional"])
    # 5 bps on a 500 order is 0.25: every order pays the 3.00 minimum instead
    assert cs["total_commission"] == pytest.approx(3.0 * n_orders) and cs["min_commission"] == 3.0
    assert cs["total_execution_cost"] == pytest.approx(
        3.0 * n_orders + 0.00035 * cs["gross_traded_notional"], abs=1e-6
    )
    assert cs["invested_notional"] + cs["total_execution_cost"] <= 2_500.0 + 1e-6 and cs["cash_after"] >= -1e-6
    assert cs["cash_after"] == pytest.approx(2_500.0 - cs["invested_notional"] - cs["total_execution_cost"], abs=1e-6)
    # No order is sent on which the minimum commission is more than 1% of the value
    assert ps["min_order_value"] == pytest.approx(12.5) and cs["min_order_value"] == pytest.approx(300.0)
    small, port_small, _ = _five_stock_inputs([0.60, 0.25, 0.05, 0.05, 0.05])
    thin = build(small, port_small, zero, zero, capital=2_500.0, commission_rate=0.0005, min_commission=3.0)
    traded = thin["blotter"][thin["blotter"]["action"] != "HOLD"]
    assert (traded["trade_value"].abs() >= 300.0 - 1e-9).all() and set(traded.index) <= {"AAA", "BBB"}
    # An explicit --min-order still overrides the rule
    forced = build(small, port_small, zero, zero, capital=2_500.0, commission_rate=0.0005, min_commission=3.0, min_order=50.0)
    assert forced["summary"]["min_order_value"] == pytest.approx(50.0)
    assert forced["summary"]["cash_after"] >= -1e-6

    # The alpha hurdle of the no-trade band counts both minimum commissions of the round trip
    prices = ft["price"]
    held = pd.Series({"AAA": 50.0, "BBB": 57.0, "CCC": 40.0, "DDD": 25.0, "EEE": 16.0})  # 1,000 / 1,995 / 2,000 / 2,000 / 2,000
    nav = float((held * prices).sum()) + 5.0
    w_now = held * prices / nav
    target = w_now.copy()
    target["AAA"] += 0.05
    target["EEE"] -= 0.05
    port_rot = {"target_weights": target, "benchmark_weights": pd.Series(0.2, index=ft.index)}
    free = build(ft, port_rot, held, w_now, capital=nav, no_trade_band=0.001, commission_rate=0.0005)
    costly = build(ft, port_rot, held, w_now, capital=nav, no_trade_band=0.001, commission_rate=0.0005, min_commission=25.0, min_order=10.0)
    assert free["summary"]["n_buys"] == 1 and free["summary"]["n_sells"] == 1
    assert costly["summary"]["n_buys"] == 0 and costly["summary"]["n_sells"] == 0
    assert costly["summary"]["n_band_skipped"] == 2


def test_commission_rate_rebuilds_the_panel_costs(daily_runner):
    idx = pd.MultiIndex.from_product([pd.bdate_range("2026-12-01", periods=2), ["AAA", "BBB"]])
    panel = pd.DataFrame({"half_spread": 0.0003, "ftt_rate": [0.0, 0.004, 0.0, 0.004]}, index=idx)
    daily_runner.apply_commission_rate(panel, 0.0019)
    assert np.allclose(panel["sell_cost"], 0.0022) and np.allclose(panel["buy_cost"], [0.0022, 0.0062, 0.0022, 0.0062])


# ---------------------------------------------------------------------------
# 5. Sizing guide
# ---------------------------------------------------------------------------


def _sizing_inputs(alpha_ann_pct, te, beta=1.0, mode="long_only", rt_cost_bps=0.0):
    names = ["AAA", "BBB"]
    ft = pd.DataFrame({"roundtrip_cost_bps": rt_cost_bps}, index=names)
    port = {
        "portfolio_mode": mode,
        "target_weights": pd.Series([0.5, 0.5], index=names),
        "predicted_te_ann": te,
        "exp_portfolio_active_ann_pct": alpha_ann_pct,
        "market_exposure": {"benchmark_vol_ann": 0.16, "portfolio_market_beta": beta},
    }
    return port, ft


def test_treynor_black_share_of_the_account(daily_runner):
    guide = daily_runner.evidence_based_allocation
    erp_over_var = daily_runner.ASSUMED_ERP_ANNUAL / 0.16**2
    # 0.5% of active return on 10% of residual risk: a share well under the whole account
    small = guide(*_sizing_inputs(0.5, 0.10))
    assert small["share_of_account"] == pytest.approx((0.005 / 0.01) / erp_over_var) and 0.2 < small["share_of_account"] < 0.4
    assert small["information_ratio"] == pytest.approx(0.05)
    # The same forecast on a quarter of the risk earns the whole account (the share is capped at 1)
    assert guide(*_sizing_inputs(0.5, 0.025))["share_of_account"] == 1.0
    # No expected active return after costs: the index fund
    assert guide(*_sizing_inputs(0.0, 0.10))["share_of_account"] == 0.0
    costly = guide(*_sizing_inputs(0.5, 0.10, rt_cost_bps=60.0))
    assert costly["alpha_net_ann"] == pytest.approx(-0.001) and costly["share_of_account"] == 0.0
    # A measured turnover replaces the assumed 100% a year
    half = guide(*_sizing_inputs(0.5, 0.10, rt_cost_bps=60.0), turnover_one_way_ann=0.5)
    assert half["cost_drag_ann"] == pytest.approx(0.003) and half["turnover_source"] == "paper portfolio"
    # Beta away from 1: the market part of the tracking error is not residual risk
    tilted = guide(*_sizing_inputs(0.5, 0.10, beta=0.8))
    resid_var = 0.10**2 - (0.2 * 0.16) ** 2
    w0 = (0.005 / resid_var) / erp_over_var
    assert tilted["residual_vol_ann"] == pytest.approx(np.sqrt(resid_var))
    assert tilted["share_of_account"] == pytest.approx(w0 / (1.0 + 0.2 * w0))
    assert guide(*_sizing_inputs(1.0, 0.05, mode="market_neutral"))["available"] is False
