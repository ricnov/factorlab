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
from factorlab.research import paper_portfolio as paper_ledger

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

    # Evidence that may be read every day: each day is scored against the forecasts stored before it (market
    # betas and forecast returns are stored beside the scores), an invested day against the risk predicted for it
    first_fc = ledgers[0]["forecasts"][0]
    assert ledgers[0]["evidence"]["skill"] == [] and set(first_fc["betas"]) <= set(US_SUBSET)
    assert set(first_fc["expected_returns"]) == set(first_fc["scores"])
    assert [r[0] for r in ledgers[1]["evidence"]["skill"]] == [RUN_DAYS[1]]
    rows = ledgers[2]["evidence"]["skill"]
    assert [(r[0], r[3]) for r in rows] == [(RUN_DAYS[1], 1), (RUN_DAYS[2], 2)]
    assert all(-1.0 <= r[1] <= 1.0 and r[4] == len(US_SUBSET) and -1.0 <= r[6] <= 1.0 for r in rows)
    # The first observation, by hand: the beta-neutral portfolio of the first run's scores, its return on the
    # second day over eight times its volatility in the 63 days before
    weights = paper_ledger.score_portfolio_weights(pd.Series(first_fc["scores"]), pd.Series(first_fc["betas"]))
    rets = second["panel"]["ret"].unstack(level=1)
    day_pos = rets.index.get_loc(pd.Timestamp(RUN_DAYS[1]))
    vol = float((rets.iloc[day_pos - 63: day_pos][weights.index].fillna(0.0) @ weights).std(ddof=1))
    day_ret = float((weights * rets.iloc[day_pos][weights.index]).sum())
    assert rows[0][5] == pytest.approx(day_ret, abs=1e-7) and rows[0][1] == pytest.approx(day_ret / (8.0 * vol), abs=1e-5)
    claimed = float((weights * pd.Series(first_fc["expected_returns"])).sum()) / (8.0 * vol)
    assert rows[0][2] == pytest.approx(claimed, abs=1e-5) and claimed >= 0.0
    assert [r[0] for r in ledgers[2]["evidence"]["z_total"]] == [RUN_DAYS[2]]
    assert [r[0] for r in ledgers[2]["evidence"]["z_active"]] == [RUN_DAYS[2]]
    skill = card["evidence"]["skill"]
    assert skill["n"] == 2 and skill["status"] == "open" and not skill["rejected"]
    assert skill["sharpe_band"] is None  # two days settle nothing
    assert 0.5 < skill["e_value"] < 2.0 and card["evidence"]["risk_total"]["n"] == 1 and card["evidence"]["active"]["n"] == 1
    assert "Forecast check: evidence of skill so far" in md and "may be read every day" in md
    assert "Evidence that the forecasts earn a return (decided at 20 to 1; valid under daily reading)" in html
    assert "Evidence that the account beats its benchmark" in html
    assert payload["paper_portfolio"]["evidence"]["skill"]["n"] == 2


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


# ---------------------------------------------------------------------------
# 6. Long-only bar that follows the evidence, and the standard error behind it
# ---------------------------------------------------------------------------


def _bundle_with_scores(run, ic_used, ic_se, evidence_weight, low=("AAPL", "XOM")):
    """The run's forecasts with hand-set scores: two clear laggards, the rest ranked above zero."""
    fc = dict(run["forecasts"])
    ft = fc["forecast_table"].copy()
    names = sorted(ft.index)
    high = [t for t in names if t not in low]
    z = pd.Series(np.linspace(1.5, 0.2, len(high)), index=high)
    for i, t in enumerate(low):
        z.loc[t] = -2.0 + 0.2 * i
    z = z.reindex(ft.index)
    for col in ("alpha_composite", "alpha_5d", "alpha_21d", "alpha_63d"):
        ft[col] = z
    ft["alpha_disagreement"] = 0.5
    ft["exp_active_21d_pct"] = 0.10 * z
    fc["forecast_table"] = ft
    fc["effective_ic_21d"] = ic_used
    cal = {k: dict(v) for k, v in fc["ic_calibration"].items()}
    cal["composite_21"].update({"ic_se": ic_se, "evidence_weight": evidence_weight})
    fc["ic_calibration"] = cal
    return fc


def _rebuild(daily_runner, run, forecasts, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return daily_runner.construct_optimal_portfolios(
            run["panel"],
            forecasts,
            run["risk"],
            daily_runner.get_market(run["market"]),
            run["latest_date"],
            portfolio_mode="long_only",
            capital=50_000.0,
            **kwargs,
        )


def test_forecast_t_ratio_is_bounded_by_the_record_of_the_signal(daily_runner):
    names = [f"S{i}" for i in range(9)]
    z = pd.Series(np.linspace(-2.0, 2.0, 9), index=names)
    ft = pd.DataFrame({"alpha_composite": z, "alpha_disagreement": 0.5})
    bundle = {
        "forecast_table": ft,
        "effective_ic_21d": 0.03,
        "ic_calibration": {"composite_21": {"ic_se": 0.02, "evidence_weight": 0.5}},
    }
    t = daily_runner.forecast_t_ratio(bundle)
    s_post = np.sqrt(0.5) * 0.02
    assert t.loc["S8"] == pytest.approx(0.03 * 2.0 / np.sqrt(4.0 * s_post**2 + 0.03**2 * 0.25))
    # Odd in the score, rising with it, and never beyond the t-ratio of the IC itself
    assert np.allclose(t.to_numpy(), -t.to_numpy()[::-1]) and t.is_monotonic_increasing
    assert float(t.abs().max()) < 0.03 / s_post
    # More disagreement among the models, less certainty about a forecast
    ft_wide = ft.assign(alpha_disagreement=1.5)
    assert abs(daily_runner.forecast_t_ratio({**bundle, "forecast_table": ft_wide}).loc["S8"]) < abs(t.loc["S8"])
    # No record, or no skill in it: no forecast stands apart from zero
    for change in (
        {"effective_ic_21d": 0.0},
        {"ic_calibration": {"composite_21": {"ic_se": float("nan"), "evidence_weight": 0.0}}},
        {"ic_calibration": {}},
    ):
        assert (daily_runner.forecast_t_ratio({**bundle, **change}) == 0.0).all()


def test_long_only_bar_follows_the_evidence(daily_runner, paper_runs, literature_run):
    low = ["AAPL", "XOM"]
    strong = _bundle_with_scores(literature_run, ic_used=0.05, ic_se=0.01, evidence_weight=0.9)
    weak = _bundle_with_scores(literature_run, ic_used=0.005, ic_se=0.02, evidence_weight=0.5)

    by_sign = _rebuild(daily_runner, literature_run, strong, long_only_guard="sign")
    g_sign = by_sign["long_only_guard"]
    assert g_sign["rule"] == "sign" and g_sign["applied"] and g_sign["barred"] == low
    assert float(by_sign["target_weights"].reindex(low).abs().sum()) == pytest.approx(0.0, abs=1e-9)

    # A strong record: the same two laggards are more than one standard error below zero
    by_evidence = _rebuild(daily_runner, literature_run, strong, long_only_guard="evidence")
    g_ev = by_evidence["long_only_guard"]
    assert g_ev["rule"] == "evidence" and g_ev["barred"] == low and g_ev["lowest_t_ratio"] < -1.0
    assert 0.0 < g_ev["barred_benchmark_weight"] < 1.0
    assert np.allclose(by_evidence["target_weights"], by_sign["target_weights"].reindex(by_evidence["target_weights"].index), atol=1e-6)

    # A weak record: the sign of a forecast is not evidence, so nothing is barred and the optimizer decides
    weak_sign = _rebuild(daily_runner, literature_run, weak, long_only_guard="sign")
    weak_evidence = _rebuild(daily_runner, literature_run, weak, long_only_guard="evidence")
    weak_off = _rebuild(daily_runner, literature_run, weak, long_only_guard="off")
    assert weak_sign["long_only_guard"]["barred"] == low
    assert weak_evidence["long_only_guard"]["barred"] == [] and -1.0 < weak_evidence["long_only_guard"]["lowest_t_ratio"] < 0.0
    assert weak_off["long_only_guard"]["n_barred"] == 0 and not weak_off["long_only_guard"]["applied"]
    assert np.allclose(weak_evidence["target_weights"], weak_off["target_weights"].reindex(weak_evidence["target_weights"].index), atol=1e-8)
    # Without the bar the portfolio stays at least as close to the benchmark as with it
    assert weak_off["predicted_te_ann"] <= weak_sign["predicted_te_ann"] + 1e-6
    for port in (by_sign, by_evidence, weak_sign, weak_evidence, weak_off):
        assert port["primary_diagnostics"]["status"] == "optimal" and not port["primary_diagnostics"]["relaxed"]

    with pytest.raises(ValueError, match="long_only_guard"):
        _rebuild(daily_runner, literature_run, strong, long_only_guard="always")
    with pytest.raises(ValueError, match="long_only_guard"):
        daily_runner.run_daily_alpha_forecast_and_portfolio(market="us_50", long_only_guard="always")

    # The daily run uses the evidence rule, reports it and writes each forecast's t-ratio
    report_dir, outs, _ = paper_runs
    assert outs[-1]["portfolio"]["long_only_guard"]["rule"] == "evidence"
    latest = json.loads((report_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["long_only_guard"]["rule"] == "evidence" and "n_barred" in latest["long_only_guard"]
    assert "Long-only bar (evidence rule)" in (report_dir / "whats_new.md").read_text(encoding="utf-8")
    csv = pd.read_csv(report_dir / "latest_forecasts.csv", index_col=0)
    assert "forecast_t" in csv.columns
    bound = outs[-1]["forecasts"]["effective_ic_21d"]
    assert (csv["forecast_t"] == 0.0).all() if bound == 0.0 else float(csv["forecast_t"].abs().max()) > 0.0


def test_ic_standard_error_counts_overlapping_returns_in_full(daily_runner):
    se = daily_runner.mean_ic_standard_error
    rng = np.random.default_rng(3)
    n_days, n_names, h = 900, 40, 21
    shocks = rng.normal(size=(n_days + h, n_names))
    score = np.empty((n_days, n_names))
    score[0] = rng.normal(size=n_names)
    for t in range(1, n_days):
        score[t] = 0.98 * score[t - 1] + np.sqrt(1.0 - 0.98**2) * rng.normal(size=n_names)
    csum = np.cumsum(shocks, axis=0)
    fwd = csum[h : h + n_days] - csum[:n_days]
    sc = score - score.mean(axis=1, keepdims=True)
    fw = fwd - fwd.mean(axis=1, keepdims=True)
    ic = (sc * fw).sum(axis=1) / np.sqrt((sc**2).sum(axis=1) * (fw**2).sum(axis=1))
    # The series is a moving average of order h - 1: its error is several times the one of independent draws
    naive = float(np.std(ic) / np.sqrt(n_days))
    assert se(ic, h) > 2.5 * naive
    # Bartlett weights alone (the estimate before) fall short of it
    c = ic - ic.mean()
    g0 = float(c @ c / n_days)
    bartlett = g0 + sum(2.0 * (1.0 - k / h) * float(c[k:] @ c[:-k] / n_days) for k in range(1, h))
    assert se(ic, h) >= np.sqrt(max(bartlett, 0.25 * g0) / n_days) - 1e-15
    assert se(ic, h) > 1.05 * np.sqrt(bartlett / n_days)
    # Independent draws: the plain standard error, within sampling noise, and never under half of it
    iid = rng.normal(scale=0.15, size=n_days)
    assert 0.5 * np.std(iid) / np.sqrt(n_days) <= se(iid, 1) <= 1.3 * np.std(iid) / np.sqrt(n_days)
    assert np.isnan(se([0.1], 5)) and np.isnan(se([], 5))


def test_euro_risk_free_fallback_needs_a_month_of_fund_returns(daily_runner):
    class NoEcb:
        def risk_free_rate(self, **_kwargs):
            raise RuntimeError("no answer")

    dates = pd.bdate_range("2023-01-02", periods=120)
    fund = EUROZONE_LARGE_CAP.risk_free_fallback_fund
    # A fund quoted to the cent that accrues 1.9% a year: single daily returns are steps, not a rate
    price = np.round(100.0 * (1.0 + 0.019) ** (np.arange(len(dates)) / 252.0), 2)
    adj = pd.DataFrame({fund: price}, index=dates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate, source = daily_runner._causal_risk_free_rate(EUROZONE_LARGE_CAP, adj, adj, dates, simulated=False, ecb=NoEcb())
    assert "fallback" in source
    default = float(EUROZONE_LARGE_CAP.risk_free_default)
    # The first month stands on the market's default rate, then the accrual of the fund takes over
    assert np.allclose(rate.iloc[:21], default)
    assert rate.iloc[21:].between(0.005, 0.035).all()
    assert rate.iloc[-1] == pytest.approx(0.019, abs=0.004)


# ---------------------------------------------------------------------------
# 7. The daily check replayed on the out-of-sample history of the composite score
# ---------------------------------------------------------------------------


def test_history_check_scores_the_walk_forward_composite_as_the_ledger_scores_a_live_day(daily_runner, paper_runs):
    _, outs, _ = paper_runs
    out = outs[2]
    hist = out["forecasts"]["history_evidence"]
    skill = hist["skill"]
    assert skill["n"] >= daily_runner.HISTORY_EVIDENCE_MIN_DAYS and skill["horizon"] == 21
    assert skill["to"] == RUN_DAYS[2] and skill["status"] in ("open", "short", "shown")

    # The same record, rebuilt here from what the run returns: the composite score on the days the walk-forward
    # models were live, inside the universe, with the betas of the risk stage and the returns of the panel
    combs, risk = out["alphas"]["combinations"], out["risk"]
    live = out["alphas"]["in_universe"] & combs["wf_cost_sdf_21d"].notna()
    scores = combs["alpha_composite"].where(live).unstack(level=1).sort_index()
    scores = scores.loc[scores.notna().sum(axis=1) >= 5]
    returns = out["panel"]["ret"].unstack(level=1).sort_index()
    betas = risk["risk_panel"]["beta"].unstack(level=1).sort_index().reindex(scores.index)
    rebuilt = paper_ledger.replay_evidence(scores, returns, betas=betas)
    obs = rebuilt["observations"]
    assert skill["n"] == len(obs) == len(scores) - 1 and skill["from"] == str(obs.index[0].date())
    assert skill["e_value"] == pytest.approx(rebuilt["skill"]["e_value"], rel=1e-6)
    assert skill["sharpe"] == pytest.approx(rebuilt["skill"]["sharpe"], abs=1e-9)
    assert skill["mean_rank_ic"] == pytest.approx(float(obs["rank_ic"].mean()), abs=1e-5)
    # The claim is that of forecasts of today's size: a sceptical run that found no skill claims next to nothing
    assert skill["assumed_sharpe"] is not None and rebuilt["skill"]["assumed_sharpe"] is None
    assert 0.0 <= skill["assumed_sharpe"] < 1.5

    # The last day by hand: the 21 score vectors before it, each a beta-neutral portfolio, on that day's returns
    day = obs.index[-1]
    pos = scores.index.get_loc(day)
    day_returns = returns.loc[day]
    earned = []
    for k in range(pos - 21, pos):
        vector = scores.iloc[k].dropna().round(4)
        weights = paper_ledger.score_portfolio_weights(vector, betas.iloc[k].reindex(vector.index).round(3))
        earned.append(float((weights * day_returns.reindex(weights.index).fillna(0.0)).sum()))
    assert int(obs["n_forecasts"].iloc[-1]) == 21
    assert float(obs["ret"].iloc[-1]) == pytest.approx(float(np.mean(earned)), abs=1e-9)

    # Fifths of days by how far stocks moved apart: they partition the record, and the split the line quotes is theirs
    fifths = hist["by_dispersion"]
    assert [f["fifth"] for f in fifths] == [1, 2, 3, 4, 5] and sum(f["n"] for f in fifths) == skill["n"]
    assert all(a["dispersion"] < b["dispersion"] for a, b in zip(fifths[:-1], fifths[1:]))
    mean_ret = sum(f["ret"] * f["n"] for f in fifths) / skill["n"]
    assert mean_ret == pytest.approx(float(obs["ret"].mean()), abs=1e-9)
    assert hist["wide_fifth_ret"] == pytest.approx(fifths[4]["ret"])
    rest = sum(f["ret"] * f["n"] for f in fifths[:4]) / sum(f["n"] for f in fifths[:4])
    assert hist["other_days_ret"] == pytest.approx(rest, abs=1e-12)

    # Report: status line, table and machine-readable block; the line says that it is a backtest
    paths = out["paths"]
    md = Path(paths["whats_new_md"]).read_text(encoding="utf-8")
    assert f"Forecast history check (a backtest, {skill['from']} to {skill['to']}, {skill['n']} days)" in md
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "Forecast Evidence on the Out-of-Sample History" in html
    assert "Return of that portfolio by fifth of days, calm to wide (bp a day)" in html
    payload = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert payload["history_evidence"]["skill"]["n"] == skill["n"]
    assert len(payload["history_evidence"]["by_dispersion"]) == 5


def test_history_check_is_left_out_of_a_short_history_and_worded_from_the_record(daily_runner):
    dates = pd.bdate_range("2026-01-05", periods=daily_runner.HISTORY_EVIDENCE_MIN_DAYS - 1)
    names = [f"S{i:02d}" for i in range(8)]
    rng = np.random.default_rng(3)
    index = pd.MultiIndex.from_product([dates, names])
    combs = pd.DataFrame(
        {"alpha_composite": rng.standard_normal(len(index)), "alpha_21d": rng.standard_normal(len(index))}, index=index
    )
    panel = pd.DataFrame({"ret": 0.01 * rng.standard_normal(len(index))}, index=index)
    risk = {"spec_vol_daily": pd.Series(0.015, index=names)}
    everywhere = pd.Series(True, index=index)
    # One day under the minimum: no block, so the report says nothing instead of quoting a handful of days
    assert daily_runner.replay_forecast_history(panel, combs, everywhere, risk, 0.02, 0.02, dates[-1]) is None

    # A record that lies wholly below what the forecasts claim is worded as a warning
    skill = {
        "n": 900, "horizon": 21, "status": "short", "from": "2023-01-02", "to": "2026-12-11", "e_value": 0.4,
        "max_e_value": 1.3, "p_value": 1.0, "rejected": False, "first_rejection": None, "sharpe": -0.8,
        "sharpe_band": [-2.4, 0.3], "assumed_sharpe": 0.9, "years_to_decision": 7.4, "mean_return_ann": -0.05,
        "mean_rank_ic": -0.004,
    }  # fmt: skip
    fifths = [{"fifth": i + 1, "n": 180, "dispersion": 0.01 + 0.002 * i, "ret": 1e-4 * (2 - i), "rank_ic": None} for i in range(5)]
    hist = {"skill": skill, "by_dispersion": fifths, "wide_fifth_ret": -2e-4, "other_days_ret": 0.5e-4}
    (kind, text), table = daily_runner._history_evidence_status_and_table(hist)
    assert kind == "watch" and "The forecasts claim more than their own history supports." in text
    assert "0.4 to 1 (20 to 1 is the 5% level)" in text and "it earned -2.0 bp a day, on the other days +0.5 bp" in text
    values = table["Value"]
    assert values["Days scored"] == "900 (2023-01-02 to 2026-12-11)"
    assert values["Sharpe ratio that forecasts of today's size claim"] == "+0.90"
    assert values["Years of daily record needed to decide, if the forecasts are right"] == "7"
    assert values["Return of that portfolio by fifth of days, calm to wide (bp a day)"] == "+2.0, +1.0, +0.0, -1.0, -2.0"
    assert values["Rank IC by the same fifths"] == "n/a, n/a, n/a, n/a, n/a"
