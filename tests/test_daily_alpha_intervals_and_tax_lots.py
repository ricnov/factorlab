"""
The forecast intervals, the execution columns and ``--tax-lots`` of ``examples/daily_alpha_forecast_and_portfolio.py``,
checked through one offline run of the script itself.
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

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
US_SUBSET = ("AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE", "LIN", "PLD")
AS_OF = "2026-12-11"
CAPITAL = 100_000.0


@pytest.fixture(scope="module")
def daily_runner():
    spec = importlib.util.spec_from_file_location("daily_alpha_forecast_and_portfolio", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_forecast_and_portfolio"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tax_lot_run(daily_runner, tmp_path_factory):
    """One long-only run that starts from a file of tax lots: four positions, each a quarter of the account."""
    tmp_path = tmp_path_factory.mktemp("tax_lots")
    yahoo = daily_runner.build_offline_yahoo("us_50", seed=7, today=AS_OF, rich_statements=True)
    closes = yahoo.download(list(US_SUBSET), start="2026-11-01", end="2026-12-12", auto_adjust=False, progress=False)["Close"]
    price = closes.ffill().iloc[-1]
    rows = []
    for ticker, gain in (("AAPL", True), ("JPM", False), ("CAT", True), ("NEE", False)):
        shares = int(0.24 * CAPITAL / float(price[ticker]))
        if gain:   # bought two years ago at 60% of today's price
            rows.append((ticker, shares, round(0.6 * float(price[ticker]), 2), "2024-11-15", f"{ticker}_old"))
        else:      # bought three months ago at 140% of today's price
            rows.append((ticker, shares, round(1.4 * float(price[ticker]), 2), "2026-09-10", f"{ticker}_new"))
    lots = pd.DataFrame(rows, columns=["ticker", "shares", "cost_basis", "acquired_date", "lot_id"])
    lots_csv = tmp_path / "lots.csv"
    lots.to_csv(lots_csv, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50",
            tickers=US_SUBSET,
            start="2023-01-02",
            as_of=AS_OF,
            portfolio_mode="long_only",
            capital=CAPITAL,
            tax_lots_path=str(lots_csv),
            yf_module=yahoo,
            report_dir=str(tmp_path / "report"),
            n_boot=60,
            verbose=False,
        )
    return out, lots, price


def test_todays_interval_is_on_the_scale_of_its_calibration_history(tax_lot_run):
    """
    The multiplier of the band is a quantile of |outcome - forecast| / scale over the matured days, so today's band has
    to use that scale too: with it, the band holds the stated share of what the stocks did over the last year.
    """
    out, _, _ = tax_lot_run
    table = out["forecasts"]["forecast_table"]
    diag = out["forecasts"]["conformal_diagnostics"]
    q = float(diag["quantile_multiplier"])
    half = table["conformal_half_width_21d_pct"] / 100.0
    assert (half > 0.0).all()
    np.testing.assert_allclose(
        (table["conformal_high_21d_pct"] - table["conformal_low_21d_pct"]) / 200.0, half, rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        (table["conformal_high_21d_pct"] + table["conformal_low_21d_pct"]) / 2.0, table["exp_active_21d_pct"], atol=1e-9
    )

    panel = out["panel"]
    tickers = list(table.index)
    ret = panel["ret"].unstack(level=1).reindex(columns=tickers)
    active = ret.sub(ret.mean(axis=1), axis=0)
    scale = active.rolling(63, min_periods=15).std(ddof=1) * np.sqrt(21.0)
    # today's half width is the multiplier times the same rolling scale as on every other day
    np.testing.assert_allclose(half.reindex(tickers), q * scale.iloc[-1], rtol=1e-6)

    close = panel["close"].unstack(level=1).reindex(columns=tickers)
    forward = close.shift(-21) / close - 1.0
    forward = forward.sub(forward.mean(axis=1), axis=0)
    inside = (forward.abs() <= q * scale).where(forward.notna()).iloc[-273:-21]
    share_inside = float(np.nanmean(inside.to_numpy(dtype=float)))
    assert abs(share_inside - float(diag["target_coverage"])) < 0.06, share_inside


def test_tax_lots_give_the_holdings_the_orders_and_a_list_of_lots(tax_lot_run):
    out, lots, price = tax_lot_run
    blotter = out["blotter"]["blotter"]
    held = lots.groupby("ticker")["shares"].sum()
    # the lots are the account: the order sheet starts from their shares, and what they do not cover is cash
    for ticker, shares in held.items():
        assert float(blotter.loc[ticker, "current_shares"]) == float(shares)
    assert float(blotter["current_shares"].sum()) == float(held.sum())

    portfolio = out["portfolio"]
    summary = portfolio["tax_summary"]
    disposals = portfolio["tax_lot_trades"]
    assert summary is not None and not disposals.empty
    assert set(disposals["lot_id"]) <= set(lots["lot_id"])
    sold = disposals[disposals["shares_to_sell"] > 1e-9]
    assert (sold["shares_to_sell"] <= sold["shares_held"] + 1e-9).all()
    # the gain of a lot is its shares times price less cost, and its tax uses the rate of its age (US rules)
    np.testing.assert_allclose(
        sold["realized_gain"], sold["shares_to_sell"] * (sold["price"] - sold["cost_basis"]), rtol=1e-6, atol=1e-6
    )
    assert set(disposals.loc[disposals["term"] == "LT", "tax_rate"]) <= {0.20}
    assert set(disposals.loc[disposals["term"] == "ST", "tax_rate"]) <= {0.37}
    # a quarter of the account in one stock is over the long-only limit per stock, so every position is cut back
    weights = portfolio["tax_weights"]
    assert float(weights.min()) >= -1e-9 and abs(float(weights.sum()) - 1.0) < 0.02
    assert (blotter.loc[list(held.index), "action"] == "SELL").all()

    paths = out["paths"]
    written = pd.read_csv(paths["tax_lots_csv"])
    assert len(written) == len(disposals)
    report = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert report["tax_summary"]["n_lots_sold"] == summary["n_lots_sold"]
    assert report["conformal_diagnostics"]["target_coverage"] == 0.80


def test_order_sheet_says_how_large_and_how_urgent_each_order_is(tax_lot_run):
    out, _, _ = tax_lot_run
    blotter = out["blotter"]["blotter"]
    traded = blotter["action"] != "HOLD"
    assert traded.any()
    assert set(blotter.loc[~traded, "exec_style"]) <= {"HOLD"} and set(blotter.loc[~traded, "urgency"]) <= {"NONE"}
    assert set(blotter.loc[traded, "urgency"]) <= {"LOW", "MEDIUM", "HIGH"}
    assert set(blotter.loc[traded, "exec_style"]) <= {"PASSIVE_LIMIT", "IS_ADAPTIVE", "TWAP_FULL_DAY", "VWAP_MULTI_DAY"}
    # the order as a percentage of the median daily turnover of the last 20 days
    adv = blotter.loc[traded, "adv_20d"]
    assert (adv > 0.0).all()
    np.testing.assert_allclose(
        blotter.loc[traded, "pct_adv"], blotter.loc[traded, "trade_value"].abs() / adv * 100.0, rtol=1e-6
    )
    assert (blotter.loc[traded, "pred_impact_bps"] >= 0.0).all() and (blotter.loc[~traded, "pred_impact_bps"] == 0.0).all()


def test_account_mode_refuses_a_tax_lots_file(daily_runner, tmp_path, capsys):
    lots_csv = tmp_path / "lots.csv"
    lots_csv.write_text("ticker,shares,cost_basis,acquired_date\nAAPL,3,100.0,2025-01-15\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        daily_runner.main(["--account", "fineco", "--offline", "--tax-lots", str(lots_csv)])
    assert stop.value.code == 2
    assert "--tax-lots does not go with --account" in capsys.readouterr().err


def test_paper_ledger_refuses_a_tax_lots_file(daily_runner, tmp_path):
    with pytest.raises(ValueError, match="tax-lots"):
        daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50", tickers=US_SUBSET, paper=True, tax_lots_path=str(tmp_path / "lots.csv"), verbose=False
        )


def test_the_calendar_of_results_reaches_the_report_and_no_order(tax_lot_run, daily_runner):
    """
    The second fit of the risk model with the calendar runs in every report. The simulated market has release dates
    and no larger moves on them, so the report states the check and gives no figure per share.
    """
    out, _, _ = tax_lot_run
    found = out["risk"]["release_risk"]
    assert found is not None and "release_risk_error" not in out["notes"]
    assert found["release_days"] >= daily_runner.RELEASE_MIN_DAYS and found["shares_with_dates"] == len(US_SUBSET)
    assert found["check"]["release_days"] > 0 and 0.5 < found["check"]["plain"] < 2.0
    assert not found["found"] and found["table"].empty
    paths = out["paths"]
    report = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert report["release_risk"]["check"]["release_days"] == found["check"]["release_days"]
    assert report["release_risk"]["ahead"] == {} and "table" not in report["release_risk"]
    assert "Days of results: the" in Path(paths["html"]).read_text(encoding="utf-8")
    written = pd.read_csv(paths["forecasts_csv"], index_col=0)
    assert "release_day_vol_pct" not in written.columns            # no figure per share without an effect
    # the model that sizes the forecasts is the one without the calendar
    assert out["risk"]["risk_model"].event_col is None
