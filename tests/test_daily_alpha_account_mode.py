"""Daily alpha example, one private account over both markets (``--account fineco``), offline on simulated prices."""
from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.account import UCITS_FUNDS, fineco_fees

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
DAY = "2026-12-10"
TICKERS = {
    "us": ("AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE", "LIN", "PLD"),
    "eurozone": ("SAP.DE", "SIE.DE", "ALV.DE", "ENEL.MI", "ISP.MI", "NOKIA.HE", "MC.PA", "TTE.PA", "AIR.PA", "ASML.AS", "ABI.BR", "ITX.MC"),
}


@pytest.fixture(scope="module")
def account(tmp_path_factory):
    """``run(folder, **options)``: the account on simulated markets of 12 stocks each, researched once."""
    spec = importlib.util.spec_from_file_location("daily_alpha_account_mode", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_account_mode"] = module
    spec.loader.exec_module(module)
    source = {
        "us": module.build_offline_yahoo("us_50", seed=7, today=DAY, split_tickers={}),
        "eurozone": module.build_offline_yahoo("eurozone", seed=7, today=DAY, split_tickers={}),
    }
    original, done = module.research_market, {}

    def research(market, universe_mode="default", **options):
        if market not in done:
            done[market] = original(market=market, universe_mode="default", tickers=TICKERS[market], **options)
        return done[market]

    module.research_market = research
    root = tmp_path_factory.mktemp("account")

    def run(folder, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return module.run_private_account(
                yf_module=source, start="2024-01-01", as_of=DAY, report_dir=str(root / folder), verbose=False, n_boot=10, **options
            )

    run.module, run.root = module, root
    return run


@pytest.fixture(scope="module")
def first(account):
    return account("first", capital=20_000.0, simulate=True, paper=True)


def test_the_orders_add_up_and_simulated_prices_are_never_to_be_traded(first):
    s, sheet = first["day"].plan.summary, first["day"].sheet
    assert first["exit_code"] == 3 and first["blocking"] == ["the prices are simulated, not real."]
    fees = fineco_fees("standard")
    paid = 0.0
    for t, row in sheet.iterrows():
        assert row["shares"] == int(row["shares"]) > 0 and row["side"] in ("BUY", "SELL")
        assert row["limit"] >= row["last_close"] if row["side"] == "BUY" else row["limit"] <= row["last_close"]
        paid += row["total"]
    assert paid == pytest.approx(s["costs"], abs=0.02 * max(len(sheet), 1))
    assert sheet["commission"].min() >= 0.0 and fees.key == "standard"
    # what is held after the orders and the cash make up the account less its costs
    held = first["day"].plan.positions
    assert float(held["value"].sum()) + s["cash_after"] == pytest.approx(s["account_value"] - s["costs"] - s["gains_tax"], abs=0.5)
    assert s["cash_after"] >= 0.0


def test_the_files_of_the_day_say_the_same(first):
    paths = {k: Path(v) for k, v in first["paths"].items()}
    assert all(p.stat().st_size > 0 for p in paths.values())
    note = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert note["trade"] is False and note["as_of"] == DAY and note["prices_of"] == {"us": DAY, "eurozone": DAY}
    assert note["settings"]["fees"] == "standard" and note["settings"]["multicurrency"] is False
    orders = pd.read_csv(paths["orders_csv"], index_col=0)
    assert list(orders.index) == list(first["day"].sheet.index)
    html = paths["html"].read_text(encoding="utf-8")
    assert "SIMULATED DATA" in html and "DO NOT TRADE" in html and "Index funds only" not in html.split("<body")[0]
    text = paths["orders_md"].read_text(encoding="utf-8")
    for t in orders.index:
        assert t in text and t in html
    assert not list(paths["json"].parent.glob("*.tmp*"))


def test_the_rules_are_also_run_over_the_past(first):
    sim = first["simulation"]
    assert sim["settings"]["fees"] == "standard" and sim["computed_for"].startswith(DAY)
    # an account that held only the core funds says so, and does not quote statistics of nothing
    held_shares = sim["comparison"]["tracking_error"] >= 5e-4
    assert ("t statistic" in sim["text"]) == held_shares and ("held nothing else" in sim["text"]) == (not held_shares)
    assert "nan" not in sim["text"] and len(sim["curve"]) > 10
    assert abs(sim["comparison"]["active_return_ann"]) < 0.25


def test_a_holdings_file_and_the_dollar_account(account, first):
    root = account.root
    holdings = root / "mine.csv"
    holdings.write_text(
        "ticker;shares;avg_cost\nVUAA.MI;40;100,5\nAAPL;10;50,00\nCASH;1.500,00\nCASH.USD;400\n", encoding="utf-8"
    )
    mine = dict(holdings_path=str(holdings), fineco_plan="under30", multicurrency=True)
    # a hypothetical account with changing rules proves nothing: refused, and before any work is done
    with pytest.raises(ValueError, match="kept with other settings"):
        account("first", paper=True, **mine)
    out = account("first", **mine)
    s = out["day"].plan.summary
    data = out["data"]
    px, rate = data.fund_close["VUAA.MI"].iloc[-1], data.fx["USD"].iloc[-1]
    aapl = data.markets["us"].close["AAPL"].iloc[-1] if isinstance(data.markets, dict) else data.markets[0].close["AAPL"].iloc[-1]
    assert s["account_value"] == pytest.approx(40 * px + 10 * aapl / rate + 1_500.0 + 400.0 / rate, rel=1e-6)
    assert out["fees"].key == "under30" and out["fees"].multicurrency
    # the hypothetical account of a real one starts with what the real one is worth
    paper = account("second", paper=True, **mine)["paper"]
    assert paper.capital == pytest.approx(s["account_value"], rel=1e-9) and paper.last == DAY
    # other fees and rules: the stored run over the past is not the one of these settings and is not shown
    assert out["simulation"] is None
    if len(out["day"].sheet):
        assert (out["day"].sheet["commission"] <= 9.95 + 1e-9).all()


def test_the_stored_run_over_the_past_is_shown_again(account, first):
    again = account("first", capital=20_000.0)
    assert again["simulation"] is not None and again["simulation"]["text"] == first["simulation"]["text"]
    # nothing has changed: the same orders
    pd.testing.assert_frame_equal(again["day"].sheet, first["day"].sheet)


def test_wrong_settings_are_refused_before_any_work(account):
    with pytest.raises(ValueError, match="markets must name"):
        account("bad", capital=20_000.0, markets=("japan",))
    with pytest.raises(ValueError, match="us_share"):
        account("bad", capital=20_000.0, us_share=1.4)
    with pytest.raises((KeyError, ValueError)):
        account("bad", capital=20_000.0, fineco_plan="gold")
    with pytest.raises(ValueError, match="--holdings with a file"):
        account("bad")                                            # never a made-up account
    assert not (account.root / "bad").exists()


def test_the_command_line_reaches_the_account(account, monkeypatch, tmp_path):
    seen = {}

    def fake(**options):
        seen.update(options)
        return {"exit_code": 0}

    monkeypatch.setattr(account.module, "run_private_account", fake)
    account.module.main([
        "--account", "fineco", "--fineco-plan", "under30", "--multicurrency", "--us-universe", "us_50", "--capital", "15000",
        "--ideas", "NVDA,ENEL.MI", "--report-dir", str(tmp_path), "--max-stock-weight", "0.05",
    ])
    assert seen["fineco_plan"] == "under30" and seen["multicurrency"] is True and seen["us_universe"] == "us_50"
    assert seen["capital"] == 15_000.0 and tuple(seen["my_ideas"]) == ("NVDA", "ENEL.MI") and seen["max_stock_weight"] == 0.05
    monkeypatch.setenv("FACTORLAB_FINECO_PLAN", "band2")
    account.module.main(["--account", "fineco"])
    assert seen["fineco_plan"] == "band2" and seen["multicurrency"] is False


def test_the_menu_of_funds_is_what_an_investor_in_the_eu_can_buy(first):
    funds = [t for t in first["data"].fund_close.columns]
    assert set(funds) <= set(UCITS_FUNDS) and "SPY" not in funds and np.isfinite(first["data"].fund_close.iloc[-1]).all()
