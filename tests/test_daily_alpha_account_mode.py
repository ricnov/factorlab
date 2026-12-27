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

from factorlab.portfolio.account import FINECO_PLANS, UCITS_FUNDS, account_inputs, fineco_fees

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


def test_the_list_of_the_day_and_the_account_that_holds_it(first):
    day, s = first["day"], first["day"].plan.summary
    assert s["style"] == "picks" and 1 <= len(day.listed) <= 10 and s["listed"] == day.listed
    assert set(day.sheet.index) <= set(day.listed)                # a new account buys nothing that is not on the list
    assert not {"VUAA.MI", "CSSX5E.MI"} & set(day.sheet.index)    # the broad index funds are the yardstick
    picks = pd.read_csv(first["paths"]["picks_csv"], index_col=0)
    assert list(picks.index) == day.listed and picks["place"].is_monotonic_increasing and {"net", "chance", "sector_part", "own_part", "why"} <= set(picks.columns)
    assert picks.loc[picks["kind"] == "share", "why"].astype(str).str.len().gt(5).all()
    html = Path(first["paths"]["html"]).read_text(encoding="utf-8")
    assert html.index("<h2>Top picks") < html.index("<h2>Orders") and "What such lists earned in the past" in html
    record = json.loads(Path(first["paths"]["json"]).read_text(encoding="utf-8"))["record"]
    assert record is None or record["names"] == 10
    # one yardstick for both markets, and never nothing: a list needs an order
    used = first["evidence"].loc["both together", "Used"]
    assert len(used) == 3 and used.str.extract(r"^([0-9.]+)")[0].astype(float).ge(0.005).all()


def test_the_other_style_is_an_account_of_index_funds(account):
    out = account("core", style="core", capital=20_000.0)
    s = out["day"].plan.summary
    assert s["style"] == "core" and s["fund_share"] > 0.7 and out["day"].listed == []
    assert "Top picks" not in Path(out["paths"]["html"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("plan", sorted(FINECO_PLANS))
def test_every_price_list_gives_a_page(account, plan):
    out = account(f"plan_{plan}", capital=20_000.0, fineco_plan=plan)
    assert out["fees"].key == plan and len(out["day"].sheet) and out["blocking"] == ["the prices are simulated, not real."]


def test_a_run_that_fails_leaves_no_orders_of_yesterday_behind(account, monkeypatch, capsys):
    before = account("broken", capital=20_000.0, paper=True)
    folder = Path(before["paths"]["html"]).parent
    kept = {n: (folder / n).read_bytes() for n in ("account_state.json", "paper_account.json", f"account_{DAY}.html")}
    monkeypatch.setenv("SOME_API_KEY", "abcdef0123456789")

    def fail(kind):
        def research(**options):
            raise kind("no answer from https://x.example/?token=abcdef0123456789")

        return research

    monkeypatch.setattr(account.module, "research_market", fail(ValueError))
    out = account("broken", capital=20_000.0, paper=True)
    assert out["exit_code"] == 3 and out["blocking"]
    page, orders = (folder / "latest.html").read_text(encoding="utf-8"), pd.read_csv(folder / "latest_orders.csv")
    assert "DO NOT TRADE" in page and "abcdef0123456789" not in page + capsys.readouterr().out
    assert orders["ticker"].tolist() == ["DO NOT TRADE"] and json.loads((folder / "latest.json").read_text(encoding="utf-8"))["trade"] is False
    monkeypatch.setattr(account.module, "research_market", fail(TypeError))
    with pytest.raises(TypeError):                                # a mistake in the code is not hidden, and still leaves no orders
        account("broken", capital=20_000.0, paper=True)
    assert {n: (folder / n).read_bytes() for n in kept} == kept


def test_the_rules_of_both_styles(account):
    rules = account.module.account_rules
    picks = rules()
    assert picks["max_stocks"] == 10 and picks["max_stock_weight"] == pytest.approx(0.11) and picks["min_stock_share"] == 0.9
    assert picks["risk_aversion"] == 0.1 and picks["hurdle"] == 3.0  # picks are for their forecasts, not for the index
    assert rules(top=8)["max_stock_weight"] == pytest.approx(1.1 / 8) and rules(top=1)["max_stock_weight"] == 1.0
    assert rules(top=10, max_stocks=6)["max_stocks"] == 6 and rules(risk_aversion=0.0)["risk_aversion"] == 0.0
    assert rules(hurdle=2.0)["hurdle"] == 2.0 and rules(hurdle="auto")["hurdle"] == "auto" and rules("core")["hurdle"] == 3.0
    for style, wrong in (("picks", "often"), ("core", "auto")):
        with pytest.raises(ValueError, match="hurdle"):
            rules(style, hurdle=wrong)
    core = rules("core")
    assert core["min_stock_share"] == 0.0 and core["max_stocks"] is None and "max_sector_weight" not in core
    with pytest.raises(ValueError, match="style"):
        rules("growth")
    with pytest.raises(ValueError, match="at least 1"):
        rules(top=0)


def _record(module, name, n, ic, seed, start="2023-01-02", days=700, horizon=21):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    index = pd.MultiIndex.from_product([dates, [f"{name}{i}" for i in range(n)]], names=["date", "ticker"])
    score = pd.Series(rng.standard_normal(len(index)), index)
    forward = ic * score + pd.Series(rng.standard_normal(len(index)), index)
    done = index.get_level_values(0) <= dates[-horizon - 1]
    live = pd.Series(index.get_level_values(0) >= dates[250], index)
    signals = {c: module.daily_skill(score, forward.where(done), h, dates, live) for c, h in (("alpha_21d", 21), ("alpha_63d", 63), ("alpha_composite", 21))}
    return {"market": name, "dates": dates, "signals": signals, "paths": {}}, score, forward.where(done), live


def test_one_market_alone_is_calibrated_as_before(account):
    m = account.module
    record, score, forward, live = _record(m, "A", 40, 0.05, 0)
    m.pool_account_skill([record])
    old = m.causal_ic_path(score, forward, 21, record["dates"], m.IC_PRIOR_MEANS["sceptical"][21], m.IC_PRIOR_FLOORS["sceptical"], preferred=score.where(live))
    np.testing.assert_allclose(record["paths"]["alpha_21d"].to_numpy(), np.asarray(old, dtype=float), atol=1e-12)


def test_two_markets_share_one_measure_of_skill_that_knows_nothing_later(account):
    m = account.module
    (a, *_), (b, *_) = _record(m, "A", 100, 0.08, 1), _record(m, "B", 25, 0.0, 2)
    table = m.pool_account_skill([a, b])
    path = a["paths"]["alpha_21d"]
    pd.testing.assert_series_equal(path, b["paths"]["alpha_21d"])
    assert list(dict.fromkeys(table["Market"])) == ["A", "B", "both together"]
    # weights 10 to 5: two thirds of the skill of the first market
    measured = table[table["Signal"] == "one month"].set_index("Market")["Measured rank correlation"].astype(float)
    assert measured["both together"] == pytest.approx(2 / 3 * measured["A"] + 1 / 3 * measured["B"], abs=0.004)
    cut = 500
    early = []
    for r in (a, b):
        signals = {}
        for c, x in r["signals"].items():
            wrong = x["all"].where(x["known"] <= r["dates"][cut], 0.9)
            signals[c] = {**x, "all": wrong, "live": x["live"].where(x["known"].reindex(x["live"].index) <= r["dates"][cut], 0.9)}
        early.append({**r, "signals": signals, "paths": {}})
    m.pool_account_skill(early)
    pd.testing.assert_series_equal(path.iloc[: cut + 1], early[0]["paths"]["alpha_21d"].iloc[: cut + 1])
    assert not np.allclose(path.iloc[-50:], early[0]["paths"]["alpha_21d"].iloc[-50:])


def test_a_list_keeps_an_order_when_no_skill_has_been_shown(account):
    m = account.module
    record, *_ = _record(m, "A", 40, -0.05, 3)
    table = m.pool_account_skill([record], ic_floor=0.005)
    assert record["paths"]["alpha_21d"].iloc[-1] == 0.005 and "(the least)" in table["Used"].iloc[0]


def test_the_rules_are_also_run_over_the_past(first):
    sim = first["simulation"]
    assert sim["settings"]["fees"] == "standard" and sim["computed_for"].startswith(DAY)
    # an account that held only the core funds says so, and does not quote statistics of nothing
    held_shares = sim["comparison"]["tracking_error"] >= 5e-4
    assert ("t statistic" in sim["text"]) == held_shares and ("held nothing else" in sim["text"]) == (not held_shares)
    assert "nan" not in sim["text"] and len(sim["curve"]) > 10
    assert ("already knows who did well" in sim["text"]) == held_shares
    assert abs(sim["comparison"]["active_return_ann"]) < 0.25


def test_a_holdings_file_and_the_dollar_account(account, first):
    root = account.root
    holdings = root / "mine.csv"
    holdings.write_text(
        "ticker;shares;avg_cost\nVUAA.MI;40;100,5\nAAPL;10;50,00\nCASH;1.500,00\nCASH.USD;400\n", encoding="utf-8"
    )
    mine = dict(holdings_path=str(holdings), fineco_plan="band4", multicurrency=True)
    # a hypothetical account with changing rules proves nothing: refused, and before any work is done
    with pytest.raises(ValueError, match="kept with other settings"):
        account("first", paper=True, **mine)
    out = account("first", **mine)
    s = out["day"].plan.summary
    data = out["data"]
    px, rate = data.fund_close["VUAA.MI"].iloc[-1], data.fx["USD"].iloc[-1]
    aapl = data.markets["us"].close["AAPL"].iloc[-1] if isinstance(data.markets, dict) else data.markets[0].close["AAPL"].iloc[-1]
    assert s["account_value"] == pytest.approx(40 * px + 10 * aapl / rate + 1_500.0 + 400.0 / rate, rel=1e-6)
    assert out["fees"].key == "band4" and out["fees"].multicurrency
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
        "--account", "fineco", "--fineco-plan", "band4", "--multicurrency", "--us-universe", "us_50", "--capital", "15000",
        "--ideas", "NVDA,ENEL.MI", "--report-dir", str(tmp_path), "--max-stock-weight", "0.05",
    ])
    assert seen["fineco_plan"] == "band4" and seen["multicurrency"] is True and seen["us_universe"] == "us_50"
    assert seen["style"] == "picks" and seen["top"] == 10 and seen["hurdle"] is None and seen["max_sector_weight"] is None
    assert seen["capital"] == 15_000.0 and tuple(seen["my_ideas"]) == ("NVDA", "ENEL.MI") and seen["max_stock_weight"] == 0.05
    monkeypatch.setenv("FACTORLAB_FINECO_PLAN", "band2")
    account.module.main(["--account", "fineco", "--style", "core", "--top", "8", "--max-sector-weight", "0.4", "--max-etf-share", "0.1"])
    assert (seen["style"], seen["top"], seen["max_sector_weight"], seen["max_etf_share"]) == ("core", 8, 0.4, 0.1)
    assert seen["fineco_plan"] == "band2" and seen["multicurrency"] is False
    for text, value in (("auto", "auto"), ("2.5", 2.5)):
        account.module.main(["--account", "fineco", "--hurdle", text])
        assert seen["hurdle"] == value
    for text in ("0.5", "often", "nan"):
        with pytest.raises(SystemExit):
            account.module.main(["--account", "fineco", "--hurdle", text])


def test_the_menu_of_funds_is_what_an_investor_in_the_eu_can_buy(first):
    funds = [t for t in first["data"].fund_close.columns]
    assert set(funds) <= set(UCITS_FUNDS) and "SPY" not in funds and np.isfinite(first["data"].fund_close.iloc[-1]).all()


def test_the_account_knows_the_risks_that_the_two_markets_share(first):
    inputs, data, day = first["day"].inputs, first["data"], first["day"].date
    assert inputs.info["linked"] and inputs.risk.linked
    for m in data.markets:
        behind = m.factors(day)
        cov = m.covariance(day)
        b = behind.exposures.loc[cov.index]
        left = cov - b @ behind.covariance @ b.T                 # the specific variances, and nothing off the diagonal
        assert np.allclose(left.to_numpy() - np.diag(np.diag(left)), 0.0, atol=1e-12) and (np.diag(left) > 0.0).all()
        assert behind.returns.index.max() <= pd.Timestamp(day)
    shares = inputs.assets.index[~inputs.assets["is_fund"]]
    us, eu = (shares[inputs.assets.loc[shares, "market"] == k] for k in ("us", "eurozone"))
    apart = account_inputs(data, day, keep=list(shares), style="picks", link=False)
    assert not apart.info["linked"]
    pd.testing.assert_frame_equal(inputs.risk.covariance.loc[eu, eu], apart.risk.covariance.loc[eu, eu], rtol=1e-8)
    assert np.abs(inputs.risk.covariance.loc[us, eu] - apart.risk.covariance.loc[us, eu]).to_numpy().max() > 1e-4


def test_signals_on_trial_change_no_pick_and_no_order(account, first, monkeypatch, capsys):
    """Two runs with live-like dates, with and without the trial: one more section and one more file, and nothing else."""
    from factorlab.research.signal_trial import TrialData, TrialSignal

    module, name = account.module, account.module.SIGNAL_TRIAL_NAME
    # simulated prices, a day in the past, a small universe: the rule cannot be followed, and nothing is written
    assert first["trials"] is None and not (account.root / "first" / name).exists()
    for members, universe, simulated in ((list, "us_large", True), (None, "us_large", False), (list, "us_50", False)):
        assert module.signal_trial_data({}, members, universe, simulated) is None

    def inputs(research, members, universe_mode, simulated):
        assert universe_mode == "us_large"
        return TrialData.from_panel(research["ingested"]["panel"], lambda day: TICKERS["us"], ("volume",))

    rule = TrialSignal("volume", "Trading volume", "shares that trade much", lambda data, day: data.fields["volume"].loc[day], 1.0, 0.01, "2015 to 2026", "2026-09")
    monkeypatch.setattr(module, "signal_trial_data", inputs)
    monkeypatch.setattr(module, "default_signals", lambda: (rule,))
    monkeypatch.setattr("factorlab.research.signal_trial.MIN_CANDIDATES", 10)

    def today(folder, **options):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return module.run_private_account(
                yf_module={"us": None, "eurozone": None}, start="2024-01-01", report_dir=str(account.root / folder), verbose=False, n_boot=10,
                capital=20_000.0, **options,
            )

    without, with_trial = today("no_trial", signal_trials=False), today("trial")
    assert without["trials"] is None and not (account.root / "no_trial" / name).exists()
    pd.testing.assert_frame_equal(with_trial["day"].sheet, without["day"].sheet)
    pd.testing.assert_frame_equal(with_trial["day"].ideas, without["day"].ideas)
    assert with_trial["day"].listed == without["day"].listed and with_trial["day"].status == without["day"].status
    stored = json.loads((account.root / "trial" / name).read_text(encoding="utf-8"))["signals"]["volume"]
    assert list(stored["lists"]) == ["2026-09", "2026-10", "2026-11"] and stored["days"][0][0] == "2026-10-01"
    pages = {k: (account.root / k / "latest.html").read_text(encoding="utf-8") for k in ("trial", "no_trial")}
    assert "Signals on trial, on paper only" in pages["trial"] and "Trading volume: shares that trade much." in pages["trial"]
    assert "Signals on trial" not in pages["no_trial"]

    # a record that cannot be read is a remark, never a reason not to place the orders
    (account.root / "trial" / name).write_text('{"version": 0}', encoding="utf-8")
    broken = today("trial")
    assert broken["trials"] is None and broken["blocking"] == with_trial["blocking"]
    assert any("signals on trial could not be followed" in text and kind == "info" for kind, text in broken["day"].status)
    pd.testing.assert_frame_equal(broken["day"].sheet, without["day"].sheet)
    assert (account.root / "trial" / name).read_text(encoding="utf-8") == '{"version": 0}'
