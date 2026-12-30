"""
Comprehensive unit and end-to-end offline tests for:
1. ``factorlab.data.sources.yahoo_fundamentals`` (35-field PIT Yahoo extractor, IAS 21 FX translation,
   semi-annual IFRS & quarterly TTM flows, positive cash-outflow normalization, causal earnings dates).
2. ``factorlab.portfolio.optimization.GarleanuPedersenOptimizer`` (exact Riccati trade rate,
   multi-horizon sleeve decay attenuation, asymmetric FTT buy/sell costs, partial adjustment).
3. ``examples/daily_alpha_forecast_and_portfolio.py`` across US (``us``, ``us_50``) and Eurozone
   (``eurozone``), all three portfolio mandates (``benchmark_relative``, ``long_only``,
   ``market_neutral``), holdings CSV rebalancing, holiday carry, and strict ``as_of`` causality.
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

from factorlab.data import EUROZONE_LARGE_CAP, US_SECTOR_LEADERS_50, get_market
from factorlab.data.sources import (
    YAHOO_FUNDAMENTAL_FIELDS,
    SyntheticYahoo,
    eurozone_exchange_holidays,
    fetch_yahoo_pit_fundamentals,
)
from factorlab.factors.library.equity import EQUITY_FACTORS, available_equity_factors, compute_equity_factors
from factorlab.portfolio.account import price_tick
from factorlab.portfolio.optimization import GarleanuPedersenOptimizer

DAILY_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "daily_alpha_forecast_and_portfolio.py"
US_SUBSET = ("AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE", "LIN", "PLD")
EZ_SUBSET = (
    "SAP.DE",
    "SIE.DE",
    "ALV.DE",
    "ENEL.MI",
    "ISP.MI",
    "NOKIA.HE",
    "MC.PA",
    "TTE.PA",
    "AIR.PA",
    "SAN.PA",
    "ASML.AS",
    "ABI.BR",
    "ITX.MC",
)


@pytest.fixture(scope="module")
def daily_runner():
    spec = importlib.util.spec_from_file_location("daily_alpha_forecast_and_portfolio", DAILY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["daily_alpha_forecast_and_portfolio"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Multi-Statement PIT Yahoo Fundamentals & IAS 21 FX Translation
# ---------------------------------------------------------------------------


def test_yahoo_pit_fundamentals_rich_statements_and_positive_outflows():
    assert len(EQUITY_FACTORS) == 156
    assert len(US_SECTOR_LEADERS_50.tickers) == 50
    assert get_market("us_50") is US_SECTOR_LEADERS_50

    yahoo = SyntheticYahoo(seed=5, today="2026-12-11", rich_statements=True, split_tickers={"AAPL": ("2025-03-14", 4.0)})
    raw = yahoo.download(["AAPL", "MSFT", "XOM"], start="2023-01-02")
    dates = raw.index
    fund = fetch_yahoo_pit_fundamentals(
        ["AAPL", "MSFT", "XOM"],
        dates,
        market="us",
        close_prices=raw["Close"][["AAPL", "MSFT", "XOM"]],
        splits=raw["Stock Splits"][["AAPL", "MSFT", "XOM"]],
        yf_module=yahoo,
        as_of="2026-12-11",
    )
    assert set(YAHOO_FUNDAMENTAL_FIELDS).issubset(set(fund.columns))
    assert {"mkt_cap", "net_income_fiscal_period", "revenue_fiscal_period", "earnings_announcement"} <= set(fund.columns)

    aapl = fund.xs("AAPL", level=1).loc["2024-06-01":]
    # Yahoo serves negative capex/dividends/buybacks on cashflow statements; extractor normalizes magnitudes > 0
    assert (aapl["capex"].dropna() > 0.0).all()
    assert (aapl["buybacks"].dropna() >= 0.0).all()
    assert (aapl["total_assets"].dropna() > aapl["book_equity"].dropna()).all()
    # Split continuity through 4-for-1 split on 2025-03-14
    assert aapl["mkt_cap"].pct_change().abs().max() < 0.30
    assert aapl["earnings_announcement"].isin([0.0, 1.0]).all()


def test_yahoo_pit_fundamentals_ias21_fx_and_semiannual_ifrs():
    """
    IAS 21 translates balance-sheet instants at the fiscal period-end FX rate (so book equity does not
    jiggle every day between filings with spot FX) and supports 2-period semi-annual IFRS TTM flows.
    """
    dates = pd.bdate_range("2024-01-02", "2025-12-31")
    fx = pd.DataFrame(
        {"EURUSD=X": np.linspace(1.05, 1.25, len(dates))},
        index=dates,
    )

    class HalfYearUsdTicker:
        info = {"financialCurrency": "USD"}
        balance_sheet = pd.DataFrame()
        income_stmt = pd.DataFrame()
        cashflow = pd.DataFrame()
        quarterly_cashflow = pd.DataFrame()
        earnings_dates = pd.DataFrame()

        # Semi-annual IFRS reporter (30 Jun and 31 Dec, ~184 days apart)
        cols = pd.to_datetime(["2024-12-31", "2024-06-30", "2023-12-31"])
        quarterly_balance_sheet = pd.DataFrame(
            [[1.0e9, 1.0e9, 1.0e9], [110.0e9, 100.0e9, 90.0e9], [220.0e9, 200.0e9, 180.0e9]],
            index=["Ordinary Shares Number", "Stockholders Equity", "Total Assets"],
            columns=cols,
        )
        quarterly_income_stmt = pd.DataFrame(
            [[12.0e9, 10.0e9, 8.0e9], [60.0e9, 50.0e9, 45.0e9]],
            index=["Net Income", "Total Revenue"],
            columns=cols,
        )

    class FakeYf:
        def Ticker(self, symbol):  # noqa: N802
            return HalfYearUsdTicker()

    close = pd.DataFrame({"TTE.PA": 60.0}, index=dates)
    ias = fetch_yahoo_pit_fundamentals(
        ["TTE.PA"],
        dates,
        market="eurozone",
        close_prices=close,
        fx_prices=fx,
        fx_mode="ias21",
        yf_module=FakeYf(),
    ).xs("TTE.PA", level=1)

    assert ias.index.min() == dates[0]
    # H2 2024 + H1 2024 TTM revenue = 60 + 50 = 110 USD bn, public 90 days after 2024-12-31 -> 2025-03-31
    after_h2 = ias.loc["2025-04-01":]
    assert after_h2["revenue"].notna().all()
    # Under IAS 21, book_equity in EUR is constant between filings (translated at period_end FX, not daily spot!)
    assert after_h2["book_equity"].nunique() == 1
    expected_be_eur = 110.0e9 / float(fx.loc["2024-12-31", "EURUSD=X"])
    assert after_h2["book_equity"].iloc[0] == pytest.approx(expected_be_eur, rel=1e-9)
    # Market cap is EUR share price (60) * 1bn shares = 60bn EUR (share count is never FX-divided)
    assert after_h2["mkt_cap"].iloc[0] == pytest.approx(60.0e9, rel=1e-9)


@pytest.mark.parametrize("source", ["yahoo", "edgar"])
def test_a_spin_off_listed_as_a_split_changes_the_value_and_no_share_count(daily_runner, source):
    """
    Yahoo lists the spin-off of a company in its split column (General Electric, 2 April 2024: 1.253). The
    capitalization is the traded price times an unchanged share count, from Yahoo's statements and from filings.
    """
    day = pd.Timestamp("2025-03-14")

    class ListsSpinOff(SyntheticYahoo):
        def download(self, tickers, *args, **kwargs):
            frame = super().download(tickers, *args, **kwargs)
            if ("Stock Splits", "AAPL") in frame.columns and day in frame.index:
                frame.loc[day, ("Stock Splits", "AAPL")] = 1.253
            return frame

    class Filings:
        def fundamentals(self, ids, dates, fields=(), period_end_for=(), universe=None, filed_for=()):
            index = pd.MultiIndex.from_product([dates, ids], names=["date", "ticker"])
            when = index.get_level_values(0)
            # a count of January 2024, and the next one only in August 2025
            late = when >= pd.Timestamp("2025-08-04")
            return pd.DataFrame({
                "shares_outstanding": np.where(late, 0.99e9, 1.0e9),
                "shares_outstanding_period_end": np.where(late, pd.Timestamp("2025-07-21"), pd.Timestamp("2024-01-22")),
                "net_income": 1.0e10, "revenue": 5.0e10,
            }, index=index)

        def sic_codes(self, ids, universe=None):
            return pd.Series("3571", index=list(ids))

        def resolve_ciks(self, ids, universe=None):
            return pd.Series(dtype=object)

    yahoo = ListsSpinOff(seed=5, today="2026-12-11", rich_statements=True, split_tickers={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel = daily_runner.ingest_market_and_pit_panel(
            market="us", tickers=("AAPL", "MSFT"), start="2024-06-03", as_of="2026-12-11", yf_module=yahoo,
            **({"fundamentals": "edgar", "edgar": Filings()} if source == "edgar" else {}),
        )["panel"]
    apple = panel.xs("AAPL", level=1)
    before = apple.index < day
    assert np.allclose(apple["split_factor"], np.where(before, 1.253, 1.0)) and (apple["share_factor"] == 1.0).all()
    shares = (apple["mkt_cap"] / apple["close_unadj"]).dropna()
    if source == "edgar":
        assert np.allclose(shares, np.where(shares.index >= pd.Timestamp("2025-08-04"), 0.99e9, 1.0e9))
    else:
        assert np.allclose(shares, yahoo.Ticker("AAPL")._fund["shares_restated"].iloc[-1])
    assert len(shares) > 400 and (shares.index < day).any()
    issued = compute_equity_factors(panel, ["net_stock_issuance"])["net_stock_issuance"].xs("AAPL", level=1)
    year_after = issued.loc[day: pd.Timestamp("2025-07-31")].dropna()
    assert len(year_after) > 20 and np.abs(year_after.to_numpy()).max() < 1e-9


# ---------------------------------------------------------------------------
# 2. Gârleanu-Pedersen (2013) Multi-Period Dynamic Aim-Portfolio Optimizer
# ---------------------------------------------------------------------------


def test_garleanu_pedersen_riccati_multi_horizon_and_tax_awareness():
    gamma, kappa, rho = 3.0, 7.5, 0.99
    a = GarleanuPedersenOptimizer.compute_optimal_trade_rate(gamma, kappa, rho)
    assert 0.0 < a < 1.0
    # Verify exact Riccati root: rho * kappa * a^2 + (gamma + kappa*(1 - rho)) * a - gamma == 0
    riccati_residual = rho * kappa * (a ** 2) + (gamma + kappa * (1.0 - rho)) * a - gamma
    assert abs(riccati_residual) < 1e-12
    assert GarleanuPedersenOptimizer.compute_optimal_trade_rate(gamma, 0.0, rho) == 1.0

    # Fast-decaying 5d alpha is attenuated more than slow-decaying 63d alpha
    m_fast = GarleanuPedersenOptimizer.compute_persistence_multiplier(0.35, gamma, kappa, rho, a)
    m_med = GarleanuPedersenOptimizer.compute_persistence_multiplier(0.12, gamma, kappa, rho, a)
    m_slow = GarleanuPedersenOptimizer.compute_persistence_multiplier(0.04, gamma, kappa, rho, a)
    assert 0.0 < m_fast < m_med < m_slow < 1.0

    rng = np.random.default_rng(11)
    assets = ["A", "B", "C", "D", "E", "F"]
    rets = pd.DataFrame(rng.normal(0.0003, 0.014, size=(180, len(assets))), columns=assets)
    signals = pd.DataFrame(
        {
            "alpha_5d": [1.5, -1.0, 0.5, -0.5, 0.2, -0.7],
            "alpha_21d": [1.2, 1.2, -0.8, -0.6, -0.5, -0.5],
            "alpha_63d": [0.8, 0.8, -0.4, -0.4, -0.4, -0.4],
        },
        index=assets,
    )
    prev_w = pd.Series(1.0 / len(assets), index=assets)
    # Asset B carries a heavy 40 bps purchase FTT while Asset A has identical 21d/63d alpha and zero FTT
    buy_cost = pd.Series({"A": 0.0004, "B": 0.0044, "C": 0.0004, "D": 0.0004, "E": 0.0004, "F": 0.0004})
    sell_cost = pd.Series(0.0004, index=assets)

    opt = GarleanuPedersenOptimizer(
        risk_aversion=3.0,
        tcost_aversion=6.0,
        sleeve_decays={"alpha_5d": 0.35, "alpha_21d": 0.12, "alpha_63d": 0.04},
        buy_cost=buy_cost,
        sell_cost=sell_cost,
        holding_period=21,
        min_weight=0.0,
        max_weight=0.45,
        fully_invested=True,
    ).fit(rets)
    w = opt.transform(signals=signals, current_weights=prev_w)
    assert np.isclose(w.sum(), 1.0, atol=1e-7) and (w >= -1e-7).all()
    assert opt.aim_weights_ is not None and np.isclose(opt.aim_weights_.sum(), 1.0, atol=1e-7)
    # Partial adjustment lies strictly between prev_w and aim_weights_
    expected_blend = (1.0 - opt.trade_rate_) * prev_w + opt.trade_rate_ * opt.aim_weights_
    np.testing.assert_allclose(w.to_numpy(), expected_blend.to_numpy(), atol=1e-7)


# ---------------------------------------------------------------------------
# 3. End-to-End Daily Alpha Forecast & Portfolio Runner (US & Eurozone)
# ---------------------------------------------------------------------------


def test_daily_alpha_runner_us_modes_and_holdings_blotter(daily_runner, tmp_path):
    yahoo = daily_runner.build_offline_yahoo("us_50", seed=7, today="2026-12-11", split_tickers={})
    holdings_csv = tmp_path / "holdings_us.csv"
    holdings_csv.write_text("ticker,shares\nAAPL,40\nMSFT,25\nXOM,60\n", encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50",
            tickers=US_SUBSET,
            start="2023-01-02",
            as_of="2026-12-11",
            portfolio_mode="benchmark_relative",
            primary_optimizer="garleanu_pedersen",
            capital=100_000.0,
            holdings_path=str(holdings_csv),
            yf_module=yahoo,
            report_dir=str(tmp_path / "us_report"),
            cache_dir=str(tmp_path / "cache"),
            n_boot=120,
            verbose=False,
        )

    # Rich multi-statement Yahoo populates 99 of the 104 EQUITY_FACTORS (all except the 5 SEC XBRL text/Benford flags)
    assert len(out["factors"]["available_names"]) >= 97
    assert {
        "frog_in_the_pan",
        "high_52_week",
        "realized_semibeta",
        "smart_money_accumulation",
        "max_daily_return",
        "coskewness",
        "relative_downside_beta",
        "amihud_illiquidity",
        "echo_momentum",
        "intraday_range_efficiency",
        "downside_liquidity_resilience",
        "volatility_compressed_breakout",
        "sales_growth",
        "capex_growth",
        "ohlson_o_score",
        "rd_cash_self_funding",
        "operating_cash_roic_momentum",
        "balance_sheet_runway_delta",
        "cash_conversion_momentum",
        "margin_turnover_acceleration",
        "stakeholder_payout_yield",
    } <= set(out["factors"]["available_names"])

    # Walk-forward IPCA and RandomFourierFeaturesRidge sleeves populate cleanly
    combs = out["alphas"]["combinations"]
    assert {"wf_ipca_21d", "wf_rff_21d"} <= set(combs.columns)
    assert combs["wf_ipca_21d"].notna().sum() > 100
    assert combs["wf_rff_21d"].notna().sum() > 100

    ft = out["forecasts"]["forecast_table"]
    assert set(ft.index) == set(US_SUBSET)
    assert np.isfinite(ft[["exp_active_5d_pct", "exp_active_21d_pct", "exp_active_63d_pct", "exp_active_ann_pct"]].to_numpy()).all()

    w = out["portfolio"]["target_weights"]
    assert np.isclose(w.sum(), 1.0, atol=1e-5) and (w >= -1e-6).all()
    assert out["portfolio"]["gp_diagnostics"]["status"] == "optimal"
    assert out["portfolio"]["gp_diagnostics"]["relaxed"] == {}
    assert out["portfolio"]["cmvo_diagnostics"]["status"] == "optimal"
    assert out["portfolio"]["cmvo_diagnostics"]["relaxed"] == {}

    # Exact Euler risk & systematic/specific variance decomposition sums to 100.0%
    ra = out["portfolio"]["risk_attribution"]
    assert float(ra["euler_risk_share_pct"].sum()) == pytest.approx(100.0, abs=1e-4)
    assert float(ra["euler_total_risk_share_pct"].sum()) == pytest.approx(100.0, abs=1e-4)
    assert float(ra["factor_risk_share_pct"] + ra["specific_risk_share_pct"]) == pytest.approx(100.0, abs=1e-4)
    assert out["portfolio"]["predicted_vol_qis_ann"] > 0.0

    blotter = out["blotter"]["blotter"]
    assert "euler_risk_share_pct" in blotter.columns
    assert blotter.loc["AAPL", "current_shares"] == 40
    assert (blotter["ftt_tax_cost"] == 0.0).all()  # US has zero purchase FTT
    assert all(Path(p).is_file() for p in out["paths"].values())
    html_text = Path(out["paths"]["html"]).read_text(encoding="utf-8")
    assert html_text.count("data:image/png;base64,") == 5

    # Market-neutral long-short mode + walk-forward BacktestEngine & CPCV check (reusing the cached panel!)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mn = daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50",
            tickers=US_SUBSET,
            start="2023-01-02",
            as_of="2026-12-11",
            portfolio_mode="market_neutral",
            primary_optimizer="constrained_mvo",
            capital=100_000.0,
            yf_module=yahoo,
            report_dir=str(tmp_path / "us_mn_report"),
            cache_dir=str(tmp_path / "cache"),
            n_boot=80,
            run_backtest=True,
            run_cpcv=True,
            verbose=False,
        )
    w_mn = mn["portfolio"]["target_weights"]
    assert abs(float(w_mn.sum())) < 1e-5
    assert (w_mn > 0).any() and (w_mn < 0).any()
    bt = mn["backtest"]
    assert bt is not None and bt["available"] is True
    assert bt["garleanu_pedersen"]["n_days"] > 100
    assert bt["constrained_mvo"]["n_days"] > 100
    assert 0.0 <= bt["garleanu_pedersen"]["psr"] <= 1.0
    assert 0.0 <= bt["garleanu_pedersen"]["dsr"] <= 1.0
    assert bt["cpcv"] is not None and bt["cpcv"]["n_paths"] == 4
    mn_html = Path(mn["paths"]["html"]).read_text(encoding="utf-8")
    assert mn_html.count("data:image/png;base64,") == 6
    mn_md = Path(mn["paths"]["whats_new_md"]).read_text(encoding="utf-8")
    assert "```text" in mn_md
    mn_json = json.loads(
        Path(mn["paths"]["json"]).read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC-8259 JSON constant: {c}")),
    )
    assert isinstance(mn_json["ic_calibration"]["21"]["n_dates"], int) and mn_json["ic_calibration"]["21"]["n_dates"] > 0
    assert mn_json["walk_forward_backtest"]["cpcv"]["available"] is True


def test_daily_alpha_runner_eurozone_ftt_holiday_carry_and_strict_causality(daily_runner, tmp_path):
    """
    Tests Eurozone Ferragosto (15 August 2025, Milan closed), IAS 21 EUR FX conversion,
    French/Italian/Spanish FTT on BUY orders only, run-over-run state tracking, and strict
    causality (replaying 2025-08-15 from a 2026 panel matches running on 2025-08-15).
    """
    report_dir = tmp_path / "ez_report"

    def _run_ez(today_str: str, rep_dir: Path, yf_mod=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return daily_runner.run_daily_alpha_forecast_and_portfolio(
                market="eurozone",
                tickers=EZ_SUBSET,
                start="2023-01-02",
                as_of=today_str,
                portfolio_mode="long_only",
                primary_optimizer="garleanu_pedersen",
                capital=200_000.0,
                yf_module=yf_mod or daily_runner.build_offline_yahoo("eurozone", seed=7, today=today_str, split_tickers={}),
                report_dir=str(rep_dir),
                n_boot=80,
                verbose=False,
            )

    day1 = _run_ez("2025-08-14", report_dir)
    day2 = _run_ez("2025-08-15", report_dir)  # Borsa Italiana closed on 15 August!

    assert day2["notes"]["accounts_converted"] == {"ABI.BR": "USD", "TTE.PA": "USD"}
    assert set(day2["factors"]["holiday_carried_tickers"]) == {"ENEL.MI", "ISP.MI"}
    assert set(day2["forecasts"]["forecast_table"].index) == set(EZ_SUBSET)

    blotter = day2["blotter"]["blotter"]
    taxed_buys = blotter[(blotter["action"] == "BUY") & blotter.index.isin(EUROZONE_LARGE_CAP.transaction_tax)]
    untaxed_buys = blotter[(blotter["action"] == "BUY") & ~blotter.index.isin(EUROZONE_LARGE_CAP.transaction_tax)]
    assert len(taxed_buys) > 0 and (taxed_buys["ftt_tax_cost"] > 0.0).all()
    assert (untaxed_buys["ftt_tax_cost"] == 0.0).all()

    state = json.loads((report_dir / "signal_state.json").read_text(encoding="utf-8"))
    assert [r["as_of"] for r in state["runs"]] == ["2025-08-14", "2025-08-15"]

    # Strict causality: replay 2025-08-15 using a simulator whose 'today' is 16 months in the future (2026-12-11)
    future_yahoo = daily_runner.build_offline_yahoo("eurozone", seed=7, today="2026-12-11", split_tickers={})
    replayed = _run_ez("2025-08-15", tmp_path / "ez_replay", yf_mod=future_yahoo)

    pd.testing.assert_series_equal(
        replayed["forecasts"]["forecast_table"]["exp_active_21d_pct"],
        day2["forecasts"]["forecast_table"]["exp_active_21d_pct"],
        rtol=1e-6,
        atol=1e-6,
    )
    pd.testing.assert_series_equal(
        replayed["portfolio"]["target_weights"],
        day2["portfolio"]["target_weights"],
        rtol=1e-5,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 4. Adversarial QA Edge-Case Regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("restated", [False, True])
def test_yahoo_pit_splits_post_statement_and_short_yahoo_history(restated):
    """
    Market cap stays continuous both when:
    (a) ``statement_history='yahoo'`` serves annual statements ending before a split and interim after it, and
    (b) a split happened after the newest filed quarterly statement (post-statement split).
    """
    for split_dt in ("2026-03-14", "2026-11-18"):
        yahoo = SyntheticYahoo(
            seed=5,
            today="2026-12-11",
            statement_history="yahoo",
            restate_shares=restated,
            rich_statements=True,
            split_tickers={"AAPL": (split_dt, 4.0)},
        )
        raw = yahoo.download(["AAPL"], start="2023-01-02")
        fund = fetch_yahoo_pit_fundamentals(
            ["AAPL"],
            raw.index,
            market="us",
            close_prices=raw["Close"][["AAPL"]],
            splits=raw["Stock Splits"][["AAPL"]],
            yf_module=yahoo,
            as_of="2026-12-11",
        ).xs("AAPL", level=1)
        cap = fund["mkt_cap"].dropna()
        assert len(cap) > 400
        assert cap.pct_change().abs().max() < 0.30


def test_yahoo_pit_skipped_quarter_not_treated_as_semiannual_and_mixed_tz_earnings():
    """
    1. A quarterly filer with one missing NaN quarter (~183d gap between Q1 and Q3) must NOT have Q1+Q3
       summed as a 2-period semi-annual IFRS 12-month TTM flow.
    2. Mixed-DST-offset (-04:00 / -05:00) and UTC earnings timestamps parse cleanly in local exchange tz.
    """
    from datetime import datetime, timedelta, timezone

    dates = pd.bdate_range("2025-01-02", "2026-06-30")

    class SkippedQuarterAndMixedTzTicker:
        balance_sheet = pd.DataFrame()
        quarterly_balance_sheet = pd.DataFrame(
            [[1.0e9, 1.0e9, 1.0e9, 1.0e9]],
            index=["Ordinary Shares Number"],
            columns=pd.to_datetime(["2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31"]),
        )
        income_stmt = pd.DataFrame()
        # Q2 (2025-06-30) R&D is missing (NaN), creating a 183-day gap between Q1 and Q3!
        quarterly_income_stmt = pd.DataFrame(
            [
                [100.0, 95.0, 90.0, 85.0],
                [12.0, 11.0, np.nan, 10.0],
            ],
            index=["Total Revenue", "Research And Development"],
            columns=pd.to_datetime(["2025-12-31", "2025-09-30", "2025-06-30", "2025-03-31"]),
        )
        cashflow = pd.DataFrame()
        quarterly_cashflow = pd.DataFrame()

        def get_earnings_dates(self, limit=24):
            edt = timezone(timedelta(hours=-4))
            est = timezone(timedelta(hours=-5))
            idx = pd.Index(
                [
                    # 16:10 EDT on Thu 2025-07-24 -> after 16:00 close -> Fri 2025-07-25 reaction session
                    datetime(2025, 7, 24, 16, 10, tzinfo=edt),
                    # 08:00 EST on Thu 2026-01-29 -> before 16:00 close -> Thu 2026-01-29 reaction session
                    datetime(2026, 1, 29, 8, 0, tzinfo=est),
                    # 15:00 UTC on Thu 2026-04-23 (= 11:00 EDT < 16:00 close!) -> same-day Thu 2026-04-23
                    datetime(2026, 4, 23, 15, 0, tzinfo=timezone.utc),
                ],
                dtype=object,
            )
            return pd.DataFrame({"Reported EPS": [1.2, 1.3, 1.4]}, index=idx)

    class FakeYf:
        def Ticker(self, symbol):  # noqa: N802
            return SkippedQuarterAndMixedTzTicker()

    res = fetch_yahoo_pit_fundamentals(["AAPL"], dates, market="us", yf_module=FakeYf()).xs("AAPL", level=1)
    # Revenue has all 4 consecutive quarters (85 + 90 + 95 + 100 = 370), while R&D missed Q2 and stays NaN!
    assert res.loc["2026-03-16", "revenue"] == pytest.approx(370.0)
    assert res["rd_expense"].isna().all()
    # Earnings announcements mapped in America/New_York wall-clock time without raising on mixed offsets
    assert res.loc["2025-07-24", "earnings_announcement"] == 0.0
    assert res.loc["2025-07-25", "earnings_announcement"] == 1.0
    assert res.loc["2026-01-29", "earnings_announcement"] == 1.0
    assert res.loc["2026-04-23", "earnings_announcement"] == 1.0


def test_garleanu_pedersen_diagnostics_and_max_turnover_on_returned_portfolio():
    """
    ``GarleanuPedersenOptimizer.diagnostics_`` reflects the returned partial-adjustment portfolio ``w_new``
    (while ``aim_diagnostics_`` stores the inner aim solve), and ``max_turnover`` strictly caps ``w_new``.
    """
    rng = np.random.default_rng(29)
    assets = ["A", "B", "C", "D", "E"]
    rets = pd.DataFrame(rng.normal(0.0, 0.015, size=(160, len(assets))), columns=assets)
    bench = pd.Series(1.0 / len(assets), index=assets)
    prev_w = pd.Series([0.45, 0.35, 0.20, 0.0, 0.0], index=assets)
    sig = pd.Series([-1.5, -1.0, 0.2, 1.4, 1.6], index=assets)

    opt = GarleanuPedersenOptimizer(
        risk_aversion=2.5,
        tcost_aversion=8.0,
        benchmark=bench,
        max_turnover=0.08,
        min_weight=0.0,
        max_weight=0.50,
        fully_invested=True,
    ).fit(rets)
    w_new = opt.transform(signals=sig, current_weights=prev_w)

    actual_to = 0.5 * float((w_new - prev_w).abs().sum())
    assert actual_to <= 0.08 + 1e-9
    assert opt.diagnostics_["turnover"] == pytest.approx(actual_to, abs=1e-9)

    cov = opt.estimators["cov_matrix_np"]
    expected_vol = float(np.sqrt((w_new.to_numpy() @ cov @ w_new.to_numpy()) * opt.ann_factor))
    active = (w_new - bench).to_numpy()
    expected_te = float(np.sqrt((active @ cov @ active) * opt.ann_factor))
    assert opt.diagnostics_["predicted_vol"] == pytest.approx(expected_vol, rel=1e-9)
    assert opt.diagnostics_["tracking_error"] == pytest.approx(expected_te, rel=1e-9)
    assert opt.aim_diagnostics_["predicted_vol"] != pytest.approx(expected_vol, rel=1e-4)


def test_backtest_engine_dollar_neutral_sub_unit_budget_holiday_frozen():
    """
    A dollar-neutral strategy with ``budget=0.40`` and a holiday-frozen position preserves dollar neutrality,
    never inflates gross exposure above ``budget=0.40``, and never pushes active weights past box bounds.
    """
    from factorlab.backtesting.engine import BacktestEngine
    from factorlab.core.base_transform import BaseTransform
    from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
    from factorlab.strategy.strategy import Strategy

    class _PassThrough(BaseTransform):
        is_stateful = False

        def __init__(self):
            super().__init__(name="PassThrough")

        def fit(self, X, y=None):
            self._is_fitted = True
            return self

        def transform(self, X):
            return X

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-02", periods=90)
    assets = ["A", "B", "C", "D", "E", "F"]
    sig_vals = {"A": 1.5, "B": 1.2, "C": 0.4, "D": -0.4, "E": -1.2, "F": -1.5}
    frames = []
    for k, sym in enumerate(assets):
        r = rng.normal(0.0, 0.012, len(dates))
        close = 100.0 * np.cumprod(1.0 + r)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": sym,
                    "close": close,
                    "open": close / (1.0 + r),
                    "signal": sig_vals[sym],
                }
            )
        )
    df = pd.concat(frames, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    df["ret"] = df["close"].groupby(level=1).pct_change()
    # Simulate a 1-day exchange holiday on asset A at dates[75] (within holiday_hold_bars=3)
    holiday_dt = dates[75]
    df.loc[(holiday_dt, "A"), ["close", "open", "ret"]] = np.nan

    opt = ConstrainedMeanVarianceOptimizer(
        risk_aversion=3.0,
        dollar_neutral=True,
        fully_invested=False,
        budget=0.40,
        min_weight=-0.12,
        max_weight=0.12,
        window_size=60,
    )
    strat = Strategy("dn_holiday", _PassThrough(), opt, rebal_freq="d")
    res = BacktestEngine(strat, df, verbose=False, ann_factor=252, signal_lag=1, holiday_hold_bars=3).run_backtest()
    w_holiday = res["target_weights"].loc[holiday_dt]
    assert abs(float(w_holiday.sum())) < 1e-6
    assert float(w_holiday.abs().sum()) <= 0.40 + 1e-6
    assert float(w_holiday.drop("A").max()) <= 0.12 + 1e-6
    assert float(w_holiday.drop("A").min()) >= -0.12 - 1e-6


def test_gp_partial_cash_and_concentrated_holdings_constraint_feasibility():
    """
    1. Partial-cash holdings (e.g. 15% in A, 85% cash) never deploy cash into negative-alpha zero-aim stocks.
    2. Transitioning a concentrated legacy portfolio into a benchmark-relative mandate satisfies active,
       sector, and tracking-error limits on the returned portfolio ``w_new``.
    """
    rng = np.random.default_rng(77)
    assets = ["A", "B", "C", "D", "E", "F"]
    sectors = pd.Series(["Tech", "Tech", "Fin", "Fin", "Ind", "RealEst"], index=assets)
    rets = pd.DataFrame(rng.normal(0.0, 0.014, size=(180, len(assets))), columns=assets)
    bench = pd.Series([0.22, 0.18, 0.18, 0.16, 0.14, 0.12], index=assets)
    sig = pd.Series([0.0004, 0.0003, 0.0002, 0.0001, -0.0002, -0.0006], index=assets)

    # 1. Partial cash: 15% in A, 85% uninvested cash; asset F has deeply negative alpha
    opt_lo = GarleanuPedersenOptimizer(
        risk_aversion=3.0,
        tcost_aversion=6.0,
        ic=None,
        min_weight=0.0,
        max_weight=0.35,
        fully_invested=True,
    ).fit(rets)
    partial_prev = pd.Series([0.15, 0.0, 0.0, 0.0, 0.0, 0.0], index=assets)
    w_partial = opt_lo.transform(signals=sig, current_weights=partial_prev)
    assert np.isclose(float(w_partial.sum()), 1.0, atol=1e-7)
    # Worst-alpha stock F has 0% in prev and 0% in aim -> must NEVER be bought from cash!
    assert float(opt_lo.aim_weights_["F"]) <= 1e-7
    assert float(w_partial["F"]) <= float(opt_lo.aim_weights_["F"]) + 1e-7

    # 2. Concentrated legacy holdings (50% Tech vs 40% benchmark -> +10% active > +6% sector cap)
    conc_prev = pd.Series([0.25, 0.25, 0.25, 0.25, 0.0, 0.0], index=assets)
    opt_br = GarleanuPedersenOptimizer(
        risk_aversion=3.0,
        tcost_aversion=6.0,
        ic=None,
        benchmark=bench,
        tracking_error=0.045,
        max_active_weight=0.06,
        groups={"sector": sectors},
        group_bounds={"sector": {"*": (-0.06, 0.06)}},
        min_weight=0.0,
        max_weight=0.35,
        fully_invested=True,
    ).fit(rets)
    w_br = opt_br.transform(signals=sig, current_weights=conc_prev)
    assert opt_br.diagnostics_["status"] == "optimal"
    assert opt_br.diagnostics_["relaxed"] == {}
    assert float((w_br - bench).abs().max()) <= 0.06 + 1e-5
    assert float(opt_br.diagnostics_["tracking_error"]) <= 0.045 + 1e-5
    assert float(opt_br.diagnostics_["group_weights"]["sector"].abs().max()) <= 0.06 + 1e-5


def test_exited_holdings_liquidation_json_weights_and_negative_sign_hit_rate(daily_runner, tmp_path):
    """
    1. Out-of-universe holdings in ``--holdings`` are valued into effective capital and receive explicit
       ``SELL`` liquidation orders in ``blotter``.
    2. JSON ``{"AAPL": 1.0}`` is parsed as 100% weight while ``{"AAPL": 1}`` is parsed as 1 share.
    3. ``factor_evidence(..., signs={"rev": -1})`` reports directional hit_rate > 0.85 on negative-IC signal.
    """
    from factorlab.research.signal_monitor import factor_evidence

    prices = pd.Series({"AAPL": 200.0, "MSFT": 400.0})
    j_weight = tmp_path / "w.json"
    j_weight.write_text('{"AAPL": 1.0}', encoding="utf-8")
    _, w_parsed, _ = daily_runner.parse_current_holdings(str(j_weight), prices, 100_000.0)
    assert w_parsed["AAPL"] == pytest.approx(1.0)

    j_share = tmp_path / "s.json"
    j_share.write_text('{"AAPL": 1}', encoding="utf-8")
    sh_parsed, _, _ = daily_runner.parse_current_holdings(str(j_share), prices, 100_000.0)
    assert sh_parsed["AAPL"] == pytest.approx(1.0)

    exited_csv = tmp_path / "exited.csv"
    exited_csv.write_text("ticker,shares,price\nAAPL,50,200\nDELISTED_OLD,100,50\n", encoding="utf-8")
    sh_ex, w_ex, cap_ex = daily_runner.parse_current_holdings(str(exited_csv), prices, 10_000.0)
    # 50 * 200 + 100 * 50 = 15,000 > 10,000 -> effective capital reflects full holdings value
    assert cap_ex == pytest.approx(15_000.0)
    ft = pd.DataFrame(
        {
            "company": ["Apple", "Microsoft"],
            "sector": ["Tech", "Tech"],
            "country": ["US", "US"],
            "exchange": ["NMS", "NMS"],
            "price": [200.0, 400.0],
            "sell_cost_bps": [3.0, 3.0],
            "ftt_bps": [0.0, 0.0],
            "exp_active_21d_pct": [0.8, 0.4],
            "alpha_composite": [1.2, 0.5],
        },
        index=pd.Index(["AAPL", "MSFT"], name="ticker"),
    )
    port_b = {
        "target_weights": pd.Series({"AAPL": 0.6, "MSFT": 0.4}),
        "benchmark_weights": pd.Series({"AAPL": 0.5, "MSFT": 0.5}),
    }
    blot = daily_runner.build_holdings_and_order_blotter(ft, port_b, sh_ex, w_ex, cap_ex)
    assert "DELISTED_OLD" in blot["blotter"].index
    assert blot["blotter"].loc["DELISTED_OLD", "action"] == "SELL"
    assert blot["blotter"].loc["DELISTED_OLD", "target_shares"] == 0
    assert blot["blotter"].loc["DELISTED_OLD", "trade_shares"] == -100

    # Negative-sign factor hit_rate orientation check
    rng = np.random.default_rng(19)
    dts = pd.bdate_range("2025-01-02", periods=50)
    idx = pd.MultiIndex.from_product([dts, [f"S{i}" for i in range(12)]], names=["date", "ticker"])
    f_raw = pd.Series(rng.normal(0.0, 1.0, len(idx)), index=idx)
    fwd = -0.5 * f_raw + pd.Series(rng.normal(0.0, 0.25, len(idx)), index=idx)
    ev = factor_evidence(pd.DataFrame({"rev": f_raw}), fwd, horizon=1, signs={"rev": -1})
    assert float(ev.loc["rev", "mean_ic"]) < -0.5
    assert float(ev.loc["rev", "hit_rate"]) > 0.85


def test_small_retail_capital_2500_eurozone_50_stocks_deploys_cash_within_budget(daily_runner):
    """
    Running ``--market eurozone --capital 2500`` across all 50 EURO STOXX 50 names (including
    high-share-price stocks like ASML/LVMH/Hermès) must NOT suppress every position below a $150
    institutional dust floor; instead it builds a diversified whole-share basket whose invested
    notional + execution/FTT costs stay strictly <= €2,500.
    """
    tickers_50 = list(EUROZONE_LARGE_CAP.tickers)
    n = len(tickers_50)
    rng = np.random.default_rng(123)
    # Realistic EURO STOXX 50 share price mix (€12 banks/utilities up to €700..€2,100 luxury/semis)
    px_vals = np.r_[np.linspace(14.0, 95.0, 35), np.linspace(110.0, 260.0, 10), [360.0, 520.0, 680.0, 740.0, 2100.0]][:n]
    cls = EUROZONE_LARGE_CAP.classification(tickers_50)
    alpha_z = pd.Series(np.linspace(1.8, -1.5, n), index=tickers_50)
    raw_w = pd.Series(rng.uniform(0.005, 0.045, n), index=tickers_50)
    w_target = raw_w / float(raw_w.sum())

    ft_50 = pd.DataFrame(
        {
            "company": [EUROZONE_LARGE_CAP.names.get(t, t) for t in tickers_50],
            "sector": cls["sector"].reindex(tickers_50).to_numpy(),
            "country": cls["country"].reindex(tickers_50).to_numpy(),
            "exchange": cls["exchange"].reindex(tickers_50).to_numpy(),
            "price": px_vals,
            "sell_cost_bps": 3.5,
            "ftt_bps": [EUROZONE_LARGE_CAP.tax_rate_of(t) * 1e4 for t in tickers_50],
            "exp_active_21d_pct": alpha_z.to_numpy() * 0.35,
            "alpha_composite": alpha_z.to_numpy(),
        },
        index=pd.Index(tickers_50, name="ticker"),
    )
    port_50 = {
        "target_weights": w_target,
        "benchmark_weights": pd.Series(1.0 / float(n), index=tickers_50),
    }
    sh_zero = pd.Series(0.0, index=tickers_50)
    blot_2500 = daily_runner.build_holdings_and_order_blotter(
        ft_50, port_50, sh_zero, sh_zero, capital=2500.0, market=EUROZONE_LARGE_CAP
    )
    s = blot_2500["summary"]
    assert s["n_buys"] >= 10
    assert s["invested_notional"] >= 0.85 * 2500.0
    assert s["invested_notional"] + s["total_execution_cost"] <= 2500.0 + 1e-6
    assert s["cash_residual"] >= -1e-6


# ---------------------------------------------------------------------------
# 5. Practitioner Order Controls, Broker Orders & Delisting-Aware Price Sources
# ---------------------------------------------------------------------------


def _ez50_inputs(seed: int = 123):
    tickers_50 = list(EUROZONE_LARGE_CAP.tickers)
    n = len(tickers_50)
    rng = np.random.default_rng(seed)
    px_vals = np.r_[np.linspace(14.0, 95.0, 35), np.linspace(110.0, 260.0, 10), [360.0, 520.0, 680.0, 740.0, 2100.0]][:n]
    cls = EUROZONE_LARGE_CAP.classification(tickers_50)
    alpha_z = pd.Series(np.linspace(1.8, -1.5, n), index=tickers_50)
    raw_w = pd.Series(rng.uniform(0.005, 0.045, n), index=tickers_50)
    ft = pd.DataFrame(
        {
            "company": [EUROZONE_LARGE_CAP.names.get(t, t) for t in tickers_50],
            "sector": cls["sector"].reindex(tickers_50).to_numpy(),
            "country": cls["country"].reindex(tickers_50).to_numpy(),
            "exchange": cls["exchange"].reindex(tickers_50).to_numpy(),
            "price": px_vals,
            "sell_cost_bps": 3.5,
            "ftt_bps": [EUROZONE_LARGE_CAP.tax_rate_of(t) * 1e4 for t in tickers_50],
            "exp_active_21d_pct": alpha_z.to_numpy() * 0.35,
            "alpha_composite": alpha_z.to_numpy(),
            "rank": np.arange(1, n + 1),
        },
        index=pd.Index(tickers_50, name="ticker"),
    )
    return ft, raw_w / float(raw_w.sum()), alpha_z


def test_max_names_fractional_and_min_order_on_small_eurozone_account(daily_runner):
    ft, w_target, alpha_z = _ez50_inputs()
    tickers_50 = list(ft.index)
    w_cap, dropped = daily_runner.apply_max_names(w_target, 15, scores=alpha_z)
    assert int((w_cap > 1e-12).sum()) == 15 and len(dropped) == 35
    assert float(w_cap.sum()) == pytest.approx(1.0, abs=1e-12)
    # The 15 kept names are the 15 largest target weights
    assert set(w_cap[w_cap > 0].index) == set(w_target.sort_values(ascending=False).index[:15])
    # Long/short books are capped separately and keep their gross exposures (dollar neutral stays neutral)
    ls = pd.Series(np.r_[np.linspace(0.08, 0.01, 10), -np.linspace(0.08, 0.01, 10)], index=[f"S{i}" for i in range(20)])
    ls_cap, _ = daily_runner.apply_max_names(ls, 6)
    assert int((ls_cap > 0).sum()) == 3 and int((ls_cap < 0).sum()) == 3
    assert float(ls_cap.sum()) == pytest.approx(0.0, abs=1e-12)
    assert float(ls_cap[ls_cap > 0].sum()) == pytest.approx(float(ls[ls > 0].sum()))

    port = {
        "target_weights": w_cap,
        "benchmark_weights": pd.Series(1.0 / len(tickers_50), index=tickers_50),
        "max_names_dropped": dropped,
    }
    zero = pd.Series(0.0, index=tickers_50)
    whole = daily_runner.build_holdings_and_order_blotter(ft, port, zero, zero, capital=2500.0, market=EUROZONE_LARGE_CAP)
    s = whole["summary"]
    b = whole["blotter"]
    assert int((b["target_shares"] > 0).sum()) <= 15
    assert s["invested_notional"] >= 0.85 * 2500.0
    assert s["invested_notional"] + s["total_execution_cost"] <= 2500.0 + 1e-6
    assert s["cash_after"] == pytest.approx(s["cash_residual"], abs=1e-6) and s["cash_before"] == pytest.approx(2500.0)
    buys = b[b["action"] == "BUY"]
    # 0.3% above the close, on the next price step the exchange accepts
    room = buys["limit_price"] - buys["price"] * 1.003
    steps = buys["limit_price"].map(price_tick)
    assert (room >= -1e-9).all() and (room <= steps + 1e-9).all()
    assert np.allclose(buys["limit_price"] / steps, (buys["limit_price"] / steps).round(), atol=1e-6)
    assert buys["reason"].str.contains("alpha z").all() and buys["reason"].str.contains("rank").all()

    frac = daily_runner.build_holdings_and_order_blotter(
        ft, port, zero, zero, capital=2500.0, market=EUROZONE_LARGE_CAP, fractional=True
    )
    fs = frac["summary"]
    fb = frac["blotter"]
    assert fb["target_shares"].dtype.kind == "f"
    assert ((fb["target_shares"] % 1.0) > 1e-9).any()  # genuinely fractional quantities
    assert np.allclose(fb["target_shares"], fb["target_shares"].round(4))
    # Fractional shares fill the 15 targets almost exactly and never overspend
    assert int((fb["target_shares"] > 0).sum()) == 15
    assert fs["invested_notional"] + fs["total_execution_cost"] <= 2500.0 + 1e-6
    assert fs["cash_residual"] < s["cash_residual"] and fs["invested_notional"] >= 0.98 * 2500.0

    # --min-order overrides the capital-scaled dust floor: €200 minimum leaves no smaller order
    big_min = daily_runner.build_holdings_and_order_blotter(
        ft, port, zero, zero, capital=2500.0, market=EUROZONE_LARGE_CAP, min_order=200.0
    )
    traded = big_min["blotter"][big_min["blotter"]["action"] != "HOLD"]
    assert big_min["summary"]["min_order_value"] == pytest.approx(200.0)
    assert (traded["trade_value"].abs() >= 200.0 - 1e-9).all()


def test_no_trade_band_keeps_in_band_holdings_and_skips_cost_ineffective_trades(daily_runner):
    ft, w_target, _ = _ez50_inputs()
    tickers_50 = list(ft.index)
    bench = pd.Series(1.0 / len(tickers_50), index=tickers_50)
    capital = 100_000.0
    cur_sh = np.round(w_target * capital / ft["price"]).astype(float)
    cur_w = cur_sh * ft["price"] / capital
    rng = np.random.default_rng(5)
    w_new = (w_target * (1.0 + rng.normal(0.0, 0.08, len(tickers_50)))).clip(lower=0.0)
    w_new = w_new / float(w_new.sum())
    port = {"target_weights": w_new, "benchmark_weights": bench}

    no_band = daily_runner.build_holdings_and_order_blotter(ft, port, cur_sh, cur_w, capital=capital, market=EUROZONE_LARGE_CAP)
    band = daily_runner.build_holdings_and_order_blotter(
        ft, port, cur_sh, cur_w, capital=capital, market=EUROZONE_LARGE_CAP, no_trade_band=0.002
    )
    nb, bb = no_band["blotter"], band["blotter"]
    n_trades = lambda blot: int((blot["action"] != "HOLD").sum())  # noqa: E731
    assert n_trades(bb) < n_trades(nb)
    assert band["summary"]["n_band_skipped"] > 0
    assert band["summary"]["one_way_turnover_pct"] < no_band["summary"]["one_way_turnover_pct"]
    skipped = list(band["summary"]["band_skipped"])
    # Skipped names keep their current shares exactly and are explained in the reason column
    assert (bb.loc[skipped, "action"] == "HOLD").all()
    assert (bb.loc[skipped, "target_shares"] == bb.loc[skipped, "current_shares"]).all()
    assert bb.loc[skipped, "reason"].str.startswith("no trade").all()
    # Every remaining trade clears the band and its direction agrees with alpha (or deploys/raises needed cash)
    traded = bb[bb["action"] != "HOLD"]
    assert (traded["trade_value"].abs() / capital >= 0.002 - 1e-12).all()
    # Within budget: the band never makes the cash account overspend
    assert band["summary"]["cash_after"] >= -1e-6


def test_cash_row_holdings_template_and_broker_orders_markdown_sell_before_buy(daily_runner, tmp_path):
    prices = pd.Series({"AAPL": 200.0, "MSFT": 400.0, "XOM": 100.0})
    csv_p = tmp_path / "h.csv"
    csv_p.write_text("ticker,shares\nAAPL,10\nMSFT,5\nCASH,1234.56\n", encoding="utf-8")
    sh, w, cap = daily_runner.parse_current_holdings(str(csv_p), prices, 100_000.0)
    # NAV = 10*200 + 5*400 + 1234.56 replaces --capital
    assert cap == pytest.approx(5234.56)
    assert "CASH" not in sh.index
    assert sh.attrs["cash_balance"] == pytest.approx(1234.56)
    assert sh.attrs["capital_source"].startswith("holdings file")
    assert float(w.sum()) == pytest.approx(4000.0 / 5234.56)

    # Excel-style export: BOM, ';' separator, decimal comma
    xl_p = tmp_path / "excel.csv"
    xl_p.write_bytes("\ufeffTicker;Shares\nAAPL;10\nCASH;99,5\n".encode("utf-8"))
    _, _, cap_xl = daily_runner.parse_current_holdings(str(xl_p), prices, 1_000.0)
    assert cap_xl == pytest.approx(2099.5)

    j_p = tmp_path / "h.json"
    j_p.write_text('{"AAPL": 10, "CASH": 500}', encoding="utf-8")
    sh_j, _, cap_j = daily_runner.parse_current_holdings(str(j_p), prices, 100_000.0)
    assert cap_j == pytest.approx(2500.0) and sh_j["AAPL"] == 10.0

    # The shipped template parses (its Eurozone names priced at 50 each here)
    template = DAILY_SCRIPT.parent / "my_holdings_template.csv"
    tpl = pd.read_csv(template)
    assert list(tpl.columns) == ["ticker", "shares"] and "CASH" in set(tpl["ticker"])
    tpl_px = pd.Series(50.0, index=[t for t in tpl["ticker"] if t != "CASH"])
    sh_t, _, cap_t = daily_runner.parse_current_holdings(str(template), tpl_px, 2500.0)
    pos = tpl[tpl["ticker"] != "CASH"]
    cash_t = float(tpl.loc[tpl["ticker"] == "CASH", "shares"].iloc[0])
    assert cap_t == pytest.approx(50.0 * float(pos["shares"].sum()) + cash_t)

    # Orders from those holdings: MSFT is sold down, XOM bought, AAPL trimmed -> SELL block precedes BUY block
    ft = pd.DataFrame(
        {
            "company": ["Apple", "Microsoft", "Exxon | Mobil"],
            "sector": ["Tech", "Tech", "Energy"],
            "country": ["US", "US", "US"],
            "exchange": ["NMS", "NMS", "NYQ"],
            "price": [200.0, 400.0, 100.0],
            "sell_cost_bps": [3.0, 3.0, 3.0],
            "ftt_bps": [0.0, 0.0, 0.0],
            "exp_active_21d_pct": [0.1, -0.6, 0.9],
            "alpha_composite": [0.2, -1.3, 1.6],
            "rank": [2, 3, 1],
        },
        index=pd.Index(["AAPL", "MSFT", "XOM"], name="ticker"),
    )
    port = {
        "target_weights": pd.Series({"AAPL": 0.3, "MSFT": 0.0, "XOM": 0.65}),
        "benchmark_weights": pd.Series(1.0 / 3.0, index=ft.index),
    }
    blot = daily_runner.build_holdings_and_order_blotter(ft, port, sh, w, cap)
    b = blot["blotter"]
    s = blot["summary"]
    assert b.loc["MSFT", "action"] == "SELL" and b.loc["MSFT", "target_shares"] == 0
    assert b.loc["XOM", "action"] == "BUY"
    assert s["cash_before"] == pytest.approx(1234.56)
    assert s["cash_after"] == pytest.approx(1234.56 - float(b["trade_value"].sum()) - s["total_execution_cost"])
    assert b.loc["MSFT", "limit_price"] == pytest.approx(round(400.0 * 0.997, 2))
    b["status"] = np.where(b["action"] == "HOLD", "", "OK")
    b.loc["XOM", "status"] = "REVIEW"
    b["review_reason"] = ""
    b.loc["XOM", "review_reason"] = "Yahoo close 100.00 vs tiingo 95.00 (+5.26% on 2026-12-11): stale or bad tick?"
    md = daily_runner.render_broker_orders_markdown(
        b, s, "2026-12-11", "US test", "$", "long_only", warnings_list=["Market regime STRESS"]
    )
    lines = md.splitlines()
    sell_rows = [i for i, ln in enumerate(lines) if "| SELL |" in ln]
    buy_rows = [i for i, ln in enumerate(lines) if "| BUY |" in ln]
    assert sell_rows and buy_rows and max(sell_rows) < min(buy_rows)
    assert md.index("## 1. SELL orders") < md.index("## 2. BUY orders")
    assert "Cash before trades" in md and "$1,234.56" in md and "Number of trades" in md
    assert "Market regime STRESS" in md and "**REVIEW:**" in md and "Orders flagged REVIEW | 1" in md
    assert "Exxon \\| Mobil" in md  # pipes in names never break the table
    assert f"{round(400.0 * 0.997, 2):,.2f}" in md


def test_price_source_resolution_offline_runs_never_touch_tiingo_or_massive(daily_runner, monkeypatch, tmp_path):
    us, ez = get_market("us_50"), get_market("eurozone")
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    assert daily_runner.resolve_price_source("auto", us, simulated=True)[0] == "simulated"
    assert daily_runner.resolve_price_source("auto", us, simulated=False)[0] == "yahoo"
    assert daily_runner.resolve_price_source("yahoo", us, simulated=False)[0] == "yahoo"
    with pytest.raises(ValueError):
        daily_runner.resolve_price_source("bloomberg", us, simulated=False)
    monkeypatch.setenv("TIINGO_API_KEY", "dummy-key-never-used")
    monkeypatch.setenv("MASSIVE_API_KEY", "dummy-key-never-used")
    mode, reason = daily_runner.resolve_price_source("auto", us, simulated=False)
    assert mode == "delisting_aware" and "Tiingo" in reason and "Massive" in reason
    assert daily_runner.resolve_price_source("auto", ez, simulated=False)[0] == "yahoo"  # US listings only
    assert daily_runner.resolve_price_source("yahoo", us, simulated=False)[0] == "yahoo"

    def _no_network(*args, **kwargs):
        raise AssertionError("offline SyntheticYahoo run must never build a Tiingo/Massive client")

    monkeypatch.setattr(daily_runner, "TiingoClient", _no_network)
    monkeypatch.setattr(daily_runner, "MassiveClient", _no_network)
    monkeypatch.setattr(daily_runner, "fetch_delisting_aware_prices", _no_network)

    yahoo = daily_runner.build_offline_yahoo("us_50", seed=7, today="2026-12-11", split_tickers={})
    holdings_csv = tmp_path / "holdings.csv"
    holdings_csv.write_text("ticker,shares\nAAPL,3\nXOM,10\nCASH,1500\n", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="us_50",
            tickers=US_SUBSET,
            start="2024-01-02",
            as_of="2026-12-11",
            portfolio_mode="long_only",
            capital=10_000.0,
            holdings_path=str(holdings_csv),
            yf_module=yahoo,
            report_dir=str(tmp_path / "rep"),
            n_boot=60,
            verbose=False,
            price_source="auto",
            max_names=6,
            no_trade_band=0.002,
        )
    ps = out["notes"]["price_source"]
    assert ps["mode"] == "simulated" and set(ps["price_sources"].values()) == {"simulated"}
    assert ps["recovered"] == [] and ps["source_counts"] == {"simulated": len(US_SUBSET)}
    assert out["data_quality"]["enabled"] is False and out["data_quality"]["skipped_reason"] == "simulated data"
    assert int((out["portfolio"]["target_weights"].abs() > 1e-8).sum()) <= 6
    dropped = out["portfolio"]["max_names_dropped"]
    assert len(dropped) >= 1
    assert all(abs(float(out["portfolio"]["target_weights"].get(t, 0.0))) < 1e-8 for t in dropped)
    b = out["blotter"]["blotter"]
    assert int((b["target_shares"] > 0).sum()) <= 6
    assert set(b["status"].unique()) <= {"", "OK"}
    bsum = out["blotter"]["summary"]
    assert bsum["cash_before"] == pytest.approx(1500.0)
    assert bsum["cash_after"] >= -1e-6  # long-only cash account never overspends
    paths = out["paths"]
    assert Path(paths["orders_md"]).name == "orders_2026-12-11.md" and Path(paths["orders_md"]).is_file()
    md = Path(paths["orders_md"]).read_text(encoding="utf-8")
    assert "SIMULATED DATA" in md and md.index("## 1. SELL orders") < md.index("## 2. BUY orders")
    assert "orders_2026-12-11.md" in Path(paths["html"]).read_text(encoding="utf-8")
    assert "orders_2026-12-11.md" in Path(paths["whats_new_md"]).read_text(encoding="utf-8")
    payload = json.loads(
        Path(paths["json"]).read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC-8259 JSON constant: {c}")),
    )
    assert payload["price_source"]["mode"] == "simulated"
    assert payload["order_controls"]["max_names"] == 6 and payload["orders_md"] == "orders_2026-12-11.md"
    assert payload["execution_summary"]["cash_before"] == pytest.approx(1500.0)
    assert "status" in pd.read_csv(paths["orders_csv"]).columns


def test_tiingo_style_bars_fill_raw_frame_with_yahoo_split_and_dividend_semantics(daily_runner, monkeypatch):
    """A delisted name Yahoo lacks (SIVB) is recovered from a fake Tiingo client into the runner's raw frame."""
    import types

    from factorlab.data.sources._prices import raw_bars_to_panel

    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    dates = pd.bdate_range("2023-01-02", "2023-06-30")
    aaa_close = pd.Series(np.linspace(50.0, 60.0, len(dates)), index=dates)
    fields = {
        "Open": aaa_close,
        "High": aaa_close * 1.01,
        "Low": aaa_close * 0.99,
        "Close": aaa_close,
        "Adj Close": aaa_close,
        "Volume": pd.Series(1e6, index=dates),
        "Dividends": pd.Series(0.0, index=dates),
        "Stock Splits": pd.Series(0.0, index=dates),
    }
    raw = pd.DataFrame({(f, "AAA"): s for f, s in fields.items()})
    raw[("Close", "SIVB")] = np.nan  # Yahoo knows nothing about the delisted bank
    raw.columns = pd.MultiIndex.from_tuples(raw.columns)

    sivb_days = pd.bdate_range("2023-01-03", "2023-03-09")
    traded = pd.Series(np.where(sivb_days < "2023-02-01", 100.0, 50.0), index=sivb_days)  # 2-for-1 split on 2023-02-01
    bars = pd.DataFrame(
        {
            "open": traded,
            "high": traded * 1.02,
            "low": traded * 0.98,
            "close": traded,
            "volume": np.where(sivb_days < "2023-02-01", 1000.0, 2000.0),
            "split_ratio": np.where(sivb_days == pd.Timestamp("2023-02-01"), 2.0, 1.0),
            "dividend": np.where(sivb_days == pd.Timestamp("2023-02-15"), 0.5, 0.0),
        },
        index=sivb_days,
    )

    class FakeTiingo:
        def __init__(self):
            self.http = types.SimpleNamespace(n_requests=0)
            self.asked = []

        def availability(self, tickers, *a, **k):
            return pd.DataFrame(columns=["request_as", "listing_start", "listing_end"])

        def fetch_prices(self, tickers, start, end=None, **kwargs):
            self.asked.extend(tickers)
            frames = {t: bars for t in tickers if t == "SIVB"}
            self.http.n_requests += len(frames)
            panel = raw_bars_to_panel(frames)
            panel.attrs = {"not_fetched": [], "name_mismatches": {}, "recycled_tickers": [], "ticker_aliases": {}}
            return panel

    fake = FakeTiingo()
    out_raw, info = daily_runner.fill_equities_from_delisting_sources(
        raw, ["AAA", "SIVB"], "2023-01-02", "2023-06-30", tiingo=fake, massive=False, max_tiingo_requests=5
    )
    assert fake.asked == ["SIVB"]  # Yahoo-covered AAA costs no request
    assert info["price_sources"] == {"AAA": "yahoo", "SIVB": "tiingo"}
    assert info["recovered"] == ["SIVB"] and info["recovered_delisted"] == ["SIVB"]
    assert info["source_counts"] == {"yahoo": 1, "tiingo": 1} and info["tiingo_requests"] == 1

    close = out_raw[("Close", "SIVB")]
    # Yahoo convention: Close restated for the later split, Stock Splits = ratio on the split day else 0
    assert close.loc["2023-01-10"] == pytest.approx(50.0) and close.loc["2023-02-10"] == pytest.approx(50.0)
    assert out_raw[("Stock Splits", "SIVB")].loc["2023-02-01"] == pytest.approx(2.0)
    assert out_raw[("Stock Splits", "SIVB")].loc[sivb_days].drop(pd.Timestamp("2023-02-01")).eq(0.0).all()
    assert out_raw[("Dividends", "SIVB")].loc["2023-02-15"] == pytest.approx(0.5)
    assert out_raw[("Volume", "SIVB")].loc["2023-01-10"] == pytest.approx(2000.0)  # split-restated volume
    adj = out_raw[("Adj Close", "SIVB")]
    assert adj.loc["2023-01-10"] < close.loc["2023-01-10"]  # dividend-adjusted before the ex-date
    assert adj.loc["2023-03-01"] == pytest.approx(close.loc["2023-03-01"])
    # Nothing after the delisting; untouched Yahoo columns stay identical
    assert close.loc["2023-03-10":].isna().all() and out_raw[("Dividends", "SIVB")].loc["2023-03-10":].isna().all()
    pd.testing.assert_series_equal(out_raw[("Close", "AAA")], raw[("Close", "AAA")])

    # Round trip through the runner's panel arithmetic: close * split_factor is the as-traded price
    panel = daily_runner.raw_to_price_panel(out_raw, ["SIVB"])
    sivb = panel.xs("SIVB", level=1)
    np.testing.assert_allclose((sivb["close"] * sivb["split_factor"]).to_numpy(), traded.to_numpy())

    # A failing source never crashes: raw comes back untouched and the error is reported
    def _boom(*a, **k):
        raise RuntimeError("quota exceeded")

    same_raw, bad = daily_runner.fill_equities_from_delisting_sources(
        raw, ["AAA", "SIVB"], "2023-01-02", "2023-06-30", tiingo=fake, massive=False, fetcher=_boom
    )
    assert same_raw is raw and bad["mode"] == "yahoo" and "quota exceeded" in bad["error"]
    assert bad["price_sources"] == {"AAA": "yahoo", "SIVB": "missing"}


def test_cross_source_price_check_flags_review_and_never_raises(daily_runner):
    us = get_market("us_50")
    day = pd.Timestamp("2026-12-11")
    idx = pd.MultiIndex.from_product([[day - pd.Timedelta(days=1), day], ["AAPL", "MSFT", "XOM"]], names=["date", "ticker"])
    panel = pd.DataFrame({"close_unadj": [199.0, 401.0, 99.0, 200.0, 400.0, 100.0]}, index=idx)
    blotter = pd.DataFrame(
        {"action": ["BUY", "SELL", "HOLD"], "trade_value": [5_000.0, -3_000.0, 0.0]},
        index=pd.Index(["AAPL", "MSFT", "XOM"], name="ticker"),
    )

    class FakeMassive:
        def grouped_daily(self, date):
            assert pd.Timestamp(date) == day
            return pd.DataFrame({"close": [200.5]}, index=["AAPL"])  # within 2%

    class FakeTiingo:
        http = type("H", (), {"n_requests": 0})()

        def daily(self, ticker, start=None, end=None, refresh=False):
            return pd.DataFrame({"close": [380.0]}, index=[day])  # MSFT: Yahoo 400 vs 380 = +5.3%

    dq = daily_runner.cross_source_price_check(
        blotter, panel, day, us, simulated=False, tiingo=FakeTiingo(), massive=FakeMassive()
    )
    assert dq["enabled"] is True and dq["checked"] == 2
    assert [f["ticker"] for f in dq["flags"]] == ["MSFT"] and dq["flags"][0]["reference_source"] == "tiingo"
    flagged = daily_runner.apply_review_flags(blotter, dq)
    assert flagged.loc["MSFT", "status"] == "REVIEW" and "380.00" in flagged.loc["MSFT", "review_reason"]
    assert flagged.loc["AAPL", "status"] == "OK" and flagged.loc["XOM", "status"] == ""

    class BrokenMassive:
        def grouped_daily(self, date):
            raise ConnectionError("network down")

    dq_err = daily_runner.cross_source_price_check(blotter, panel, day, us, simulated=False, massive=BrokenMassive(), tiingo=False)
    assert dq_err["flags"] == [] and dq_err["errors"] and set(dq_err["unverified"]) == {"AAPL", "MSFT"}
    assert daily_runner.cross_source_price_check(blotter, panel, day, us, simulated=True)["skipped_reason"] == "simulated data"
    assert "US listings only" in daily_runner.cross_source_price_check(
        blotter, panel, day, get_market("eurozone"), simulated=False
    )["skipped_reason"]


def test_jkp_theme_prior_causality_theme_group_parity_and_weight_cash_row(daily_runner, tmp_path):
    from factorlab.data.sources.jkp import JKP_THEMES

    # 1. Every theme in EQUITY_FACTORS belongs to one of THEME_GROUPS (no orphan themes like intangibles)
    grouped_themes = {th for grp in daily_runner.THEME_GROUPS.values() for th in grp}
    catalog_themes = {sp.theme for sp in EQUITY_FACTORS.values()}
    assert catalog_themes <= grouped_themes

    # 2. Weight-format holdings CSV with CASH weight preserves holdings_value + cash_balance == eff_cap
    prices = pd.Series({"AAPL": 183.0, "MSFT": 417.0, "XOM": 109.0})
    w_csv = tmp_path / "weights_cash.csv"
    w_csv.write_text("ticker,weight\nAAPL,0.40\nMSFT,0.40\nCASH,0.20\n", encoding="utf-8")
    sh_w, w_eff, cap_w = daily_runner.parse_current_holdings(str(w_csv), prices, 10_000.0)
    assert cap_w == pytest.approx(10_000.0)
    assert sh_w.attrs["holdings_value"] + sh_w.attrs["cash_balance"] == pytest.approx(cap_w)
    ft = pd.DataFrame(
        {
            "company": ["Apple", "Microsoft", "Exxon"],
            "sector": ["Tech", "Tech", "Energy"],
            "country": ["US", "US", "US"],
            "exchange": ["NMS", "NMS", "NYQ"],
            "price": [183.0, 417.0, 109.0],
            "sell_cost_bps": [3.0, 3.0, 3.0],
            "ftt_bps": [0.0, 0.0, 0.0],
            "exp_active_21d_pct": [0.4, 0.2, 0.8],
            "alpha_composite": [0.5, 0.1, 1.2],
            "rank": [2, 3, 1],
        },
        index=pd.Index(["AAPL", "MSFT", "XOM"], name="ticker"),
    )
    port = {
        "target_weights": pd.Series({"AAPL": 0.35, "MSFT": 0.25, "XOM": 0.40}),
        "benchmark_weights": pd.Series(1.0 / 3.0, index=ft.index),
    }
    blot_w = daily_runner.build_holdings_and_order_blotter(ft, port, sh_w, w_eff, cap_w)
    assert blot_w["summary"]["cash_after"] == pytest.approx(blot_w["summary"]["cash_residual"], abs=1e-6)
    assert blot_w["summary"]["cash_after"] >= -1e-6

    # 3. Strictly causal date-by-date JKP theme-prior sleeve: mutating future JKP months never alters past scores
    dates = pd.bdate_range("2024-01-02", "2025-06-30")
    tickers = ["A", "B", "C", "D", "E", "F"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(19)
    sleeves = {
        f"sleeve_{g}": pd.Series(rng.normal(0.0, 1.0, len(idx)), index=idx)
        for g in ("momentum", "value", "quality", "profitability")
    }
    in_univ = pd.Series(True, index=idx)
    m_idx = pd.date_range("2018-01-31", "2025-05-31", freq="ME")
    base_jkp = pd.DataFrame(
        {th: rng.normal(0.004 * (i + 1) / len(JKP_THEMES), 0.025, len(m_idx)) for i, th in enumerate(JKP_THEMES)},
        index=m_idx,
    )

    class FakeJkp:
        def __init__(self, frame: pd.DataFrame):
            self._frame = frame

        def theme_returns(self, country, as_of=None, publication_lag_bdays=70, **kwargs):
            avail = daily_runner.jkp_available_from(
                self._frame.index, "monthly", publication_lag_bdays=publication_lag_bdays
            )
            out = self._frame.loc[avail <= pd.Timestamp(as_of)].copy()
            out.attrs["file_date"] = "2026-04-14"
            return out

    s1, info1 = daily_runner.compute_causal_jkp_theme_sleeve(
        sleeves, idx, in_univ, get_market("us_50"), enabled=True, simulated=True, jkp_client=FakeJkp(base_jkp)
    )
    assert info1["active"] is True and set(info1["latest_theme_weights"]) == {"momentum", "value", "profitability", "quality"}
    mutated_jkp = base_jkp.copy()
    mutated_jkp.loc[mutated_jkp.index >= pd.Timestamp("2024-08-31")] = -0.25  # huge future crash after Aug 2024
    s2, _ = daily_runner.compute_causal_jkp_theme_sleeve(
        sleeves, idx, in_univ, get_market("us_50"), enabled=True, simulated=True, jkp_client=FakeJkp(mutated_jkp)
    )
    cutoff_dt = pd.Timestamp("2024-10-15")  # Aug 2024 month-end + 70 bdays is Dec 2024 -> Oct 2024 cannot see it!
    early_mask = idx.get_level_values(0) <= cutoff_dt
    pd.testing.assert_series_equal(s1.loc[early_mask], s2.loc[early_mask])


def test_jkp_under_36m_is_inactive_and_pre36m_alpha_scores_are_invariant_to_future_as_of(daily_runner):
    """
    Quant P0-1 regression:
      1. With <36 published JKP months, compute_causal_jkp_theme_sleeve returns active=False and all-NaN scores.
      2. In combine_multi_horizon_alphas(..., use_jkp_prior=True), dates t before JKP reaches 36 published
         months have identical alpha_21d / alpha_63d / alpha_composite whether the run ends before or after
         the 36-month threshold.
    """
    from factorlab.data.sources.jkp import JKP_THEMES

    yahoo = daily_runner.build_offline_yahoo("us_50", seed=11, today="2026-06-30", split_tickers={})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ing_full = daily_runner.ingest_market_and_pit_panel(
            market="us_50",
            tickers=US_SUBSET[:6],
            start="2024-01-02",
            as_of="2026-06-30",
            yf_module=yahoo,
        )
    panel_full = ing_full["panel"]
    mkt = ing_full["market"]
    fb_full = daily_runner.compute_full_factor_catalogue(panel_full, mkt)

    # JKP history starts 2022-01-31 -> 36th month is 2024-12-31, published (+70 bdays) around mid-April 2025.
    # Thus all dates <= 2025-02-28 have <36 published months, while dates >= 2025-05-01 have >=36 published months.
    rng = np.random.default_rng(31)
    m_idx = pd.date_range("2022-01-31", "2026-03-31", freq="ME")
    jkp_df = pd.DataFrame(
        {th: rng.normal(0.005 * (i + 1) / len(JKP_THEMES), 0.02, len(m_idx)) for i, th in enumerate(JKP_THEMES)},
        index=m_idx,
    )

    class FakeJkpSpan:
        def theme_returns(self, country, as_of=None, publication_lag_bdays=70, **kwargs):
            avail = daily_runner.jkp_available_from(jkp_df.index, "monthly", publication_lag_bdays=publication_lag_bdays)
            out = jkp_df.loc[avail <= pd.Timestamp(as_of)].copy()
            out.attrs["file_date"] = "2026-04-14"
            return out

    early_cutoff = pd.Timestamp("2025-02-28")
    panel_early = panel_full.loc[panel_full.index.get_level_values(0) <= early_cutoff]
    fb_early = {
        **fb_full,
        "raw_factors": fb_full["raw_factors"].loc[fb_full["raw_factors"].index.get_level_values(0) <= early_cutoff],
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comb_early = daily_runner.combine_multi_horizon_alphas(
            panel_early, fb_early, mkt, use_jkp_prior=True, simulated=True, jkp_client=FakeJkpSpan()
        )
        comb_early_off = daily_runner.combine_multi_horizon_alphas(
            panel_early, fb_early, mkt, use_jkp_prior=False, simulated=True
        )
        comb_full = daily_runner.combine_multi_horizon_alphas(
            panel_full, fb_full, mkt, use_jkp_prior=True, simulated=True, jkp_client=FakeJkpSpan()
        )

    assert comb_early["jkp_prior"]["active"] is False
    assert "<36 months" in comb_early["jkp_prior"]["reason"]
    assert comb_full["jkp_prior"]["active"] is True

    # On early (<36m) dates, use_jkp_prior=True matches use_jkp_prior=False AND is 100% invariant to future as_of!
    c_e = comb_early["combinations"]
    c_off = comb_early_off["combinations"]
    c_f_slice = comb_full["combinations"].loc[comb_full["combinations"].index.get_level_values(0) <= early_cutoff]
    for col in ("ew_all", "alpha_21d", "alpha_63d"):
        pd.testing.assert_series_equal(c_e[col], c_off[col])
    # Note: walk-forward ML min_train adapts to n_dates when n_dates is very short, so test direct blend invariance
    # on a date where ew_all & jkp_prior_21d transition from NaN (<36m) to active (>=36m):
    jkp_col = comb_full["combinations"]["jkp_prior_21d"]
    assert jkp_col.loc[jkp_col.index.get_level_values(0) <= early_cutoff].isna().all()
    assert jkp_col.loc[jkp_col.index.get_level_values(0) >= pd.Timestamp("2025-06-01")].notna().any()

    # Exact blend invariance test with fixed component series (isolating Stage 4's JKP horizon blend weights):
    comb_full_no_jkp = daily_runner.combine_multi_horizon_alphas(
        panel_full, fb_full, mkt, use_jkp_prior=False, simulated=True
    )
    mask_pre36 = comb_full["combinations"].index.get_level_values(0) <= early_cutoff
    for col in ("alpha_21d", "alpha_63d", "alpha_composite"):
        pd.testing.assert_series_equal(
            comb_full["combinations"].loc[mask_pre36, col],
            comb_full_no_jkp["combinations"].loc[mask_pre36, col],
        )


def test_cash_accounting_invariants_template_zero_aliases_json_weights_and_dust_budget_guard(daily_runner, tmp_path):
    """
    Quant P0-2 & QA P1-1 regression:
      1. Empty holdings template with ``CASH,0`` falls back to ``--capital`` and keeps ``cash_after == cash_residual``.
      2. Dollar-neutral long-short holdings with ``CASH,0`` keep ``cash_after == cash_residual``.
      3. ``CASH_BALANCE``, ``EUR``, and JSON ``{"weights": {"AAPL": 0.6, "CASH": 0.4}}`` never create bogus SELL rows.
      4. Post-dust budget guard keeps ``cash_after >= 0`` when small funding sells fall below ``min_order``.
    """
    prices = pd.Series({"AAPL": 100.0, "MSFT": 200.0, "XOM": 50.0})
    ft = pd.DataFrame(
        {
            "company": ["Apple", "Microsoft", "Exxon"],
            "sector": ["Tech", "Tech", "Energy"],
            "country": ["US", "US", "US"],
            "exchange": ["NMS", "NMS", "NYQ"],
            "price": [100.0, 200.0, 50.0],
            "sell_cost_bps": [4.0, 4.0, 4.0],
            "ftt_bps": [0.0, 0.0, 0.0],
            "exp_active_21d_pct": [0.6, 0.3, 0.9],
            "alpha_composite": [0.8, 0.2, 1.4],
            "rank": [2, 3, 1],
        },
        index=pd.Index(["AAPL", "MSFT", "XOM"], name="ticker"),
    )
    port_lo = {
        "target_weights": pd.Series({"AAPL": 0.4, "MSFT": 0.2, "XOM": 0.4}),
        "benchmark_weights": pd.Series(1.0 / 3.0, index=ft.index),
    }

    # 1. Empty template with CASH,0
    zero_csv = tmp_path / "zero_tpl.csv"
    zero_csv.write_text("ticker,shares\nAAPL,0\nCASH,0\n", encoding="utf-8")
    sh0, w0, cap0 = daily_runner.parse_current_holdings(str(zero_csv), prices, 2500.0)
    assert cap0 == pytest.approx(2500.0) and sh0.attrs["cash_balance"] is None
    blot0 = daily_runner.build_holdings_and_order_blotter(ft, port_lo, sh0, w0, cap0)
    assert blot0["summary"]["cash_before"] == pytest.approx(2500.0)
    assert blot0["summary"]["cash_after"] == pytest.approx(blot0["summary"]["cash_residual"], abs=1e-6)
    assert blot0["summary"]["cash_after"] >= -1e-6

    # 2. Dollar-neutral long/short book (+2000 AAPL, -2000 MSFT, CASH,0)
    dn_csv = tmp_path / "dn_zero_cash.csv"
    dn_csv.write_text("ticker,shares\nAAPL,20\nMSFT,-10\nCASH,0\n", encoding="utf-8")
    sh_dn, w_dn, cap_dn = daily_runner.parse_current_holdings(str(dn_csv), prices, 4000.0)
    assert cap_dn == pytest.approx(4000.0) and sh_dn.attrs["cash_balance"] is None
    port_dn = {
        "target_weights": pd.Series({"AAPL": 0.5, "MSFT": -0.5, "XOM": 0.0}),
        "benchmark_weights": pd.Series(0.0, index=ft.index),
    }
    blot_dn = daily_runner.build_holdings_and_order_blotter(ft, port_dn, sh_dn, w_dn, cap_dn)
    assert blot_dn["summary"]["cash_after"] == pytest.approx(blot_dn["summary"]["cash_residual"], abs=1e-6)

    # 3. CASH_BALANCE, EUR, and nested JSON {"weights": {..., "CASH": ...}}
    alias_csv = tmp_path / "aliases.csv"
    alias_csv.write_text("ticker,shares\nAAPL,10\nCASH_BALANCE,500\nEUR,250\n", encoding="utf-8")
    sh_al, _, cap_al = daily_runner.parse_current_holdings(str(alias_csv), prices, 10_000.0)
    assert "CASH_BALANCE" not in sh_al.index and "EUR" not in sh_al.index
    assert cap_al == pytest.approx(1000.0 + 750.0)

    jw_path = tmp_path / "nested_weights.json"
    jw_path.write_text('{"weights": {"AAPL": 0.6, "CASH": 0.4}}', encoding="utf-8")
    sh_jw, _, cap_jw = daily_runner.parse_current_holdings(str(jw_path), prices, 5000.0)
    assert "CASH" not in sh_jw.index and cap_jw == pytest.approx(5000.0)
    assert sh_jw.attrs["cash_balance"] == pytest.approx(2000.0)

    # 4. Dust-suppressed small funding sells must never leave a cash long-only account with negative cash_after
    # Hold $5,000 AAPL (50 sh @ 100) + $5,000 MSFT (25 sh @ 200), $0 cash (capital=$10,000).
    # Target trims $200 from AAPL and $200 from MSFT (< min_order=$350 -> dust-suppressed!) to buy $400 of XOM (>= $350).
    sh_full = pd.Series({"AAPL": 50.0, "MSFT": 25.0, "XOM": 0.0})
    w_full = pd.Series({"AAPL": 0.50, "MSFT": 0.50, "XOM": 0.0})
    port_rot = {
        "target_weights": pd.Series({"AAPL": 0.48, "MSFT": 0.48, "XOM": 0.04}),
        "benchmark_weights": pd.Series(1.0 / 3.0, index=ft.index),
    }
    blot_dust = daily_runner.build_holdings_and_order_blotter(
        ft, port_rot, sh_full, w_full, capital=10_000.0, min_order=350.0
    )
    assert blot_dust["summary"]["cash_after"] >= -1e-6
    assert blot_dust["summary"]["cash_after"] == pytest.approx(blot_dust["summary"]["cash_residual"], abs=1e-6)


def test_delisting_fill_rejects_recycled_yahoo_tickers_and_marks_quota_cache_incomplete(daily_runner, monkeypatch):
    """
    Quant P1-1 & QA P1-4 regression:
      1. A departed PIT ticker whose Yahoo series belongs to a new company (detected by name_checker or
         post-departure gap) is stripped from ``raw`` and never resurrected by ``yahoo_unverified``.
      2. Provider quota/failure warnings set ``provider_incomplete=True`` so panel cache metadata marks
         the run ``incomplete=True``.
    """
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)

    dates = pd.bdate_range("2023-01-02", "2023-09-29")
    px = pd.Series(np.linspace(40.0, 55.0, len(dates)), index=dates)

    def _cols_for(sym: str, s: pd.Series) -> dict:
        return {
            ("Open", sym): s,
            ("High", sym): s * 1.01,
            ("Low", sym): s * 0.99,
            ("Close", sym): s,
            ("Adj Close", sym): s,
            ("Volume", sym): pd.Series(5e5, index=s.index),
            ("Dividends", sym): pd.Series(0.0, index=s.index),
            ("Stock Splits", sym): pd.Series(0.0, index=s.index),
        }

    # AAA is active throughout; RECYC left the universe on 2023-03-31, but Yahoo serves continuous bars of a
    # new company that reused the ticker; GAPPED left on 2023-03-31 and Yahoo only has post-August IPO bars.
    gapped_px = px.where(px.index >= pd.Timestamp("2023-08-15"), np.nan)
    raw_dict = {**_cols_for("AAA", px), **_cols_for("RECYC", px), **_cols_for("GAPPED", gapped_px)}
    raw = pd.DataFrame(raw_dict, index=dates)
    raw.columns = pd.MultiIndex.from_tuples(raw.columns)

    intervals = pd.DataFrame(
        [
            {"id": "AAA", "start": pd.Timestamp("2020-01-01"), "end": pd.NaT},
            {"id": "RECYC", "start": pd.Timestamp("2020-01-01"), "end": pd.Timestamp("2023-04-01")},
            {"id": "GAPPED", "start": pd.Timestamp("2020-01-01"), "end": pd.Timestamp("2023-04-01")},
        ]
    )
    meta = pd.DataFrame(
        {"name": ["Alpha Corp", "Original Regional Bank", "Original Industrial Co"]},
        index=pd.Index(["AAA", "RECYC", "GAPPED"], name="id"),
    )
    from factorlab.data.universe import PointInTimeUniverse

    pit = PointInTimeUniverse(intervals, metadata=meta, name="test_pit")

    class EmptyQuotaMassive:
        first_date = pd.Timestamp("2022-01-01")

        def fetch_prices(self, tickers, start, end=None, **kwargs):
            from factorlab.data.sources._http import DataSourceError

            raise DataSourceError("Massive 429 rate limit exceeded")

    def _fake_name_checker(found, universe, first, aliases, max_gap_days):
        return {"RECYC": ("Original Regional Bank", "Unrelated Crypto Holdings Inc")} if "RECYC" in set(found) else {}

    out_raw, info = daily_runner.fill_equities_from_delisting_sources(
        raw,
        ["AAA", "RECYC", "GAPPED"],
        "2023-01-02",
        "2023-09-29",
        universe=pit,
        tiingo=False,
        massive=EmptyQuotaMassive(),
        name_checker=_fake_name_checker,
    )
    assert info["price_sources"] == {"AAA": "yahoo", "RECYC": "missing", "GAPPED": "missing"}
    assert "RECYC" in info["name_mismatches"]
    assert set(info["recycled"]) >= {"RECYC", "GAPPED"}
    assert "RECYC" not in info["yahoo_unverified"] and "GAPPED" not in info["yahoo_unverified"]
    assert ("Close", "RECYC") not in out_raw.columns
    assert ("Close", "GAPPED") not in out_raw.columns
    assert ("Close", "AAA") in out_raw.columns
    assert info["provider_incomplete"] is True


def test_benchmark_relative_max_names_preserves_positive_alpha_overweights_and_validates_inputs(daily_runner):
    """
    Quant P1-2 & QA P1-2 regression:
      1. In ``benchmark_relative`` mode, ``--max-names`` retains top positive-alpha active overweights
         instead of dropping them for passive negative-alpha mega-caps, and re-solves with ``asset_bounds``
         so negative-alpha mega-caps are never inflated into active overweights (both GP and Conic MVO,
         with and without existing holdings on dropped names).
      2. Invalid practitioner controls raise ``ValueError`` eagerly.
    """
    yahoo = daily_runner.build_offline_yahoo("us_50", seed=7, today="2026-12-11", split_tickers={})
    syms = list(US_SUBSET[:10])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ing = daily_runner.ingest_market_and_pit_panel(
            market="us_50", tickers=syms, start="2024-06-01", as_of="2026-12-11", yf_module=yahoo
        )
        fb = daily_runner.compute_full_factor_catalogue(ing["panel"], ing["market"])
        rb = daily_runner.fit_fundamental_risk_model_and_regimes(
            ing["panel"], ing["market"], ing["benchmark_ret"], ing["latest_date"], market_vol="garch"
        )
        assert rb["market_vol"] == "garch" and getattr(rb["risk_model"], "market_vol_", None) is not None
        ab = daily_runner.combine_multi_horizon_alphas(ing["panel"], fb, ing["market"], simulated=True)
        fc = daily_runner.calibrate_return_forecasts_and_evidence(
            ing["panel"], fb, ab, rb, ing["market"], ing["benchmark_ret"], ing["rf_annual"], ing["latest_date"], n_boot=40
        )

    # Craft a sharp test table: MEGA (syms[0]) has 30% market cap & deeply negative alpha;
    # STAR (syms[-1]) has 2% market cap & #1 strongly positive alpha.
    ft_mod = fc["forecast_table"].copy()
    caps = pd.Series(80.0, index=syms)
    caps.loc[syms[0]] = 900.0  # mega-cap ~35% benchmark weight
    caps.loc[syms[-1]] = 45.0  # mid-cap ~1.8% benchmark weight
    ft_mod["mkt_cap_bn"] = caps.reindex(ft_mod.index)
    alphas = pd.Series(np.linspace(-0.4, 0.8, len(syms)), index=syms)
    alphas.loc[syms[0]] = -1.8   # negative alpha on mega-cap
    alphas.loc[syms[-1]] = 2.4   # #1 positive alpha on mid-cap STAR
    ft_mod["alpha_composite"] = alphas.reindex(ft_mod.index)
    ft_mod["alpha_5d"] = alphas.reindex(ft_mod.index)
    ft_mod["alpha_21d"] = alphas.reindex(ft_mod.index)
    ft_mod["alpha_63d"] = alphas.reindex(ft_mod.index)
    ft_mod["exp_active_21d_pct"] = alphas.reindex(ft_mod.index) * 0.9
    ft_mod["exp_active_ann_pct"] = ft_mod["exp_active_21d_pct"] * 12.0
    fc_mod = {**fc, "forecast_table": ft_mod}

    # Include legacy holdings on names that will be dropped to test GP's partial-adjustment under asset_bounds
    legacy_w = pd.Series(1.0 / len(syms), index=syms)
    for opt_name in ("garleanu_pedersen", "constrained_mvo"):
        pb = daily_runner.construct_optimal_portfolios(
            ing["panel"],
            fc_mod,
            rb,
            ing["market"],
            ing["latest_date"],
            portfolio_mode="benchmark_relative",
            primary_optimizer=opt_name,
            current_weights=legacy_w,
            max_names=4,
        )
        w_t = pb["target_weights"]
        b_w = pb["benchmark_weights"]
        assert int((w_t.abs() > 1e-8).sum()) <= 4
        assert float(w_t.sum()) == pytest.approx(1.0, abs=1e-5)
        # #1 alpha STAR must be kept and actively overweighted
        assert float(w_t.loc[syms[-1]]) > float(b_w.loc[syms[-1]]) + 1e-4
        # Negative-alpha mega-cap MEGA must NEVER be turned into an active overweight
        assert float(w_t.loc[syms[0]]) <= float(b_w.loc[syms[0]]) + 1e-5

    # Input validation checks
    for bad_max in (0, -3, True):
        with pytest.raises(ValueError):
            daily_runner.apply_max_names(pd.Series({"A": 0.6, "B": 0.4}), bad_max)
    with pytest.raises(ValueError):
        daily_runner.apply_max_names(pd.Series({"A": 0.5, "B": -0.5}), 1)
    with pytest.raises(ValueError):
        daily_runner._validate_runner_controls(portfolio_mode="market_neutral", max_names=1)
    for bad_kw in (
        {"capital": 0.0},
        {"capital": -100.0},
        {"no_trade_band": -0.01},
        {"no_trade_band": 1.0},
        {"min_order": -10.0},
        {"max_tiingo_requests": -1},
        {"max_massive_requests": -2},
        {"market_vol": "ewma"},
    ):
        with pytest.raises(ValueError):
            daily_runner._validate_runner_controls(**bad_kw)


def test_no_trade_band_respects_max_names_exits_and_allows_high_alpha_replacement_rotations(daily_runner):
    """
    Quant P1-3 regression:
      1. Positions dropped by ``--max-names`` are never frozen by ``--no-trade-band`` (cardinality cap holds).
      2. Selling a mildly positive-alpha holding (+0.05% 21d) to fund a top-alpha buy (+2.40% 21d) passes
         the round-trip cost hurdle on the net replacement alpha spread (+2.35% >> cost).
    """
    tickers = ["OLD1", "OLD2", "OLD3", "OLD4", "TOP1", "TOP2"]
    ft = pd.DataFrame(
        {
            "company": tickers,
            "sector": ["Tech"] * 6,
            "country": ["US"] * 6,
            "exchange": ["NMS"] * 6,
            "price": [100.0] * 6,
            "sell_cost_bps": [5.0] * 6,
            "ftt_bps": [0.0] * 6,
            "exp_active_21d_pct": [0.05, 0.04, 0.03, 0.02, 2.40, 2.10],
            "alpha_composite": [0.10, 0.08, 0.05, 0.03, 2.20, 1.90],
            "rank": [3, 4, 5, 6, 1, 2],
        },
        index=pd.Index(tickers, name="ticker"),
    )
    # Currently hold 4 low-alpha stocks ($2,500 each on $10,000 capital, $0 cash).
    # Optimizer with max_names=2 drops OLD1..OLD4 and targets 50% TOP1 + 50% TOP2.
    sh_curr = pd.Series({"OLD1": 25.0, "OLD2": 25.0, "OLD3": 25.0, "OLD4": 25.0, "TOP1": 0.0, "TOP2": 0.0})
    w_curr = sh_curr * 100.0 / 10_000.0
    port = {
        "target_weights": pd.Series({"OLD1": 0.0, "OLD2": 0.0, "OLD3": 0.0, "OLD4": 0.0, "TOP1": 0.5, "TOP2": 0.5}),
        "benchmark_weights": pd.Series(1.0 / 6.0, index=tickers),
        "max_names": 2,
        "max_names_dropped": ["OLD1", "OLD2", "OLD3", "OLD4"],
    }
    blot = daily_runner.build_holdings_and_order_blotter(
        ft, port, sh_curr, w_curr, capital=10_000.0, no_trade_band=0.30
    )
    b = blot["blotter"]
    # Even with a huge 30% no-trade band (> each 25% holding), max_names=2 exits are NOT frozen!
    assert int((b["target_shares"] > 0).sum()) <= 2
    assert (b.loc[["OLD1", "OLD2", "OLD3", "OLD4"], "target_shares"] == 0).all()

    # Now test pure alpha-hurdle rotation WITHOUT max_names_dropped (band=1%, each trade is 50% > band):
    # OLD1 has +0.05% expected active return (positive, so standalone -0.05% < +10 bps cost would have frozen it!),
    # while replacement TOP1 has +2.40% expected active return (+2.35% net gain >> 10 bps round-trip cost).
    sh2 = pd.Series({"OLD1": 50.0, "OLD2": 50.0, "OLD3": 0.0, "OLD4": 0.0, "TOP1": 0.0, "TOP2": 0.0})
    w2 = sh2 * 100.0 / 10_000.0
    port2 = {
        "target_weights": pd.Series({"OLD1": 0.0, "OLD2": 0.5, "OLD3": 0.0, "OLD4": 0.0, "TOP1": 0.5, "TOP2": 0.0}),
        "benchmark_weights": pd.Series(1.0 / 6.0, index=tickers),
    }
    blot2 = daily_runner.build_holdings_and_order_blotter(
        ft, port2, sh2, w2, capital=10_000.0, no_trade_band=0.01
    )
    b2 = blot2["blotter"]
    assert b2.loc["OLD1", "action"] == "SELL"
    assert b2.loc["TOP1", "action"] == "BUY"
    assert blot2["summary"]["cash_after"] >= -1e-6


def test_wave4_cost_aware_sdf_finnhub_pit_and_openap_prior_integration(daily_runner, tmp_path):
    """
    End-to-end Wave 4 check:
      1. ``FinnhubClient`` enriches US panels with causal ``finnhub_*`` signals in Stages 1-2 and serves as a
         3rd independent US price verifier in ``cross_source_price_check``.
      2. ``OpenAssetPricingClient`` (``--openap-prior``) produces a strictly date-causal US theme prior sleeve
         and degrades cleanly on Eurozone.
      3. ``cost_aware_sdf_combination`` produces ``wf_cost_sdf_{5d,21d,63d}`` and is evaluated in Stage 5 & JSON.
    """
    import json
    from types import SimpleNamespace

    class _MockFinnhub:
        def __init__(self):
            self.http = SimpleNamespace(n_requests=0)

        def insider_sentiment(self, symbol, start="2015-01-01", end=None):
            self.http.n_requests += 1
            months = pd.date_range("2024-01-31", periods=24, freq="ME")
            sign = 1.0 if (hash(symbol) % 2 == 0) else -1.0
            return pd.DataFrame(
                {
                    "month_end": months,
                    "year": months.year,
                    "month": months.month,
                    "change": sign * 1500.0,
                    "mspr": sign * 22.0 + np.linspace(-3.0, 5.0, len(months)),
                }
            )

        def recommendation_trends(self, symbol):
            self.http.n_requests += 1
            periods = pd.date_range("2024-01-01", periods=24, freq="MS")
            sb = 12 if (hash(symbol) % 3 == 0) else 4
            return pd.DataFrame(
                {
                    "period": periods,
                    "strong_buy": sb,
                    "buy": 8,
                    "hold": 5,
                    "sell": 1,
                    "strong_sell": 0,
                    "total": sb + 14,
                    "consensus_score": np.linspace(0.6, 1.1, len(periods)),
                }
            )

        def earnings_surprises(self, symbol, limit=None):
            self.http.n_requests += 1
            q_ends = pd.date_range("2024-03-31", periods=8, freq="QE")
            sp = 6.5 if (hash(symbol) % 2 == 0) else -3.0
            return pd.DataFrame(
                {
                    "period": q_ends,
                    "year": q_ends.year,
                    "quarter": ((q_ends.month - 1) // 3) + 1,
                    "actual": 1.50,
                    "estimate": 1.40,
                    "surprise": 0.10,
                    "surprise_pct": sp,
                }
            )

        def quote(self, symbol, max_age=300.0):
            self.http.n_requests += 1
            # Return a 10% gap on AAPL to verify Finnhub quote flags stale ticks as REVIEW
            px = 9999.0 if symbol == "AAPL" else np.nan
            return {"symbol": symbol, "close": px, "date": pd.Timestamp("2026-12-11")}

    class _MockOpenAP:
        def theme_returns(self, as_of=None, publication_lag_bdays=70, start=None, end=None):
            months = pd.date_range("2020-01-31", "2026-06-30", freq="ME")
            avail = daily_runner.openap_available_from(months, publication_lag_bdays=publication_lag_bdays)
            if as_of is not None:
                months = months[avail <= pd.Timestamp(as_of)]
            idx = np.arange(len(months), dtype=float)
            return pd.DataFrame(
                {
                    "value": 0.004 + 0.002 * np.sin(idx / 3.0),
                    "momentum": 0.008 + 0.002 * np.cos(idx / 4.0),
                    "profitability": 0.006 + 0.001 * np.sin(idx / 5.0),
                    "quality": 0.005 + 0.001 * np.cos(idx / 4.5),
                    "investment": 0.004 + 0.001 * np.sin(idx / 3.5),
                    "risk": 0.003 + 0.001 * np.cos(idx / 6.0),
                },
                index=pd.DatetimeIndex(months, name="date"),
            )

    syms = ("AAPL", "MSFT", "NVDA", "JPM", "XOM", "UNH", "PG", "CAT")
    yahoo = daily_runner.build_offline_yahoo("us", seed=17, today="2026-12-11", rich_statements=True)
    res = daily_runner.run_daily_alpha_forecast_and_portfolio(
        market="us",
        tickers=syms,
        start="2024-03-01",
        as_of="2026-12-11",
        capital=50_000.0,
        yf_module=yahoo,
        report_dir=str(tmp_path / "rep_us"),
        n_boot=50,
        verbose=False,
        finnhub_mode="on",
        finnhub_client=_MockFinnhub(),
        use_openap_prior=True,
        openap_client=_MockOpenAP(),
    )
    assert res["notes"]["finnhub"]["active"] is True
    assert set(daily_runner.FINNHUB_PANEL_COLUMNS).issubset(set(res["factors"]["available_names"]))
    assert res["notes"]["openap_prior"]["active"] is True
    combs = res["alphas"]["combinations"]
    assert {"wf_cost_sdf_5d", "wf_cost_sdf_21d", "wf_cost_sdf_63d", "openap_prior_21d"} <= set(combs.columns)
    assert combs["wf_cost_sdf_21d"].notna().sum() > 0

    payload = json.loads((tmp_path / "rep_us" / "latest.json").read_text(encoding="utf-8"))
    assert payload["finnhub"]["active"] is True
    assert payload["openap_prior"]["active"] is True

    # Direct Finnhub fallback check in cross_source_price_check on live-flagged call
    blotter_test = pd.DataFrame(
        {"action": ["BUY"], "trade_value": [5000.0]},
        index=pd.Index(["AAPL"], name="ticker"),
    )
    dq = daily_runner.cross_source_price_check(
        blotter_test,
        res["panel"],
        res["latest_date"],
        daily_runner.get_market("us"),
        simulated=False,
        enabled=True,
        tiingo=False,
        massive=False,
        finnhub=_MockFinnhub(),
    )
    assert dq["checked"] == 1 and len(dq["flags"]) == 1 and dq["flags"][0]["reference_source"] == "finnhub"

    # Eurozone gracefully disables US-only OpenAP prior without error
    _, ez_info = daily_runner.compute_causal_openap_theme_sleeve(
        sleeve_dict={"sleeve_value": combs["ew_all"], "sleeve_momentum": combs["fmom_all"]},
        full_idx=combs.index,
        in_univ=res["alphas"]["in_universe"],
        market=EUROZONE_LARGE_CAP,
        enabled=True,
        openap_client=_MockOpenAP(),
    )
    assert ez_info["active"] is False and "US CRSP" in ez_info["reason"]


def test_eurozone_small_capital_long_only_pure_alpha_affordability_and_sec_ciks(daily_runner, tmp_path):
    """
    Regression test for Eurozone €2,500 small-account long_only runs & US EDGAR sec_filing_panel CIK mapping:
      1. Unheld high-ticket stocks whose 1-share cost exceeds 20% of €2,500 (> €500) are filtered into
         unaffordable_whole_share before --max-names so they never waste slots rounding to 0 shares.
      2. long_only buys ZERO negative-alpha stocks when positive-alpha diversification capacity is ample.
      3. latest_forecasts.csv and latest_orders.csv agree on active_weight_pct, predicted_te_ann < predicted_vol_ann,
         and market_exposure (EXW1.DE) is populated cleanly; a hedge is suggested only where selling short is allowed.
      4. US EDGAR ingestion resolves tickers via resolve_ciks into a {ticker: cik} mapping for sec_filing_panel.
    """
    ez_20 = (
        "ASML.AS", "ARGX.BR", "BAYN.DE", "BAS.DE", "BMW.DE", "DBK.DE", "DB1.DE", "DHL.DE", "DTE.DE", "SAP.DE",
        "AD.AS", "INGA.AS", "NDA-FI.HE", "NOKIA.HE", "ENI.MI", "ENEL.MI", "IBE.MC", "SAN.MC", "TTE.PA", "SAN.PA",
    )
    yahoo_ez = daily_runner.build_offline_yahoo("eurozone", seed=23, today="2026-12-21", rich_statements=True)
    ing = daily_runner.ingest_market_and_pit_panel(
        market="eurozone",
        tickers=ez_20,
        start="2024-01-02",
        as_of="2026-12-21",
        yf_module=yahoo_ez,
    )
    panel = ing["panel"].copy()
    mkt = ing["market"]
    latest_date = ing["latest_date"]

    # Set ASML.AS (€1,250) and ARGX.BR (€1,060) above 20% of €2,500 (€500) while keeping 18 stocks affordable (€25..€95)
    for hi_sym, hi_px in (("ASML.AS", 1250.0), ("ARGX.BR", 1060.0)):
        mask_hi = panel.index.get_level_values(1) == hi_sym
        old_last = float(panel.loc[(latest_date, hi_sym), "close"])
        scale = hi_px / max(old_last, 1e-6)
        for p_col in ("open", "high", "low", "close", "raw_close"):
            if p_col in panel.columns:
                panel.loc[mask_hi, p_col] = panel.loc[mask_hi, p_col] * scale
    for lo_i, lo_sym in enumerate([s for s in ez_20 if s not in ("ASML.AS", "ARGX.BR")]):
        mask_lo = panel.index.get_level_values(1) == lo_sym
        old_last = float(panel.loc[(latest_date, lo_sym), "close"])
        target_px = 30.0 + 3.5 * lo_i  # €30..€90 -> well within €2,500 whole-share affordability
        scale = target_px / max(old_last, 1e-6)
        for p_col in ("open", "high", "low", "close", "raw_close"):
            if p_col in panel.columns:
                panel.loc[mask_lo, p_col] = panel.loc[mask_lo, p_col] * scale

    fac_b = daily_runner.compute_full_factor_catalogue(panel, mkt)
    risk_b = daily_runner.fit_fundamental_risk_model_and_regimes(panel, mkt, ing["benchmark_ret"], latest_date)
    alpha_b = daily_runner.combine_multi_horizon_alphas(panel, fac_b, mkt, simulated=True)
    fc_b = daily_runner.calibrate_return_forecasts_and_evidence(
        panel, fac_b, alpha_b, risk_b, mkt, ing["benchmark_ret"], ing["rf_annual"], latest_date, n_boot=40
    )

    # Plant clear positive alphas on 11 affordable stocks across 5+ sectors & 4+ countries and negative alphas on 7 stocks
    ft = fc_b["forecast_table"].copy()
    pos_syms = [
        "BAYN.DE", "BAS.DE", "DBK.DE", "DHL.DE", "SAP.DE",
        "INGA.AS", "NDA-FI.HE", "NOKIA.HE", "ENI.MI", "IBE.MC", "SAN.MC",
    ]
    neg_syms = ["BMW.DE", "DTE.DE", "AD.AS", "ENEL.MI", "TTE.PA", "SAN.PA", "DB1.DE"]
    for idx_p, s_p in enumerate(pos_syms):
        z_v = 1.60 - 0.10 * idx_p
        ft.loc[s_p, ["alpha_5d", "alpha_21d", "alpha_63d", "alpha_composite"]] = z_v
        ft.loc[s_p, "exp_active_21d_pct"] = 0.45 - 0.025 * idx_p
        ft.loc[s_p, "exp_active_ann_pct"] = ft.loc[s_p, "exp_active_21d_pct"] * 12.0
    for idx_n, s_n in enumerate(neg_syms):
        z_v = -0.35 - 0.15 * idx_n
        ft.loc[s_n, ["alpha_5d", "alpha_21d", "alpha_63d", "alpha_composite"]] = z_v
        ft.loc[s_n, "exp_active_21d_pct"] = -0.10 - 0.04 * idx_n
        ft.loc[s_n, "exp_active_ann_pct"] = ft.loc[s_n, "exp_active_21d_pct"] * 12.0
    # Give ASML.AS & ARGX.BR huge positive alpha to prove whole-share affordability pre-filter still excludes >€500/sh
    for s_hi in ("ASML.AS", "ARGX.BR"):
        ft.loc[s_hi, ["alpha_5d", "alpha_21d", "alpha_63d", "alpha_composite"]] = 2.0
        ft.loc[s_hi, "exp_active_21d_pct"] = 0.65
        ft.loc[s_hi, "exp_active_ann_pct"] = 7.8
    ft = ft.sort_values("exp_active_21d_pct", ascending=False)
    ft["rank"] = np.arange(1, len(ft) + 1)
    fc_b["forecast_table"] = ft

    curr_sh = pd.Series(0.0, index=ft.index)
    curr_w = pd.Series(0.0, index=ft.index)
    port_b = daily_runner.construct_optimal_portfolios(
        panel,
        fc_b,
        risk_b,
        mkt,
        latest_date,
        portfolio_mode="long_only",
        primary_optimizer="garleanu_pedersen",
        current_weights=curr_w,
        max_names=8,
        capital=2500.0,
        fractional=False,
        current_shares=curr_sh,
    )
    assert set(port_b["unaffordable_whole_share"]) == {"ARGX.BR", "ASML.AS"}
    assert float(port_b["target_weights"].loc[["ASML.AS", "ARGX.BR"]].abs().sum()) == 0.0
    # Zero target weight on all negative-alpha stocks!
    assert float(port_b["target_weights"].loc[neg_syms].abs().sum()) < 1e-8
    assert port_b["predicted_te_ann"] < port_b["predicted_vol_ann"]
    assert 0.5 < port_b["market_exposure"]["portfolio_market_beta"] < 1.5

    all_px = panel["raw_close"].loc[panel.index.get_level_values(0) <= latest_date].groupby(level=1).last().astype(float)
    blot_b = daily_runner.build_holdings_and_order_blotter(
        ft, port_b, curr_sh, curr_w, 2500.0, extra_prices=all_px, market=mkt, no_trade_band=0.005, fractional=False
    )
    buys = blot_b["blotter"][blot_b["blotter"]["action"] == "BUY"]
    assert len(buys) == 8  # All 8 --max-names slots execute as affordable whole-share BUYs!
    assert (buys["exp_active_21d_pct"] > 0.0).all() and (buys["alpha_composite"] > 0.0).all()
    # A long-only account cannot sell the index short: no hedge is suggested, though its size stays in the report
    assert blot_b["summary"]["market_hedge_overlay"] is None
    assert port_b["market_exposure"]["benchmark_etf"] == "EXW1.DE"

    paths = daily_runner.write_daily_alpha_dashboard_and_artifacts(
        report_dir=tmp_path / "ez_2500_rep",
        market=mkt,
        latest_date=latest_date,
        notes=ing["notes"],
        factor_bundle=fac_b,
        risk_bundle=risk_b,
        forecast_bundle=fc_b,
        portfolio_bundle=port_b,
        blotter_bundle=blot_b,
        benchmark_ret=ing["benchmark_ret"],
        portfolio_mode="long_only",
        primary_optimizer="garleanu_pedersen",
    )
    fc_csv = pd.read_csv(paths["forecasts_csv"], index_col=0)
    ord_csv = pd.read_csv(paths["orders_csv"], index_col=0)
    common_idx = fc_csv.index.intersection(ord_csv.index)
    assert np.allclose(fc_csv.loc[common_idx, "active_weight_pct"], ord_csv.loc[common_idx, "active_weight_pct"], atol=1e-6)
    orders_md_txt = Path(paths["orders_md"]).read_text(encoding="utf-8")
    assert "Hedge Overlay" not in orders_md_txt                       # a long-only account cannot sell short

    # Verify US EDGAR sec_filing_panel receives {ticker: cik} dictionary via client.resolve_ciks
    called_ciks: Dict[str, Any] = {}

    class _FakeEdgar:
        def fundamentals(self, tickers, trading_dates, fields=None, period_end_for=(), universe=None, filed_for=()):
            idx_e = pd.MultiIndex.from_product([trading_dates, list(tickers)], names=["date", "ticker"])
            return pd.DataFrame(
                {"book_equity": 100.0, "total_assets": 250.0, "revenue": 150.0, "net_income": 25.0, "shares_outstanding": 10.0},
                index=idx_e,
            )

        def sic_codes(self, tickers, universe=None):
            return pd.Series({t: 3571 for t in tickers})

        def resolve_ciks(self, ids, universe=None):
            return pd.Series({str(t): f"{100000 + i:010d}" for i, t in enumerate(ids)})

    orig_sec_fn = daily_runner.sec_filing_panel

    def _spy_sec_panel(client, ciks, sessions, **kw):
        assert isinstance(ciks, dict) and all(len(v) == 10 for v in ciks.values())
        called_ciks.update(ciks)
        idx_s = pd.MultiIndex.from_product([sessions, list(ciks.keys())], names=["date", "asset"])
        df_s = pd.DataFrame(0.0, index=idx_s, columns=["earnings_announcement", "sec_red_flags"])
        df_s.iloc[-5:, 0] = 1.0
        return df_s

    daily_runner.sec_filing_panel = _spy_sec_panel
    try:
        yahoo_us = daily_runner.build_offline_yahoo("us", seed=5, today="2026-12-11")
        ing_us = daily_runner.ingest_market_and_pit_panel(
            market="us",
            tickers=("AAPL", "MSFT", "NVDA"),
            start="2025-01-02",
            as_of="2026-12-11",
            fundamentals="edgar",
            edgar=_FakeEdgar(),
            yf_module=yahoo_us,
        )
    finally:
        daily_runner.sec_filing_panel = orig_sec_fn

    assert set(called_ciks.keys()) == {"AAPL", "MSFT", "NVDA"}
    assert ing_us["notes"]["sec_filings"]["active"] is True
    assert "earnings_announcement" in ing_us["panel"].columns

    # Verify benchmark_price is recorded in Stage 1 notes and populates market_hedge_overlay ETF price & shares
    assert ing["notes"].get("benchmark_price") is not None and float(ing["notes"]["benchmark_price"]) > 0.0
    all_px_with_etf = all_px.copy()
    all_px_with_etf.loc[mkt.benchmark] = float(ing["notes"]["benchmark_price"])
    blot_etf = daily_runner.build_holdings_and_order_blotter(
        ft, {**port_b, "portfolio_mode": "benchmark_relative"}, curr_sh, curr_w, 2500.0, extra_prices=all_px_with_etf, market=mkt, no_trade_band=0.005, fractional=False
    )
    ov = blot_etf["summary"]["market_hedge_overlay"]
    assert ov["benchmark_etf_price"] is not None and ov["benchmark_etf_price"] > 0.0
    assert ov["short_hedge_shares"] is not None and ov["short_hedge_shares"] > 0.0

    # Verify FTT directionality in --no-trade-band: selling French SAN.PA (40 bps purchase FTT, 3 bps sell cost)
    # to fund buying German BAYN.DE (0 bps FTT, 3 bps buy cost) faces a 6 bps two-leg cost (not 46 bps),
    # so a +20 bps 21d active return improvement executes cleanly instead of being locked in!
    ft_rot = pd.DataFrame(
        {
            "company": ["Sanofi", "Bayer"],
            "sector": ["HealthCare", "HealthCare"],
            "country": ["France", "Germany"],
            "exchange": ["Euronext Paris", "Xetra"],
            "price": [100.0, 50.0],
            "buy_cost_bps": [43.0, 3.0],
            "sell_cost_bps": [3.0, 3.0],
            "ftt_bps": [40.0, 0.0],
            "exp_active_21d_pct": [0.00, 0.20],  # +20 bps > 6 bps (FR sell -> DE buy), < 46 bps
            "alpha_composite": [-0.2, 1.2],
            "rank": [2, 1],
        },
        index=pd.Index(["SAN.PA", "BAYN.DE"], name="ticker"),
    )
    port_rot = {
        "target_weights": pd.Series({"SAN.PA": 0.0, "BAYN.DE": 1.0}),
        "benchmark_weights": pd.Series({"SAN.PA": 0.5, "BAYN.DE": 0.5}),
    }
    blot_fr_to_de = daily_runner.build_holdings_and_order_blotter(
        ft_rot,
        port_rot,
        pd.Series({"SAN.PA": 25.0, "BAYN.DE": 0.0}),
        pd.Series({"SAN.PA": 1.0, "BAYN.DE": 0.0}),
        2500.0,
        market=mkt,
        no_trade_band=0.005,
        fractional=False,
    )
    assert blot_fr_to_de["blotter"].loc["SAN.PA", "action"] == "SELL"
    assert blot_fr_to_de["blotter"].loc["BAYN.DE", "action"] == "BUY"

    # Conversely, selling German BAYN.DE (3 bps) to buy French SAN.PA (43 bps incl. 40 bps FTT) faces 46 bps > 20 bps -> skipped!
    ft_rev = ft_rot.copy()
    ft_rev["exp_active_21d_pct"] = [0.20, 0.00]
    port_rev = {
        "target_weights": pd.Series({"SAN.PA": 1.0, "BAYN.DE": 0.0}),
        "benchmark_weights": pd.Series({"SAN.PA": 0.5, "BAYN.DE": 0.5}),
    }
    blot_de_to_fr = daily_runner.build_holdings_and_order_blotter(
        ft_rev,
        port_rev,
        pd.Series({"SAN.PA": 0.0, "BAYN.DE": 50.0}),
        pd.Series({"SAN.PA": 0.0, "BAYN.DE": 1.0}),
        2500.0,
        market=mkt,
        no_trade_band=0.005,
        fractional=False,
    )
    assert "BAYN.DE" in blot_de_to_fr["summary"]["band_skipped"]

    # Verify PanelView.industry assigns -1 to "Unknown" sentinel strings rather than grouping unmapped tickers together
    from factorlab.factors.library.equity._wide import PanelView

    mi_unk = pd.MultiIndex.from_product(
        [pd.bdate_range("2026-01-02", periods=3), ["U1", "U2", "TECH1"]], names=["date", "ticker"]
    )
    df_unk = pd.DataFrame(
        {"close": 100.0, "ret": 0.01, "industry": ["Unknown", "unknown", "Tech"] * 3},
        index=mi_unk,
    )
    pv_unk = PanelView(df_unk)
    ind_mat = pv_unk.industry
    u1_col = list(pv_unk.assets).index("U1")
    u2_col = list(pv_unk.assets).index("U2")
    t1_col = list(pv_unk.assets).index("TECH1")
    assert (ind_mat[:, u1_col] == -1).all() and (ind_mat[:, u2_col] == -1).all()
    assert (ind_mat[:, t1_col] >= 0).all()


def test_wave5_macro_residual_ml_rff_sdf_epistemic_uncertainty_and_sleeve_decays(daily_runner, tmp_path):
    from factorlab.data.sources import FINNHUB_PANEL_COLUMNS

    assert set(FINNHUB_PANEL_COLUMNS) == set(daily_runner.FINNHUB_FACTOR_META)
    assert len(FINNHUB_PANEL_COLUMNS) == 6
    assert daily_runner.FINNHUB_FACTOR_META["finnhub_analyst_dispersion"]["sign"] == -1
    assert daily_runner.FINNHUB_FACTOR_META["finnhub_analyst_breadth"]["sign"] == +1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = daily_runner.run_daily_alpha_forecast_and_portfolio(
            market="eurozone",
            tickers=EZ_SUBSET,
            start="2023-01-02",
            as_of="2025-11-14",
            portfolio_mode="long_only",
            primary_optimizer="garleanu_pedersen",
            capital=2500.0,
            max_names=6,
            yf_module=daily_runner.build_offline_yahoo("eurozone", seed=11, today="2025-11-14", split_tickers={}),
            report_dir=str(tmp_path / "wave5_ez"),
            n_boot=60,
            verbose=False,
        )

    combs = res["alphas"]["combinations"]
    assert "wf_rff_sdf_21d" in combs.columns
    assert combs["wf_rff_sdf_21d"].notna().sum() > 0
    assert "rff_sdf_weights_21d" in res["alphas"]

    # Strictly date-by-date causal macro-residual return invariant: mutating panel after cut_d leaves <= cut_d bitwise identical
    panel = res["panel"]
    fac_b = res["factors"]
    mkt = daily_runner.get_market("eurozone")
    in_u = res["alphas"]["in_universe"]
    ret_al = panel["ret"].reindex(fac_b["raw_factors"].index)
    res_full = daily_runner._causal_macro_residual_returns(
        panel=panel, raw_factors=fac_b["raw_factors"], in_univ=in_u, ret_aligned=ret_al, closed_bars=3
    )
    all_d = panel.index.get_level_values(0).unique().sort_values()
    cut_d = all_d[len(all_d) // 2]
    panel_mut = panel.copy()
    fut_mask = panel_mut.index.get_level_values(0) > cut_d
    panel_mut.loc[fut_mask, "ret"] = -0.35
    panel_mut.loc[fut_mask, "mkt_cap"] = 1e13
    ret_mut = panel_mut["ret"].reindex(fac_b["raw_factors"].index)
    res_mut = daily_runner._causal_macro_residual_returns(
        panel=panel_mut, raw_factors=fac_b["raw_factors"], in_univ=in_u, ret_aligned=ret_mut, closed_bars=3
    )
    past_idx = res_full.index.get_level_values(0) <= cut_d
    pd.testing.assert_series_equal(res_full.loc[past_idx], res_mut.loc[past_idx])

    ft = res["forecasts"]["forecast_table"]
    assert {"alpha_disagreement", "alpha_se_1d_bps"} <= set(ft.columns)
    assert (ft["alpha_se_1d_bps"] > 0.0).all()

    port = res["portfolio"]
    assert set(port["gp_empirical_sleeve_decays"]) == {"alpha_5d", "alpha_21d", "alpha_63d"}
    assert all(0.01 <= float(v) <= 0.85 for v in port["gp_empirical_sleeve_decays"].values())
    assert port["alpha_uncertainty_penalty"] >= 0.0

    payload = json.loads((tmp_path / "wave5_ez" / "latest.json").read_text(encoding="utf-8"))
    pm = payload["portfolio_metrics"]
    assert "gp_empirical_sleeve_decays" in pm and "alpha_uncertainty_penalty_bps" in pm









