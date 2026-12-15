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
    assert len(EQUITY_FACTORS) == 85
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

    # Rich multi-statement Yahoo populates >= 76 of the 85 EQUITY_FACTORS (all except the 5 SEC XBRL text/Benford flags)
    assert len(out["factors"]["available_names"]) >= 76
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




