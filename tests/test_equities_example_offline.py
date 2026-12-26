"""
Offline tests of ``examples/equities_etf_end_to_end_yfinance.py`` on the simulated market.

The live test of this example skips wherever Yahoo is unreachable. These run everywhere and pin
down the properties a daily run depends on: the window reaches today, the cache refreshes, no
fundamental is ever invented, the survivorship warning is raised, and each day's signal report
compares itself with the day before.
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

from factorlab.data.sources import SyntheticYahoo
from factorlab.data.universe import SurvivorshipBiasError, SurvivorshipBiasWarning
from factorlab.risk.characteristics import style_characteristics

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "equities_etf_end_to_end_yfinance.py"
EQUITIES = ("AAPL", "MSFT", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL", "NEE")
TODAY = "2026-12-11"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("equities_etf_end_to_end_yfinance", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["equities_etf_end_to_end_yfinance"] = module
    spec.loader.exec_module(module)
    return module


def _yahoo(example, today=TODAY, **kwargs) -> SyntheticYahoo:
    kwargs.setdefault("split_tickers", {})
    return SyntheticYahoo(seed=3, today=today, sectors=example.SECTOR_MAP, **kwargs)


def _fetch(example, yahoo=None, **kwargs):
    kwargs.setdefault("as_of", TODAY)
    kwargs.setdefault("start", "2023-01-02")
    kwargs.setdefault("on_bias", "ignore")
    return example.fetch_yfinance_equities_and_macro_factors(
        equities=kwargs.pop("equities", EQUITIES), yf_module=yahoo or _yahoo(example), **kwargs
    )


# ---------------------------------------------------------------- dates and cache


def test_default_window_reaches_today(example):
    """The end date used to be fixed at 2026-12-01, so a later run never saw new prices."""
    assert example._exclusive_end(None, as_of="2026-12-11") == "2026-12-12"
    assert example._exclusive_end("2025-06-30") == "2025-06-30"
    assert pd.Timestamp(example._exclusive_end(None)) == pd.Timestamp.today().normalize() + pd.Timedelta(days=1)

    panel, factor_bench, spy_ret, rf_annual = _fetch(example)
    assert panel.index.get_level_values(0).max() == pd.Timestamp(TODAY)
    assert factor_bench.index.max() == pd.Timestamp(TODAY) and spy_ret.index.max() == pd.Timestamp(TODAY)
    assert rf_annual.between(0.0, 0.10).all()

    import inspect

    assert inspect.signature(example.run_end_to_end_yfinance_showcase).parameters["end"].default is None


def test_cache_is_reused_the_same_day_and_refreshed_the_next(example, tmp_path):
    yahoo = _yahoo(example)
    first, *_ = _fetch(example, yahoo, cache_dir=str(tmp_path))
    downloads = len(yahoo.calls)
    again, *_ = _fetch(example, yahoo, cache_dir=str(tmp_path))
    assert len(yahoo.calls) == downloads                      # served from the cache
    pd.testing.assert_frame_equal(again, first, check_freq=False)
    assert again.attrs["survivorship"].severity == "high"     # the audit is redone on a cached panel

    forced, *_ = _fetch(example, yahoo, cache_dir=str(tmp_path), refresh=True)
    assert len(yahoo.calls) > downloads
    pd.testing.assert_frame_equal(forced, first, check_freq=False)

    # Monday: yesterday's cache must not be served; the panel gains Monday's row and nothing else moves.
    monday = _yahoo(example, today="2026-12-14")
    fresh, *_ = _fetch(example, monday, cache_dir=str(tmp_path), as_of="2026-12-14")
    assert len(monday.calls) > 0
    assert fresh.index.get_level_values(0).max() == pd.Timestamp("2026-12-14")
    assert fresh.index.get_level_values(0).nunique() == first.index.get_level_values(0).nunique() + 1
    assert np.allclose(fresh.loc[first.index, "close"], first["close"])

    # A different request never reuses the cache, and a closed window is reused on any later day.
    other = _yahoo(example, today="2026-12-14")
    _fetch(example, other, cache_dir=str(tmp_path), as_of="2026-12-14", equities=EQUITIES[:5])
    assert len(other.calls) > 0
    closed_dir = tmp_path / "closed"
    _fetch(example, _yahoo(example), cache_dir=str(closed_dir), end="2026-06-30")
    later = _yahoo(example, today="2026-12-14")
    _fetch(example, later, cache_dir=str(closed_dir), end="2026-06-30", as_of="2026-12-14")
    assert later.calls == []

    # A cache written before the panel gained columns (the split factors) is downloaded again.
    meta_path = closed_dir / "yf_cache_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["panel_columns"] == example.PANEL_COLUMNS_VERSION == 3
    meta["panel_columns"] = 2
    meta_path.write_text(json.dumps(meta))
    older = _yahoo(example, today="2026-12-14")
    rebuilt, *_ = _fetch(example, older, cache_dir=str(closed_dir), end="2026-06-30", as_of="2026-12-14")
    assert len(older.calls) > 0 and {"dividends", "pit_total_assets", "share_factor"} <= set(rebuilt.columns)
    assert json.loads(meta_path.read_text())["panel_columns"] == 3
    served, *_ = _fetch(example, _yahoo(example, today="2026-12-14"), cache_dir=str(closed_dir), end="2026-06-30", as_of="2026-12-14")
    pd.testing.assert_frame_equal(served, rebuilt, check_freq=False)           # the two new columns survive the cache

    # A cache written before this change has no request record and is not trusted.
    (tmp_path / "yf_cache_meta.json").unlink()
    legacy = _yahoo(example, today="2026-12-14")
    _fetch(example, legacy, cache_dir=str(tmp_path), as_of="2026-12-14")
    assert len(legacy.calls) > 0


# ---------------------------------------------------------------- fundamentals


def test_no_fundamental_is_invented(example):
    """
    Market cap, book equity and revenue used to be replaced by multiples of traded volume and of each
    other wherever Yahoo had nothing, which made the value and size factors meaningless there.
    """
    yahoo = _yahoo(example, statement_history="yahoo")       # like the real service: four years, five quarters
    panel, *_ = _fetch(example, yahoo, start="2022-06-01")
    assert panel.attrs["fundamentals_source"] == "yfinance" and panel.attrs["simulated"] is True

    first_known = panel["mkt_cap"].dropna().index.get_level_values(0).min()
    # The oldest annual statement Yahoo serves is FY2022, public 60 days after 31 December 2022.
    assert first_known == pd.Timestamp("2023-03-01")
    early = panel[panel.index.get_level_values(0) < first_known]
    assert len(early) > 1000
    assert early[["mkt_cap", "pit_book_equity", "pit_earnings", "pit_revenue", "pit_total_assets"]].isna().all().all()

    late = panel[panel.index.get_level_values(0) >= "2023-06-01"]
    assert late[["mkt_cap", "pit_book_equity", "pit_revenue", "pit_total_assets"]].notna().all().all()
    assert (late["mkt_cap"] > 0).all()
    assert (late["pit_total_assets"] > late["pit_book_equity"]).all()          # assets are equity plus liabilities
    # Market cap is price times a real share count, not a multiple of volume: it tracks the unadjusted close.
    for ticker in ("AAPL", "XOM"):
        one = late.xs(ticker, level=1)
        implied_shares = one["mkt_cap"] / one["raw_close"]
        assert implied_shares.nunique() <= 20 and implied_shares.pct_change().abs().max() < 1e-9 + 0.0

    # The factors built on unknown fundamentals are unknown too.
    features, _ = example.run_core_and_feature_engineering_stage(panel)
    factors, _ = example.run_alpha_factor_library_stage(features)
    early_idx = factors.index.get_level_values(0) < first_known
    assert factors.loc[early_idx, ["val_bm_pit", "val_ep_pit", "size_smb_score"]].isna().all().all()
    assert factors.loc[~early_idx, "val_bm_pit"].notna().mean() > 0.95


def test_a_ticker_without_statements_gets_nan_and_a_warning(example):
    class NoStatements(SyntheticYahoo):
        def Ticker(self, symbol):  # noqa: N802
            if symbol == "XOM":
                raise RuntimeError("statement endpoint down")
            return super().Ticker(symbol)

    yahoo = NoStatements(seed=3, today=TODAY, split_tickers={})
    with pytest.warns(RuntimeWarning, match=r"No share count from yfinance for \['XOM'\]"):
        panel, *_ = _fetch(example, yahoo)
    xom = panel.xs("XOM", level=1)
    assert xom[["mkt_cap", "pit_book_equity", "pit_earnings", "pit_revenue", "pit_total_assets"]].isna().all().all()
    assert xom["close"].notna().all() and panel.xs("AAPL", level=1)["mkt_cap"].notna().any()


def test_a_ticker_without_prices_is_reported_not_silently_dropped(example):
    yahoo = _yahoo(example, unavailable=["CAT"])
    with pytest.warns(RuntimeWarning, match=r"No prices for \['CAT'\]"):
        panel, *_ = _fetch(example, yahoo)
    assert "CAT" not in panel.index.get_level_values(1)


def test_cash_dividends_and_total_assets_reach_the_panel(example):
    """The dividend yield, leverage and profitability styles of the risk model are built from these two columns."""
    yahoo = _yahoo(example)
    panel, *_ = _fetch(example, yahoo)
    served = yahoo.download(list(EQUITIES), start="2023-01-02")
    paid = panel["dividends"].unstack("ticker")
    assert np.allclose(paid, served["Dividends"].reindex(index=paid.index, columns=paid.columns).fillna(0.0))
    assert (paid >= 0.0).all().all() and panel["dividends"].notna().all()       # zero on a day without a payment, never NaN
    payers = paid.columns[(paid > 0.0).any()]
    assert 3 <= len(payers) <= len(EQUITIES)
    assert ((paid[payers] > 0.0).sum().between(14, 16)).all()                  # one payment a quarter since 2023
    # a year of payments over the unadjusted close is a dividend yield of a few per cent
    latest = paid.rolling(252).sum().iloc[-1] / panel["raw_close"].unstack("ticker").iloc[-1]
    assert latest[payers].between(0.003, 0.10).all() and (latest.drop(payers) == 0.0).all()

    assets = panel["pit_total_assets"].unstack("ticker")
    book = panel["pit_book_equity"].unstack("ticker")
    known = assets.notna()
    assert known.equals(book.notna()) and known.iloc[-1].all()                  # public with the same filing as book equity
    ratio = (assets / book).iloc[-1]
    assert ratio.between(1.05, 4.0).all() and ratio.nunique() == len(ratio)     # liabilities of a quarter to 70% of the assets

    work = panel.assign(ret=panel["close"].groupby(level=1).pct_change())
    styles = example.style_characteristics(
        work, price_col="close", return_col="ret", cap_col="mkt_cap", book_col="pit_book_equity", earnings_col="pit_earnings",
        sales_col="pit_revenue", assets_col="pit_total_assets", dividend_col="dividends", raw_price_col="raw_close",
        styles=["dividend_yield", "leverage", "profitability"],
    ).xs(pd.Timestamp(TODAY), level=0)
    assert styles.notna().all().all()
    assert (styles.loc[payers, "dividend_yield"] > 0.0).all() and (styles["dividend_yield"].drop(payers) == 0.0).all()
    # the more of its assets a company owes, the higher its leverage exposure
    assert styles["leverage"].corr(1.0 - 1.0 / ratio, method="spearman") > 0.6


@pytest.mark.parametrize("restated", [False, True])
def test_market_cap_is_continuous_through_a_split(example, restated):
    """Yahoo's Close is restated for a split; the share count must be put on the same basis, whichever way it is served."""
    yahoo = SyntheticYahoo(
        seed=3, today=TODAY, restate_shares=restated, split_tickers={"AAPL": ("2025-03-14", 4.0)}
    )
    panel, *_ = _fetch(example, yahoo)
    cap = panel.xs("AAPL", level=1)["mkt_cap"].dropna()
    assert cap.index.min() < pd.Timestamp("2025-01-01") < pd.Timestamp("2025-06-01") < cap.index.max()
    assert cap.pct_change().abs().max() < 0.30           # a 4-for-1 basis error would show as +300% or -75%
    truth = yahoo.download(["AAPL"], start="2023-01-02")["Close"]["AAPL"] * yahoo.Ticker("AAPL")._fund["shares_restated"].iloc[-1]
    assert np.allclose(cap, truth.reindex(cap.index), rtol=1e-9)


class ListsSpinOff(SyntheticYahoo):
    """Yahoo with a spin-off of AAPL: its older prices are divided by 1.253, the split column says so, no share count changes."""

    DAY = "2025-03-14"

    def download(self, tickers, *args, **kwargs):
        frame = super().download(tickers, *args, **kwargs)
        if ("Stock Splits", "AAPL") in frame.columns and pd.Timestamp(self.DAY) in frame.index:
            frame.loc[self.DAY, ("Stock Splits", "AAPL")] = 1.253
        return frame


def test_market_cap_loses_what_is_spun_off(example):
    """The value of the parent before a spin-off includes the company it owned then, and does not afterwards."""
    yahoo = ListsSpinOff(seed=3, today=TODAY, split_tickers={})
    panel, *_ = _fetch(example, yahoo)
    apple = panel.xs("AAPL", level=1)
    cap = apple["mkt_cap"].dropna()
    shares = yahoo.Ticker("AAPL")._fund["shares_restated"].iloc[-1]
    ratio = np.where(cap.index < pd.Timestamp(ListsSpinOff.DAY), 1.253, 1.0)
    assert set(ratio) == {1.0, 1.253}
    assert np.allclose(cap, apple["raw_close"].reindex(cap.index) * ratio * shares, rtol=1e-9)
    # the risk stage reads the share count from these columns: no share was issued or bought back
    traded = apple["raw_close"] * np.where(apple.index < pd.Timestamp(ListsSpinOff.DAY), 1.253, 1.0)
    assert np.allclose(apple["close_unadj"], traded) and (apple["share_factor"] == 1.0).all()
    issued = style_characteristics(
        panel, assets_col="pit_total_assets", raw_price_col="close_unadj", styles=["investment_quality"], descriptors=True
    )["net_issuance"].xs("AAPL", level=1).dropna()
    assert len(issued) > 100 and (issued.index > pd.Timestamp(ListsSpinOff.DAY)).any() and np.abs(issued).max() < 1e-9
    other = panel.xs("MSFT", level=1)["mkt_cap"]
    plain, *_ = _fetch(example, SyntheticYahoo(seed=3, today=TODAY, split_tickers={}))
    pd.testing.assert_series_equal(other, plain.xs("MSFT", level=1)["mkt_cap"])


def test_share_counts_are_put_on_the_current_split_basis(example):
    periods = pd.to_datetime(["2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30"])
    splits = pd.Series(0.0, index=pd.bdate_range("2023-01-02", "2024-12-31"))
    splits.loc["2024-06-10"] = 10.0

    as_reported = pd.Series([2.46e9, 2.46e9, 24.6e9, 24.5e9], index=periods)
    fixed = example._shares_on_current_split_basis(as_reported, splits)
    assert np.allclose(fixed, [24.6e9, 24.6e9, 24.6e9, 24.5e9])

    already_restated = pd.Series([24.6e9, 24.6e9, 24.6e9, 24.5e9], index=periods)
    pd.testing.assert_series_equal(example._shares_on_current_split_basis(already_restated, splits), already_restated)

    # A buyback or an issue is not a split: a 15% change next to a 10-for-1 split leaves the counts alone.
    issue = pd.Series([2.0e9, 2.0e9, 2.3e9, 2.3e9], index=periods)
    pd.testing.assert_series_equal(example._shares_on_current_split_basis(issue, splits), issue)

    # No statement after the split yet: nothing can be checked, nothing is changed.
    before_only = as_reported.iloc[:2]
    pd.testing.assert_series_equal(example._shares_on_current_split_basis(before_only, splits), before_only)
    pd.testing.assert_series_equal(example._shares_on_current_split_basis(as_reported, None), as_reported)


def test_edgar_fundamentals_are_used_when_a_client_is_given(example):
    """With an EDGAR client the figures come from filings, and the reported share count is split-adjusted."""

    class FakeEdgar:
        def __init__(self, with_assets=False):
            self.requests = []
            self.with_assets = with_assets

        def fundamentals(self, ids, dates, fields=None, period_end_for=(), filed_for=()):
            self.requests.append({"ids": list(ids), "fields": list(fields), "period_end_for": tuple(period_end_for),
                                  "filed_for": tuple(filed_for)})
            dates = pd.DatetimeIndex(dates)
            index = pd.MultiIndex.from_product([dates, ["AAPL", "MSFT"]], names=["date", "ticker"])
            frame = pd.DataFrame(index=index).reset_index()
            filed_late = frame["date"] >= "2023-08-04"
            after_split = frame["date"] >= "2025-05-02"           # first filing after the split
            apple = frame["ticker"] == "AAPL"
            frame["shares_outstanding"] = np.where(apple, np.where(after_split, 4.0e9, 1.0e9), 7.4e9)
            frame["shares_outstanding_period_end"] = np.where(
                apple & after_split, pd.Timestamp("2025-04-18"), pd.Timestamp("2023-07-21")
            )
            frame["weighted_shares"] = np.nan
            frame["weighted_shares_period_end"] = pd.NaT
            frame["book_equity"] = np.where(apple, 6.0e10, 2.0e11)
            frame["net_income"] = np.where(apple, 9.7e10, 7.2e10)
            frame["revenue"] = np.where(apple, 3.8e11, 2.1e11)
            frame.loc[~filed_late, ["shares_outstanding", "book_equity", "net_income", "revenue"]] = np.nan
            frame.loc[~filed_late, "shares_outstanding_period_end"] = pd.NaT
            if self.with_assets:
                frame["total_assets"] = np.where(filed_late, np.where(apple, 3.5e11, 4.1e11), np.nan)
            return frame.set_index(["date", "ticker"])

    edgar = FakeEdgar()
    yahoo = SyntheticYahoo(seed=3, today=TODAY, split_tickers={"AAPL": ("2025-03-14", 4.0)})
    with pytest.warns(RuntimeWarning, match="No share count from edgar"):
        panel, *_ = _fetch(example, yahoo, edgar=edgar)            # fundamentals="auto" picks EDGAR
    assert panel.attrs["fundamentals_source"] == "edgar"
    assert edgar.requests[0]["ids"] == list(EQUITIES)
    assert "shares_outstanding" in edgar.requests[0]["period_end_for"]
    assert "shares_outstanding" in edgar.requests[0]["filed_for"]

    apple = panel.xs("AAPL", level=1)
    assert apple.loc[:"2023-08-03", "mkt_cap"].isna().all() and apple.loc["2023-08-04":, "mkt_cap"].notna().all()
    # 1bn shares reported before the 4-for-1 split are 4bn on today's basis: cap = restated close x 4bn throughout.
    assert np.allclose(apple["mkt_cap"].dropna(), apple["raw_close"].loc["2023-08-04":] * 4.0e9)
    assert (apple["pit_earnings"].dropna() == 9.7e10).all()
    assert panel.xs("JPM", level=1)["mkt_cap"].isna().all()       # not covered by the fake: NaN, not a guess
    # total assets are asked for; a client that does not serve them leaves them unknown
    assert "total_assets" in edgar.requests[0]["fields"] and panel["pit_total_assets"].isna().all()
    with pytest.warns(RuntimeWarning, match="No share count from edgar"):
        filed, *_ = _fetch(example, SyntheticYahoo(seed=3, today=TODAY, split_tickers={}), edgar=FakeEdgar(with_assets=True))
    apple = filed.xs("AAPL", level=1)["pit_total_assets"]
    assert apple.loc[:"2023-08-03"].isna().all() and (apple.loc["2023-08-04":] == 3.5e11).all()
    assert (filed.xs("MSFT", level=1)["pit_total_assets"].dropna() == 4.1e11).all()
    assert filed.xs("JPM", level=1)["pit_total_assets"].isna().all()

    with pytest.raises(ValueError, match="simulated market has no SEC filings"):
        _fetch(example, _yahoo(example), fundamentals="edgar")
    with pytest.raises(ValueError, match="fundamentals must be"):
        _fetch(example, _yahoo(example), fundamentals="bloomberg")


# ---------------------------------------------------------------- survivorship


def test_the_fixed_ticker_list_is_flagged_as_survivor_only(example):
    with pytest.warns(SurvivorshipBiasWarning, match="SURVIVOR-ONLY DATA"):
        panel, *_ = _fetch(example, on_bias="warn")
    report = panel.attrs["survivorship"]
    assert report.severity == "high" and report.survivor_only
    with pytest.raises(SurvivorshipBiasError):
        _fetch(example, on_bias="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SurvivorshipBiasWarning)
        _fetch(example, on_bias="ignore")


# ---------------------------------------------------------------- the whole example


def test_the_whole_example_runs_offline(example, tmp_path, capsys):
    """All eleven stages on the simulated market, as `--offline --report-dir ...` runs them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = example.run_end_to_end_yfinance_showcase(
            equities=EQUITIES,
            start="2023-01-02",
            eval_start="2025-01-02",
            output_dir=str(tmp_path / "charts"),
            cache_dir=str(tmp_path / "cache"),
            verbose=True,
            yf_module=_yahoo(example, statement_history="yahoo"),
            as_of=TODAY,
            report_dir=str(tmp_path / "report"),
        )
    printed = capsys.readouterr().out
    assert "SIMULATED DATA - NOT MARKET PRICES" in printed
    assert "Survivorship audit: HIGH" in printed and "unknown values stay NaN" in printed

    panel = out["panel"]
    assert panel.index.get_level_values(0).max() == pd.Timestamp(TODAY)
    assert set(panel.index.get_level_values(1)) == set(EQUITIES)
    assert out["data_notes"]["simulated"] is True and out["data_notes"]["survivorship"].severity == "high"

    latest = panel.xs(pd.Timestamp(TODAY), level=0)
    assert latest["signal"].notna().sum() >= len(EQUITIES) - 2      # today's signal exists for the liquid names
    assert latest["composite_alpha"].notna().all()

    returns = out["stage8_backtesting"]["returns_matrix"]
    assert returns.shape[1] == 15 and returns.index.max() == pd.Timestamp(TODAY)
    assert np.isfinite(returns.to_numpy()).all()
    table = out["stage9_analytics"]["performance_table"]
    assert np.isfinite(table.loc[returns.columns, ["CAGR", "AnnVol", "Sharpe", "MaxDD"]].to_numpy()).all()
    charts = [Path(p) for p in out["stage10_charts"]]
    assert len(charts) == 20 and all(p.is_file() and p.stat().st_size > 5_000 for p in charts)
    assert {"07_drawdowns.png", "13_quintile_returns.png", "14_factor_evidence.png", "16_weights_history.png",
            "17_risk_contributions.png", "19_market_regime.png", "20_factor_risk_sources.png"} <= {p.name for p in charts}

    # Stage 7: ten stocks carry the market and two styles; the model joins the covariance comparison and is scored.
    risk = out["stage7_risk"]["factor_risk_model"]
    info = risk["structure"]
    assert info["n_names"] == 10 and info["max_free_factors"] == 3 and info["styles"] == ["beta", "momentum"]
    assert list(risk["model"].factors_) == ["market", "beta", "momentum"] and info["groups"] == {}
    assert info["first_date"] > pd.Timestamp("2023-03-01") + pd.Timedelta(days=60)     # Yahoo's oldest statement, then 60 regressions
    comparison = out["stage7_risk"]["covariance_comparison"]
    assert comparison.index[-1] == "FactorRiskModel" and len(comparison) == 13
    assert comparison.loc["FactorRiskModel", "MinEig"] > 0.0 and np.isfinite(comparison.loc["FactorRiskModel", "OOS_GMV_AnnVol"])
    split = risk["risk_decomposition"]
    assert np.allclose(split[["Market", "Styles", "Stock-specific"]].astype(float).sum(axis=1), 1.0)
    assert risk["scorecard"]["bias"].unstack(0)["FactorRiskModel"].between(0.7, 1.3).all()
    assert "Structural Factor Risk Model: 3 factors for 10 stocks (market, 2 styles)" in printed
    assert "FactorRiskModel" in printed and "One-day risk forecasts after 2025-01-01" in printed
    weights = out["stage8_backtesting"]["weights"]
    assert set(weights) == set(returns.columns) and set(weights["EqualWeighted"].columns) <= set(EQUITIES)

    # Stage 11: the signal report for today, flagged as simulated and survivor-only.
    monitor = out["stage11_signal_monitor"]
    report = monitor["report"]
    assert report.as_of == TODAY and report.previous_as_of is None and report.score_name == "composite_alpha"
    assert len(report.evidence) == len(example.FACTOR_ALIASES) + 9 and len(example.FACTOR_ALIASES) == 40
    assert report.evidence["last_date"].max() < pd.Timestamp(TODAY) - pd.Timedelta(days=21)      # 21 trading days not scored yet
    warned = [item["text"] for item in report.news if item["level"] == "warning"]
    assert len(warned) == 2 and warned[0].startswith("SIMULATED DATA") and warned[1].startswith("Survivor-only universe")
    assert set(report.snapshot.index) == set(EQUITIES) and (report.snapshot["side"] == "long").sum() == 2
    assert np.isfinite(monitor["signal_portfolio"]["net_sharpe"])
    assert "[Stage 11] Daily signal report written to" in printed and "### What is new" in printed
    page = Path(monitor["paths"]["html"]).read_text(encoding="utf-8")
    assert "FactorLab daily signal report (simulated data)" in page and page.count("data:image/png;base64,") == 6
    # ... with the predicted risk of the two groups held long and short, as Stage 7 computed it
    row = split.loc["Long-short on composite_alpha"]
    assert report.risk["date"] == TODAY and report.risk["volatility"] == pytest.approx(row["predicted_vol"], abs=1e-6)
    assert report.risk["n_long"] == 2 and report.risk["n_short"] == 2 and report.risk["uncovered"] == []
    assert report.risk["source_names"] == {"market": "Market", "style": "Styles", "specific": "Stock-specific"}
    assert [item["level"] for item in report.news if item["kind"] == "risk"] == ["info"]
    assert "### Risk of the long-short portfolio" in printed and "<h2>Risk of the long-short portfolio</h2>" in page
    assert "Predicted risk" in page and f"{report.risk['volatility']:.1%}" in page


def test_the_daily_run_compares_each_day_with_the_one_before(example, tmp_path):
    """`--daily` on two consecutive days, then again on the second: what a cron job does."""
    report_dir, cache_dir = tmp_path / "reports", tmp_path / "cache"

    def run(today: str):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return example.run_end_to_end_yfinance_showcase(
                equities=EQUITIES, start="2023-01-02", eval_start="2025-01-02", cache_dir=str(cache_dir), verbose=False,
                yf_module=_yahoo(example, today=today), as_of=today, report_dir=str(report_dir), daily=True,
            )

    first = run("2026-12-10")
    assert first["stage6_learning"] is None and first["stage8_backtesting"] is None and first["stage10_charts"] == []
    monday = first["stage11_signal_monitor"]["report"]
    assert monday.as_of == "2026-12-10" and monday.previous_as_of is None
    assert any("First run" in item["text"] for item in monday.news)
    # the daily run fits the risk model for today's risk and leaves the scoring of its forecasts to the full run
    fitted = first["stage7_risk"]["factor_risk_model"]
    assert fitted["scorecard"] is None and fitted["structure"]["as_of"] == pd.Timestamp("2026-12-10")
    assert monday.risk["date"] == "2026-12-10" and 0.05 < monday.risk["volatility"] < 1.0

    second = run(TODAY)
    tuesday = second["stage11_signal_monitor"]["report"]
    assert tuesday.as_of == TODAY and tuesday.previous_as_of == "2026-12-10"         # the cache did not hide the new day
    assert not any("First run" in item["text"] for item in tuesday.news)
    assert not any(item["kind"] == "revision" for item in tuesday.news)               # the simulated history is never restated
    assert "previous_run" in tuesday.changes
    assert all(s["runs"] == 2 for s in tuesday.summary["streaks"].values()) or any(
        item["kind"] == "factor" and item["level"] == "new" for item in tuesday.news
    )

    again = run(TODAY)["stage11_signal_monitor"]["report"]
    assert again.previous_as_of == "2026-12-10" and again.summary["long"] == tuesday.summary["long"]
    state = example.load_signal_state(report_dir / "signal_state.json")
    assert [r["as_of"] for r in state["runs"]] == ["2026-12-10", TODAY]
    # each run stores its risk figure, so the next one can say when it moved
    assert [r["risk"]["volatility"] for r in state["runs"]] == [monday.risk["volatility"], tuesday.risk["volatility"]]
    assert tuesday.risk["date"] == TODAY and again.risk == tuesday.risk
    moved = abs(np.log(tuesday.risk["volatility"] / monday.risk["volatility"])) > np.log(1.25)
    assert any(item["kind"] == "risk" and item["level"] == "new" for item in tuesday.news) == moved
    assert {p.name for p in report_dir.iterdir()} == {
        "latest.html", "signals_2026-12-10.html", f"signals_{TODAY}.html", "latest.json", "whats_new.md", "signal_state.json",
    }

    # Replaying yesterday from today's panel gives yesterday's ranking: nothing from today leaks into it.
    replay = example.run_signal_monitor_stage(
        second["panel"], ["sleeve_momentum", "sleeve_value", "sleeve_carry", "sleeve_quality", "sleeve_low_risk", "sleeve_reversal"],
        second["stage7_risk"], second["spy_ret"], str(tmp_path / "replay"), data_notes=second["data_notes"], as_of="2026-12-10",
    )["report"]
    assert replay.as_of == "2026-12-10" and replay.summary["long"] == monday.summary["long"]
    assert replay.summary["scores"] == pytest.approx(monday.summary["scores"], abs=1e-6)
    # ... and yesterday's risk: the model's forecast for a date uses nothing that came after it
    assert replay.risk["date"] == "2026-12-10" and replay.risk["volatility"] == pytest.approx(monday.risk["volatility"], rel=1e-6)


def test_the_daily_report_survives_a_failure_of_the_risk_stage(example, tmp_path, monkeypatch):
    """A daily job must not lose its report to one stage: it is written without the risk section and says why."""

    def broken(*args, **kwargs):
        raise RuntimeError("no forecast today")

    monkeypatch.setattr(example, "run_factor_risk_model_stage", broken)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = example.run_end_to_end_yfinance_showcase(
            equities=EQUITIES, start="2023-01-02", eval_start="2025-01-02", cache_dir=str(tmp_path / "cache"), verbose=False,
            yf_module=_yahoo(example), as_of=TODAY, report_dir=str(tmp_path / "reports"), daily=True,
        )
    said = [str(item.message) for item in caught if issubclass(item.category, RuntimeWarning)]
    assert any("The factor risk model stage failed" in text and "RuntimeError: no forecast today" in text for text in said)
    assert out["stage7_risk"]["factor_risk_model"] == {"skipped": "The stage failed (RuntimeError: no forecast today)."}
    report = out["stage11_signal_monitor"]["report"]
    assert report.as_of == TODAY and report.risk is None and not any(item["kind"] == "risk" for item in report.news)
    assert [note for note in report.notes if note.startswith("No risk section")] == [
        "No risk section: the factor risk model was not fitted. The stage failed (RuntimeError: no forecast today)."
    ]
    page = Path(out["stage11_signal_monitor"]["paths"]["html"]).read_text(encoding="utf-8")
    assert "Risk of the long-short portfolio" not in page and "No risk section" in page
