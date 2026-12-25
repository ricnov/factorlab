"""
Comprehensive End-to-End FactorLab Showcase with Live Non-Crypto Market Data (`yfinance`)
=========================================================================================

Exercises 100% of the FactorLab quantitative research and portfolio management library on
real US Multi-Sector Large-Cap Equities, Traded US Equity Style/Macro ETFs, SEC-reported
point-in-time fundamentals, and the 13-Week US Treasury Bill risk-free rate sourced live
from Yahoo Finance via `yfinance` (zero cryptocurrency data):

  Stage 1 : Live `yfinance` Data Ingestion & SEC Filing-Lagged (+60d) Point-in-Time Panel
  Stage 2 : Universe Filtering, Core Pipelines, Rolling R2PCA OOS Continuation & Features
  Stage 3 : Full Alpha Factor Library — 40 Factors across Trend (incl. Overnight/FIP/52W-High), Reversal,
            Value, Carry, Vol, Low-Risk (incl. DownsideBeta), Liquidity (incl. Pastor-Stambaugh & Roll),
            Skew/Behavioral (incl. Salience & Coskewness) & Size
  Stage 4 : Targets, Factor Tear-Sheets (Newey-West HAC IC), Double Sorts & Factor-Mimicking Portfolios
  Stage 5 : Signal Construction, Horizon-Purged `OptimalICFactorCombiner` & Antonacci Dual Momentum
  Stage 6 : Leakage-Free ML — PurgedKFold, CPCV, IPCA (Kelly-Pruitt-Su 2019), Random Fourier Features Ridge
            (Kelly-Malamud-Zhou 2024), Feature Selection, Econometrics, PPCA, Ridge, SPCA & Classification
  Stage 7 : Risk Covariance Shrinkage (LW2020, QIS/LIS/GIS LW2022, Gerber GS2), Tail Co-Exceedance,
            Marchenko-Pastur Denoising, Causal Turbulence & Online Statistical Jump Model Regimes;
            Structural Factor Risk Model (market, sectors, countries and style factors, as many as the
            universe can carry): predicted risk by source, one-day forecasts scored against rolling estimators
  Stage 8 : Event-Driven Backtesting (`BacktestEngine` + Causal `month_end` `Rebalancer` + Composite Transaction Costs)
            across 15 FactorLab Optimizer Configurations (incl. CDaR, Black-Litterman & Gerber Min-Vol)
  Stage 9 : Institutional Analytics (`Metrics`, `PSR`, `DSR`, `MinTRL`, `PBO`, Romano-Wolf Stepdown FWER & BHY FDR),
            Euler Risk/Return Attribution & Fama-MacBeth
  Stage 10: Headless Visualizations: 20 charts (equity curves, drawdowns, rolling Sharpe, return distribution,
            strategy tear-sheet, IC series and decay, quintile returns, factor evidence, signal heatmap,
            holdings, risk contributions, clustered correlations, market regime, predicted risk by factor)
  Stage 11: Daily Signal Monitor: every factor tested against realised returns with a multiple-testing
            correction, today's stock ranking, the predicted risk of its long-short portfolio, and what
            changed since the previous run, as one HTML report

Usage
-----
  python3 examples/equities_etf_end_to_end_yfinance.py
  python3 examples/equities_etf_end_to_end_yfinance.py --output-dir /tmp/factorlab_yf_report

  # Once a day: the signal report only (about half a minute). Open factorlab_reports/latest.html.
  python3 examples/equities_etf_end_to_end_yfinance.py --daily --report-dir factorlab_reports

  # Without a network connection, on a simulated market (the numbers are not market data).
  python3 examples/equities_etf_end_to_end_yfinance.py --daily --offline

Other markets
-------------
Every stage reads the market from a definition (`factorlab.data.markets.EquityMarket`): the stocks, the
benchmark fund, the funds behind each style factor, the risk-free rate, the reporting lag and the currency.
`--market eurozone` runs the same eleven stages on the 50 EURO STOXX 50 members in euro, with the euro
short-term rate from the ECB. `examples/equities_etf_end_to_end_eurozone.py` is that command as a script.

  python3 examples/equities_etf_end_to_end_yfinance.py --market eurozone
  python3 examples/equities_etf_end_to_end_yfinance.py --market eurozone --daily
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# 1. Core, Universe & Feature Engineering
from factorlab.core import BaseTransform, Pipeline
from factorlab.core.estimators import R2PCA as CoreR2PCA
from factorlab.core.time_series import ExpandingTransform, RollingTransform
from factorlab.data.markets import EUROZONE_LARGE_CAP, US_LARGE_CAP, EquityMarket, get_market
from factorlab.data.sources import SEC_USER_AGENT_ENV, EdgarClient, SyntheticYahoo, market_cap
from factorlab.data.sources.ecb import EcbClient
from factorlab.data.sources.synthetic import eurozone_exchange_holidays
from factorlab.data.universe import LiquidityFilter, PointInTimeUniverse, audit_survivorship
from factorlab.features import Betas, IdiosyncraticReturns, Ratios, Residuals
from factorlab.features.transforms import (
    CumulativeReturn,
    Dispersion,
    LogReturn,
    MedianAbsoluteDeviation,
    MinMaxScaler,
    NotionalValue,
    Orthogonalize,
    PctChange,
    Quantize,
    Rank,
    RobustZScore,
    TotalReturn,
    VWAP,
    WindowSmoother,
    ZScore,
)

# 2. Full Alpha Factor Library & Factor Analysis
from factorlab.factors.analysis import (
    compute_ic,
    compute_quantile_returns,
    create_factor_tear_sheet,
    factor_autocorrelation,
    ic_decay,
    ic_summary,
    net_factor_returns,
    quantile_spread,
    quantile_turnover,
)
from factorlab.factors.library.carry.carry_yield import Yield
from factorlab.factors.library.liquidity import (
    Amihud,
    EDGE,
    HighLowSpreadEstimator,
    PastorStambaughLiquidity,
    RollSpread,
)
from factorlab.factors.library.low_risk import Beta, DownsideBeta, MaxDD
from factorlab.factors.library.reversal import IdiosyncraticDeviation, LinearDeviation, RSIDetrended
from factorlab.factors.library.size.size import Size
from factorlab.factors.library.skew import Coskewness, ISkew, MaxMin, Salience, SkewnessFactor
from factorlab.factors.library.trend import (
    ADX,
    AlphaMomentum,
    Breakout,
    EWMA,
    High52Week,
    InformationDiscreteness,
    Intensity,
    OvernightMomentum,
    PriceMomentum,
    RSI,
    SNR,
    TimeTrend,
    TripleEWMADifference,
)
from factorlab.factors.library.value.value_ratio import ValueRatio
from factorlab.factors.library.value.value_residual import ValueResidual
from factorlab.factors.library.volatility import ATR, GarmanKlass, IVol, Parkinson, RogersSatchell, YangZhang

# 3. Targets, Signals & Machine Learning
from factorlab.learning import (
    Classification,
    CombinatorialPurgedCV,
    FeatureSelection,
    Forecast,
    IPCA,
    PCAWrapper,
    PPCA,
    PurgedKFold,
    R2PCA as LearningR2PCA,
    RandomFourierFeaturesRidge,
    Regression,
    SPCA,
    TimeSeriesAnalysis,
)
from factorlab.learning.param_grid_search import strategy_param_grid_search
from factorlab.signals import (
    DiscreteQuantileSignal,
    DualSignal,
    OptimalICFactorCombiner,
    QuantileSignal,
    RankSignal,
    ScoreSignal,
    Signal,
    SignalGenerator,
)
from factorlab.targets import (
    ExcessReturns,
    ForwardReturns,
    ResidualReturns,
    ReturnEstimators,
    TripleBarrierLabels,
)

# 4. Risk, Portfolio Construction, Optimization, Cost Models, Execution & Backtesting
from factorlab.backtesting import BacktestEngine
from factorlab.execution import Rebalancer
from factorlab.portfolio.construction import FMP, PortfolioSort, Weights
from factorlab.portfolio.cost_models import (
    CompositeCostModel,
    FixedCommissionModel,
    FundingCostModel,
    SpreadCostModel,
    SquareRootImpactModel,
    TransactionTaxModel,
)
from factorlab.portfolio.market_returns import EqualWeightedMarketReturn
from factorlab.portfolio.optimization import (
    BlackLittermanOptimizer,
    CDaROptimizer,
    CVaROptimizer,
    EqualWeighted,
    HERC,
    HRP,
    InverseVolatility,
    MaxDiversification,
    MeanVarianceOptimizer,
    MinVolOptimizer,
    NCO,
    PortfolioOptimizer,
    RiskParity,
    SignalWeighted,
)
from factorlab.research import (
    StatisticalJumpModel,
    build_signal_report,
    factor_evidence,
    gerber_covariance,
    gis_covariance,
    lis_covariance,
    minimum_track_record_length,
    probability_of_backtest_overfitting,
    load_signal_state,
    long_short_weights,
    previous_summary,
    qis_covariance,
    romano_wolf_stepdown,
    signal_snapshot,
    tail_dependence_matrix,
    write_signal_report,
)
from factorlab.risk import FactorRiskModel, RiskMetrics, RollingCovariance, compare_risk_models, fold_thin_groups
from factorlab.risk.characteristics import style_characteristics
from factorlab.strategy import Strategy

# 5. Analytics, Multi-Factor Attribution & Visualization
from factorlab.analytics import FactorModel, Metrics, Performance
from factorlab.visualization import (
    monthly_returns_heatmap,
    plot_bar,
    plot_correlation_matrix,
    plot_drawdown,
    plot_factor_evidence,
    plot_heatmap,
    plot_ic_decay,
    plot_ic_series,
    plot_quantile_returns,
    plot_regime_timeline,
    plot_return_distribution,
    plot_risk_contributions,
    plot_rolling_sharpe,
    plot_scatter,
    plot_series,
    plot_signal_heatmap,
    plot_strategy_tearsheet,
    plot_table,
    plot_weights_history,
)


# ---------------------------------------------------------------------------
# Market Definitions: US (20 Multi-Sector Large Caps, 7 Style/Macro ETFs, 3M T-Bill) and Eurozone
# ---------------------------------------------------------------------------
#
# Everything that is specific to one market lives in `factorlab.data.markets`: `US_LARGE_CAP` is what
# this example always ran on, `EUROZONE_LARGE_CAP` is the 50 EURO STOXX 50 members in euro. The names
# below are kept for code written against the US-only version of this file.

DEFAULT_US_EQUITIES: Tuple[str, ...] = US_LARGE_CAP.tickers
SECTOR_MAP: Dict[str, str] = dict(US_LARGE_CAP.sectors)
FACTOR_ETFS: Tuple[str, ...] = US_LARGE_CAP.style_funds   # SPY and the funds behind SMB, HML, MOM, BAB, QUAL, TERM
TBILL_TICKER: str = US_LARGE_CAP.risk_free_ticker         # ^IRX: 13-week US Treasury bill, annualized yield (%)
DEFAULT_EUROZONE_EQUITIES: Tuple[str, ...] = EUROZONE_LARGE_CAP.tickers

FUNDAMENTALS_LABEL: Dict[str, str] = {
    "edgar": "SEC EDGAR, keyed on filing date (point-in-time)",
    "yfinance": "Yahoo statements +60d lag (last four years only, as restated today; set SEC_USER_AGENT for EDGAR)",
}


def fundamentals_label(source: str, market: Union[str, EquityMarket, None] = None) -> str:
    """One line on where the fundamentals come from, for the console and the report."""
    mkt = get_market(market)
    if source == "edgar" or mkt.edgar:
        return FUNDAMENTALS_LABEL[source]
    return (
        f"Yahoo statements, taken as public {mkt.annual_filing_lag_days} days after a fiscal year ends and "
        f"{mkt.interim_filing_lag_days} days after an interim period (last four years only, as restated today; "
        f"the SEC holds no filings for these companies)"
    )


def benchmark_column(market: Union[str, EquityMarket, None] = None) -> str:
    """Name of the benchmark row in the performance table: "SPY_Benchmark", "EUROSTOXX50_Benchmark"."""
    return get_market(market).benchmark_label.replace(" ", "") + "_Benchmark"


def _cs_zscore(series: pd.Series, clip: float = 3.0) -> pd.Series:
    """
    Strictly cross-sectional date-by-date winsorized Z-score preserving NaNs.

    A date with fewer than three values is all NaN, and a date whose values are all equal scores 0.
    Vectorised: one grouped mean, standard deviation and count instead of a Python call per date.
    """
    grouped = series.groupby(level=0)
    count = grouped.transform("count")
    mean = grouped.transform("mean")
    sd = grouped.transform("std")
    flat = ~np.isfinite(sd) | (sd <= 1e-12)
    z = ((series - mean) / sd.where(~flat)).clip(-clip, clip)
    z = z.where(~flat, 0.0).where(series.notna())
    return z.where(count >= 3).astype(float)


def _exclusive_end(end: Optional[str], as_of: Optional[str] = None) -> str:
    """
    Yahoo's `end` is exclusive. `None` means "up to and including today", which is what a daily run
    wants: the day after `as_of` (default: the current date).
    """
    if end is not None:
        return pd.Timestamp(end).strftime("%Y-%m-%d")
    today = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    return (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _shares_on_current_split_basis(shares: pd.Series, splits: Optional[pd.Series]) -> pd.Series:
    """
    Puts a share-count history (indexed by fiscal period end) on the same split basis as Yahoo's
    `Close`, which is restated for every split up to the download.

    A data vendor may serve share counts as each report stated them, or already restated. The two are
    told apart from the data: if the count jumps by about the split ratio between the last statement
    before a split and the first one after it, the earlier counts are as reported and are multiplied by
    the ratio. A split with no statement on both sides cannot be checked and is left alone.
    """
    if splits is None or shares.empty:
        return shares
    out = shares.sort_index().astype(float).copy()
    events = splits[splits > 0.0].dropna()
    for day, ratio in events.items():
        before, after = out[out.index < day], out[out.index >= day]
        if before.empty or after.empty or ratio <= 0.0 or ratio == 1.0:
            continue
        jump = float(after.iloc[0]) / float(before.iloc[-1]) if before.iloc[-1] else np.nan
        if np.isfinite(jump) and abs(np.log(jump / ratio)) < abs(np.log(jump)):
            out.loc[before.index] = before * float(ratio)
    return out


def _extract_pit_statement_series(
    stmt: Optional[pd.DataFrame],
    candidate_rows: Tuple[str, ...],
    trading_dates: pd.DatetimeIndex,
    filing_lag_days: int = 60,
    quarterly_sum_k: int = 1,
    splits: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Extracts a fundamental metric from a `yfinance` statement, shifts each fiscal period-end
    date forward by `filing_lag_days` (default +60 calendar days for SEC 10-K/10-Q availability),
    and forward-fills strictly causally onto `trading_dates` (never backfilling).

    Pass `splits` (Yahoo's "Stock Splits" column) for share counts only; see
    `_shares_on_current_split_basis`.
    """
    if stmt is None or stmt.empty:
        return pd.Series(np.nan, index=trading_dates, dtype=float)
    chosen_row = next((r for r in candidate_rows if r in stmt.index), None)
    if chosen_row is None:
        return pd.Series(np.nan, index=trading_dates, dtype=float)

    raw = pd.to_numeric(stmt.loc[chosen_row], errors="coerce").dropna()
    if raw.empty:
        return pd.Series(np.nan, index=trading_dates, dtype=float)

    # Rebuilt from plain values so the index carries no frequency: pandas 2 cannot group on a
    # regular index that runs newest first ("ndarray is not C-contiguous").
    dt_idx = pd.DatetimeIndex(pd.to_datetime(raw.index).tz_localize(None).to_numpy())
    s_fiscal = pd.Series(raw.to_numpy(dtype=float), index=dt_idx).groupby(level=0).last().sort_index()
    s_fiscal = _shares_on_current_split_basis(s_fiscal, splits)
    if quarterly_sum_k > 1:
        # A trailing sum is only a trailing year when its periods are consecutive quarters. Yahoo's
        # "quarterly" table can miss a quarter, or hold half-years for companies that publish no
        # quarterly accounts (common in the euro area): such sums are dropped, never used.
        periods = pd.Series(s_fiscal.index, index=s_fiscal.index)
        span_days = (periods - periods.shift(quarterly_sum_k - 1)).dt.days
        expected_days = 91.3125 * (quarterly_sum_k - 1)
        summed = s_fiscal.rolling(quarterly_sum_k, min_periods=quarterly_sum_k).sum()
        s_fiscal = summed.where((span_days - expected_days).abs() <= 31.0).dropna()
        if s_fiscal.empty:
            return pd.Series(np.nan, index=trading_dates, dtype=float)

    avail_dates = s_fiscal.index + pd.Timedelta(days=int(filing_lag_days))
    s_avail = pd.Series(s_fiscal.to_numpy(dtype=float), index=avail_dates).groupby(level=0).last().sort_index()
    combined_idx = trading_dates.union(s_avail.index).sort_values()
    return s_avail.reindex(combined_idx).ffill().reindex(trading_dates)


def _fetch_single_ticker_pit_fundamentals(
    ticker: str,
    trading_dates: pd.DatetimeIndex,
    filing_lag_days: int = 60,
    splits: Optional[pd.Series] = None,
    yf_module: Any = None,
    interim_lag_days: Optional[int] = None,
    read_currency: bool = False,
) -> Dict[str, Any]:
    """
    Fetches balance-sheet & income-statement fundamentals from `yfinance` with a +60d filing lag:
    shares, book equity, total assets, earnings and revenue.

    This is the fallback used when SEC EDGAR is not configured. Two limits apply and both are
    reported by the caller: Yahoo serves only the last four fiscal years and five quarters, and
    the figures are as restated today, not as first filed.

    `filing_lag_days` applies to annual statements and `interim_lag_days` (default: the same) to
    quarterly or half-year ones. `read_currency=True` also asks Yahoo for the currency the accounts
    are stated in and returns it under `"currency"` (None when Yahoo does not say).
    """
    shares_rows = ("Ordinary Shares Number", "Share Issued", "Common Stock")
    equity_rows = ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest")
    assets_rows = ("Total Assets",)
    earnings_rows = (
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest",
        "Normalized Income",
    )
    revenue_rows = ("Operating Revenue", "Total Revenue")

    try:
        tk = (yf_module or yf).Ticker(ticker)
        bs_a = tk.balance_sheet
        bs_q = tk.quarterly_balance_sheet
        inc_a = tk.income_stmt
        inc_q = tk.quarterly_income_stmt
    except Exception:
        empty = pd.Series(np.nan, index=trading_dates, dtype=float)
        return {"shares": empty, "book_equity": empty, "total_assets": empty, "earnings": empty, "revenue": empty,
                "currency": None}

    currency = None
    if read_currency:
        try:
            currency = (getattr(tk, "info", None) or {}).get("financialCurrency")
        except Exception:
            currency = None

    lag = {"filing_lag_days": filing_lag_days}
    lag_q = {"filing_lag_days": filing_lag_days if interim_lag_days is None else interim_lag_days}
    sh_a = _extract_pit_statement_series(bs_a, shares_rows, trading_dates, splits=splits, **lag)
    sh_q = _extract_pit_statement_series(bs_q, shares_rows, trading_dates, splits=splits, **lag_q)
    pit_shares = sh_q.combine_first(sh_a)

    be_a = _extract_pit_statement_series(bs_a, equity_rows, trading_dates, **lag)
    be_q = _extract_pit_statement_series(bs_q, equity_rows, trading_dates, **lag_q)
    pit_book = be_q.combine_first(be_a)

    ta_a = _extract_pit_statement_series(bs_a, assets_rows, trading_dates, **lag)
    ta_q = _extract_pit_statement_series(bs_q, assets_rows, trading_dates, **lag_q)
    pit_assets = ta_q.combine_first(ta_a)

    ni_a = _extract_pit_statement_series(inc_a, earnings_rows, trading_dates, **lag)
    ni_q = _extract_pit_statement_series(inc_q, earnings_rows, trading_dates, quarterly_sum_k=4, **lag_q)
    pit_earn = ni_q.combine_first(ni_a)

    rev_a = _extract_pit_statement_series(inc_a, revenue_rows, trading_dates, **lag)
    rev_q = _extract_pit_statement_series(inc_q, revenue_rows, trading_dates, quarterly_sum_k=4, **lag_q)
    pit_rev = rev_q.combine_first(rev_a)

    return {
        "shares": pit_shares,
        "book_equity": pit_book,
        "total_assets": pit_assets,
        "earnings": pit_earn,
        "revenue": pit_rev,
        "currency": currency,
    }


def _edgar_pit_fundamentals(
    equities: Tuple[str, ...],
    trading_dates: pd.DatetimeIndex,
    close_raw: pd.DataFrame,
    splits: pd.DataFrame,
    edgar: EdgarClient,
) -> Dict[str, Dict[str, pd.Series]]:
    """
    SEC EDGAR fundamentals as they stood on each date: every figure becomes known on its filing date
    (plus one business day) and a restatement only takes effect when it is filed.

    Market capitalisation is the traded price times the share count of the latest filing, with the
    share count restated only for splits that happened after its own date.
    """
    fields = ["shares_outstanding", "weighted_shares", "book_equity", "total_assets", "net_income", "revenue"]
    fund = edgar.fundamentals(
        list(equities), trading_dates, fields=fields, period_end_for=("shares_outstanding", "weighted_shares")
    )
    out: Dict[str, Dict[str, pd.Series]] = {}
    if fund.empty:
        return out
    px = close_raw.reindex(trading_dates)[[c for c in close_raw.columns if c in set(equities)]]
    base = px.rename_axis(index="date", columns="ticker").T.stack(future_stack=True).rename("close").to_frame()
    base = base.swaplevel().sort_index().join(fund, how="left")
    events = [
        (day, sym, float(ratio))
        for sym in splits.columns if sym in set(equities)
        for day, ratio in splits[sym][splits[sym] > 0.0].dropna().items()
    ]
    base["mkt_cap"] = market_cap(base, split_events=pd.DataFrame(events, columns=["date", "ticker", "ratio"]))
    for sym in equities:
        if sym not in base.index.get_level_values(1):
            continue
        one = base.xs(sym, level=1).reindex(trading_dates)
        out[sym] = {
            "mkt_cap": one["mkt_cap"],
            "book_equity": one["book_equity"],
            # a client that does not serve the field leaves it unknown
            "total_assets": one["total_assets"] if "total_assets" in one else pd.Series(np.nan, index=trading_dates),
            "earnings": one["net_income"],
            "revenue": one["revenue"],
        }
    return out


# ---------------------------------------------------------------------------
# Stage 1: Live `yfinance` Data Sourcing & Point-in-Time Panel Construction
# ---------------------------------------------------------------------------


def _retry_failed_downloads(
    raw: pd.DataFrame, symbols: List[str], start: str, end: str, yf_module: Any = None
) -> List[str]:
    """
    `yf.download` reports a symbol that failed (a rate limit, or its cache database locked by another
    download thread) only in the log and returns all-NaN columns for it. This retries such symbols one
    at a time, fills `raw` in place, and returns the symbols that still have no prices.
    """

    def _without_prices() -> List[str]:
        close = raw["Close"]
        return [s for s in symbols if s not in close.columns or not close[s].notna().any()]

    for sym in _without_prices():
        try:
            one = (yf_module or yf).download(
                sym, start=start, end=end, auto_adjust=False, actions=True, progress=False, threads=False
            )
        except Exception:
            continue
        if one is None or one.empty:
            continue
        one.index = pd.to_datetime(one.index).tz_localize(None)
        nested = isinstance(one.columns, pd.MultiIndex)
        for field in raw.columns.get_level_values(0).unique():
            key = (field, sym) if nested else field
            if key in one.columns:
                raw[(field, sym)] = one[key].reindex(raw.index)
    return _without_prices()


#: Raised whenever Stage 1 adds a column, so that a panel cached without it is downloaded again.
#: 2: cash dividends and total assets, which the factor risk model's styles are built from.
PANEL_COLUMNS_VERSION = 2


def _cache_is_current(meta_path: Path, request: Dict[str, Any], today: pd.Timestamp) -> bool:
    """
    A cached download is reused when it answers the same request and cannot have gone stale: either
    its window ended before the day it was made (those bars are final), or it was made today.
    """
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        return False
    if any(meta.get(key) != value for key, value in request.items()):
        return False
    created = pd.Timestamp(meta.get("created", "1900-01-01")).normalize()
    return pd.Timestamp(request["end"]) <= created or created == today


def _trading_calendar(
    market: EquityMarket, stock_close: pd.DataFrame, benchmark_px: pd.Series
) -> Tuple[pd.DatetimeIndex, Dict[str, Any]]:
    """
    The trading days of the panel, and a few counts about them for the report.

    With `market.calendar_min_share` unset the days are those on which the benchmark fund has a price
    (one exchange, one calendar). With a share set, a day counts when at least that share of the listed
    stocks traded: a market spread over several exchanges has days on which one of them is closed, and
    days (24 and 31 December) on which most of them are. A stock is taken as listed from its first bar
    to its last, and to the end of the data when its last bar is less than a week old.
    """
    benchmark_days = benchmark_px.dropna().index
    if market.calendar_min_share is None:
        return benchmark_days, {"rule": "benchmark", "n_days": int(len(benchmark_days))}
    priced = stock_close.loc[:, stock_close.notna().any()]
    priced = priced.loc[priced.notna().any(axis=1)]
    if priced.empty:
        return benchmark_days, {"rule": "benchmark", "n_days": int(len(benchmark_days))}
    first = priced.apply(lambda col: col.first_valid_index())
    last = priced.apply(lambda col: col.last_valid_index())
    data_end = priced.index.max()
    last = last.where(last < data_end - pd.Timedelta(days=7), data_end)
    days = priced.index.to_numpy()[:, None]
    listed = (days >= first.to_numpy()[None, :]) & (days <= last.to_numpy()[None, :])
    traded = priced.notna().to_numpy() & listed
    n_listed, n_traded = listed.sum(axis=1), traded.sum(axis=1)
    keep = (n_listed > 0) & (n_traded >= float(market.calendar_min_share) * n_listed)
    dates = priced.index[keep]
    thin = priced.index[(n_traded > 0) & ~keep]
    no_benchmark = dates.difference(benchmark_days)
    return dates, {
        "rule": f"at least {market.calendar_min_share:.0%} of the stocks traded",
        "n_days": int(len(dates)),
        "missing_bars": int((listed & ~traded)[keep].sum()),
        "thin_days_dropped": int(len(thin)),
        "last_thin_days": [d.strftime("%Y-%m-%d") for d in thin[-3:]],
        "benchmark_days_filled": int(len(no_benchmark)),
        "last_benchmark_days_filled": [d.strftime("%Y-%m-%d") for d in no_benchmark[-3:]],
    }


def _risk_free_annual_rate(
    market: EquityMarket,
    close_all: pd.DataFrame,
    adj_close_all: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    simulated: bool,
    ecb: Optional[EcbClient] = None,
) -> Tuple[pd.Series, str]:
    """
    The market's risk-free rate as an annual decimal on every trading day, and where it came from.

    US: the 13-week Treasury bill yield from Yahoo (`^IRX`, quoted in percent). Eurozone: the euro
    short-term rate from the ECB Data Portal, each day showing the latest rate published by then. If
    the ECB cannot be reached the rate is read off the return of a fund that accrues the overnight rate,
    and if that fails too a flat rate is assumed; both cases warn. The rate is clipped at
    `market.risk_free_floor` only when the market sets one: euro rates were negative from 2014 to 2022.
    """
    ticker, default = market.risk_free_ticker, float(market.risk_free_default)
    rate: Optional[pd.Series] = None
    source = ""
    if market.risk_free == "yahoo" or simulated:
        if ticker in close_all.columns and close_all[ticker].notna().any():
            rate = close_all[ticker].reindex(trading_dates).ffill().fillna(0.0) / 100.0
            source = market.risk_free_label + (" (simulated)" if simulated else "")
        else:
            warnings.warn(f"No {ticker} data: the risk-free rate is set to a flat {default:.0%} a year.", RuntimeWarning, stacklevel=3)
    else:
        try:
            client = ecb or EcbClient()
            published = client.risk_free_rate(start=trading_dates[0], calendar=trading_dates, annual=True)
            if published.notna().any():
                rate = published.ffill().fillna(default)
                source = market.risk_free_label
            else:
                raise RuntimeError("the ECB Data Portal returned no observation for the window")
        except Exception as exc:  # a daily job must not die because one host is down
            fund = market.risk_free_fallback_fund
            if fund and fund in adj_close_all.columns and adj_close_all[fund].notna().sum() > 63:
                accrual = adj_close_all[fund].reindex(trading_dates).ffill().pct_change().rolling(63, min_periods=1).mean()
                rate = ((1.0 + accrual) ** 252.0 - 1.0).ffill().fillna(default)
                source = f"return of {fund} over the last three months (the ECB could not be reached)"
                warnings.warn(
                    f"The {market.risk_free_label} could not be read ({exc}). The risk-free rate is taken from the "
                    f"return of {fund} over the last three months instead.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            else:
                warnings.warn(
                    f"The {market.risk_free_label} could not be read ({exc}) and {fund or 'a fallback fund'} has no "
                    f"prices: the risk-free rate is set to a flat {default:.0%} a year.",
                    RuntimeWarning,
                    stacklevel=3,
                )
    if rate is None:
        rate = pd.Series(default, index=trading_dates, dtype=float)
        source = f"flat {default:.0%} a year (no data)"
    if market.risk_free_floor is not None:
        rate = rate.clip(lower=float(market.risk_free_floor))
    rate = rate.astype(float)
    rate.name = "rf_annual"
    return rate, source


def fetch_yfinance_equities_and_macro_factors(
    equities: Optional[Tuple[str, ...]] = None,
    start: str = "2022-06-01",
    end: Optional[str] = None,
    filing_lag_days: Optional[int] = None,
    cache_dir: Optional[str] = None,
    fundamentals: str = "auto",
    edgar: Optional[EdgarClient] = None,
    yf_module: Any = None,
    as_of: Optional[str] = None,
    refresh: bool = False,
    on_bias: str = "warn",
    market: Union[str, EquityMarket, None] = None,
    ecb: Optional[EcbClient] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Downloads equity OHLCV + cash dividends, the traded style/macro funds of the market, its risk-free
    rate and point-in-time fundamentals. The default market is the US: multi-sector large caps, style
    ETFs against SPY and the 13-week Treasury bill (`^IRX`).

    Parameters
    ----------
    equities : tuple of str, optional
        Tickers. Default: the market's own list (20 US large caps, or the 50 EURO STOXX 50 members).
    end : str, optional
        Exclusive end date. `None` (default) runs up to and including today, so the script can be
        run every day without editing a date.
    filing_lag_days : int, optional
        Days after a fiscal period ends before Yahoo's statements are taken as public. Default: the
        market's own lags (60 days in the US; 120 days for annual and 90 for interim accounts in the
        euro area, where the law gives companies four and three months).
    cache_dir : str, optional
        Directory for the downloaded panel. A cached download is reused only if it answers the same
        request and was made today (or its window was already closed when it was made), so a run on
        the next day downloads fresh prices. `refresh=True` forces a new download.
    fundamentals : {"auto", "edgar", "yfinance"}
        `"edgar"` uses SEC EDGAR filings keyed on their filing date (point-in-time, full history).
        `"yfinance"` uses Yahoo's statements with a filing lag: only the last four years, and as
        restated today. `"auto"` uses EDGAR when `edgar` is passed or the `SEC_USER_AGENT`
        environment variable is set, and Yahoo otherwise. A market whose companies do not file with
        the SEC always uses Yahoo, and `"edgar"` is refused for it.
    yf_module : object, optional
        A stand-in for the `yfinance` module, e.g. `SyntheticYahoo()` for an offline run on simulated
        data.
    as_of : str, optional
        The date to treat as "today" (default: the current date). Used for the default `end` and for
        deciding whether a cache is still current.
    on_bias : {"warn", "raise", "ignore"}
        What to do about survivorship bias in the universe. A fixed ticker list is always survivor-only.
    market : str or EquityMarket, optional
        `"us"` (default), `"eurozone"`, or a definition of your own. It names the benchmark fund, the
        funds behind each style factor, the risk-free rate, the reporting lags and the currencies.
    ecb : EcbClient, optional
        Reader for the euro short-term rate, for markets whose risk-free rate comes from the ECB.

    Returns
    -------
    panel, factor_bench, spy_ret, rf_annual
        `spy_ret` is the daily return of the market's benchmark fund (SPY in the US).
        `panel.attrs` records the market, the data source, the fundamentals source, the risk-free
        source, the trading calendar and the survivorship audit.
        No fundamental figure is ever made up: where shares, book equity, total assets, earnings or
        revenue are unknown on a date they are NaN, and the factors built on them are NaN too.
    """
    if fundamentals not in ("auto", "edgar", "yfinance"):
        raise ValueError("fundamentals must be 'auto', 'edgar' or 'yfinance'.")
    mkt = get_market(market)
    equities = tuple(mkt.tickers if equities is None else equities)
    source = yf_module or yf
    simulated = isinstance(source, SyntheticYahoo)
    if fundamentals == "auto":
        use_edgar = mkt.edgar and (edgar is not None or (not simulated and bool(os.environ.get(SEC_USER_AGENT_ENV, "").strip())))
    else:
        use_edgar = fundamentals == "edgar"
    if use_edgar and not mkt.edgar:
        raise ValueError(
            f"fundamentals='edgar' needs companies that file with the US SEC; {mkt.name} do not. Use 'yfinance'."
        )
    if use_edgar and simulated and edgar is None:
        raise ValueError("fundamentals='edgar' needs real companies; the simulated market has no SEC filings.")
    fundamentals_source = "edgar" if use_edgar else "yfinance"
    annual_lag = int(mkt.annual_filing_lag_days if filing_lag_days is None else filing_lag_days)
    interim_lag = int(mkt.interim_filing_lag_days if filing_lag_days is None else filing_lag_days)
    today = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    end = _exclusive_end(end, as_of=as_of)
    request = {
        "equities": list(equities), "start": pd.Timestamp(start).strftime("%Y-%m-%d"), "end": end,
        "filing_lag_days": annual_lag, "fundamentals": fundamentals_source,
        "source": f"simulated(seed={source.seed})" if simulated else "yahoo",
        "panel_columns": PANEL_COLUMNS_VERSION,
    }
    if mkt.key != "us":
        request.update({"market": mkt.key, "interim_filing_lag_days": interim_lag, "funds": list(mkt.funds)})

    listed_default = bool(mkt.members_as_of) and set(equities) == set(mkt.tickers)
    universe_name = f"{mkt.benchmark_label} members on {mkt.members_as_of} (fixed list)" if listed_default else "fixed ticker list"

    def _finish(panel: pd.DataFrame, notes: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        panel.attrs["data_source"] = request["source"]
        panel.attrs["simulated"] = simulated
        panel.attrs["fundamentals_source"] = fundamentals_source
        panel.attrs["market"] = mkt.key
        panel.attrs["universe"] = universe_name
        for key, value in (notes or {}).items():
            panel.attrs[key] = value
        universe = PointInTimeUniverse.static(list(equities), name=universe_name)
        panel.attrs["survivorship"] = audit_survivorship(panel, universe=universe, price_col="close", on_bias=on_bias)
        return panel

    prefix = "yf" if mkt.key == "us" else f"yf_{mkt.key}"
    cache_panel_p = Path(cache_dir) / f"{prefix}_equity_panel.csv.gz" if cache_dir else None
    cache_fac_p = Path(cache_dir) / f"{prefix}_style_factors.csv.gz" if cache_dir else None
    cache_meta_p = Path(cache_dir) / f"{prefix}_cache_meta.json" if cache_dir else None
    if (
        cache_panel_p and cache_fac_p and cache_meta_p and not refresh
        and cache_panel_p.exists() and cache_fac_p.exists() and _cache_is_current(cache_meta_p, request, today)
    ):
        panel = pd.read_csv(cache_panel_p, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
        macro_df = pd.read_csv(cache_fac_p, index_col=0, parse_dates=True).sort_index()
        spy_ret = macro_df["SPY_RET"].rename(mkt.benchmark)
        rf_annual = macro_df["RF_ANNUAL"].rename("rf_annual")
        factor_bench = macro_df.drop(columns=["SPY_RET", "RF_ANNUAL"])
        try:
            cached_notes = json.loads(cache_meta_p.read_text()).get("notes", {})
        except (OSError, ValueError):
            cached_notes = {}
        return _finish(panel, cached_notes), factor_bench, spy_ret, rf_annual

    funds = list(mkt.style_funds)
    extras: List[str] = []
    if mkt.risk_free == "yahoo" or simulated:
        extras.append(mkt.risk_free_ticker)
    if mkt.risk_free_fallback_fund:
        extras.append(mkt.risk_free_fallback_fund)
    extras.extend(mkt.fx_tickers.values())
    all_symbols = list(dict.fromkeys([*equities, *funds, *extras]))
    raw = source.download(
        all_symbols,
        start=start,
        end=end,
        auto_adjust=False,
        actions=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned an empty DataFrame; check network access to Yahoo Finance.")

    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw.sort_index()

    no_data = _retry_failed_downloads(raw, all_symbols, start, end, yf_module=source)
    missing_etfs = [s for s in no_data if s in funds]
    if missing_etfs:
        # Without this check the style factors built from these ETFs would be silently all-NaN
        raise RuntimeError(f"yfinance returned no data for {missing_etfs}; the style-factor benchmarks need them.")
    missing_equities = [s for s in no_data if s in equities]
    if missing_equities:
        warnings.warn(
            f"No prices for {missing_equities}: they are left out of the panel. A ticker Yahoo no longer "
            f"serves is usually a delisted company, so leaving it out biases the results upwards.",
            RuntimeWarning,
            stacklevel=2,
        )

    fields = raw.columns.get_level_values(0)
    close_all = raw["Close"]
    adj_close_all = raw["Adj Close"] if "Adj Close" in fields else close_all
    open_all = raw["Open"]
    high_all = raw["High"]
    low_all = raw["Low"]
    vol_all = raw["Volume"]
    div_all = raw["Dividends"] if "Dividends" in fields else pd.DataFrame(0.0, index=raw.index, columns=close_all.columns)
    split_all = (
        raw["Stock Splits"] if "Stock Splits" in fields else pd.DataFrame(0.0, index=raw.index, columns=close_all.columns)
    )

    # Trading calendar: the benchmark fund's days (NYSE, from SPY, in the US), or the days on which
    # most stocks traded when the market spans several exchanges
    bench = mkt.benchmark
    if bench not in adj_close_all.columns or adj_close_all[bench].dropna().empty:
        raise RuntimeError(f"{bench} benchmark series missing from yfinance download.")
    held = [sym for sym in equities if sym in close_all.columns]
    trading_dates, calendar_notes = _trading_calendar(mkt, close_all[held], adj_close_all[bench])
    if len(trading_dates) == 0:
        raise RuntimeError("No trading day in the download: no stock has a price.")
    if calendar_notes.get("benchmark_days_filled"):
        warnings.warn(
            f"{bench} has no price on {calendar_notes['benchmark_days_filled']} trading day(s) "
            f"(latest: {', '.join(calendar_notes['last_benchmark_days_filled'])}). Its return is zero on those days "
            f"and the next bar carries the move.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Causal risk-free rate. US: 13-week Treasury bill (^IRX quoted in annualized percent, e.g. 4.85 -> 0.0485)
    rf_annual, rf_source = _risk_free_annual_rate(mkt, close_all, adj_close_all, trading_dates, simulated, ecb=ecb)
    rf_daily = ((1.0 + rf_annual) ** (1.0 / 252.0)) - 1.0

    # Traded Equity Style & Macro Factor Returns (excess / zero-cost long-short ETF spreads)
    etf_px = adj_close_all[funds].reindex(trading_dates).ffill()
    etf_ret = etf_px.pct_change()
    spy_ret = etf_ret[bench].rename(bench)

    factor_bench = pd.DataFrame(
        {
            name: etf_ret[long_leg] - (etf_ret[short_leg] if short_leg else rf_daily)
            for name, (long_leg, short_leg) in mkt.style_legs.items()
        },
        index=trading_dates,
    ).dropna(how="all")

    # Point-in-time fundamentals: SEC EDGAR when configured, Yahoo statements (with a filing lag) otherwise
    if use_edgar:
        pit_map = _edgar_pit_fundamentals(tuple(held), trading_dates, close_all, split_all, edgar or EdgarClient())
    else:
        # The currency of the accounts is asked of Yahoo for tickers not explicitly pinned in reporting_currency
        ask_currency = {sym: bool(mkt.fx_tickers) and not simulated and sym not in mkt.reporting_currency for sym in held}

        def _fetch_pit_one(sym_k: str) -> Dict[str, Any]:
            return _fetch_single_ticker_pit_fundamentals(
                sym_k,
                trading_dates,
                annual_lag,
                split_all[sym_k] if sym_k in split_all.columns else None,
                source,
                interim_lag,
                ask_currency[sym_k],
            )

        if simulated or len(held) <= 1:
            pit_map = {sym: _fetch_pit_one(sym) for sym in held}
        else:
            import time

            pit_map = {held[0]: _fetch_pit_one(held[0])}
            with ThreadPoolExecutor(max_workers=3) as pool:
                pit_futures = {sym: pool.submit(_fetch_pit_one, sym) for sym in held[1:]}
                for sym, fut in pit_futures.items():
                    pit_map[sym] = fut.result()
            for attempt in range(2):
                incomplete = [
                    sym
                    for sym in held
                    if not pit_map[sym]["book_equity"].notna().any()
                    or not pit_map[sym]["shares"].notna().any()
                    or not pit_map[sym]["earnings"].notna().any()
                ]
                if not incomplete:
                    break
                for sym in incomplete:
                    time.sleep(0.35 * (attempt + 1))
                    retried = _fetch_pit_one(sym)
                    for fld_k in ("shares", "book_equity", "total_assets", "earnings", "revenue"):
                        if not pit_map[sym][fld_k].notna().any() and retried[fld_k].notna().any():
                            pit_map[sym][fld_k] = retried[fld_k]
                    if pit_map[sym].get("currency") is None and retried.get("currency") is not None:
                        pit_map[sym]["currency"] = retried.get("currency")

    # Accounts stated in another currency than the share price are converted at the day's exchange rate
    converted: Dict[str, str] = {}
    not_converted: List[str] = []
    if not use_edgar and mkt.fx_tickers:
        for sym in held:
            info = pit_map.get(sym, {})
            currency = str(info.get("currency") or mkt.reporting_currency_of(sym)).upper()
            if currency == mkt.currency:
                continue
            fx_ticker = mkt.fx_tickers.get(currency)
            if fx_ticker and fx_ticker in close_all.columns and close_all[fx_ticker].notna().any():
                per_unit = close_all[fx_ticker].reindex(trading_dates).ffill()   # units of `currency` per one unit of the market's
                for key in ("book_equity", "total_assets", "earnings", "revenue"):
                    if key in info:
                        info[key] = info[key] / per_unit.where(per_unit > 0.0)
                converted[sym] = currency
            else:
                for key in ("book_equity", "total_assets", "earnings", "revenue"):
                    if key in info:
                        info[key] = info[key] * np.nan
                not_converted.append(f"{sym} ({currency})")
    if not_converted:
        warnings.warn(
            f"No exchange rate into {mkt.currency} for the accounts of {not_converted}: their book equity, total "
            f"assets, earnings and revenue are NaN (nothing is substituted).",
            RuntimeWarning,
            stacklevel=2,
        )

    rows: List[pd.DataFrame] = []
    no_fundamentals: List[str] = []
    nan_series = pd.Series(np.nan, index=trading_dates, dtype=float)
    for sym in held:
        c_raw = close_all[sym].reindex(trading_dates)
        c_adj = adj_close_all[sym].reindex(trading_dates)
        if c_adj.dropna().shape[0] < 180:
            continue

        # Total-return adjustment multiplier preserves exact intraday High/Low/Open/Close bar ratios
        adj_mult = (c_adj / c_raw.where(c_raw > 0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        o_adj = open_all[sym].reindex(trading_dates) * adj_mult
        h_adj = high_all[sym].reindex(trading_dates) * adj_mult
        l_adj = low_all[sym].reindex(trading_dates) * adj_mult
        v_s = vol_all[sym].reindex(trading_dates).astype(float)
        div_s = div_all[sym].reindex(trading_dates).fillna(0.0).astype(float)

        # Causal trailing 252-trading-day realized cash dividend yield & net carry vs the risk-free rate
        div_ttm = div_s.rolling(252, min_periods=63).sum()
        div_yield_ttm = (div_ttm / c_raw.where(c_raw > 0.0, np.nan)).clip(lower=0.0, upper=0.25).fillna(0.0)
        div_yield_daily = (div_s / c_raw.shift(1).where(c_raw.shift(1) > 0.0, np.nan)).fillna(0.0)

        # Point-in-time market capitalisation & fundamentals. Strictly causal, never back-filled, and
        # never replaced by a guess: a figure that was not known on a date stays NaN.
        pit_info = pit_map.get(sym, {})
        if "mkt_cap" in pit_info:
            mkt_cap = pit_info["mkt_cap"]
        else:
            pit_shares = pit_info.get("shares", nan_series)
            mkt_cap = (c_raw * pit_shares).where(pit_shares > 0.0)
        pit_book = pit_info.get("book_equity", nan_series)
        pit_book = pit_book.where(pit_book > 0.0)
        pit_earn = pit_info.get("earnings", nan_series)
        pit_rev = pit_info.get("revenue", nan_series)
        pit_rev = pit_rev.where(pit_rev > 0.0)
        pit_assets = pit_info.get("total_assets", nan_series)
        pit_assets = pit_assets.where(pit_assets > 0.0)
        if not mkt_cap.notna().any():
            no_fundamentals.append(sym)

        df_sym = pd.DataFrame(
            {
                "date": trading_dates,
                "ticker": sym,
                "open": o_adj.to_numpy(dtype=float),
                "high": h_adj.to_numpy(dtype=float),
                "low": l_adj.to_numpy(dtype=float),
                "close": c_adj.to_numpy(dtype=float),
                "raw_close": c_raw.to_numpy(dtype=float),
                "volume": v_s.to_numpy(dtype=float),
                "dividends": div_s.to_numpy(dtype=float),      # cash per share on its ex-date, on the split basis of raw_close
                "dividend_yield_bar": div_yield_daily.to_numpy(dtype=float),
                "div_yield_ttm": div_yield_ttm.to_numpy(dtype=float),
                "rf_daily": rf_daily.to_numpy(dtype=float),
                "short_borrow_rate": np.full(len(trading_dates), mkt.short_borrow_rate / 252.0, dtype=float),  # 40 bps/yr institutional borrow
                "mkt_ret": spy_ret.to_numpy(dtype=float),
                "mkt_cap": np.asarray(mkt_cap, dtype=float),
                "pit_book_equity": np.asarray(pit_book, dtype=float),
                "pit_earnings": np.asarray(pit_earn, dtype=float),
                "pit_revenue": np.asarray(pit_rev, dtype=float),
                "pit_total_assets": np.asarray(pit_assets, dtype=float),
            }
        )
        rows.append(df_sym)

    if not rows:
        raise RuntimeError("No equity in the request has at least 180 days of prices.")
    panel = pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    panel = panel.dropna(subset=["open", "high", "low", "close"])
    if no_fundamentals:
        warnings.warn(
            f"No share count from {fundamentals_source} for {no_fundamentals}: their market cap, value and size "
            f"factors are NaN (nothing is substituted).",
            RuntimeWarning,
            stacklevel=2,
        )

    # Today's sector and country of each stock, one label per row, for grouped factors and risk models
    labels = mkt.classification(panel.index.get_level_values(1).unique())
    panel["sector"] = panel.index.get_level_values(1).map(labels["sector"])
    panel["country"] = panel.index.get_level_values(1).map(labels["country"])

    # Small, plain notes for the console and the report (pandas copies attrs on every operation)
    notes: Dict[str, Any] = {"risk_free_source": rf_source, "calendar": calendar_notes}
    if converted:
        notes["accounts_converted"] = converted
    moves = panel["close"].groupby(level=1).pct_change()
    large = moves[moves.abs() > 0.40]
    if len(large):
        notes["large_moves"] = [f"{sym} {day:%Y-%m-%d} {value:+.0%}" for (day, sym), value in large.tail(8).items()]

    if cache_panel_p and cache_fac_p and cache_meta_p:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        panel.reset_index().to_csv(cache_panel_p, index=False, compression="gzip")
        to_save = factor_bench.copy()
        to_save["SPY_RET"] = spy_ret
        to_save["RF_ANNUAL"] = rf_annual
        to_save.to_csv(cache_fac_p, compression="gzip")
        cache_meta_p.write_text(json.dumps({**request, "created": today.strftime("%Y-%m-%d"), "notes": notes}, indent=2))

    return _finish(panel, notes), factor_bench, spy_ret, rf_annual


# ---------------------------------------------------------------------------
# Stage 2: Universe Filtering, Core Pipelines, Rolling R2PCA & Feature Transforms
# ---------------------------------------------------------------------------


def run_core_and_feature_engineering_stage(
    panel: pd.DataFrame, market: Union[str, EquityMarket, None] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Applies universe liquidity filter, market return/weight transforms, Pipeline features, and Rolling R2PCA."""
    mkt = get_market(market)
    feat_pipe = Pipeline(
        [
            ("simple_ret", PctChange(input_col="close", output_col="ret", lags=1)),
            ("log_ret", LogReturn(input_col="close", output_col="log_ret", lags=1)),
            ("cum_ret", CumulativeReturn(input_col="close", output_col="cum_ret", base_index=0)),
            (
                "total_ret_excess",
                TotalReturn(
                    ret_col="ret",
                    financing_col="rf_daily",
                    output_col="excess_total_ret",
                ),
            ),
            ("vwap_20", VWAP(volume_col="volume", window_size=20, output_col="vwap_20")),
            ("dollar_vol_21", NotionalValue(price_col="raw_close", volume_col="volume", output_col="adv_21", window_size=21)),
            (
                "gauss_smooth",
                WindowSmoother(
                    input_col="close",
                    output_col="close_gauss_10",
                    window_type="rolling",
                    window_size=10,
                    window_fcn="gaussian",
                    std=1.5,
                ),
            ),
            ("disp_21", Dispersion(input_col="ret", output_col="disp_std_21", method="std", window_type="rolling", window_size=21)),
            ("mad_21", MedianAbsoluteDeviation(input_col="ret", output_col="mad_21", window_type="rolling", window_size=21)),
            ("pit_roe", Ratios(numerator_col="pit_earnings", denominator_col="pit_book_equity", output_col="pit_roe")),
            ("rolling_beta", Betas(target_col="ret", feature_col="mkt_ret", output_col="beta_63", window_type="rolling", window_size=63)),
            ("rolling_resid", Residuals(target_col="ret", feature_col="mkt_ret", output_col="resid_63", window_type="rolling", window_size=63)),
            (
                "idio_ret_63",
                IdiosyncraticReturns(
                    return_col="ret", factor_cols=["mkt_ret"], output_col="idio_ret_63", window_type="rolling", window_size=63
                ),
            ),
            ("cs_rank_adv", Rank(input_col="adv_21", output_col="adv_rank_cs", axis="cs", percentile=True)),
            ("cs_quant_adv", Quantize(input_col="adv_21", output_col="adv_quintile", bins=5, axis="cs")),
            ("ts_zscore_ret", ZScore(input_col="ret", output_col="ret_z_ts", axis="ts", window_type="rolling", window_size=63)),
            ("cs_robz_roe", RobustZScore(input_col="pit_roe", output_col="roe_robz_cs", axis="cs")),
            ("cs_minmax_adv", MinMaxScaler(input_col="adv_rank_cs", output_col="adv_scaled_cs", axis="cs")),
        ]
    )
    assert isinstance(feat_pipe, BaseTransform)
    df = feat_pipe.fit_transform(panel)

    # Universe filtering & causal lagged market-cap weights + equal-weighted universe market return
    n_univ = int(df.index.get_level_values(1).nunique())
    # Keep the most liquid nine in ten (18 of the 20 US names), and always drop at least one
    n_liq = max(1, min(int(round(0.9 * n_univ)), n_univ - 1)) if n_univ > 2 else n_univ
    df = LiquidityFilter(
        price_col="raw_close", volume_col="volume", filter_col="ret", window_size=21, rank=True, n_assets=n_liq, lags=1
    ).fit_transform(df)
    df["ret_liq_screened"] = df["ret"]
    has_screen = df["ret_liq_screened"].notna().groupby(level=0).transform("any")
    df["tradable"] = np.where(has_screen, df["ret_liq_screened"].notna(), df["close"].notna())
    df["ret"] = df["close"].groupby(level=1).pct_change()
    df = EqualWeightedMarketReturn(return_col="ret", output_col="ew_universe_mkt").fit_transform(df)
    df = Weights(metric_col="mkt_cap", output_col="mcap_weight_lag1", lags=1).fit_transform(df)

    # Stateful RollingTransform(CoreR2PCA) & ExpandingTransform train -> OOS bit-identical verification
    ret_wide = df["ret"].unstack("ticker").dropna(how="any")
    ret_wide_sub = ret_wide.iloc[-252:]
    split_pt = int(len(ret_wide_sub) * 0.80)
    rt_full = RollingTransform(CoreR2PCA(n_components=3), window_size=126, show_progress=False).fit_transform(ret_wide_sub)
    rt_oos_model = RollingTransform(CoreR2PCA(n_components=3), window_size=126, show_progress=False)
    _ = rt_oos_model.fit_transform(ret_wide_sub.iloc[:split_pt])
    rt_oos_pcs = rt_oos_model.transform(ret_wide_sub.iloc[split_pt:])
    r2pca_oos_max_diff = float((rt_oos_pcs - rt_full.loc[rt_oos_pcs.index]).abs().to_numpy().max())

    lead_sym = mkt.lead_ticker if mkt.lead_ticker in ret_wide_sub.columns else str(ret_wide_sub.columns[0])
    exp_z = ExpandingTransform(
        ZScore(input_col=lead_sym, output_col=f"{lead_sym}_exp_z", axis="ts", window_type="fixed"),
        min_obs=63,
        show_progress=False,
    ).fit_transform(ret_wide_sub[[lead_sym]])

    diagnostics = {
        "n_pipeline_cols": df.shape[1],
        "r2pca_rolling_pcs": rt_full,
        "r2pca_oos_max_diff": r2pca_oos_max_diff,
        "expanding_sample_len": len(exp_z),
    }
    return df, diagnostics


# ---------------------------------------------------------------------------
# Stage 3: Full Alpha Factor Library (All 9 Non-Crypto Factor Categories)
# ---------------------------------------------------------------------------


#: Names of the 40 factors computed by Stage 3, in order. The daily signal report tests every one of them.
FACTOR_ALIASES: Tuple[str, ...] = (
    "mom_126_21",
    "trend_ewma_42",
    "trend_tewma_30",
    "trend_intensity_42",
    "trend_breakout_63",
    "trend_adx_14",
    "trend_rsi_14",
    "alpha_mom_63",
    "trend_snr_42",
    "trend_slope_63",
    "overnight_intraday_63",
    "fip_mom_126_21",
    "high_52w_252",
    "rev_lindev_21",
    "rev_idiodev_21",
    "rev_rsidet_21",
    "val_bm_pit",
    "val_ep_pit",
    "val_rev_resid",
    "carry_div_yield",
    "yz_vol_21",
    "gk_vol_21",
    "park_vol_21",
    "rs_vol_21",
    "atr_14",
    "ivol_63",
    "lowrisk_beta_63",
    "downside_beta_63",
    "maxdd_63",
    "edge_spread_21",
    "hl_spread_21",
    "amihud_21",
    "ps_liquidity_63",
    "roll_spread_21",
    "skew_63",
    "iskew_63",
    "maxmin_21",
    "salience_21",
    "coskewness_63",
    "size_smb_score",
)


def _compute_factor_col(work: pd.DataFrame, factor_obj: Any, alias: str) -> pd.DataFrame:
    """Computes `factor_obj` on `work` and assigns the newly generated factor series to `work[alias]`."""
    prev_cols = set(work.columns)
    out = factor_obj.compute(work)
    if alias not in out.columns:
        added = [c for c in out.columns if c not in prev_cols]
        src_col = added[-1] if added else getattr(factor_obj, "output_col", out.columns[-1])
        out[alias] = out[src_col]
    return out


def _weighted_z_blend(work: pd.DataFrame, parts: List[Tuple[str, float]]) -> pd.Series:
    """Cross-sectional z-score blend weighted only over the descriptors each (date, ticker) actually has."""
    num = pd.Series(0.0, index=work.index, dtype=float)
    den = pd.Series(0.0, index=work.index, dtype=float)
    for col, weight in parts:
        z = _cs_zscore(work[col])
        ok = z.notna()
        num = num + np.where(ok, float(weight) * z.fillna(0.0), 0.0)
        den = den + np.where(ok, abs(float(weight)), 0.0)
    raw = (num / den.where(den > 0.0)).where(den > 0.0)
    return _cs_zscore(raw)


def run_alpha_factor_library_stage(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Computes 40 institutional equity factors across all 9 non-crypto FactorLab factor families and orthogonalizes sleeves."""
    work = df.copy()

    # 1. Trend Family (13 factors incl. Overnight/Intraday Tug-of-War, Frog-in-the-Pan & 52-Week High Anchoring)
    work = _compute_factor_col(work, PriceMomentum(input_col="close", window_size=126, skip_lags=21), "mom_126_21")
    work = _compute_factor_col(work, EWMA(input_col="close", window_size=42), "trend_ewma_42")
    work = _compute_factor_col(work, TripleEWMADifference(input_col="close", window_size=30), "trend_tewma_30")
    work = _compute_factor_col(work, Intensity(window_size=42), "trend_intensity_42")
    work = _compute_factor_col(work, Breakout(input_col="close", window_size=63), "trend_breakout_63")
    work = _compute_factor_col(work, ADX(window_size=14), "trend_adx_14")
    work = _compute_factor_col(work, RSI(input_col="close", window_size=14), "trend_rsi_14")
    work = _compute_factor_col(
        work, AlphaMomentum(return_col="ret", factor_cols="mkt_ret", window_type="rolling", window_size=63), "alpha_mom_63"
    )
    work = _compute_factor_col(work, SNR(input_col="close", window_size=42), "trend_snr_42")
    work = _compute_factor_col(work, TimeTrend(target_col="close", window_size=63), "trend_slope_63")
    work = _compute_factor_col(
        work, OvernightMomentum(open_col="open", close_col="close", component="intraday", window_size=63), "overnight_intraday_63"
    )
    work = _compute_factor_col(
        work, InformationDiscreteness(input_col="close", window_size=126, skip_lags=21, mode="fip_momentum"), "fip_mom_126_21"
    )
    work = _compute_factor_col(work, High52Week(high_col="high", close_col="close", window_size=252), "high_52w_252")

    # 2. Reversal Family (3 factors)
    work = _compute_factor_col(work, LinearDeviation(input_col="close", window_type="rolling", window_size=21), "rev_lindev_21")
    work = _compute_factor_col(
        work, IdiosyncraticDeviation(return_col="ret", factor_col="mkt_ret", window_size=21), "rev_idiodev_21"
    )
    work = _compute_factor_col(work, RSIDetrended(short_window=5, long_window=21), "rev_rsidet_21")

    # 3. Value Family (3 factors: filing-lagged Book-to-Market, Earnings-to-Price & Cross-Sectional Log Fair-Value Residual)
    work = _compute_factor_col(work, ValueRatio(fundamental_col="pit_book_equity", price_col="mkt_cap"), "val_bm_pit")
    work["pit_pos_earnings"] = work["pit_earnings"].where(work["pit_earnings"] > 0.0, np.nan)
    work = _compute_factor_col(work, ValueRatio(fundamental_col="pit_pos_earnings", price_col="mkt_cap"), "val_ep_pit")
    work = _compute_factor_col(
        work, ValueResidual(fundamental_col="pit_revenue", price_col="mkt_cap", axis="cs", log_space=True), "val_rev_resid"
    )

    # 4. Carry / Cash-Yield Family (1 factor: Trailing 12M Realized Cash Dividend Yield)
    work = _compute_factor_col(work, Yield(rate_col="div_yield_ttm", sign_flip=False, annualize=False), "carry_div_yield")

    # 5. Volatility Family (6 factors)
    work = _compute_factor_col(work, YangZhang(window_size=21, annualize=False, output_col="yz_vol_21"), "yz_vol_21")
    work = _compute_factor_col(work, GarmanKlass(window_size=21, output_col="gk_vol_21"), "gk_vol_21")
    work = _compute_factor_col(work, Parkinson(window_size=21, output_col="park_vol_21"), "park_vol_21")
    work = _compute_factor_col(work, RogersSatchell(window_size=21, output_col="rs_vol_21"), "rs_vol_21")
    work = _compute_factor_col(work, ATR(window_size=14, output_col="atr_14"), "atr_14")
    work = _compute_factor_col(work, IVol(return_col="ret", factor_cols=["mkt_ret"], window_size=63, output_col="ivol_63"), "ivol_63")

    # 6. Low-Risk Family (3 factors incl. Ang-Chen-Xing 2006 Downside Beta)
    work = _compute_factor_col(work, Beta(return_col="ret", factor_col="mkt_ret", window_size=63), "lowrisk_beta_63")
    work = _compute_factor_col(
        work, DownsideBeta(return_col="ret", factor_col="mkt_ret", window_size=63, sign_flip=True), "downside_beta_63"
    )
    work = _compute_factor_col(
        work, MaxDD(return_col="ret", is_price=False, window_type="rolling", window_size=63), "maxdd_63"
    )

    # 7. Liquidity & Microstructure Family (5 factors incl. Pastor-Stambaugh 2003 & Roll 1984 Effective Spread)
    work = _compute_factor_col(work, EDGE(window_type="rolling", window_size=21, sign=False, output_col="edge_spread_21"), "edge_spread_21")
    work = _compute_factor_col(work, HighLowSpreadEstimator(window_size=21, output_col="hl_spread_21"), "hl_spread_21")
    work = _compute_factor_col(
        work, Amihud(return_col="ret", price_col="raw_close", volume_col="volume", window_size=21, output_col="amihud_21"), "amihud_21"
    )
    work = _compute_factor_col(
        work,
        PastorStambaughLiquidity(
            return_col="ret", price_col="raw_close", volume_col="volume", mkt_col="mkt_ret", window_size=63, output_col="ps_liquidity_63"
        ),
        "ps_liquidity_63",
    )
    work = _compute_factor_col(work, RollSpread(price_col="close", window_size=21, output_col="roll_spread_21"), "roll_spread_21")

    # 8. Skewness, Salience & Co-Moment Family (5 factors incl. Cosemans-Frehen 2021 Salience & Harvey-Siddique 2000 Coskewness)
    work = _compute_factor_col(work, SkewnessFactor(return_col="ret", window_type="rolling", window_size=63), "skew_63")
    work = _compute_factor_col(work, ISkew(return_col="ret", factor_cols=["mkt_ret"], window_size=63), "iskew_63")
    work = _compute_factor_col(work, MaxMin(return_col="ret", window_size=21, n_top=3), "maxmin_21")
    work = _compute_factor_col(
        work, Salience(return_col="ret", mkt_col="mkt_ret", window_size=21, sign_flip=True), "salience_21"
    )
    work = _compute_factor_col(
        work, Coskewness(return_col="ret", mkt_col="mkt_ret", window_size=63, sign_flip=True), "coskewness_63"
    )

    # 9. Size Family (1 factor: -ln(Point-in-Time Market Cap))
    work = _compute_factor_col(work, Size(size_col="mkt_cap", log=True, sign_flip=True), "size_smb_score")

    # Build 6 cross-sectional institutional style sleeves & orthogonalize via symmetric correlation Lowdin
    work["sleeve_momentum"] = _cs_zscore(
        0.25 * _cs_zscore(work["mom_126_21"])
        + 0.25 * _cs_zscore(work["fip_mom_126_21"]).fillna(0.0)
        + 0.20 * _cs_zscore(work["high_52w_252"]).fillna(0.0)
        + 0.15 * _cs_zscore(work["overnight_intraday_63"]).fillna(0.0)
        + 0.15 * _cs_zscore(work["alpha_mom_63"])
    ).where(work["mom_126_21"].notna())
    work["sleeve_value"] = _weighted_z_blend(
        work, [("val_ep_pit", 0.45), ("val_bm_pit", 0.35), ("val_rev_resid", 0.20)]
    ).where(work["close"].notna())
    work["sleeve_carry"] = _cs_zscore(work["carry_div_yield"])
    work["sleeve_quality"] = _weighted_z_blend(
        work,
        [("pit_roe", 0.55), ("ps_liquidity_63", 0.15), ("edge_spread_21", -0.15), ("roll_spread_21", -0.15)],
    ).where(work["close"].notna())
    work["sleeve_low_risk"] = _cs_zscore(
        -0.30 * _cs_zscore(work["ivol_63"])
        - 0.25 * _cs_zscore(work["yz_vol_21"])
        + 0.20 * _cs_zscore(work["downside_beta_63"]).fillna(0.0)
        + 0.15 * _cs_zscore(work["coskewness_63"]).fillna(0.0)
        + 0.10 * _cs_zscore(work["maxdd_63"])  # MaxDD in [-1, 0], closer to 0 = smaller drawdown
    ).where(work["ivol_63"].notna())
    work["sleeve_reversal"] = _cs_zscore(
        0.45 * _cs_zscore(work["rev_lindev_21"])
        + 0.30 * _cs_zscore(work["salience_21"]).fillna(0.0)
        - 0.25 * _cs_zscore(work["maxmin_21"])
    ).where(work["rev_lindev_21"].notna())

    sleeve_cols = [
        "sleeve_momentum",
        "sleeve_value",
        "sleeve_carry",
        "sleeve_quality",
        "sleeve_low_risk",
        "sleeve_reversal",
    ]
    orth_ready = work[sleeve_cols].dropna(how="any")
    orth_out = Orthogonalize(input_cols=sleeve_cols, axis="cs").fit_transform(orth_ready)
    orth_cols = [f"{c}_orth" for c in sleeve_cols]
    for oc in orth_cols:
        work[oc] = orth_out[oc].reindex(work.index)

    # Multi-factor composite alpha score combining orthogonalized cross-sectional style premia
    work["composite_alpha"] = _cs_zscore(
        0.30 * work["sleeve_momentum_orth"]
        + 0.22 * work["sleeve_quality_orth"]
        + 0.18 * work["sleeve_value_orth"]
        + 0.15 * work["sleeve_low_risk_orth"]
        + 0.10 * work["sleeve_carry_orth"]
        + 0.05 * work["sleeve_reversal_orth"]
    )
    return work, sleeve_cols


# ---------------------------------------------------------------------------
# Stage 4: Targets, Factor Tear-Sheets (Newey-West HAC), Sorts & FMP
# ---------------------------------------------------------------------------


def run_factor_analysis_and_portfolio_sorts_stage(
    df: pd.DataFrame,
    sleeve_cols: List[str],
    factor_bench: pd.DataFrame,
    eval_start: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Computes forward/excess/residual/triple-barrier targets, Newey-West IC tear-sheets, double sorts, and FMPs."""
    work = df.copy()
    for h in (1, 5, 21):
        work = ForwardReturns(input_col="close", horizon=h, ret_type="simple", output_col=f"fwd_ret_{h}").compute(work)
    work = ExcessReturns(return_col="fwd_ret_21", benchmark="cs_mean", output_col="fwd_ret_21_excess").fit_transform(work)
    work = ResidualReturns(
        return_col="fwd_ret_5", factor_cols=["beta_63", "size_smb_score"], axis="cs", output_col="fwd_ret_5_resid"
    ).fit_transform(work)
    work = TripleBarrierLabels(
        price_col="close", vol_col="yz_vol_21", pt_mult=1.5, sl_mult=1.5, max_holding=10, output_prefix="tb"
    ).compute(work)
    work["label"] = work["tb_label"]

    eval_mask = work.index.get_level_values(0) >= pd.Timestamp(eval_start)
    eval_df = work.loc[eval_mask].copy()

    # Expected return estimator (EWMA annualized expected returns across the universe)
    exp_ret_est = ReturnEstimators(
        eval_df["ret"], method="ewma", as_ann_returns=True, window_size=63
    ).compute_expected_returns()

    # Newey-West Bartlett HAC (horizon=21 trading days) IC summary across all sleeves & composite alpha
    ic_rows = {}
    for col in [*sleeve_cols, "composite_alpha"]:
        ic_s = compute_ic(eval_df[col], eval_df["fwd_ret_21_excess"], method="spearman")
        ic_rows[col] = ic_summary(ic_s, ann_factor=252, horizon=21)
    ic_table = pd.DataFrame(ic_rows).T

    # Full factor tear-sheet on composite_alpha
    tear_sheet = create_factor_tear_sheet(
        eval_df["composite_alpha"],
        eval_df["fwd_ret_21_excess"],
        quantiles=5,
        method="spearman",
        ann_factor=252,
        horizon=21,
        ret_type="simple",
    )

    # Single 5-quintile sort + Fama-French 2x3 conditional double sort (Size x Momentum, lagged 1 bar)
    sort_in = eval_df[["ret", "composite_alpha", "size_smb_score", "sleeve_momentum"]].dropna()
    single_sort_rets = PortfolioSort(
        sort_in["ret"],
        sort_in[["composite_alpha"]],
        factor_bins={"composite_alpha": ("cs", 5)},
        lags=1,
        ret_type="simple",
    ).compute_quantile_portfolios()

    ff_double_sort = PortfolioSort(
        sort_in["ret"],
        sort_in[["size_smb_score", "sleeve_momentum"]],
        factor_bins={"size_smb_score": ("cs", 2), "sleeve_momentum": ("cs", 3)},
        as_conditional=True,
        lags=1,
        ret_type="simple",
    )
    double_sort_rets = ff_double_sort.compute_quantile_portfolios()
    double_sort_sharpes = ff_double_sort.performance(metric="sharpe_ratio")

    # Dollar-neutral Factor-Mimicking Portfolios (MCP & GLS/ML) replicating SMB, HML, MOM, BAB from individual equities
    ret_wide_eval = eval_df["ret"].unstack("ticker").dropna(how="any")
    common_dts = ret_wide_eval.index.intersection(factor_bench.index)
    fmp_model = FMP(
        ret_wide_eval.loc[common_dts],
        factor_bench.loc[common_dts, ["SMB", "HML", "MOM", "BAB"]],
        method="mcp",
        risk_estimator="ledoit_wolf",
        orthogonalize=True,
        normalize_weights="dollar_neutral",
    )
    fmp_weights = fmp_model.get_portfolio_weights()
    fmp_rets = fmp_model.get_fmp(window_type="fixed")

    return work, {
        "expected_returns_tail": exp_ret_est.tail(1),
        "ic_table": ic_table,
        "tear_sheet": tear_sheet,
        "single_sort_rets": single_sort_rets,
        "double_sort_rets": double_sort_rets,
        "double_sort_sharpes": double_sort_sharpes,
        "fmp_weights": fmp_weights,
        "fmp_rets": fmp_rets,
    }


# ---------------------------------------------------------------------------
# Stage 5: Signal Construction & Antonacci Dual Momentum
# ---------------------------------------------------------------------------


def run_signals_stage(
    df: pd.DataFrame,
    sleeve_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Constructs cross-sectional, horizon-purged IC-optimal combined, time-series, discrete & Dual Momentum signals."""
    work = df.copy()
    s_cols = sleeve_cols or [
        "sleeve_momentum",
        "sleeve_value",
        "sleeve_carry",
        "sleeve_quality",
        "sleeve_low_risk",
        "sleeve_reversal",
    ]

    # Horizon-purged Qian-Hua-Sorensen (2007) shrunk IC-covariance optimal factor combiner (purges h=21 overlapping days)
    ic_combiner = OptimalICFactorCombiner(
        factor_cols=s_cols,
        target_col="fwd_ret_21_excess",
        output_col="ic_optimal_alpha",
        horizon=21,
        window_type="rolling",
        window_size=180,
        min_obs=42,
        shrinkage=0.35,
    )
    work = ic_combiner.fit_transform(work)
    # Blend structural prior composite_alpha with adaptive causal IC-optimal factor combination once min_obs has accrued
    work["blended_alpha"] = np.where(
        work["ic_optimal_alpha"].notna(),
        0.50 * work["composite_alpha"] + 0.50 * work["ic_optimal_alpha"],
        work["composite_alpha"],
    )

    work = ScoreSignal(input_col="blended_alpha", output_col="cs_score_sig", axis="cs", mapping="tanh").fit_transform(work)
    work = QuantileSignal(input_col="composite_alpha", output_col="cs_quant_sig", bins=5, axis="cs").fit_transform(work)
    work = RankSignal(input_col="composite_alpha", output_col="cs_rank_sig", axis="cs").fit_transform(work)
    work = DiscreteQuantileSignal(input_col="composite_alpha", output_col="cs_ls_top_bot", bins=5, axis="cs").fit_transform(work)
    work = SignalGenerator(
        signal_type="rank",
        input_col="trend_ewma_42",
        output_col="ts_regime_sig",
        axis="ts",
        window_type="expanding",
        window_size=63,
    ).fit_transform(work)

    # Blend 75% cross-sectional multi-factor rank/score with 25% time-series trend regime -> `signal` for BacktestEngine
    work = DualSignal(
        ts_col="ts_regime_sig",
        cs_col="cs_score_sig",
        output_col="signal",
        mode="blend",
        weight_ts=0.25,
        lags=0,
    ).fit_transform(work)

    # Multi-factor Signal research class diagnostics (dispersion, correlation & net signal returns)
    sig_panel = work[["sleeve_momentum", "sleeve_value", "sleeve_quality", "sleeve_low_risk"]].dropna()
    ret_aligned = work.loc[sig_panel.index, ["ret"]]
    sig_obj = Signal(
        factors=sig_panel,
        returns=ret_aligned,
        strategy="cross_sectional",
        direction="long_short",
        signal="continuous",
        combine=False,
        window_size=63,
    )
    sig_obj.compute_signals(lags=1)
    sig_disp = sig_obj.signal_dispersion(method="std")
    sig_corr = sig_obj.signal_correlation(method="spearman")
    sig_net_rets = sig_obj.compute_signal_returns(lags=1, t_cost=0.0005)

    ic_w_hist = ic_combiner.factor_weights_history_.dropna(how="all") if ic_combiner.factor_weights_history_ is not None else pd.DataFrame()
    return work, {
        "signal_dispersion_mean": sig_disp.mean().to_dict() if isinstance(sig_disp, pd.DataFrame) else float(sig_disp.mean()),
        "signal_correlation": sig_corr,
        "signal_sleeve_net_rets": sig_net_rets,
        "ic_combiner_weights_tail": ic_w_hist.tail(1),
    }


# ---------------------------------------------------------------------------
# Stage 6: Leakage-Free ML (Purged CV, IPCA, RFF Ridge, SPCA, Classification & Econometrics)
# ---------------------------------------------------------------------------


def run_learning_and_econometrics_stage(
    df: pd.DataFrame,
    sleeve_cols: List[str],
    factor_bench: pd.DataFrame,
    eval_start: str,
    market: Union[str, EquityMarket, None] = None,
) -> Dict[str, Any]:
    """Runs PurgedKFold, CPCV, IPCA, RandomFourierFeaturesRidge, FeatureSelection, Granger, PPCA/R2PCA, Ridge, SPCA & Clf."""
    mkt = get_market(market)
    eval_df = df.loc[df.index.get_level_values(0) >= pd.Timestamp(eval_start)].copy()
    ml_df = eval_df[[*sleeve_cols, "fwd_ret_5", "fwd_ret_21_excess", "label"]].dropna(subset=[*sleeve_cols])

    # 1. PurgedKFold & CombinatorialPurgedCV (horizon=21 trading days, 2% embargo)
    cv_sample = ml_df[[*sleeve_cols, "fwd_ret_21_excess"]].dropna()
    pkf = PurgedKFold(n_splits=5, embargo_pct=0.02, horizon=21)
    pkf_fold_ics = []
    for tr_idx, te_idx in pkf.split(cv_sample):
        tr_sub, te_sub = cv_sample.iloc[tr_idx], cv_sample.iloc[te_idx]
        coef, _, _, _ = np.linalg.lstsq(
            np.column_stack([np.ones(len(tr_sub)), tr_sub[sleeve_cols].to_numpy()]),
            tr_sub["fwd_ret_21_excess"].to_numpy(),
            rcond=None,
        )
        pred_te = pd.Series(
            np.column_stack([np.ones(len(te_sub)), te_sub[sleeve_cols].to_numpy()]) @ coef,
            index=te_sub.index,
        )
        pkf_fold_ics.append(float(compute_ic(pred_te, te_sub["fwd_ret_21_excess"], method="spearman").mean()))

    cpcv = CombinatorialPurgedCV(n_splits=6, n_test_splits=2, embargo_pct=0.02, horizon=21)
    cpcv_splits = list(cpcv.split(cv_sample))
    cpcv_paths = cpcv.get_path_assignments()

    # 2. Panel Asset-Pricing ML: Kelly-Pruitt-Su (2019) IPCA & Kelly-Malamud-Zhou (2024) Random Fourier Features Ridge
    panel_5d = ml_df[[*sleeve_cols, "fwd_ret_5"]].dropna()
    ipca_model = IPCA(
        feature_cols=sleeve_cols,
        target_col="fwd_ret_5",
        output_col="ipca_pred",
        n_factors=3,
        include_alpha=True,
        horizon=5,
    ).fit(panel_5d)
    ipca_oos_preds = ipca_model.rolling_predict(panel_5d, window_size=126, min_obs=42, refit_step=21)

    rff_model = RandomFourierFeaturesRidge(
        feature_cols=sleeve_cols,
        target_col="fwd_ret_5",
        output_col="rff_pred",
        n_random_features=256,
        gamma=(0.5, 1.0, 2.0),
        shrinkage=1.0,
        horizon=5,
        random_state=42,
    ).fit(panel_5d)
    rff_oos_preds = rff_model.rolling_predict(panel_5d, window_size=126, min_obs=42, refit_step=21)

    # 3. FeatureSelection (LARS sparse ranking) & TimeSeriesAnalysis (Granger causality on US style ETFs -> MKT_RF)
    fs_in = cv_sample.groupby(level=0)[[*sleeve_cols, "fwd_ret_21_excess"]].mean()
    fs_lars = FeatureSelection(
        target=fs_in["fwd_ret_21_excess"],
        features=fs_in[sleeve_cols],
        n_feat=4,
        strategy="ts",
    ).lars()

    fb_clean = factor_bench[["MKT_RF", "SMB", "HML", "MOM", "TERM"]].dropna().iloc[-350:]
    tsa_gc = TimeSeriesAnalysis(
        target=fb_clean["MKT_RF"].shift(-1).dropna(),
        features=fb_clean[["SMB", "HML", "MOM", "TERM"]].iloc[:-1],
    ).granger_causality()

    # 4. Unsupervised Learning: PCAWrapper, PPCA (missing-data EM/SVD) & LearningR2PCA
    ret_wide = eval_df["ret"].unstack("ticker").dropna(how="all")
    pca_w = PCAWrapper(ret_wide.dropna(how="any").to_numpy(), n_components=3)
    pca_w.get_pcs()
    ppca_model = PPCA(ret_wide, n_components=3)
    ppca_evr = ppca_model.get_expl_var_ratio()
    lr2 = LearningR2PCA(ret_wide.dropna(how="any"), n_components=3)
    lr2.get_pcs()

    # 5. Walk-Forward Supervised ML on Market Factor Timing & Stock Triple-Barrier Classification
    avail_syms = list(eval_df.index.get_level_values("ticker").unique())
    ml_sym = mkt.lead_ticker if mkt.lead_ticker in avail_syms else str(avail_syms[0])
    aapl_ts = eval_df.xs(ml_sym, level="ticker")[
        [*sleeve_cols, "ret", "label"]
    ].dropna(subset=[*sleeve_cols, "ret"])
    reg_oos = Regression(
        aapl_ts["ret"],
        aapl_ts[sleeve_cols],
        method="ridge",
        target_lookahead=5,
        feature_lags=1,
        oos=True,
        target_horizon=5,
        alpha=10.0,
    )
    yhat_ridge_roll = reg_oos.rolling_predict(window_size=126)

    spca_oos = SPCA(
        aapl_ts["ret"],
        aapl_ts[sleeve_cols],
        n_components=3,
        n_feat=5,
        t_lags=1,
        h_lookahead=5,
        target_horizon=5,
        oos=True,
    )
    yhat_spca = spca_oos.predict(method="ridge", alpha=5.0)
    assert aapl_ts.index[-1] in yhat_spca.index and np.isfinite(yhat_spca.loc[aapl_ts.index[-1]].iloc[0])

    fcast_exp = Forecast(
        aapl_ts["ret"],
        aapl_ts[sleeve_cols[:3]],
        method="ridge",
        target_lookahead=1,
        feature_lags=2,
        window_type="expanding",
        window_size=126,
        alpha=10.0,
    )
    yhat_fcast = fcast_exp.predict()

    cls_in = aapl_ts.dropna(subset=["label"]).copy()
    cls_bin_y = (cls_in["label"] > 0).astype(int)
    clf = Classification(
        cls_bin_y,
        cls_in[sleeve_cols],
        method="logistic",
        target_lookahead=0,
        feature_lags=1,
        oos=True,
        target_horizon=10,
    )
    yprob_clf = clf.predict_proba()
    auc_clf = clf.compute_score("roc_auc")

    # 6. Strategy parameter grid search on the lead stock's trend signal threshold / window
    grid_res = strategy_param_grid_search(
        factor=aapl_ts[["sleeve_momentum"]],
        ret=aapl_ts[["ret"]],
        factor_args={"strategy": ["time_series"], "window_type": ["expanding"], "window_size": [63, 126]},
        ret_args={"lags": [1], "t_cost": [0.0005]},
        metric="sharpe_ratio",
        n_jobs=1,
    )

    return {
        "purged_kfold_mean_oos_ic": float(np.nanmean(pkf_fold_ics)),
        "cpcv_n_splits": len(cpcv_splits),
        "cpcv_n_paths": int(cpcv_paths.shape[0]) if hasattr(cpcv_paths, "shape") else len(cpcv_paths),
        "ipca_total_r2": ipca_model.total_r2(),
        "ipca_pred_r2": ipca_model.predictive_r2(),
        "ipca_rolling_preds": int(ipca_oos_preds.notna().sum()),
        "rff_complexity_ratio": float(rff_model.complexity_ratio_),
        "rff_rolling_preds": int(rff_oos_preds.notna().sum()),
        "lars_top_features": fs_lars,
        "granger_causality": tsa_gc,
        "pca_expl_var_sum": float(np.sum(pca_w.get_expl_var_ratio())),
        "ppca_expl_var_ratio": ppca_evr,
        "r2pca_pcs_shape": lr2.pcs.shape,
        "ridge_rolling_preds": yhat_ridge_roll.dropna().shape[0],
        "spca_live_tail_pred": float(yhat_spca.iloc[-1, 0]),
        "forecast_rmse": fcast_exp.compute_score("rmse"),
        "classification_roc_auc": auc_clf,
        "classification_probs_tail": yprob_clf.tail(1),
        "param_grid_results": grid_res,
    }


# ---------------------------------------------------------------------------
# Stage 7: Risk Shrinkage (LW2020, QIS/LIS/GIS, Gerber GS2), Tail Dependence, Turbulence & Jump Regimes
# ---------------------------------------------------------------------------


def _train_test_returns(df: pd.DataFrame, eval_start: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Wide returns on the days every stock traded, and their split at `eval_start` into the part the
    covariance estimators see and the part their minimum-variance portfolios are held over. A history
    with fewer than 120 days before `eval_start` is split in the middle.
    """
    ret_wide = df["ret"].unstack("ticker").dropna(how="any")
    eval_dt = pd.Timestamp(eval_start)
    train_ret = ret_wide.loc[ret_wide.index < eval_dt]
    test_ret = ret_wide.loc[ret_wide.index >= eval_dt]
    if len(train_ret) < 120:
        mid = len(ret_wide) // 2
        train_ret, test_ret = ret_wide.iloc[:mid], ret_wide.iloc[mid:]
    return ret_wide, train_ret, test_ret


def _covariance_comparison_row(name: str, cov_df: pd.DataFrame, test_ret: pd.DataFrame, hold: bool = True) -> Dict[str, Any]:
    """
    One row of the covariance comparison: smallest eigenvalue, condition number and, with `hold`, the
    annualized volatility over `test_ret` of the minimum-variance portfolio the matrix implies.
    """
    mat = 0.5 * (cov_df.to_numpy(dtype=float) + cov_df.to_numpy(dtype=float).T)
    eigs = np.linalg.eigvalsh(mat)
    cond_num = float(eigs.max() / max(eigs.min(), 1e-18))
    if hold:
        ones = np.ones(mat.shape[0], dtype=float)
        inv_c = np.linalg.pinv(mat)
        w_gmv = (inv_c @ ones) / float(ones @ inv_c @ ones)
        oos_ann_vol = float(np.std(test_ret.to_numpy(dtype=float) @ w_gmv, ddof=1) * np.sqrt(252.0))
    else:
        oos_ann_vol = np.nan
    return {"Estimator": name, "MinEig": float(eigs.min()), "CondNumber": cond_num, "OOS_GMV_AnnVol": oos_ann_vol}


def run_risk_and_turbulence_stage(
    df: pd.DataFrame,
    eval_start: str,
    spy_ret: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Compares condition numbers & OOS GMV vol across 12 covariance estimators + Tail Dependence, Turbulence & Online SJM."""
    ret_wide, train_ret, test_ret = _train_test_returns(df, eval_start)

    estimators: Dict[str, pd.DataFrame] = {
        "SampleCov": RiskMetrics.covariance(train_ret),
        "ExpCov(span=63)": RiskMetrics.exponential_covariance(train_ret, span=63),
        "SemiCov": RiskMetrics.semi_covariance(train_ret),
        "LedoitWolf": RiskMetrics.ledoit_wolf(train_ret),
        "OAS": RiskMetrics.oas(train_ret),
        "NonlinearLW2020": RiskMetrics.nonlinear_shrinkage(train_ret),
        "MarchenkoPastur": RiskMetrics.denoised_covariance(train_ret, detone=False),
        "MP_Detoned": RiskMetrics.denoised_covariance(train_ret, detone=True),
        "QIS_LW2022": qis_covariance(train_ret),
        "LIS_LW2022": lis_covariance(train_ret),
        "GIS_LW2022": gis_covariance(train_ret),
        "Gerber_GS2": RiskMetrics.gerber_covariance(train_ret, threshold=0.5, variant="gs2"),
    }

    rows = [_covariance_comparison_row(name, cov_df, test_ret, hold=name != "MP_Detoned") for name, cov_df in estimators.items()]
    cov_comparison = pd.DataFrame(rows).set_index("Estimator")

    # Pairwise lower-tail crash co-exceedance matrix (q = 10%)
    lower_tail_dep = tail_dependence_matrix(train_ret, quantile=0.10, tail="lower")

    # Strictly causal rolling Turbulence Index, Correlation Surprise & Magnitude Surprise
    turb = RiskMetrics.turbulence_index(ret_wide, component="turbulence", window_type="rolling", window_size=126)
    corr_surp = RiskMetrics.turbulence_index(ret_wide, component="correlation_surprise", window_type="rolling", window_size=126)
    mag_surp = RiskMetrics.turbulence_index(ret_wide, component="magnitude_surprise", window_type="rolling", window_size=126)
    turb_panel = pd.concat([turb, corr_surp, mag_surp], axis=1).dropna()

    # Causal online Statistical Jump Model (Shu, Yu & Mulvey, 2024) on the benchmark fund (or equal-weighted universe)
    mkt_series = spy_ret.dropna() if spy_ret is not None else ret_wide.mean(axis=1)
    sjm_online = StatisticalJumpModel(n_states=2, jump_penalty=20.0, random_state=42).predict_online(
        mkt_series, window_size=252, min_obs=90, refit_step=21
    )

    qis_cov = estimators["QIS_LW2022"]
    qis_std = np.sqrt(np.maximum(np.diag(qis_cov.to_numpy(dtype=float)), 1e-30))
    qis_corr = pd.DataFrame(
        qis_cov.to_numpy(dtype=float) / np.outer(qis_std, qis_std),
        index=qis_cov.index,
        columns=qis_cov.columns,
    )

    return {
        "covariance_comparison": cov_comparison,
        "lower_tail_dependence": lower_tail_dep,
        "turbulence_panel": turb_panel,
        "sjm_online_regimes": sjm_online.dropna(),
        "qis_correlation": qis_corr,
    }


# ---------------------------------------------------------------------------
# Stage 7 (continued): Structural Factor Risk Model: Market, Sectors, Countries & Style Factors
# ---------------------------------------------------------------------------

#: Style factors of the risk model in the order in which they are given a place while the universe has
#: room for one more factor: how often the return of each was significant on S&P 500 stocks from 2016 to
#: 2026 with all of them in the model (README, section 5.7). `run_factor_risk_model_stage` skips those the
#: data do not cover and those whose exposures do not last a month (the 21-day reversal).
RISK_STYLE_PRIORITY: Tuple[str, ...] = (
    "beta", "momentum", "size", "reversal", "leverage", "long_term_reversal", "residual_volatility", "liquidity",
    "dividend_yield", "book_to_price", "nonlinear_beta", "growth", "profitability", "earnings_yield", "earnings_quality",
    "earnings_variability", "nonlinear_size", "investment_quality",
)

#: The groups of factors of the risk model, as they are named in the tables and in the daily report.
RISK_GROUP_LABELS: Dict[str, str] = {
    "market": "Market", "industry": "Sectors", "country": "Countries", "style": "Styles", "specific": "Stock-specific",
}

_RISK_PANEL_COLUMNS = (
    "close", "ret", "mkt_cap", "raw_close", "volume", "dividends", "pit_book_equity", "pit_earnings", "pit_revenue",
    "pit_total_assets", "sector", "country",
)


def style_stability(styles: pd.DataFrame, step: int = 21, until: Optional[pd.Timestamp] = None) -> pd.Series:
    """
    How long a style characteristic lasts: the rank correlation across stocks between its values and its
    values `step` bars earlier, averaged over the dates up to `until`. The Barra USE4 notes (section 2.1)
    want a factor's exposures a month apart to correlate above 0.90 and call a factor below 0.80 too
    unstable to be used; a 21-day reversal is close to zero by construction.
    """
    out: Dict[str, float] = {}
    for name in styles.columns:
        wide = styles[name].unstack()
        if until is not None:
            wide = wide.loc[:until]
        ranks = wide.rank(axis=1)
        lasting = ranks.corrwith(ranks.shift(int(step)), axis=1)
        out[name] = float(lasting.mean()) if lasting.notna().any() else np.nan
    return pd.Series(out, dtype=float)


def run_factor_risk_model_stage(
    df: pd.DataFrame,
    eval_start: str,
    styles: Optional[Sequence[str]] = None,
    min_group_names: int = 5,
    names_per_factor: float = 3.0,
    min_stability: float = 0.80,
    score: str = "composite_alpha",
    quantile: float = 0.2,
    scorecard: bool = True,
    holiday_bars: int = 0,
) -> Dict[str, Any]:
    """
    Fits the structural factor risk model (`factorlab.risk.FactorRiskModel`) on the panel and reads the risk
    of the universe and of the signal's long-short portfolio off it.

    The factors are the market, the sectors, the countries when the stocks come from several, and style
    factors built by `factorlab.risk.characteristics.style_characteristics` from the panel's own columns.
    A factor return is estimated from one day's cross-section of stocks, so the universe sets how many
    factors there can be:

    * a sector or a country is a factor of its own when it has `min_group_names` stocks; the others are
      pooled in "Other" (`factorlab.risk.fold_thin_groups`), and a group in which a single label is left is
      not used, because that factor would repeat the market;
    * the regression gets one free parameter per `names_per_factor` stocks. The market and the groups come
      first; what is left goes to the styles in the order of `RISK_STYLE_PRIORITY`. Twenty stocks carry the
      market and five styles; fifty stocks in a few countries carry about four sectors, five countries and
      eight styles;
    * a style is a candidate when it is known for four stocks in five, both at the split date and on the
      latest date, and when its values a month apart correlate above `min_stability` across stocks
      (`style_stability`). The second rule leaves the 21-day reversal out: its exposures turn over within
      the month, and in a universe this small its factor return is mostly noise.

    Parameters
    ----------
    styles : sequence of str, optional
        Style factors to use instead of that choice (names of `factorlab.risk.characteristics.STYLE_CHARACTERISTICS`).
    score, quantile : str, float
        The column the stocks are ranked on, and the share of names on each side of the long-short portfolio
        whose risk is decomposed: the two groups of the daily signal report (`factorlab.research.long_short_weights`).
    scorecard : bool
        Also score the one-day forecasts after `eval_start` against two rolling estimators of the same
        returns (`factorlab.risk.compare_risk_models`). The daily run skips it.
    holiday_bars : int
        For a market spread over several exchanges: the number of bars for which a stock without a bar
        (its exchange was closed while the others traded) keeps its place in the model, with its latest
        exposures and specific risk (`FactorRiskModel(max_stale_bars=...)`). The model then has a forecast
        for every stock on such a day, and the yearly count of the stocks of each sector and country reads
        a stock's latest bar within that span. 0, the default, for a market with one calendar.

    Returns
    -------
    dict with `model`, `structure` (what was chosen and why), `factors` (one row per factor), `exposure_diagnostics`,
    `risk_decomposition` (predicted volatility and its sources for each portfolio, on the latest date),
    `risk_by_factor` (the same shares of variance factor by factor, one column per portfolio),
    `covariance_row` (the model's row for the covariance comparison of Stage 7), `scorecard` and
    `signal_weights` (the long-short portfolio by date). `{"skipped": reason}` when the universe is too
    small or the history too short for a model. `structure["notes"]` holds what the model remarked on while
    it was fitted (for example the dates on which too few stocks had a capitalization for a regression).
    """
    if float(names_per_factor) < 2.0:
        raise ValueError("names_per_factor must be at least 2: a regression needs more stocks than parameters.")
    if int(holiday_bars) < 0:
        raise ValueError("holiday_bars must be 0 or more.")
    work = df[[c for c in _RISK_PANEL_COLUMNS if c in df.columns]].copy()
    if "ret" not in work.columns:
        raise ValueError("The panel has no 'ret' column; Stage 2 computes it.")
    if {"raw_close", "volume"} <= set(work.columns):
        work["dollar_volume"] = work["raw_close"] * work["volume"]
    priced = work["ret"].notna()
    traded = priced.groupby(level=0).any()
    dates = traded.index[traded.to_numpy()].sort_values()       # the days with a return; the latest one is "today"
    if len(dates) == 0:
        return {"skipped": "The panel has no return yet."}
    last_day = dates[-1]
    recent = work.index.get_level_values(0) >= dates[-min(len(dates), 252)]

    def latest_bar(frame: pd.DataFrame) -> pd.DataFrame:
        # Today's row of each stock, or its latest one while its exchange is closed (at most `holiday_bars` bars back)
        lately = frame.loc[frame.index.get_level_values(0) >= dates[-min(len(dates), int(holiday_bars) + 1)]]
        return lately.groupby(level=1).tail(1).droplevel(0)

    # The stocks a day's regression can use: those with a return and, when capitalizations are known, a capitalization
    has_cap = work["mkt_cap"] > 0.0 if "mkt_cap" in work.columns else pd.Series(False, index=work.index)
    use_cap = bool((priced & has_cap)[recent].sum() >= 0.5 * priced[recent].sum())
    estimated = (priced & has_cap) if use_cap else priced
    per_day = estimated[recent].groupby(level=0).sum()
    n_names = int(per_day.median()) if len(per_day) else 0
    max_params = int(n_names // float(names_per_factor))
    if max_params < 2:
        return {"skipped": f"{n_names} stocks are too few for a factor risk model: at {names_per_factor:g} stocks per "
                           f"factor they carry no factor besides the market."}

    # Sectors and countries with enough stocks become factors; thin ones are pooled, point in time
    group_cols: Dict[str, str] = {}
    groups: Dict[str, Dict[str, Any]] = {}
    left_out: Dict[str, str] = {}
    for kind, col, rest in (("industry", "sector", "Other sectors"), ("country", "country", "Other countries")):
        if col not in work.columns or work[col].nunique(dropna=True) < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # a single label left over is handled just below
            folded = fold_thin_groups(work, col, min_names=int(min_group_names), other=rest, lookback_bars=int(holiday_bars) + 1)
        labels = sorted(str(v) for v in folded.dropna().unique())
        if len(labels) < 2:
            left_out[RISK_GROUP_LABELS[kind].lower()] = f"no {col} has {int(min_group_names)} stocks"
            continue
        today = latest_bar(pd.DataFrame({"own": work[col], "factor": folded}).dropna())
        counts = today["factor"].value_counts()
        pooled = sorted(str(v) for v in today.loc[today["own"].astype(str) != today["factor"].astype(str), "own"].unique())
        work[f"risk_{col}"] = folded
        group_cols[kind] = f"risk_{col}"
        groups[kind] = {"labels": labels, "names": {str(k): int(v) for k, v in counts.items()}, "pooled": pooled}

    def group_params() -> int:
        # the factor returns of a group sum to zero against the market, so a group of n labels has n - 1 free ones
        return 1 + sum(len(g["labels"]) - 1 for g in groups.values())

    for kind in ("country", "industry"):
        if kind in groups and group_params() > max_params:
            left_out[RISK_GROUP_LABELS[kind].lower()] = f"{n_names} stocks leave no room for {len(groups[kind]['labels'])} more factors"
            work = work.drop(columns=group_cols.pop(kind))
            del groups[kind]

    # Style characteristics from the panel's own columns; only those the data covers are candidates
    available = style_characteristics(
        work, price_col="close", return_col="ret", cap_col="mkt_cap", dollar_volume_col="dollar_volume",
        book_col="pit_book_equity", earnings_col="pit_earnings", sales_col="pit_revenue", assets_col="pit_total_assets",
        dividend_col="dividends", raw_price_col="raw_close",
    )
    ret_wide, train_ret, test_ret = _train_test_returns(df, eval_start)
    split_day = train_ret.index[-1] if len(train_ret) else dates[len(dates) // 2]
    cover = available.notna().groupby(level=0).mean()
    known = cover.loc[[split_day, last_day]].min()
    lasting = style_stability(available, until=split_day)
    stable = lasting >= float(min_stability)
    room = max(0, max_params - group_params())
    if styles is not None:
        chosen = [str(name) for name in styles]
        unknown = [name for name in chosen if name not in available.columns]
        if unknown:
            raise ValueError(f"The panel cannot give the style(s) {unknown}. Available: {list(available.columns)}.")
    else:
        chosen = [name for name in RISK_STYLE_PRIORITY if name in available.columns and known[name] >= 0.8 and stable[name]][:room]
    for name in RISK_STYLE_PRIORITY:
        if name in chosen:
            continue
        if name not in available.columns:
            left_out[name] = "the panel lacks the columns it is built from"
        elif styles is not None:
            left_out[name] = "not among the styles asked for"
        elif known[name] < 0.8:
            when = split_day if cover.loc[split_day, name] < 0.8 else last_day
            left_out[name] = f"known for {cover.loc[when, name]:.0%} of the stocks on {when:%Y-%m-%d}"
        elif not np.isfinite(lasting[name]):
            left_out[name] = f"too little history before {split_day:%Y-%m-%d} to tell whether its values last a month"
        elif not stable[name]:
            left_out[name] = (f"unstable: its values a month apart correlate {round(float(lasting[name]), 2) + 0.0:.2f} "
                              f"across stocks, below {float(min_stability):.2f}")
        else:
            left_out[name] = f"no room: {n_names} stocks carry {max_params} free factors"

    n_params = group_params() + len(chosen)
    min_assets = max(2, min(n_names, int(np.ceil(2.5 * n_params))))
    panel = work.join(available[chosen])
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)      # the model's remarks go into the stage's notes
            model = FactorRiskModel(
                style_factors=chosen, industry_col=group_cols.get("industry"), country_col=group_cols.get("country"),
                weight_col="mkt_cap" if use_cap else None, return_col="ret", min_assets=min_assets,
                max_stale_bars=int(holiday_bars),
            ).fit(panel)
        first_day = model.first_date()
    except ValueError as err:
        return {"skipped": f"No factor risk model could be fitted. {err}"}
    notes = []
    for item in caught:
        if issubclass(item.category, RuntimeWarning):
            notes.append(str(item.message).replace("FactorRiskModel: ", ""))
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    ann = float(model.ann_factor)

    factors = model.summary()
    factors["predicted_vol"] = np.sqrt(np.clip(np.diag(model.factor_covariance(last_day).to_numpy(dtype=float)), 0.0, None) * ann)
    diagnostics = model.exposure_diagnostics() if chosen else pd.DataFrame()

    # Predicted risk on the latest date, and where it comes from. A stock whose exchange is closed that day
    # stays in the universe with its latest bar, as it stays in the model.
    here = latest_bar(panel.loc[panel["ret"].notna()])
    held = here.index
    portfolios: Dict[str, pd.Series] = {"Equal-weighted universe": pd.Series(1.0 / len(held), index=held)}
    if use_cap:
        caps = here.loc[held, "mkt_cap"]
        caps = caps[caps > 0.0]
        portfolios["Cap-weighted universe"] = caps / caps.sum()
    signal_weights = pd.DataFrame()
    if score in df.columns:
        scores = df[score]
        if int(holiday_bars) > 0:                                # the two groups of the daily report on such a day
            scores = carry_scores_over_closed_exchanges(df[[score]], [score], limit=int(holiday_bars))[0][score]
        by_day = {day: long_short_weights(values.droplevel(0), quantile) for day, values in scores.groupby(level=0)}
        signal_weights = pd.DataFrame({day: w for day, w in by_day.items() if len(w)}).T.sort_index().fillna(0.0)
        if last_day in signal_weights.index:
            latest = signal_weights.loc[last_day]
            portfolios[f"Long-short on {score}"] = latest[latest != 0.0]
    rows, by_factor = {}, {}
    for name, weights in portfolios.items():
        try:
            split = model.decompose(weights, last_day)
        except (ValueError, KeyError):
            continue                                             # no forecast for these stocks on that date
        shares = split["group_contribution"]
        rows[name] = {
            "predicted_vol": split["total_vol"],
            **{RISK_GROUP_LABELS[key]: float(shares.get(key, 0.0)) for key in RISK_GROUP_LABELS if key in shares.index or key == "specific"},
            "largest_factor": str(split["factor_contribution"].abs().idxmax()),
            "n_names": int(len(weights)) - len(split["uncovered"]),
        }
        by_factor[name] = pd.concat([split["factor_contribution"], pd.Series({RISK_GROUP_LABELS["specific"]: split["specific_share"]})])
    decomposition = pd.DataFrame(rows).T
    risk_by_factor = pd.DataFrame(by_factor)

    # The model's row for the covariance comparison of Stage 7: same split, same minimum-variance test
    covariance_row = None
    if len(train_ret) and len(test_ret) and split_day >= first_day:
        cov = model.covariance(split_day, list(train_ret.columns), on_missing="drop")
        if cov.shape[0] == train_ret.shape[1]:
            covariance_row = _covariance_comparison_row("FactorRiskModel", cov.reindex(index=train_ret.columns, columns=train_ret.columns), test_ret)

    # One-day forecasts after the split, against two rolling estimators of the same returns
    card = None
    if scorecard:
        ret_all = df["ret"].unstack("ticker")
        window = int(min(252, max(60, len(train_ret))))
        rolling = {"min_periods": int(0.9 * window)}             # a stock whose exchange was closed on a few days still counts
        rivals = {
            "FactorRiskModel": model,
            f"LedoitWolf({window}d)": RollingCovariance(ret_all, "ledoit_wolf", window=window, **rolling),
            f"SampleCov({window}d)": RollingCovariance(ret_all, "covariance", window=window, **rolling),
        }
        tests = {"signal_long_short": signal_weights} if len(signal_weights) else None
        try:
            card = compare_risk_models(
                rivals, ret_all, start=max(split_day, first_day), portfolios=tests, n_random=100,
                caps=df["mkt_cap"].unstack("ticker") if use_cap else None,
                min_assets=max(3, min(10, n_names // 2)), eigenfactors=False,
            )
        except ValueError:
            card = None                                          # no date after the split could be scored

    structure = {
        "n_names": n_names,
        "max_free_factors": max_params,
        "n_factors": len(model.factors_),
        "n_free_factors": n_params,
        "min_assets": min_assets,
        "regression_weights": "square root of the capitalization" if use_cap else "equal (no capitalization known)",
        "groups": groups,
        "styles": list(chosen),
        "style_stability": {name: float(lasting[name]) for name in available.columns if np.isfinite(lasting[name])},
        "left_out": left_out,
        "notes": notes,
        "first_date": first_day,
        "split_date": split_day,
        "as_of": last_day,
    }
    return {
        "model": model,
        "structure": structure,
        "factors": factors,
        "exposure_diagnostics": diagnostics,
        "risk_decomposition": decomposition,
        "risk_by_factor": risk_by_factor,
        "covariance_row": covariance_row,
        "scorecard": card,
        "signal_weights": signal_weights,
    }


def _risk_model_factors(info: Dict[str, Any]) -> str:
    """The factors of the fitted model in a few words: "market, 4 sectors, 5 countries, 8 styles"."""
    groups = info["groups"]
    parts = ["market"]
    parts += [f"{len(groups[kind]['labels'])} {RISK_GROUP_LABELS[kind].lower()}" for kind in ("industry", "country") if kind in groups]
    parts += [f"{len(info['styles'])} style{'s' if len(info['styles']) != 1 else ''}"] if info["styles"] else []
    return ", ".join(parts)


def describe_factor_risk_model(risk: Dict[str, Any], indent: str = "          ") -> List[str]:
    """The factor risk model of `run_factor_risk_model_stage` as lines of text, for the console."""
    if "skipped" in risk:
        return [f"{indent}Factor risk model: not fitted. {risk['skipped']}"]
    info, lines = risk["structure"], []
    groups = info["groups"]
    lines.append(
        f"{indent}Structural Factor Risk Model: {info['n_factors']} factors for {info['n_names']} stocks ({_risk_model_factors(info)}); "
        f"forecasts from {info['first_date']:%Y-%m-%d}; regression weights: {info['regression_weights']}"
    )
    for kind in ("industry", "country"):
        if kind not in groups:
            continue
        group = groups[kind]
        shown = []
        for label in group["labels"]:
            pooled = f": {', '.join(group['pooled'])}" if label.startswith("Other ") and group["pooled"] else ""
            shown.append(f"{label} ({group['names'].get(label, 0)}{pooled})")
        lines.append(f"{indent}  {RISK_GROUP_LABELS[kind]:<9}: " + ", ".join(shown))
    if info["styles"]:
        lines.append(f"{indent}  {'Styles':<9}: " + ", ".join(info["styles"]))
    by_reason: Dict[str, List[str]] = {}
    for name, reason in info["left_out"].items():
        by_reason.setdefault(reason, []).append(name)
    if by_reason:
        lines.append(f"{indent}  {'Left out':<9}: " + "; ".join(f"{', '.join(names)} ({reason})" for reason, names in by_reason.items()))
    lines += [f"{indent}  {'Note':<9}: {note}" for note in info.get("notes", [])]

    table = risk["factors"][["group", "predicted_vol", "ann_vol", "mean_abs_t", "share_abs_t_above_2"]].rename(
        columns={"group": "Group", "predicted_vol": "PredictedVol", "ann_vol": "RealisedVol", "mean_abs_t": "Mean|t|",
                 "share_abs_t_above_2": "Share|t|>2"}
    )
    lines.append(f"{indent}Factor volatility predicted on {info['as_of']:%Y-%m-%d} (a year), realised over the history (estimated factor "
                 f"returns, which carry the noise of each day's regression), and how often each factor return was significant:")
    lines += [indent + row for row in table.round(3).to_string().splitlines()]

    if not risk["risk_decomposition"].empty:
        split = risk["risk_decomposition"].drop(columns=["n_names"]).rename(columns={"predicted_vol": "PredictedVol", "largest_factor": "LargestFactor"})
        lines.append(f"{indent}Predicted risk on {info['as_of']:%Y-%m-%d} and where it comes from (shares of variance; a negative share offsets other risk):")
        numeric = [c for c in split.columns if c != "LargestFactor"]
        split[numeric] = split[numeric].astype(float).round(3) + 0.0      # no "-0.000"
        lines += [indent + row for row in split.to_string().splitlines()]

    card = risk.get("scorecard")
    if card is not None:
        bias = card["bias"].unstack(0)
        bias = bias[[m for m in card.index.get_level_values(0).unique()]]
        lines.append(
            f"{indent}One-day risk forecasts after {info['split_date']:%Y-%m-%d}: bias statistic by test portfolio "
            f"(1 = calibrated, above 1 = risk under-predicted), over {int(card['n_obs'].max())} days:"
        )
        lines += [indent + row for row in bias.round(3).to_string().splitlines()]
        held = card.attrs["precision"]["min_variance_realized_vol"]
        lines.append(f"{indent}Realised volatility of each model's minimum-variance portfolio (lower is better): "
                     + ", ".join(f"{name} {value:.2%}" for name, value in held.items()))
    return lines


# ---------------------------------------------------------------------------
# Stage 8: Event-Driven Backtesting (`BacktestEngine`) across All 15 Optimizer Configurations
# ---------------------------------------------------------------------------


class _PrecomputedSignalPassThrough(BaseTransform):
    """Lightweight stateless pass-through BaseTransform so BacktestEngine uses its fast precomputed path."""

    def __init__(self):
        super().__init__(name="PrecomputedSignalPassThrough", description="Pass-through for precomputed causal signals.")

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "_PrecomputedSignalPassThrough":
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        return X


def run_backtesting_and_optimizers_stage(
    df: pd.DataFrame,
    eval_start: str,
    initial_capital: float = 1_000_000.0,
    market: Union[str, EquityMarket, None] = None,
) -> Dict[str, Any]:
    """
    Runs full causal event-driven `BacktestEngine` strategies (`rebal_freq='month_end'`) with
    `CompositeCostModel` (Commission + dynamic EDGE half-spread + Almgren-Chriss Sqrt Impact + Short Borrow)
    across 15 FactorLab portfolio optimizer configurations (including CDaR, Black-Litterman & Gerber Min-Vol).

    A market that taxes share purchases (France, Italy and Spain in the Eurozone definition) adds a
    `TransactionTaxModel` with the rate of each stock.
    """
    mkt = get_market(market)
    # Include 140 trading days prior to eval_start so BacktestEngine's 126-day covariance window is ready at eval_start!
    all_dates = df.index.get_level_values(0).unique().sort_values()
    eval_pos = int(all_dates.searchsorted(pd.Timestamp(eval_start)))
    lookback = 126
    bt_start_dt = all_dates[max(0, eval_pos - lookback)]
    bt_panel = df.loc[df.index.get_level_values(0) >= bt_start_dt].copy()

    spreads_wide = bt_panel["edge_spread_21"].unstack("ticker").ffill().fillna(0.0004).clip(0.0001, 0.0100)
    vols_wide = bt_panel["yz_vol_21"].unstack("ticker").ffill().fillna(0.015).clip(0.003, 0.12)
    adv_wide = bt_panel["adv_21"].unstack("ticker").ffill().fillna(5e8).clip(lower=1e6)
    borrow_wide = bt_panel["short_borrow_rate"].unstack("ticker").fillna(mkt.short_borrow_rate / 252.0)
    purchase_tax = {sym: mkt.tax_rate_of(sym) for sym in spreads_wide.columns if mkt.tax_rate_of(sym) > 0.0}

    def _make_cost_model(include_short_borrow: bool = False) -> CompositeCostModel:
        models = [
            FixedCommissionModel(rate=0.0002),  # 2 bps institutional equity commission
            SpreadCostModel(spreads=spreads_wide, default_spread=0.0004, half_spread_factor=0.5),
            SquareRootImpactModel(volatilities=vols_wide, adv=adv_wide, impact_coeff=0.10),
        ]
        if purchase_tax:
            models.append(TransactionTaxModel(rates=purchase_tax))
        if include_short_borrow:
            models.append(FundingCostModel(rates=borrow_wide, mode="short_borrow"))
        return CompositeCostModel(models)

    # Tuple: (optimizer_instance, include_short_borrow, use_unit_long_signal)
    optimizers_suite: Dict[str, Tuple[Any, bool, bool]] = {
        "EqualWeighted": (PortfolioOptimizer.create_optimizer("equal_weighted", window_size=lookback), False, True),
        "InverseVol": (InverseVolatility(window_size=lookback, risk_estimator="ledoit_wolf"), False, True),
        "SignalWeighted": (SignalWeighted(window_size=lookback, normalize_weights=True), True, False),
        "MinVol(QIS)": (
            MinVolOptimizer(window_size=lookback, risk_estimator="qis_covariance", max_weight=0.15, apply_signal=False),
            False,
            False,
        ),
        "MinVol(Gerber)": (
            MinVolOptimizer(window_size=lookback, risk_estimator="gerber_covariance", max_weight=0.15, apply_signal=False),
            False,
            False,
        ),
        "RiskParity(ERC)": (
            RiskParity(window_size=lookback, risk_estimator="ledoit_wolf", apply_signal=False),
            False,
            False,
        ),
        "MaxDiversification": (
            MaxDiversification(window_size=lookback, risk_estimator="ledoit_wolf", max_weight=0.20, apply_signal=False),
            False,
            False,
        ),
        "HRP": (HRP(window_size=lookback, risk_estimator="ledoit_wolf", max_weight=0.18, apply_signal=False), False, False),
        "HERC(CVaR)": (
            HERC(window_size=lookback, risk_measure="cvar", n_clusters="silhouette", apply_signal=False),
            False,
            False,
        ),
        "NCO(Denoised)": (
            NCO(
                window_size=lookback,
                objective="min_var",
                denoise=True,
                risk_estimator="ledoit_wolf",
                max_weight=0.18,
                apply_signal=False,
            ),
            False,
            False,
        ),
        "CVaR(Mean-95%)": (
            CVaROptimizer(
                window_size=lookback,
                objective="mean_cvar",
                confidence_level=0.95,
                risk_aversion=3.0,
                turnover_penalty=0.0005,
                min_weight=0.0,
                max_weight=0.18,
            ),
            False,
            False,
        ),
        "CDaR(Mean-95%)": (
            CDaROptimizer(
                window_size=lookback,
                objective="mean_cdar",
                confidence_level=0.95,
                risk_aversion=3.0,
                ic=0.06,
                turnover_penalty=0.0005,
                min_weight=0.0,
                max_weight=0.18,
            ),
            False,
            False,
        ),
        "BlackLitterman(IC)": (
            BlackLittermanOptimizer(
                window_size=lookback,
                risk_estimator="qis_covariance",
                risk_aversion=2.5,
                tau=0.05,
                view_confidence=0.60,
                ic=0.06,
                turnover_penalty=0.0005,
                min_weight=0.0,
                max_weight=0.18,
            ),
            False,
            False,
        ),
        "MVO(LongOnly-IC)": (
            MeanVarianceOptimizer(
                window_size=lookback,
                risk_estimator="qis_covariance",
                risk_aversion=3.0,
                ic=0.06,
                turnover_penalty=0.0005,
                min_weight=0.0,
                max_weight=0.18,
                budget=1.0,
                fully_invested=True,
                dollar_neutral=False,
            ),
            False,
            False,
        ),
        "MVO(MktNeutral-LS)": (
            MeanVarianceOptimizer(
                window_size=lookback,
                risk_estimator="qis_covariance",
                risk_aversion=15.0,
                ic=0.06,
                turnover_penalty=0.0005,
                min_weight=-0.12,
                max_weight=0.12,
                budget=1.0,
                dollar_neutral=True,
            ),
            True,
            False,
        ),
    }

    bt_panel_sig = bt_panel.copy()
    bt_panel_unit = bt_panel.copy()
    bt_panel_unit["signal"] = 1.0
    passthrough_pipe = _PrecomputedSignalPassThrough()

    strategy_returns: Dict[str, pd.Series] = {}
    strategy_equity: Dict[str, pd.Series] = {}
    strategy_weights: Dict[str, pd.DataFrame] = {}
    engine_summaries: Dict[str, Dict[str, float]] = {}

    for strat_name, (opt_inst, is_ls, use_unit_sig) in optimizers_suite.items():
        strat_cfg = Strategy(
            name=strat_name,
            data_pipeline=passthrough_pipe,
            optimizer=opt_inst,
            cost_model=_make_cost_model(include_short_borrow=is_ls),
            rebal_freq="month_end",
        )
        # Verify causal Rebalancer integration
        reb_check = Rebalancer(strat_cfg)
        assert hasattr(reb_check, "is_rebalance_day")

        engine = BacktestEngine(
            config=strat_cfg,
            data=bt_panel_unit if use_unit_sig else bt_panel_sig,
            initial_capital=initial_capital,
            verbose=False,
            ann_factor=252,
            holiday_hold_bars=3 if mkt.calendar_min_share is not None else 0,
        )
        res = engine.run_backtest()
        strategy_returns[strat_name] = res["returns"].rename(strat_name)
        strategy_equity[strat_name] = res["account_value"].rename(strat_name)
        strategy_weights[strat_name] = res["weights"]
        engine_summaries[strat_name] = {
            **engine.get_summary(),
            "total_tcost_dollars": float(res["t-costs"].sum()),
            "total_funding_dollars": float(-res["funding_pnl"].sum()),
            "avg_daily_turnover": float(res["turnover"].mean()),
        }

    ret_matrix = pd.DataFrame(strategy_returns).dropna(how="all")
    eq_matrix = pd.DataFrame(strategy_equity).dropna(how="all")
    return {
        "available_optimizer_methods": PortfolioOptimizer.available_methods(),
        "returns_matrix": ret_matrix,
        "equity_matrix": eq_matrix,
        "weights": strategy_weights,
        "engine_summaries": engine_summaries,
        "purchase_tax": purchase_tax,
    }


# ---------------------------------------------------------------------------
# Stage 9: Institutional Analytics, PSR/DSR/MinTRL/PBO, Romano-Wolf, Euler Attribution & Fama-MacBeth
# ---------------------------------------------------------------------------


def run_analytics_attribution_and_sota_stage(
    df: pd.DataFrame,
    sleeve_cols: List[str],
    bt_outputs: Dict[str, Any],
    factor_bench: pd.DataFrame,
    spy_ret: pd.Series,
    rf_annual: pd.Series,
    eval_start: str,
    market: Union[str, EquityMarket, None] = None,
) -> Dict[str, Any]:
    """Computes full Metrics table vs the benchmark fund & risk-free rate, MinTRL, PBO, Romano-Wolf FWER/FDR, Euler attribution & Fama-MacBeth."""
    mkt = get_market(market)
    ret_mat = bt_outputs["returns_matrix"].copy()
    spy_aligned = spy_ret.reindex(ret_mat.index).fillna(0.0).rename(benchmark_column(mkt))
    all_rets = pd.concat([ret_mat, spy_aligned], axis=1)
    rf_aligned = rf_annual.reindex(all_rets.index).ffill().fillna(0.0)

    n_trials = ret_mat.shape[1]
    metrics_engine = Metrics(
        returns=all_rets,
        risk_free_rate=rf_aligned,
        factor_returns=spy_aligned,
        ret_type="simple",
        ann_factor=252,
    )

    # Empirical cross-strategy Sharpe dispersion for Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
    sharpes = metrics_engine.sharpe_ratio()
    sr_disp = max(float(sharpes.loc[ret_mat.columns].std(ddof=1)), 1e-4)

    min_trl = minimum_track_record_length(all_rets, benchmark_sr=0.0, confidence=0.95, ann_factor=252)
    alpha_df = metrics_engine.alpha()
    beta_df = metrics_engine.beta()

    perf_table = pd.DataFrame(
        {
            "CAGR": metrics_engine.annualized_return(),
            "AnnVol": metrics_engine.annualized_vol(),
            "Sharpe": sharpes,
            "Sortino": metrics_engine.sortino_ratio(),
            "Calmar": metrics_engine.calmar_ratio(),
            "Omega": metrics_engine.omega_ratio(),
            "MaxDD": metrics_engine.max_drawdown(),
            "CDaR(95%)": metrics_engine.conditional_drawdown_risk(),
            "ProfitFactor": metrics_engine.profit_factor(),
            "PayoffRatio": metrics_engine.payoff_ratio(),
            "WinRate": metrics_engine.winning_percentage(),
            "TailRatio": metrics_engine.tail_ratio(),
            "Alpha": alpha_df["alpha"],
            "Beta": beta_df["beta"],
            "AppraisalRatio": metrics_engine.appraisal_ratio(),
            "PSR(0)": metrics_engine.probabilistic_sharpe_ratio(benchmark_sr=0.0),
            f"DSR(N={n_trials})": metrics_engine.deflated_sharpe_ratio(n_trials=n_trials, sr_std=sr_disp),
            "MinTRL(Days)": min_trl,
        }
    )
    perf_table[f"TotalTCost({mkt.currency_symbol})"] = [
        bt_outputs["engine_summaries"].get(col, {}).get("total_tcost_dollars", 0.0) for col in perf_table.index
    ]

    # CSCV Probability of Backtest Overfitting (PBO) & Romano-Wolf (2005, 2016) Stepdown FWER / BHY FDR
    pbo_stats = probability_of_backtest_overfitting(ret_mat, n_splits=8, ann_factor=252)
    rw_table = romano_wolf_stepdown(
        ret_mat, benchmark_sr=0.0, n_boot=300, block_mean_len=10, ann_factor=252, random_state=42
    )

    # Multi-Factor Return & Exact Euler Variance Attribution against 5 Equity Style ETF spreads (MKT_RF, SMB, HML, MOM, BAB)
    common_dts = ret_mat.index.intersection(factor_bench.index)
    five_factors = factor_bench.loc[common_dts, ["MKT_RF", "SMB", "HML", "MOM", "BAB"]]
    selected_strats = [
        "EqualWeighted",
        "MinVol(Gerber)",
        "CDaR(Mean-95%)",
        "BlackLitterman(IC)",
        "MVO(LongOnly-IC)",
        "MVO(MktNeutral-LS)",
    ]
    perf_attr_obj = Performance(
        returns=ret_mat.loc[common_dts, selected_strats],
        risk_free_rate=rf_aligned.loc[common_dts],
        factor_returns=five_factors,
        ret_type="simple",
        ann_factor=252,
    )
    factor_exposures = perf_attr_obj.compute_factor_exposure(factors_are_excess=True)
    risk_return_attr = perf_attr_obj.risk_return_attribution(factors_are_excess=True)

    # Cross-Sectional Econometrics: Pooled Date-Clustered OLS & Fama-MacBeth (Intercept + Newey-West HAC SEs)
    cs_panel = (
        df.loc[df.index.get_level_values(0) >= pd.Timestamp(eval_start), ["fwd_ret_5", *sleeve_cols]]
        .dropna()
        .copy()
    )
    n_cs_tickers = int(cs_panel.index.get_level_values(1).nunique())
    fm_min_obs = min(12, max(len(sleeve_cols) + 2, n_cs_tickers - 2))
    fm_cs = FactorModel(cs_panel[["fwd_ret_5"]], cs_panel[sleeve_cols], strategy="cs", normalize=False)
    pooled_cs = fm_cs.pooled_regression()
    fama_macbeth_cs = fm_cs.fama_macbeth_regression(min_obs=fm_min_obs, multivariate=True, add_intercept=True)

    return {
        "performance_table": perf_table,
        "pbo_stats": pbo_stats,
        "romano_wolf_table": rw_table,
        "factor_exposures": factor_exposures,
        "risk_return_attribution": risk_return_attr,
        "pooled_regression_cs": pooled_cs,
        "fama_macbeth_cs": fama_macbeth_cs,
    }


# ---------------------------------------------------------------------------
# Stage 10: Headless Publication-Quality Visualizations
# ---------------------------------------------------------------------------


def run_visualization_stage(
    df: pd.DataFrame,
    stage4: Dict[str, Any],
    stage7: Dict[str, Any],
    stage8: Dict[str, Any],
    stage9: Dict[str, Any],
    spy_ret: pd.Series,
    output_dir: str,
    market: Union[str, EquityMarket, None] = None,
) -> List[str]:
    """Generates and saves 20 FactorLab charts headlessly using Matplotlib Agg (19 when Stage 7 fitted no factor risk model)."""
    mkt = get_market(market)
    bench_label, money = mkt.benchmark_label, mkt.currency_symbol
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    ret_mat = stage8["returns_matrix"]
    spy_sub = spy_ret.reindex(ret_mat.index).fillna(0.0).rename(bench_label)
    wealth_df = pd.concat(
        [
            (
                1.0
                + ret_mat[
                    [
                        "EqualWeighted",
                        "MinVol(Gerber)",
                        "CDaR(Mean-95%)",
                        "BlackLitterman(IC)",
                        "MVO(LongOnly-IC)",
                        "MVO(MktNeutral-LS)",
                    ]
                ]
            ).cumprod(),
            (1.0 + spy_sub).cumprod(),
        ],
        axis=1,
    )

    # 1. Cumulative Wealth Curves vs the benchmark fund (SPY in the US)
    fig1, _ = plot_series(
        wealth_df,
        title=f"FactorLab {mkt.region} Equities End-to-End Backtest (Net of Composite Costs)",
        subtitle=f"Growth of {money}1.00 vs {bench_label} Benchmark (yfinance Live Data)",
        y_label=f"Cumulative Wealth ({money})",
        source="Yahoo Finance (yfinance) & FactorLab BacktestEngine",
    )
    p1 = str(out_path / ("01_equity_curves_vs_spy.png" if mkt.key == "us" else "01_equity_curves_vs_benchmark.png"))
    fig1.savefig(p1, dpi=140, bbox_inches="tight")
    saved_files.append(p1)

    # 2. Monthly Returns Heatmap for Bayesian Black-Litterman Active Strategy
    fig2, _ = monthly_returns_heatmap(
        ret_mat["BlackLitterman(IC)"],
        series="BlackLitterman(IC)",
        ret_type="simple",
        logo=False,
    )
    p2 = str(out_path / "02_mvo_monthly_returns_heatmap.png")
    fig2.savefig(p2, dpi=140, bbox_inches="tight")
    saved_files.append(p2)

    # 3. Sleeve & Composite 21-Day Rank ICIR Bar Chart
    icir_s = stage4["ic_table"][["icir"]].rename(columns={"icir": "ICIR (h=21d)"})
    fig3, _ = plot_bar(
        icir_s,
        axis="vertical",
        title=f"{mkt.region} Equity Multi-Factor Sleeve & Composite Rank ICIR",
        subtitle="21-Day Forward Cross-Sectional Excess Returns (Newey-West Scaled)",
        y_label="Annualized ICIR",
        source="FactorLab Factor Analysis",
    )
    p3 = str(out_path / "03_factor_sleeve_icir_bars.png")
    fig3.savefig(p3, dpi=140, bbox_inches="tight")
    saved_files.append(p3)

    # 4. Ledoit-Wolf (2022) QIS Shrinkage Equity Correlation Heatmap (top 10 equities for readability)
    corr_10 = stage7["qis_correlation"].iloc[:10, :10]
    fig4, _ = plot_heatmap(
        corr_10,
        title="Ledoit-Wolf (2022) QIS Shrinkage Correlation Matrix",
        subtitle="Multi-Sector S&P 500 Leaders" if mkt.key == "us" else mkt.name,
    )
    p4 = str(out_path / "04_qis_correlation_heatmap.png")
    fig4.savefig(p4, dpi=140, bbox_inches="tight")
    saved_files.append(p4)

    # 5. Cross-Sectional Signal vs Next-Month Excess Return Scatter (Stock-Level Mean Profile)
    scat_df = (
        df[["composite_alpha", "fwd_ret_21_excess"]]
        .dropna()
        .groupby(level=1)
        .mean()
        .rename(columns={"composite_alpha": "Mean_Composite_Alpha", "fwd_ret_21_excess": "Mean_21d_Excess_Return"})
    )
    fig5, _ = plot_scatter(
        scat_df,
        x="Mean_Composite_Alpha",
        y="Mean_21d_Excess_Return",
        fit=True,
        fit_method="linear",
        title="Cross-Sectional Composite Alpha vs Realized 21-Day Excess Return",
        subtitle=f"Ticker-Level Average Across {len(scat_df)} Multi-Sector {mkt.region} Large-Cap Equities",
    )
    p5 = str(out_path / "05_alpha_vs_excess_return_scatter.png")
    fig5.savefig(p5, dpi=140, bbox_inches="tight")
    saved_files.append(p5)

    # 6. Formatted Summary Table Plot
    tbl_disp = stage9["performance_table"][["CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "PSR(0)"]].round(3)
    fig6, _ = plot_table(
        tbl_disp,
        title="Multi-Optimizer Performance Tear-Sheet (Net of Costs)",
        subtitle=f"Evaluated vs {bench_label} & {mkt.risk_free_label}",
    )
    p6 = str(out_path / "06_optimizer_summary_table.png")
    fig6.savefig(p6, dpi=140, bbox_inches="tight")
    saved_files.append(p6)
    plt.close("all")

    # 7-19. Research charts (factorlab.visualization.research): risk, signal quality, positions and regime
    def _save(fig, name: str) -> None:
        path = str(out_path / name)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        saved_files.append(path)

    focus = "BlackLitterman(IC)"
    compare = pd.concat([ret_mat[["EqualWeighted", "MinVol(Gerber)", focus, "MVO(LongOnly-IC)"]], spy_sub], axis=1)
    source = "FactorLab BacktestEngine, net of costs"
    _save(plot_drawdown(compare, source=source)[0], "07_drawdowns.png")
    _save(plot_rolling_sharpe(compare[[focus, "EqualWeighted", bench_label]], window=126, source=source)[0], "08_rolling_sharpe.png")
    _save(plot_return_distribution(ret_mat[focus], title=f"Daily returns of {focus}", source=source)[0], "09_return_distribution.png")
    _save(plot_strategy_tearsheet(ret_mat[focus], benchmark=spy_sub, source=source)[0], "10_strategy_tearsheet.png")

    panel_dates = df.index.get_level_values(0)
    evaluated = df[panel_dates >= ret_mat.index[0]]
    composite_ic = compute_ic(evaluated["composite_alpha"], evaluated["fwd_ret_21"], method="spearman").dropna()
    _save(plot_ic_series(composite_ic.rename("composite_alpha"), window=63)[0], "11_composite_ic_series.png")
    decay = ic_decay(evaluated["composite_alpha"], evaluated["ret"], horizons=(1, 5, 10, 21, 63))
    half_width = 1.96 * (decay["mean_ic"] / decay["t_stat"]).abs()
    decay_band = pd.DataFrame({"mean_ic": decay["mean_ic"], "lower": decay["mean_ic"] - half_width, "upper": decay["mean_ic"] + half_width})
    _save(plot_ic_decay(decay_band.dropna())[0], "12_composite_ic_decay.png")
    # The sort returns one column per quintile (1 = lowest score) plus the high-minus-low spread; keep the quintiles.
    sorted_rets = stage4["single_sort_rets"]
    quintile_cols = [c for c in sorted_rets.columns if isinstance(c, (int, np.integer))]
    if len(quintile_cols) >= 2:
        quintiles = sorted_rets[quintile_cols].set_axis([f"Q{int(c)}" for c in quintile_cols], axis=1)
        _save(plot_quantile_returns(quintiles.dropna(how="all"), period_label="day",
                                    title="Returns by composite-alpha quintile")[0], "13_quintile_returns.png")

    tested = [c for c in dict.fromkeys([*FACTOR_ALIASES, *[c for c in df.columns if c.startswith("sleeve_") and not c.endswith("_orth")],
                                       "composite_alpha", "blended_alpha", "signal"]) if c in df.columns]
    evidence = factor_evidence(df[tested], df["fwd_ret_21"], horizon=21)
    _save(plot_factor_evidence(evidence, max_rows=30, source="21-day rank IC, Newey-West t-statistics, Benjamini-Yekutieli FDR 10%")[0],
          "14_factor_evidence.png")
    sleeves = [c for c in df.columns if c.startswith("sleeve_") and not c.endswith("_orth")]
    snapshot = signal_snapshot(df["composite_alpha"], components=df[sleeves])
    heat = snapshot[["score", *sleeves]].rename(columns={"score": "composite", **{c: c.replace("sleeve_", "") for c in sleeves}})
    _save(plot_signal_heatmap(heat, sort_by="composite", subtitle=f"Cross-sectional scores on {snapshot.attrs['as_of']}; blue is positive, red is negative")[0],
          "15_signal_heatmap.png")

    weights = stage8.get("weights", {}).get(focus)
    if weights is not None and not weights.empty:
        _save(plot_weights_history(weights, title=f"Holdings of {focus} through time")[0], "16_weights_history.png")
        latest = weights.iloc[-1].reindex(stage7["qis_correlation"].index).fillna(0.0)
        cov = RiskMetrics.ledoit_wolf(df["ret"].unstack("ticker").dropna(how="any").iloc[-252:])
        cov = cov.reindex(index=latest.index, columns=latest.index)
        contributions = (latest * (cov @ latest))[latest.abs() > 1e-3]  # holdings above 0.1% of capital
        if float(contributions.sum()) > 0.0:
            _save(plot_risk_contributions(contributions,
                                          subtitle=f"Share of the variance of {focus}'s latest holdings")[0], "17_risk_contributions.png")
    _save(plot_correlation_matrix(stage7["qis_correlation"], title="Correlation matrix (Ledoit-Wolf QIS shrinkage)")[0], "18_clustered_correlation.png")

    regimes = stage7["sjm_online_regimes"]
    market_curve = (1.0 + spy_ret.dropna()).cumprod().rename(bench_label)
    market_vol = (spy_ret.rolling(21).std() * np.sqrt(252.0)).dropna()
    _save(plot_regime_timeline(market_curve.loc[regimes.index[0]:], regimes["bull_prob"] < 0.5, indicator=market_vol.loc[regimes.index[0]:],
                               indicator_label=f"{bench_label} 21-day volatility",
                               subtitle=f"Online statistical jump model on {bench_label} returns")[0],
          "19_market_regime.png")

    # 20. Predicted risk of the signal's long-short portfolio, factor by factor (the structural risk model of Stage 7)
    risk = stage7.get("factor_risk_model") or {}
    by_factor = risk.get("risk_by_factor")
    if by_factor is not None and not by_factor.empty:
        held = next((name for name in by_factor.columns if name.startswith("Long-short")), by_factor.columns[0])
        shares = by_factor[held].rename(lambda name: str(name).replace("_", " ").capitalize() if str(name).islower() else str(name))
        predicted = float(risk["risk_decomposition"].loc[held, "predicted_vol"])
        whose = "signal's long-short portfolio" if held.startswith("Long-short") else held[:1].lower() + held[1:]
        _save(plot_risk_contributions(
            shares,
            title=f"Predicted risk of the {whose}, by factor",
            subtitle=f"Share of the variance the factor risk model predicts on {risk['structure']['as_of']:%Y-%m-%d} "
                     f"({predicted:.1%} a year); a negative share offsets other risk",
            source=f"factorlab.risk.FactorRiskModel ({_risk_model_factors(risk['structure'])})",
        )[0], "20_factor_risk_sources.png")

    plt.close("all")
    return saved_files


# ---------------------------------------------------------------------------
# Stage 11: Daily Signal Monitor ("what is new today") & Self-Contained HTML Report
# ---------------------------------------------------------------------------

SLEEVE_LABELS = {
    "sleeve_momentum": "Momentum",
    "sleeve_value": "Value",
    "sleeve_carry": "Carry",
    "sleeve_quality": "Quality",
    "sleeve_low_risk": "Low risk",
    "sleeve_reversal": "Reversal",
    "composite_alpha": "Composite alpha",
    "blended_alpha": "Blended alpha",
    "signal": "Traded signal",
}


def carry_scores_over_closed_exchanges(df: pd.DataFrame, columns: List[str], limit: int = 3) -> Tuple[pd.DataFrame, pd.MultiIndex]:
    """
    Gives a stock whose exchange was closed on a trading day the scores of its latest bar.

    In a market spread over several exchanges some stocks have no bar on some days (Milan on 15 August,
    Helsinki on 6 December). Left alone they drop out of that day's ranking and come back the next day,
    which a daily report would announce as news. This adds a row for each such (date, ticker) with
    `columns` carried forward by at most `limit` trading days and every other column NaN, so no return
    is invented and the factor tests see nothing new. A stock that stopped trading for good is carried
    for `limit` days and then leaves.

    Returns the extended frame and the index of the rows that were added.
    """
    dates = df.index.get_level_values(0).unique().sort_values()
    tickers = df.index.get_level_values(1).unique()
    full = pd.MultiIndex.from_product([dates, tickers], names=df.index.names)
    absent = full.difference(df.index)
    if len(absent) == 0:
        return df, absent
    carried = df[columns].reindex(full).groupby(level=1).ffill(limit=int(limit)).loc[absent].dropna(how="all")
    if carried.empty:
        return df, carried.index
    return pd.concat([df, carried.reindex(columns=df.columns)]).sort_index(), carried.index


def run_signal_monitor_stage(
    df: pd.DataFrame,
    sleeve_cols: List[str],
    stage7: Dict[str, Any],
    spy_ret: pd.Series,
    report_dir: str,
    data_notes: Optional[Dict[str, Any]] = None,
    score: str = "composite_alpha",
    horizon: int = 21,
    run_date: Optional[str] = None,
    as_of: Optional[str] = None,
    market: Union[str, EquityMarket, None] = None,
) -> Dict[str, Any]:
    """
    Tests every factor against realised `horizon`-day returns, ranks the stocks on `score` for the latest
    date, compares both with the previous run stored in `report_dir`, and writes the HTML report.

    Run it once a day: the state file in `report_dir` is what lets the next run say what is new.
    `as_of` replays an earlier day: rows after it, and returns that had not been realised by then, are ignored.
    Keep one `report_dir` per market: the state file holds the names and factors of the market it was written for.
    """
    notes = dict(data_notes or {})
    mkt = get_market(market if market is not None else notes.get("market"))
    bench_label = mkt.benchmark_label
    tested = [c for c in dict.fromkeys([*FACTOR_ALIASES, *sleeve_cols, "composite_alpha", "blended_alpha", "signal"]) if c in df.columns]
    target = f"fwd_ret_{int(horizon)}"
    if target not in df.columns:
        raise ValueError(f"The panel has no '{target}' column; Stage 4 computes forward returns for 1, 5 and 21 days.")
    if score not in tested:
        raise ValueError(f"score must be one of the tested columns, e.g. composite_alpha, blended_alpha or signal; got '{score}'.")

    alerts, remarks = [], []
    if notes.get("simulated"):
        alerts.append("SIMULATED DATA: prices and fundamentals come from the offline market simulator, not from the market.")
    audit = notes.get("survivorship")
    if audit is not None and audit.severity != "none":
        # The index wording is only true when the run used the market's own member list
        if not mkt.members_as_of or "members on" not in str(notes.get("universe", "")):
            alerts.append(
                "Survivor-only universe: the tickers are a fixed list of companies chosen today, so the evidence below "
                "flatters every factor. Treat it as a demonstration until the universe is point-in-time."
            )
        else:
            alerts.append(
                f"Survivor-only universe: the stocks are the {bench_label} members on {mkt.members_as_of}, applied to "
                f"the whole history. Companies that left the index before that date are missing, so the evidence below "
                f"flatters every factor. Treat it as a demonstration until the universe is point-in-time."
            )
    n_names = df.index.get_level_values(1).nunique()
    remarks.append(f"{n_names} stocks. With so few names each day's IC is noisy, so only strong and persistent effects can pass.")
    remarks.append(f"Fundamentals: {fundamentals_label(notes.get('fundamentals_source', 'yfinance'), mkt)}.")
    if mkt.key != "us":
        remarks.append(
            f"Market: {mkt.name}, prices in {mkt.currency}. Benchmark: {bench_label} ({mkt.benchmark}). "
            f"Risk-free rate: {notes.get('risk_free_source') or mkt.risk_free_label}."
        )
        if notes.get("accounts_converted"):
            names = ", ".join(f"{sym} ({cur})" for sym, cur in sorted(notes["accounts_converted"].items()))
            remarks.append(f"Accounts stated in another currency are converted to {mkt.currency} at the day's exchange rate: {names}.")
        calendar = notes.get("calendar") or {}
        if calendar.get("thin_days_dropped"):
            remarks.append(
                f"Trading days: {calendar.get('rule', '')}. {calendar['thin_days_dropped']} days on which fewer exchanges "
                f"were open are left out (latest: {', '.join(calendar.get('last_thin_days', []))}); the next bar carries their move."
            )
    if notes.get("large_moves"):
        remarks.append("One-day moves above 40%, worth a look for bad ticks: " + ", ".join(notes["large_moves"]) + ".")
    no_risk_model = (stage7.get("factor_risk_model") or {}).get("skipped")
    if no_risk_model:
        remarks.append(f"No risk section: the factor risk model was not fitted. {no_risk_model}")

    regimes = stage7["sjm_online_regimes"]
    stress = regimes["bull_prob"] < 0.5
    state_path = Path(report_dir) / "signal_state.json"
    base_df = df.loc[df.index.get_level_values(0) <= pd.Timestamp(as_of)] if as_of is not None else df
    if base_df.empty:
        raise ValueError(f"No panel rows on or before as_of={as_of!r}.")
    latest_date = base_df.index.get_level_values(0).max()

    # Several exchanges, several holiday calendars: a stock without a bar keeps its latest scores
    report_df = base_df
    if mkt.calendar_min_share is not None:
        report_df, carried = carry_scores_over_closed_exchanges(base_df, tested)
        today_carried = sorted(carried.get_level_values(1)[carried.get_level_values(0) == latest_date]) if len(carried) else []
        if today_carried:
            closed = sorted({mkt.exchange_of(sym) or sym for sym in today_carried})
            remarks.append(
                f"No bar on {latest_date:%Y-%m-%d} for {len(today_carried)} stocks ({', '.join(today_carried)}): "
                f"{', '.join(closed)} did not trade. They keep the scores of their latest bar."
            )
    report = build_signal_report(
        report_df[tested],
        report_df[target],
        score=score,
        horizon=int(horizon),
        components=[c for c in sleeve_cols if c != score],
        previous=previous_summary(load_signal_state(state_path), as_of=latest_date),
        regime=stress,
        regime_labels={False: "calm", True: "stress"},
        as_of=as_of,
        run_date=run_date or as_of,
        notes=remarks,
        alerts=alerts,
        risk_model=(stage7.get("factor_risk_model") or {}).get("model"),
        risk_source_names=RISK_GROUP_LABELS,
    )

    # A simple way to trade the score, net of costs: top quintile minus bottom quintile, held 21 days in
    # overlapping cohorts, traded one bar after the signal, 10 bps one way.
    portfolio = net_factor_returns(report_df[score], report_df["ret"], quantiles=5, cost_bps=10.0, holding_period=int(horizon), lag=1)
    market_curve = (1.0 + spy_ret.dropna()).cumprod().rename(bench_label)
    market_vol = (spy_ret.rolling(21).std() * np.sqrt(252.0)).dropna()
    paths = write_signal_report(
        report,
        report_dir,
        market=market_curve.loc[regimes.index[0]:],
        stress=stress,
        indicator=market_vol.loc[regimes.index[0]:],
        indicator_label=f"{bench_label} 21-day volatility",
        strategy_returns=portfolio["net_series"].dropna().rename(f"{SLEEVE_LABELS.get(score, score)} long-short"),
        benchmark_returns=spy_ret.rename(bench_label),
        title="FactorLab daily signal report" + ("" if mkt.key == "us" else f": {mkt.region}")
        + (" (simulated data)" if notes.get("simulated") else ""),
        labels=SLEEVE_LABELS,
    )
    plt.close("all")
    return {"report": report, "paths": {k: str(v) for k, v in paths.items()}, "signal_portfolio": portfolio}


def offline_market(market: Union[str, EquityMarket, None] = None, seed: int = 0, today: Optional[str] = None, **simulation) -> SyntheticYahoo:
    """
    A simulated stand-in for Yahoo Finance shaped like `market`: its sectors, and for a market spread over
    several exchanges the days on which only some of them are closed. Not market data.
    """
    mkt = get_market(market)
    if mkt.exchanges and "holidays" not in simulation:
        simulation["holidays"] = eurozone_exchange_holidays("2015-01-01", today)
    simulation.setdefault("sectors", dict(mkt.sectors))
    return SyntheticYahoo(seed=seed, today=today, **simulation)


# ---------------------------------------------------------------------------
# Master End-to-End Orchestrator & Console Report
# ---------------------------------------------------------------------------


def run_end_to_end_yfinance_showcase(
    equities: Optional[Tuple[str, ...]] = None,
    start: str = "2022-06-01",
    eval_start: str = "2024-01-02",
    end: Optional[str] = None,
    output_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    verbose: bool = True,
    fundamentals: str = "auto",
    edgar: Optional[EdgarClient] = None,
    yf_module: Any = None,
    as_of: Optional[str] = None,
    refresh: bool = False,
    on_bias: str = "warn",
    report_dir: Optional[str] = None,
    score: str = "composite_alpha",
    daily: bool = False,
    market: Union[str, EquityMarket, None] = None,
    ecb: Optional[EcbClient] = None,
) -> Dict[str, Any]:
    """
    Executes the FactorLab Equities & ETF `yfinance` end-to-end workflow on one market: the US (default)
    or `market="eurozone"`.

    `end=None` (default) runs up to and including today. See `fetch_yfinance_equities_and_macro_factors`
    for `equities`, `market`, `fundamentals`, `edgar`, `ecb`, `yf_module` (pass `SyntheticYahoo()` to run
    offline on simulated data), `as_of`, `refresh` and `on_bias`.

    `report_dir` adds Stage 11: the daily signal report (`latest.html`, `whats_new.md`, `latest.json`) and
    the state file that lets the next run say what changed. `score` is the column the stocks are ranked on.
    `daily=True` runs only what that report needs (Stages 1-5, 7 and 11; about half a minute for 20 stocks)
    and skips machine learning, the optimizer backtests and the chart gallery. The default `report_dir`
    of a daily run is `factorlab_reports` for the US and `factorlab_reports_<market>` otherwise, because
    each market needs its own history.
    """
    mkt = get_market(market)
    bench_label, money = mkt.benchmark_label, mkt.currency_symbol
    if daily and report_dir is None:
        report_dir = "factorlab_reports" if mkt.key == "us" else f"factorlab_reports_{mkt.key}"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

        # Stage 1
        panel, factor_bench, spy_ret, rf_annual = fetch_yfinance_equities_and_macro_factors(
            equities=equities, start=start, end=end, cache_dir=cache_dir, fundamentals=fundamentals,
            edgar=edgar, yf_module=yf_module, as_of=as_of, refresh=refresh, on_bias=on_bias, market=mkt, ecb=ecb,
        )
        data_notes = dict(panel.attrs)
        n_dates = panel.index.get_level_values(0).nunique()
        n_tickers = panel.index.get_level_values(1).nunique()
        if verbose:
            simulated = bool(data_notes.get("simulated"))
            print("=" * 96)
            print(
                f"FACTORLAB END-TO-END {mkt.region.upper()} EQUITIES & STYLE ETF SHOWCASE "
                + ("(SIMULATED DATA - NOT MARKET PRICES)" if simulated else "(LIVE DATA VIA YFINANCE)")
            )
            print("=" * 96)
            calendar = data_notes.get("calendar") or {}
            print(
                f"[Stage 1] Loaded {n_tickers} {mkt.region} Large-Cap Equities ({n_dates} "
                f"{'NYSE' if mkt.key == 'us' else 'trading'} days: "
                f"{panel.index.get_level_values(0).min().date()} -> {panel.index.get_level_values(0).max().date()})"
            )
            if mkt.key == "us":
                print(
                    f"          + 7 Traded Style/Macro ETFs {list(factor_bench.columns)} "
                    f"+ 13W US T-Bill (^IRX mean yield = {rf_annual.mean() * 100:.2f}%)"
                )
            else:
                print(
                    f"          + {len(mkt.style_funds)} Traded Style/Macro ETFs behind {list(factor_bench.columns)}, "
                    f"benchmark {bench_label} ({mkt.benchmark})"
                )
                print(
                    f"          Risk-free rate: {data_notes.get('risk_free_source') or mkt.risk_free_label} "
                    f"(mean {rf_annual.mean() * 100:.2f}%, latest {rf_annual.iloc[-1] * 100:.2f}%)"
                )
                print(
                    f"          Calendar: {calendar.get('rule', 'benchmark days')}; {calendar.get('missing_bars', 0)} bars missing "
                    f"where one exchange was closed; {calendar.get('thin_days_dropped', 0)} days left out because few exchanges were open"
                )
                if data_notes.get("accounts_converted"):
                    print(f"          Accounts converted to {mkt.currency}: {data_notes['accounts_converted']}")
            cap_cover = float(panel["mkt_cap"].notna().mean())
            print(
                f"          Fundamentals: {fundamentals_label(data_notes.get('fundamentals_source', 'yfinance'), mkt)} "
                f"(market cap known on {cap_cover:.0%} of rows; unknown values stay NaN)"
            )
            audit = data_notes.get("survivorship")
            if audit is not None and audit.severity != "none":
                listed = f"the {bench_label} members on {mkt.members_as_of}" if mkt.key != "us" and mkt.members_as_of else "a fixed list of companies chosen today"
                print(f"          Survivorship audit: {audit.severity.upper()} - the universe is {listed}, "
                      f"so results flatter the strategy. Treat them as a demonstration.")

        # Stage 2
        df_feat, stage2 = run_core_and_feature_engineering_stage(panel, market=mkt)
        if verbose:
            print(
                f"\n[Stage 2] Core Pipeline & Features: {stage2['n_pipeline_cols']} engineered columns | "
                f"RollingTransform(R2PCA) Train->OOS max diff = {stage2['r2pca_oos_max_diff']:.2e}"
            )

        # Stage 3
        df_fac, sleeve_cols = run_alpha_factor_library_stage(df_feat)
        if verbose:
            print(
                f"[Stage 3] Alpha Factor Library: computed 40 factors across all 9 non-crypto families "
                f"& Lowdin-orthogonalized {len(sleeve_cols)} style sleeves"
            )

        # Stage 4
        df_tgt, stage4 = run_factor_analysis_and_portfolio_sorts_stage(df_fac, sleeve_cols, factor_bench, eval_start)
        if verbose:
            print("\n[Stage 4] 21-Day Forward Cross-Sectional Rank IC Summary (Newey-West Bartlett HAC, h=21):")
            print(stage4["ic_table"][["mean_ic", "std_ic", "icir", "t_stat", "hit_rate", "n_obs"]].round(4).to_string())
            sp = stage4["tear_sheet"]["spread_stats"]
            print(
                f"          Composite Alpha Q5-Q1 Spread: Mean = {sp['mean_spread'] * 100:+.2f}% / 21d | "
                f"NW t-stat = {sp['spread_t_stat']:+.2f} | Mean Rank Autorr = {stage4['tear_sheet']['mean_autocorrelation']:.3f}"
            )
            print(
                f"          Fama-French 2x3 Conditional Double Sort (Size x Momentum) Net Sharpe Ratios:\n"
                f"          {stage4['double_sort_sharpes'].round(3).to_dict()}"
            )

        # Stage 5
        df_sig, stage5 = run_signals_stage(df_tgt, sleeve_cols=sleeve_cols)
        if verbose:
            print(
                f"\n[Stage 5] Signals, Horizon-Purged OptimalICFactorCombiner & Antonacci Dual Momentum constructed | "
                f"Cross-Sleeve Spearman Signal Corr range: "
                f"[{stage5['signal_correlation'].to_numpy().min():.3f}, 1.000]"
            )

        # Stage 6
        stage6 = None if daily else run_learning_and_econometrics_stage(df_sig, sleeve_cols, factor_bench, eval_start, market=mkt)
        if verbose and stage6 is not None:
            print(
                f"\n[Stage 6] Leakage-Free ML & Econometrics:"
                f"\n          PurgedKFold (5-fold, 2% embargo, h=21) OOS Mean Rank IC = {stage6['purged_kfold_mean_oos_ic']:+.4f}"
                f"\n          CPCV (6 splits, k=2) = {stage6['cpcv_n_splits']} purged splits reconstructing {stage6['cpcv_n_paths']} OOS paths"
                f"\n          IPCA (K=3, Kelly-Pruitt-Su 2019): Total R2 = {stage6['ipca_total_r2']:.4f}, "
                f"Pred R2 = {stage6['ipca_pred_r2']:+.4f} ({stage6['ipca_rolling_preds']} walk-forward forecasts)"
                f"\n          RFF Ridge (P=256, Kelly-Malamud-Zhou 2024): Complexity P/N = {stage6['rff_complexity_ratio']:.3f} "
                f"({stage6['rff_rolling_preds']} walk-forward forecasts)"
                f"\n          PPCA 3-Factor Total Explained Variance Ratio = {float(np.sum(stage6['ppca_expl_var_ratio'])):.2%}"
                f"\n          SPCA Live Unlabeled Tail Forecast = {stage6['spca_live_tail_pred']:+.5f} | "
                f"Triple-Barrier Logistic OOS ROC-AUC = {stage6['classification_roc_auc']:.3f}"
            )

        # Stage 7
        stage7 = run_risk_and_turbulence_stage(df_sig, eval_start, spy_ret=spy_ret)
        # The factor risk model: its forecasts are scored in the full run; the daily run needs today's risk only.
        # Where exchanges close on different days, a stock without a bar keeps its place in the model for the
        # three bars for which the report carries its scores and the backtests hold its position.
        try:
            risk_model = run_factor_risk_model_stage(
                df_sig, eval_start, score=score if score in df_sig.columns else "composite_alpha", scorecard=not daily,
                holiday_bars=3 if mkt.calendar_min_share is not None else 0,
            )
        except Exception as exc:
            if not daily:
                raise
            # A daily job must not lose its report to this stage: the report is written without the risk section
            warnings.warn(
                f"The factor risk model stage failed and is left out of today's report ({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel=2,
            )
            risk_model = {"skipped": f"The stage failed ({type(exc).__name__}: {exc})."}
        stage7["factor_risk_model"] = risk_model
        if risk_model.get("covariance_row") is not None:
            stage7["covariance_comparison"] = pd.concat(
                [stage7["covariance_comparison"], pd.DataFrame([risk_model["covariance_row"]]).set_index("Estimator")]
            )
        if verbose:
            print("\n[Stage 7] Risk Covariance Shrinkage, Gerber Co-Movement & MP Denoising (CondNumber & OOS GMV AnnVol):")
            print(stage7["covariance_comparison"].round(4).to_string())
            tb_last = stage7["turbulence_panel"].iloc[-1]
            sjm_last = stage7["sjm_online_regimes"].iloc[-1]
            print(
                f"          Latest Causal Rolling Turbulence = {tb_last['turbulence']:.3f} "
                f"(CorrSurprise = {tb_last['correlation_surprise']:.3f}, MagSurprise = {tb_last['magnitude_surprise']:.3f})"
            )
            print(
                f"          Latest Online Statistical Jump Model {bench_label} Regime: state = {int(sjm_last['regime_state'])} "
                f"(BullProb = {sjm_last['bull_prob']:.3f}, TargetExposure = {sjm_last['regime_exposure']:.2f})"
            )
            print("\n".join(describe_factor_risk_model(risk_model)))

        # Stage 8
        stage8 = None if daily else run_backtesting_and_optimizers_stage(df_sig, eval_start=eval_start, market=mkt)
        if verbose and stage8 is not None:
            print(
                f"\n[Stage 8] Completed {stage8['returns_matrix'].shape[1]} Event-Driven BacktestEngine runs "
                f"(incl. CDaR, Black-Litterman & Gerber Min-Vol with Composite Transaction & Borrow Costs)"
            )
            if stage8.get("purchase_tax"):
                print(f"          Purchase taxes charged on {len(stage8['purchase_tax'])} stocks "
                      f"({min(stage8['purchase_tax'].values()):.1%} to {max(stage8['purchase_tax'].values()):.1%} of each buy)")

        # Stage 9
        stage9 = None if daily else run_analytics_attribution_and_sota_stage(
            df_sig, sleeve_cols, stage8, factor_bench, spy_ret, rf_annual, eval_start, market=mkt
        )
        if verbose and stage9 is not None:
            versus = "SPY & 3M T-Bill ^IRX" if mkt.key == "us" else f"{bench_label} & the {mkt.risk_free_label}"
            print(f"\n[Stage 9] Institutional Multi-Optimizer Tear-Sheet (Net of Costs, vs {versus}):")
            cols_show = [
                "CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "CDaR(95%)",
                "ProfitFactor", "AppraisalRatio", "Beta", "PSR(0)", f"DSR(N={stage8['returns_matrix'].shape[1]})", f"TotalTCost({money})",
            ]
            print(stage9["performance_table"][cols_show].round(4).to_string())
            print(
                f"\n          CSCV Probability of Backtest Overfitting (PBO, S=8) = {stage9['pbo_stats']['pbo']:.3f} "
                f"({stage9['pbo_stats']['n_combinations']} combinations)"
            )
            print("\n          Romano-Wolf (2005, 2016) Stationary Block-Bootstrap Stepdown FWER & HLZ BHY FDR Discovery Table:")
            print(stage9["romano_wolf_table"].round(4).to_string())
            print(f"\n          5-Factor {mkt.region} Equity Style Return & Exact Euler Variance Attribution (MKT_RF, SMB, HML, MOM, BAB):")
            print(stage9["risk_return_attribution"].round(4).to_string())
            print("\n          Fama-MacBeth Cross-Sectional Risk Premia (Intercept + Newey-West HAC SEs):")
            print(stage9["fama_macbeth_cs"].round(5).to_string())

        # Stage 10
        saved_charts: List[str] = []
        if not daily:
            default_charts = "factorlab_yfinance_showcase_charts" + ("" if mkt.key == "us" else f"_{mkt.key}")
            chart_dir = output_dir or str(Path("/tmp") / default_charts)
            saved_charts = run_visualization_stage(df_sig, stage4, stage7, stage8, stage9, spy_ret, chart_dir, market=mkt)
            if verbose:
                print(f"\n[Stage 10] Saved {len(saved_charts)} publication-quality charts to: {chart_dir}")
                for p in saved_charts:
                    print(f"           - {os.path.basename(p)}")

        # Stage 11
        stage11 = None
        if report_dir is not None:
            stage11 = run_signal_monitor_stage(
                df_sig, sleeve_cols, stage7, spy_ret, report_dir, data_notes=data_notes, score=score, run_date=as_of,
                market=mkt,
            )
            if verbose:
                print(f"\n[Stage 11] Daily signal report written to: {stage11['paths']['html']}\n")
                print(stage11["report"].to_markdown())
        if verbose:
            print("=" * 96)

    return {
        "market": mkt.key,
        "panel": df_sig,
        "data_notes": data_notes,
        "factor_bench": factor_bench,
        "spy_ret": spy_ret,            # daily return of the benchmark fund (SPY in the US)
        "benchmark_ret": spy_ret,
        "rf_annual": rf_annual,
        "stage2_core_features": stage2,
        "stage4_factor_analysis": stage4,
        "stage5_signals": stage5,
        "stage6_learning": stage6,
        "stage7_risk": stage7,
        "stage8_backtesting": stage8,
        "stage9_analytics": stage9,
        "stage10_charts": saved_charts,
        "stage11_signal_monitor": stage11,
    }


def main(argv: Optional[List[str]] = None, default_market: str = "us") -> None:
    parser = argparse.ArgumentParser(
        description="Comprehensive End-to-End FactorLab Equities & Macro/Style ETF Showcase (yfinance): US or Eurozone"
    )
    parser.add_argument(
        "--market", choices=("us", "eurozone"), default=default_market,
        help="us: 20 US large caps against SPY. eurozone: the 50 EURO STOXX 50 members in euro, with the euro "
        "short-term rate from the ECB.",
    )
    parser.add_argument("--start", type=str, default="2022-06-01", help="Warmup data start date (YYYY-MM-DD).")
    parser.add_argument("--eval-start", type=str, default="2024-01-02", help="Live OOS evaluation & backtest start date.")
    parser.add_argument("--end", type=str, default=None, help="Exclusive end date (YYYY-MM-DD). Default: through today.")
    parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers replacing the market's default list.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save generated PNG charts.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional directory to cache yfinance .csv.gz files.")
    parser.add_argument("--refresh", action="store_true", help="Ignore the cache and download again.")
    parser.add_argument(
        "--fundamentals", choices=("auto", "edgar", "yfinance"), default="auto",
        help="Fundamentals source. auto = SEC EDGAR when SEC_USER_AGENT is set (US only), Yahoo statements otherwise.",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Run on a simulated market (no network). The numbers are not market data.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the simulated market used by --offline.")
    parser.add_argument(
        "--daily", action="store_true",
        help="Daily run: data, factors, signals and the signal report only (about half a minute for 20 stocks). "
        "Run it once a day; each run compares itself with the previous one.",
    )
    parser.add_argument(
        "--report-dir", type=str, default=None,
        help="Directory for the daily signal report and its state file (default with --daily: ./factorlab_reports, "
        "or ./factorlab_reports_<market> for a market other than the US). One directory per market.",
    )
    parser.add_argument(
        "--score", type=str, default="composite_alpha",
        help="Column the stocks are ranked on in the signal report (composite_alpha, blended_alpha, signal or a factor).",
    )
    args = parser.parse_args(argv)

    market = get_market(args.market)
    equities = tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip()) if args.tickers else market.tickers
    run_end_to_end_yfinance_showcase(
        equities=equities,
        start=args.start,
        eval_start=args.eval_start,
        end=args.end,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        verbose=True,
        fundamentals=args.fundamentals,
        yf_module=offline_market(market, seed=args.seed) if args.offline else None,
        refresh=args.refresh,
        report_dir=args.report_dir,
        score=args.score,
        daily=args.daily,
        market=market,
    )


if __name__ == "__main__":
    main()
