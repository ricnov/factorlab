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
            Marchenko-Pastur Denoising, Causal Turbulence & Online Statistical Jump Model Regimes
  Stage 8 : Event-Driven Backtesting (`BacktestEngine` + Causal `month_end` `Rebalancer` + Composite Transaction Costs)
            across 15 FactorLab Optimizer Configurations (incl. CDaR, Black-Litterman & Gerber Min-Vol)
  Stage 9 : Institutional Analytics (`Metrics`, `PSR`, `DSR`, `MinTRL`, `PBO`, Romano-Wolf Stepdown FWER & BHY FDR),
            Euler Risk/Return Attribution & Fama-MacBeth
  Stage 10: Headless Visualizations: 19 charts (equity curves, drawdowns, rolling Sharpe, return distribution,
            strategy tear-sheet, IC series and decay, quintile returns, factor evidence, signal heatmap,
            holdings, risk contributions, clustered correlations, market regime)
  Stage 11: Daily Signal Monitor: every factor tested against realised returns with a multiple-testing
            correction, today's stock ranking, and what changed since the previous run, as one HTML report

Usage
-----
  python3 examples/equities_etf_end_to_end_yfinance.py
  python3 examples/equities_etf_end_to_end_yfinance.py --output-dir /tmp/factorlab_yf_report

  # Once a day: the signal report only (about half a minute). Open factorlab_reports/latest.html.
  python3 examples/equities_etf_end_to_end_yfinance.py --daily --report-dir factorlab_reports

  # Without a network connection, on a simulated market (the numbers are not market data).
  python3 examples/equities_etf_end_to_end_yfinance.py --daily --offline
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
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
from factorlab.data.sources import SEC_USER_AGENT_ENV, EdgarClient, SyntheticYahoo, market_cap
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
    previous_summary,
    qis_covariance,
    romano_wolf_stepdown,
    signal_snapshot,
    tail_dependence_matrix,
    write_signal_report,
)
from factorlab.risk import RiskMetrics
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
# Universe Definition: 20 Multi-Sector S&P 500 Equities + 7 US Style/Macro ETFs + 3M T-Bill
# ---------------------------------------------------------------------------

DEFAULT_US_EQUITIES: Tuple[str, ...] = (
    # Information Technology
    "AAPL", "MSFT", "NVDA",
    # Financials
    "JPM", "GS", "BAC",
    # Health Care
    "UNH", "JNJ", "LLY",
    # Consumer Discretionary & Staples
    "AMZN", "HD", "PG", "KO",
    # Industrials
    "CAT", "HON",
    # Energy
    "XOM", "CVX",
    # Communication Services
    "GOOGL", "META",
    # Utilities
    "NEE",
)

SECTOR_MAP: Dict[str, str] = {
    "AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech",
    "JPM": "Financials", "GS": "Financials", "BAC": "Financials",
    "UNH": "HealthCare", "JNJ": "HealthCare", "LLY": "HealthCare",
    "AMZN": "ConsDisc", "HD": "ConsDisc",
    "PG": "ConsStaples", "KO": "ConsStaples",
    "CAT": "Industrials", "HON": "Industrials",
    "XOM": "Energy", "CVX": "Energy",
    "GOOGL": "CommSvcs", "META": "CommSvcs",
    "NEE": "Utilities",
}

FACTOR_ETFS: Tuple[str, ...] = (
    "SPY",   # US Large-Cap Market Benchmark
    "IWM",   # US Small-Cap (SMB long leg vs SPY)
    "VLUE",  # MSCI USA Value (HML long leg vs SPY)
    "MTUM",  # MSCI USA Momentum (MOM long leg vs SPY)
    "QUAL",  # MSCI USA Quality (QMJ/RMW proxy vs SPY)
    "USMV",  # MSCI USA Minimum Volatility (BAB proxy vs SPY)
    "TLT",   # 20+ Year US Treasury Bond (Duration / Macro Term factor)
)

TBILL_TICKER: str = "^IRX"  # 13-Week US Treasury Bill annualized yield (%)

FUNDAMENTALS_LABEL: Dict[str, str] = {
    "edgar": "SEC EDGAR, keyed on filing date (point-in-time)",
    "yfinance": "Yahoo statements +60d lag (last four years only, as restated today; set SEC_USER_AGENT for EDGAR)",
}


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
    if quarterly_sum_k > 1 and len(s_fiscal) >= quarterly_sum_k:
        s_fiscal = s_fiscal.rolling(quarterly_sum_k, min_periods=quarterly_sum_k).sum().dropna()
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
) -> Dict[str, pd.Series]:
    """
    Fetches balance-sheet & income-statement fundamentals from `yfinance` with a +60d filing lag.

    This is the fallback used when SEC EDGAR is not configured. Two limits apply and both are
    reported by the caller: Yahoo serves only the last four fiscal years and five quarters, and
    the figures are as restated today, not as first filed.
    """
    shares_rows = ("Ordinary Shares Number", "Share Issued", "Common Stock")
    equity_rows = ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest")
    earnings_rows = (
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest",
        "Normalized Income",
    )
    revenue_rows = ("Operating Revenue", "Total Revenue", "Gross Profit", "Operating Income")

    try:
        tk = (yf_module or yf).Ticker(ticker)
        bs_a = tk.balance_sheet
        bs_q = tk.quarterly_balance_sheet
        inc_a = tk.income_stmt
        inc_q = tk.quarterly_income_stmt
    except Exception:
        empty = pd.Series(np.nan, index=trading_dates, dtype=float)
        return {"shares": empty, "book_equity": empty, "earnings": empty, "revenue": empty}

    lag = {"filing_lag_days": filing_lag_days}
    sh_a = _extract_pit_statement_series(bs_a, shares_rows, trading_dates, splits=splits, **lag)
    sh_q = _extract_pit_statement_series(bs_q, shares_rows, trading_dates, splits=splits, **lag)
    pit_shares = sh_q.combine_first(sh_a)

    be_a = _extract_pit_statement_series(bs_a, equity_rows, trading_dates, **lag)
    be_q = _extract_pit_statement_series(bs_q, equity_rows, trading_dates, **lag)
    pit_book = be_q.combine_first(be_a)

    ni_a = _extract_pit_statement_series(inc_a, earnings_rows, trading_dates, **lag)
    ni_q = _extract_pit_statement_series(inc_q, earnings_rows, trading_dates, quarterly_sum_k=4, **lag)
    pit_earn = ni_q.combine_first(ni_a)

    rev_a = _extract_pit_statement_series(inc_a, revenue_rows, trading_dates, **lag)
    rev_q = _extract_pit_statement_series(inc_q, revenue_rows, trading_dates, quarterly_sum_k=4, **lag)
    pit_rev = rev_q.combine_first(rev_a)

    return {
        "shares": pit_shares,
        "book_equity": pit_book,
        "earnings": pit_earn,
        "revenue": pit_rev,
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
    fields = ["shares_outstanding", "weighted_shares", "book_equity", "net_income", "revenue"]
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


def fetch_yfinance_equities_and_macro_factors(
    equities: Tuple[str, ...] = DEFAULT_US_EQUITIES,
    start: str = "2022-06-01",
    end: Optional[str] = None,
    filing_lag_days: int = 60,
    cache_dir: Optional[str] = None,
    fundamentals: str = "auto",
    edgar: Optional[EdgarClient] = None,
    yf_module: Any = None,
    as_of: Optional[str] = None,
    refresh: bool = False,
    on_bias: str = "warn",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Downloads US multi-sector equity OHLCV + cash dividends, traded US style/macro ETFs,
    13-week US Treasury Bill yields (`^IRX`) and point-in-time fundamentals.

    Parameters
    ----------
    end : str, optional
        Exclusive end date. `None` (default) runs up to and including today, so the script can be
        run every day without editing a date.
    cache_dir : str, optional
        Directory for the downloaded panel. A cached download is reused only if it answers the same
        request and was made today (or its window was already closed when it was made), so a run on
        the next day downloads fresh prices. `refresh=True` forces a new download.
    fundamentals : {"auto", "edgar", "yfinance"}
        `"edgar"` uses SEC EDGAR filings keyed on their filing date (point-in-time, full history).
        `"yfinance"` uses Yahoo's statements with a +`filing_lag_days` lag: only the last four years,
        and as restated today. `"auto"` uses EDGAR when `edgar` is passed or the `SEC_USER_AGENT`
        environment variable is set, and Yahoo otherwise.
    yf_module : object, optional
        A stand-in for the `yfinance` module, e.g. `SyntheticYahoo()` for an offline run on simulated
        data.
    as_of : str, optional
        The date to treat as "today" (default: the current date). Used for the default `end` and for
        deciding whether a cache is still current.
    on_bias : {"warn", "raise", "ignore"}
        What to do about survivorship bias in the universe. A fixed ticker list is always survivor-only.

    Returns
    -------
    panel, factor_bench, spy_ret, rf_annual
        `panel.attrs` records the data source, the fundamentals source and the survivorship audit.
        No fundamental figure is ever made up: where shares, book equity, earnings or revenue are
        unknown on a date they are NaN, and the factors built on them are NaN too.
    """
    if fundamentals not in ("auto", "edgar", "yfinance"):
        raise ValueError("fundamentals must be 'auto', 'edgar' or 'yfinance'.")
    source = yf_module or yf
    simulated = isinstance(source, SyntheticYahoo)
    if fundamentals == "auto":
        use_edgar = edgar is not None or (not simulated and bool(os.environ.get(SEC_USER_AGENT_ENV, "").strip()))
    else:
        use_edgar = fundamentals == "edgar"
    if use_edgar and simulated and edgar is None:
        raise ValueError("fundamentals='edgar' needs real companies; the simulated market has no SEC filings.")
    fundamentals_source = "edgar" if use_edgar else "yfinance"
    today = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    end = _exclusive_end(end, as_of=as_of)
    request = {
        "equities": list(equities), "start": pd.Timestamp(start).strftime("%Y-%m-%d"), "end": end,
        "filing_lag_days": int(filing_lag_days), "fundamentals": fundamentals_source,
        "source": f"simulated(seed={source.seed})" if simulated else "yahoo",
    }

    def _finish(panel: pd.DataFrame) -> pd.DataFrame:
        panel.attrs["data_source"] = request["source"]
        panel.attrs["simulated"] = simulated
        panel.attrs["fundamentals_source"] = fundamentals_source
        universe = PointInTimeUniverse.static(list(equities), name="fixed ticker list")
        panel.attrs["survivorship"] = audit_survivorship(panel, universe=universe, price_col="close", on_bias=on_bias)
        return panel

    cache_panel_p = Path(cache_dir) / "yf_equity_panel.csv.gz" if cache_dir else None
    cache_fac_p = Path(cache_dir) / "yf_style_factors.csv.gz" if cache_dir else None
    cache_meta_p = Path(cache_dir) / "yf_cache_meta.json" if cache_dir else None
    if (
        cache_panel_p and cache_fac_p and cache_meta_p and not refresh
        and cache_panel_p.exists() and cache_fac_p.exists() and _cache_is_current(cache_meta_p, request, today)
    ):
        panel = pd.read_csv(cache_panel_p, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
        macro_df = pd.read_csv(cache_fac_p, index_col=0, parse_dates=True).sort_index()
        spy_ret = macro_df["SPY_RET"].rename("SPY")
        rf_annual = macro_df["RF_ANNUAL"].rename("rf_annual")
        factor_bench = macro_df.drop(columns=["SPY_RET", "RF_ANNUAL"])
        return _finish(panel), factor_bench, spy_ret, rf_annual

    all_symbols = list(dict.fromkeys([*equities, *FACTOR_ETFS, TBILL_TICKER]))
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
    missing_etfs = [s for s in no_data if s in FACTOR_ETFS]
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

    # Establish NYSE trading calendar from SPY
    if "SPY" not in adj_close_all.columns or adj_close_all["SPY"].dropna().empty:
        raise RuntimeError("SPY benchmark series missing from yfinance download.")
    trading_dates = adj_close_all["SPY"].dropna().index

    # Causal 13-week US Treasury Bill risk-free rate (^IRX quoted in annualized percent, e.g. 4.85 -> 0.0485)
    if TBILL_TICKER in close_all.columns and close_all[TBILL_TICKER].notna().any():
        rf_annual = (close_all[TBILL_TICKER].reindex(trading_dates).ffill().fillna(0.0) / 100.0).clip(lower=0.0)
    else:
        warnings.warn("No ^IRX data: the risk-free rate is set to a flat 4% a year.", RuntimeWarning, stacklevel=2)
        rf_annual = pd.Series(0.04, index=trading_dates, dtype=float)
    rf_annual.name = "rf_annual"
    rf_daily = ((1.0 + rf_annual) ** (1.0 / 252.0)) - 1.0

    # Traded US Equity Style & Macro Factor Returns (excess / zero-cost long-short ETF spreads)
    etf_px = adj_close_all[list(FACTOR_ETFS)].reindex(trading_dates).ffill()
    etf_ret = etf_px.pct_change()
    spy_ret = etf_ret["SPY"].rename("SPY")

    factor_bench = pd.DataFrame(
        {
            "MKT_RF": etf_ret["SPY"] - rf_daily,
            "SMB": etf_ret["IWM"] - etf_ret["SPY"],
            "HML": etf_ret["VLUE"] - etf_ret["SPY"],
            "MOM": etf_ret["MTUM"] - etf_ret["SPY"],
            "BAB": etf_ret["USMV"] - etf_ret["SPY"],
            "QUAL": etf_ret["QUAL"] - etf_ret["SPY"],
            "TERM": etf_ret["TLT"] - rf_daily,
        },
        index=trading_dates,
    ).dropna(how="all")

    # Point-in-time fundamentals: SEC EDGAR when configured, Yahoo statements (+60d lag) otherwise
    held = [sym for sym in equities if sym in close_all.columns]
    if use_edgar:
        pit_map = _edgar_pit_fundamentals(tuple(held), trading_dates, close_all, split_all, edgar or EdgarClient())
    else:
        with ThreadPoolExecutor(max_workers=6) as pool:
            pit_futures = {
                sym: pool.submit(
                    _fetch_single_ticker_pit_fundamentals, sym, trading_dates, filing_lag_days,
                    split_all[sym] if sym in split_all.columns else None, source,
                )
                for sym in held
            }
            pit_map = {sym: fut.result() for sym, fut in pit_futures.items()}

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

        # Causal trailing 252-trading-day realized cash dividend yield & net carry vs 3M T-bill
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
                "dividend_yield_bar": div_yield_daily.to_numpy(dtype=float),
                "div_yield_ttm": div_yield_ttm.to_numpy(dtype=float),
                "rf_daily": rf_daily.to_numpy(dtype=float),
                "short_borrow_rate": np.full(len(trading_dates), 0.0040 / 252.0, dtype=float),  # 40 bps/yr institutional borrow
                "mkt_ret": spy_ret.to_numpy(dtype=float),
                "mkt_cap": np.asarray(mkt_cap, dtype=float),
                "pit_book_equity": np.asarray(pit_book, dtype=float),
                "pit_earnings": np.asarray(pit_earn, dtype=float),
                "pit_revenue": np.asarray(pit_rev, dtype=float),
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

    if cache_panel_p and cache_fac_p and cache_meta_p:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        panel.reset_index().to_csv(cache_panel_p, index=False, compression="gzip")
        to_save = factor_bench.copy()
        to_save["SPY_RET"] = spy_ret
        to_save["RF_ANNUAL"] = rf_annual
        to_save.to_csv(cache_fac_p, compression="gzip")
        cache_meta_p.write_text(json.dumps({**request, "created": today.strftime("%Y-%m-%d")}, indent=2))

    return _finish(panel), factor_bench, spy_ret, rf_annual


# ---------------------------------------------------------------------------
# Stage 2: Universe Filtering, Core Pipelines, Rolling R2PCA & Feature Transforms
# ---------------------------------------------------------------------------


def run_core_and_feature_engineering_stage(panel: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Applies universe liquidity filter, market return/weight transforms, Pipeline features, and Rolling R2PCA."""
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
                    dividend_col="dividend_yield_bar",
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
    n_liq = max(1, min(18, n_univ - 1)) if n_univ > 2 else n_univ
    df = LiquidityFilter(
        price_col="raw_close", volume_col="volume", filter_col="ret", window_size=21, rank=True, n_assets=n_liq, lags=1
    ).fit_transform(df)
    df["ret_liq_screened"] = df["ret"]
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

    lead_sym = "AAPL" if "AAPL" in ret_wide_sub.columns else str(ret_wide_sub.columns[0])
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


#: Names of the factors computed by Stage 3, in order. The daily signal report tests every one of them.
FACTOR_ALIASES: List[str] = []


def _compute_factor_col(work: pd.DataFrame, factor_obj: Any, alias: str) -> pd.DataFrame:
    """Computes `factor_obj` on `work` and assigns the newly generated factor series to `work[alias]`."""
    if alias not in FACTOR_ALIASES:
        FACTOR_ALIASES.append(alias)
    prev_cols = set(work.columns)
    out = factor_obj.compute(work)
    if alias not in out.columns:
        added = [c for c in out.columns if c not in prev_cols]
        src_col = added[-1] if added else getattr(factor_obj, "output_col", out.columns[-1])
        out[alias] = out[src_col]
    return out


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

    # 3. Value Family (3 factors: SEC +60d filing-lagged Book-to-Market, Earnings-to-Price & Fundamental Fair-Value Residual)
    work = _compute_factor_col(work, ValueRatio(fundamental_col="pit_book_equity", price_col="mkt_cap"), "val_bm_pit")
    work["pit_pos_earnings"] = work["pit_earnings"].where(work["pit_earnings"] > 0.0, np.nan)
    work = _compute_factor_col(work, ValueRatio(fundamental_col="pit_pos_earnings", price_col="mkt_cap"), "val_ep_pit")
    work = _compute_factor_col(
        work, ValueResidual(fundamental_col="pit_revenue", price_col="mkt_cap", window_size=126), "val_rev_resid"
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
    work["sleeve_value"] = _cs_zscore(
        0.45 * _cs_zscore(work["val_ep_pit"]).fillna(0.0)
        + 0.35 * _cs_zscore(work["val_bm_pit"]).fillna(0.0)
        + 0.20 * _cs_zscore(work["val_rev_resid"]).fillna(0.0)
    ).where(work["close"].notna())
    work["sleeve_carry"] = _cs_zscore(work["carry_div_yield"])
    work["sleeve_quality"] = _cs_zscore(
        0.55 * _cs_zscore(work["pit_roe"]).fillna(0.0)
        + 0.15 * _cs_zscore(work["ps_liquidity_63"]).fillna(0.0)
        - 0.15 * _cs_zscore(work["edge_spread_21"]).fillna(0.0)
        - 0.15 * _cs_zscore(work["roll_spread_21"]).fillna(0.0)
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

    # Expected return estimator (EWMA annualized expected returns across the 20 US equities)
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
) -> Dict[str, Any]:
    """Runs PurgedKFold, CPCV, IPCA, RandomFourierFeaturesRidge, FeatureSelection, Granger, PPCA/R2PCA, Ridge, SPCA & Clf."""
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
    ml_sym = "AAPL" if "AAPL" in avail_syms else str(avail_syms[0])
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
        target_horizon=5,
    )
    yprob_clf = clf.predict_proba()
    auc_clf = clf.compute_score("roc_auc")

    # 6. Strategy parameter grid search on AAPL trend signal threshold / window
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


def run_risk_and_turbulence_stage(
    df: pd.DataFrame,
    eval_start: str,
    spy_ret: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Compares condition numbers & OOS GMV vol across 12 covariance estimators + Tail Dependence, Turbulence & Online SJM."""
    ret_wide = df["ret"].unstack("ticker").dropna(how="any")
    eval_dt = pd.Timestamp(eval_start)
    train_ret = ret_wide.loc[ret_wide.index < eval_dt]
    test_ret = ret_wide.loc[ret_wide.index >= eval_dt]
    if len(train_ret) < 120:
        mid = len(ret_wide) // 2
        train_ret, test_ret = ret_wide.iloc[:mid], ret_wide.iloc[mid:]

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

    rows = []
    ones = np.ones(train_ret.shape[1], dtype=float)
    for name, cov_df in estimators.items():
        mat = 0.5 * (cov_df.to_numpy(dtype=float) + cov_df.to_numpy(dtype=float).T)
        eigs = np.linalg.eigvalsh(mat)
        cond_num = float(eigs.max() / max(eigs.min(), 1e-18))
        if name != "MP_Detoned":
            inv_c = np.linalg.pinv(mat)
            w_gmv = (inv_c @ ones) / float(ones @ inv_c @ ones)
            oos_ann_vol = float(np.std(test_ret.to_numpy(dtype=float) @ w_gmv, ddof=1) * np.sqrt(252.0))
        else:
            oos_ann_vol = np.nan
        rows.append({"Estimator": name, "MinEig": float(eigs.min()), "CondNumber": cond_num, "OOS_GMV_AnnVol": oos_ann_vol})

    cov_comparison = pd.DataFrame(rows).set_index("Estimator")

    # Pairwise lower-tail crash co-exceedance matrix (q = 10%)
    lower_tail_dep = tail_dependence_matrix(train_ret, quantile=0.10, tail="lower")

    # Strictly causal rolling Turbulence Index, Correlation Surprise & Magnitude Surprise
    turb = RiskMetrics.turbulence_index(ret_wide, component="turbulence", window_type="rolling", window_size=126)
    corr_surp = RiskMetrics.turbulence_index(ret_wide, component="correlation_surprise", window_type="rolling", window_size=126)
    mag_surp = RiskMetrics.turbulence_index(ret_wide, component="magnitude_surprise", window_type="rolling", window_size=126)
    turb_panel = pd.concat([turb, corr_surp, mag_surp], axis=1).dropna()

    # Causal online Statistical Jump Model (Shu, Yu & Mulvey, 2024) on SPY benchmark (or equal-weighted universe)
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
) -> Dict[str, Any]:
    """
    Runs full causal event-driven `BacktestEngine` strategies (`rebal_freq='month_end'`) with
    `CompositeCostModel` (Commission + dynamic EDGE half-spread + Almgren-Chriss Sqrt Impact + Short Borrow)
    across 15 FactorLab portfolio optimizer configurations (including CDaR, Black-Litterman & Gerber Min-Vol).
    """
    # Include 140 trading days prior to eval_start so BacktestEngine's 126-day covariance window is ready at eval_start!
    all_dates = df.index.get_level_values(0).unique().sort_values()
    eval_pos = int(all_dates.searchsorted(pd.Timestamp(eval_start)))
    lookback = 126
    bt_start_dt = all_dates[max(0, eval_pos - lookback)]
    bt_panel = df.loc[df.index.get_level_values(0) >= bt_start_dt].copy()

    spreads_wide = bt_panel["edge_spread_21"].unstack("ticker").ffill().fillna(0.0004).clip(0.0001, 0.0100)
    vols_wide = bt_panel["yz_vol_21"].unstack("ticker").ffill().fillna(0.015).clip(0.003, 0.12)
    adv_wide = bt_panel["adv_21"].unstack("ticker").ffill().fillna(5e8).clip(lower=1e6)
    borrow_wide = bt_panel["short_borrow_rate"].unstack("ticker").fillna(0.0040 / 252.0)

    def _make_cost_model(include_short_borrow: bool = False) -> CompositeCostModel:
        models = [
            FixedCommissionModel(rate=0.0002),  # 2 bps institutional equity commission
            SpreadCostModel(spreads=spreads_wide, default_spread=0.0004, half_spread_factor=0.5),
            SquareRootImpactModel(volatilities=vols_wide, adv=adv_wide, impact_coeff=0.10),
        ]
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
) -> Dict[str, Any]:
    """Computes full Metrics table vs SPY & 3M T-Bill, MinTRL, PBO, Romano-Wolf FWER/FDR, Euler attribution & Fama-MacBeth."""
    ret_mat = bt_outputs["returns_matrix"].copy()
    spy_aligned = spy_ret.reindex(ret_mat.index).fillna(0.0).rename("SPY_Benchmark")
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
    perf_table["TotalTCost($)"] = [
        bt_outputs["engine_summaries"].get(col, {}).get("total_tcost_dollars", 0.0) for col in perf_table.index
    ]

    # CSCV Probability of Backtest Overfitting (PBO) & Romano-Wolf (2005, 2016) Stepdown FWER / BHY FDR
    pbo_stats = probability_of_backtest_overfitting(ret_mat, n_splits=8, ann_factor=252)
    rw_table = romano_wolf_stepdown(
        ret_mat, benchmark_sr=0.0, n_boot=300, block_mean_len=10, ann_factor=252, random_state=42
    )

    # Multi-Factor Return & Exact Euler Variance Attribution against 5 US Equity Style ETFs (MKT_RF, SMB, HML, MOM, BAB)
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
) -> List[str]:
    """Generates and saves 19 FactorLab charts headlessly using Matplotlib Agg."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    ret_mat = stage8["returns_matrix"]
    spy_sub = spy_ret.reindex(ret_mat.index).fillna(0.0).rename("SPY")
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

    # 1. Cumulative Wealth Curves vs SPY
    fig1, _ = plot_series(
        wealth_df,
        title="FactorLab US Equities End-to-End Backtest (Net of Composite Costs)",
        subtitle="Growth of $1.00 vs SPY Benchmark (yfinance Live Data)",
        y_label="Cumulative Wealth ($)",
        source="Yahoo Finance (yfinance) & FactorLab BacktestEngine",
    )
    p1 = str(out_path / "01_equity_curves_vs_spy.png")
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
        title="US Equity Multi-Factor Sleeve & Composite Rank ICIR",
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
        subtitle="Multi-Sector S&P 500 Leaders",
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
        subtitle="Ticker-Level Average Across 20 Multi-Sector US Large-Cap Equities",
    )
    p5 = str(out_path / "05_alpha_vs_excess_return_scatter.png")
    fig5.savefig(p5, dpi=140, bbox_inches="tight")
    saved_files.append(p5)

    # 6. Formatted Summary Table Plot
    tbl_disp = stage9["performance_table"][["CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "PSR(0)"]].round(3)
    fig6, _ = plot_table(
        tbl_disp,
        title="Multi-Optimizer Performance Tear-Sheet (Net of Costs)",
        subtitle="Evaluated vs SPY & 13-Week US T-Bill (^IRX)",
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
    _save(plot_rolling_sharpe(compare[[focus, "EqualWeighted", "SPY"]], window=126, source=source)[0], "08_rolling_sharpe.png")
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
    market = (1.0 + spy_ret.dropna()).cumprod().rename("SPY")
    market_vol = (spy_ret.rolling(21).std() * np.sqrt(252.0)).dropna()
    _save(plot_regime_timeline(market.loc[regimes.index[0]:], regimes["bull_prob"] < 0.5, indicator=market_vol.loc[regimes.index[0]:],
                               indicator_label="SPY 21-day volatility", subtitle="Online statistical jump model on SPY returns")[0],
          "19_market_regime.png")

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
) -> Dict[str, Any]:
    """
    Tests every factor against realised `horizon`-day returns, ranks the stocks on `score` for the latest
    date, compares both with the previous run stored in `report_dir`, and writes the HTML report.

    Run it once a day: the state file in `report_dir` is what lets the next run say what is new.
    `as_of` replays an earlier day: rows after it, and returns that had not been realised by then, are ignored.
    """
    notes = dict(data_notes or {})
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
        alerts.append(
            "Survivor-only universe: the tickers are a fixed list of companies chosen today, so the evidence below "
            "flatters every factor. Treat it as a demonstration until the universe is point-in-time."
        )
    n_names = df.index.get_level_values(1).nunique()
    remarks.append(f"{n_names} stocks. With so few names each day's IC is noisy, so only strong and persistent effects can pass.")
    remarks.append(f"Fundamentals: {FUNDAMENTALS_LABEL[notes.get('fundamentals_source', 'yfinance')]}.")

    regimes = stage7["sjm_online_regimes"]
    stress = regimes["bull_prob"] < 0.5
    state_path = Path(report_dir) / "signal_state.json"
    latest_date = df.index.get_level_values(0).max()
    if as_of is not None:
        latest_date = min(latest_date, pd.Timestamp(as_of))
    report = build_signal_report(
        df[tested],
        df[target],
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
    )

    # A simple way to trade the score, net of costs: top quintile minus bottom quintile, held 21 days in
    # overlapping cohorts, traded one bar after the signal, 10 bps one way.
    portfolio = net_factor_returns(df[score], df["ret"], quantiles=5, cost_bps=10.0, holding_period=int(horizon), lag=1)
    market = (1.0 + spy_ret.dropna()).cumprod().rename("SPY")
    market_vol = (spy_ret.rolling(21).std() * np.sqrt(252.0)).dropna()
    paths = write_signal_report(
        report,
        report_dir,
        market=market.loc[regimes.index[0]:],
        stress=stress,
        indicator=market_vol.loc[regimes.index[0]:],
        indicator_label="SPY 21-day volatility",
        strategy_returns=portfolio["net_series"].dropna().rename(f"{SLEEVE_LABELS.get(score, score)} long-short"),
        benchmark_returns=spy_ret.rename("SPY"),
        title="FactorLab daily signal report" + (" (simulated data)" if notes.get("simulated") else ""),
        labels=SLEEVE_LABELS,
    )
    plt.close("all")
    return {"report": report, "paths": {k: str(v) for k, v in paths.items()}, "signal_portfolio": portfolio}


# ---------------------------------------------------------------------------
# Master End-to-End Orchestrator & Console Report
# ---------------------------------------------------------------------------


def run_end_to_end_yfinance_showcase(
    equities: Tuple[str, ...] = DEFAULT_US_EQUITIES,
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
) -> Dict[str, Any]:
    """
    Executes the FactorLab US Equities & ETF `yfinance` end-to-end workflow.

    `end=None` (default) runs up to and including today. See `fetch_yfinance_equities_and_macro_factors`
    for `fundamentals`, `edgar`, `yf_module` (pass `SyntheticYahoo()` to run offline on simulated data),
    `as_of`, `refresh` and `on_bias`.

    `report_dir` adds Stage 11: the daily signal report (`latest.html`, `whats_new.md`, `latest.json`) and
    the state file that lets the next run say what changed. `score` is the column the stocks are ranked on.
    `daily=True` runs only what that report needs (Stages 1-5, 7 and 11; about half a minute for 20 stocks)
    and skips machine learning, the optimizer backtests and the chart gallery.
    """
    if daily and report_dir is None:
        report_dir = "factorlab_reports"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

        # Stage 1
        panel, factor_bench, spy_ret, rf_annual = fetch_yfinance_equities_and_macro_factors(
            equities=equities, start=start, end=end, cache_dir=cache_dir, fundamentals=fundamentals,
            edgar=edgar, yf_module=yf_module, as_of=as_of, refresh=refresh, on_bias=on_bias,
        )
        data_notes = dict(panel.attrs)
        n_dates = panel.index.get_level_values(0).nunique()
        n_tickers = panel.index.get_level_values(1).nunique()
        if verbose:
            simulated = bool(data_notes.get("simulated"))
            print("=" * 96)
            print(
                "FACTORLAB END-TO-END US EQUITIES & STYLE ETF SHOWCASE "
                + ("(SIMULATED DATA - NOT MARKET PRICES)" if simulated else "(LIVE DATA VIA YFINANCE)")
            )
            print("=" * 96)
            print(
                f"[Stage 1] Loaded {n_tickers} US Large-Cap Equities ({n_dates} NYSE days: "
                f"{panel.index.get_level_values(0).min().date()} -> {panel.index.get_level_values(0).max().date()})"
            )
            print(
                f"          + 7 Traded Style/Macro ETFs {list(factor_bench.columns)} "
                f"+ 13W US T-Bill (^IRX mean yield = {rf_annual.mean() * 100:.2f}%)"
            )
            cap_cover = float(panel["mkt_cap"].notna().mean())
            print(
                f"          Fundamentals: {FUNDAMENTALS_LABEL[data_notes.get('fundamentals_source', 'yfinance')]} "
                f"(market cap known on {cap_cover:.0%} of rows; unknown values stay NaN)"
            )
            audit = data_notes.get("survivorship")
            if audit is not None and audit.severity != "none":
                print(f"          Survivorship audit: {audit.severity.upper()} - the universe is a fixed list of "
                      f"companies chosen today, so results flatter the strategy. Treat them as a demonstration.")

        # Stage 2
        df_feat, stage2 = run_core_and_feature_engineering_stage(panel)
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
        stage6 = None if daily else run_learning_and_econometrics_stage(df_sig, sleeve_cols, factor_bench, eval_start)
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
                f"          Latest Online Statistical Jump Model SPY Regime: state = {int(sjm_last['regime_state'])} "
                f"(BullProb = {sjm_last['bull_prob']:.3f}, TargetExposure = {sjm_last['regime_exposure']:.2f})"
            )

        # Stage 8
        stage8 = None if daily else run_backtesting_and_optimizers_stage(df_sig, eval_start=eval_start)
        if verbose and stage8 is not None:
            print(
                f"\n[Stage 8] Completed {stage8['returns_matrix'].shape[1]} Event-Driven BacktestEngine runs "
                f"(incl. CDaR, Black-Litterman & Gerber Min-Vol with Composite Transaction & Borrow Costs)"
            )

        # Stage 9
        stage9 = None if daily else run_analytics_attribution_and_sota_stage(
            df_sig, sleeve_cols, stage8, factor_bench, spy_ret, rf_annual, eval_start
        )
        if verbose and stage9 is not None:
            print("\n[Stage 9] Institutional Multi-Optimizer Tear-Sheet (Net of Costs, vs SPY & 3M T-Bill ^IRX):")
            cols_show = [
                "CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "CDaR(95%)",
                "ProfitFactor", "AppraisalRatio", "Beta", "PSR(0)", f"DSR(N={stage8['returns_matrix'].shape[1]})", "TotalTCost($)",
            ]
            print(stage9["performance_table"][cols_show].round(4).to_string())
            print(
                f"\n          CSCV Probability of Backtest Overfitting (PBO, S=8) = {stage9['pbo_stats']['pbo']:.3f} "
                f"({stage9['pbo_stats']['n_combinations']} combinations)"
            )
            print("\n          Romano-Wolf (2005, 2016) Stationary Block-Bootstrap Stepdown FWER & HLZ BHY FDR Discovery Table:")
            print(stage9["romano_wolf_table"].round(4).to_string())
            print("\n          5-Factor US Equity Style Return & Exact Euler Variance Attribution (MKT_RF, SMB, HML, MOM, BAB):")
            print(stage9["risk_return_attribution"].round(4).to_string())
            print("\n          Fama-MacBeth Cross-Sectional Risk Premia (Intercept + Newey-West HAC SEs):")
            print(stage9["fama_macbeth_cs"].round(5).to_string())

        # Stage 10
        saved_charts: List[str] = []
        if not daily:
            chart_dir = output_dir or str(Path("/tmp") / "factorlab_yfinance_showcase_charts")
            saved_charts = run_visualization_stage(df_sig, stage4, stage7, stage8, stage9, spy_ret, chart_dir)
            if verbose:
                print(f"\n[Stage 10] Saved {len(saved_charts)} publication-quality charts to: {chart_dir}")
                for p in saved_charts:
                    print(f"           - {os.path.basename(p)}")

        # Stage 11
        stage11 = None
        if report_dir is not None:
            stage11 = run_signal_monitor_stage(
                df_sig, sleeve_cols, stage7, spy_ret, report_dir, data_notes=data_notes, score=score, run_date=as_of
            )
            if verbose:
                print(f"\n[Stage 11] Daily signal report written to: {stage11['paths']['html']}\n")
                print(stage11["report"].to_markdown())
        if verbose:
            print("=" * 96)

    return {
        "panel": df_sig,
        "data_notes": data_notes,
        "factor_bench": factor_bench,
        "spy_ret": spy_ret,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comprehensive End-to-End FactorLab US Equities & Macro/Style ETF Showcase (yfinance)"
    )
    parser.add_argument("--start", type=str, default="2022-06-01", help="Warmup data start date (YYYY-MM-DD).")
    parser.add_argument("--eval-start", type=str, default="2024-01-02", help="Live OOS evaluation & backtest start date.")
    parser.add_argument("--end", type=str, default=None, help="Exclusive end date (YYYY-MM-DD). Default: through today.")
    parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers replacing the default 20.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save generated PNG charts.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional directory to cache yfinance .csv.gz files.")
    parser.add_argument("--refresh", action="store_true", help="Ignore the cache and download again.")
    parser.add_argument(
        "--fundamentals", choices=("auto", "edgar", "yfinance"), default="auto",
        help="Fundamentals source. auto = SEC EDGAR when SEC_USER_AGENT is set, Yahoo statements otherwise.",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Run on a simulated market (no network). The numbers are not market data.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the simulated market used by --offline.")
    parser.add_argument(
        "--daily", action="store_true",
        help="Daily run: data, factors, signals and the signal report only (about half a minute). "
        "Run it once a day; each run compares itself with the previous one.",
    )
    parser.add_argument(
        "--report-dir", type=str, default=None,
        help="Directory for the daily signal report and its state file (default with --daily: ./factorlab_reports).",
    )
    parser.add_argument(
        "--score", type=str, default="composite_alpha",
        help="Column the stocks are ranked on in the signal report (composite_alpha, blended_alpha, signal or a factor).",
    )
    args = parser.parse_args()

    equities = tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip()) if args.tickers else DEFAULT_US_EQUITIES
    run_end_to_end_yfinance_showcase(
        equities=equities,
        start=args.start,
        eval_start=args.eval_start,
        end=args.end,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        verbose=True,
        fundamentals=args.fundamentals,
        yf_module=SyntheticYahoo(seed=args.seed, sectors=SECTOR_MAP) if args.offline else None,
        refresh=args.refresh,
        report_dir=args.report_dir,
        score=args.score,
        daily=args.daily,
    )


if __name__ == "__main__":
    main()
