"""
End-to-End Daily Alpha Forecasting & Portfolio Construction Runner (US & Eurozone)
==================================================================================

File: ``examples/daily_alpha_forecast_and_portfolio.py``

A unified, production-grade daily alpha forecasting and tax-/cost-aware portfolio
construction tool built on top of FactorLab's institutional equity stack. Run it
after market close (or schedule via cron / GitHub Actions) on US large caps
(20-stock ``us``, 50-stock 11-sector ``us_50``, or point-in-time S&P 500
``--universe sp500_pit``) or Eurozone equities (50 EURO STOXX 50 members across
7 exchanges in ``eurozone``).

End-to-End 8-Stage Daily Workflow
---------------------------------
1. **Live Market & Multi-Statement Point-in-Time Data Ingestion**:
   - Daily OHLCV, cash dividends, stock splits, style/benchmark ETFs, and FX
     pairs from Yahoo Finance (or ``SyntheticYahoo(..., rich_statements=True)``
     with ``--offline``).
   - Risk-free rates: 13-week US Treasury bill (``^IRX``) in USD; ECB euro
     short-term rate (€STR, negative-rate safe) with causal ``XEON.DE`` fallback
     in EUR.
   - Enriched PIT fundamentals: SEC EDGAR XBRL + 8-K/10-K/10-Q filing red-flag
     panel when ``SEC_USER_AGENT`` is configured in the US; otherwise the
     34-field multi-statement ``fetch_yahoo_pit_fundamentals`` extractor with
     EU/US publication lags, quarterly & semi-annual IFRS TTM aggregation,
     positive cash-outflow normalization, and IAS 21 FX translation into EUR.
2. **Full 71-Factor Equity Catalogue & Multi-Exchange Holiday Carry**:
   - Computes every available factor in ``EQUITY_FACTORS`` (up to all 71 factors
     with SEC EDGAR; ~66 factors on Yahoo multi-statement panels including SOTA
     published factors and FactorLab's novel DuPont, cash-conversion,
     stakeholder-payout, smart-money accumulation, and cross-industry network
     factors).
   - Carries scores up to 3 trading days across single-exchange Eurozone
     holidays without inventing returns on closed days.
3. **Fundamental Multi-Factor Risk Model & Market Regime Detection**:
   - Wide 15-descriptor Barra ``style_characteristics`` + ``fold_thin_groups``
     industry folding + Eurozone country factors + ``FactorRiskModel``
     (Eigenfactor Monte Carlo adjustment, 21-day volatility regime multiplier,
     Newey-West factor covariance, ``max_stale_bars=3`` holiday carry).
   - Causal ``StatisticalJumpModel.predict_online`` + rolling Mahalanobis
     ``RiskMetrics.turbulence_index`` regime risk budget scalar.
4. **Walk-Forward Multi-Horizon Alpha Combination (``5d``, ``21d``, ``63d``)**:
   - Strictly out-of-sample blends of ``equal_weight_composite``,
     ``factor_momentum_composite``, ``walk_forward_combination`` (Ridge and
     ``HistGradientBoostingRegressor`` with ``lag=1`` and ``embargo=1``), and
     Kelly-Malamud-Pedersen (2023) ``principal_portfolios(...,
     singular_value_weighted=True)`` cross-predictability signals.
5. **Calibrated ``%`` Expected Return Forecasts & Multiple-Testing Evidence**:
   - Converts standardized multi-horizon alpha scores into calibrated ``5d``,
     ``21d``, ``63d``, and annualized expected active returns (``%``) via the
     Grinold-Kahn fundamental law with Empirical-Bayes Newey-West shrunk OOS IC
     multiplied by each stock's ``FactorRiskModel`` specific volatility
     ``sigma_spec_i * sqrt(h)``, side-by-side with per-stock round-trip spread +
     European FTT breakeven hurdles.
   - Evaluates the factor catalogue and combinations with ``TrialRegistry`` and
     ``evaluate_factor_zoo`` (``DSR``, Romano-Wolf ``p_romano_wolf``,
     Benjamini-Yekutieli ``q_bhy``, and textbook-style ``spanning_alpha``).
6. **Tax- & Cost-Aware Conic + Dynamic Multi-Period Portfolio Construction**:
   - Solves BOTH ``ConstrainedMeanVarianceOptimizer`` (asymmetric ``buy_cost``
     including 40 bps French / 20 bps Italian & Spanish FTT and ``sell_cost``,
     simultaneous ``sector`` & ``country`` active bounds, tracking-error cap)
     AND ``GarleanuPedersenOptimizer`` (Gârleanu & Pedersen 2013 *JF* closed-form
     Riccati partial trade rate toward a decay-attenuated multi-horizon aim
     portfolio across ``alpha_5d``, ``alpha_21d``, ``alpha_63d``).
7. **Holdings-to-Order Execution Blotter**:
   - Reads optional ``--holdings`` (CSV or JSON of current shares or weights)
     and ``--capital``, generating a whole-share ``BUY`` / ``SELL`` order list
     with itemized commission, half-spread, and FTT purchase tax estimates.
8. **Self-Contained Daily HTML Dashboard, CSVs & Run-Over-Run State Tracking**:
   - Writes ``latest.html``, ``forecast_<as_of>.html``, ``latest_forecasts.csv``,
     ``latest_orders.csv``, ``whats_new.md``, ``latest.json``, and
     ``signal_state.json``.

Usage Examples
--------------
::

    # Live US 50-stock 11-sector daily forecast & $100k benchmark-relative portfolio
    python examples/daily_alpha_forecast_and_portfolio.py --market us_50 --capital 100000

    # Live Eurozone EURO STOXX 50 daily forecast & €250k FTT-aware portfolio
    python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --capital 250000

    # Rebalance from existing holdings CSV into market-neutral long-short book
    python examples/daily_alpha_forecast_and_portfolio.py --market us_50 \\
        --portfolio-mode market_neutral --holdings my_holdings.csv --capital 200000

    # Offline deterministic smoke run (no network required)
    python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --offline
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from factorlab.data import (
    EUROZONE_LARGE_CAP,
    US_LARGE_CAP,
    US_SECTOR_LEADERS_50,
    EquityMarket,
    get_market,
)
from factorlab.data.sources import (
    DEFAULT_CONCEPTS,
    EXTENDED_CONCEPTS,
    SEC_USER_AGENT_ENV,
    EcbClient,
    EdgarClient,
    SyntheticYahoo,
    add_split_factor,
    eurozone_exchange_holidays,
    fetch_sp500_universe,
    fetch_yahoo_pit_fundamentals,
    market_cap,
    sic_to_industry,
)
from factorlab.data.universe import PointInTimeUniverse, audit_survivorship
from factorlab.factors.library.equity import (
    EQUITY_FACTORS,
    available_equity_factors,
    compute_equity_factors,
    equity_factor_table,
    sec_filing_panel,
)
from factorlab.factors.library.liquidity import EDGE
from factorlab.portfolio.optimization import (
    ConstrainedMeanVarianceOptimizer,
    GarleanuPedersenOptimizer,
)
from factorlab.research import (
    StatisticalJumpModel,
    TrialRegistry,
    cross_sectional_ic,
    equal_weight_composite,
    evaluate_factor_zoo,
    factor_evidence,
    factor_momentum_composite,
    load_signal_state,
    previous_summary,
    principal_portfolios,
    update_signal_state,
    walk_forward_combination,
)
from factorlab.risk import FactorRiskModel, RiskMetrics, fold_thin_groups
from factorlab.risk.characteristics import style_characteristics
from factorlab.visualization.report import HtmlReport

ANN_FACTOR = 252
COMMISSION_RATE = 0.0002          # 2 bps institutional execution commission
DEFAULT_HALF_SPREAD = 0.0002      # 2 bps fallback half-spread on liquid large caps
ASSUMED_ERP_ANNUAL = 0.045        # 4.5% long-run annualized equity risk premium for total-return reference
HORIZON_PRIORS = {"alpha_5d": 0.20, "alpha_21d": 0.50, "alpha_63d": 0.30}
HORIZON_DECAYS = {"alpha_5d": 0.35, "alpha_21d": 0.12, "alpha_63d": 0.04}
TEXTBOOK_CONTROLS = (
    "size",
    "market_beta",
    "idiosyncratic_volatility",
    "momentum",
    "short_term_reversal",
    "book_to_price",
    "earnings_yield",
)


# ---------------------------------------------------------------------------
# Helpers: Offline Market, Calendar, Risk-Free Rate & Cross-Sectional Z-Score
# ---------------------------------------------------------------------------


def build_offline_yahoo(
    market: Union[str, EquityMarket, None] = None,
    seed: int = 7,
    today: Optional[str] = None,
    rich_statements: bool = True,
    **simulation: Any,
) -> SyntheticYahoo:
    """Create a multi-statement ``SyntheticYahoo`` configured for ``market``."""
    mkt = get_market(market)
    if mkt.exchanges and "holidays" not in simulation:
        simulation["holidays"] = eurozone_exchange_holidays("2015-01-01", today)
    simulation.setdefault("sectors", dict(mkt.sectors))
    return SyntheticYahoo(seed=seed, today=today, rich_statements=rich_statements, **simulation)


def _exclusive_end(end: Optional[str], as_of: Optional[str] = None) -> str:
    if end is not None:
        return pd.Timestamp(end).strftime("%Y-%m-%d")
    anchor = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    return (anchor + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _trading_calendar(
    market: EquityMarket,
    stock_close: pd.DataFrame,
    benchmark_px: pd.Series,
) -> Tuple[pd.DatetimeIndex, Dict[str, Any]]:
    """Determine panel trading days, dropping thin multi-exchange holiday sessions."""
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
    return dates, {
        "rule": f"at least {market.calendar_min_share:.0%} of listed stocks traded",
        "n_days": int(len(dates)),
        "missing_bars": int((listed & ~traded)[keep].sum()),
        "thin_days_dropped": int(len(thin)),
        "last_thin_days": [d.strftime("%Y-%m-%d") for d in thin[-3:]],
    }


def _causal_risk_free_rate(
    market: EquityMarket,
    close_all: pd.DataFrame,
    adj_close_all: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    simulated: bool,
    ecb: Optional[EcbClient] = None,
) -> Tuple[pd.Series, str]:
    """Strictly causal annualized risk-free rate series (no ``.bfill()``, negative-rate safe in EUR)."""
    ticker, default = market.risk_free_ticker, float(market.risk_free_default)
    rate: Optional[pd.Series] = None
    source = ""
    if market.risk_free == "yahoo" or simulated:
        if ticker in close_all.columns and close_all[ticker].notna().any():
            rate = close_all[ticker].reindex(trading_dates).ffill().fillna(default * 100.0) / 100.0
            source = market.risk_free_label + (" (simulated)" if simulated else "")
        else:
            warnings.warn(
                f"No {ticker} series available; defaulting to flat {default:.1%} annual risk-free rate.",
                RuntimeWarning,
                stacklevel=2,
            )
    else:
        try:
            client = ecb or EcbClient()
            published = client.risk_free_rate(start=trading_dates[0], calendar=trading_dates, annual=True)
            if published.notna().any():
                rate = published.ffill().fillna(default)
                source = market.risk_free_label
            else:
                raise RuntimeError("ECB Data Portal returned no €STR observations")
        except Exception as exc:
            fund = market.risk_free_fallback_fund
            if fund and fund in adj_close_all.columns and adj_close_all[fund].notna().sum() > 21:
                accrual = (
                    adj_close_all[fund]
                    .reindex(trading_dates)
                    .ffill()
                    .pct_change()
                    .rolling(63, min_periods=1)
                    .mean()
                )
                rate = ((1.0 + accrual) ** float(ANN_FACTOR) - 1.0).ffill().fillna(default)
                source = f"trailing 3M accrual of {fund} (ECB fallback)"
                warnings.warn(
                    f"{market.risk_free_label} unavailable ({exc}); using {fund} accrual fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"{market.risk_free_label} unavailable ({exc}); using flat {default:.1%}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    if rate is None:
        rate = pd.Series(default, index=trading_dates, dtype=float)
        source = f"flat {default:.1%} (fallback)"
    if market.risk_free_floor is not None:
        rate = rate.clip(lower=float(market.risk_free_floor))
    return rate.astype(float).rename("rf_annual"), source


def _retry_missing_downloads(
    raw: pd.DataFrame,
    symbols: Sequence[str],
    start: str,
    end: str,
    yf_source: Any,
) -> Tuple[pd.DataFrame, List[str]]:
    """Retry single-symbol downloads when threaded ``yfinance.download`` drops a live symbol."""
    def _missing(df_in: pd.DataFrame) -> List[str]:
        close = df_in["Close"]
        return [s for s in symbols if s not in close.columns or not close[s].notna().any()]

    extra_cols: Dict[Tuple[Any, Any], pd.Series] = {}
    existing_cols = set(raw.columns)
    fields = list(raw.columns.get_level_values(0).unique())
    for sym in _missing(raw):
        try:
            one = yf_source.download(
                sym, start=start, end=end, auto_adjust=False, actions=True, progress=False, threads=False
            )
        except Exception:
            continue
        if one is None or one.empty:
            continue
        one.index = pd.to_datetime(one.index).tz_localize(None)
        nested = isinstance(one.columns, pd.MultiIndex)
        for field in fields:
            key = (field, sym) if nested else field
            if key in one.columns:
                aligned_s = one[key].reindex(raw.index)
                if (field, sym) in existing_cols:
                    raw[(field, sym)] = aligned_s
                else:
                    extra_cols[(field, sym)] = aligned_s
    if extra_cols:
        ext_df = pd.DataFrame(extra_cols, index=raw.index)
        ext_df.columns = pd.MultiIndex.from_tuples(ext_df.columns, names=raw.columns.names)
        raw = pd.concat([raw, ext_df], axis=1).sort_index(axis=1)
    return raw, _missing(raw)


def _cs_zscore_series(
    s: pd.Series,
    universe: Optional[pd.Series] = None,
    clip: float = 3.0,
) -> pd.Series:
    """MAD-winsorized, cross-sectionally standardized score per trading date."""
    wide = s.unstack(level=1)
    if universe is not None:
        u_al = universe.reindex(s.index)
        u_bool = u_al.where(u_al.notna(), False).astype(bool)
        u_un = u_bool.unstack(level=1).reindex_like(wide)
        u_wide = u_un.where(u_un.notna(), False).astype(bool)
        x = wide.where(u_wide)
    else:
        x = wide
    arr = x.to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(arr, axis=1, keepdims=True)
        mad = 1.4826 * np.nanmedian(np.abs(arr - med), axis=1, keepdims=True)
        has_mad = np.isfinite(mad) & (mad > 0.0)
        arr_w = np.where(has_mad, np.clip(arr, med - 5.0 * mad, med + 5.0 * mad), arr)
        mean = np.nanmean(arr_w, axis=1, keepdims=True)
        std = np.nanstd(arr_w, axis=1, ddof=1, keepdims=True)
        z = np.where(std > 1e-12, (arr_w - mean) / std, np.nan)
        z = np.clip(z, -float(clip), float(clip))
        # Re-center clipped z-scores so cross-sectional mean is zero
        z_mean = np.nanmean(z, axis=1, keepdims=True)
        z_std = np.nanstd(z, axis=1, ddof=1, keepdims=True)
        z = np.where(z_std > 1e-12, (z - z_mean) / z_std, z - z_mean)
    out = pd.DataFrame(z, index=wide.index, columns=wide.columns).stack(future_stack=True)
    return out.reindex(s.index).rename(s.name)


def carry_panel_columns_over_holidays(
    panel_index: pd.MultiIndex,
    frame: pd.DataFrame,
    limit: int = 3,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Carry signal/factor columns forward up to ``limit`` trading days when one exchange is closed.

    Returns ``(extended_frame, carried_on_latest_date)``. No return or price is ever filled.
    """
    dates = panel_index.get_level_values(0).unique().sort_values()
    tickers = panel_index.get_level_values(1).unique()
    full = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    absent = full.difference(frame.index)
    if len(absent) == 0:
        return frame, []
    carried = frame.reindex(full).groupby(level=1).ffill(limit=int(limit)).loc[absent].dropna(how="all")
    if carried.empty:
        return frame, []
    latest_dt = dates[-1]
    latest_carried = sorted(carried.index.get_level_values(1)[carried.index.get_level_values(0) == latest_dt])
    combined = pd.concat([frame, carried]).sort_index()
    return combined, latest_carried


# ---------------------------------------------------------------------------
# Stage 1: Market Prices, Enriched Multi-Statement PIT Fundamentals & Universe
# ---------------------------------------------------------------------------


def resolve_market_and_universe(
    market: Union[str, EquityMarket, None] = "us",
    universe_mode: str = "default",
    tickers: Optional[Sequence[str]] = None,
    start: str = "2021-01-01",
    as_of: Optional[str] = None,
    simulated: bool = False,
) -> Tuple[EquityMarket, PointInTimeUniverse, Tuple[str, ...], str]:
    """Resolve market definition, point-in-time or static universe, and active symbol tuple."""
    if universe_mode not in ("default", "us_50", "sp500_pit"):
        raise ValueError("universe_mode must be 'default', 'us_50', or 'sp500_pit'.")

    mkt = get_market("us_50" if (universe_mode == "us_50" and str(market or "us").lower() == "us") else market)
    end_ts = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()

    if tickers is not None and len(tickers) > 0:
        clean = tuple(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
        univ = PointInTimeUniverse.static(clean, name="custom ticker list")
        return mkt, univ, clean, "custom ticker list"

    if universe_mode == "sp500_pit":
        if not mkt.edgar:
            raise ValueError("universe_mode='sp500_pit' is only valid for US equity markets.")
        if simulated:
            clean = US_SECTOR_LEADERS_50.tickers
            univ = PointInTimeUniverse.static(clean, name="simulated S&P 500 stand-in (50 US sector leaders)")
            return US_SECTOR_LEADERS_50, univ, clean, univ.name
        pit_univ = fetch_sp500_universe()
        ever = tuple(sym for sym in pit_univ.ever_members(start=start, end=end_ts) if not sym.isdigit())
        return mkt, pit_univ, ever, "S&P 500 point-in-time membership (Wikipedia change log)"

    clean = mkt.tickers
    label = (
        f"{mkt.benchmark_label} members on {mkt.members_as_of} (fixed list)"
        if mkt.members_as_of
        else f"{mkt.name} (fixed list)"
    )
    univ = PointInTimeUniverse.static(clean, name=label)
    return mkt, univ, clean, label


def ingest_market_and_pit_panel(
    market: Union[str, EquityMarket, None] = "us",
    universe_mode: str = "default",
    tickers: Optional[Sequence[str]] = None,
    start: str = "2021-01-01",
    as_of: Optional[str] = None,
    fundamentals: str = "auto",
    edgar: Optional[EdgarClient] = None,
    ecb: Optional[EcbClient] = None,
    yf_module: Any = None,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
    on_bias: str = "warn",
) -> Dict[str, Any]:
    """
    Download prices, FX, risk-free rate, style funds, and enriched PIT fundamentals.

    Returns a dictionary containing ``panel``, ``market``, ``universe``,
    ``style_benchmarks``, ``benchmark_ret``, ``rf_annual``, ``latest_date``, and
    ``notes``.
    """
    if fundamentals not in ("auto", "edgar", "yfinance"):
        raise ValueError("fundamentals must be 'auto', 'edgar', or 'yfinance'.")
    if yf_module is None:
        import yfinance as _yf

        source: Any = _yf
    else:
        source = yf_module
    simulated = isinstance(source, SyntheticYahoo)

    mkt, pit_universe, symbols, universe_label = resolve_market_and_universe(
        market=market,
        universe_mode=universe_mode,
        tickers=tickers,
        start=start,
        as_of=as_of,
        simulated=simulated,
    )

    if fundamentals == "auto":
        use_edgar = mkt.edgar and (
            edgar is not None or (not simulated and bool(os.environ.get(SEC_USER_AGENT_ENV, "").strip()))
        )
    else:
        use_edgar = fundamentals == "edgar"
    if use_edgar and not mkt.edgar:
        raise ValueError(f"fundamentals='edgar' requires US SEC filers; {mkt.name} uses 'yfinance'.")
    if use_edgar and simulated and edgar is None:
        raise ValueError("fundamentals='edgar' cannot run on SyntheticYahoo unless a mock EdgarClient is supplied.")
    fundamentals_source = "edgar" if use_edgar else "yfinance"

    today = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()
    end_exclusive = _exclusive_end(None, as_of=today.strftime("%Y-%m-%d"))
    wall_today = pd.Timestamp.today().normalize()
    live_download_end = (
        _exclusive_end(None, as_of=max(today, wall_today).strftime("%Y-%m-%d"))
        if not simulated
        else end_exclusive
    )
    # Reach back 120 calendar days on equities for pre-start splits (between latest pre-start 10-Q and start),
    # and 400 calendar days when FX series are needed so IAS 21 trailing-12M average FX exists from day 1.
    warmup_start = (pd.Timestamp(start) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    fx_start = (pd.Timestamp(start) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    fx_symbols_needed = bool(mkt.fx_tickers)
    dl_start = fx_start if fx_symbols_needed else warmup_start

    cache_key = {
        "market": mkt.key,
        "universe_mode": universe_mode,
        "symbols": list(symbols),
        "start": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end": end_exclusive,
        "fundamentals": fundamentals_source,
        "source": f"simulated(seed={source.seed},rich={source.rich_statements})" if simulated else "yahoo_v2",
    }
    cache_p = Path(cache_dir) / f"daily_alpha_{mkt.key}_{universe_mode}_panel.pkl" if cache_dir else None
    meta_p = Path(cache_dir) / f"daily_alpha_{mkt.key}_{universe_mode}_meta.json" if cache_dir else None
    if cache_p and meta_p and not refresh and cache_p.exists() and meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            created = pd.Timestamp(meta.get("created", "1900-01-01")).normalize()
            if meta.get("request") == cache_key and (pd.Timestamp(end_exclusive) <= created or created == today):
                cached = pd.read_pickle(cache_p)
                panel = cached["panel"]
                panel.attrs["survivorship"] = audit_survivorship(
                    panel, universe=pit_universe, price_col="close", on_bias=on_bias
                )
                cached["market"] = mkt
                cached["universe"] = pit_universe
                cached["notes"]["survivorship"] = panel.attrs["survivorship"]
                return cached
        except Exception:
            pass

    funds = list(mkt.style_funds)
    extras: List[str] = []
    if mkt.risk_free == "yahoo" or simulated:
        extras.append(mkt.risk_free_ticker)
    if mkt.risk_free_fallback_fund:
        extras.append(mkt.risk_free_fallback_fund)
    fx_symbols = list(dict.fromkeys(mkt.fx_tickers.values()))
    all_symbols = list(dict.fromkeys([*symbols, *funds, *extras, *fx_symbols]))

    raw = source.download(
        all_symbols,
        start=dl_start if fx_symbols_needed else warmup_start,
        end=live_download_end,
        auto_adjust=False,
        actions=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Price download returned an empty DataFrame.")
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    raw = raw.sort_index()

    raw, no_data = _retry_missing_downloads(raw, all_symbols, warmup_start, live_download_end, source)
    # If running a historical --as-of on live Yahoo, undo any post-as_of stock splits so Close/Volume
    # reflect the actual split basis that existed on `today` (`as_of`).
    if not simulated and "Stock Splits" in raw.columns.get_level_values(0):
        post_splits = raw["Stock Splits"].loc[raw.index > today]
        if not post_splits.empty:
            for sym_sp in post_splits.columns:
                ev_post = pd.to_numeric(post_splits[sym_sp], errors="coerce").dropna()
                ev_post = ev_post[(ev_post > 0.0) & (ev_post != 1.0)]
                if not ev_post.empty:
                    cum_post = float(ev_post.prod())
                    for px_f in ("Open", "High", "Low", "Close", "Dividends"):
                        if (px_f, sym_sp) in raw.columns:
                            raw.loc[raw.index <= today, (px_f, sym_sp)] *= cum_post
                    if ("Volume", sym_sp) in raw.columns:
                        raw.loc[raw.index <= today, ("Volume", sym_sp)] /= cum_post
    raw = raw.loc[raw.index <= today]

    missing_funds = [s for s in no_data if s in funds]
    if missing_funds:
        raise RuntimeError(f"Missing benchmark/style ETF data for {missing_funds}.")
    missing_equities = [s for s in no_data if s in symbols]
    if missing_equities and universe_mode != "sp500_pit":
        warnings.warn(
            f"No prices returned for {missing_equities}; omitted from panel (potential survivorship bias).",
            RuntimeWarning,
            stacklevel=2,
        )

    full_close = raw["Close"]
    full_splits = (
        raw["Stock Splits"]
        if "Stock Splits" in raw.columns.get_level_values(0)
        else pd.DataFrame(0.0, index=raw.index, columns=full_close.columns)
    )
    fx_prices = (
        full_close[[c for c in fx_symbols if c in full_close.columns]].copy()
        if fx_symbols
        else pd.DataFrame(index=raw.index)
    )

    # Trim main equity/ETF window to >= start
    win = raw.loc[raw.index >= pd.Timestamp(start)]
    fields = win.columns.get_level_values(0)
    close_all = win["Close"]
    adj_close_all = win["Adj Close"] if "Adj Close" in fields else close_all
    open_all = win["Open"]
    high_all = win["High"]
    low_all = win["Low"]
    vol_all = win["Volume"]
    div_all = (
        win["Dividends"]
        if "Dividends" in fields
        else pd.DataFrame(0.0, index=win.index, columns=close_all.columns)
    )
    split_all = (
        win["Stock Splits"]
        if "Stock Splits" in fields
        else pd.DataFrame(0.0, index=win.index, columns=close_all.columns)
    )

    bench = mkt.benchmark
    held = [sym for sym in symbols if sym in close_all.columns and close_all[sym].notna().sum() >= 60]
    if not held:
        raise RuntimeError("No requested equity has at least 60 trading bars in the window.")
    trading_dates, calendar_notes = _trading_calendar(mkt, close_all[held], adj_close_all[bench])
    trading_dates = trading_dates[trading_dates <= today]
    if len(trading_dates) < 60:
        raise RuntimeError(f"Insufficient trading dates ({len(trading_dates)}) in window.")

    rf_annual, rf_source = _causal_risk_free_rate(mkt, close_all, adj_close_all, trading_dates, simulated, ecb=ecb)
    rf_daily = (1.0 + rf_annual) ** (1.0 / float(ANN_FACTOR)) - 1.0

    etf_px = adj_close_all[funds].reindex(trading_dates).ffill()
    etf_ret = etf_px.pct_change()
    benchmark_ret = etf_ret[bench].rename(bench)
    style_benchmarks = pd.DataFrame(
        {
            name: etf_ret[long_leg] - (etf_ret[short_leg] if short_leg else rf_daily)
            for name, (long_leg, short_leg) in mkt.style_legs.items()
        },
        index=trading_dates,
    ).dropna(how="all")

    # Assemble base OHLCV + corporate-action panel
    price_rows: List[pd.DataFrame] = []
    for sym in held:
        c_raw = close_all[sym].reindex(trading_dates).astype(float)
        c_adj = adj_close_all[sym].reindex(trading_dates).astype(float)
        adj_mult = (c_adj / c_raw.where(c_raw > 0.0)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        o_adj = open_all[sym].reindex(trading_dates).astype(float) * adj_mult
        h_adj = high_all[sym].reindex(trading_dates).astype(float) * adj_mult
        l_adj = low_all[sym].reindex(trading_dates).astype(float) * adj_mult
        vol_s = vol_all[sym].reindex(trading_dates).astype(float)
        div_s = div_all[sym].reindex(trading_dates).fillna(0.0).astype(float)
        spl_s = split_all[sym].reindex(trading_dates).fillna(0.0).astype(float)

        df_sym = pd.DataFrame(
            {
                "date": trading_dates,
                "ticker": sym,
                "open": o_adj.to_numpy(dtype=float),
                "high": h_adj.to_numpy(dtype=float),
                "low": l_adj.to_numpy(dtype=float),
                "close": c_adj.to_numpy(dtype=float),
                "raw_close": c_raw.to_numpy(dtype=float),
                "volume": vol_s.to_numpy(dtype=float),
                "dollar_volume": (c_raw * vol_s).to_numpy(dtype=float),
                "dividends": div_s.to_numpy(dtype=float),
                "splits": spl_s.to_numpy(dtype=float),
                "rf_daily": rf_daily.to_numpy(dtype=float),
                "short_borrow_rate": np.full(len(trading_dates), mkt.short_borrow_rate / float(ANN_FACTOR)),
                "mkt_ret": benchmark_ret.to_numpy(dtype=float),
            }
        )
        price_rows.append(df_sym)

    panel = pd.concat(price_rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    panel = panel.dropna(subset=["open", "high", "low", "close"])

    # Add split_factor and true traded close_unadj for Barra dividend_yield & share restatement
    split_ready = panel[["raw_close", "splits"]].rename(columns={"raw_close": "close"})
    with_sf = add_split_factor(split_ready)
    panel["split_factor"] = with_sf["split_factor"].astype(float)
    panel["close_unadj"] = panel["raw_close"] * panel["split_factor"]
    panel["ret"] = panel["close"].groupby(level=1).pct_change()

    # Point-in-time fundamentals: SEC EDGAR (with filing red flags) or enriched multi-statement Yahoo
    accounts_converted: Dict[str, str] = {}
    sic_series: Optional[pd.Series] = None
    if use_edgar:
        client = edgar or EdgarClient()
        all_concepts = list(dict.fromkeys([*DEFAULT_CONCEPTS.keys(), *EXTENDED_CONCEPTS.keys()]))
        fund = client.fundamentals(
            held,
            trading_dates,
            fields=all_concepts,
            period_end_for=("shares_outstanding", "weighted_shares", "net_income", "revenue"),
            universe=pit_universe if universe_mode == "sp500_pit" else None,
        )
        if not fund.empty:
            for p_src, p_dst in (
                ("net_income_period_end", "net_income_fiscal_period"),
                ("revenue_period_end", "revenue_fiscal_period"),
            ):
                if p_src in fund.columns:
                    fund[p_dst] = pd.to_datetime(fund[p_src], errors="coerce")
            panel = panel.join(fund, how="left")
            if "shares_outstanding" in panel.columns or "weighted_shares" in panel.columns:
                cap_in = panel.assign(close=panel["raw_close"])
                sh_col = "shares_outstanding" if "shares_outstanding" in cap_in.columns else "weighted_shares"
                fb_col = "weighted_shares" if sh_col == "shares_outstanding" else None
                split_ev_rows = [
                    (day, sym_e, float(ratio))
                    for sym_e in full_splits.columns
                    if sym_e in set(held)
                    for day, ratio in pd.to_numeric(full_splits[sym_e], errors="coerce").dropna().items()
                    if ratio > 0.0 and ratio != 1.0
                ]
                panel["mkt_cap"] = market_cap(
                    cap_in,
                    price_col="close",
                    shares_col=sh_col,
                    fallback_shares_col=fb_col,
                    split_events=pd.DataFrame(split_ev_rows, columns=["date", "ticker", "ratio"]),
                )
            panel = panel.drop(columns=[c for c in panel.columns if c.endswith("_period_end")])
        try:
            sic_series = client.sic_codes(held, universe=pit_universe if universe_mode == "sp500_pit" else None)
        except Exception:
            sic_series = None
        # Optional SEC 8-K/10-K/10-Q filing red flags & earnings announcement flags
        try:
            sec_flags = sec_filing_panel(client, held, trading_dates)
            if isinstance(sec_flags, pd.DataFrame) and not sec_flags.empty:
                extra_cols = [c for c in sec_flags.columns if c not in panel.columns]
                if extra_cols:
                    panel = panel.join(sec_flags[extra_cols], how="left")
        except Exception:
            pass
    else:
        yahoo_fund = fetch_yahoo_pit_fundamentals(
            held,
            trading_dates,
            market=mkt,
            close_prices=close_all[held],
            splits=full_splits[[c for c in held if c in full_splits.columns]],
            fx_prices=fx_prices,
            fx_mode="ias21",
            include_fiscal_periods=True,
            include_earnings_dates=True,
            as_of=today,
            yf_module=source,
        )
        accounts_converted = dict(yahoo_fund.attrs.get("accounts_converted", {}))
        no_shares = yahoo_fund.attrs.get("no_share_count", [])
        if no_shares:
            warnings.warn(
                f"No share count from yfinance for {no_shares}; their market cap and value ratios stay NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
        join_cols = [c for c in yahoo_fund.columns if c not in panel.columns]
        panel = panel.join(yahoo_fund[join_cols], how="left")

    # Classifications, SIC industries, universe membership, and transaction cost schedules
    unique_syms = panel.index.get_level_values(1).unique()
    cls_table = mkt.classification(unique_syms).copy()
    gics_alias = {
        "Information Technology": "Tech",
        "Health Care": "HealthCare",
        "Communication Services": "CommSvcs",
        "Consumer Discretionary": "ConsDisc",
        "Consumer Staples": "ConsStaples",
        "Real Estate": "RealEstate",
    }
    extra_sectors: Dict[str, str] = {}
    extra_names: Dict[str, str] = {}
    if mkt.edgar:
        extra_sectors.update(US_SECTOR_LEADERS_50.sectors)
        extra_names.update(US_SECTOR_LEADERS_50.names)
    univ_meta = getattr(pit_universe, "metadata", None)
    if isinstance(univ_meta, pd.DataFrame) and not univ_meta.empty:
        if "gics_sector" in univ_meta.columns:
            for s_tk, s_val in univ_meta["gics_sector"].dropna().items():
                s_clean = str(s_val).strip()
                if s_clean:
                    extra_sectors[str(s_tk)] = gics_alias.get(s_clean, s_clean)
        if "name" in univ_meta.columns:
            for s_tk, n_val in univ_meta["name"].dropna().items():
                n_clean = str(n_val).strip()
                if n_clean:
                    extra_names[str(s_tk)] = n_clean
    unknown_sec = cls_table["sector"].isna() | (cls_table["sector"].astype(str) == "Unknown")
    if unknown_sec.any() and extra_sectors:
        mapped_sec = pd.Series(cls_table.index.map(extra_sectors.get), index=cls_table.index)
        cls_table.loc[unknown_sec, "sector"] = mapped_sec.loc[unknown_sec].fillna("Unknown")
    panel.attrs["company_names"] = {**extra_names, **dict(mkt.names)}

    t_lvl = panel.index.get_level_values(1)
    panel["sector"] = t_lvl.map(cls_table["sector"]).astype(object)
    panel["country"] = t_lvl.map(cls_table["country"]).astype(object)
    panel["exchange"] = t_lvl.map(cls_table["exchange"]).astype(object)
    if sic_series is not None and sic_series.notna().any():
        codes = pd.to_numeric(sic_series, errors="coerce")
        panel["sic"] = t_lvl.map(codes).astype(float)
        ff_ind = sic_to_industry(codes, scheme="ff12")
        mapped_ind = t_lvl.map(ff_ind)
        panel["industry"] = np.where(mapped_ind.notna(), mapped_ind, panel["sector"])
    else:
        panel["industry"] = panel["sector"]
    # If custom tickers remain "Unknown" without EDGAR SIC, map unmapped Unknowns using US_SECTOR_LEADERS_50/EUROZONE names
    panel["in_universe"] = pit_universe.mask(panel.index).to_numpy(dtype=bool)

    # Dynamic Abdi-Ranaldo (2017) 63d EDGE effective half-spread bounded by causal 21d ADV liquidity ceiling
    edge_df = EDGE(window_type="rolling", window_size=63, sign=False, output_col="edge_spread_63").compute(
        panel[["open", "high", "low", "close"]]
    )
    adv_21 = (
        panel["dollar_volume"]
        .where(panel["dollar_volume"] > 0.0)
        .groupby(level=1)
        .transform(lambda s: s.rolling(21, min_periods=1).median())
        .fillna(1.0e8)
    )
    adv_half_spread_cap = np.clip(0.00025 * np.sqrt(1.0e8 / adv_21.clip(lower=1.0e5)), 0.00015, 0.0050)
    raw_half_spread = (
        0.5
        * pd.to_numeric(edge_df["edge_spread_63"], errors="coerce")
        .groupby(level=1)
        .ffill()
        .fillna(2.0 * DEFAULT_HALF_SPREAD)
    )
    half_spread = np.minimum(raw_half_spread, adv_half_spread_cap).clip(lower=0.0001, upper=0.0050)
    ftt_rate = pd.Series(t_lvl.map(mkt.tax_rate_of).to_numpy(dtype=float), index=panel.index)
    panel["half_spread"] = half_spread.to_numpy(dtype=float)
    panel["ftt_rate"] = ftt_rate.to_numpy(dtype=float)
    panel["buy_cost"] = COMMISSION_RATE + panel["half_spread"] + panel["ftt_rate"]
    panel["sell_cost"] = COMMISSION_RATE + panel["half_spread"]

    surv_report = audit_survivorship(panel, universe=pit_universe, price_col="close", on_bias=on_bias)
    panel.attrs["survivorship"] = surv_report
    latest_date = pd.Timestamp(panel.index.get_level_values(0).max())

    notes: Dict[str, Any] = {
        "market": mkt.key,
        "market_name": mkt.name,
        "currency": mkt.currency,
        "currency_symbol": mkt.currency_symbol,
        "simulated": simulated,
        "fundamentals_source": fundamentals_source,
        "risk_free_source": rf_source,
        "universe": universe_label,
        "calendar": calendar_notes,
        "accounts_converted": accounts_converted,
        "survivorship": surv_report,
    }
    result = {
        "panel": panel,
        "market": mkt,
        "universe": pit_universe,
        "style_benchmarks": style_benchmarks,
        "benchmark_ret": benchmark_ret,
        "rf_annual": rf_annual,
        "latest_date": latest_date,
        "notes": notes,
    }
    if cache_p and meta_p:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        serializable_notes = {k: v for k, v in notes.items() if k != "survivorship"}
        to_cache = {
            "panel": panel,
            "style_benchmarks": style_benchmarks,
            "benchmark_ret": benchmark_ret,
            "rf_annual": rf_annual,
            "latest_date": latest_date,
            "notes": dict(serializable_notes),
        }
        pd.to_pickle(to_cache, cache_p)
        meta_p.write_text(
            json.dumps({"request": cache_key, "created": today.strftime("%Y-%m-%d"), "notes": serializable_notes}, indent=2),
            encoding="utf-8",
        )
    return result


# ---------------------------------------------------------------------------
# Stage 2: Full 71-Factor Equity Catalogue & Closed-Exchange Holiday Carry
# ---------------------------------------------------------------------------


def compute_full_factor_catalogue(
    panel: pd.DataFrame,
    market: EquityMarket,
) -> Dict[str, Any]:
    """
    Compute all available equity factors from the 71-factor ``EQUITY_FACTORS`` catalogue.

    Raw factor values are returned alongside their pre-committed ``signs`` and
    ``holding_bars`` so downstream combiners and ``evaluate_factor_zoo`` orient
    each factor exactly once without double sign-flipping.
    """
    avail_names = available_equity_factors(panel)
    raw_factors = compute_equity_factors(
        panel,
        names=avail_names,
        price_col="close",
        return_col="ret",
        universe_col="in_universe",
        cap_col="mkt_cap",
        industry_col="industry",
        oriented=False,
    )
    # Drop any factor column that is 100% NaN on the active sample window (e.g. insufficient history).
    non_empty = [c for c in raw_factors.columns if raw_factors[c].notna().sum() >= 20]
    raw_factors = raw_factors[non_empty]

    latest_carried: List[str] = []
    if market.calendar_min_share is not None:
        raw_factors, latest_carried = carry_panel_columns_over_holidays(panel.index, raw_factors, limit=3)

    catalogue = equity_factor_table()
    signs = {c: int(EQUITY_FACTORS[c].sign) for c in raw_factors.columns}
    holding_bars = {c: int(EQUITY_FACTORS[c].holding_bars) for c in raw_factors.columns}
    by_speed = {
        speed: [c for c in raw_factors.columns if EQUITY_FACTORS[c].speed == speed]
        for speed in ("fast", "medium", "slow")
    }
    by_origin = {
        origin: [c for c in raw_factors.columns if EQUITY_FACTORS[c].origin == origin]
        for origin in ("style", "published", "new")
    }
    return {
        "raw_factors": raw_factors,
        "available_names": list(raw_factors.columns),
        "skipped_names": [c for c in EQUITY_FACTORS if c not in raw_factors.columns],
        "signs": signs,
        "holding_bars": holding_bars,
        "by_speed": by_speed,
        "by_origin": by_origin,
        "catalogue": catalogue.loc[list(raw_factors.columns)],
        "holiday_carried_tickers": latest_carried,
    }


# ---------------------------------------------------------------------------
# Stage 3: Fundamental Multi-Factor Risk Model & Market Regime Detection
# ---------------------------------------------------------------------------


def fit_fundamental_risk_model_and_regimes(
    panel: pd.DataFrame,
    market: EquityMarket,
    benchmark_ret: pd.Series,
    latest_date: pd.Timestamp,
) -> Dict[str, Any]:
    """
    Fit Barra-style ``FactorRiskModel`` (with Eigenfactor & volatility regime) and online regime detectors.
    """
    is_multi_exchange = market.calendar_min_share is not None
    n_tickers = int(panel.index.get_level_values(1).nunique())

    styles = style_characteristics(panel, universe_col="in_universe")
    active_styles = [c for c in styles.columns if styles[c].notna().sum() >= max(30, n_tickers * 3)]

    risk_panel = panel.join(styles[active_styles], how="left")
    min_group = max(2, min(5, n_tickers // 5)) if n_tickers < 30 else max(3, min(8, n_tickers // 8))
    risk_panel["risk_industry"] = fold_thin_groups(
        risk_panel,
        group_col="industry",
        min_names=min_group,
        min_keep=max(1, min_group - 1),
        universe_col="in_universe",
        other="OtherIndustry",
        lookback_bars=5 if is_multi_exchange else 1,
    )
    n_ind = int(risk_panel["risk_industry"].nunique())

    use_country = is_multi_exchange and int(risk_panel["country"].nunique()) > 1 and n_tickers >= 20
    if use_country:
        min_cty = max(2, min(4, n_tickers // 10))
        risk_panel["risk_country"] = fold_thin_groups(
            risk_panel,
            group_col="country",
            min_names=min_cty,
            min_keep=max(1, min_cty - 1),
            universe_col="in_universe",
            other="OtherEurozone",
            lookback_bars=5,
        )
        n_cty = int(risk_panel["risk_country"].nunique())
    else:
        n_cty = 0

    # Ensure positive cross-sectional degrees of freedom (~35% DoF cushion) across 10..500+ stock panels.
    target_est = max(6, int(0.68 * n_tickers))
    free_groups = 1 + max(n_ind - 1, 0) + (max(n_cty - 1, 0) if use_country else 0)
    max_styles = max(2, target_est - free_groups)
    active_styles = active_styles[:max_styles]
    min_assets_cfg = None if n_tickers >= 100 else max(5, min(target_est, n_tickers - 2))

    if "mkt_cap" in risk_panel.columns and risk_panel["mkt_cap"].notna().any():
        has_cap_day = risk_panel["mkt_cap"].gt(0.0).groupby(level=0).transform("any")
        risk_panel["reg_weight"] = np.where(has_cap_day, risk_panel["mkt_cap"], 1.0)
        weight_col: Optional[str] = "reg_weight"
    else:
        weight_col = None

    min_hist = min(126, max(40, int(panel.index.get_level_values(0).nunique() // 4)))
    risk_model = FactorRiskModel(
        style_factors=active_styles,
        industry_col="risk_industry",
        country_col="risk_country" if use_country else None,
        return_col="ret",
        weight_col=weight_col,
        universe_col="in_universe",
        regime_half_life=21.0,
        min_assets=min_assets_cfg,
        min_history=min_hist,
        eigen_adjust=True,
        eigen_simulations=64,
        max_stale_bars=3 if is_multi_exchange else 0,
        ann_factor=ANN_FACTOR,
    ).fit(risk_panel)

    cov_latest = risk_model.covariance(latest_date, on_missing="drop")
    spec_var_latest = risk_model.specific_variance(latest_date, on_missing="drop")
    spec_vol_daily = np.sqrt(spec_var_latest.clip(lower=1e-10))
    spec_vol_ann = spec_vol_daily * np.sqrt(float(ANN_FACTOR))
    exposures_latest = risk_model.exposures(latest_date, on_missing="drop")

    # Online Statistical Jump Model + Rolling Mahalanobis Turbulence Index
    mkt_s = benchmark_ret.loc[benchmark_ret.index <= latest_date].dropna()
    sjm_min = min(90, max(35, len(mkt_s) // 3))
    sjm = StatisticalJumpModel(n_states=2, jump_penalty=20.0, random_state=42).predict_online(
        mkt_s, window_size=min(252, max(60, len(mkt_s))), min_obs=sjm_min, refit_step=21
    )
    sjm_clean = sjm.dropna()
    bull_prob = float(sjm_clean["bull_prob"].iloc[-1]) if not sjm_clean.empty else 0.75
    stress_prob = float(np.clip(1.0 - bull_prob, 0.0, 1.0))

    ret_wide = panel["ret"].unstack("ticker").loc[:latest_date]
    ret_complete = ret_wide.ffill(limit=2).fillna(0.0)
    turb_win = min(126, max(42, len(ret_complete) // 3))
    turb_raw = RiskMetrics.turbulence_index(
        ret_complete, component="turbulence", window_type="rolling", window_size=turb_win
    )
    turb_series = (turb_raw.iloc[:, 0] if isinstance(turb_raw, pd.DataFrame) else turb_raw).dropna()
    if len(turb_series) >= 10:
        latest_turb = float(turb_series.iloc[-1])
        turb_pct = float((turb_series <= latest_turb).mean())
    else:
        latest_turb, turb_pct = 0.0, 0.50

    # Smooth causal risk budget multiplier in [0.55, 1.00]: 1.0 in calm markets, tapering in joint jump+turbulence stress
    stress_intensity = 0.65 * max(0.0, stress_prob - 0.35) / 0.65 + 0.35 * max(0.0, turb_pct - 0.75) / 0.25
    regime_scalar = float(np.clip(1.0 - 0.45 * np.clip(stress_intensity, 0.0, 1.0), 0.55, 1.0))
    regime_label = "stress" if (stress_prob > 0.50 or turb_pct > 0.92) else ("watch" if regime_scalar < 0.88 else "calm")

    return {
        "risk_model": risk_model,
        "risk_panel": risk_panel,
        "style_columns": active_styles,
        "cov_latest": cov_latest,
        "spec_vol_daily": spec_vol_daily,
        "spec_vol_ann": spec_vol_ann,
        "exposures_latest": exposures_latest,
        "sjm_regimes": sjm_clean,
        "turbulence_series": turb_series,
        "bull_prob": bull_prob,
        "stress_prob": stress_prob,
        "latest_turbulence": latest_turb,
        "turbulence_percentile": turb_pct,
        "regime_scalar": regime_scalar,
        "regime_label": regime_label,
    }


# ---------------------------------------------------------------------------
# Stage 4: Walk-Forward Multi-Horizon Alpha Combination (5d, 21d, 63d)
# ---------------------------------------------------------------------------


def _weighted_cs_blend(
    components: Sequence[Tuple[pd.Series, float]],
    index: pd.MultiIndex,
    universe: Optional[pd.Series],
    name: str,
) -> pd.Series:
    """Blend cross-sectionally standardized signals over the components available on each row."""
    num = pd.Series(0.0, index=index, dtype=float)
    den = pd.Series(0.0, index=index, dtype=float)
    for ser, w in components:
        if ser is None or w == 0.0:
            continue
        z = _cs_zscore_series(ser.reindex(index), universe=universe)
        ok = z.notna()
        num = num + np.where(ok, float(w) * z.fillna(0.0), 0.0)
        den = den + np.where(ok, abs(float(w)), 0.0)
    blended = (num / den.where(den > 0.0)).where(den > 0.0).rename(name)
    return _cs_zscore_series(blended, universe=universe).rename(name)


def combine_multi_horizon_alphas(
    panel: pd.DataFrame,
    factor_bundle: Dict[str, Any],
    market: EquityMarket,
) -> Dict[str, Any]:
    """
    Build strictly causal out-of-sample multi-horizon alpha combinations at 5d, 21d, and 63d.
    """
    raw_factors: pd.DataFrame = factor_bundle["raw_factors"]
    signs: Dict[str, int] = factor_bundle["signs"]
    by_speed: Dict[str, List[str]] = factor_bundle["by_speed"]
    closed_bars = 3 if market.calendar_min_share is not None else 0

    # Align universe & returns to raw_factors index (which includes any holiday-carried rows with ret=NaN)
    full_idx = raw_factors.index
    in_univ = panel["in_universe"].reindex(full_idx)
    if market.calendar_min_share is not None:
        in_univ = in_univ.groupby(level=1).ffill(limit=3)
    in_univ = in_univ.where(in_univ.notna(), False).astype(bool)
    ret_aligned = panel["ret"].reindex(full_idx)

    n_dates = int(full_idx.get_level_values(0).nunique())
    min_train = min(378, max(90, n_dates // 3))
    min_fac_all = max(3, min(10, raw_factors.shape[1] // 3))

    # 1. Parameter-free Equal-Weight Oriented Rank Composite & Factor-Momentum Composite
    ew_all = equal_weight_composite(
        raw_factors, signs=signs, universe=in_univ, min_factors=min_fac_all, name="ew_all"
    )
    fmom_lookback = min(252, max(63, n_dates // 3))
    fmom_all = factor_momentum_composite(
        raw_factors,
        ret_aligned,
        universe=in_univ,
        lookback=fmom_lookback,
        min_history=max(30, fmom_lookback // 2),
        lag=1,
        min_factors=min_fac_all,
        name="fmom_all",
    )

    fast_cols = list(dict.fromkeys([*by_speed["fast"], *by_speed["medium"]])) or list(raw_factors.columns)
    slow_cols = list(dict.fromkeys([*by_speed["slow"], *by_speed["medium"]])) or list(raw_factors.columns)
    ew_fast = equal_weight_composite(
        raw_factors[fast_cols],
        signs=signs,
        universe=in_univ,
        min_factors=max(2, len(fast_cols) // 3),
        name="ew_fast",
    )
    ew_slow = equal_weight_composite(
        raw_factors[slow_cols],
        signs=signs,
        universe=in_univ,
        min_factors=max(2, len(slow_cols) // 3),
        name="ew_slow",
    )

    # 2. Walk-Forward Ridge Combinations at 5d, 21d, and 63d (strictly causal: d + lag + h + embargo <= t)
    wf_ridge_5d = walk_forward_combination(
        raw_factors[fast_cols],
        ret_aligned,
        horizon=5,
        ridge=0.5,
        universe=in_univ,
        min_train=min_train,
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=max(2, len(fast_cols) // 3),
        allow_closed_bars=closed_bars,
        name="wf_ridge_5d",
    )
    wf_ridge_21d, ridge_weights_21d = walk_forward_combination(
        raw_factors,
        ret_aligned,
        horizon=21,
        ridge=0.5,
        universe=in_univ,
        min_train=min_train,
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=min_fac_all,
        allow_closed_bars=closed_bars,
        return_weights=True,
        name="wf_ridge_21d",
    )
    wf_ridge_63d = walk_forward_combination(
        raw_factors[slow_cols],
        ret_aligned,
        horizon=63,
        ridge=1.0,
        universe=in_univ,
        min_train=min(min_train, max(60, n_dates - 90)),
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=max(2, len(slow_cols) // 3),
        allow_closed_bars=closed_bars,
        name="wf_ridge_63d",
    )

    # 3. Walk-Forward Nonlinear Histogram Gradient Boosted Trees (shallow depth=2, heavy L2 regularization)
    gbdt_est = HistGradientBoostingRegressor(
        max_depth=2,
        max_iter=35,
        learning_rate=0.05,
        min_samples_leaf=25,
        l2_regularization=5.0,
        random_state=42,
    )
    wf_gbdt_21d = walk_forward_combination(
        raw_factors,
        ret_aligned,
        horizon=21,
        estimator=gbdt_est,
        universe=in_univ,
        min_train=min_train,
        refit_every=42,
        train_step=5,
        embargo=1,
        lag=1,
        min_features=min_fac_all,
        allow_closed_bars=closed_bars,
        name="wf_gbdt_21d",
    )

    # 4. Kelly-Malamud-Pedersen (2023) Principal Portfolios Cross-Predictability (singular-value shrunk)
    n_assets = int(full_idx.get_level_values(1).nunique())
    pp_min_obs = min(180, max(60, n_dates // 3))
    pp_window = min(504, max(126, n_dates - 30))
    if n_assets <= 55:
        sig_wide = ew_all.unstack(level=1)
        ret_wide = ret_aligned.unstack(level=1).reindex(columns=sig_wide.columns)
        pp_pos = principal_portfolios(
            sig_wide,
            ret_wide,
            horizon=21,
            window=pp_window,
            n_components=min(5, max(2, n_assets // 4)),
            refit_every=21,
            embargo=1,
            min_obs=pp_min_obs,
            singular_value_weighted=True,
            allow_closed_bars=closed_bars,
        )
        pp_cross_21d = pp_pos.stack(future_stack=True).reindex(full_idx).rename("pp_cross_21d")
    else:
        # For large universes (e.g. 500+ S&P 500 names), run Principal Portfolios on industry portfolios
        ind_map = panel["industry"].reindex(full_idx).groupby(level=1).ffill()
        tmp = pd.DataFrame({"sig": ew_all, "ret": ret_aligned, "ind": ind_map}, index=full_idx).dropna(subset=["ind"])
        ind_sig = tmp.groupby([tmp.index.get_level_values(0), "ind"])["sig"].mean().unstack("ind")
        ind_ret = tmp.groupby([tmp.index.get_level_values(0), "ind"])["ret"].mean().unstack("ind")
        common_cols = sorted(set(ind_sig.columns) & set(ind_ret.columns))
        pp_ind = principal_portfolios(
            ind_sig[common_cols],
            ind_ret[common_cols],
            horizon=21,
            window=pp_window,
            n_components=min(5, len(common_cols)),
            refit_every=21,
            embargo=1,
            min_obs=pp_min_obs,
            singular_value_weighted=True,
            allow_closed_bars=closed_bars,
        )
        ind_long = pp_ind.stack(future_stack=True).rename("pp_ind")
        lookup_idx = pd.MultiIndex.from_arrays(
            [full_idx.get_level_values(0), ind_map.to_numpy()], names=["date", "ind"]
        )
        pp_cross_21d = pd.Series(ind_long.reindex(lookup_idx).to_numpy(dtype=float), index=full_idx, name="pp_cross_21d")

    # 5. Assemble Horizon Sleeves (alpha_5d, alpha_21d, alpha_63d) & Master Multi-Horizon Composite
    alpha_5d = _weighted_cs_blend(
        [(wf_ridge_5d, 0.50), (ew_fast, 0.35), (pp_cross_21d, 0.15)],
        index=full_idx,
        universe=in_univ,
        name="alpha_5d",
    )
    alpha_21d = _weighted_cs_blend(
        [
            (wf_ridge_21d, 0.35),
            (wf_gbdt_21d, 0.20),
            (ew_all, 0.25),
            (fmom_all, 0.10),
            (pp_cross_21d, 0.10),
        ],
        index=full_idx,
        universe=in_univ,
        name="alpha_21d",
    )
    alpha_63d = _weighted_cs_blend(
        [(wf_ridge_63d, 0.55), (ew_slow, 0.35), (fmom_all, 0.10)],
        index=full_idx,
        universe=in_univ,
        name="alpha_63d",
    )
    alpha_composite = _weighted_cs_blend(
        [
            (alpha_5d, HORIZON_PRIORS["alpha_5d"]),
            (alpha_21d, HORIZON_PRIORS["alpha_21d"]),
            (alpha_63d, HORIZON_PRIORS["alpha_63d"]),
        ],
        index=full_idx,
        universe=in_univ,
        name="alpha_composite",
    )

    combinations = pd.DataFrame(
        {
            "ew_all": ew_all,
            "fmom_all": fmom_all,
            "wf_ridge_5d": wf_ridge_5d,
            "wf_ridge_21d": wf_ridge_21d,
            "wf_ridge_63d": wf_ridge_63d,
            "wf_gbdt_21d": wf_gbdt_21d,
            "pp_cross_21d": pp_cross_21d,
            "alpha_5d": alpha_5d,
            "alpha_21d": alpha_21d,
            "alpha_63d": alpha_63d,
            "alpha_composite": alpha_composite,
        },
        index=full_idx,
    )
    return {
        "combinations": combinations,
        "in_universe": in_univ,
        "ridge_weights_21d": ridge_weights_21d,
    }


# ---------------------------------------------------------------------------
# Stage 5: Calibrated % Expected Return Forecasts & Multiple-Testing Evidence
# ---------------------------------------------------------------------------


def _causal_forward_returns(
    close_series: pd.Series,
    horizon: int,
    latest_date: pd.Timestamp,
) -> pd.Series:
    """
    Forward simple ``horizon``-bar return strictly truncated so ``t + horizon <= latest_date``.

    Rows whose forward payoff extends past ``latest_date`` are ``NaN``, guaranteeing zero lookahead.
    """
    px_wide = close_series.unstack(level=1).sort_index().loc[:latest_date]
    # Carry price up to 3 closed-exchange bars ONLY for measuring realized multi-day forward return on holiday panels
    px_carried = px_wide.ffill(limit=3)
    fwd = px_carried.shift(-int(horizon)) / px_carried - 1.0
    # Strictly mask rows where terminal date > latest_date (already NaN from shift(-h) on sliced px_wide)
    return fwd.stack(future_stack=True).rename(f"fwd_ret_{int(horizon)}")


def _shrunk_oos_ic(
    score: pd.Series,
    fwd_ret: pd.Series,
    horizon: int,
    prior_ic: float = 0.025,
    prior_tau: float = 0.025,
) -> Dict[str, float]:
    """
    Empirical-Bayes Newey-West shrunk out-of-sample cross-sectional Spearman rank IC.
    """
    common = score.index.intersection(fwd_ret.index)
    ic_df = cross_sectional_ic(score.reindex(common), fwd_ret.reindex(common), min_names=5)
    ic_series = ic_df.iloc[:, 0].dropna()
    n_obs = len(ic_series)
    if n_obs < 15:
        return {
            "raw_ic": np.nan,
            "ic_t": np.nan,
            "ic_se": np.nan,
            "shrunk_ic": prior_ic,
            "n_dates": int(n_obs),
        }
    vals = ic_series.to_numpy(dtype=float)
    mean_ic = float(np.mean(vals))
    # Newey-West standard error accounting for (horizon - 1) overlapping daily observations
    max_lag = max(1, int(horizon) - 1)
    centered = vals - mean_ic
    gamma0 = float(np.dot(centered, centered) / n_obs)
    nw_var = gamma0
    for k in range(1, min(max_lag + 1, n_obs - 1)):
        weight = 1.0 - k / float(max_lag + 1)
        cov_k = float(np.dot(centered[k:], centered[:-k]) / n_obs)
        nw_var += 2.0 * weight * cov_k
    nw_var = max(nw_var, 0.25 * gamma0) / float(n_obs)
    se = float(np.sqrt(max(nw_var, 1e-12)))
    t_stat = mean_ic / se if se > 0.0 else 0.0

    # Empirical Bayes precision-weighted shrinkage toward conservative positive prior
    w_eb = (prior_tau ** 2) / (prior_tau ** 2 + se ** 2)
    shrunk = float(np.clip(w_eb * mean_ic + (1.0 - w_eb) * prior_ic, -0.04, 0.12))
    return {
        "raw_ic": mean_ic,
        "ic_t": float(t_stat),
        "ic_se": se,
        "shrunk_ic": shrunk,
        "n_dates": int(n_obs),
    }


def calibrate_return_forecasts_and_evidence(
    panel: pd.DataFrame,
    factor_bundle: Dict[str, Any],
    alpha_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    market: EquityMarket,
    benchmark_ret: pd.Series,
    rf_annual: pd.Series,
    latest_date: pd.Timestamp,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """
    Convert unitless alpha z-scores into calibrated ``%`` active & total return forecasts,
    compute per-stock FTT/spread net edge, and run multiple-testing factor-zoo evaluation.
    """
    combs: pd.DataFrame = alpha_bundle["combinations"]
    in_univ: pd.Series = alpha_bundle["in_universe"]
    raw_factors: pd.DataFrame = factor_bundle["raw_factors"]
    signs: Dict[str, int] = factor_bundle["signs"]

    fwd_5 = _causal_forward_returns(panel["close"], 5, latest_date)
    fwd_21 = _causal_forward_returns(panel["close"], 21, latest_date)
    fwd_63 = _causal_forward_returns(panel["close"], 63, latest_date)

    ic_stats = {
        5: _shrunk_oos_ic(combs["alpha_5d"].where(in_univ), fwd_5, horizon=5, prior_ic=0.020),
        21: _shrunk_oos_ic(combs["alpha_21d"].where(in_univ), fwd_21, horizon=21, prior_ic=0.028),
        63: _shrunk_oos_ic(combs["alpha_63d"].where(in_univ), fwd_63, horizon=63, prior_ic=0.035),
        "composite_21": _shrunk_oos_ic(combs["alpha_composite"].where(in_univ), fwd_21, horizon=21, prior_ic=0.030),
    }

    # Latest cross-section of investable universe stocks on latest_date
    latest_scores = combs.xs(latest_date, level=0)
    latest_univ_mask = in_univ.xs(latest_date, level=0)
    active_tickers = sorted(latest_univ_mask[latest_univ_mask].index.astype(str))

    # Latest prices & transaction costs (carrying up to 3 bars if one Eurozone exchange was closed on latest_date)
    sub_panel = panel.loc[panel.index.get_level_values(0) <= latest_date]
    latest_snap = sub_panel.groupby(level=1).last().reindex(active_tickers)

    spec_vol_d = risk_bundle["spec_vol_daily"].reindex(active_tickers)
    med_spec = float(spec_vol_d.median()) if spec_vol_d.notna().any() else 0.015
    spec_vol_d = spec_vol_d.fillna(med_spec)
    spec_vol_a = spec_vol_d * np.sqrt(float(ANN_FACTOR))

    exposures = risk_bundle["exposures_latest"].reindex(active_tickers)
    if "beta" in exposures.columns:
        # Barra style exposure 'beta' is standardized; map back to approximate market beta around 1.0
        beta_est = (1.0 + 0.30 * exposures["beta"].fillna(0.0)).clip(0.25, 2.25)
    else:
        beta_est = pd.Series(1.0, index=active_tickers, dtype=float)

    z5 = latest_scores["alpha_5d"].reindex(active_tickers).fillna(0.0)
    z21 = latest_scores["alpha_21d"].reindex(active_tickers).fillna(0.0)
    z63 = latest_scores["alpha_63d"].reindex(active_tickers).fillna(0.0)
    z_comp = latest_scores["alpha_composite"].reindex(active_tickers).fillna(0.0)

    # Grinold-Kahn fundamental law active return forecasts: E[r_active(h)] = IC_shrunk(h) * (sigma_spec * sqrt(h)) * z_h
    ic5 = max(float(ic_stats[5]["shrunk_ic"]), 0.005)
    ic21 = max(float(ic_stats[21]["shrunk_ic"]), 0.005)
    ic63 = max(float(ic_stats[63]["shrunk_ic"]), 0.005)
    ic_comp = max(float(ic_stats["composite_21"]["shrunk_ic"]), 0.005)

    exp_act_5d = ic5 * (spec_vol_d * np.sqrt(5.0)) * z5
    exp_act_21d = (
        0.65 * (ic21 * (spec_vol_d * np.sqrt(21.0)) * z21)
        + 0.35 * (ic_comp * (spec_vol_d * np.sqrt(21.0)) * z_comp)
    )
    exp_act_63d = ic63 * (spec_vol_d * np.sqrt(63.0)) * z63
    # Annualized active return forecast consistent with monthly (21d) rebalance horizon blended with 63d persistence
    exp_act_ann = 0.70 * (exp_act_21d * (float(ANN_FACTOR) / 21.0)) + 0.30 * (exp_act_63d * (float(ANN_FACTOR) / 63.0))

    rf_latest = float(rf_annual.loc[:latest_date].iloc[-1]) if len(rf_annual.loc[:latest_date]) else 0.03
    sys_ann = rf_latest + beta_est * ASSUMED_ERP_ANNUAL
    sys_21d = (1.0 + sys_ann) ** (21.0 / float(ANN_FACTOR)) - 1.0
    exp_tot_21d = sys_21d + exp_act_21d
    exp_tot_ann = sys_ann + exp_act_ann

    buy_cost = latest_snap["buy_cost"].fillna(COMMISSION_RATE + DEFAULT_HALF_SPREAD)
    sell_cost = latest_snap["sell_cost"].fillna(COMMISSION_RATE + DEFAULT_HALF_SPREAD)
    ftt_rate = latest_snap["ftt_rate"].fillna(0.0)
    rt_cost_bps = (buy_cost + sell_cost) * 1e4
    net_edge_21d_bps = exp_act_21d * 1e4 - rt_cost_bps

    company_names = dict(panel.attrs.get("company_names", {}))
    forecast_table = pd.DataFrame(
        {
            "company": [company_names.get(t, market.names.get(t, t)) for t in active_tickers],
            "sector": latest_snap["sector"].astype(str),
            "country": latest_snap["country"].astype(str),
            "exchange": latest_snap["exchange"].astype(str),
            "price": latest_snap["raw_close"].astype(float),
            "mkt_cap_bn": latest_snap.get("mkt_cap", pd.Series(np.nan, index=active_tickers)).astype(float) / 1e9,
            "alpha_5d": z5,
            "alpha_21d": z21,
            "alpha_63d": z63,
            "alpha_composite": z_comp,
            "exp_active_5d_pct": exp_act_5d * 100.0,
            "exp_active_21d_pct": exp_act_21d * 100.0,
            "exp_active_63d_pct": exp_act_63d * 100.0,
            "exp_active_ann_pct": exp_act_ann * 100.0,
            "exp_total_21d_pct": exp_tot_21d * 100.0,
            "exp_total_ann_pct": exp_tot_ann * 100.0,
            "spec_vol_ann_pct": spec_vol_a * 100.0,
            "beta": beta_est,
            "buy_cost_bps": buy_cost * 1e4,
            "sell_cost_bps": sell_cost * 1e4,
            "ftt_bps": ftt_rate * 1e4,
            "roundtrip_cost_bps": rt_cost_bps,
            "net_edge_21d_bps": net_edge_21d_bps,
        },
        index=pd.Index(active_tickers, name="ticker"),
    ).sort_values("exp_active_21d_pct", ascending=False)
    forecast_table["rank"] = np.arange(1, len(forecast_table) + 1)

    # Multiple-testing factor evidence & honest net-of-cost factor zoo scorecard
    eval_cols = ["ew_all", "fmom_all", "wf_ridge_21d", "wf_gbdt_21d", "alpha_composite"]
    zoo_factors = pd.concat(
        [raw_factors, combs[[c for c in eval_cols if combs[c].notna().sum() >= 30]]],
        axis=1,
    )
    all_signs = {**signs, **{c: +1 for c in eval_cols}}
    all_holds = {**factor_bundle["holding_bars"], **{c: 21 for c in eval_cols}}

    # Per-(date, ticker) one-way cost in bps (commission + half-spread + half of purchase FTT per leg)
    one_way_bps = ((panel["buy_cost"] + panel["sell_cost"]) * 0.5 * 1e4).reindex(zoo_factors.index)
    one_way_bps = one_way_bps.groupby(level=1).ffill().fillna(5.0)

    controls = [c for c in TEXTBOOK_CONTROLS if c in zoo_factors.columns]
    labels_df = pd.DataFrame(index=zoo_factors.columns)
    labels_df["theme"] = [EQUITY_FACTORS[c].theme if c in EQUITY_FACTORS else "combination" for c in zoo_factors.columns]
    labels_df["origin"] = [EQUITY_FACTORS[c].origin if c in EQUITY_FACTORS else "combination" for c in zoo_factors.columns]

    registry = TrialRegistry(ann_factor=ANN_FACTOR)
    all_dates = panel.index.get_level_values(0).unique().sort_values()
    zoo_start = all_dates[min(252, max(0, len(all_dates) - 504))] if len(all_dates) > 300 else all_dates[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        zoo_result = evaluate_factor_zoo(
            zoo_factors,
            panel["ret"].reindex(zoo_factors.index),
            signs=all_signs,
            holding_bars=all_holds,
            universe=in_univ,
            cost_bps=one_way_bps,
            borrow_bps=float(market.short_borrow_rate) * 1e4,
            quantiles=min(5, max(3, len(active_tickers) // 4)),
            lag=1,
            start=zoo_start,
            end=latest_date,
            controls=controls if len(controls) >= 2 else None,
            market=benchmark_ret.loc[:latest_date],
            registry=registry,
            labels=labels_df,
            n_boot=int(n_boot),
        )
        ic_evidence = factor_evidence(
            zoo_factors.reindex(fwd_21.index),
            fwd_21,
            horizon=21,
            signs=all_signs,
        )

    return {
        "forecast_table": forecast_table,
        "ic_calibration": ic_stats,
        "effective_ic_21d": ic_comp,
        "zoo_result": zoo_result,
        "ic_evidence": ic_evidence,
        "trial_registry": registry,
    }


# ---------------------------------------------------------------------------
# Stage 6: Tax- & Cost-Aware Conic MVO + Gârleanu-Pedersen Dynamic Portfolio
# ---------------------------------------------------------------------------


def parse_current_holdings(
    holdings_path: Optional[str],
    prices: pd.Series,
    capital: float,
    fallback_prices: Optional[pd.Series] = None,
) -> Tuple[pd.Series, pd.Series, float]:
    """
    Read optional ``--holdings`` CSV or JSON into ``(current_shares, current_weights, effective_capital)``.

    Supports CSV columns ``ticker,shares`` (with optional ``price``) or ``ticker,weight``,
    or JSON ``{"AAPL": 50, ...}`` / ``{"weights": {"AAPL": 1.0}}`` / ``{"shares": {"AAPL": 50}}``.
    Any non-zero holding outside the active universe ``prices.index`` is preserved in the
    returned Series (priced via ``fallback_prices`` or CSV ``price``) so its market value
    is included in ``effective_capital`` and Stage 7 generates explicit liquidation orders.
    """
    tickers = pd.Index(prices.index.astype(str), name="ticker")
    zero_shares = pd.Series(0.0, index=tickers, dtype=float)
    zero_weights = pd.Series(0.0, index=tickers, dtype=float)
    if not holdings_path:
        return zero_shares, zero_weights, float(capital)

    path = Path(holdings_path)
    if not path.is_file():
        raise FileNotFoundError(f"Holdings file not found: {holdings_path}")

    csv_prices: Optional[pd.Series] = None
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError("JSON holdings must be a {ticker: shares_or_weight} object.")
        if "weights" in data and isinstance(data["weights"], Mapping):
            raw = pd.Series({str(k).strip().upper(): float(v) for k, v in data["weights"].items()}, dtype=float)
            df = pd.DataFrame({"weight": raw})
        elif "shares" in data and isinstance(data["shares"], Mapping):
            raw = pd.Series({str(k).strip().upper(): float(v) for k, v in data["shares"].items()}, dtype=float)
            df = pd.DataFrame({"shares": raw})
        else:
            raw = pd.Series({str(k).strip().upper(): float(v) for k, v in data.items()}, dtype=float)
            has_float_literal = any(isinstance(v, float) and not isinstance(v, bool) for v in data.values())
            has_fraction = bool(len(raw) and ((raw.abs() % 1.0) > 1e-9).any())
            is_weights = bool(
                len(raw)
                and float(raw.abs().sum()) <= 2.5
                and (raw.abs() <= 1.0).all()
                and (has_float_literal or has_fraction)
            )
            df = pd.DataFrame({"weight" if is_weights else "shares": raw})
    else:
        tab = pd.read_csv(path)
        cols_lower = {c.strip().lower(): c for c in tab.columns}
        t_col = cols_lower.get("ticker") or cols_lower.get("symbol") or tab.columns[0]
        tab["__ticker"] = tab[t_col].astype(str).str.strip().str.upper()
        tab = tab.groupby("__ticker", as_index=True).last()
        if "price" in cols_lower:
            csv_prices = pd.to_numeric(tab[cols_lower["price"]], errors="coerce")
        if "shares" in cols_lower or "quantity" in cols_lower:
            s_col = cols_lower.get("shares") or cols_lower["quantity"]
            df = pd.DataFrame({"shares": pd.to_numeric(tab[s_col], errors="coerce").fillna(0.0)})
        elif "weight" in cols_lower or "weights" in cols_lower:
            w_col = cols_lower.get("weight") or cols_lower["weights"]
            df = pd.DataFrame({"weight": pd.to_numeric(tab[w_col], errors="coerce").fillna(0.0)})
        else:
            raise ValueError("Holdings CSV must contain a 'shares' (or 'quantity') or 'weight' column.")

    val_col = "shares" if "shares" in df.columns else "weight"
    extra_held = [t for t in df.index.astype(str) if t not in set(tickers) and abs(float(df.loc[t, val_col])) > 1e-12]
    all_idx = tickers.append(pd.Index(extra_held, name="ticker")) if extra_held else tickers

    px_all = prices.reindex(all_idx).astype(float)
    if fallback_prices is not None:
        px_all = px_all.where(px_all.notna() & (px_all > 0.0), fallback_prices.reindex(all_idx).astype(float))
    if csv_prices is not None:
        px_all = px_all.where(px_all.notna() & (px_all > 0.0), csv_prices.reindex(all_idx).astype(float))

    unpriced = [t for t in extra_held if not (np.isfinite(px_all.get(t, np.nan)) and float(px_all.get(t, 0.0)) > 0.0)]
    if unpriced:
        warnings.warn(
            f"Out-of-universe holdings {unpriced} have no market price in panel or holdings CSV; "
            f"supply a 'price' column in --holdings to value their liquidation.",
            RuntimeWarning,
            stacklevel=2,
        )

    if "shares" in df.columns:
        sh = df["shares"].reindex(all_idx).fillna(0.0).astype(float)
        mkt_val = (sh * px_all.where(px_all > 0.0)).fillna(0.0)
        gross_val = float(mkt_val.abs().sum())
        eff_cap = max(float(capital), gross_val) if gross_val > 0.0 else float(capital)
        w = mkt_val / eff_cap if eff_cap > 0.0 else pd.Series(0.0, index=all_idx, dtype=float)
        sh.attrs["resolved_prices"] = px_all.to_dict()
        return sh, w, eff_cap

    w = df["weight"].reindex(all_idx).fillna(0.0).astype(float)
    sh = np.trunc((w * float(capital)) / px_all.where(px_all > 0.0)).fillna(0.0)
    sh.attrs["resolved_prices"] = px_all.to_dict()
    return sh, w, float(capital)


def construct_optimal_portfolios(
    panel: pd.DataFrame,
    forecast_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    market: EquityMarket,
    latest_date: pd.Timestamp,
    portfolio_mode: str = "benchmark_relative",
    primary_optimizer: str = "garleanu_pedersen",
    current_weights: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """
    Construct optimal portfolios using BOTH ``ConstrainedMeanVarianceOptimizer`` and ``GarleanuPedersenOptimizer``.

    Expected return vectors are passed directly in **1-day active return units**
    (``mu_1d = E[R_active, 21d] / 21``, ``ic=None``) so that all three terms of the
    Markowitz/Gârleanu-Pedersen objective — 1-day expected return ``mu_1d' w``,
    1-day variance ``gamma * x' Sigma_1d x``, and 1/21-amortized transaction/FTT cost
    ``(c / 21)' |Delta w|`` — share an exact common 1-day time unit.
    """
    if portfolio_mode not in ("long_only", "benchmark_relative", "market_neutral"):
        raise ValueError("portfolio_mode must be 'long_only', 'benchmark_relative', or 'market_neutral'.")
    if primary_optimizer not in ("garleanu_pedersen", "constrained_mvo"):
        raise ValueError("primary_optimizer must be 'garleanu_pedersen' or 'constrained_mvo'.")

    ftable: pd.DataFrame = forecast_bundle["forecast_table"]
    tickers = sorted(ftable.index.astype(str))
    n_assets = len(tickers)
    risk_model: FactorRiskModel = risk_bundle["risk_model"]
    regime_scalar = float(risk_bundle["regime_scalar"])
    eff_ic_21d = float(np.clip(forecast_bundle["effective_ic_21d"], 0.005, 0.10))

    # Wide return window ending strictly at latest_date so the optimizer resolves risk_model as of latest_date
    ret_wide = (
        panel["ret"]
        .loc[panel.index.get_level_values(0) <= latest_date]
        .unstack("ticker")
        .reindex(columns=tickers)
        .tail(252)
    )
    # Ensure latest_date row exists on ret_wide
    if latest_date not in ret_wide.index:
        ret_wide.loc[latest_date] = np.nan
        ret_wide = ret_wide.sort_index()

    # Cap-weighted benchmark (falling back to equal weights where market caps are unavailable)
    caps = ftable["mkt_cap_bn"].reindex(tickers).astype(float)
    if caps.notna().sum() >= max(3, n_assets // 2) and float(caps.fillna(0.0).sum()) > 0.0:
        bench_w = caps.fillna(caps.median()).clip(lower=0.0)
        bench_w = bench_w / float(bench_w.sum())
    else:
        bench_w = pd.Series(1.0 / float(n_assets), index=tickers, dtype=float)

    buy_cost_s = (ftable["buy_cost_bps"].reindex(tickers) / 1e4).astype(float)
    sell_cost_s = (ftable["sell_cost_bps"].reindex(tickers) / 1e4).astype(float)

    sector_s = ftable["sector"].reindex(tickers)
    country_s = ftable["country"].reindex(tickers)
    multi_country = market.calendar_min_share is not None and int(country_s.nunique()) > 1

    # Configure mandate constraints (ic=None because signals are calibrated 1-day expected active returns)
    common_kwargs: Dict[str, Any] = {
        "risk_model": risk_model,
        "ic": None,
        "buy_cost": buy_cost_s,
        "sell_cost": sell_cost_s,
        "holding_period": 21,
        "on_infeasible": "relax",
    }

    if portfolio_mode == "benchmark_relative":
        max_act = max(0.035, min(0.08, 1.5 / float(n_assets))) * (0.75 + 0.25 * regime_scalar)
        te_cap = 0.045 * regime_scalar
        groups = {"sector": sector_s, "country": country_s} if multi_country else {"sector": sector_s}
        group_bounds: Dict[str, Any] = {"sector": {"*": (-0.06, 0.06)}}
        if multi_country:
            group_bounds["country"] = {"*": (-0.08, 0.08)}
        f_bounds = {"beta": (-0.15, 0.15)} if "beta" in risk_bundle["style_columns"] else None
        mandate_kwargs = {
            "risk_aversion": 3.0 / regime_scalar,
            "benchmark": bench_w,
            "tracking_error": te_cap,
            "max_active_weight": max_act,
            "min_weight": 0.0,
            "max_weight": min(1.0, max(0.25, float(bench_w.max()) + max_act + 0.01)),
            "budget": 1.0,
            "fully_invested": True,
            "dollar_neutral": False,
            "groups": groups,
            "group_bounds": group_bounds,
            "factor_bounds": f_bounds,
        }
    elif portfolio_mode == "long_only":
        max_w = min(0.15, max(0.06, 2.5 / float(n_assets)))
        groups = {"sector": sector_s, "country": country_s} if multi_country else {"sector": sector_s}
        group_bounds = {"sector": {"*": (0.0, 0.30)}}
        if multi_country:
            group_bounds["country"] = {"*": (0.0, 0.40)}
        mandate_kwargs = {
            "risk_aversion": 2.5 / regime_scalar,
            "benchmark": None,
            "max_volatility": 0.18 * regime_scalar,
            "min_weight": 0.0,
            "max_weight": max_w,
            "budget": 1.0,
            "fully_invested": True,
            "dollar_neutral": False,
            "groups": groups,
            "group_bounds": group_bounds,
        }
    else:  # market_neutral
        max_ls = min(0.08, max(0.04, 2.0 / float(n_assets)))
        groups = {"sector": sector_s, "country": country_s} if multi_country else {"sector": sector_s}
        group_bounds = {"sector": {"*": (-0.05, 0.05)}}
        if multi_country:
            group_bounds["country"] = {"*": (-0.06, 0.06)}
        f_bounds = {k: (-0.10, 0.10) for k in ("beta", "size") if k in risk_bundle["style_columns"]}
        mandate_kwargs = {
            "risk_aversion": 6.0 / regime_scalar,
            "benchmark": None,
            "max_volatility": 0.10 * regime_scalar,
            "min_weight": -max_ls,
            "max_weight": max_ls,
            "budget": 1.0 * regime_scalar,
            "fully_invested": False,
            "dollar_neutral": True,
            "groups": groups,
            "group_bounds": group_bounds,
            "factor_bounds": f_bounds or None,
        }

    # Keep full current_weights (including any out-of-universe holdings as dropped_turnover) when non-empty
    prev_w = (
        current_weights
        if (current_weights is not None and float(current_weights.abs().sum()) > 1e-8)
        else None
    )

    # Exact 1-day expected active return vectors calibrated with specific volatility & 1/sqrt(21) horizon scaling
    mu_1d_comp = (ftable["exp_active_21d_pct"].reindex(tickers).astype(float) / 100.0) / 21.0
    spec_vol_1d = (ftable["spec_vol_ann_pct"].reindex(tickers).astype(float) / 100.0) / np.sqrt(float(ANN_FACTOR))
    unit_scale_1d = (eff_ic_21d / np.sqrt(21.0)) * spec_vol_1d

    # 1. Static Single-Period Tax-Aware Conic MVO
    cmvo = ConstrainedMeanVarianceOptimizer(
        turnover_penalty=0.0005,
        **common_kwargs,
        **mandate_kwargs,
    )
    cmvo.fit(ret_wide)
    w_cmvo = cmvo.transform(signals=mu_1d_comp, current_weights=prev_w).reindex(tickers).fillna(0.0)

    # 2. Multi-Period Dynamic Gârleanu-Pedersen (2013) Aim-Portfolio Optimizer
    gp_signals = pd.DataFrame(
        {
            "alpha_5d": HORIZON_PRIORS["alpha_5d"] * unit_scale_1d * ftable["alpha_5d"].reindex(tickers),
            "alpha_21d": HORIZON_PRIORS["alpha_21d"] * unit_scale_1d * ftable["alpha_21d"].reindex(tickers),
            "alpha_63d": HORIZON_PRIORS["alpha_63d"] * unit_scale_1d * ftable["alpha_63d"].reindex(tickers),
        },
        index=tickers,
    )
    gp_opt = GarleanuPedersenOptimizer(
        tcost_aversion=6.0,
        alpha_decay=0.12,
        discount_factor=0.99,
        sleeve_decays=HORIZON_DECAYS,
        **common_kwargs,
        **mandate_kwargs,
    )
    gp_opt.fit(ret_wide)
    w_gp = gp_opt.transform(signals=gp_signals, current_weights=prev_w).reindex(tickers).fillna(0.0)
    w_aim = (
        gp_opt.aim_weights_.reindex(tickers).fillna(0.0)
        if gp_opt.aim_weights_ is not None
        else w_gp.copy()
    )

    w_target = w_gp if primary_optimizer == "garleanu_pedersen" else w_cmvo
    primary_diag = dict(gp_opt.diagnostics_ if primary_optimizer == "garleanu_pedersen" else cmvo.diagnostics_)

    # Exact ex-ante risk & expected return metrics under FactorRiskModel covariance
    cov_mat = risk_bundle["cov_latest"].reindex(index=tickers, columns=tickers).fillna(0.0).to_numpy(dtype=float)
    w_arr = w_target.to_numpy(dtype=float)
    b_arr = bench_w.to_numpy(dtype=float) if portfolio_mode == "benchmark_relative" else np.zeros(n_assets)
    act_arr = w_arr - b_arr
    pred_vol_ann = float(np.sqrt(max(float(w_arr @ cov_mat @ w_arr), 0.0) * float(ANN_FACTOR)))
    pred_te_ann = float(np.sqrt(max(float(act_arr @ cov_mat @ act_arr), 0.0) * float(ANN_FACTOR)))
    exp_port_active_21d_pct = float(np.dot(act_arr if portfolio_mode == "benchmark_relative" else w_arr, ftable["exp_active_21d_pct"].reindex(tickers)))
    exp_port_active_ann_pct = float(np.dot(act_arr if portfolio_mode == "benchmark_relative" else w_arr, ftable["exp_active_ann_pct"].reindex(tickers)))

    return {
        "target_weights": w_target.rename("target_weight"),
        "gp_weights": w_gp.rename("gp_weight"),
        "gp_aim_weights": w_aim.rename("gp_aim_weight"),
        "cmvo_weights": w_cmvo.rename("cmvo_weight"),
        "benchmark_weights": bench_w.rename("benchmark_weight"),
        "gp_trade_rate": float(gp_opt.trade_rate_),
        "gp_effective_trade_rate": float(getattr(gp_opt, "effective_trade_rate_", gp_opt.trade_rate_)),
        "gp_sleeve_multipliers": dict(gp_opt.sleeve_multipliers_),
        "gp_diagnostics": dict(gp_opt.diagnostics_),
        "cmvo_diagnostics": dict(cmvo.diagnostics_),
        "primary_diagnostics": primary_diag,
        "predicted_vol_ann": pred_vol_ann,
        "predicted_te_ann": pred_te_ann,
        "exp_portfolio_active_21d_pct": exp_port_active_21d_pct,
        "exp_portfolio_active_ann_pct": exp_port_active_ann_pct,
    }


# ---------------------------------------------------------------------------
# Stage 7: Holdings-to-Order Execution Blotter
# ---------------------------------------------------------------------------


def build_holdings_and_order_blotter(
    forecast_table: pd.DataFrame,
    portfolio_bundle: Dict[str, Any],
    current_shares: pd.Series,
    current_weights: pd.Series,
    capital: float,
    min_trade_fraction: float = 0.0015,
    extra_prices: Optional[pd.Series] = None,
    market: Optional[EquityMarket] = None,
) -> Dict[str, Any]:
    """
    Convert target portfolio weights and current holdings into a whole-share order blotter
    with itemized commission, half-spread, and European FTT tax estimates.

    Includes explicit liquidation (``SELL`` / short-cover ``BUY``) orders for any non-zero
    existing holdings that have exited the active investable universe.
    """
    active_tickers = list(forecast_table.index.astype(str))
    exited_tickers = [
        str(t)
        for t in current_shares.index.astype(str)
        if str(t) not in set(active_tickers) and abs(float(current_shares.loc[t])) > 1e-9
    ]
    tickers = active_tickers + exited_tickers

    resolved_px = dict(current_shares.attrs.get("resolved_prices", {}))
    prices = forecast_table["price"].reindex(tickers).astype(float)
    if extra_prices is not None:
        prices = prices.where(prices.notna() & (prices > 0.0), extra_prices.reindex(tickers).astype(float))
    if resolved_px:
        res_s = pd.Series(resolved_px, dtype=float).reindex(tickers)
        prices = prices.where(prices.notna() & (prices > 0.0), res_s)

    w_target = portfolio_bundle["target_weights"].reindex(tickers).fillna(0.0)
    w_bench = portfolio_bundle["benchmark_weights"].reindex(tickers).fillna(0.0)
    w_curr = current_weights.reindex(tickers).fillna(0.0)
    sh_curr = current_shares.reindex(tickers).fillna(0.0)

    min_trade_val = max(150.0, float(min_trade_fraction) * float(capital))
    exact_target_val = w_target * float(capital)
    raw_target_shares = np.round(exact_target_val / prices.where(prices > 0.0)).fillna(0.0)
    # Exited / out-of-universe holdings always target 0 shares
    if exited_tickers:
        raw_target_shares.loc[exited_tickers] = 0.0

    # Suppress tiny dust trades below min_trade_val unless closing an existing position completely
    proposed_delta = raw_target_shares - sh_curr
    proposed_notional = (proposed_delta * prices).abs()
    closing_all = (raw_target_shares == 0.0) & (sh_curr != 0.0)
    keep_trade = (proposed_notional >= min_trade_val) | closing_all
    target_shares = pd.Series(np.where(keep_trade, raw_target_shares, sh_curr), index=tickers, dtype=float)
    trade_shares = target_shares - sh_curr

    trade_value = (trade_shares * prices).fillna(0.0)
    abs_trade_val = trade_value.abs()
    is_buy = trade_shares > 0.0
    is_sell = trade_shares < 0.0

    half_spread_rate = (
        forecast_table["sell_cost_bps"].reindex(tickers).fillna((COMMISSION_RATE + DEFAULT_HALF_SPREAD) * 1e4) / 1e4
        - COMMISSION_RATE
    ).clip(lower=0.0)
    default_ftt = pd.Series(
        [market.tax_rate_of(t) if market is not None else 0.0 for t in tickers],
        index=tickers,
        dtype=float,
    )
    ftt_rate = (forecast_table["ftt_bps"].reindex(tickers) / 1e4).where(
        forecast_table["ftt_bps"].reindex(tickers).notna(), default_ftt
    ).clip(lower=0.0)

    comm_and_spread = abs_trade_val * (COMMISSION_RATE + half_spread_rate)
    # Statutory purchase FTT applies to net share purchases (and short covers; positive trade_shares)
    ftt_cost = np.where(is_buy, abs_trade_val * ftt_rate, 0.0)
    total_cost = comm_and_spread + ftt_cost
    cost_bps = np.where(abs_trade_val > 0.0, (total_cost / abs_trade_val) * 1e4, 0.0)

    actions = np.where(is_buy, "BUY", np.where(is_sell, "SELL", "HOLD"))
    exec_weights = ((target_shares * prices).fillna(0.0) / float(capital)) if capital > 0.0 else w_target

    cls_extra = market.classification(exited_tickers) if (market is not None and exited_tickers) else pd.DataFrame()
    comp_col = forecast_table["company"].reindex(tickers)
    sec_col = forecast_table["sector"].reindex(tickers)
    cty_col = forecast_table["country"].reindex(tickers)
    exch_col = forecast_table["exchange"].reindex(tickers)
    for ex_t in exited_tickers:
        comp_col.loc[ex_t] = f"{market.names.get(ex_t, ex_t) if market is not None else ex_t} (Exited Universe)"
        sec_col.loc[ex_t] = str(cls_extra.loc[ex_t, "sector"]) if ex_t in cls_extra.index else "Exited"
        cty_col.loc[ex_t] = str(cls_extra.loc[ex_t, "country"]) if ex_t in cls_extra.index else ""
        exch_col.loc[ex_t] = str(cls_extra.loc[ex_t, "exchange"]) if ex_t in cls_extra.index else ""

    blotter = pd.DataFrame(
        {
            "company": comp_col,
            "sector": sec_col,
            "country": cty_col,
            "exchange": exch_col,
            "action": actions,
            "current_shares": sh_curr.astype(int),
            "target_shares": target_shares.astype(int),
            "trade_shares": trade_shares.astype(int),
            "price": prices,
            "current_weight_pct": w_curr * 100.0,
            "target_weight_pct": w_target * 100.0,
            "executed_weight_pct": exec_weights * 100.0,
            "active_weight_pct": (w_target - w_bench) * 100.0,
            "trade_value": trade_value,
            "comm_spread_cost": comm_and_spread,
            "ftt_tax_cost": ftt_cost,
            "total_cost": total_cost,
            "cost_bps": cost_bps,
            "exp_active_21d_pct": forecast_table["exp_active_21d_pct"].reindex(tickers),
            "alpha_composite": forecast_table["alpha_composite"].reindex(tickers),
        },
        index=pd.Index(tickers, name="ticker"),
    )
    # Sort actionable orders first (largest buys, then largest sells, then holds by weight)
    order_rank = np.where(blotter["action"] == "BUY", 0, np.where(blotter["action"] == "SELL", 1, 2))
    blotter["__ord"] = order_rank
    blotter["__abs"] = blotter["trade_value"].abs()
    blotter = blotter.sort_values(["__ord", "__abs", "target_weight_pct"], ascending=[True, False, False]).drop(
        columns=["__ord", "__abs"]
    )

    invested_val = float((target_shares * prices).fillna(0.0).sum())
    gross_val_out = float((target_shares * prices).fillna(0.0).abs().sum())
    one_way_turnover = float(0.5 * abs_trade_val.sum() / float(capital)) if capital > 0.0 else 0.0
    summary = {
        "capital": float(capital),
        "n_buys": int((blotter["action"] == "BUY").sum()),
        "n_sells": int((blotter["action"] == "SELL").sum()),
        "n_holds": int((blotter["action"] == "HOLD").sum()),
        "n_exited_liquidations": int(len(exited_tickers)),
        "gross_traded_notional": float(abs_trade_val.sum()),
        "one_way_turnover_pct": one_way_turnover * 100.0,
        "total_comm_spread_cost": float(comm_and_spread.sum()),
        "total_ftt_tax_cost": float(np.sum(ftt_cost)),
        "total_execution_cost": float(total_cost.sum()),
        "total_execution_cost_bps_of_nav": float(total_cost.sum() / float(capital) * 1e4) if capital > 0.0 else 0.0,
        "invested_notional": invested_val,
        "gross_notional": gross_val_out,
        "cash_residual": float(capital - invested_val),
    }
    return {"blotter": blotter, "summary": summary}


# ---------------------------------------------------------------------------
# Stage 8: Self-Contained HTML Dashboard, CSVs & Run-Over-Run State Tracking
# ---------------------------------------------------------------------------


def _make_dashboard_figures(
    enriched_forecasts: pd.DataFrame,
    portfolio_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    forecast_bundle: Dict[str, Any],
    benchmark_ret: pd.Series,
    market: EquityMarket,
    portfolio_mode: str,
    latest_date: pd.Timestamp,
) -> List[Tuple[plt.Figure, str]]:
    """Build 5 clean Matplotlib figures for embedding into the self-contained HTML report."""
    figs: List[Tuple[plt.Figure, str]] = []
    ccy = market.currency_symbol

    # Figure 1: Top & Bottom Expected 21-Day Active Returns vs Round-Trip Cost + FTT Hurdle
    k = min(8, max(3, len(enriched_forecasts) // 2))
    top_bot = pd.concat([enriched_forecasts.head(k), enriched_forecasts.tail(k)])
    top_bot = top_bot[~top_bot.index.duplicated(keep="first")].sort_values("exp_active_21d_pct", ascending=True)
    fig1, ax1 = plt.subplots(figsize=(9.5, max(4.2, 0.34 * len(top_bot))))
    y_pos = np.arange(len(top_bot))
    colors = ["#1b64be" if v >= 0 else "#c43c39" for v in top_bot["exp_active_21d_pct"]]
    ax1.barh(y_pos, top_bot["exp_active_21d_pct"], color=colors, alpha=0.88, label="Expected 21d Active Return (%)")
    hurdle_pct = top_bot["roundtrip_cost_bps"] / 100.0
    ax1.scatter(hurdle_pct, y_pos, color="#6b4a00", marker="|", s=160, linewidths=2.2, label="Round-Trip Cost + FTT Hurdle (%)")
    ax1.axvline(0.0, color="#444444", linewidth=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"{idx} ({row['sector']})" for idx, row in top_bot.iterrows()], fontsize=9)
    ax1.set_xlabel("21-Day Forecast Active Return (%)")
    ax1.set_title(f"Top & Bottom 21-Day Calibrated Alpha Forecasts vs Execution/FTT Hurdle ({latest_date:%Y-%m-%d})", fontsize=11.5)
    ax1.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax1.grid(axis="x", alpha=0.25)
    fig1.tight_layout()
    figs.append((fig1, "Grinold-Kahn + Empirical-Bayes shrunk OOS IC forecast active returns (%) vs round-trip spread + FTT hurdle."))

    # Figure 2: Portfolio Weights — Gârleanu-Pedersen Dynamic Target vs Aim vs Conic MVO vs Benchmark
    w_df = pd.DataFrame(
        {
            "Dynamic GP Target": portfolio_bundle["gp_weights"] * 100.0,
            "GP Aim Portfolio": portfolio_bundle["gp_aim_weights"] * 100.0,
            "Static Conic MVO": portfolio_bundle["cmvo_weights"] * 100.0,
            "Benchmark": portfolio_bundle["benchmark_weights"] * 100.0,
        }
    )
    active_sort = (w_df["Dynamic GP Target"] - (w_df["Benchmark"] if portfolio_mode == "benchmark_relative" else 0.0)).abs()
    show_idx = active_sort.sort_values(ascending=False).head(min(18, len(w_df))).index
    w_sub = w_df.loc[show_idx].sort_values("Dynamic GP Target", ascending=True)
    fig2, ax2 = plt.subplots(figsize=(9.5, max(4.2, 0.34 * len(w_sub))))
    y2 = np.arange(len(w_sub))
    h = 0.22
    ax2.barh(y2 + h, w_sub["Dynamic GP Target"], height=h, color="#1b64be", label="Gârleanu-Pedersen Target")
    ax2.barh(y2, w_sub["GP Aim Portfolio"], height=h, color="#6baed6", label="GP Aim Portfolio")
    ax2.barh(y2 - h, w_sub["Static Conic MVO"], height=h, color="#2ca25f", label="Constrained Conic MVO")
    if portfolio_mode == "benchmark_relative":
        ax2.scatter(w_sub["Benchmark"], y2, color="#222222", marker="D", s=26, zorder=5, label=f"{market.benchmark_label} Cap Weight")
    ax2.axvline(0.0, color="#444444", linewidth=0.9)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(list(w_sub.index), fontsize=9)
    ax2.set_xlabel("Portfolio Weight (%)")
    ax2.set_title(f"Tax- & Cost-Aware Portfolio Construction ({portfolio_mode}, GP trade rate a = {portfolio_bundle['gp_trade_rate']:.2f})", fontsize=11.5)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax2.grid(axis="x", alpha=0.25)
    fig2.tight_layout()
    figs.append((fig2, "Comparison of Gârleanu-Pedersen dynamic target weights, aim weights, static conic MVO, and benchmark."))

    # Figure 3: Risk Model Style Exposures & Sector Allocation
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    w_t = portfolio_bundle["target_weights"]
    w_b = portfolio_bundle["benchmark_weights"] if portfolio_mode == "benchmark_relative" else pd.Series(0.0, index=w_t.index)
    act_w = w_t - w_b
    exp_lat = risk_bundle["exposures_latest"].reindex(w_t.index).fillna(0.0)
    style_cols = [c for c in risk_bundle["style_columns"] if c in exp_lat.columns]
    if style_cols:
        port_style_exp = (exp_lat[style_cols].T @ act_w).sort_values()
        ax3a.barh(port_style_exp.index, port_style_exp.to_numpy(dtype=float), color="#1b64be", alpha=0.85)
        ax3a.axvline(0.0, color="#444444", linewidth=0.9)
        ax3a.set_title("Active Barra Style Exposures (z-score)", fontsize=10.5)
        ax3a.grid(axis="x", alpha=0.25)
    sec_df = pd.DataFrame(
        {
            "Target": w_t.groupby(enriched_forecasts["sector"]).sum() * 100.0,
            "Benchmark": w_b.groupby(enriched_forecasts["sector"]).sum() * 100.0,
        }
    ).fillna(0.0).sort_values("Target", ascending=True)
    y3 = np.arange(len(sec_df))
    ax3b.barh(y3 + 0.16, sec_df["Target"], height=0.32, color="#1b64be", label="Target (%)")
    if portfolio_mode == "benchmark_relative":
        ax3b.barh(y3 - 0.16, sec_df["Benchmark"], height=0.32, color="#bdbdbd", label="Benchmark (%)")
    ax3b.set_yticks(y3)
    ax3b.set_yticklabels(list(sec_df.index), fontsize=8.5)
    ax3b.set_title("Sector Allocation (%)", fontsize=10.5)
    ax3b.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax3b.grid(axis="x", alpha=0.25)
    fig3.tight_layout()
    figs.append((fig3, "Ex-ante FactorRiskModel active style exposures and sector weights."))

    # Figure 4: Benchmark Wealth, Online Jump-Model Stress Probability & Rolling Turbulence
    mkt_ret = benchmark_ret.loc[:latest_date].dropna().tail(504)
    fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(9.8, 4.8), sharex=True)
    wealth = (1.0 + mkt_ret).cumprod()
    ax4a.plot(wealth.index, wealth.to_numpy(dtype=float), color="#191919", linewidth=1.4, label=f"{market.benchmark_label} ({ccy}1.00)")
    sjm = risk_bundle["sjm_regimes"]
    if not sjm.empty:
        sjm_sub = sjm.reindex(wealth.index).ffill()
        stress_mask = (1.0 - sjm_sub["bull_prob"].fillna(0.75)) > 0.50
        ax4a.fill_between(
            wealth.index,
            float(wealth.min()),
            float(wealth.max()),
            where=stress_mask.to_numpy(dtype=bool),
            color="#fbe3e3",
            alpha=0.65,
            label="Online Jump-Model Stress",
        )
    ax4a.set_ylabel(f"Wealth ({ccy})")
    ax4a.set_title(
        f"Market Regime & Cross-Sectional Turbulence (Regime: {risk_bundle['regime_label'].upper()}, Risk Scalar = {risk_bundle['regime_scalar']:.2f})",
        fontsize=11,
    )
    ax4a.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax4a.grid(alpha=0.25)

    turb = risk_bundle["turbulence_series"].reindex(wealth.index).ffill()
    ax4b.plot(turb.index, turb.to_numpy(dtype=float), color="#c43c39", linewidth=1.1, label="Mahalanobis Turbulence (126d)")
    if turb.notna().any():
        ax4b.axhline(float(turb.quantile(0.90)), color="#6b4a00", linestyle="--", linewidth=0.9, label="90th Percentile")
    ax4b.set_ylabel("Turbulence")
    ax4b.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax4b.grid(alpha=0.25)
    fig4.tight_layout()
    figs.append((fig4, "Causal online StatisticalJumpModel stress periods and rolling 126-day Mahalanobis turbulence index."))

    # Figure 5: Top 20 Factors & Combinations by Net-of-Cost Out-of-Sample Sharpe Ratio
    zoo_tbl = forecast_bundle["zoo_result"].table.copy()
    zoo_top = zoo_tbl.dropna(subset=["net_sharpe"]).sort_values("net_sharpe", ascending=False).head(20).iloc[::-1]
    fig5, ax5 = plt.subplots(figsize=(9.5, max(4.2, 0.30 * max(len(zoo_top), 4))))
    if not zoo_top.empty:
        c5 = [
            "#0b5d17" if str(v).startswith("holds") else ("#1b64be" if o == "combination" else "#6e7f91")
            for v, o in zip(zoo_top["verdict"], zoo_top.get("origin", pd.Series("", index=zoo_top.index)))
        ]
        ax5.barh(zoo_top.index, zoo_top["net_sharpe"].to_numpy(dtype=float), color=c5, alpha=0.88)
        ax5.axvline(0.0, color="#444444", linewidth=0.9)
    ax5.set_xlabel("Net-of-Cost Long-Short Annualized Sharpe Ratio")
    ax5.set_title("Factor Zoo & Multi-Factor Combinations: Net Sharpe (Green = Passes BHY Multiple-Testing FDR)", fontsize=11)
    ax5.grid(axis="x", alpha=0.25)
    fig5.tight_layout()
    figs.append((fig5, "Top 20 individual factors and walk-forward combinations evaluated net of stock-level spread, commission, borrow, and FTT."))

    return figs


def write_daily_alpha_dashboard_and_artifacts(
    report_dir: Union[str, Path],
    market: EquityMarket,
    latest_date: pd.Timestamp,
    notes: Dict[str, Any],
    factor_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    forecast_bundle: Dict[str, Any],
    portfolio_bundle: Dict[str, Any],
    blotter_bundle: Dict[str, Any],
    benchmark_ret: pd.Series,
    portfolio_mode: str,
    primary_optimizer: str,
) -> Dict[str, str]:
    """
    Write ``latest.html``, ``forecast_<date>.html``, ``latest_forecasts.csv``,
    ``latest_orders.csv``, ``whats_new.md``, ``latest.json``, and update ``signal_state.json``.
    """
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    as_of_str = latest_date.strftime("%Y-%m-%d")
    ccy = market.currency_symbol

    # Combine forecast table with portfolio weights for CSV & HTML display
    ftable = forecast_bundle["forecast_table"].copy()
    ftable["target_weight_pct"] = portfolio_bundle["target_weights"].reindex(ftable.index) * 100.0
    ftable["gp_weight_pct"] = portfolio_bundle["gp_weights"].reindex(ftable.index) * 100.0
    ftable["gp_aim_weight_pct"] = portfolio_bundle["gp_aim_weights"].reindex(ftable.index) * 100.0
    ftable["cmvo_weight_pct"] = portfolio_bundle["cmvo_weights"].reindex(ftable.index) * 100.0
    ftable["benchmark_weight_pct"] = portfolio_bundle["benchmark_weights"].reindex(ftable.index) * 100.0
    ftable["active_weight_pct"] = ftable["target_weight_pct"] - (
        ftable["benchmark_weight_pct"] if portfolio_mode == "benchmark_relative" else 0.0
    )

    blotter = blotter_bundle["blotter"]
    bsum = blotter_bundle["summary"]
    zoo_tbl = forecast_bundle["zoo_result"].table

    # Compare with previous daily run stored in signal_state.json
    state_path = out_dir / "signal_state.json"
    state = load_signal_state(state_path)
    prev = previous_summary(state, as_of=as_of_str)

    top_n = max(2, min(5, len(ftable) // 4))
    top_names = list(ftable.head(top_n).index)
    bot_names = list(ftable.tail(top_n).index)
    passing_factors = list(zoo_tbl.index[zoo_tbl["verdict"].astype(str).str.startswith("holds")])

    status_items: List[Tuple[str, str]] = []
    if notes.get("simulated"):
        status_items.append(
            ("warning", "SIMULATED DATA: prices and fundamentals come from SyntheticYahoo, not live market quotes.")
        )
    surv = notes.get("survivorship")
    if surv is not None and getattr(surv, "severity", "none") != "none":
        status_items.append(
            (
                "warning",
                f"Survivorship audit ({surv.severity.upper()}): {notes['universe']}. "
                f"Historical factor statistics are overstated on fixed current constituent lists; use --universe sp500_pit for survivorship-aware US research.",
            )
        )
    if factor_bundle["holiday_carried_tickers"]:
        carried_syms = factor_bundle["holiday_carried_tickers"]
        ex_names = sorted({market.exchange_of(s) or s for s in carried_syms})
        status_items.append(
            (
                "info",
                f"Closed-exchange holiday carry on {as_of_str} for {len(carried_syms)} stock(s) "
                f"({', '.join(carried_syms[:8])}{'...' if len(carried_syms) > 8 else ''}; {', '.join(ex_names)}): "
                f"latest known factor scores and prices carried forward.",
            )
        )

    if prev is None:
        status_items.append(
            ("new", f"First recorded forecast run in {out_dir.name} (as of {as_of_str}). Future runs will highlight daily changes here.")
        )
    else:
        prev_date = prev.get("as_of", "previous run")
        prev_top = set(prev.get("long", []))
        entered = [t for t in top_names if t not in prev_top]
        exited = [t for t in prev_top if t not in set(top_names)]
        if entered or exited:
            parts = []
            if entered:
                parts.append(f"entered top convictions: {', '.join(entered)}")
            if exited:
                parts.append(f"left top convictions: {', '.join(exited)}")
            status_items.append(("new", f"Vs {prev_date}: " + "; ".join(parts) + "."))
        else:
            status_items.append(("good", f"Vs {prev_date}: top {len(top_names)} alpha convictions unchanged ({', '.join(top_names)})."))
        if prev.get("regime") and prev.get("regime") != risk_bundle["regime_label"]:
            status_items.append(
                ("watch", f"Market regime shifted from {prev.get('regime')} ({prev_date}) to {risk_bundle['regime_label']} ({as_of_str}).")
            )

    status_items.append(
        (
            "good" if risk_bundle["regime_label"] == "calm" else "watch",
            f"Regime: {risk_bundle['regime_label'].upper()} (online jump-model stress prob {risk_bundle['stress_prob']:.0%}, "
            f"turbulence {risk_bundle['turbulence_percentile']:.0%} percentile -> risk budget scalar {risk_bundle['regime_scalar']:.2f}).",
        )
    )
    status_items.append(
        (
            "info",
            f"Factor catalogue: {len(factor_bundle['available_names'])}/{len(EQUITY_FACTORS)} EQUITY_FACTORS active "
            f"({len(factor_bundle['by_origin']['style'])} style, {len(factor_bundle['by_origin']['published'])} published SOTA, "
            f"{len(factor_bundle['by_origin']['new'])} novel FactorLab); {len(passing_factors)} pass BHY FDR <= 10%.",
        )
    )

    # Persist run summary into signal_state.json
    current_summary = {
        "as_of": as_of_str,
        "run_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "market": market.key,
        "portfolio_mode": portfolio_mode,
        "optimizer": primary_optimizer,
        "score": "alpha_composite",
        "regime": risk_bundle["regime_label"],
        "regime_scalar": round(float(risk_bundle["regime_scalar"]), 4),
        "long": top_names,
        "short": bot_names,
        "passing": passing_factors,
        "scores": {t: round(float(v), 6) for t, v in ftable["alpha_composite"].items()},
        "exp_active_21d_pct": {t: round(float(v), 4) for t, v in ftable["exp_active_21d_pct"].items()},
        "target_weights": {t: round(float(v) / 100.0, 6) for t, v in ftable["target_weight_pct"].items()},
    }
    update_signal_state(state_path, current_summary)

    # Build HTML Report
    title = (
        f"FactorLab Daily Alpha Forecast & Portfolio: {market.region}"
        + (" (Simulated Data)" if notes.get("simulated") else "")
    )
    subtitle = (
        f"As of {as_of_str} | Market: {market.name} ({market.currency}) | "
        f"Mandate: {portfolio_mode} ({primary_optimizer}) | Capital: {ccy}{bsum['capital']:,.0f}"
    )
    html_rep = HtmlReport(
        title=title,
        subtitle=subtitle,
        footer=(
            f"FactorLab quantitative research & portfolio runner | Fundamentals: {notes['fundamentals_source']} | "
            f"Risk-free: {notes['risk_free_source']} | TrialRegistry trials: {len(forecast_bundle['trial_registry'].trials)}"
        ),
    )

    html_rep.key_figures(
        [
            (
                "21d Portfolio Active Alpha",
                f"{portfolio_bundle['exp_portfolio_active_21d_pct']:+.2f}%",
                f"{portfolio_bundle['exp_portfolio_active_ann_pct']:+.2f}% annualized",
            ),
            (
                "Ex-Ante Vol / TE",
                f"{portfolio_bundle['predicted_vol_ann'] * 100:.1f}%",
                f"TE {portfolio_bundle['predicted_te_ann'] * 100:.2f}% vs {market.benchmark_label}"
                if portfolio_mode == "benchmark_relative"
                else f"Mode: {portfolio_mode}",
            ),
            (
                "GP Dynamic Trade Rate",
                f"a = {portfolio_bundle['gp_trade_rate']:.2f}",
                f"5d/21d/63d mult: "
                f"{portfolio_bundle['gp_sleeve_multipliers'].get('alpha_5d', 1.0):.2f} / "
                f"{portfolio_bundle['gp_sleeve_multipliers'].get('alpha_21d', 1.0):.2f} / "
                f"{portfolio_bundle['gp_sleeve_multipliers'].get('alpha_63d', 1.0):.2f}",
            ),
            (
                "Order Blotter",
                f"{bsum['n_buys']} BUY / {bsum['n_sells']} SELL",
                f"1-way turnover {bsum['one_way_turnover_pct']:.1f}% ({ccy}{bsum['gross_traded_notional']:,.0f})",
            ),
            (
                "Est. Execution + FTT",
                f"{ccy}{bsum['total_execution_cost']:,.2f}",
                f"FTT {ccy}{bsum['total_ftt_tax_cost']:,.2f} | {bsum['total_execution_cost_bps_of_nav']:.1f} bps NAV",
            ),
            (
                "Shrunk 21d OOS IC",
                f"{forecast_bundle['effective_ic_21d']:+.3f}",
                f"Raw IC {forecast_bundle['ic_calibration']['composite_21']['raw_ic']:+.3f} "
                f"(t={forecast_bundle['ic_calibration']['composite_21']['ic_t']:+.2f})",
            ),
        ]
    )

    html_rep.heading("What Is New & System Checks")
    html_rep.status_list(status_items)

    # Figures
    figs = _make_dashboard_figures(
        ftable,
        portfolio_bundle,
        risk_bundle,
        forecast_bundle,
        benchmark_ret,
        market,
        portfolio_mode,
        latest_date,
    )
    html_rep.heading("Multi-Horizon Alpha Forecasts & Optimal Portfolio Weights")
    html_rep.figure(figs[0][0], caption=figs[0][1])
    forecast_cols = [
        "rank",
        "company",
        "sector",
        "country",
        "price",
        "alpha_5d",
        "alpha_21d",
        "alpha_63d",
        "alpha_composite",
        "exp_active_5d_pct",
        "exp_active_21d_pct",
        "exp_active_63d_pct",
        "exp_active_ann_pct",
        "roundtrip_cost_bps",
        "net_edge_21d_bps",
        "target_weight_pct",
        "gp_aim_weight_pct",
        "cmvo_weight_pct",
        "active_weight_pct",
    ]
    forecast_formats = {
        "rank": "{:d}",
        "price": "{:,.2f}",
        "alpha_5d": "{:+.2f}",
        "alpha_21d": "{:+.2f}",
        "alpha_63d": "{:+.2f}",
        "alpha_composite": "{:+.2f}",
        "exp_active_5d_pct": "{:+.2f}%",
        "exp_active_21d_pct": "{:+.2f}%",
        "exp_active_63d_pct": "{:+.2f}%",
        "exp_active_ann_pct": "{:+.2f}%",
        "roundtrip_cost_bps": "{:.1f}",
        "net_edge_21d_bps": "{:+.1f}",
        "target_weight_pct": "{:.2f}%",
        "gp_aim_weight_pct": "{:.2f}%",
        "cmvo_weight_pct": "{:.2f}%",
        "active_weight_pct": "{:+.2f}%",
    }
    html_rep.table(
        ftable[forecast_cols],
        formats=forecast_formats,
        index_label="Ticker",
        caption=f"All {len(ftable)} investable universe stocks ranked by 21-day calibrated active return forecast.",
    )

    html_rep.heading("Actionable Order Blotter (Whole Shares)")
    html_rep.figure(figs[1][0], caption=figs[1][1])
    active_orders = blotter[blotter["action"] != "HOLD"]
    order_cols = [
        "company",
        "exchange",
        "action",
        "current_shares",
        "target_shares",
        "trade_shares",
        "price",
        "current_weight_pct",
        "executed_weight_pct",
        "trade_value",
        "comm_spread_cost",
        "ftt_tax_cost",
        "total_cost",
        "cost_bps",
        "exp_active_21d_pct",
    ]
    order_formats = {
        "current_shares": "{:,d}",
        "target_shares": "{:,d}",
        "trade_shares": "{:+,d}",
        "price": "{:,.2f}",
        "current_weight_pct": "{:.2f}%",
        "executed_weight_pct": "{:.2f}%",
        "trade_value": "{:+,.2f}",
        "comm_spread_cost": "{:,.2f}",
        "ftt_tax_cost": "{:,.2f}",
        "total_cost": "{:,.2f}",
        "cost_bps": "{:.1f}",
        "exp_active_21d_pct": "{:+.2f}%",
    }
    html_rep.table(
        active_orders[order_cols] if not active_orders.empty else blotter[order_cols].head(10),
        formats=order_formats,
        index_label="Ticker",
        caption=(
            f"{len(active_orders)} actionable order(s) for {ccy}{bsum['capital']:,.0f} capital "
            f"(cash residual {ccy}{bsum['cash_residual']:,.2f})."
        ),
    )

    html_rep.heading("Fundamental Factor Risk Model & Market Regime")
    html_rep.figure(figs[2][0], caption=figs[2][1])
    html_rep.figure(figs[3][0], caption=figs[3][1])

    html_rep.heading("Factor Zoo Multiple-Testing Scorecard (Net of Costs & Spanning Controls)")
    html_rep.figure(figs[4][0], caption=figs[4][1])
    zoo_cols = [
        c
        for c in (
            "theme",
            "origin",
            "sign",
            "holding_bars",
            "ic",
            "ic_t",
            "ann_net",
            "net_sharpe",
            "net_t",
            "breakeven_bps",
            "alpha_ann",
            "alpha_t",
            "dsr",
            "p_romano_wolf",
            "q_bhy",
            "verdict",
        )
        if c in zoo_tbl.columns
    ]
    zoo_formats = {
        "sign": "{:+d}",
        "holding_bars": "{:d}",
        "ic": "{:+.3f}",
        "ic_t": "{:+.2f}",
        "ann_net": lambda v: f"{float(v) * 100:+.2f}%",
        "net_sharpe": "{:+.2f}",
        "net_t": "{:+.2f}",
        "breakeven_bps": "{:.1f}",
        "alpha_ann": lambda v: f"{float(v) * 100:+.2f}%",
        "alpha_t": "{:+.2f}",
        "dsr": "{:.2f}",
        "p_romano_wolf": "{:.3f}",
        "q_bhy": "{:.3f}",
    }
    html_rep.table(
        zoo_tbl[zoo_cols],
        formats=zoo_formats,
        index_label="Factor / Combination",
        max_rows=35,
        caption=f"Top 35 of {len(zoo_tbl)} tested factors and walk-forward combinations sorted by verdict and net Sharpe.",
    )
    plt.close("all")

    latest_html_p = out_dir / "latest.html"
    dated_html_p = out_dir / f"forecast_{as_of_str}.html"
    forecasts_csv_p = out_dir / "latest_forecasts.csv"
    orders_csv_p = out_dir / "latest_orders.csv"
    md_p = out_dir / "whats_new.md"
    json_p = out_dir / "latest.json"

    html_rep.save(latest_html_p)
    dated_html_p.write_text(latest_html_p.read_text(encoding="utf-8"), encoding="utf-8")
    ftable.to_csv(forecasts_csv_p)
    blotter.to_csv(orders_csv_p)

    md_lines = [
        f"# {title}",
        f"*{subtitle}*",
        "",
        "## Key Portfolio & Forecast Metrics",
        f"- **Expected 21-Day Active Return**: `{portfolio_bundle['exp_portfolio_active_21d_pct']:+.2f}%` "
        f"(`{portfolio_bundle['exp_portfolio_active_ann_pct']:+.2f}%` annualized)",
        f"- **Ex-Ante Annualized Vol / Tracking Error**: `{portfolio_bundle['predicted_vol_ann'] * 100:.2f}%` / "
        f"`{portfolio_bundle['predicted_te_ann'] * 100:.2f}%`",
        f"- **Gârleanu-Pedersen Trade Rate**: `a = {portfolio_bundle['gp_trade_rate']:.3f}`",
        f"- **Orders**: `{bsum['n_buys']} BUY`, `{bsum['n_sells']} SELL`, 1-way turnover `{bsum['one_way_turnover_pct']:.1f}%`, "
        f"total cost `{ccy}{bsum['total_execution_cost']:,.2f}` (incl. FTT `{ccy}{bsum['total_ftt_tax_cost']:,.2f}`)",
        "",
        "## What Is New",
        *[f"- **[{lvl.upper()}]** {txt}" for lvl, txt in status_items],
        "",
        f"## Top {min(10, len(ftable))} Alpha Convictions ({as_of_str})",
        ftable[
            [
                "rank",
                "company",
                "sector",
                "alpha_composite",
                "exp_active_21d_pct",
                "net_edge_21d_bps",
                "target_weight_pct",
            ]
        ]
        .head(10)
        .round(3)
        .to_string(),
        "",
    ]
    md_p.write_text("\n".join(md_lines), encoding="utf-8")

    payload = {
        "as_of": as_of_str,
        "market": market.describe(),
        "simulated": bool(notes.get("simulated")),
        "fundamentals_source": notes["fundamentals_source"],
        "risk_free_source": notes["risk_free_source"],
        "portfolio_mode": portfolio_mode,
        "primary_optimizer": primary_optimizer,
        "regime": {
            "label": risk_bundle["regime_label"],
            "bull_prob": round(float(risk_bundle["bull_prob"]), 4),
            "stress_prob": round(float(risk_bundle["stress_prob"]), 4),
            "turbulence_percentile": round(float(risk_bundle["turbulence_percentile"]), 4),
            "risk_scalar": round(float(risk_bundle["regime_scalar"]), 4),
        },
        "ic_calibration": {
            str(k): {sk: (round(float(sv), 5) if isinstance(sv, float) and np.isfinite(sv) else None) for sk, sv in v.items()}
            for k, v in forecast_bundle["ic_calibration"].items()
        },
        "portfolio_metrics": {
            "predicted_vol_ann": round(float(portfolio_bundle["predicted_vol_ann"]), 5),
            "predicted_te_ann": round(float(portfolio_bundle["predicted_te_ann"]), 5),
            "exp_portfolio_active_21d_pct": round(float(portfolio_bundle["exp_portfolio_active_21d_pct"]), 4),
            "exp_portfolio_active_ann_pct": round(float(portfolio_bundle["exp_portfolio_active_ann_pct"]), 4),
            "gp_trade_rate": round(float(portfolio_bundle["gp_trade_rate"]), 5),
            "gp_sleeve_multipliers": {k: round(float(v), 5) for k, v in portfolio_bundle["gp_sleeve_multipliers"].items()},
        },
        "execution_summary": bsum,
        "top_convictions": top_names,
        "bottom_convictions": bot_names,
        "passing_factors": passing_factors,
    }
    json_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "html": str(latest_html_p),
        "dated_html": str(dated_html_p),
        "forecasts_csv": str(forecasts_csv_p),
        "orders_csv": str(orders_csv_p),
        "whats_new_md": str(md_p),
        "json": str(json_p),
        "state_json": str(state_path),
    }


# ---------------------------------------------------------------------------
# Master End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------


def run_daily_alpha_forecast_and_portfolio(
    market: Union[str, EquityMarket, None] = "us",
    universe_mode: str = "default",
    tickers: Optional[Sequence[str]] = None,
    start: str = "2021-01-01",
    as_of: Optional[str] = None,
    portfolio_mode: str = "benchmark_relative",
    primary_optimizer: str = "garleanu_pedersen",
    capital: float = 100_000.0,
    holdings_path: Optional[str] = None,
    fundamentals: str = "auto",
    edgar: Optional[EdgarClient] = None,
    ecb: Optional[EcbClient] = None,
    yf_module: Any = None,
    report_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
    on_bias: str = "warn",
    n_boot: int = 1000,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete 8-stage daily alpha forecasting & portfolio construction workflow.
    """
    # Stage 1: Data & Enriched Multi-Statement PIT Fundamentals
    ingested = ingest_market_and_pit_panel(
        market=market,
        universe_mode=universe_mode,
        tickers=tickers,
        start=start,
        as_of=as_of,
        fundamentals=fundamentals,
        edgar=edgar,
        ecb=ecb,
        yf_module=yf_module,
        cache_dir=cache_dir,
        refresh=refresh,
        on_bias=on_bias,
    )
    panel: pd.DataFrame = ingested["panel"]
    mkt: EquityMarket = ingested["market"]
    latest_date: pd.Timestamp = ingested["latest_date"]
    notes: Dict[str, Any] = ingested["notes"]

    if report_dir is None:
        report_dir = f"factorlab_daily_alpha_{mkt.key}"

    # Stage 2: Full 71-Factor Equity Catalogue
    factor_bundle = compute_full_factor_catalogue(panel, mkt)

    # Stage 3: Fundamental FactorRiskModel & Online Regime Detection
    risk_bundle = fit_fundamental_risk_model_and_regimes(
        panel, mkt, ingested["benchmark_ret"], latest_date
    )

    # Stage 4: Multi-Horizon Walk-Forward Alpha Combinations (5d, 21d, 63d)
    alpha_bundle = combine_multi_horizon_alphas(panel, factor_bundle, mkt)

    # Stage 5: Calibrated % Expected Return Forecasts & Multiple-Testing Evidence
    forecast_bundle = calibrate_return_forecasts_and_evidence(
        panel,
        factor_bundle,
        alpha_bundle,
        risk_bundle,
        mkt,
        ingested["benchmark_ret"],
        ingested["rf_annual"],
        latest_date,
        n_boot=n_boot,
    )

    # Parse existing holdings (if supplied) before portfolio construction so turnover/FTT penalties anchor on them
    all_latest_px = (
        panel["raw_close"]
        .loc[panel.index.get_level_values(0) <= latest_date]
        .groupby(level=1)
        .last()
        .astype(float)
    )
    curr_shares, curr_weights, eff_capital = parse_current_holdings(
        holdings_path,
        forecast_bundle["forecast_table"]["price"],
        capital,
        fallback_prices=all_latest_px,
    )

    # Stage 6: Tax- & Cost-Aware Conic MVO + Gârleanu-Pedersen Dynamic Portfolio Construction
    portfolio_bundle = construct_optimal_portfolios(
        panel,
        forecast_bundle,
        risk_bundle,
        mkt,
        latest_date,
        portfolio_mode=portfolio_mode,
        primary_optimizer=primary_optimizer,
        current_weights=curr_weights,
    )

    # Stage 7: Whole-Share Order Execution Blotter
    blotter_bundle = build_holdings_and_order_blotter(
        forecast_bundle["forecast_table"],
        portfolio_bundle,
        curr_shares,
        curr_weights,
        eff_capital,
        extra_prices=all_latest_px,
        market=mkt,
    )

    # Stage 8: Self-Contained HTML Dashboard, CSVs & Persistent State
    paths = write_daily_alpha_dashboard_and_artifacts(
        report_dir=report_dir,
        market=mkt,
        latest_date=latest_date,
        notes=notes,
        factor_bundle=factor_bundle,
        risk_bundle=risk_bundle,
        forecast_bundle=forecast_bundle,
        portfolio_bundle=portfolio_bundle,
        blotter_bundle=blotter_bundle,
        benchmark_ret=ingested["benchmark_ret"],
        portfolio_mode=portfolio_mode,
        primary_optimizer=primary_optimizer,
    )

    if verbose:
        ccy = mkt.currency_symbol
        bsum = blotter_bundle["summary"]
        ft = forecast_bundle["forecast_table"]
        print("=" * 100)
        print(
            f"FACTORLAB DAILY ALPHA FORECAST & PORTFOLIO RUNNER [{mkt.region.upper()} | {as_of or latest_date.strftime('%Y-%m-%d')}] "
            + ("(SIMULATED)" if notes.get("simulated") else "(LIVE)")
        )
        print("=" * 100)
        print(
            f"[1-2] Universe: {len(ft)} investable stocks ({mkt.name}, {mkt.currency}) | "
            f"Fundamentals: {notes['fundamentals_source']} | "
            f"Active factors: {len(factor_bundle['available_names'])}/{len(EQUITY_FACTORS)}"
        )
        print(
            f"[3]   Risk Model: {len(risk_bundle['style_columns'])} Barra styles + industries"
            + (" + countries" if mkt.calendar_min_share is not None else "")
            + f" | Regime: {risk_bundle['regime_label'].upper()} "
            f"(stress={risk_bundle['stress_prob']:.0%}, turb_pct={risk_bundle['turbulence_percentile']:.0%}, scalar={risk_bundle['regime_scalar']:.2f})"
        )
        print(
            f"[4-5] Alpha Calibration: shrunk 21d OOS IC = {forecast_bundle['effective_ic_21d']:+.3f} | "
            f"Portfolio E[r_active_21d] = {portfolio_bundle['exp_portfolio_active_21d_pct']:+.2f}% "
            f"({portfolio_bundle['exp_portfolio_active_ann_pct']:+.2f}% ann.)"
        )
        print(
            f"[6-7] Portfolio ({portfolio_mode}, {primary_optimizer}): "
            f"Vol={portfolio_bundle['predicted_vol_ann'] * 100:.2f}%, TE={portfolio_bundle['predicted_te_ann'] * 100:.2f}%, "
            f"GP trade rate a={portfolio_bundle['gp_trade_rate']:.2f} | "
            f"Orders: {bsum['n_buys']} BUY / {bsum['n_sells']} SELL on {ccy}{bsum['capital']:,.0f} "
            f"(est. cost {ccy}{bsum['total_execution_cost']:,.2f}, FTT {ccy}{bsum['total_ftt_tax_cost']:,.2f})"
        )
        print(f"[8]   Artifacts written to {report_dir}:")
        print(f"      - HTML dashboard : {paths['html']}")
        print(f"      - Forecasts CSV  : {paths['forecasts_csv']}")
        print(f"      - Order blotter  : {paths['orders_csv']}")
        print("-" * 100)
        top_disp = ft[
            ["rank", "company", "sector", "alpha_composite", "exp_active_21d_pct", "roundtrip_cost_bps", "net_edge_21d_bps"]
        ].head(8)
        print("Top 8 Alpha Forecasts:")
        print(top_disp.round(2).to_string())
        print("=" * 100)

    return {
        "market": mkt.key,
        "latest_date": latest_date,
        "panel": panel,
        "notes": notes,
        "factors": factor_bundle,
        "risk": risk_bundle,
        "alphas": alpha_bundle,
        "forecasts": forecast_bundle,
        "portfolio": portfolio_bundle,
        "blotter": blotter_bundle,
        "paths": paths,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="FactorLab End-to-End Daily Alpha Forecasting & Portfolio Construction Runner (US & Eurozone)."
    )
    p.add_argument(
        "--market",
        choices=("us", "us_50", "eurozone"),
        default="us",
        help="Target equity market: 'us' (20 US large caps), 'us_50' (50 US leaders across 11 sectors), or 'eurozone' (50 EURO STOXX 50 stocks).",
    )
    p.add_argument(
        "--universe",
        choices=("default", "us_50", "sp500_pit"),
        default="default",
        help="Universe construction mode ('sp500_pit' uses point-in-time S&P 500 membership on US runs).",
    )
    p.add_argument("--tickers", default=None, help="Optional comma-separated custom ticker list.")
    p.add_argument("--start", default="2021-01-01", help="Historical start date for factor, risk & walk-forward estimation.")
    p.add_argument("--as-of", default=None, help="Causal evaluation date YYYY-MM-DD (default: today).")
    p.add_argument(
        "--portfolio-mode",
        choices=("benchmark_relative", "long_only", "market_neutral"),
        default="benchmark_relative",
        help="Portfolio construction mandate.",
    )
    p.add_argument(
        "--optimizer",
        choices=("garleanu_pedersen", "constrained_mvo"),
        default="garleanu_pedersen",
        help="Primary optimizer driving the order blotter (both optimizers are solved and compared).",
    )
    p.add_argument("--capital", type=float, default=100_000.0, help="Portfolio capital in the market's currency ($ or €).")
    p.add_argument("--holdings", default=None, help="Optional path to current holdings CSV (ticker,shares or ticker,weight) or JSON.")
    p.add_argument(
        "--fundamentals",
        choices=("auto", "edgar", "yfinance"),
        default="auto",
        help="Point-in-time accounting source ('auto' uses SEC EDGAR when SEC_USER_AGENT is set in US, else multi-statement Yahoo).",
    )
    p.add_argument("--report-dir", default=None, help="Output directory for HTML dashboard, CSVs, and daily state.")
    p.add_argument("--cache-dir", default=None, help="Optional cache directory for downloaded market/fundamental panels.")
    p.add_argument("--refresh", action="store_true", help="Ignore today's cache and force a fresh download.")
    p.add_argument("--n-boot", type=int, default=1000, help="Stationary block-bootstrap draws for Romano-Wolf / BHY multiple testing.")
    p.add_argument("--offline", action="store_true", help="Run offline on SyntheticYahoo(..., rich_statements=True).")
    p.add_argument("--seed", type=int, default=7, help="Random seed for --offline SyntheticYahoo simulation.")
    p.add_argument("--quiet", action="store_true", help="Suppress console summary printout.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    custom_tickers = (
        tuple(t.strip().upper() for t in args.tickers.split(",") if t.strip())
        if args.tickers
        else None
    )
    yf_mod = (
        build_offline_yahoo(args.market, seed=args.seed, today=args.as_of, rich_statements=True)
        if args.offline
        else None
    )
    return run_daily_alpha_forecast_and_portfolio(
        market=args.market,
        universe_mode=args.universe,
        tickers=custom_tickers,
        start=args.start,
        as_of=args.as_of,
        portfolio_mode=args.portfolio_mode,
        primary_optimizer=args.optimizer,
        capital=args.capital,
        holdings_path=args.holdings,
        fundamentals=args.fundamentals,
        yf_module=yf_mod,
        report_dir=args.report_dir,
        cache_dir=args.cache_dir,
        refresh=args.refresh,
        n_boot=args.n_boot,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
