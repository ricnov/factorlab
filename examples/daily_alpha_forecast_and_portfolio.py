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

End-to-End Daily Workflow
-------------------------
1. **Live Market & Multi-Statement Point-in-Time Data Ingestion**:
   - Daily OHLCV, cash dividends, stock splits, style/benchmark ETFs, and FX
     pairs from Yahoo Finance (or ``SyntheticYahoo(..., rich_statements=True)``
     with ``--offline``).
   - Risk-free rates: 13-week US Treasury bill (``^IRX``) in USD; ECB euro
     short-term rate (€STR, negative-rate safe) with causal ``XEON.DE`` fallback
     in EUR.
   - Enriched PIT fundamentals: SEC EDGAR XBRL + 8-K/10-K/10-Q filing red-flag
     panel when ``SEC_USER_AGENT`` is configured in the US; otherwise the
     35-field multi-statement ``fetch_yahoo_pit_fundamentals`` extractor with
     EU/US publication lags, quarterly & semi-annual IFRS TTM aggregation,
     positive cash-outflow normalization, and IAS 21 FX translation into EUR.
2. **Full Equity Factor Catalogue, Optional Finnhub PIT Signals & Multi-Exchange Holiday Carry**:
   - Computes every available factor in ``EQUITY_FACTORS`` (up to 133 factors
     with SEC EDGAR; ~127 factors on Yahoo multi-statement panels including 8
     textbook styles, 88 published SOTA factors, and 36 novel FactorLab
     hypotheses spanning DuPont acceleration, cash-conversion & Cash-ROIC
     momentum, self-funded R&D, balance-sheet runway, stakeholder payout,
     confirmed fundamental-price momentum, crowding-adjusted & panic-hedged
     momentum, salience-filtered momentum, clientele-confirmed value, margin
     stability moat, self-funded growth efficiency, post-earnings conviction
     drift, liquidity-confirmed breakout, elastic inventory momentum, peer
     intraday momentum, big-firm industry lead-lag, HMXZ expected investment
     growth, Mohanram G-score, CHS distress, equity duration, inventory
     productivity, retained earnings to market, and downside tail correlation).
   - When ``FINNHUB_API_KEY`` is configured on US runs, enriches the panel with
     6 point-in-time signals: Form 4 insider purchase ratio (``mspr``), analyst
     consensus, revision, dispersion (Diether, Malloy & Scherbina 2002), and
     coverage breadth scores, plus consensus EPS surprises via ``FinnhubClient``.
   - Carries scores up to 3 trading days across single-exchange Eurozone
     holidays without inventing returns on closed days.
3. **Fundamental Multi-Factor Risk Model & Market Regime Detection**:
   - ``FactorRiskModel`` sized to the universe by ``size_factor_structure``: one
     free parameter per three stocks, spent on the market, then on the industries
     and Eurozone countries with five stocks (thin ones pooled), then on the
     Barra ``style_characteristics`` that are known and last a month. Twenty
     stocks carry the market and five styles; the S&P 500 carries every style
     but the 21-day reversal. The model's settings: Eigenfactor Monte Carlo
     adjustment, 21-day volatility regime multiplier, Newey-West factor
     covariance, ``max_stale_bars=3`` holiday carry.
   - Causal ``StatisticalJumpModel.predict_online`` + rolling Mahalanobis
     ``RiskMetrics.turbulence_index`` regime risk budget scalar.
4. **Walk-Forward Multi-Horizon, Macro-Residual ML & Cost-Aware Nonlinear SDF Combination (``5d``, ``21d``, ``63d``)**:
   - Trains supervised combiners on strictly date-by-date causal macro-residual
     returns (stripping Market + lagged CAPM Beta + Sector + Country variance
     after Paleologo 2025 while preserving 100% of priced style & anomaly premia).
   - Strictly out-of-sample blends of ``cost_aware_sdf_combination`` (trade-canceling,
     FTT- & spread-aware, PC-shrunk cross-sectional characteristic SDF),
     ``nonlinear_rff_sdf_combination`` (Didisheim et al. 2024 / Jensen et al.
     2024 *RFS* cost-aware nonlinear Random Fourier Feature SDF),
     ``walk_forward_combination`` (Ridge and ``HistGradientBoostingRegressor``
     with ``lag=1`` and ``embargo=1``), ``equal_weight_composite``,
     ``factor_momentum_composite``, ``IPCA`` (Kelly, Pruitt & Su 2019 *JFE*,
     ``horizon=23`` purged), ``RandomFourierFeaturesRidge`` (Kelly, Malamud &
     Zhou 2024 *JF*, ``horizon=23`` purged), Kelly-Malamud-Pedersen (2023)
     ``principal_portfolios(..., singular_value_weighted=True)``, and optional
     point-in-time Jensen-Kelly-Pedersen (2023) global theme priors
     (``--jkp-prior``) and Chen-Zimmermann Open Source Asset Pricing 212-predictor
     theme priors (``--openap-prior``).
5. **Calibrated ``%`` Expected Return Forecasts, Epistemic Alpha SE & Multiple-Testing Evidence**:
   - Converts standardized multi-horizon alpha scores into calibrated ``5d``,
     ``21d``, ``63d``, and annualized expected active returns (``%``) via the
     Grinold-Kahn fundamental law with Empirical-Bayes shrunk OOS IC (Hansen-Hodrick standard error)
     multiplied by each stock's ``FactorRiskModel`` specific volatility
     ``sigma_spec_i * sqrt(h)``, alongside cross-model epistemic disagreement
     ``alpha_se_1d_bps`` and per-stock round-trip spread + European FTT hurdles.
   - Evaluates the factor catalogue and combinations with ``TrialRegistry`` and
     ``evaluate_factor_zoo`` (``DSR``, Romano-Wolf ``p_romano_wolf``,
     Benjamini-Yekutieli ``q_bhy``, and textbook-style ``spanning_alpha``).
6. **Tax-, Cost- & Alpha-Uncertainty-Aware Conic + Dynamic Multi-Period Portfolio & Euler Risk Attribution**:
   - Solves BOTH ``ConstrainedMeanVarianceOptimizer`` (asymmetric ``buy_cost``
     including 40 bps French / 20 bps Italian & Spanish FTT and ``sell_cost``,
     Ceria & Stubbs 2006 / Boyd et al. 2024 "Markowitz++" net-zero ellipsoidal
     ``alpha_uncertainty`` SOCP cone, simultaneous ``sector`` & ``country``
     active bounds, tracking-error cap) AND ``GarleanuPedersenOptimizer``
     (Gârleanu & Pedersen 2013 *JF* closed-form Riccati partial trade rate toward
     a decay-attenuated multi-horizon aim portfolio with causal Empirical-Bayes
     AR(1) ``estimate_sleeve_decays`` across ``alpha_5d``, ``alpha_21d``,
     ``alpha_63d``).
   - Computes exact **Euler Risk & Factor Attribution Decomposition**
     (``FactorRiskModel.decompose`` per-asset ``%`` risk shares summing to
     ``100.0%`` and systematic market/industry/country/style vs specific
     variance shares) cross-checked against Ledoit-Wolf (2022) nonlinear
     ``qis_covariance``.
7. **Holdings-to-Order Execution Blotter & Optional Walk-Forward Backtest / CPCV (``--backtest``, ``--cpcv``)**:
   - Reads optional ``--holdings`` (CSV or JSON of current shares or weights,
     including optional ``CASH`` balance rows) and ``--capital``, generating a
     whole-share (or ``--fractional``) ``BUY`` / ``SELL`` order list and
     broker-ready ``orders_<as_of>.md`` action sheet with ``--max-names`` and
     ``--no-trade-band`` controls.
   - With ``--backtest`` (and optional ``--cpcv``), runs ``BacktestEngine``
     comparing ``GarleanuPedersenOptimizer`` vs ``ConstrainedMeanVarianceOptimizer``
     net of ``CompositeCostModel`` (commission + ``EDGE`` spread +
     ``TransactionTaxModel`` FTT + ``FundingCostModel`` short borrow), reporting
     ``PSR``, ``DSR`` (against the full ``TrialRegistry``), ``MinTRL``,
     Ledoit-Wolf HAC Sharpe difference test, and CPCV path Sharpe distribution.
8. **Self-Contained Daily HTML Dashboard, CSVs & Run-Over-Run State Tracking**:
   - Writes ``latest.html``, ``forecast_<as_of>.html``, ``latest_forecasts.csv``,
     ``latest_orders.csv``, ``orders_<as_of>.md``, ``whats_new.md``,
     ``latest.json``, and ``signal_state.json``.

Usage Examples
--------------
::

    # Live US 50-stock 11-sector daily forecast & $100k benchmark-relative portfolio
    python examples/daily_alpha_forecast_and_portfolio.py --market us_50 --capital 100000

    # Live Eurozone EURO STOXX 50 daily forecast, €250k FTT-aware portfolio & walk-forward backtest
    python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --capital 250000 --backtest

    # Rebalance from existing holdings CSV into market-neutral long-short book
    python examples/daily_alpha_forecast_and_portfolio.py --market us_50 \\
        --portfolio-mode market_neutral --holdings my_holdings.csv --capital 200000

    # Offline deterministic smoke run (no network required)
    python examples/daily_alpha_forecast_and_portfolio.py --market eurozone --offline

    # One private account in euro at FinecoBank: S&P 500, Nasdaq-100, euro-area shares and ETFs, long only,
    # whole shares, every fee and tax (docs/private_account.md)
    python examples/daily_alpha_forecast_and_portfolio.py --account fineco --capital 20000
    python examples/daily_alpha_forecast_and_portfolio.py --account fineco --holdings my_account.csv
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import tempfile
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import warnings

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from factorlab.analytics.performance_attribution import FactorDay, factor_day
from factorlab.backtesting import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.core.pipeline import Pipeline
from factorlab.data import (
    US_SECTOR_LEADERS_50,
    EquityMarket,
    get_market,
)
from factorlab.data.sources import (
    DEFAULT_CONCEPTS,
    EXTENDED_CONCEPTS,
    FACTORLAB_THEME_TO_JKP,
    FORMER_MEMBER_SECTORS,
    FINNHUB_API_KEY_ENV,
    FINNHUB_PANEL_COLUMNS,
    MASSIVE_API_KEY_ENV,
    PRICE_COLUMNS,
    SEC_USER_AGENT_ENV,
    TIINGO_API_KEY_ENV,
    DataSourceError,
    EcbClient,
    EdgarClient,
    FinnhubClient,
    HttpClient,
    JkpClient,
    MassiveClient,
    OpenAssetPricingClient,
    SyntheticYahoo,
    TiingoClient,
    NASDAQ100_MEMBERS,
    add_split_factor,
    cap_weight_basis,
    eurozone_exchange_holidays,
    fetch_delisting_aware_prices,
    fetch_nasdaq100_universe,
    fetch_sp500_universe,
    fetch_us_large_universe,
    fetch_yahoo_pit_fundamentals,
    finnhub_pit_panel,
    jkp_available_from,
    jkp_factor_momentum_prior,
    jkp_long_run_premia,
    market_cap,
    openap_available_from,
    openap_factor_momentum_prior,
    openap_long_run_premia,
    sic_to_industry,
    yfinance_to_panel,
)
from factorlab.data.share_basis import add_share_factor, filed_share_counts, share_split_events
from factorlab.data.share_checks import SHARES_PER_RECEIPT, plausible_counts, repair_market_caps, shares_per_receipt
from factorlab.data.sources._prices import keep_needed_security, need_windows
from factorlab.data.sources.delisted import _wrong_company_at_yahoo
from factorlab.data.universe import PointInTimeUniverse, audit_survivorship
from factorlab.factors.library.equity import (
    EQUITY_FACTORS,
    available_equity_factors,
    compute_equity_factors,
    equity_factor_table,
    sec_filing_panel,
)
from factorlab.factors.library.liquidity import EDGE
from factorlab.learning.ipca import IPCA
from factorlab.learning.rff import RandomFourierFeaturesRidge
from factorlab.portfolio.account import (
    FINECO_PLANS,
    AccountAttribution,
    AccountData,
    AccountDiary,
    BrokerFees,
    Holdings,
    MarketData,
    MarketFactors,
    PaperAccount,
    PurchaseTaxes,
    account_html,
    attribute_account,
    attribute_lists,
    blend_alpha,
    compare_accounts,
    fetch_account_prices,
    fetch_closes,
    fineco_fees,
    group_returns,
    index_rules,
    last_completed_session,
    last_started_session,
    limit_price as broker_limit_price,
    orders_markdown,
    pair_days,
    picks_record,
    plan_day,
    read_holdings,
    reasons,
    run_state,
    sector_view,
    simulate_account,
    simulated_account_prices,
    write_text_atomic,
)
from factorlab.portfolio.account.holdings import parse_number
from factorlab.portfolio.account.macro import account_macro_reading, macro_block
from factorlab.portfolio.account.report import MARKET_NAMES, fixed_lists_text, to_json
from factorlab.portfolio.cost_models import (
    CompositeCostModel,
    FixedCommissionModel,
    FundingCostModel,
    PerTradeCommissionModel,
    SpreadCostModel,
    TransactionTaxModel,
)
from factorlab.portfolio.optimization import (
    ConstrainedMeanVarianceOptimizer,
    GarleanuPedersenOptimizer,
    TaxAwarePortfolioOptimizer,
    parse_tax_lots,
)
from factorlab.research import (
    AdaptiveConformalAlpha,
    StatisticalJumpModel,
    TrialRegistry,
    cost_aware_sdf_combination,
    cross_sectional_ic,
    equal_weight_composite,
    evaluate_factor_zoo,
    factor_evidence,
    factor_momentum_composite,
    implementable_sdf_combination,
    load_signal_state,
    minimum_track_record_length,
    nonlinear_rff_sdf_combination,
    previous_summary,
    principal_portfolios,
    qis_covariance,
    sharpe_difference_test,
    update_signal_state,
    walk_forward_combination,
)
from factorlab.research import paper_portfolio as paper_ledger
from factorlab.research.signal_trial import SignalTrial, TrialData, default_signals
from factorlab.risk import FactorRiskModel, RiskMetrics, bars_to_next_event, size_factor_structure
from factorlab.risk.characteristics import macro_shocks, style_characteristics
from factorlab.strategy.strategy import Strategy
from factorlab.visualization.report import HtmlReport

ANN_FACTOR = 252
COMMISSION_RATE = 0.0002          # 2 bps institutional execution commission (default of the stage functions)
# Broker commission assumed by the runner per market region: (bps of trade value, minimum per order in the market's
# currency). The values follow the fixed-price plan of a low-cost broker (Interactive Brokers, schedule read on
# 22 Dec 2026: US 0.005 USD a share with a 1.00 USD minimum, about 0.3 to 2.5 bps on a 20 to 200 USD share; Western
# Europe 0.05% of the trade value with a 3.00 EUR minimum). Set --commission-bps / --min-commission to your broker's.
BROKER_COMMISSIONS: Dict[str, Tuple[float, float]] = {"us": (2.0, 1.00), "eurozone": (5.0, 3.00)}
# An order is not worth sending when the minimum commission is more than this share of its value (1% each way).
MAX_MIN_COMMISSION_SHARE = 0.01
PAPER_LEDGER_NAME = "paper_portfolio.json"           # --paper: positions, cash, pending orders, history, forecasts
PAPER_HISTORY_NAME = "paper_portfolio_history.csv"   # --paper: daily value of the paper and benchmark accounts
ACCOUNT_REPORT_DIR = "factorlab_account"             # --account fineco: default output folder
ACCOUNT_HURDLE = 3.0                                 # --account: times an order has to earn its costs before it is placed
ACCOUNT_LEAST_SKILL = 0.005                          # --account: rank correlation behind the list of picks while none has been measured
#: Endings of Yahoo's tickers on exchanges that quote in euro
EURO_LISTINGS = ("MI", "DE", "PA", "AS", "BR", "MC", "HE", "VI", "LS", "IR", "F", "AT")
#: What the holdings of an account are read against, beside the currencies of its markets: name -> FRED series.
ACCOUNT_MACRO_SERIES = {"rate": "DGS10", "oil": "DCOILWTICO"}
ACCOUNT_STATE_NAME = "account_state.json"            # what the last run saw: tells a share split from a crash
ACCOUNT_SIMULATION_NAME = "account_simulation.json"  # --simulate: the rules in the past, shown until the next run of it
PAPER_ACCOUNT_NAME = "paper_account.json"            # --paper with --account
SIGNAL_TRIAL_NAME = "signal_trials.json"             # --account: signals followed on paper (factorlab.research.signal_trial)
ACCOUNT_DIARY_NAME = "account_diary.json"            # the real account from one holdings file to the next
FINECO_PLAN_ENV = "FACTORLAB_FINECO_PLAN"            # price list of the account when --fineco-plan is not given
DEFAULT_HALF_SPREAD = 0.0002      # 2 bps fallback half-spread on liquid large caps
ASSUMED_ERP_ANNUAL = 0.045        # 4.5% long-run annualized equity risk premium for total-return reference
HORIZON_PRIORS = {"alpha_5d": 0.20, "alpha_21d": 0.50, "alpha_63d": 0.30}
# Prior belief on the information coefficient (IC) of each combined signal before its own out-of-sample record is
# read. "sceptical" (default) centres the belief on zero skill, the reading of the replication literature for a
# signal that has not yet proven itself (Harvey, Liu & Zhu 2016; McLean & Pontiff 2016; Hou, Xue & Zhang 2020):
# the forecast then has exactly the size the measured record supports and is zero when the record is negative.
# "literature" centres it on the IC typical of published composite signals (0.02 to 0.035) and keeps a floor of
# 0.005, so a forecast is produced even where the record shows no skill; use it for demonstrations only.
IC_PRIOR_CHOICES = ("sceptical", "literature")
IC_PRIOR_MEANS: Dict[str, Dict[Any, float]] = {
    "sceptical": {5: 0.0, 21: 0.0, 63: 0.0, "composite_21": 0.0},
    "literature": {5: 0.020, 21: 0.028, 63: 0.035, "composite_21": 0.030},
}
IC_PRIOR_FLOORS = {"sceptical": 0.0, "literature": 0.005}
# Long-only mode can bar new positions in stocks the forecasts rank low, so the caps are not filled with names the
# model expects to lag. A bar is a hard limit, and a hard limit that reads only the sign of a forecast takes the
# same active risk whether the measured IC is 0.03 or 0.002, where theory sizes active risk in proportion to the
# skill (Grinold & Kahn 2000) and every added constraint lowers the transfer of that skill into the portfolio
# (Clarke, de Silva & Thorley 2002). "evidence" (default) bars a stock only when its forecast is below zero by
# more than LONG_ONLY_GUARD_SE standard errors (``forecast_t_ratio``): the bar then bites in step with the record
# of the signal and lifts entirely while that record is within one standard error of no skill. "sign" bars every
# stock with a negative forecast or score, whatever its size (the rule before). "off" leaves the whole trade-off
# between forecast and active risk to the optimizer.
LONG_ONLY_GUARD_CHOICES = ("evidence", "sign", "off")
LONG_ONLY_GUARD_SE = 1.0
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
UNIVERSE_MODES = ("default", "us_50", "sp500_pit", "us_large")
PIT_UNIVERSE_MODES = ("sp500_pit", "us_large")
#: SEC number of a company -> its number before a reorganisation. The SEC's ticker list knows only the new one, whose
#: filings start with the reorganisation. Checked against the SEC's submission records on 26 December 2026.
PREDECESSOR_CIKS = {
    "0002115436": "0000034088",   # ExxonMobil Holdings, July 2026
    "0002012383": "0001364742",   # BlackRock, October 2024
    "0002041610": "0000813828",   # Skydance (Paramount Global), August 2025
    "0001996862": "0001144519",   # Bunge Global, November 2023
    "0001858681": "0001411494",   # Apollo Global Management, January 2022
    "0001835632": "0001058057",   # Marvell Technology, April 2021
}
MAX_CARRIED_BARS = 3   # a member without a price today keeps its last one for this many bars, marked for review
PRICE_SOURCE_CHOICES = ("auto", "yahoo", "delisting_aware")
FINNHUB_MODE_CHOICES = ("auto", "on", "off")
FINNHUB_FACTOR_META: Dict[str, Dict[str, Any]] = {
    "finnhub_insider_mspr": {
        "theme": "issuance",
        "origin": "published",
        "sign": +1,
        "speed": "slow",
        "holding_bars": 63,
        "reference": "Lakonishok and Lee (2001); Cohen, Malloy and Pomorski (2012)",
        "description": "SEC Form 4 3-month smoothed Monthly Share Purchase Ratio (MSPR) from Finnhub.",
    },
    "finnhub_analyst_consensus": {
        "theme": "earnings",
        "origin": "published",
        "sign": +1,
        "speed": "medium",
        "holding_bars": 21,
        "reference": "Womack (1996); Barber, Lehavy, McNichols and Trueman (2001)",
        "description": "Net Wall Street analyst recommendation score in [-2, +2] from Finnhub.",
    },
    "finnhub_analyst_revision": {
        "theme": "earnings",
        "origin": "published",
        "sign": +1,
        "speed": "medium",
        "holding_bars": 21,
        "reference": "Chan, Jegadeesh and Lakonishok (1996)",
        "description": "Trailing 3-month change in Wall Street analyst recommendation consensus score.",
    },
    "finnhub_analyst_dispersion": {
        "theme": "earnings",
        "origin": "published",
        "sign": -1,
        "speed": "medium",
        "holding_bars": 21,
        "reference": "Diether, Malloy and Scherbina (2002)",
        "description": "Cross-analyst rating dispersion (SD across 5-tier ratings when total_analysts >= 3) from Finnhub.",
    },
    "finnhub_analyst_breadth": {
        "theme": "earnings",
        "origin": "published",
        "sign": +1,
        "speed": "medium",
        "holding_bars": 21,
        "reference": "Barber, Lehavy, McNichols and Trueman (2001); Chan, Jegadeesh and Lakonishok (1996)",
        "description": "Equal blend of net bullish analyst coverage breadth and its 1-to-3-month revision from Finnhub.",
    },
    "finnhub_eps_surprise_pct": {
        "theme": "earnings",
        "origin": "published",
        "sign": +1,
        "speed": "medium",
        "holding_bars": 21,
        "reference": "Livnat and Mendenhall (2006)",
        "description": "Quarterly actual vs Wall Street consensus EPS percentage surprise from Finnhub.",
    },
}
# yfinance ``download(..., auto_adjust=False, actions=True)`` field -> PRICE_COLUMNS name. Both conventions agree:
# OHLC/volume/dividends restated for splits (not dividends), ``Adj Close`` split- and dividend-adjusted, and
# ``Stock Splits`` holding the ratio on the split day (0.0 otherwise).
RAW_FIELD_TO_PANEL = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}
CASH_TICKERS = (
    "CASH",
    "$CASH",
    "CASH_BALANCE",
    "CASH_EUR",
    "CASH_USD",
    "CASH.EUR",
    "CASH.USD",
    "EUR_CASH",
    "USD_CASH",
    "CASH_BALANCE_EUR",
    "CASH_BALANCE_USD",
    "EUR",
)
DEFAULT_LIMIT_BUFFER_BPS = 30.0   # suggested limit: last close +0.3% for buys / -0.3% for sells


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


def _fill_benchmark_gaps(price: pd.Series, market_return: pd.Series) -> Tuple[pd.Series, List[pd.Timestamp]]:
    """
    Daily returns of the benchmark fund where some of its closes are missing.

    Carrying the last price over a missing close reads as a day of 0% followed by a jump, which the regime model and
    the paper portfolio take for a calm day and a shock. A day without a close gets ``market_return`` instead, the
    return of the universe weighted by market capitalization. The day the fund's price is back gets what is left, so
    that the gap adds up to what the fund's two prices show. No filled day changes once the next price is known: the
    paper portfolio books each day once. Returns the returns and the days without a close of the fund.
    """
    p = price.astype(float).where(price > 0.0)
    ret = p.ffill().pct_change()
    first = p.first_valid_index()
    if first is None:
        return ret, []
    gaps = p.index[p.isna() & (p.index > first)]
    if not len(gaps):
        return ret, []
    ret.loc[gaps] = market_return.reindex(gaps).astype(float).fillna(0.0)
    known = p.dropna().index
    for left, right in zip(known[:-1], known[1:]):
        inside = gaps[(gaps > left) & (gaps < right)]
        if len(inside):
            ret.loc[right] = float(p[right] / p[left]) / float((1.0 + ret.loc[inside]).prod()) - 1.0
    return ret, list(gaps)


def _universe_return(panel: pd.DataFrame) -> pd.Series:
    """Daily return of the universe, weighted by the market capitalization of the day before (equal weights without)."""
    member = panel["in_universe"].astype(bool) if "in_universe" in panel.columns else pd.Series(True, index=panel.index)
    basis = cap_weight_basis(panel[member.to_numpy()], universe_col=None) if "mkt_cap" in panel.columns else member[member].astype(float)
    weight = basis.reindex(panel.index).groupby(level=1).shift(1)
    ret = panel["ret"].where(weight.notna())
    weight = weight.where(ret.notna())
    total = weight.groupby(level=0).sum()
    return ((weight * ret).groupby(level=0).sum() / total.where(total > 0.0)).rename("universe_return")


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
                # A money-market fund's price moves in steps of one cent, so the mean of a handful of daily
                # returns is no rate (one or two returns gave 4.7% for January 2023 against a true 1.9%).
                # The accrual needs a month of returns; until then the market's default rate stands, which
                # keeps the series causal.
                accrual = (
                    adj_close_all[fund]
                    .reindex(trading_dates)
                    .ffill()
                    .pct_change()
                    .rolling(63, min_periods=21)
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


def _carry_last_bars(
    panel: pd.DataFrame, trading_dates: pd.DatetimeIndex, enabled: bool = True, limit: int = MAX_CARRIED_BARS
) -> Tuple[pd.DataFrame, Dict[str, pd.Timestamp]]:
    """
    Give a stock without a bar at the end of the panel its last known prices for up to ``limit`` bars.

    A provider that has not delivered the last bar of one stock yet, or a trading halt, would otherwise drop the
    stock from the ranking of the day, and a holder of it would be told to sell. The carried bars have a return of
    zero and no volume. Returns the panel and the date of the last real price of every stock treated this way.
    Markets with several exchanges have their own rule for closed ones (``calendar_min_share``).
    """
    carried: Dict[str, pd.Timestamp] = {}
    if not enabled or len(trading_dates) < limit + 2:
        return panel, carried
    tail = trading_dates[-(limit + 1):]
    closes = panel["close"].reindex(pd.MultiIndex.from_product([tail, panel.index.get_level_values(1).unique()])).unstack(level=1)
    ended = closes.columns[closes.iloc[-1].isna() & closes.notna().any()]
    if len(ended) == 0:
        return panel, carried
    fields = ["open", "high", "low", "close", "raw_close"]
    out = panel.copy()
    for ticker in ended:
        last = closes[ticker].last_valid_index()
        for day in tail[tail > last]:
            out.loc[(day, ticker), fields] = float(panel.at[(last, ticker), "close"])
            out.loc[(day, ticker), "raw_close"] = float(panel.at[(last, ticker), "raw_close"])
            out.loc[(day, ticker), ["volume", "dollar_volume"]] = np.nan
        carried[str(ticker)] = pd.Timestamp(last)
    return out, carried


def _join_predecessor_accounts(
    client: EdgarClient,
    fund: pd.DataFrame,
    held: Sequence[str],
    trading_dates: pd.DatetimeIndex,
    universe: Optional[PointInTimeUniverse],
    **options: Any,
) -> Tuple[pd.DataFrame, List[str]]:
    """Fill the accounts of a company that reports under a new SEC number with those filed under its old one."""
    ciks = client.resolve_ciks(held, universe=universe)
    old = {PREDECESSOR_CIKS[c]: str(t) for t, c in ciks.items() if isinstance(c, str) and c in PREDECESSOR_CIKS}
    if not old:
        return fund, []
    before = client.fundamentals(list(old), trading_dates, **options)
    if before.empty:
        return fund, []
    before = before.rename(index=old, level=1)
    if fund.empty:
        return before.sort_index(), sorted(old.values())
    return fund.combine_first(before).reindex(columns=fund.columns).sort_index(), sorted(set(before.index.get_level_values(1)))


def _fill_missing_caps(panel: pd.DataFrame, closes: pd.DataFrame) -> List[str]:
    """
    Fill missing ``mkt_cap`` from the market value of the public float in the annual report, moved with the price.

    Companies with several share classes (Berkshire Hathaway, Visa) report no single share count, so their
    capitalization cannot be computed and the index weights would treat some of the largest companies as average ones.
    The float is a little less than the whole company and is what an index counts. Returns the tickers whose latest
    capitalization comes from it. A float that fits neither the one of the year before nor its price (Ares Management
    filed 0.3 billion dollars after 25.5) is replaced by that earlier one, moved with the price.
    """
    need = {"public_float", "public_float_period_end", "mkt_cap", "raw_close"}
    if not need.issubset(panel.columns):
        return []
    known = panel["public_float"].gt(0.0) & panel["public_float_period_end"].notna()
    gap = panel["mkt_cap"].isna() & known
    filled: List[str] = []
    for ticker in panel.index[gap].get_level_values(1).unique():
        if ticker not in closes.columns:
            continue
        px = pd.to_numeric(closes[ticker], errors="coerce").dropna()
        mine = np.asarray(panel.index.get_level_values(1) == ticker)
        rows = panel.index[known & mine]                    # every float of the company, so that the first one to be used has a past
        ends = pd.DatetimeIndex(pd.to_datetime(panel.loc[rows, "public_float_period_end"]))
        pos = np.clip(px.index.searchsorted(ends, side="right") - 1, 0, len(px) - 1)
        shares = pd.Series(panel.loc[rows, "public_float"].to_numpy(dtype=float) / px.to_numpy(dtype=float)[pos], index=rows.get_level_values(0))
        # Right floats move by up to ten times in a year (Moderna, Carvana); wrong units are off by a thousand
        shares, _ = plausible_counts(shares, limit=20.0, patience=600)
        value = pd.Series(shares.to_numpy(dtype=float) * panel.loc[rows, "raw_close"].to_numpy(dtype=float), index=rows)
        rows = panel.index[gap & mine]
        panel.loc[rows, "mkt_cap"] = value.reindex(rows)
        if rows[-1][0] == panel.index.get_level_values(0).max():
            filled.append(str(ticker))
    return sorted(filled)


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

    def _late(df_in: pd.DataFrame) -> List[str]:
        """Symbols without the last bar while most others have it: asked for again, a few at most."""
        close = df_in["Close"]
        close = close[[s for s in symbols if s in close.columns]].dropna(how="all")
        if len(close) < 3:
            return []
        last = close.iloc[-1].notna()
        recent = close.iloc[-4:-1].notna().any()
        late = [str(s) for s in close.columns if not last[s] and recent[s]]
        return late if float(last.sum()) >= 0.8 * float((last | recent).sum()) and len(late) <= 25 else []

    extra_cols: Dict[Tuple[Any, Any], pd.Series] = {}
    existing_cols = set(raw.columns)
    fields = list(raw.columns.get_level_values(0).unique())
    for sym in [*_missing(raw), *_late(raw)]:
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


# ---------------------------------------------------------------------------
# Helpers: Delisting-Aware US Price Fill (Tiingo / Massive) & Cross-Source Price Sanity Check
# ---------------------------------------------------------------------------


def _price_api_keys() -> Dict[str, bool]:
    """Which rationed US price/data sources have an API key in the environment (values are never read out)."""
    return {
        "tiingo": bool(os.environ.get(TIINGO_API_KEY_ENV, "").strip()),
        "massive": bool(os.environ.get(MASSIVE_API_KEY_ENV, "").strip() or os.environ.get("POLYGON_API_KEY", "").strip()),
        "finnhub": bool(os.environ.get(FINNHUB_API_KEY_ENV, "").strip()),
    }


def resolve_price_source(price_source: str, market: EquityMarket, simulated: bool) -> Tuple[str, str]:
    """
    Decide the effective equity price source: ``"simulated"``, ``"yahoo"`` or ``"delisting_aware"``.

    ``auto`` and ``delisting_aware`` use Tiingo/Massive only on live US runs with at least one API key;
    otherwise the run falls back to Yahoo Finance and the returned reason says why.
    """
    if price_source not in PRICE_SOURCE_CHOICES:
        raise ValueError(f"price_source must be one of {PRICE_SOURCE_CHOICES}.")
    if simulated:
        return "simulated", "SyntheticYahoo offline data (no network)"
    if price_source == "yahoo":
        return "yahoo", "Yahoo Finance only (--price-source yahoo)"
    if not market.edgar:
        return "yahoo", f"Tiingo/Massive cover US listings only; {market.name} prices come from Yahoo Finance"
    keys = _price_api_keys()
    if not (keys["tiingo"] or keys["massive"]):
        return "yahoo", (
            f"no {TIINGO_API_KEY_ENV} / {MASSIVE_API_KEY_ENV} set, so delisted or Yahoo-missing US names cannot be "
            "recovered (Yahoo Finance only)"
        )
    used = " then ".join(name.capitalize() for name in ("tiingo", "massive") if keys[name])
    return "delisting_aware", f"Yahoo Finance first; {used} fill US tickers Yahoo lacks or covers thinly"


def raw_to_price_panel(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Reshape the runner's yfinance-style ``(field, ticker)`` frame into a ``(date, ticker)`` PRICE_COLUMNS panel."""
    if raw is None or raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))
    sub = raw.loc[:, raw.columns.get_level_values(1).isin([str(t) for t in tickers])]
    sub = sub.loc[:, sub.columns.get_level_values(0).isin(list(RAW_FIELD_TO_PANEL))]
    if sub.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))
    panel = add_split_factor(yfinance_to_panel(sub))
    return panel.reindex(columns=PRICE_COLUMNS)


def price_panel_to_raw(panel: pd.DataFrame, tickers: Sequence[str], index: pd.Index) -> pd.DataFrame:
    """
    Inverse of :func:`raw_to_price_panel` for ``tickers``: a yfinance-style ``(field, ticker)`` frame on ``index``.

    The library panels from Tiingo/Massive follow Yahoo's conventions exactly (``close`` restated for
    splits only, ``adj_close`` total-return adjusted, split-restated ``volume``/``dividends``, ``splits``
    ratio on the split day else 0), so the runner's ``adj_mult``, ``split_factor``, ``close_unadj`` and
    dividend-yield arithmetic is unchanged for recovered names.
    """
    cols: Dict[Tuple[str, str], pd.Series] = {}
    if panel is None or len(panel) == 0:
        return pd.DataFrame(index=index)
    present = set(panel.index.get_level_values(1).astype(str))
    close_wide = panel["close"].unstack(level=1) if "close" in panel.columns else None
    if close_wide is not None:
        close_wide.index = pd.to_datetime(close_wide.index)
    for field, col in RAW_FIELD_TO_PANEL.items():
        if col not in panel.columns:
            continue
        wide = panel[col].unstack(level=1)
        wide.index = pd.to_datetime(wide.index)
        for t in tickers:
            if str(t) in present and str(t) in wide.columns:
                s = wide[str(t)].reindex(index).astype(float)
                if col in ("dividends", "splits") and close_wide is not None and str(t) in close_wide.columns:
                    traded = close_wide[str(t)].reindex(index).notna()
                    s = s.fillna(0.0).where(traded, np.nan)
                cols[(field, str(t))] = s
    if not cols:
        return pd.DataFrame(index=index)
    out = pd.DataFrame(cols, index=index)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


class _CappedMassive:
    """Massive client proxy that requests at most ``max_tickers`` symbols inside the plan's history (5 calls/min free)."""

    def __init__(self, client: Any, max_tickers: int):
        self._client = client
        self.max_tickers = max(int(max_tickers), 0)
        self.skipped: List[str] = []
        self.http = getattr(client, "http", None)

    @property
    def first_date(self) -> Optional[pd.Timestamp]:
        return getattr(self._client, "first_date", None)

    def fetch_prices(self, tickers: Iterable[str], start: Any, end: Any = None, universe: Any = None, **kwargs: Any):
        from factorlab.data.sources._prices import need_windows

        syms = [str(t) for t in tickers]
        floor = self.first_date
        first, last = pd.Timestamp(start), pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
        windows = need_windows(syms, first, last, universe)
        inside = [s for s in syms if floor is None or windows[s][1] >= floor]
        outside = [s for s in syms if s not in set(inside)]
        take = inside[: self.max_tickers]
        self.skipped = inside[self.max_tickers:]
        if not take:
            return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))
        return self._client.fetch_prices(take + outside, start, end, universe=universe, **kwargs)


def _jsonable(obj: Any, digits: int = 6) -> Any:
    """Recursively convert numpy/pandas scalars & containers into strict RFC-8259 JSON-safe Python objects."""
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v, digits) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits) if np.isfinite(obj) else None
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def fill_equities_from_delisting_sources(
    raw: pd.DataFrame,
    equities: Sequence[str],
    start: Any,
    end: Any,
    universe: Optional[PointInTimeUniverse] = None,
    max_tiingo_requests: Optional[int] = 40,
    max_massive_tickers: Optional[int] = 10,
    tiingo: Any = None,
    massive: Any = None,
    fetcher: Any = None,
    stale_days: int = 7,
    max_gap_days: int = 45,
    name_checker: Any = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fill equities that Yahoo Finance lacks or covers thinly with Tiingo/Massive bars (US listings only).

    Reuses :func:`factorlab.data.sources.fetch_delisting_aware_prices` with the already downloaded Yahoo
    frame as its ``primary`` loader, so no Yahoo price request is repeated: departed tickers are first
    gap-checked (:func:`keep_needed_security`) and name-checked (:func:`_wrong_company_at_yahoo`) against
    ``universe.metadata['name']`` so recycled wrong-company Yahoo series are stripped before Tiingo/Massive
    recovery and never resurrected in ``raw``.
    """
    if max_tiingo_requests is not None and (isinstance(max_tiingo_requests, bool) or int(max_tiingo_requests) < 0):
        raise ValueError(f"max_tiingo_requests must be >= 0, got {max_tiingo_requests!r}.")
    if max_massive_tickers is not None and (isinstance(max_massive_tickers, bool) or int(max_massive_tickers) < 0):
        raise ValueError(f"max_massive_tickers must be >= 0, got {max_massive_tickers!r}.")

    equities = [str(t) for t in equities]
    fetch = fetcher or fetch_delisting_aware_prices
    info: Dict[str, Any] = {
        "mode": "delisting_aware",
        "recovered": [],
        "recovered_delisted": [],
        "not_fetched": [],
        "name_mismatches": {},
        "warnings": [],
    }
    keys = _price_api_keys()
    tiingo_c = tiingo if tiingo is not None else (TiingoClient() if keys["tiingo"] else False)
    massive_c = massive if massive is not None else (MassiveClient() if keys["massive"] else False)
    if massive_c and max_massive_tickers is not None:
        massive_c = _CappedMassive(massive_c, max_massive_tickers)
    tiingo_before = int(getattr(getattr(tiingo_c, "http", None), "n_requests", 0) or 0) if tiingo_c else 0

    yahoo_panel = raw_to_price_panel(raw, equities)
    first_ts = pd.Timestamp(start)
    last_ts = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
    windows = need_windows(equities, first_ts, last_ts, universe)
    yahoo_panel_clean, gap_dropped = keep_needed_security(yahoo_panel, windows, max_gap_days=int(max_gap_days))

    yahoo_mismatches: Dict[str, Any] = {}
    name_warnings: List[str] = []
    if len(yahoo_panel_clean) > 0 and universe is not None:
        check_fn = name_checker if name_checker is not None else _wrong_company_at_yahoo
        yahoo_found = sorted(set(yahoo_panel_clean.index.get_level_values(1).astype(str)))
        with warnings.catch_warnings(record=True) as w_names:
            warnings.simplefilter("always")
            yahoo_mismatches = dict(check_fn(yahoo_found, universe, first_ts, None, int(max_gap_days)) or {})
        name_warnings = [str(w.message) for w in w_names if issubclass(w.category, UserWarning)]
        if yahoo_mismatches:
            yahoo_panel_clean = yahoo_panel_clean[
                ~yahoo_panel_clean.index.get_level_values(1).isin(set(yahoo_mismatches))
            ]

    def _primary(syms: Sequence[str], first: Any, last: Any) -> pd.DataFrame:
        if yahoo_panel_clean.empty:
            return yahoo_panel_clean
        d = yahoo_panel_clean.index.get_level_values(0)
        return yahoo_panel_clean[(d >= pd.Timestamp(first)) & (d <= pd.Timestamp(last))]

    caught: List[str] = []
    try:
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            filled = fetch(
                equities,
                start,
                end,
                universe=universe,
                tiingo=tiingo_c,
                massive=massive_c,
                primary=_primary,
                on_bias="ignore",
                on_quota="warn",
                max_tiingo_requests=max_tiingo_requests,
                max_gap_days=int(max_gap_days),
            )
        caught = [*name_warnings, *[str(w.message) for w in w_list if issubclass(w.category, UserWarning)]]
    except Exception as exc:  # network, quota, key or parsing failure: keep cleaned Yahoo data and say so
        bad_yahoo = set(gap_dropped) | {str(k) for k in yahoo_mismatches}
        if bad_yahoo:
            drop_bad = [c for c in raw.columns if c[1] in bad_yahoo]
            if drop_bad:
                raw = raw.drop(columns=drop_bad)
        yahoo_has = (
            set(yahoo_panel_clean.index.get_level_values(1).astype(str)) if len(yahoo_panel_clean) else set()
        ) - bad_yahoo
        info.update(
            {
                "mode": "yahoo",
                "error": f"{type(exc).__name__}: {exc}"[:400],
                "price_sources": {t: ("yahoo" if t in yahoo_has else "missing") for t in equities},
                "name_mismatches": {str(k): [str(x) for x in v] for k, v in yahoo_mismatches.items()},
                "recycled": sorted(bad_yahoo),
                "provider_incomplete": True,
                "warnings": name_warnings[:8],
            }
        )
        info["source_counts"] = pd.Series(info["price_sources"], dtype=object).value_counts().to_dict()
        return raw, info

    sources = {str(k): ("yahoo" if v == "primary" else str(v)) for k, v in dict(filled.attrs.get("price_sources", {})).items()}
    recovered = [t for t in equities if sources.get(t) in ("tiingo", "massive")]
    if recovered:
        rec_check = price_panel_to_raw(filled, recovered, raw.index)
        recovered = [t for t in recovered if ("Close", t) in rec_check.columns and rec_check[("Close", t)].notna().any()]

    unrec_yahoo_mm = {str(k): [str(x) for x in v] for k, v in yahoo_mismatches.items() if str(k) not in set(recovered)}
    filled_mm = {
        str(k): [str(x) for x in v]
        for k, v in dict(filled.attrs.get("name_mismatches", {})).items()
        if str(k) not in set(recovered)
    }
    all_mismatches: Dict[str, List[str]] = {**unrec_yahoo_mm, **filled_mm}
    recycled_list = sorted(
        (set(map(str, filled.attrs.get("recycled_tickers", []))) | set(unrec_yahoo_mm) | set(gap_dropped))
        - set(recovered)
    )
    rejected_tickers = (set(all_mismatches) | set(recycled_list)) - set(recovered)

    # Identify any Yahoo ticker whose post-departure recycled stretch was trimmed by keep_needed_security
    trimmed_yahoo: List[str] = []
    if not yahoo_panel.empty and not filled.empty:
        orig_counts = yahoo_panel["close"].dropna().groupby(level=1).size()
        fill_counts = filled["close"].dropna().groupby(level=1).size()
        trimmed_yahoo = [
            t
            for t in equities
            if sources.get(t) == "yahoo"
            and t not in set(recovered)
            and t not in rejected_tickers
            and 0 < int(fill_counts.get(t, 0)) < int(orig_counts.get(t, 0))
        ]

    writeback = list(dict.fromkeys([*recovered, *trimmed_yahoo]))
    if writeback:
        new_cols = price_panel_to_raw(filled, writeback, raw.index)
        drop_cols = [c for c in raw.columns if c[1] in set(writeback)]
        keep_new = new_cols.loc[:, new_cols.columns.get_level_values(1).isin(writeback)]
        keep_new = keep_new.loc[:, keep_new.columns.get_level_values(0).isin(list(raw.columns.get_level_values(0).unique()))]
        raw = pd.concat([raw.drop(columns=drop_cols), keep_new], axis=1).sort_index(axis=1)
        raw.columns = pd.MultiIndex.from_tuples(list(raw.columns))

    # Permanently drop unrecovered recycled / wrong-company Yahoo columns so they never enter the panel
    if rejected_tickers:
        drop_rej = [c for c in raw.columns if c[1] in rejected_tickers]
        if drop_rej:
            raw = raw.drop(columns=drop_rej)

    cutoff = pd.Timestamp(end) - pd.Timedelta(days=int(stale_days))
    recovered_delisted = [
        t for t in recovered if ("Close", t) in raw.columns and raw[("Close", t)].last_valid_index() is not None
        and raw[("Close", t)].last_valid_index() < cutoff
    ]
    price_sources = {t: sources.get(t, "missing") for t in equities}
    for t in recovered:
        price_sources[t] = sources[t]
    for t in equities:
        if (price_sources[t] in ("tiingo", "massive") and t not in recovered) or t in rejected_tickers:
            price_sources[t] = "missing"
    # Genuine thin-coverage Yahoo columns that were NOT rejected as recycled/wrong-company stay in the frame
    yahoo_unverified = [
        t
        for t in equities
        if price_sources[t] == "missing"
        and t not in rejected_tickers
        and ("Close", t) in raw.columns
        and raw[("Close", t)].notna().any()
    ]
    for t in yahoo_unverified:
        price_sources[t] = "yahoo"
    counts = {k: int(v) for k, v in pd.Series(price_sources, dtype=object).value_counts().items()}
    skipped_massive = list(getattr(massive_c, "skipped", []) or [])
    not_fetched_all = sorted(set(map(str, filled.attrs.get("not_fetched", []))) | set(skipped_massive))
    provider_failed = any(
        ("could not be used" in w.lower() or "allowance" in w.lower() or "quota" in w.lower()) for w in caught
    )
    tiingo_after = int(getattr(getattr(tiingo_c, "http", None), "n_requests", 0) or 0) if tiingo_c else 0
    info.update(
        {
            "price_sources": price_sources,
            "source_counts": counts,
            "recovered": recovered,
            "recovered_delisted": recovered_delisted,
            "recovered_from": {s: int(sum(1 for t in recovered if price_sources[t] == s)) for s in ("tiingo", "massive")},
            "not_fetched": not_fetched_all,
            "name_mismatches": all_mismatches,
            "recycled": recycled_list,
            "ticker_aliases": {str(k): str(v) for k, v in dict(filled.attrs.get("ticker_aliases", {})).items()},
            "missing": [t for t in equities if price_sources[t] == "missing"],
            "yahoo_unverified": yahoo_unverified,
            "tiingo_requests": max(tiingo_after - tiingo_before, 0),
            "massive_skipped_cap": skipped_massive,
            "provider_incomplete": bool(not_fetched_all or provider_failed),
            "warnings": caught[:8],
        }
    )
    return raw, info


def cross_source_price_check(
    blotter: pd.DataFrame,
    panel: pd.DataFrame,
    latest_date: pd.Timestamp,
    market: EquityMarket,
    simulated: bool,
    enabled: bool = True,
    max_names: int = 15,
    tolerance: float = 0.02,
    tiingo: Any = None,
    massive: Any = None,
    finnhub: Any = None,
    max_tiingo_requests: int = 10,
    max_lag_days: int = 5,
) -> Dict[str, Any]:
    """
    Compare today's Yahoo close of the largest traded names against Massive / Tiingo / Finnhub (US only).

    One Massive ``grouped_daily`` request prices every US stock on ``latest_date``; names it lacks are
    looked up on Tiingo (at most ``max_tiingo_requests``) and then Finnhub (``/quote``). A relative gap
    above ``tolerance`` on the compared date flags a stale or bad tick, returned in ``flags`` so the
    order is marked ``REVIEW``. Never raises: problems end up in ``skipped_reason`` / ``errors``.
    """
    dq: Dict[str, Any] = {
        "enabled": False,
        "tolerance_pct": round(float(tolerance) * 100.0, 3),
        "checked": 0,
        "compared": [],
        "flags": [],
        "unverified": [],
        "errors": [],
        "skipped_reason": "",
    }
    try:
        if not enabled:
            dq["skipped_reason"] = "disabled (--no-price-check)"
            return dq
        if simulated:
            dq["skipped_reason"] = "simulated data"
            return dq
        if not market.edgar:
            dq["skipped_reason"] = f"Tiingo/Massive/Finnhub cover US listings only ({market.name} not checked)"
            return dq
        keys = _price_api_keys()
        if tiingo is None and keys["tiingo"]:
            tiingo = TiingoClient()
        if massive is None and keys["massive"]:
            massive = MassiveClient()
        if finnhub is None and keys["finnhub"]:
            finnhub = FinnhubClient()
        if not tiingo and not massive and not finnhub:
            dq["skipped_reason"] = f"no {TIINGO_API_KEY_ENV} / {MASSIVE_API_KEY_ENV} / {FINNHUB_API_KEY_ENV} set"
            return dq
        orders = blotter[blotter["action"].astype(str).isin(["BUY", "SELL"])].copy()
        if orders.empty:
            dq["skipped_reason"] = "no orders to check"
            return dq
        orders = orders.reindex(orders["trade_value"].abs().sort_values(ascending=False).index).head(int(max_names))
        names = [str(t) for t in orders.index]
        dq["enabled"] = True
        traded_px = panel["close_unadj"] if "close_unadj" in panel.columns else panel["raw_close"]
        wide = traded_px.loc[traded_px.index.get_level_values(0) <= latest_date].unstack(level=1)
        refs: Dict[str, Tuple[pd.Timestamp, float, str]] = {}
        if massive:
            try:
                grouped = massive.grouped_daily(latest_date)
                for t in names:
                    if t in grouped.index and np.isfinite(float(grouped.loc[t, "close"])) and float(grouped.loc[t, "close"]) > 0:
                        refs[t] = (pd.Timestamp(latest_date), float(grouped.loc[t, "close"]), "massive")
            except Exception as exc:
                dq["errors"].append(f"massive: {type(exc).__name__}: {_without_keys(exc)[:160]}")
        if tiingo:
            spent = 0
            for t in [n for n in names if n not in refs]:
                if spent >= int(max_tiingo_requests):
                    break
                try:
                    before = int(getattr(getattr(tiingo, "http", None), "n_requests", 0) or 0)
                    bars = tiingo.daily(t, start=latest_date - pd.Timedelta(days=14), end=latest_date)
                    if (bars is None or bars.empty or bars.index[-1] < latest_date) and spent + 1 < int(max_tiingo_requests):
                        bars = tiingo.daily(t, start=latest_date - pd.Timedelta(days=14), end=latest_date, refresh=True)
                    spent += max(int(getattr(getattr(tiingo, "http", None), "n_requests", 0) or 0) - before, 0)
                    if (
                        bars is not None
                        and not bars.empty
                        and np.isfinite(float(bars["close"].iloc[-1]))
                        and float(bars["close"].iloc[-1]) > 0.0
                    ):
                        refs[t] = (pd.Timestamp(bars.index[-1]), float(bars["close"].iloc[-1]), "tiingo")
                except Exception as exc:
                    dq["errors"].append(f"tiingo {t}: {type(exc).__name__}: {_without_keys(exc)[:120]}")
        if finnhub:
            for t in [n for n in names if n not in refs]:
                try:
                    q = finnhub.quote(t)
                    q_px = float(q.get("close", np.nan))
                    q_dt = pd.Timestamp(q.get("date")) if pd.notna(q.get("date")) else pd.Timestamp(latest_date)
                    if np.isfinite(q_px) and q_px > 0.0 and q_dt <= latest_date:
                        refs[t] = (q_dt, q_px, "finnhub")
                except Exception as exc:
                    dq["errors"].append(f"finnhub {t}: {type(exc).__name__}: {_without_keys(exc)[:120]}")
        for t in names:
            if t not in refs:
                dq["unverified"].append(t)
                continue
            day, ref_px, src = refs[t]
            if day < latest_date - pd.Timedelta(days=int(max_lag_days)) or t not in wide.columns or day not in wide.index:
                dq["unverified"].append(t)
                continue
            y_px = float(wide.at[day, t])
            if not (np.isfinite(y_px) and y_px > 0.0):
                dq["unverified"].append(t)
                continue
            diff = y_px / ref_px - 1.0
            rec = {
                "ticker": t,
                "date": day.strftime("%Y-%m-%d"),
                "yahoo_close": round(y_px, 4),
                "reference_close": round(ref_px, 4),
                "reference_source": src,
                "diff_pct": round(diff * 100.0, 3),
                "action": str(orders.loc[t, "action"]),
            }
            dq["compared"].append(rec)
            if abs(diff) > float(tolerance):
                dq["flags"].append(rec)
        dq["checked"] = len(dq["compared"])
    except Exception as exc:  # never let a sanity check break the daily run
        dq["errors"].append(f"{type(exc).__name__}: {_without_keys(exc)[:200]}")
        dq["skipped_reason"] = dq["skipped_reason"] or "price check failed (see errors)"
    return dq


def apply_review_flags(blotter: pd.DataFrame, data_quality: Mapping[str, Any]) -> pd.DataFrame:
    """Add ``status`` (``OK`` / ``REVIEW``) and ``review_reason`` columns from cross-source price flags."""
    out = blotter.copy()
    out["status"] = np.where(out["action"].astype(str) == "HOLD", "", "OK")
    out["review_reason"] = ""
    if "frozen" in out.columns:
        kept = out["frozen"].astype(str) != ""
        out.loc[kept, "status"] = "REVIEW"
        out.loc[kept, "review_reason"] = out.loc[kept, "frozen"].astype(str)
        out = out.drop(columns="frozen")
    for rec in data_quality.get("flags", []) or []:
        t = str(rec.get("ticker"))
        if t in out.index:
            out.loc[t, "status"] = "REVIEW"
            out.loc[t, "review_reason"] = (
                f"Yahoo close {rec['yahoo_close']:,.2f} vs {rec['reference_source']} {rec['reference_close']:,.2f} "
                f"({rec['diff_pct']:+.2f}% on {rec['date']}): stale or bad tick?"
            )
    return out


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


def resolve_commission(
    market: EquityMarket,
    commission_bps: Optional[float] = None,
    min_commission: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Commission rate (decimal of the trade value) and minimum commission per order (market currency).

    ``None`` takes the market region's entry in ``BROKER_COMMISSIONS``.
    """
    d_bps, d_min = BROKER_COMMISSIONS.get(str(market.region).lower(), (COMMISSION_RATE * 1e4, 1.00))
    bps = float(d_bps if commission_bps is None else commission_bps)
    min_c = float(d_min if min_commission is None else min_commission)
    if not np.isfinite(bps) or bps < 0.0 or bps > 500.0:
        raise ValueError(f"commission_bps must be finite and in [0, 500], got {commission_bps!r}.")
    if not np.isfinite(min_c) or min_c < 0.0:
        raise ValueError(f"min_commission must be finite and >= 0, got {min_commission!r}.")
    return bps / 1e4, min_c


def apply_commission_rate(panel: pd.DataFrame, commission_rate: float) -> None:
    """Rebuild the panel's proportional one-way costs (in place) for a commission rate other than the default."""
    panel["buy_cost"] = float(commission_rate) + panel["half_spread"] + panel["ftt_rate"]
    panel["sell_cost"] = float(commission_rate) + panel["half_spread"]


COPY_IN_USE = "The index members could not be read from Wikipedia"


def _sectors_of_leavers(universe: PointInTimeUniverse, file: Path, store: bool) -> None:
    """
    Gives the companies that have left the index the sector they had, which the page of today's members no longer says.

    Left as "Unknown" the label tells every past date who was going to leave. The sectors of today's members are kept
    in ``file``, so that a company that leaves from now on is known; :data:`FORMER_MEMBER_SECTORS` has the ones that left before.
    """
    meta = getattr(universe, "metadata", None)
    if not isinstance(meta, pd.DataFrame) or "gics_sector" not in meta.columns:
        return
    known = {**FORMER_MEMBER_SECTORS}
    try:
        known.update(json.loads(file.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass                                            # first run, or a file that was cut off: the table is enough
    given = meta["gics_sector"].where(meta["gics_sector"].notna(), "").astype(str).str.strip()
    known.update(given[given != ""].to_dict())
    meta["gics_sector"] = [value or known.get(str(t)) for t, value in given.items()]
    if store:
        write_text_atomic(file, json.dumps(known, indent=0, sort_keys=True))


def read_index_universe(name: str, fetch: Callable[..., PointInTimeUniverse], folder: Optional[Path] = None) -> PointInTimeUniverse:
    """
    The members of an index through time, from the last pages that could be read when Wikipedia is down or has changed.

    After every good read the pages are stored apart from the download cache, in which a page of a new layout replaces
    the old one. The first entry of the universe's ``notes`` then starts with :data:`COPY_IN_USE` and names the day of
    the copy. Without a copy the error is raised: a list of today's members alone would put later winners into the past.
    """
    client = HttpClient(user_agent="python-factorlab")
    folder = Path(folder if folder is not None else client.cache_dir / "index_members" / name)
    pages: Dict[str, str] = {}

    def file_of(url: str) -> Path:
        return folder / (re.sub(r"[^A-Za-z0-9]+", "_", url.rsplit("/", 1)[-1]) + ".html")

    class Live:
        @staticmethod
        def get_text(url: str, **options: Any) -> str:
            pages[url] = client.get_text(url, **options)
            return pages[url]

    class Stored:
        @staticmethod
        def get_text(url: str, **options: Any) -> str:
            return file_of(url).read_text(encoding="utf-8")

    try:
        universe = fetch(http=Live())
    except DataSourceError as exc:
        kept = sorted(folder.glob("*.html")) if folder.is_dir() else []
        if not kept:
            raise
        day = pd.Timestamp(min(p.stat().st_mtime for p in kept), unit="s").normalize()
        universe = fetch(http=Stored())
        age = (pd.Timestamp.today().normalize() - day).days
        universe.notes.insert(
            0,
            f"{COPY_IN_USE} ({type(exc).__name__}); the copy of {day.date()} is used."
            + (" It is more than a quarter old: check that a stock is still in the index before you buy it." if age > 92 else ""),
        )
        _sectors_of_leavers(universe, folder / "sectors.json", store=False)
        return universe
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for url, text in pages.items():
            write_text_atomic(file_of(url), text)
        _sectors_of_leavers(universe, folder / "sectors.json", store=True)
    except OSError as exc:
        warnings.warn(f"The index members could not be stored for later ({type(exc).__name__}: {exc}).")
    return universe


def resolve_market_and_universe(
    market: Union[str, EquityMarket, None] = "us",
    universe_mode: str = "default",
    tickers: Optional[Sequence[str]] = None,
    start: str = "2021-01-01",
    as_of: Optional[str] = None,
    simulated: bool = False,
) -> Tuple[EquityMarket, PointInTimeUniverse, Tuple[str, ...], str]:
    """Resolve market definition, point-in-time or static universe, and active symbol tuple."""
    if universe_mode not in UNIVERSE_MODES:
        raise ValueError(f"universe_mode must be one of {UNIVERSE_MODES}.")

    mkt = get_market("us_50" if (universe_mode == "us_50" and str(market or "us").lower() == "us") else market)
    end_ts = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.today().normalize()

    if tickers is not None and len(tickers) > 0:
        clean = tuple(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
        univ = PointInTimeUniverse.static(clean, name="custom ticker list")
        return mkt, univ, clean, "custom ticker list"

    if universe_mode in PIT_UNIVERSE_MODES:
        if not mkt.edgar:
            raise ValueError(f"universe_mode='{universe_mode}' is only valid for US equity markets.")
        if simulated:
            clean = US_SECTOR_LEADERS_50.tickers
            univ = PointInTimeUniverse.static(clean, name="simulated S&P 500 stand-in (50 US sector leaders)")
            return US_SECTOR_LEADERS_50, univ, clean, univ.name
        if universe_mode == "us_large":
            pit_univ = read_index_universe("us_large", fetch_us_large_universe)
            label_pit = "S&P 500 and Nasdaq-100 point-in-time membership (Wikipedia change logs)"
        else:
            pit_univ = read_index_universe("sp500", fetch_sp500_universe)
            label_pit = "S&P 500 point-in-time membership (Wikipedia change log)"
        ever = tuple(sym for sym in pit_univ.ever_members(start=start, end=end_ts) if not sym.isdigit())
        return mkt, pit_univ, ever, label_pit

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
    price_source: str = "auto",
    max_tiingo_requests: Optional[int] = 40,
    max_massive_requests: Optional[int] = 10,
    finnhub_mode: str = "auto",
    max_finnhub_requests: Optional[int] = 165,
    price_fetcher: Any = None,
    tiingo_client: Any = None,
    massive_client: Any = None,
    finnhub_client: Any = None,
) -> Dict[str, Any]:
    """
    Download prices, FX, risk-free rate, style funds, and enriched PIT fundamentals.

    Returns a dictionary containing ``panel``, ``market``, ``universe``,
    ``style_benchmarks``, ``benchmark_ret``, ``rf_annual``, ``latest_date``, and
    ``notes``.

    ``price_source`` (``auto`` / ``yahoo`` / ``delisting_aware``): on live US runs with
    ``TIINGO_API_KEY`` or ``MASSIVE_API_KEY`` set, ``auto`` and ``delisting_aware`` fill equities
    that Yahoo lacks or covers thinly (typically delisted ``--universe sp500_pit`` names) from
    Tiingo then Massive (:func:`fill_equities_from_delisting_sources`); ``notes['price_source']``
    records per-ticker sources. When ``FINNHUB_API_KEY`` is set (or ``finnhub_client`` is injected)
    on US runs, ``finnhub_mode`` (``auto`` / ``on``) enriches the panel with causal consensus EPS
    surprises, analyst recommendation consensus/revisions, and SEC Form 4 insider MSPR.
    Offline ``SyntheticYahoo`` runs never touch the network.
    """
    if fundamentals not in ("auto", "edgar", "yfinance"):
        raise ValueError("fundamentals must be 'auto', 'edgar', or 'yfinance'.")
    if finnhub_mode not in FINNHUB_MODE_CHOICES:
        raise ValueError(f"finnhub_mode must be one of {FINNHUB_MODE_CHOICES}, got {finnhub_mode!r}.")
    if max_tiingo_requests is not None and (isinstance(max_tiingo_requests, bool) or int(max_tiingo_requests) < 0):
        raise ValueError(f"max_tiingo_requests must be >= 0, got {max_tiingo_requests!r}.")
    if max_massive_requests is not None and (isinstance(max_massive_requests, bool) or int(max_massive_requests) < 0):
        raise ValueError(f"max_massive_requests must be >= 0, got {max_massive_requests!r}.")
    if max_finnhub_requests is not None and (isinstance(max_finnhub_requests, bool) or int(max_finnhub_requests) < 0):
        raise ValueError(f"max_finnhub_requests must be >= 0, got {max_finnhub_requests!r}.")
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
    wall_today = pd.Timestamp.today().normalize()
    if not simulated:
        # Never the unfinished bar of a session that is still open: its close, volume and signals are not final.
        # The date also names the cached panel, so a panel is used again until the next session has closed, whatever
        # the time zone of the computer.
        today = min(today, last_completed_session("us" if mkt.edgar else "eurozone"))
    end_exclusive = _exclusive_end(None, as_of=today.strftime("%Y-%m-%d"))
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

    price_mode, price_reason = resolve_price_source(price_source, mkt, simulated)
    if (
        price_mode == "yahoo"
        and price_source != "yahoo"
        and mkt.edgar
        and not simulated
        and (tiingo_client is not None or massive_client is not None or price_fetcher is not None)
    ):
        price_mode, price_reason = "delisting_aware", "Yahoo Finance first; injected Tiingo/Massive clients fill gaps"
    if price_source == "delisting_aware" and price_mode != "delisting_aware" and not simulated:
        warnings.warn(f"--price-source delisting_aware requested but unavailable: {price_reason}.", RuntimeWarning, stacklevel=2)

    keys = _price_api_keys()
    use_finnhub = False
    finnhub_reason = ""
    if finnhub_mode == "off":
        finnhub_reason = "disabled (--finnhub off)"
    elif not mkt.edgar:
        finnhub_reason = f"Finnhub free US signals disabled on {mkt.name}"
    elif simulated and finnhub_client is None:
        finnhub_reason = "simulated offline data (no injected FinnhubClient)"
    elif finnhub_client is not None or keys["finnhub"]:
        use_finnhub = True
    else:
        finnhub_reason = f"no {FINNHUB_API_KEY_ENV} set"
        if finnhub_mode == "on" and not simulated:
            warnings.warn(
                f"--finnhub on requested but {FINNHUB_API_KEY_ENV} is not set; skipping Finnhub signals.",
                RuntimeWarning,
                stacklevel=2,
            )

    cache_key: Dict[str, Any] = {
        "market": mkt.key,
        "universe_mode": universe_mode,
        "symbols": list(symbols),
        "start": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end": end_exclusive,
        "fundamentals": fundamentals_source,
        "source": f"simulated(seed={source.seed},rich={source.rich_statements})" if simulated else "yahoo_v3",
        "price_source": price_mode,
        "share_basis": 3,      # raise it when a stored panel would hold other share counts or market values
    }
    if price_mode == "delisting_aware":
        cache_key["delisting_providers"] = {
            "tiingo": bool(tiingo_client is not None or keys["tiingo"]),
            "massive": bool(massive_client is not None or keys["massive"]),
            "max_tiingo": None if max_tiingo_requests is None else int(max_tiingo_requests),
            "max_massive": None if max_massive_requests is None else int(max_massive_requests),
        }
    if use_finnhub:
        cache_key["finnhub"] = {
            "enabled": True,
            "max_requests": None if max_finnhub_requests is None else int(max_finnhub_requests),
        }
    cache_p = Path(cache_dir) / f"daily_alpha_{mkt.key}_{universe_mode}_panel.pkl" if cache_dir else None
    meta_p = Path(cache_dir) / f"daily_alpha_{mkt.key}_{universe_mode}_meta.json" if cache_dir else None
    if cache_p and meta_p and not refresh and cache_p.exists() and meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("request") == cache_key and not meta.get("incomplete", False):
                cached = pd.read_pickle(cache_p)
                panel = cached["panel"]
                panel.attrs["survivorship"] = audit_survivorship(
                    panel, universe=pit_universe, price_col="close", on_bias=on_bias
                )
                cached["market"] = mkt
                cached["universe"] = pit_universe
                cached["notes"]["survivorship"] = panel.attrs["survivorship"]
                cached["notes"]["panel_downloaded"] = str(meta.get("downloaded", ""))
                return cached
        except Exception as exc:  # an unreadable cache is downloaded again
            warnings.warn(f"The cached panel {cache_p} could not be read ({type(exc).__name__}: {exc}); downloading again.", RuntimeWarning, stacklevel=2)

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

    raw, no_data = _retry_missing_downloads(
        raw, all_symbols, dl_start if fx_symbols_needed else warmup_start, live_download_end, source
    )

    # Delisting-aware US fill: Tiingo then Massive for equities Yahoo lacks or covers thinly (PIT windows).
    # Requested through the live download end (not as_of) so post-as_of splits are known and undone below.
    yahoo_has = [
        s for s in symbols if ("Close", s) in raw.columns and raw[("Close", s)].notna().any()
    ]
    price_info: Dict[str, Any] = {
        "requested": price_source,
        "mode": price_mode,
        "reason": price_reason,
        "price_sources": {s: ("simulated" if simulated else ("yahoo" if s in set(yahoo_has) else "missing")) for s in symbols},
        "recovered": [],
        "recovered_delisted": [],
        "not_fetched": [],
        "name_mismatches": {},
        "warnings": [],
    }
    if price_mode == "delisting_aware":
        fill_end = (pd.Timestamp(live_download_end) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        raw, fill_info = fill_equities_from_delisting_sources(
            raw,
            symbols,
            warmup_start,
            fill_end,
            universe=pit_universe,
            max_tiingo_requests=max_tiingo_requests,
            max_massive_tickers=max_massive_requests,
            tiingo=tiingo_client,
            massive=massive_client,
            fetcher=price_fetcher,
        )
        price_info.update(fill_info)
        price_info["mode"] = fill_info.get("mode", price_mode)
        if fill_info.get("error"):
            price_info["reason"] = f"Tiingo/Massive fill failed ({fill_info['error'][:160]}); Yahoo Finance only"
        no_data = [s for s in no_data if s not in set(price_info.get("recovered", []))]
        for s_miss in price_info.get("missing", []) or []:
            if s_miss not in set(no_data):
                no_data.append(str(s_miss))
    price_info["source_counts"] = {
        k: int(v) for k, v in pd.Series(price_info["price_sources"], dtype=object).value_counts().items()
    }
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

    if mkt.benchmark in no_data:
        raise RuntimeError(f"No prices for the benchmark fund {mkt.benchmark}: nothing can be measured against the market today.")
    missing_funds = [s for s in no_data if s in funds]
    if missing_funds:
        warnings.warn(f"No prices for the style funds {missing_funds}; their style comparisons are left out.", RuntimeWarning, stacklevel=2)
        funds = [f for f in funds if f not in missing_funds]
    missing_equities = [s for s in no_data if s in symbols]
    price_info["missing"] = sorted({*map(str, price_info.get("missing", []) or []), *missing_equities})
    if missing_equities and universe_mode not in PIT_UNIVERSE_MODES:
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

    # Closes of days that are no panel day because most exchanges were shut (24 December: Paris open, Frankfurt and
    # Milan closed): too thin to rank stocks on, but the newest prices for those that traded.
    later_closes = close_all.loc[(close_all.index > trading_dates[-1]) & (close_all.index <= today), held].dropna(how="all")

    rf_annual, rf_source = _causal_risk_free_rate(mkt, close_all, adj_close_all, trading_dates, simulated, ecb=ecb)
    rf_daily = (1.0 + rf_annual) ** (1.0 / float(ANN_FACTOR)) - 1.0

    etf_real = adj_close_all[funds].reindex(trading_dates)
    etf_px = etf_real.ffill()
    etf_ret = etf_px.pct_change()
    bench_raw_s = (
        pd.to_numeric(close_all[bench], errors="coerce").reindex(trading_dates).dropna()
        if bench in close_all.columns
        else pd.Series(dtype=float)
    )
    benchmark_price: Optional[float] = (
        float(bench_raw_s.iloc[-1]) if (not bench_raw_s.empty and float(bench_raw_s.iloc[-1]) > 0.0) else None
    )
    style_benchmarks = pd.DataFrame(
        {
            name: etf_ret[long_leg] - (etf_ret[short_leg] if short_leg else rf_daily)
            for name, (long_leg, short_leg) in mkt.style_legs.items()
            if long_leg in etf_ret.columns and (not short_leg or short_leg in etf_ret.columns)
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
            }
        )
        price_rows.append(df_sym)

    panel = pd.concat(price_rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    panel, carried_bars = _carry_last_bars(panel, trading_dates, enabled=mkt.calendar_min_share is None)
    panel = panel.dropna(subset=["open", "high", "low", "close"])

    # Add split_factor and true traded close_unadj for Barra dividend_yield & share restatement
    split_ready = panel[["raw_close", "splits"]].rename(columns={"raw_close": "close"})
    with_sf = add_split_factor(split_ready)
    panel["split_factor"] = with_sf["split_factor"].astype(float)
    panel["close_unadj"] = panel["raw_close"] * panel["split_factor"]
    # Yahoo lists spin-offs among the splits: `share_factor` leaves them out, for share counts (net issuance)
    panel["share_factor"] = add_share_factor(panel[["split_factor", "splits"]])["share_factor"]
    panel["ret"] = panel["close"].groupby(level=1).pct_change()

    # Point-in-time fundamentals: SEC EDGAR (with filing red flags) or enriched multi-statement Yahoo
    accounts_converted: Dict[str, str] = {}
    caps_from_float: List[str] = []
    caps_repaired: List[str] = []
    joined_accounts: List[str] = []
    sic_series: Optional[pd.Series] = None
    if use_edgar:
        client = edgar or EdgarClient()
        all_concepts = list(dict.fromkeys([*DEFAULT_CONCEPTS.keys(), *EXTENDED_CONCEPTS.keys()]))
        fund = client.fundamentals(
            held,
            trading_dates,
            fields=all_concepts,
            period_end_for=("shares_outstanding", "weighted_shares", "net_income", "revenue", "public_float"),
            filed_for=("shares_outstanding", "weighted_shares"),        # which splits a count holds depends on the day it was filed
            universe=pit_universe if universe_mode in PIT_UNIVERSE_MODES else None,
        )
        fund, joined_accounts = _join_predecessor_accounts(
            client,
            fund,
            held,
            trading_dates,
            pit_universe if universe_mode in PIT_UNIVERSE_MODES else None,
            fields=all_concepts,
            period_end_for=("shares_outstanding", "weighted_shares", "net_income", "revenue", "public_float"),
            filed_for=("shares_outstanding", "weighted_shares"),
        )
        if not fund.empty:
            for p_src, p_dst in (
                ("net_income_period_end", "net_income_fiscal_period"),
                ("revenue_period_end", "revenue_fiscal_period"),
            ):
                if p_src in fund.columns:
                    fund[p_dst] = pd.to_datetime(fund[p_src], errors="coerce")
            panel = panel.join(fund, how="left")
            receipts = shares_per_receipt(panel.index)          # filings count ordinary shares, New York quotes receipts
            for c in ("shares_outstanding", "weighted_shares"):
                if c in panel.columns:
                    panel[c] = panel[c] / receipts
            if "shares_outstanding" in panel.columns or "weighted_shares" in panel.columns:
                cap_in = panel.assign(close=panel["raw_close"])
                sh_col = "shares_outstanding" if "shares_outstanding" in cap_in.columns else "weighted_shares"
                fb_col = "weighted_shares" if sh_col == "shares_outstanding" else None
                split_ev_rows = [
                    (day, sym_e, float(ratio))
                    for sym_e in full_splits.columns
                    if sym_e in set(held) and sym_e not in SHARES_PER_RECEIPT      # a new receipt ratio leaves the shares alone
                    for day, ratio in pd.to_numeric(full_splits[sym_e], errors="coerce").dropna().items()
                    if ratio > 0.0 and ratio != 1.0
                ]
                # what each listed ratio did to the share count, with the counts filed around it
                share_events = share_split_events(
                    pd.DataFrame(split_ev_rows, columns=["date", "ticker", "ratio"]),
                    counts=filed_share_counts(cap_in, sh_col, fb_col),
                    warn=True,
                )
                panel["mkt_cap"] = market_cap(
                    cap_in,
                    price_col="close",
                    shares_col=sh_col,
                    fallback_shares_col=fb_col,
                    split_events=share_events,
                )
                panel["share_factor"] = add_share_factor(panel[["split_factor"]], share_events)["share_factor"]
                other_cap = (
                    market_cap(cap_in, price_col="close", shares_col=fb_col, fallback_shares_col=None, split_events=share_events)
                    if fb_col and fb_col in cap_in.columns
                    else None
                )
                filed_cap = panel["mkt_cap"]
                panel["mkt_cap"], repaired = repair_market_caps(
                    panel,
                    panel["raw_close"] * panel["split_factor"] / panel["share_factor"],
                    other_cap=other_cap,
                    split_events=pd.DataFrame(split_ev_rows, columns=["date", "ticker", "ratio"]),
                )
                wrong = filed_cap.notna() & (panel["mkt_cap"] != filed_cap)
                if sh_col in panel.columns:
                    panel.loc[wrong, sh_col] = panel.loc[wrong, sh_col] * (panel["mkt_cap"] / filed_cap)[wrong]
                caps_repaired = sorted(repaired.loc[repaired["last"] == trading_dates[-1], "ticker"].astype(str))
                caps_from_float = _fill_missing_caps(panel, full_close)
            panel = panel.drop(columns=[c for c in panel.columns if c.endswith("_period_end") or c in ("shares_outstanding_filed", "weighted_shares_filed")])
        try:
            sic_series = client.sic_codes(held, universe=pit_universe if universe_mode in PIT_UNIVERSE_MODES else None)
        except Exception:
            sic_series = None
        # Optional SEC 8-K/10-K/10-Q filing red flags & earnings announcement flags
        sec_filings_info: Dict[str, Any] = {"active": False, "n_ciks": 0, "columns": []}
        try:
            cik_s = client.resolve_ciks(held, universe=pit_universe if universe_mode in PIT_UNIVERSE_MODES else None)
            cik_map = {str(k): str(v) for k, v in cik_s.dropna().items() if str(v).strip()}
            sec_filings_info["n_ciks"] = len(cik_map)
            if cik_map:
                sec_flags = sec_filing_panel(client, cik_map, trading_dates)
                if isinstance(sec_flags, pd.DataFrame) and not sec_flags.empty:
                    sec_flags = sec_flags.copy()
                    sec_flags.index = sec_flags.index.set_names(panel.index.names)
                    extra_cols = [c for c in sec_flags.columns if c not in panel.columns and sec_flags[c].notna().any()]
                    if extra_cols:
                        panel = panel.join(sec_flags[extra_cols], how="left")
                        sec_filings_info["active"] = True
                        sec_filings_info["columns"] = extra_cols
        except Exception as exc:
            sec_filings_info["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    else:
        sec_filings_info = {"active": False, "reason": "non-EDGAR fundamentals source"}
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
        # the same reading of the split list as in the market values, which the share counts of the statements helped to settle
        panel["share_factor"] = add_share_factor(panel[["split_factor"]], yahoo_fund.attrs.get("split_events"))["share_factor"]

    # Optional Finnhub PIT consensus EPS surprises, analyst recommendations & Form 4 insider MSPR (US only)
    finnhub_info: Dict[str, Any] = {
        "requested": finnhub_mode,
        "active": False,
        "reason": finnhub_reason,
    }
    if use_finnhub:
        try:
            fh_c = (
                finnhub_client
                if finnhub_client is not None
                else FinnhubClient(cache_dir=Path(cache_dir) / "finnhub" if cache_dir else None)
            )
            earn_ann = panel["earnings_announcement"] if "earnings_announcement" in panel.columns else None
            fh_df, fh_stats = finnhub_pit_panel(
                fh_c,
                held,
                trading_dates,
                earnings_announcements=earn_ann,
                max_requests=max_finnhub_requests,
            )
            fh_cols = [c for c in FINNHUB_PANEL_COLUMNS if c in fh_df.columns and fh_df[c].notna().any()]
            if fh_cols:
                panel = panel.join(fh_df[fh_cols], how="left")
            finnhub_info.update(
                {
                    "active": bool(fh_cols),
                    "reason": (
                        "Finnhub PIT consensus EPS surprises, analyst recommendations & Form 4 insider MSPR"
                        if fh_cols
                        else "Finnhub returned no populated signal columns"
                    ),
                    "columns": fh_cols,
                    **fh_stats,
                }
            )
        except Exception as exc:
            finnhub_info["reason"] = f"Finnhub unavailable ({type(exc).__name__}: {str(exc)[:180]})"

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

    benchmark_ret, benchmark_filled = _fill_benchmark_gaps(etf_real[bench], _universe_return(panel))
    benchmark_ret = benchmark_ret.rename(bench)
    panel["mkt_ret"] = benchmark_ret.reindex(panel.index.get_level_values(0)).to_numpy(dtype=float)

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

    # What the day's list lacks: a member without a price, without a capitalization, or without accounts others have
    latest_rows = panel.xs(latest_date, level=0)
    members_now = (
        sorted(str(t) for t in pit_universe.members(latest_date) if not str(t).isdigit())
        if universe_mode in PIT_UNIVERSE_MODES and not simulated
        else [str(t) for t in symbols]
    )
    member_rows = latest_rows[latest_rows["in_universe"].astype(bool)]
    no_price_now = [t for t in members_now if t not in member_rows.index]
    no_cap = [str(t) for t in member_rows.index[~(pd.to_numeric(member_rows["mkt_cap"], errors="coerce") > 0.0)]] if "mkt_cap" in member_rows else []
    no_accounts: List[str] = []
    if "net_income" in member_rows and float(member_rows["net_income"].notna().mean()) > 0.8:
        no_accounts = [str(t) for t in member_rows.index[member_rows["net_income"].isna()]]
    partial_download = bool(
        not simulated
        and (
            (missing_equities and universe_mode not in PIT_UNIVERSE_MODES)
            or len(no_price_now) > 0.02 * max(len(members_now), 1)
            or missing_funds
            or carried_bars
            or ("mkt_cap" in member_rows and len(no_cap) > 0.2 * max(len(member_rows), 1))
        )
    )

    notes: Dict[str, Any] = {
        "market": mkt.key,
        "market_name": mkt.name,
        "currency": mkt.currency,
        "currency_symbol": mkt.currency_symbol,
        "simulated": simulated,
        "as_of": latest_date.strftime("%Y-%m-%d"),
        "fundamentals_source": fundamentals_source,
        "risk_free_source": rf_source,
        "universe": universe_label,
        "calendar": calendar_notes,
        "accounts_converted": accounts_converted,
        "survivorship": surv_report,
        "price_source": _jsonable(price_info),
        "finnhub": _jsonable(finnhub_info),
        "sec_filings": _jsonable(sec_filings_info),
        "benchmark_price": benchmark_price,
        "benchmark_days_without_price": [d.strftime("%Y-%m-%d") for d in benchmark_filled[-10:]],
        "members_now": members_now,
        "members_from_copy": [n for n in getattr(pit_universe, "notes", []) if str(n).startswith(COPY_IN_USE)],
        "members_without_price": no_price_now,
        "members_without_cap": no_cap,
        "members_without_accounts": no_accounts,
        "caps_from_public_float": caps_from_float,
        "caps_from_earlier_count": caps_repaired,
        "accounts_joined_with_predecessor": joined_accounts,
        "carried_bars": {t: d.strftime("%Y-%m-%d") for t, d in carried_bars.items()},
    }
    result = {
        "panel": panel,
        "market": mkt,
        "universe": pit_universe,
        "style_benchmarks": style_benchmarks,
        "benchmark_ret": benchmark_ret,
        "rf_annual": rf_annual,
        "latest_date": latest_date,
        "later_closes": later_closes,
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
            "later_closes": later_closes,
            "notes": dict(serializable_notes),
        }
        with tempfile.NamedTemporaryFile(dir=str(cache_dir), prefix=".panel_", suffix=".pkl", delete=False) as tmp_panel:
            tmp_name = tmp_panel.name
        pd.to_pickle(to_cache, tmp_name)
        os.replace(tmp_name, cache_p)
        warn_texts = [str(w).lower() for w in (price_info.get("warnings") or [])]
        provider_warn = (
            bool(price_info.get("provider_incomplete"))
            or bool(finnhub_info.get("quota_stopped"))
            or any(
                ("could not be used" in w or "quota" in w or "allowance" in w or "rate limit" in w or "429" in w)
                for w in warn_texts
            )
        )
        meta_p.write_text(
            json.dumps(
                _jsonable(
                    {
                        "request": cache_key,
                        "downloaded": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
                        # Something a later run may get: that run must download again instead of reusing this panel
                        "incomplete": bool(price_info.get("not_fetched")) or bool(price_info.get("error")) or provider_warn
                        or partial_download,
                        "notes": serializable_notes,
                    }
                ),
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
    return result


# ---------------------------------------------------------------------------
# Stage 2: Full Equity Factor Catalogue & Closed-Exchange Holiday Carry
# ---------------------------------------------------------------------------


def compute_full_factor_catalogue(
    panel: pd.DataFrame,
    market: EquityMarket,
) -> Dict[str, Any]:
    """
    Compute all available equity factors from the ``EQUITY_FACTORS`` catalogue
    plus any active Finnhub PIT consensus/insider columns on the panel.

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
    in_u = (
        panel["in_universe"].reindex(raw_factors.index).where(lambda s: s.notna(), False).astype(bool)
        if "in_universe" in panel.columns
        else pd.Series(True, index=raw_factors.index, dtype=bool)
    )
    u_dates_cat = raw_factors.index.get_level_values(0).unique().sort_values()
    last_cat_dt = u_dates_cat[-1] if len(u_dates_cat) else None
    n_last_univ = int(in_u.xs(last_cat_dt, level=0).sum()) if last_cat_dt is not None else 0
    min_cs_breadth = max(3, int(np.ceil(0.50 * float(n_last_univ))))
    for fh_col in FINNHUB_PANEL_COLUMNS:
        if fh_col in panel.columns and fh_col in FINNHUB_FACTOR_META and fh_col not in raw_factors.columns:
            s_fh = pd.to_numeric(panel[fh_col], errors="coerce").reindex(raw_factors.index).where(in_u)
            max_day_breadth = int(s_fh.notna().groupby(level=0).sum().max()) if s_fh.notna().any() else 0
            if int(s_fh.notna().sum()) >= 20 and max_day_breadth >= min_cs_breadth:
                raw_factors[fh_col] = s_fh

    # Drop any factor column that is 100% NaN on the active sample window (e.g. insufficient history).
    non_empty = [c for c in raw_factors.columns if raw_factors[c].notna().sum() >= 20]
    raw_factors = raw_factors[non_empty]

    latest_carried: List[str] = []
    if market.calendar_min_share is not None:
        raw_factors, latest_carried = carry_panel_columns_over_holidays(panel.index, raw_factors, limit=3)

    catalogue = equity_factor_table()
    for fh_col, meta in FINNHUB_FACTOR_META.items():
        if fh_col in raw_factors.columns and fh_col not in catalogue.index:
            catalogue.loc[fh_col] = {
                "theme": meta["theme"],
                "origin": meta["origin"],
                "sign": int(meta["sign"]),
                "speed": meta["speed"],
                "holding_bars": int(meta["holding_bars"]),
                "discrete": False,
                "inputs": fh_col,
                "reference": meta["reference"],
                "description": meta["description"],
            }

    def _f_sign(c: str) -> int:
        return int(EQUITY_FACTORS[c].sign) if c in EQUITY_FACTORS else int(FINNHUB_FACTOR_META[c]["sign"])

    def _f_hold(c: str) -> int:
        return int(EQUITY_FACTORS[c].holding_bars) if c in EQUITY_FACTORS else int(FINNHUB_FACTOR_META[c]["holding_bars"])

    def _f_speed(c: str) -> str:
        return str(EQUITY_FACTORS[c].speed) if c in EQUITY_FACTORS else str(FINNHUB_FACTOR_META[c]["speed"])

    def _f_origin(c: str) -> str:
        return str(EQUITY_FACTORS[c].origin) if c in EQUITY_FACTORS else str(FINNHUB_FACTOR_META[c]["origin"])

    signs = {c: _f_sign(c) for c in raw_factors.columns}
    holding_bars = {c: _f_hold(c) for c in raw_factors.columns}
    by_speed = {
        speed: [c for c in raw_factors.columns if _f_speed(c) == speed]
        for speed in ("fast", "medium", "slow")
    }
    by_origin = {
        origin: [c for c in raw_factors.columns if _f_origin(c) == origin]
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


def benchmark_weights_from_caps(caps: pd.Series) -> pd.Series:
    """
    Index weights of one date from market caps that may be missing: the rule of ``cap_weight_basis``.

    By capitalization when at least half the stocks (and three) have one, a stock without one weighing as the
    median stock; equal weights otherwise. A stock without a share count (Berkshire Hathaway reports no single
    one) is in the index all the same, and an index is never made of the few stocks whose count is known.
    """
    values = pd.to_numeric(caps, errors="coerce").to_numpy(dtype=float)
    if len(values) == 0:
        return pd.Series(dtype=float)
    one_day = pd.MultiIndex.from_product([[pd.Timestamp("2000-01-03")], list(caps.index)], names=["date", "ticker"])
    basis = cap_weight_basis(pd.DataFrame({"mkt_cap": values}, index=one_day), universe_col=None).to_numpy(dtype=float)
    return pd.Series(basis / float(basis.sum()), index=caps.index, dtype=float)


def fit_fundamental_risk_model_and_regimes(
    panel: pd.DataFrame,
    market: EquityMarket,
    benchmark_ret: pd.Series,
    latest_date: pd.Timestamp,
    market_vol: str = "default",
) -> Dict[str, Any]:
    """
    Fit Barra-style ``FactorRiskModel`` (with Eigenfactor, USE4 structural specific risk & volatility regime)
    and online regime detectors.
    """
    if market_vol not in ("default", "garch", "gjr", "none"):
        raise ValueError(f"market_vol must be 'default', 'garch', 'gjr', or 'none', got {market_vol!r}.")
    is_multi_exchange = market.calendar_min_share is not None
    lookback = 5 if is_multi_exchange else 1

    # Regression weights: capitalizations once at least half the stocks have one (a stock without one then weighs
    # as the median stock, instead of leaving the regressions), and equal weights on the days before that. Free
    # share counts arrive one company at a time, so "the capitalization where it is known" would estimate the
    # factor returns of those weeks from the few stocks that have reported (``cap_weight_basis``).
    sized = panel
    weight_col: Optional[str] = None
    if "mkt_cap" in panel.columns and panel["mkt_cap"].notna().any():
        basis, cap_days = cap_weight_basis(panel, return_coverage=True)
        if float(cap_days.iloc[-252:].mean()) >= 0.5:
            sized = panel.assign(reg_weight=basis)
            weight_col = "reg_weight"
        # else: capitalizations for fewer than half of the stocks, so every stock counts the same

    # The factors this universe can carry (``factorlab.risk.size_factor_structure``). Every factor return is
    # estimated from one day's cross-section, so the stocks set the number of factors: one free parameter per
    # three stocks. The market comes first, then the industries and the countries that have five stocks (thin
    # ones are pooled point in time, and a single remaining label is no factor because it would repeat the
    # market), then the styles that are known for most stocks and whose exposures last a month (which leaves
    # the 21-day reversal out), in the library's order of priority. Twenty stocks get the market and five
    # styles; with thirteen parameters a day's regression would have seven degrees of freedom left and its
    # factor returns would be the specific returns of a few stocks (README, section 5.7).
    styles = style_characteristics(panel, universe_col="in_universe")
    structure = size_factor_structure(
        sized,
        styles,
        industry_col="industry" if "industry" in sized.columns else None,
        country_col="country" if (is_multi_exchange and "country" in sized.columns) else None,
        return_col="ret",
        weight_col=weight_col,
        universe_col="in_universe",
        lookback_bars=lookback,
    )
    if weight_col is not None and not structure.weights_known:
        weight_col = None
    risk_panel, chosen = structure.apply(sized, styles)

    rm_extra: Dict[str, Any] = {}
    if market_vol in ("garch", "gjr"):
        rm_extra["market_vol"] = market_vol
    elif market_vol == "none":
        rm_extra["market_vol"] = None

    min_hist = min(126, max(40, int(panel.index.get_level_values(0).nunique() // 4)))
    risk_model_kwargs: Dict[str, Any] = dict(
        style_factors=chosen["style_factors"],
        industry_col=chosen["industry_col"],
        country_col=chosen["country_col"],
        return_col="ret",
        weight_col=weight_col,
        universe_col="in_universe",
        regime_half_life=21.0,
        min_assets=chosen["min_assets"],
        min_history=min_hist,
        eigen_adjust=True,
        eigen_simulations=64,
        max_stale_bars=3 if is_multi_exchange else 0,
        ann_factor=ANN_FACTOR,
        **rm_extra,
    )
    risk_model = FactorRiskModel(**risk_model_kwargs).fit(risk_panel)

    cov_latest = risk_model.covariance(latest_date, on_missing="drop")
    spec_var_latest = risk_model.specific_variance(latest_date, on_missing="drop")
    spec_vol_daily = np.sqrt(spec_var_latest.clip(lower=1e-10))
    spec_vol_ann = spec_vol_daily * np.sqrt(float(ANN_FACTOR))
    exposures_latest = risk_model.exposures(latest_date, on_missing="drop")

    # Online Statistical Jump Model (full-cycle 5-year causal window per Shu, Yu & Mulvey 2024) + Mahalanobis Turbulence
    mkt_s = benchmark_ret.loc[benchmark_ret.index <= latest_date].dropna()
    sjm_min = min(90, max(35, len(mkt_s) // 3))
    sjm = StatisticalJumpModel(n_states=2, jump_penalty=20.0, random_state=42).predict_online(
        mkt_s, window_size=min(1260, max(60, len(mkt_s))), min_obs=sjm_min, refit_step=21
    )
    sjm_clean = sjm.dropna()
    bull_prob = float(sjm_clean["bull_prob"].iloc[-1]) if not sjm_clean.empty else 0.75
    stress_prob = float(np.clip(1.0 - bull_prob, 0.0, 1.0))

    # Kritzman & Li (2010) rolling Mahalanobis turbulence on point-in-time in-universe industry/sector
    # return portfolios (K <= 12 << W = 126; never forward-fills daily returns across closed-exchange holidays).
    in_u_turb = (
        panel["in_universe"].where(lambda s: s.notna(), False).astype(bool)
        if "in_universe" in panel.columns
        else pd.Series(True, index=panel.index, dtype=bool)
    )
    sub_turb = panel.loc[in_u_turb & (panel.index.get_level_values(0) <= latest_date)]
    grp_turb = "industry" if ("industry" in sub_turb.columns and int(sub_turb["industry"].nunique(dropna=True)) >= 2) else "sector"
    if grp_turb in sub_turb.columns and int(sub_turb[grp_turb].nunique(dropna=True)) >= 2:
        turb_in = (
            sub_turb.groupby([pd.Grouper(level=0), grp_turb])["ret"]
            .mean()
            .unstack(grp_turb)
            .dropna(how="all")
        )
    else:
        turb_in = sub_turb["ret"].unstack("ticker").dropna(how="all")
    turb_win = min(126, max(42, len(turb_in) // 3))
    turb_raw = RiskMetrics.turbulence_index(
        turb_in, component="turbulence", window_type="rolling", window_size=turb_win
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
        "risk_model_kwargs": risk_model_kwargs,
        "risk_panel": risk_panel,
        "risk_structure": structure,
        "style_columns": list(structure.style_factors),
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
        "market_vol": market_vol,
    }


RELEASE_COL = "earnings_announcement"     # 1 on the first session on which a company's results could be traded
RELEASE_MIN_DAYS = 40                     # with fewer release days in the panel no multiple is worth printing
RELEASE_LOOK_AHEAD_DAYS = 45              # calendar days ahead for which the report names the next results
RELEASE_WARNING_DAYS = 10                 # and from which a release is a warning
RELEASE_MIN_MULTIPLE = 2.0                # variance of a release day over an ordinary day's; below it the dates mark nothing


def release_day_risk(panel: pd.DataFrame, risk_bundle: Mapping[str, Any], latest_date: pd.Timestamp) -> Optional[Dict[str, Any]]:
    """
    How far a share moves on the day of its results: a second fit of the Stage 3 risk model that knows the calendar.

    The model of Stage 3 takes every day alike, so its specific risk is an average over ordinary days and the four
    release days of a year; on a release day a share moves three to five times its ordinary amount (Beaver 1968;
    Patton & Verardo 2012). ``FactorRiskModel(event_col=...)`` keeps the release days out of a share's ordinary
    variance and learns a multiple for them, common to all shares and scaled by each share's own record.

    Returns ``None`` when the panel has too few release days, and otherwise

    * ``table``: per share the specific volatility of an ordinary day and of a release day (both daily, as
      fractions), the multiple of variance between them, the number of its releases and the last one. The table is
      empty when the release days of the panel move less than ``RELEASE_MIN_MULTIPLE`` times the variance of an
      ordinary day: then the dates mark nothing (simulated data, or a calendar that is wrong);
    * ``multiples``: the common multiple of variance by place in the release window (0 the release day, 1 the day
      after, -1 the day before);
    * ``check``: over the index members' release days so far, the root mean square of the specific return over
      the forecast made the day before, for the Stage 3 model (``plain``) and for this one (``calendar``); 1 is right.

    The result is for the report. No forecast, weight or order reads it: the forecasts of Stage 5 are sized with a
    share's specific volatility, and a model that quadruples it on the eve of a release would quadruple the forecast.
    """
    kwargs = risk_bundle.get("risk_model_kwargs")
    if kwargs is None or RELEASE_COL not in panel.columns:
        return None
    flagged = pd.to_numeric(panel[RELEASE_COL], errors="coerce").fillna(0.0) > 0.0
    days = panel.index.get_level_values(0)
    # The first session of the panel also carries the releases from before it, which are no release days
    flagged = flagged[flagged.to_numpy(dtype=bool) & (days <= latest_date) & (days > days.min())]
    if int(len(flagged)) < RELEASE_MIN_DAYS:
        return None
    releases = pd.Series(
        pd.DatetimeIndex(flagged.index.get_level_values(0)).to_numpy(), index=flagged.index.get_level_values(1).to_numpy()
    )
    risk_panel: pd.DataFrame = risk_bundle["risk_panel"]
    with_calendar = risk_panel.assign(bars_to_release=bars_to_next_event(risk_panel.index, releases))
    model = FactorRiskModel(**{**kwargs, "event_col": "bars_to_release"}).fit(with_calendar)

    place = model.event_offsets().loc[:latest_date]
    inside = model.event_multipliers().loc[:latest_date]
    variance = model.specific_variances().loc[:latest_date]
    common_path = model.event_multiplier_.loc[:latest_date]
    common = common_path.iloc[-1]
    release_multiple = float(common.loc[0])
    # A share's own multiple: today's common one, times what its own record had added to or taken from the common
    # one in the forecast made on the eve of its last release (1 for a share without a release so far)
    eve = place.shift(-1) == 0.0
    own_share = inside.where(eve).div(common_path[0].reindex(inside.index), axis=0).ffill().iloc[-1]
    own = (release_multiple * own_share.where(np.isfinite(own_share) & (own_share > 0.0), 1.0)).clip(lower=1.0)
    ordinary = np.sqrt(variance.iloc[-1] / inside.iloc[-1])
    per_share = releases.groupby(level=0)
    table = pd.DataFrame(
        {
            "ordinary_day_vol": ordinary,
            "release_day_vol": ordinary * np.sqrt(own),
            "release_multiple": own,
            "releases": per_share.size().reindex(ordinary.index).fillna(0).astype(int),
            "last_release": per_share.max().reindex(ordinary.index),
        }
    ).dropna(subset=["ordinary_day_vol"])

    plain = risk_bundle["risk_model"].standardized_specific_returns().reindex_like(place)
    calendar = model.standardized_specific_returns().reindex_like(place)
    members = (
        panel["in_universe"].where(lambda x: x.notna(), False).astype(bool).unstack(level=1).reindex_like(place).fillna(False).astype(bool)
        if "in_universe" in panel.columns
        else pd.DataFrame(True, index=place.index, columns=place.columns)
    )
    scored = (place == 0.0) & members & plain.notna() & calendar.notna()
    n_scored = int(scored.to_numpy().sum())
    check = {
        "release_days": n_scored,
        "plain": float(np.sqrt(np.nanmean(plain.where(scored).to_numpy() ** 2))) if n_scored else None,
        "calendar": float(np.sqrt(np.nanmean(calendar.where(scored).to_numpy() ** 2))) if n_scored else None,
    }
    found = bool(np.isfinite(release_multiple) and release_multiple >= RELEASE_MIN_MULTIPLE)
    return {
        "table": table if found else table.iloc[0:0],
        "found": found,
        "multiples": {int(k): float(v) for k, v in common.items() if np.isfinite(v)},
        "check": check,
        "release_days": int(len(releases)),
        "shares_with_dates": int(per_share.ngroups),
        "shares": int(panel.index.get_level_values(1).nunique()),
    }


def _share_of_whole(x: float) -> str:
    return f"{x * 100:.1f}%" if x >= 0.001 else f"{x * 100:.2f}%"


def describe_release(
    ticker: str, when: pd.Timestamp, release_risk: Optional[Mapping[str, Any]], weight: Optional[float] = None,
    account_value: Optional[float] = None, currency: str = "", whole: str = "account",
) -> str:
    """One sentence on a coming release: the date, the size of the move to expect and what it is of the account."""
    text = f"{ticker} reports earnings on {pd.Timestamp(when).date()}"
    table = release_risk.get("table") if release_risk else None
    if table is None or ticker not in table.index:
        return text + ": expect a much larger move than usual on that day."
    usual, release = float(table.at[ticker, "ordinary_day_vol"]), float(table.at[ticker, "release_day_vol"])
    if not (np.isfinite(usual) and np.isfinite(release)):
        return text + ": expect a much larger move than usual on that day."
    if int(table.at[ticker, "releases"]) if "releases" in table.columns else 1:
        text += f": on such a day the share has moved about {release * 100:.1f}% up or down apart from its market and sector"
    else:   # no past release of this share in the data: the multiple of the other shares on its own ordinary day
        text += (
            ": none of its past results are in the data, and at the multiple of the other shares such a day is a move of "
            f"about {release * 100:.1f}% up or down apart from its market and sector"
        )
    text += f", against {usual * 100:.1f}% on an ordinary day"
    if weight is not None and np.isfinite(weight) and weight > 0.0:
        text += f". At {weight * 100:.0f}% of the {whole} that is {_share_of_whole(weight * release)} of it"
        if account_value is not None and np.isfinite(account_value) and account_value > 0.0:
            text += f", about {weight * release * account_value:,.0f} {currency}".rstrip()
    return text + "."


def weights_after_orders(blotter: pd.DataFrame) -> pd.Series:
    """Weights of the positions the portfolio holds once the orders of the blotter are filled, as fractions."""
    column = "executed_weight_pct" if "executed_weight_pct" in blotter.columns else "target_weight_pct"
    held = pd.to_numeric(blotter[column], errors="coerce") / 100.0
    return held[np.isfinite(held) & (held > 0.0)]


def release_check_sentence(release_risk: Optional[Mapping[str, Any]], shares_of: str = "") -> Optional[str]:
    """What the calendar fit found, in one sentence for the report; ``None`` when there is nothing to say."""
    check = dict((release_risk or {}).get("check") or {})
    multiple = dict((release_risk or {}).get("multiples") or {}).get(0)
    if not check.get("release_days") or check.get("plain") is None or multiple is None:
        return None
    if not release_risk.get("found", True):
        return (
            f"Days of results{shares_of}: the {int(check['release_days']):,d} release days in the data move no more than "
            f"ordinary days ({np.sqrt(float(multiple)):.1f} times), so nothing is said per share. Either the data are "
            "simulated or the dates are wrong."
        )
    return (
        f"Days of results{shares_of}: on the day of its results a share moves about {np.sqrt(float(multiple)):.1f} times its "
        f"ordinary amount. Over {int(check['release_days']):,d} such days the move was {float(check['plain']):.1f} times what the "
        f"risk model of this page expects of any day, and {float(check['calendar']):.2f} times what the same model expects "
        f"once it knows the calendar ({int(release_risk['shares_with_dates'])} of {int(release_risk['shares'])} shares have "
        "dates). The risk figures of this page are averages over all days."
    )


def release_lines(
    ahead: Mapping[str, Any], release_risk: Optional[Mapping[str, Any]], latest: pd.Timestamp, weights: Mapping[str, float],
    account_value: Optional[float], currency: str, whole: str = "account",
) -> Tuple[List[str], Optional[str]]:
    """The releases ahead: a sentence for each within ``RELEASE_WARNING_DAYS`` days, and one line for the later ones."""
    soon: List[str] = []
    later: List[str] = []
    table = release_risk.get("table") if release_risk else None
    for ticker, when in sorted(ahead.items(), key=lambda item: (pd.Timestamp(item[1]), item[0])):
        when = pd.Timestamp(when)
        if when <= pd.Timestamp(latest) + pd.Timedelta(days=RELEASE_WARNING_DAYS):
            soon.append(describe_release(ticker, when, release_risk, weights.get(ticker), account_value, currency, whole))
        elif table is not None and ticker in table.index and np.isfinite(float(table.at[ticker, "release_day_vol"])):
            own_record = bool(int(table.at[ticker, "releases"])) if "releases" in table.columns else True
            later.append(
                f"{ticker} on {when.date()} ({float(table.at[ticker, 'release_day_vol']) * 100:.1f}% "
                f"against {float(table.at[ticker, 'ordinary_day_vol']) * 100:.1f}%"
                + ("" if own_record else ", from the other shares' results: none of its own are in the data")
                + ")"
            )
        else:
            later.append(f"{ticker} on {when.date()}")
    if not later:
        return soon, None
    has_sizes = any("against" in item for item in later)
    return soon, (
        f"Results further ahead, within {RELEASE_LOOK_AHEAD_DAYS} days"
        + (", with the share's move on such a day against an ordinary day" if has_sizes else "")
        + ": " + "; ".join(later) + "."
    )


# ---------------------------------------------------------------------------
# Stage 4: Walk-Forward Multi-Horizon Alpha Combination (5d, 21d, 63d)
# ---------------------------------------------------------------------------


def _weighted_cs_blend(
    components: Sequence[Tuple[pd.Series, Union[float, pd.Series]]],
    index: pd.MultiIndex,
    universe: Optional[pd.Series],
    name: str,
) -> pd.Series:
    """
    Blend cross-sectionally standardized signals.

    A component that a stock lacks on a day on which others have it counts as zero, the average stock. Dividing by the
    weight of what the stock does have would make a stock listed for some weeks, with one weak signal and no model
    forecast yet, the most extreme of all.
    """
    num = pd.Series(0.0, index=index, dtype=float)
    den = pd.Series(0.0, index=index, dtype=float)
    for ser, w in components:
        if ser is None:
            continue
        if isinstance(w, pd.Series):
            w_arr: Union[float, np.ndarray] = w.reindex(index).fillna(0.0).to_numpy(dtype=float)
            if not np.any(w_arr != 0.0):
                continue
        else:
            if float(w) == 0.0:
                continue
            w_arr = float(w)
        z = _cs_zscore_series(ser.reindex(index), universe=universe)
        ok = z.notna().to_numpy(dtype=bool)
        num = num + np.where(ok, w_arr * z.fillna(0.0).to_numpy(dtype=float), 0.0)
        den = den + np.where(ok, np.abs(w_arr), 0.0)
    blended = (num / den.groupby(level=0).transform("max").where(den > 0.0)).rename(name)
    return _cs_zscore_series(blended, universe=universe).rename(name)


THEME_GROUPS: Dict[str, Tuple[str, ...]] = {
    "momentum": ("momentum",),
    "value": ("value",),
    "profitability": ("profitability",),
    "quality": ("quality", "accruals", "intangibles"),
    "investment": ("investment", "issuance"),
    "risk": ("risk", "size"),
    "volume": ("volume",),
    "reversal": ("reversal",),
    "events_peers": ("peers", "earnings", "seasonality", "filings"),
    "ownership": ("ownership",),  # insiders (Form 4) and fund managers (Form 13F): a sleeve only when the panel has their columns
    "shorting": ("shorting",),  # FINRA short-selling factors: a sleeve only when the panel has their columns
}


def compute_causal_jkp_theme_sleeve(
    sleeve_dict: Mapping[str, pd.Series],
    full_idx: pd.MultiIndex,
    in_univ: pd.Series,
    market: EquityMarket,
    enabled: bool = False,
    simulated: bool = False,
    jkp_client: Any = None,
    cache_dir: Optional[str] = None,
    publication_lag_bdays: int = 70,
    max_momentum_stale_months: int = 6,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Strictly causal date-by-date Jensen-Kelly-Pedersen (2023) empirical-Bayes theme prior sleeve.

    On each trading date ``t``, only JKP monthly theme returns whose conservative publication date
    (``month_end + publication_lag_bdays``) satisfies ``avail <= t`` are visible. Long-run shrunk
    theme Sharpe ratios (:func:`jkp_long_run_premia`) tilt theme weights structurally, while
    12-month time-series factor momentum (:func:`jkp_factor_momentum_prior`) adds at most a ``±20%``
    tilt and automatically switches off whenever the latest published JKP month is more than
    ``max_momentum_stale_months`` behind ``t``. Never raises: any network/data error degrades
    gracefully to ``active=False``.
    """
    empty = pd.Series(np.nan, index=full_idx, name="jkp_prior_21d", dtype=float)
    location = "usa" if market.edgar else "developed"
    info: Dict[str, Any] = {
        "enabled": bool(enabled),
        "active": False,
        "location": location,
        "publication_lag_bdays": int(publication_lag_bdays),
        "reason": "",
        "latest_theme_weights": {},
    }
    if not enabled:
        info["reason"] = "disabled (pass --jkp-prior to enable)"
        return empty, info
    if simulated and jkp_client is None:
        info["reason"] = "simulated offline data (no injected JkpClient)"
        return empty, info
    if len(sleeve_dict) < 2:
        info["reason"] = "fewer than 2 active theme sleeves"
        return empty, info

    try:
        u_dates = full_idx.get_level_values(0).unique().sort_values()
        if len(u_dates) == 0:
            info["reason"] = "empty trading calendar"
            return empty, info
        client = (
            jkp_client
            if jkp_client is not None
            else JkpClient(cache_dir=Path(cache_dir) / "jkp" if cache_dir else None)
        )
        themes = client.theme_returns(
            location,
            as_of=u_dates[-1],
            publication_lag_bdays=int(publication_lag_bdays),
        )
        if themes is None or themes.empty:
            info["reason"] = f"no published JKP theme returns before {u_dates[-1].strftime('%Y-%m-%d')}"
            return empty, info
        themes = themes.sort_index()
        avail_ts = jkp_available_from(themes.index, "monthly", publication_lag_bdays=int(publication_lag_bdays))

        group_names = [g for g in THEME_GROUPS if f"sleeve_{g}" in sleeve_dict]
        if len(group_names) < 2:
            info["reason"] = "fewer than 2 matched theme sleeves"
            return empty, info

        # Map each trading date t -> (n_pub, mom_fresh) using only months with avail_ts <= t
        n_pubs = avail_ts.searchsorted(u_dates, side="right")
        weight_cache: Dict[Tuple[int, bool], np.ndarray] = {}
        w_by_date = np.full((len(u_dates), len(group_names)), np.nan, dtype=float)
        latest_meta: Dict[str, Any] = {}

        for d_idx, (dt, n_p_raw) in enumerate(zip(u_dates, n_pubs)):
            n_p = int(n_p_raw)
            if n_p < 36:
                continue
            last_m = pd.Timestamp(themes.index[n_p - 1])
            months_stale = (int(dt.year) - int(last_m.year)) * 12 + (int(dt.month) - int(last_m.month))
            mom_fresh = bool(months_stale <= int(max_momentum_stale_months))
            key = (n_p, mom_fresh)
            if key not in weight_cache:
                sub = themes.iloc[:n_p]
                # All rows in `sub` are already published on dt; pass lag=0 on the pre-truncated slice
                lr_df = jkp_long_run_premia(sub, as_of=last_m + pd.Timedelta(days=10), min_months=36, publication_lag_bdays=0)
                lr_sr = lr_df["shrunk_sharpe"].clip(lower=0.0).fillna(0.0)
                lr_mean = float(lr_sr[lr_sr > 0.0].mean()) if (lr_sr > 0.0).any() else 0.0
                lr_norm = (lr_sr / lr_mean) if lr_mean > 1e-9 else pd.Series(1.0, index=lr_sr.index)
                if mom_fresh:
                    mom_s = (
                        jkp_factor_momentum_prior(
                            sub,
                            as_of=last_m + pd.Timedelta(days=10),
                            lookback_months=12,
                            min_months=6,
                            method="vol_scaled",
                            publication_lag_bdays=0,
                        )
                        .clip(-1.0, 1.0)
                        .fillna(0.0)
                    )
                else:
                    mom_s = pd.Series(0.0, index=sub.columns, dtype=float)

                w_vec = np.ones(len(group_names), dtype=float)
                for g_i, g_name in enumerate(group_names):
                    j_list = [
                        FACTORLAB_THEME_TO_JKP[th]
                        for th in THEME_GROUPS[g_name]
                        if FACTORLAB_THEME_TO_JKP.get(th) in lr_norm.index
                    ]
                    if j_list:
                        vals = [
                            (0.65 + 0.35 * float(lr_norm.get(j, 1.0))) * (1.0 + 0.20 * float(mom_s.get(j, 0.0)))
                            for j in j_list
                        ]
                        w_vec[g_i] = float(np.clip(np.mean(vals), 0.40, 1.80))
                w_vec = w_vec / float(np.mean(w_vec))
                weight_cache[key] = w_vec
            w_by_date[d_idx] = weight_cache[key]
            if d_idx == len(u_dates) - 1:
                latest_meta = {
                    "window_end": last_m.strftime("%Y-%m-%d"),
                    "months_stale": int(months_stale),
                    "momentum_active": mom_fresh,
                    "n_published_months": n_p,
                    "file_date": str(themes.attrs.get("file_date", "")),
                }

        # Vectorized daily cross-sectional theme blend across (T, N_tickers, G)
        u_tickers = full_idx.get_level_values(1).unique().sort_values()
        num_mat = np.zeros((len(u_dates), len(u_tickers)), dtype=float)
        den_mat = np.zeros((len(u_dates), len(u_tickers)), dtype=float)
        for g_i, g_name in enumerate(group_names):
            z_g = _cs_zscore_series(sleeve_dict[f"sleeve_{g_name}"], universe=in_univ)
            z_wide = z_g.unstack(level=1).reindex(index=u_dates, columns=u_tickers).to_numpy(dtype=float)
            w_col = w_by_date[:, [g_i]]
            ok_g = np.isfinite(z_wide) & np.isfinite(w_col)
            num_mat += np.where(ok_g, np.where(ok_g, w_col, 0.0) * np.where(ok_g, z_wide, 0.0), 0.0)
            den_mat += np.where(ok_g, np.abs(np.where(ok_g, w_col, 0.0)), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            raw_mat = np.where(den_mat > 0.0, num_mat / np.where(den_mat > 0.0, den_mat, 1.0), np.nan)
        raw_ser = (
            pd.DataFrame(raw_mat, index=u_dates, columns=u_tickers)
            .stack(future_stack=True)
            .reindex(full_idx)
            .rename("jkp_prior_21d")
        )
        out_ser = _cs_zscore_series(raw_ser, universe=in_univ).where(in_univ).rename("jkp_prior_21d")
        if int(out_ser.notna().sum()) == 0:
            info["reason"] = "insufficient published JKP history (<36 months)"
            return empty, info

        last_valid_rows = np.flatnonzero(np.all(np.isfinite(w_by_date), axis=1))
        last_w_idx = int(last_valid_rows[-1]) if len(last_valid_rows) else len(u_dates) - 1
        info.update(
            {
                "active": True,
                "reason": f"JKP {location} empirical-Bayes theme prior (CC BY-NC 4.0)",
                "latest_theme_weights": {
                    g_name: round(float(w_by_date[last_w_idx, g_i]), 4)
                    for g_i, g_name in enumerate(group_names)
                    if np.isfinite(w_by_date[last_w_idx, g_i])
                },
                **latest_meta,
            }
        )
        return out_ser, info
    except Exception as exc:
        info["reason"] = f"JKP unavailable ({type(exc).__name__}: {str(exc)[:180]})"
        return empty, info


def compute_causal_openap_theme_sleeve(
    sleeve_dict: Mapping[str, pd.Series],
    full_idx: pd.MultiIndex,
    in_univ: pd.Series,
    market: EquityMarket,
    enabled: bool = False,
    simulated: bool = False,
    openap_client: Any = None,
    cache_dir: Optional[str] = None,
    publication_lag_bdays: int = 70,
    max_momentum_stale_months: int = 6,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Strictly causal date-by-date Chen-Zimmermann (2022/2026) Open Source Asset Pricing US theme prior sleeve.

    On each trading date ``t``, only OpenAP monthly theme returns (across 212 replicated US predictors on
    Hugging Face ``OpenSourceAP/CrossSection``) whose conservative availability date
    (``MonthEnd + publication_lag_bdays``) satisfies ``avail <= t`` are visible. Long-run shrunk theme
    Sharpe ratios (:func:`openap_long_run_premia`) tilt theme weights structurally, while 12-month
    volatility-scaled factor momentum (:func:`openap_factor_momentum_prior`) adds at most a ``±20%`` tilt
    when fresh (``<= max_momentum_stale_months``). Never raises: degrades gracefully to ``active=False``.
    """
    empty = pd.Series(np.nan, index=full_idx, name="openap_prior_21d", dtype=float)
    info: Dict[str, Any] = {
        "enabled": bool(enabled),
        "active": False,
        "publication_lag_bdays": int(publication_lag_bdays),
        "reason": "",
        "latest_theme_weights": {},
    }
    if not enabled:
        info["reason"] = "disabled (pass --openap-prior to enable)"
        return empty, info
    if not market.edgar:
        info["reason"] = f"OpenAP covers US CRSP predictors ({market.name}; use --jkp-prior for international themes)"
        return empty, info
    if simulated and openap_client is None:
        info["reason"] = "simulated offline data (no injected OpenAssetPricingClient)"
        return empty, info
    if len(sleeve_dict) < 2:
        info["reason"] = "fewer than 2 active theme sleeves"
        return empty, info

    try:
        u_dates = full_idx.get_level_values(0).unique().sort_values()
        if len(u_dates) == 0:
            info["reason"] = "empty trading calendar"
            return empty, info
        client = (
            openap_client
            if openap_client is not None
            else OpenAssetPricingClient(cache_dir=Path(cache_dir) / "openap" if cache_dir else None)
        )
        themes = client.theme_returns(
            as_of=u_dates[-1],
            publication_lag_bdays=int(publication_lag_bdays),
        )
        if themes is None or themes.empty:
            info["reason"] = f"no published OpenAP theme returns before {u_dates[-1].strftime('%Y-%m-%d')}"
            return empty, info
        themes = themes.sort_index()
        avail_ts = openap_available_from(themes.index, publication_lag_bdays=int(publication_lag_bdays))

        group_names = [g for g in THEME_GROUPS if f"sleeve_{g}" in sleeve_dict]
        if len(group_names) < 2:
            info["reason"] = "fewer than 2 matched theme sleeves"
            return empty, info

        n_pubs = avail_ts.searchsorted(u_dates, side="right")
        weight_cache: Dict[Tuple[int, bool], np.ndarray] = {}
        w_by_date = np.full((len(u_dates), len(group_names)), np.nan, dtype=float)
        latest_meta: Dict[str, Any] = {}

        for d_idx, (dt, n_p_raw) in enumerate(zip(u_dates, n_pubs)):
            n_p = int(n_p_raw)
            if n_p < 36:
                continue
            last_m = pd.Timestamp(themes.index[n_p - 1])
            months_stale = (int(dt.year) - int(last_m.year)) * 12 + (int(dt.month) - int(last_m.month))
            mom_fresh = bool(months_stale <= int(max_momentum_stale_months))
            key = (n_p, mom_fresh)
            if key not in weight_cache:
                sub = themes.iloc[:n_p]
                lr_df = openap_long_run_premia(
                    sub, as_of=last_m + pd.Timedelta(days=10), min_months=36, publication_lag_bdays=0
                )
                lr_sr = lr_df["shrunk_sharpe"].dropna().clip(lower=0.0)
                lr_mean = float(lr_sr[lr_sr > 0.0].mean()) if (lr_sr > 0.0).any() else 0.0
                lr_norm = (lr_sr / lr_mean) if lr_mean > 1e-9 else pd.Series(1.0, index=lr_sr.index)
                if mom_fresh:
                    mom_s = (
                        openap_factor_momentum_prior(
                            sub,
                            as_of=last_m + pd.Timedelta(days=10),
                            lookback_months=12,
                            min_months=6,
                            publication_lag_bdays=0,
                            max_stale_months=None,
                        )
                        .clip(-1.0, 1.0)
                        .fillna(0.0)
                    )
                else:
                    mom_s = pd.Series(0.0, index=sub.columns, dtype=float)

                w_vec = np.ones(len(group_names), dtype=float)
                for g_i, g_name in enumerate(group_names):
                    o_list = [th for th in THEME_GROUPS[g_name] if th in lr_norm.index]
                    if o_list:
                        vals = [
                            (0.65 + 0.35 * float(lr_norm.get(th, 1.0))) * (1.0 + 0.20 * float(mom_s.get(th, 0.0)))
                            for th in o_list
                        ]
                        w_vec[g_i] = float(np.clip(np.mean(vals), 0.40, 1.80))
                w_vec = w_vec / float(np.mean(w_vec))
                weight_cache[key] = w_vec
            w_by_date[d_idx] = weight_cache[key]
            if d_idx == len(u_dates) - 1:
                latest_meta = {
                    "window_end": last_m.strftime("%Y-%m-%d"),
                    "months_stale": int(months_stale),
                    "momentum_active": mom_fresh,
                    "n_published_months": n_p,
                }

        u_tickers = full_idx.get_level_values(1).unique().sort_values()
        num_mat = np.zeros((len(u_dates), len(u_tickers)), dtype=float)
        den_mat = np.zeros((len(u_dates), len(u_tickers)), dtype=float)
        for g_i, g_name in enumerate(group_names):
            z_g = _cs_zscore_series(sleeve_dict[f"sleeve_{g_name}"], universe=in_univ)
            z_wide = z_g.unstack(level=1).reindex(index=u_dates, columns=u_tickers).to_numpy(dtype=float)
            w_col = w_by_date[:, [g_i]]
            ok_g = np.isfinite(z_wide) & np.isfinite(w_col)
            num_mat += np.where(ok_g, np.where(ok_g, w_col, 0.0) * np.where(ok_g, z_wide, 0.0), 0.0)
            den_mat += np.where(ok_g, np.abs(np.where(ok_g, w_col, 0.0)), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            raw_mat = np.where(den_mat > 0.0, num_mat / np.where(den_mat > 0.0, den_mat, 1.0), np.nan)
        raw_ser = (
            pd.DataFrame(raw_mat, index=u_dates, columns=u_tickers)
            .stack(future_stack=True)
            .reindex(full_idx)
            .rename("openap_prior_21d")
        )
        out_ser = _cs_zscore_series(raw_ser, universe=in_univ).where(in_univ).rename("openap_prior_21d")
        if int(out_ser.notna().sum()) == 0:
            info["reason"] = "insufficient published OpenAP history (<36 months)"
            return empty, info

        last_valid_rows = np.flatnonzero(np.all(np.isfinite(w_by_date), axis=1))
        last_w_idx = int(last_valid_rows[-1]) if len(last_valid_rows) else len(u_dates) - 1
        info.update(
            {
                "active": True,
                "reason": "OpenAP US 212-predictor empirical-Bayes theme prior (Chen & Zimmermann 2022/2026)",
                "latest_theme_weights": {
                    g_name: round(float(w_by_date[last_w_idx, g_i]), 4)
                    for g_i, g_name in enumerate(group_names)
                    if np.isfinite(w_by_date[last_w_idx, g_i])
                },
                **latest_meta,
            }
        )
        return out_ser, info
    except Exception as exc:
        info["reason"] = f"OpenAP unavailable ({type(exc).__name__}: {str(exc)[:180]})"
        return empty, info


def _causal_macro_residual_returns(
    panel: pd.DataFrame,
    raw_factors: pd.DataFrame,
    in_univ: pd.Series,
    ret_aligned: pd.Series,
    closed_bars: int = 0,
    ridge_nuisance: float = 0.10,
) -> pd.Series:
    """
    Strictly date-by-date causal cross-sectional macro-residual return stream (Paleologo 2025, *The Elements
    of Quantitative Investing*, Ch. 3 & Ch. 6).

    On each trading session ``d``, projects realized daily returns ``r_{d, i}`` out of strictly ``d - 1`` lagged
    unpriced macro nuisance exposures — ``Market`` (exact weighted intercept) + ``market_beta_{d-1}`` + ``Sector_{d-1}``
    (+ ``Country_{d-1}`` on multi-country panels) via weighted Ridge WLS (``sqrt(mkt_cap_{d-1})`` weights).
    Removes 80%+ unpriced market, CAPM-beta, sector, and country variance from ML training labels while 100%
    preserving all priced style & anomaly premia (Value, Momentum, Profitability, Quality, Investment, Reversal,
    Microstructure, Filings, Consensus) and maintaining bitwise invariance to any row ``> d``.
    """
    full_idx = raw_factors.index
    ret_w_df = ret_aligned.unstack(level=1).sort_index()
    dates_u = ret_w_df.index
    cols_u = ret_w_df.columns
    n_d, n_a = ret_w_df.shape
    if n_d == 0 or n_a == 0:
        return ret_aligned.rename("macro_residual_ret")

    ret_mat = ret_w_df.to_numpy(dtype=float)
    univ_mat = (
        in_univ.unstack(level=1)
        .reindex(index=dates_u, columns=cols_u)
        .where(lambda d_f: d_f.notna(), False)
        .astype(bool)
        .to_numpy(dtype=bool)
    )

    ff_lim = max(int(closed_bars), 1)
    if "mkt_cap" in panel.columns:
        # the capitalization, the median for a stock without one, and equal weights while under half are known
        cap_df = cap_weight_basis(panel).reindex(full_idx).unstack(level=1).reindex(index=dates_u, columns=cols_u)
        cap_mat = cap_df.ffill(limit=ff_lim).clip(lower=0.0).fillna(0.0).to_numpy(dtype=float)
    else:
        cap_mat = np.ones((n_d, n_a), dtype=float)

    if "market_beta" in raw_factors.columns:
        beta_df = pd.to_numeric(raw_factors["market_beta"], errors="coerce").unstack(level=1).reindex(index=dates_u, columns=cols_u)
        beta_mat = beta_df.ffill(limit=ff_lim).to_numpy(dtype=float)
    else:
        beta_mat = np.full((n_d, n_a), np.nan, dtype=float)

    sec_codes = np.full((n_d, n_a), -1, dtype=int)
    if "sector" in panel.columns:
        sec_df = panel["sector"].reindex(full_idx).astype(object).unstack(level=1).reindex(index=dates_u, columns=cols_u).ffill(limit=ff_lim)
        flat_s = sec_df.stack(future_stack=True).astype(str).str.strip()
        bad_s = flat_s.str.lower().isin({"", "nan", "none", "unknown", "n/a"})
        codes_s, _ = pd.factorize(flat_s.where(~bad_s, np.nan), sort=True)
        sec_codes = codes_s.reshape(n_d, n_a)

    cty_codes = np.full((n_d, n_a), -1, dtype=int)
    if closed_bars > 0 and "country" in panel.columns:
        cty_df = panel["country"].reindex(full_idx).astype(object).unstack(level=1).reindex(index=dates_u, columns=cols_u).ffill(limit=ff_lim)
        flat_c = cty_df.stack(future_stack=True).astype(str).str.strip()
        bad_c = flat_c.str.lower().isin({"", "nan", "none", "unknown", "n/a"})
        codes_c, _ = pd.factorize(flat_c.where(~bad_c, np.nan), sort=True)
        cty_codes = codes_c.reshape(n_d, n_a)

    res_mat = np.full((n_d, n_a), np.nan, dtype=float)
    for d in range(n_d):
        r_row = ret_mat[d]
        fin_r = np.isfinite(r_row)
        if not fin_r.any():
            continue
        u_prev = univ_mat[d - 1] if d >= 1 else univ_mat[0]
        est_mask = fin_r & u_prev
        n_est = int(est_mask.sum())
        if n_est < 3:
            if int(fin_r.sum()) >= 2:
                res_mat[d, fin_r] = np.clip(r_row[fin_r] - float(np.mean(r_row[fin_r])), -0.50, 0.50)
            else:
                res_mat[d, fin_r] = np.clip(r_row[fin_r], -0.50, 0.50)
            continue

        c_prev = cap_mat[d - 1] if d >= 1 else cap_mat[0]
        w_raw = np.sqrt(np.maximum(c_prev[est_mask], 0.0))
        if float(w_raw.sum()) <= 1e-12:
            w = np.ones(n_est, dtype=float)
        else:
            w = w_raw * (float(n_est) / float(w_raw.sum()))
        w_sum = float(w.sum())

        y_all = r_row[fin_r]
        y_est = r_row[est_mask]
        y_bar = float(np.dot(w, y_est) / w_sum)
        yc_all = y_all - y_bar
        yc_est = y_est - y_bar

        if d < 1 or n_est < 8:
            res_mat[d, fin_r] = np.clip(yc_all, -0.50, 0.50)
            continue

        max_cols = max(1, (n_est - 4) // 2)
        cols_all: List[np.ndarray] = []

        # 1. Lagged CAPM market_beta z-score
        b_prev = beta_mat[d - 1, fin_r]
        b_est = beta_mat[d - 1, est_mask]
        b_fin = np.isfinite(b_est)
        if int(b_fin.sum()) >= 4:
            b_mu = float(np.mean(b_est[b_fin]))
            b_sd = float(np.std(b_est[b_fin]))
            if b_sd > 1e-8:
                bz_all = np.where(np.isfinite(b_prev), np.clip((b_prev - b_mu) / b_sd, -3.0, 3.0), 0.0)
                cols_all.append(bz_all)

        # 2. Lagged sector dummies (min 3 estimation members on day d - 1)
        s_prev_est = sec_codes[d - 1, est_mask]
        s_prev_all = sec_codes[d - 1, fin_r]
        valid_s = s_prev_est[s_prev_est >= 0]
        if len(valid_s) > 0 and len(cols_all) < max_cols:
            uniq_s, cnt_s = np.unique(valid_s, return_counts=True)
            order_s = np.argsort(-cnt_s, kind="mergesort")
            for sc in uniq_s[order_s]:
                if int(cnt_s[uniq_s == sc][0]) < 3 or int(cnt_s[uniq_s == sc][0]) >= n_est - 1:
                    continue
                cols_all.append((s_prev_all == sc).astype(float))
                if len(cols_all) >= max_cols:
                    break

        # 3. Lagged country dummies on multi-country panels (min 3 estimation members on day d - 1)
        c_prev_est = cty_codes[d - 1, est_mask]
        c_prev_all = cty_codes[d - 1, fin_r]
        valid_c = c_prev_est[c_prev_est >= 0]
        if len(valid_c) > 0 and len(cols_all) < max_cols:
            uniq_c, cnt_c = np.unique(valid_c, return_counts=True)
            order_c = np.argsort(-cnt_c, kind="mergesort")
            for cc in uniq_c[order_c]:
                if int(cnt_c[uniq_c == cc][0]) < 3 or int(cnt_c[uniq_c == cc][0]) >= n_est - 1:
                    continue
                cols_all.append((c_prev_all == cc).astype(float))
                if len(cols_all) >= max_cols:
                    break

        if not cols_all:
            res_mat[d, fin_r] = np.clip(yc_all, -0.50, 0.50)
            continue

        x_all = np.column_stack(cols_all)
        in_est_sub = u_prev[fin_r]
        x_est = x_all[in_est_sub, :]
        x_bar = (w @ x_est) / w_sum
        xc_est = x_est - x_bar[None, :]
        xc_all = x_all - x_bar[None, :]
        wx = xc_est * w[:, None]
        k_dim = xc_est.shape[1]
        gram_x = xc_est.T @ wx + float(ridge_nuisance) * float(n_est) * np.eye(k_dim, dtype=float)
        theta = np.linalg.solve(gram_x, wx.T @ yc_est)
        res_mat[d, fin_r] = np.clip(yc_all - (xc_all @ theta), -0.50, 0.50)

    res_df = pd.DataFrame(res_mat, index=dates_u, columns=cols_u)
    return res_df.stack(future_stack=True).reindex(full_idx).rename("macro_residual_ret")


def combine_multi_horizon_alphas(
    panel: pd.DataFrame,
    factor_bundle: Dict[str, Any],
    market: EquityMarket,
    use_jkp_prior: bool = False,
    use_openap_prior: bool = False,
    simulated: bool = False,
    jkp_client: Any = None,
    openap_client: Any = None,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build strictly causal out-of-sample multi-horizon alpha combinations at 5d, 21d, and 63d.
    """
    from factorlab.research.factor_combination import _forward_log_return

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

    # Strictly date-by-date causal macro-residual training returns (strips Market + lagged Beta + Sector + Country
    # noise while preserving 100% of priced style & anomaly premia and 0.0 ULP future dependence)
    train_ret = _causal_macro_residual_returns(
        panel=panel,
        raw_factors=raw_factors,
        in_univ=in_univ,
        ret_aligned=ret_aligned,
        closed_bars=closed_bars,
    )

    # Causal per-(date, ticker) one-way cost in bps (commission + half-spread + half of European FTT)
    one_way_cost_bps = ((panel["buy_cost"] + panel["sell_cost"]) * 0.5 * 1e4).reindex(full_idx)
    if market.calendar_min_share is not None:
        one_way_cost_bps = one_way_cost_bps.groupby(level=1).ffill(limit=3)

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

    # 2. Walk-Forward Ridge, Trade-Canceling Cost-Aware SDF & Nonlinear RFF SDF Combinations on Macro-Residual Returns
    #    (strictly causal: d + lag + h + embargo <= t; cost_aware_sdf_combination & nonlinear_rff_sdf_combination
    #    penalize stock-level cost/FTT-weighted churn across linear and nonlinear RFF factor interactions)
    wf_ridge_5d = walk_forward_combination(
        raw_factors[fast_cols],
        train_ret,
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
        train_ret,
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
        train_ret,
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

    wf_cost_sdf_5d = cost_aware_sdf_combination(
        raw_factors[fast_cols],
        train_ret,
        horizon=5,
        cost_bps=one_way_cost_bps,
        ridge=0.5,
        cost_aversion=1.0,
        prior_shrinkage=0.20,
        pc_momentum_weight=0.15,
        n_pc_factors=min(6, max(2, len(fast_cols) // 3)),
        mom_lookback=fmom_lookback,
        signs=signs,
        universe=in_univ,
        min_train=min_train,
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=max(2, len(fast_cols) // 3),
        allow_closed_bars=closed_bars,
        name="wf_cost_sdf_5d",
    )
    wf_cost_sdf_21d, cost_sdf_weights_21d = cost_aware_sdf_combination(
        raw_factors,
        train_ret,
        horizon=21,
        cost_bps=one_way_cost_bps,
        ridge=0.5,
        cost_aversion=1.0,
        prior_shrinkage=0.20,
        pc_momentum_weight=0.15,
        n_pc_factors=min(6, max(2, raw_factors.shape[1] // 4)),
        mom_lookback=fmom_lookback,
        signs=signs,
        universe=in_univ,
        min_train=min_train,
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=min_fac_all,
        allow_closed_bars=closed_bars,
        return_weights=True,
        name="wf_cost_sdf_21d",
    )
    wf_cost_sdf_63d = cost_aware_sdf_combination(
        raw_factors[slow_cols],
        train_ret,
        horizon=63,
        cost_bps=one_way_cost_bps,
        ridge=1.0,
        cost_aversion=0.75,
        prior_shrinkage=0.25,
        pc_momentum_weight=0.15,
        n_pc_factors=min(6, max(2, len(slow_cols) // 3)),
        mom_lookback=fmom_lookback,
        signs=signs,
        universe=in_univ,
        min_train=min(min_train, max(60, n_dates - 90)),
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=max(2, len(slow_cols) // 3),
        allow_closed_bars=closed_bars,
        name="wf_cost_sdf_63d",
    )
    wf_rff_sdf_21d, rff_sdf_weights_21d = nonlinear_rff_sdf_combination(
        raw_factors,
        train_ret,
        horizon=21,
        cost_bps=one_way_cost_bps,
        n_rff=32 if simulated else 64,
        gamma=(0.5, 1.0, 2.0),
        ridge=2.0,
        cost_aversion=1.0,
        signs=signs,
        universe=in_univ,
        min_train=min_train,
        refit_every=21,
        embargo=1,
        lag=1,
        allow_closed_bars=closed_bars,
        return_weights=True,
        name="wf_rff_sdf_21d",
    )
    wf_imp_sdf_21d, imp_sdf_weights_21d = implementable_sdf_combination(
        raw_factors,
        train_ret,
        horizon=21,
        cost_bps=one_way_cost_bps,
        l2_penalty=0.25,
        cost_aversion=1.0,
        signs=signs,
        universe=in_univ,
        min_train=min_train,
        refit_every=21,
        embargo=1,
        lag=1,
        min_features=min_fac_all,
        allow_closed_bars=closed_bars,
        return_weights=True,
        name="wf_imp_sdf_21d",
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
    # One thread: the fits are small, and on a busy computer waiting threads made them over a hundred times slower
    with threadpool_limits(limits=1, user_api="openmp"):
        wf_gbdt_21d = walk_forward_combination(
            raw_factors,
            train_ret,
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
        ret_wide = train_ret.unstack(level=1).reindex(columns=sig_wide.columns)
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
        # For large universes (e.g. 500+ S&P 500 names), run Principal Portfolios on PIT-masked industry portfolios
        ind_map = panel["industry"].reindex(full_idx).groupby(level=1).ffill()
        tmp = pd.DataFrame(
            {"sig": ew_all.where(in_univ), "ret": ret_aligned.where(in_univ), "ind": ind_map},
            index=full_idx,
        ).dropna(subset=["ind"])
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
        pp_cross_21d = (
            pd.Series(ind_long.reindex(lookup_idx).to_numpy(dtype=float), index=full_idx, name="pp_cross_21d")
            .where(in_univ)
        )

    # 5. Strictly Causal (horizon=23 purged: lag=1 + h=21 + embargo=1) Walk-Forward IPCA & Random Fourier Features Ridge
    #    - Kelly, Pruitt & Su (2019, JFE) Instrumented Principal Component Analysis (IPCA)
    #    - Kelly, Malamud & Zhou (2024, JF) "Virtue of Complexity" RandomFourierFeaturesRidge
    def _col_theme(col_name: str) -> str:
        if col_name in EQUITY_FACTORS:
            return str(EQUITY_FACTORS[col_name].theme)
        if col_name in FINNHUB_FACTOR_META:
            return str(FINNHUB_FACTOR_META[col_name]["theme"])
        return ""

    sleeve_dict: Dict[str, pd.Series] = {}
    for g_name, g_themes in THEME_GROUPS.items():
        g_cols = [c for c in raw_factors.columns if _col_theme(c) in g_themes]
        if g_cols:
            sleeve_dict[f"sleeve_{g_name}"] = equal_weight_composite(
                raw_factors[g_cols],
                signs=signs,
                universe=in_univ,
                min_factors=1,
                name=f"sleeve_{g_name}",
            )

    jkp_prior_21d, jkp_info = compute_causal_jkp_theme_sleeve(
        sleeve_dict=sleeve_dict,
        full_idx=full_idx,
        in_univ=in_univ,
        market=market,
        enabled=bool(use_jkp_prior),
        simulated=bool(simulated),
        jkp_client=jkp_client,
        cache_dir=cache_dir,
    )
    openap_prior_21d, openap_info = compute_causal_openap_theme_sleeve(
        sleeve_dict=sleeve_dict,
        full_idx=full_idx,
        in_univ=in_univ,
        market=market,
        enabled=bool(use_openap_prior),
        simulated=bool(simulated),
        openap_client=openap_client,
        cache_dir=cache_dir,
    )

    wf_ipca_21d = pd.Series(np.nan, index=full_idx, name="wf_ipca_21d", dtype=float)
    wf_rff_21d = pd.Series(np.nan, index=full_idx, name="wf_rff_21d", dtype=float)
    ml_df_out = pd.DataFrame(index=full_idx)
    sleeve_cols_out: List[str] = []
    if len(sleeve_dict) >= 2:
        sleeve_raw = pd.DataFrame(sleeve_dict, index=full_idx)
        sleeve_cols = [c for c in sleeve_raw.columns if sleeve_raw[c].notna().sum() >= 30]
        if len(sleeve_cols) >= 2:
            sub_sleeves = sleeve_raw[sleeve_cols]
            min_known_sleeves = max(2, len(sleeve_cols) // 3)
            row_ok = in_univ & (sub_sleeves.notna().sum(axis=1) >= min_known_sleeves)
            # Impute missing theme sleeves (e.g. financial banks on non-financial themes) to neutral rank 0.0
            ml_feats = sub_sleeves.fillna(0.0).where(row_ok, np.nan)

            u_dates_ml = full_idx.get_level_values(0).unique().sort_values()
            tr_wide_ml = train_ret.unstack(level=1).reindex(index=u_dates_ml)
            univ_wide_ml = (
                in_univ.unstack(level=1)
                .reindex(index=u_dates_ml, columns=tr_wide_ml.columns)
                .where(lambda d: d.notna(), False)
                .astype(bool)
            )
            tr_arr = tr_wide_ml.to_numpy(dtype=float)
            with np.errstate(invalid="ignore", divide="ignore"):
                tr_log = np.where(tr_arr > -1.0, np.log1p(tr_arr), np.nan)
            fwd_res_arr = np.expm1(
                _forward_log_return(
                    tr_log,
                    horizon=21,
                    lag=1,
                    allow_closed_bars=closed_bars,
                )
            )
            fwd_lag1_21 = pd.DataFrame(fwd_res_arr, index=u_dates_ml, columns=tr_wide_ml.columns).where(univ_wide_ml)
            fwd_cs_21 = fwd_lag1_21.sub(fwd_lag1_21.mean(axis=1), axis=0)
            target_21d = fwd_cs_21.stack(future_stack=True).reindex(full_idx).where(row_ok).rename("target_21d")

            ml_df = ml_feats.copy()
            ml_df["target_21d"] = target_21d
            ml_df_out = ml_df
            sleeve_cols_out = list(sleeve_cols)
            purge_horizon_21d = 21 + 1 + 1  # lag=1 + h=21 + embargo=1 -> max_train_i = i - 23 (ends at i - 2)
            ml_win = min(252, max(84, min_train))
            ml_min_obs = min(ml_win, max(45, min(min_train // 2, max(30, n_dates - purge_horizon_21d - 15))))

            # IPCA requires cross-sectional N_t > n_instruments (L + 1); cap feature sleeves on small test subsets
            max_ipca_cols = max(2, min(len(sleeve_cols), max(2, n_assets - 4)))
            ipca_cols = sleeve_cols[:max_ipca_cols]
            n_ipca_k = min(3, max(1, min(len(ipca_cols) // 2, max(1, (n_assets - 2) // 4))))
            if n_assets >= n_ipca_k + 3 and n_dates > purge_horizon_21d + ml_min_obs:
                ipca_model = IPCA(
                    feature_cols=ipca_cols,
                    target_col="target_21d",
                    output_col="wf_ipca_21d",
                    n_factors=n_ipca_k,
                    include_alpha=True,
                    rank_standardize=True,
                    reg_alpha=1e-3,
                    max_iter=2000,   # 50 stopped most refits far from the solution, and the ranking with them
                    tol=1e-5,
                    horizon=purge_horizon_21d,
                )
                wf_ipca_21d = (
                    ipca_model.rolling_predict(
                        ml_df[[*ipca_cols, "target_21d"]],
                        window_size=ml_win,
                        min_obs=ml_min_obs,
                        refit_step=42,
                        expanding=True,
                    )
                    .where(in_univ)
                    .rename("wf_ipca_21d")
                )

            if n_dates > purge_horizon_21d + ml_min_obs:
                rff_model = RandomFourierFeaturesRidge(
                    feature_cols=sleeve_cols,
                    target_col="target_21d",
                    output_col="wf_rff_21d",
                    n_random_features=128,
                    gamma=(0.5, 1.0, 2.0),
                    shrinkage=2.0,
                    horizon=purge_horizon_21d,
                    random_state=42,
                )
                wf_rff_21d = (
                    rff_model.rolling_predict(
                        ml_df,
                        window_size=ml_win,
                        min_obs=ml_min_obs,
                        refit_step=42,
                        expanding=False,
                    )
                    .where(in_univ)
                    .rename("wf_rff_21d")
                )

    # 6. Assemble Horizon Sleeves (alpha_5d, alpha_21d, alpha_63d) & Master Multi-Horizon Composite
    alpha_5d = _weighted_cs_blend(
        [(wf_cost_sdf_5d, 0.30), (wf_ridge_5d, 0.25), (ew_fast, 0.30), (pp_cross_21d, 0.15)],
        index=full_idx,
        universe=in_univ,
        name="alpha_5d",
    )
    # Strictly date-causal JKP & OpenAP weighting: on any row (t, i) where an external theme prior has <36
    # published months as of t (or is disabled), its weight is 0.0 and ew_all/ew_slow retain full weight.
    jkp_z = (
        _cs_zscore_series(jkp_prior_21d.reindex(full_idx), universe=in_univ)
        if use_jkp_prior
        else pd.Series(np.nan, index=full_idx, dtype=float)
    )
    openap_z = (
        _cs_zscore_series(openap_prior_21d.reindex(full_idx), universe=in_univ)
        if use_openap_prior
        else pd.Series(np.nan, index=full_idx, dtype=float)
    )
    has_jkp_row = jkp_z.notna().to_numpy(dtype=bool)
    has_openap_row = openap_z.notna().to_numpy(dtype=bool)
    if use_jkp_prior or use_openap_prior:
        w_jkp_21d: Union[float, pd.Series] = pd.Series(np.where(has_jkp_row, 0.05, 0.0), index=full_idx, dtype=float)
        w_openap_21d: Union[float, pd.Series] = pd.Series(
            np.where(has_openap_row, 0.05, 0.0), index=full_idx, dtype=float
        )
        w_ew_21d: Union[float, pd.Series] = pd.Series(
            0.15 - np.where(has_jkp_row, 0.05, 0.0) - np.where(has_openap_row, 0.05, 0.0),
            index=full_idx,
            dtype=float,
        )
    else:
        w_jkp_21d = 0.0
        w_openap_21d = 0.0
        w_ew_21d = 0.15

    specs_21d: List[Tuple[pd.Series, Union[float, pd.Series]]] = [
        (wf_cost_sdf_21d, 0.12),
        (wf_imp_sdf_21d, 0.08),
        (wf_rff_sdf_21d, 0.10),
        (wf_ridge_21d, 0.10),
        (wf_gbdt_21d, 0.10),
        (wf_ipca_21d, 0.11),
        (wf_rff_21d, 0.10),
        (ew_all, w_ew_21d),
        (fmom_all, 0.07),
        (pp_cross_21d, 0.07),
        (jkp_prior_21d, w_jkp_21d),
        (openap_prior_21d, w_openap_21d),
    ]
    alpha_21d = _weighted_cs_blend(
        specs_21d,
        index=full_idx,
        universe=in_univ,
        name="alpha_21d",
    )
    if use_jkp_prior or use_openap_prior:
        w_jkp_63d: Union[float, pd.Series] = pd.Series(np.where(has_jkp_row, 0.08, 0.0), index=full_idx, dtype=float)
        w_openap_63d: Union[float, pd.Series] = pd.Series(
            np.where(has_openap_row, 0.07, 0.0), index=full_idx, dtype=float
        )
        w_ew_63d: Union[float, pd.Series] = pd.Series(
            0.35 - np.where(has_jkp_row, 0.08, 0.0) - np.where(has_openap_row, 0.07, 0.0),
            index=full_idx,
            dtype=float,
        )
    else:
        w_jkp_63d = 0.0
        w_openap_63d = 0.0
        w_ew_63d = 0.35

    specs_63d: List[Tuple[pd.Series, Union[float, pd.Series]]] = [
        (wf_cost_sdf_63d, 0.30),
        (wf_ridge_63d, 0.25),
        (ew_slow, w_ew_63d),
        (fmom_all, 0.10),
        (jkp_prior_21d, w_jkp_63d),
        (openap_prior_21d, w_openap_63d),
    ]
    alpha_63d = _weighted_cs_blend(
        specs_63d,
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

    comb_dict: Dict[str, pd.Series] = {
        "ew_all": ew_all,
        "fmom_all": fmom_all,
        "wf_cost_sdf_5d": wf_cost_sdf_5d,
        "wf_cost_sdf_21d": wf_cost_sdf_21d,
        "wf_cost_sdf_63d": wf_cost_sdf_63d,
        "wf_imp_sdf_21d": wf_imp_sdf_21d,
        "wf_rff_sdf_21d": wf_rff_sdf_21d,
        "wf_ridge_5d": wf_ridge_5d,
        "wf_ridge_21d": wf_ridge_21d,
        "wf_ridge_63d": wf_ridge_63d,
        "wf_gbdt_21d": wf_gbdt_21d,
        "wf_ipca_21d": wf_ipca_21d,
        "wf_rff_21d": wf_rff_21d,
        "pp_cross_21d": pp_cross_21d,
        "alpha_5d": alpha_5d,
        "alpha_21d": alpha_21d,
        "alpha_63d": alpha_63d,
        "alpha_composite": alpha_composite,
    }
    if bool(jkp_info.get("active")):
        comb_dict["jkp_prior_21d"] = jkp_prior_21d
    if bool(openap_info.get("active")):
        comb_dict["openap_prior_21d"] = openap_prior_21d
    combinations = pd.DataFrame(comb_dict, index=full_idx)
    return {
        "combinations": combinations,
        "in_universe": in_univ,
        "ridge_weights_21d": ridge_weights_21d,
        "cost_sdf_weights_21d": cost_sdf_weights_21d,
        "imp_sdf_weights_21d": imp_sdf_weights_21d,
        "rff_sdf_weights_21d": rff_sdf_weights_21d,
        "train_residual_returns": train_ret,
        "ml_frame": ml_df_out,
        "sleeve_cols": sleeve_cols_out,
        "jkp_prior": jkp_info,
        "openap_prior": openap_info,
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


def mean_ic_standard_error(ic_values: Any, horizon: int) -> float:
    """
    Standard error of the mean of a daily IC series measured on ``horizon``-day forward returns.

    Forward returns of neighbouring days overlap, so with no skill the daily IC series is a moving average of
    order ``horizon - 1`` and every one of its autocovariances enters the long-run variance with full weight
    (Hansen & Hodrick 1980). Bartlett weights (Newey & West 1987) shrink them, and on such a series understate the
    error of the mean by 10% to 18% (simulated at horizons of 5, 21 and 63 days over 1,060 dates). The unweighted
    sum is not guaranteed to be positive, so the Bartlett estimate and a quarter of the variance stay as lower
    bounds. Returns ``nan`` for fewer than two values.
    """
    vals = np.asarray(ic_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n_obs = int(vals.size)
    if n_obs < 2:
        return float("nan")
    max_lag = max(1, int(horizon) - 1)
    centered = vals - float(np.mean(vals))
    gamma0 = float(np.dot(centered, centered) / n_obs)
    bartlett_var = gamma0
    hh_var = gamma0
    for k in range(1, min(max_lag + 1, n_obs - 1)):
        weight = 1.0 - k / float(max_lag + 1)
        cov_k = float(np.dot(centered[k:], centered[:-k]) / n_obs)
        bartlett_var += 2.0 * weight * cov_k
        hh_var += 2.0 * cov_k
    long_run_var = max(hh_var, bartlett_var, 0.25 * gamma0) / float(n_obs)
    return float(np.sqrt(max(long_run_var, 1e-12)))


def _shrunk_oos_ic(
    score: pd.Series,
    fwd_ret: pd.Series,
    horizon: int,
    prior_ic: float = 0.025,
    prior_tau: float = 0.025,
) -> Dict[str, float]:
    """
    Out-of-sample cross-sectional Spearman rank IC, its standard error on overlapping returns
    (``mean_ic_standard_error``) and its precision-weighted shrinkage toward ``prior_ic``.
    """
    common = score.index.intersection(fwd_ret.index)
    ic_df = cross_sectional_ic(score.reindex(common), fwd_ret.reindex(common), min_names=5)
    ic_series = ic_df.iloc[:, 0].dropna()
    return _shrink_ic_values(ic_series.to_numpy(dtype=float), horizon, prior_ic, prior_tau)


def _shrink_ic_values(vals: np.ndarray, horizon: int, prior_ic: float, prior_tau: float = 0.025) -> Dict[str, float]:
    """Mean of a daily IC series, its standard error on overlapping returns and the precision-weighted shrinkage."""
    n_obs = int(len(vals))
    if n_obs < 15:
        return {
            "raw_ic": np.nan,
            "ic_t": np.nan,
            "ic_se": np.nan,
            "shrunk_ic": prior_ic,
            "n_dates": n_obs,
            "prior_ic": float(prior_ic),
            "evidence_weight": 0.0,
        }
    mean_ic = float(np.mean(vals))
    se = mean_ic_standard_error(vals, horizon)
    t_stat = mean_ic / se if se > 0.0 else 0.0

    # Precision-weighted shrinkage of the measured IC toward the prior mean (zero under the sceptical prior)
    w_eb = (prior_tau ** 2) / (prior_tau ** 2 + se ** 2)
    shrunk = float(np.clip(w_eb * mean_ic + (1.0 - w_eb) * prior_ic, -0.04, 0.12))
    return {
        "raw_ic": mean_ic,
        "ic_t": float(t_stat),
        "ic_se": se,
        "shrunk_ic": shrunk,
        "n_dates": int(n_obs),
        "prior_ic": float(prior_ic),
        "evidence_weight": float(w_eb),
    }


def causal_ic_path(
    score: pd.Series,
    fwd_ret: pd.Series,
    horizon: int,
    dates: Sequence[pd.Timestamp],
    prior_ic: float,
    ic_floor: float,
    prior_tau: float = 0.025,
    preferred: Optional[pd.Series] = None,
    min_preferred_dates: int = 120,
) -> pd.Series:
    """
    The IC a run on each of ``dates`` would have used: the calibration of Stage 5 with only what was known then.

    The IC of day ``s`` is measured on the return from ``s`` to ``s + horizon``, which exists from the bar
    ``s + horizon`` on. On date ``d`` a run therefore knows the daily ICs up to ``horizon`` bars before ``d``; it
    shrinks their mean toward ``prior_ic`` with the weight their standard error allows (``_shrink_ic_values``) and
    never uses less than ``ic_floor``. ``preferred`` marks the rows the live calibration prefers once they span
    ``min_preferred_dates`` dates (the sessions on which the walk-forward models were live); before that every
    row of ``score`` counts, as in Stage 5. Under the sceptical prior the path starts at zero and rises only as
    the record of the signal does, so a backtest sized by it takes the active risk the daily run would have taken.
    """
    all_dates = pd.DatetimeIndex(sorted(pd.DatetimeIndex(dates).unique()))
    common = score.index.intersection(fwd_ret.index)
    ic_all = cross_sectional_ic(score.reindex(common), fwd_ret.reindex(common), min_names=5).iloc[:, 0].dropna()
    ic_pref: Optional[pd.Series] = None
    pref_dates = pd.DatetimeIndex([])
    if preferred is not None:
        keep = preferred.reindex(common).fillna(False).astype(bool)
        if bool(keep.any()):
            ic_pref = cross_sectional_ic(
                score.reindex(common).where(keep), fwd_ret.reindex(common), min_names=5
            ).iloc[:, 0].dropna()
            pref_dates = pd.DatetimeIndex(sorted(keep[keep].index.get_level_values(0).unique()))
    out = np.full(len(all_dates), float(max(prior_ic, ic_floor)), dtype=float)
    all_idx, all_vals = ic_all.index, ic_all.to_numpy(dtype=float)
    pref_idx = ic_pref.index if ic_pref is not None else None
    pref_vals = ic_pref.to_numpy(dtype=float) if ic_pref is not None else None
    for pos in range(int(horizon), len(all_dates)):
        known_until = all_dates[pos - int(horizon)]
        use_pref = pref_idx is not None and int(pref_dates.searchsorted(all_dates[pos], side="right")) >= int(
            min_preferred_dates
        )
        if use_pref:
            vals = pref_vals[: int(pref_idx.searchsorted(known_until, side="right"))]
        else:
            vals = all_vals[: int(all_idx.searchsorted(known_until, side="right"))]
        out[pos] = max(float(_shrink_ic_values(vals, horizon, prior_ic, prior_tau)["shrunk_ic"]), float(ic_floor))
    return pd.Series(out, index=all_dates, name=f"causal_ic_{int(horizon)}")


HISTORY_EVIDENCE_MIN_DAYS = 120


def replay_forecast_history(
    panel: pd.DataFrame,
    combs: pd.DataFrame,
    oos_mask: pd.Series,
    risk_bundle: Mapping[str, Any],
    ic_21: float,
    ic_composite: float,
    latest_date: pd.Timestamp,
) -> Optional[Dict[str, Any]]:
    """
    What the walk-forward history of the composite score shows, read with the instrument of the paper portfolio.

    A paper portfolio starts with an empty record. The composite score has an out-of-sample history (each day's
    score comes from models trained on earlier data only), and ``paper_ledger.replay_evidence`` scores it exactly
    as the ledger scores a live day: the score vectors of the 21 trading days before, each as a beta-neutral
    long-short portfolio, on that day's returns alone. The expected returns are today's forecast rule applied to
    the past scores (the IC used today, today's specific volatility), so "claimed" is what forecasts of today's
    size would have promised. The result is a backtest of today's code on today's universe: it shows how the daily
    check would have read and what kind of days the scores earn on, not a live record.

    Returns ``None`` under ``HISTORY_EVIDENCE_MIN_DAYS`` out-of-sample days, else a JSON-ready dictionary with
    ``skill`` (as ``evidence_summary`` reports it), ``by_dispersion`` (five rows, calm to wide days) and
    ``wide_fifth_ret`` / ``other_days_ret`` (mean daily return of the score portfolios on the fifth of days with
    the widest cross-sectional dispersion and on the other days).
    """
    scores = combs["alpha_composite"].where(oos_mask).unstack(level=1).sort_index().loc[:latest_date]
    scores = scores.loc[scores.notna().sum(axis=1) >= 5]
    if len(scores) < HISTORY_EVIDENCE_MIN_DAYS:
        return None
    returns = panel["ret"].unstack(level=1).sort_index().loc[:latest_date]
    risk_panel = risk_bundle.get("risk_panel")
    betas = (
        risk_panel["beta"].unstack(level=1).sort_index().reindex(scores.index)
        if (isinstance(risk_panel, pd.DataFrame) and "beta" in risk_panel.columns)
        else None
    )
    spec = pd.to_numeric(risk_bundle["spec_vol_daily"], errors="coerce").reindex(scores.columns)
    spec = spec.fillna(float(spec.median()) if spec.notna().any() else 0.015)
    z21 = combs["alpha_21d"].where(oos_mask).unstack(level=1).reindex(index=scores.index, columns=scores.columns)
    blend = 0.65 * float(ic_21) * z21.fillna(0.0) + 0.35 * float(ic_composite) * scores.fillna(0.0)
    expected = blend.mul(spec, axis=1).where(scores.notna()) / np.sqrt(21.0)  # the 21-day forecast, per day
    out = paper_ledger.replay_evidence(scores, returns, betas=betas, expected_returns=expected)
    obs = out["observations"]
    if obs.empty:
        return None
    by = out["by_dispersion"]
    result: Dict[str, Any] = {
        "skill": dict(out["skill"]),
        "by_dispersion": [
            {
                "fifth": int(i),
                "n": int(r["n"]),
                "dispersion": float(r["dispersion"]),
                "ret": float(r["ret"]),
                "rank_ic": None if pd.isna(r["rank_ic"]) else float(r["rank_ic"]),
            }
            for i, r in by.iterrows()
        ],
        "wide_fifth_ret": None,
        "other_days_ret": None,
    }
    if len(by) == 5:
        rest = by.loc[[1, 2, 3, 4]]
        result["wide_fifth_ret"] = float(by.loc[5, "ret"])
        result["other_days_ret"] = float((rest["ret"] * rest["n"]).sum() / rest["n"].sum())
    return result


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
    ic_prior: str = "sceptical",
) -> Dict[str, Any]:
    """
    Convert unitless alpha z-scores into calibrated ``%`` active & total return forecasts,
    compute per-stock FTT/spread net edge, and run multiple-testing factor-zoo evaluation.

    ``ic_prior`` sets the belief the measured out-of-sample IC is shrunk toward (see ``IC_PRIOR_MEANS``):
    ``"sceptical"`` (zero skill until shown, no floor) or ``"literature"`` (positive prior with a 0.005 floor).
    """
    if ic_prior not in IC_PRIOR_CHOICES:
        raise ValueError(f"ic_prior must be one of {IC_PRIOR_CHOICES}, got {ic_prior!r}.")
    prior_means = IC_PRIOR_MEANS[ic_prior]
    ic_floor = float(IC_PRIOR_FLOORS[ic_prior])
    combs: pd.DataFrame = alpha_bundle["combinations"]
    in_univ: pd.Series = alpha_bundle["in_universe"]
    raw_factors: pd.DataFrame = factor_bundle["raw_factors"]
    signs: Dict[str, int] = factor_bundle["signs"]

    fwd_5 = _causal_forward_returns(panel["close"], 5, latest_date)
    fwd_21 = _causal_forward_returns(panel["close"], 21, latest_date)
    fwd_63 = _causal_forward_returns(panel["close"], 63, latest_date)

    # Calibrate shrunk OOS IC strictly on post-warmup sessions where walk-forward ML/SDF sleeves are live
    # (falling back to all sessions only on ultra-short synthetic test windows).
    ml_active = combs["wf_cost_sdf_21d"].notna() if "wf_cost_sdf_21d" in combs.columns else combs["alpha_21d"].notna()
    post_u = in_univ & ml_active
    n_post_dates = int(post_u[post_u].index.get_level_values(0).nunique())
    ic_mask = post_u if n_post_dates >= 120 else in_univ
    ic_stats = {
        5: _shrunk_oos_ic(combs["alpha_5d"].where(ic_mask), fwd_5, horizon=5, prior_ic=prior_means[5]),
        21: _shrunk_oos_ic(combs["alpha_21d"].where(ic_mask), fwd_21, horizon=21, prior_ic=prior_means[21]),
        63: _shrunk_oos_ic(combs["alpha_63d"].where(ic_mask), fwd_63, horizon=63, prior_ic=prior_means[63]),
        "composite_21": _shrunk_oos_ic(
            combs["alpha_composite"].where(ic_mask), fwd_21, horizon=21, prior_ic=prior_means["composite_21"]
        ),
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
    cov_lat = risk_bundle["cov_latest"].reindex(index=active_tickers, columns=active_tickers)
    # The index the betas are measured against: the one the portfolio is built against in Stage 6
    b_lat = benchmark_weights_from_caps(
        latest_snap["mkt_cap"].reindex(active_tickers) if "mkt_cap" in latest_snap.columns else pd.Series(np.nan, index=active_tickers)
    )
    cov_valid = cov_lat.dropna(how="all", axis=0).dropna(how="all", axis=1)
    if len(cov_valid) >= 2:
        b_v = b_lat.reindex(cov_valid.index).fillna(0.0)
        b_v_sum = float(b_v.sum())
        if b_v_sum > 0.0:
            b_v = b_v / b_v_sum
        c_arr = cov_valid.to_numpy(dtype=float)
        b_arr = b_v.to_numpy(dtype=float)
        b_var = float(b_arr @ c_arr @ b_arr)
        if np.isfinite(b_var) and b_var > 1e-16:
            beta_cov = pd.Series((c_arr @ b_arr) / b_var, index=cov_valid.index, dtype=float)
            beta_est = beta_cov.reindex(active_tickers).fillna(1.0).clip(-1.00, 3.00)   # oil and defensive stocks can lie below zero
        elif "beta" in exposures.columns:
            beta_est = (1.0 + 0.30 * exposures["beta"].fillna(0.0)).clip(0.25, 2.25)
        else:
            beta_est = pd.Series(1.0, index=active_tickers, dtype=float)
    elif "beta" in exposures.columns:
        beta_est = (1.0 + 0.30 * exposures["beta"].fillna(0.0)).clip(0.25, 2.25)
    else:
        beta_est = pd.Series(1.0, index=active_tickers, dtype=float)

    z5 = latest_scores["alpha_5d"].reindex(active_tickers).fillna(0.0)
    z21 = latest_scores["alpha_21d"].reindex(active_tickers).fillna(0.0)
    z63 = latest_scores["alpha_63d"].reindex(active_tickers).fillna(0.0)
    z_comp = latest_scores["alpha_composite"].reindex(active_tickers).fillna(0.0)

    # Grinold-Kahn fundamental law active return forecasts: E[r_active(h)] = IC_shrunk(h) * (sigma_spec * sqrt(h)) * z_h
    # A shrunk IC below the floor is not turned into a forecast of the opposite sign: the signal is switched off.
    ic5 = max(float(ic_stats[5]["shrunk_ic"]), ic_floor)
    ic21 = max(float(ic_stats[21]["shrunk_ic"]), ic_floor)
    ic63 = max(float(ic_stats[63]["shrunk_ic"]), ic_floor)
    ic_comp = max(float(ic_stats["composite_21"]["shrunk_ic"]), ic_floor)

    exp_act_5d = ic5 * (spec_vol_d * np.sqrt(5.0)) * z5
    exp_act_21d = (
        0.65 * (ic21 * (spec_vol_d * np.sqrt(21.0)) * z21)
        + 0.35 * (ic_comp * (spec_vol_d * np.sqrt(21.0)) * z_comp)
    )
    exp_act_63d = ic63 * (spec_vol_d * np.sqrt(63.0)) * z63
    # The scores are centred on the equal-weighted universe. "Active" means against the index, whose own forecast is
    # not zero when its largest stocks carry a view: take it out, so that a positive number means "beats the index".
    index_w = b_lat.reindex(active_tickers).fillna(0.0)
    index_forecast = {h: float((index_w * x).sum()) for h, x in ((5, exp_act_5d), (21, exp_act_21d), (63, exp_act_63d))}
    exp_act_5d = exp_act_5d - index_forecast[5]
    exp_act_21d = exp_act_21d - index_forecast[21]
    exp_act_63d = exp_act_63d - index_forecast[63]
    # Annualized active return forecast consistent with monthly (21d) rebalance horizon blended with 63d persistence
    exp_act_ann = 0.70 * (exp_act_21d * (float(ANN_FACTOR) / 21.0)) + 0.30 * (exp_act_63d * (float(ANN_FACTOR) / 63.0))

    rf_latest = float(rf_annual.loc[:latest_date].iloc[-1]) if len(rf_annual.loc[:latest_date]) else 0.03
    sys_ann = rf_latest + beta_est * ASSUMED_ERP_ANNUAL
    sys_21d = (1.0 + sys_ann) ** (21.0 / float(ANN_FACTOR)) - 1.0
    exp_tot_21d = sys_21d + exp_act_21d
    exp_tot_ann = sys_ann + exp_act_ann

    fallback_cost = float(pd.to_numeric(latest_snap["sell_cost"], errors="coerce").median())
    if not np.isfinite(fallback_cost):
        fallback_cost = COMMISSION_RATE + DEFAULT_HALF_SPREAD
    buy_cost = latest_snap["buy_cost"].fillna(fallback_cost)
    sell_cost = latest_snap["sell_cost"].fillna(fallback_cost)
    ftt_rate = latest_snap["ftt_rate"].fillna(0.0)
    rt_cost_bps = (buy_cost + sell_cost) * 1e4
    net_edge_21d_bps = exp_act_21d * 1e4 - rt_cost_bps

    # Cross-model epistemic signal disagreement & 1-day alpha standard error for Ceria-Stubbs / Markowitz++ SOCP
    epistemic_cols = [
        c
        for c in (
            "ew_all",
            "fmom_all",
            "wf_cost_sdf_21d",
            "wf_imp_sdf_21d",
            "wf_rff_sdf_21d",
            "wf_ridge_21d",
            "wf_gbdt_21d",
            "wf_ipca_21d",
            "wf_rff_21d",
        )
        if c in latest_scores.columns
    ]
    z_models: Dict[str, pd.Series] = {}
    for c_ep in epistemic_cols:
        s_ep = pd.to_numeric(latest_scores[c_ep], errors="coerce").reindex(active_tickers)
        if int(s_ep.notna().sum()) >= 3:
            sd_ep = float(s_ep.std(ddof=0))
            if np.isfinite(sd_ep) and sd_ep > 1e-12:
                z_models[c_ep] = ((s_ep - float(s_ep.mean())) / sd_ep).clip(-3.5, 3.5)
    if len(z_models) >= 2:
        z_mat_ep = pd.DataFrame(z_models, index=active_tickers)
        n_mod_ep = z_mat_ep.notna().sum(axis=1)
        alpha_disagreement = z_mat_ep.std(axis=1, ddof=0).where(n_mod_ep >= 2, 0.50).fillna(0.50).clip(0.05, 3.0)
    else:
        alpha_disagreement = pd.Series(0.50, index=active_tickers, dtype=float)

    ic_se_21 = float(ic_stats[21]["ic_se"])
    if not np.isfinite(ic_se_21) or ic_se_21 <= 0.0:
        ic_se_21 = 0.015
    alpha_se_1d = (spec_vol_d / np.sqrt(21.0)) * np.sqrt(
        (0.50 * ic_se_21) ** 2 + (0.50 * ic21 * alpha_disagreement) ** 2
    )

    sleeve_cols_gp = [c for c in ("alpha_5d", "alpha_21d", "alpha_63d") if c in combs.columns]
    empirical_sleeve_decays = (
        GarleanuPedersenOptimizer.estimate_sleeve_decays(
            combs[sleeve_cols_gp],
            as_of=latest_date,
            universe=in_univ,
            prior_decays=HORIZON_DECAYS,
        )
        if len(sleeve_cols_gp) == 3
        else dict(HORIZON_DECAYS)
    )
    empirical_decay_matrix = (
        GarleanuPedersenOptimizer.estimate_sleeve_decay_matrix(
            combs[sleeve_cols_gp],
            as_of=latest_date,
            universe=in_univ,
            prior_decays=HORIZON_DECAYS,
        )
        if len(sleeve_cols_gp) == 3
        else None
    )

    # Causal 20-day median dollar ADV for Stage 7 execution micro-scheduling
    if "dollar_volume" in sub_panel.columns:
        dv_wide = sub_panel["dollar_volume"].unstack(level=1).reindex(columns=active_tickers)
        adv_20d = dv_wide.tail(20).median(axis=0).reindex(active_tickers).astype(float)
    else:
        adv_20d = pd.Series(np.nan, index=active_tickers, dtype=float)

    # Causal 21-day online Adaptive Conformal Alpha (Gibbs & Candès 2021) 80% active return intervals
    z_hist_wide = (
        combs["alpha_composite"]
        .loc[combs.index.get_level_values(0) <= latest_date]
        .unstack(level=1)
        .reindex(columns=active_tickers)
        .tail(320)
    )
    if latest_date not in z_hist_wide.index:
        z_hist_wide.loc[latest_date] = z_comp
        z_hist_wide = z_hist_wide.sort_index()
    ret_hist_wide = sub_panel["ret"].unstack(level=1).reindex(index=z_hist_wide.index, columns=active_tickers)
    ret_act_1d = ret_hist_wide.sub(ret_hist_wide.mean(axis=1), axis=0)
    vol_hist_21 = ret_act_1d.rolling(63, min_periods=15).std(ddof=1) * np.sqrt(21.0)
    cs_med_v21 = vol_hist_21.median(axis=1).fillna(float((spec_vol_d * np.sqrt(21.0)).median()))
    vol_hist_21 = vol_hist_21.T.fillna(cs_med_v21).T.fillna(0.05)
    # Today's row keeps the scale of every other row: the multiplier is a quantile of |outcome - forecast| / scale over
    # the matured rows, so it only fits the scale it was measured with. The risk model's specific volatility leaves the
    # factor bets out and is smaller than a stock's active volatility; a band built on it is narrower than its name.
    f_hist_21 = z_hist_wide.fillna(0.0) * float(ic_comp) * vol_hist_21
    f_hist_21.loc[latest_date] = exp_act_21d.reindex(active_tickers)

    fwd_21_wide = fwd_21.unstack(level=1).reindex(columns=active_tickers)
    fwd_21_act = fwd_21_wide.sub(fwd_21_wide.mean(axis=1), axis=0).reindex(index=f_hist_21.index)
    aci_cal = AdaptiveConformalAlpha(target_alpha=0.20, gamma_aci=0.02, horizon=21)
    aci_res = aci_cal.fit_predict(
        f_hist_21,
        realized_forward_returns=fwd_21_act,
        volatility=vol_hist_21,
        cost_hurdle=(rt_cost_bps / 1e4).reindex(active_tickers),
    )
    conf_low_21_pct = aci_res.lower.loc[latest_date].reindex(active_tickers) * 100.0
    conf_high_21_pct = aci_res.upper.loc[latest_date].reindex(active_tickers) * 100.0
    conf_hw_21_pct = aci_res.half_width.loc[latest_date].reindex(active_tickers) * 100.0
    conformal_diagnostics = {
        "target_coverage": 0.80,
        "effective_alpha": float(aci_res.effective_alpha.loc[latest_date]),
        "empirical_coverage": (
            float(aci_res.empirical_coverage.loc[latest_date])
            if np.isfinite(aci_res.empirical_coverage.loc[latest_date])
            else None
        ),
        "quantile_multiplier": float(aci_res.quantile_multiplier.loc[latest_date]),
    }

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
            "alpha_disagreement": alpha_disagreement,
            "alpha_se_1d_bps": alpha_se_1d * 1e4,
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
            "conformal_low_21d_pct": conf_low_21_pct,
            "conformal_high_21d_pct": conf_high_21_pct,
            "conformal_half_width_21d_pct": conf_hw_21_pct,
            "adv_20d": adv_20d,
        },
        index=pd.Index(active_tickers, name="ticker"),
    ).sort_values(["exp_active_21d_pct", "alpha_composite"], ascending=False)
    # Ranked by the 21-day forecast, then by the composite score (which decides the order when the calibrated
    # forecast is zero for every stock because no skill has been measured).
    forecast_table["rank"] = np.arange(1, len(forecast_table) + 1)

    # Multiple-testing factor evidence & honest net-of-cost factor zoo scorecard
    eval_cols = [
        "ew_all",
        "fmom_all",
        "wf_cost_sdf_21d",
        "wf_imp_sdf_21d",
        "wf_rff_sdf_21d",
        "wf_ridge_21d",
        "wf_gbdt_21d",
        "wf_ipca_21d",
        "wf_rff_21d",
        "alpha_composite",
    ]
    zoo_factors = pd.concat(
        [raw_factors, combs[[c for c in eval_cols if c in combs.columns and combs[c].notna().sum() >= 30]]],
        axis=1,
    )
    all_signs = {**signs, **{c: +1 for c in eval_cols}}
    all_holds = {**factor_bundle["holding_bars"], **{c: 21 for c in eval_cols}}

    # Per-(date, ticker) one-way cost in bps (commission + half-spread + half of purchase FTT per leg)
    one_way_bps = ((panel["buy_cost"] + panel["sell_cost"]) * 0.5 * 1e4).reindex(zoo_factors.index)
    one_way_bps = one_way_bps.groupby(level=1).ffill().fillna(5.0)

    controls = [c for c in TEXTBOOK_CONTROLS if c in zoo_factors.columns]
    labels_df = pd.DataFrame(index=zoo_factors.columns)
    labels_df["theme"] = [
        EQUITY_FACTORS[c].theme
        if c in EQUITY_FACTORS
        else (FINNHUB_FACTOR_META[c]["theme"] if c in FINNHUB_FACTOR_META else "combination")
        for c in zoo_factors.columns
    ]
    labels_df["origin"] = [
        EQUITY_FACTORS[c].origin
        if c in EQUITY_FACTORS
        else (FINNHUB_FACTOR_META[c]["origin"] if c in FINNHUB_FACTOR_META else "combination")
        for c in zoo_factors.columns
    ]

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

    # The out-of-sample history of the composite, read as the paper portfolio reads a live day
    history_evidence: Optional[Dict[str, Any]] = None
    if n_post_dates >= HISTORY_EVIDENCE_MIN_DAYS:
        try:
            history_evidence = replay_forecast_history(panel, combs, post_u, risk_bundle, ic21, ic_comp, latest_date)
        except Exception as exc:  # a diagnostic must not stop the run
            warnings.warn(f"The replay of the forecast history failed ({type(exc).__name__}: {exc}); the report omits it.")

    bundle = {
        "forecast_table": forecast_table,
        "ic_calibration": ic_stats,
        "ic_prior": ic_prior,
        "effective_ic_21d": ic_comp,
        "effective_ic_by_horizon": {"5": ic5, "21": ic21, "63": ic63, "composite_21": ic_comp},
        "empirical_sleeve_decays": empirical_sleeve_decays,
        "empirical_decay_matrix": empirical_decay_matrix,
        "conformal_diagnostics": conformal_diagnostics,
        "zoo_result": zoo_result,
        "ic_evidence": ic_evidence,
        "history_evidence": history_evidence,
        "trial_registry": registry,
    }
    # Standard errors between each composite forecast and zero (see ``forecast_t_ratio``)
    forecast_table["forecast_t"] = forecast_t_ratio(bundle).reindex(forecast_table.index)
    return bundle


def forecast_t_ratio(forecast_bundle: Dict[str, Any]) -> pd.Series:
    """
    How many standard errors each stock's composite forecast lies from zero.

    The forecast of a stock is ``IC x specific volatility x score``. Two things about it are uncertain: the IC,
    known only through its out-of-sample record, and the score, on which the combined models disagree. With the
    IC's posterior mean ``m`` (the IC the forecasts use) and standard deviation ``s`` (``sqrt(evidence weight) x
    standard error``, the precision-weighted update of ``_shrunk_oos_ic``), a score ``z`` and the cross-model
    standard deviation ``d`` of that score, the ratio is::

        t = m z / sqrt(z^2 s^2 + m^2 d^2)

    Its size can never exceed ``m / s``: no single forecast is more certain than the record of the signal that
    produced it. With no measured record (fewer than 15 dates) or an IC of zero the ratio is zero for every stock.
    """
    ftable: pd.DataFrame = forecast_bundle["forecast_table"]
    z = pd.to_numeric(ftable.get("alpha_composite"), errors="coerce").astype(float)
    if "alpha_disagreement" in ftable.columns:
        d = pd.to_numeric(ftable["alpha_disagreement"], errors="coerce").astype(float).fillna(0.50).clip(lower=0.05)
    else:
        d = pd.Series(0.50, index=ftable.index, dtype=float)
    stats = dict((forecast_bundle.get("ic_calibration") or {}).get("composite_21") or {})
    m = float(forecast_bundle.get("effective_ic_21d", 0.0) or 0.0)
    se = float(stats.get("ic_se", np.nan))
    w_ev = float(stats.get("evidence_weight", 0.0) or 0.0)
    if not np.isfinite(m) or m <= 0.0 or not np.isfinite(se) or se <= 0.0 or w_ev <= 0.0:
        return pd.Series(0.0, index=ftable.index, dtype=float)
    s_post = float(np.sqrt(w_ev) * se)
    denom = np.sqrt((z ** 2) * s_post ** 2 + (m ** 2) * (d ** 2))
    return (m * z / denom.replace(0.0, np.nan)).fillna(0.0)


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

    A ``CASH`` row (``CASH,1234.56`` in a shares CSV, ``"CASH": 1234.56`` / ``"cash": ...`` in JSON;
    also ``CASH_EUR`` / ``CASH_USD``) is the broker cash balance: the account NAV then is
    positions marked to market + cash, and that NAV replaces ``capital``. In a weights file the
    CASH row is a cash weight. The returned shares carry ``attrs['cash_balance']``,
    ``attrs['holdings_value']`` and ``attrs['capital_source']``. Excel exports with a UTF-8 BOM or
    ``;`` separators and decimal commas are accepted.
    """
    tickers = pd.Index(prices.index.astype(str), name="ticker")
    zero_shares = pd.Series(0.0, index=tickers, dtype=float)
    zero_weights = pd.Series(0.0, index=tickers, dtype=float)
    if not holdings_path:
        zero_shares.attrs.update({"cash_balance": None, "holdings_value": 0.0, "capital_source": "--capital"})
        return zero_shares, zero_weights, float(capital)

    path = Path(holdings_path)
    if not path.is_file():
        raise FileNotFoundError(f"Holdings file not found: {holdings_path}")

    def _is_cash(key: Any) -> bool:
        return str(key).strip().upper() in CASH_TICKERS

    csv_prices: Optional[pd.Series] = None
    cash_balance: Optional[float] = None
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, Mapping):
            raise ValueError("JSON holdings must be a {ticker: shares_or_weight} object.")
        data = dict(data)
        for c_key in [k for k in data if _is_cash(k)]:
            cash_balance = (cash_balance or 0.0) + float(data.pop(c_key))
        if "weights" in data and isinstance(data["weights"], Mapping):
            sub_cash = [float(v) for k, v in data["weights"].items() if _is_cash(k)]
            if sub_cash:
                cash_balance = (cash_balance or 0.0) + float(sum(sub_cash))
            raw = pd.Series({str(k).strip().upper(): float(v) for k, v in data["weights"].items() if not _is_cash(k)}, dtype=float)
            df = pd.DataFrame({"weight": raw})
        elif "shares" in data and isinstance(data["shares"], Mapping):
            sub_cash = [float(v) for k, v in data["shares"].items() if _is_cash(k)]
            if sub_cash:
                cash_balance = (cash_balance or 0.0) + float(sum(sub_cash))
            raw = pd.Series({str(k).strip().upper(): float(v) for k, v in data["shares"].items() if not _is_cash(k)}, dtype=float)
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
            if is_weights and cash_balance is not None and cash_balance > 1.0:
                cash_balance = cash_balance / float(capital) if capital > 0 else 0.0
    else:
        # Excel in many European locales exports ';'-separated CSVs with decimal commas.
        # Sniff the header line instead of waiting for the ',' parse to fail.
        header_line = ""
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                header_line = line
                break
        semicolons = ";" in header_line and "," not in header_line
        tab = pd.read_csv(path, encoding="utf-8-sig", sep=";" if semicolons else ",", dtype=str)
        # 12.345,67 in a file with semicolons, unless its numbers are plainly written with a decimal point (150.25)
        body = path.read_text(encoding="utf-8-sig")
        comma = semicolons and not re.search(r";\s*[+-]?\d+\.(\d{1,2}|\d{4,})\s*(;|$)", body, flags=re.MULTILINE)

        def _numbers(column: str, rows: pd.DataFrame) -> pd.Series:
            """Numbers of a column; an empty cell is missing, one that cannot be read is an error and never a zero."""
            values = {}
            for label, cell in rows[column].items():
                text = "" if pd.isna(cell) else str(cell).strip()
                try:
                    values[label] = parse_number(text, comma) if text else float("nan")
                except ValueError as exc:
                    raise ValueError(f"{path}: {rows.at[label, '__ticker']}, column {column}: {exc}") from None
            return pd.Series(values, index=rows.index, dtype=float)

        cols_lower = {c.strip().lower(): c for c in tab.columns}
        t_col = cols_lower.get("ticker") or cols_lower.get("symbol") or tab.columns[0]
        tab["__ticker"] = tab[t_col].astype(str).str.strip().str.upper()
        tab = tab[~tab["__ticker"].isin(["", "NAN"])]
        cash_rows = tab[tab["__ticker"].isin(CASH_TICKERS)]
        tab = tab[~tab["__ticker"].isin(CASH_TICKERS)]
        if not cash_rows.empty:
            amounts = pd.DataFrame(
                {
                    k: _numbers(cols_lower[k], cash_rows)
                    for k in ("cash", "amount", "value", "market_value", "shares", "quantity", "weight", "weights")
                    if k in cols_lower
                }
            )
            found = amounts.bfill(axis=1).iloc[:, 0] if amounts.shape[1] else pd.Series(np.nan, index=cash_rows.index)
            if found.isna().any():
                raise ValueError(f"{path}: the CASH row has no amount.")
            cash_balance = float(found.sum())
        by_name = tab["__ticker"].to_numpy()
        if "price" in cols_lower:
            csv_prices = _numbers(cols_lower["price"], tab).groupby(by_name).last()
        # One row per purchase is common in a broker's list: rows of one stock are added up
        if "shares" in cols_lower or "quantity" in cols_lower:
            s_col = cols_lower.get("shares") or cols_lower["quantity"]
            df = pd.DataFrame({"shares": _numbers(s_col, tab).fillna(0.0).groupby(by_name).sum()})
        elif "weight" in cols_lower or "weights" in cols_lower:
            w_col = cols_lower.get("weight") or cols_lower["weights"]
            df = pd.DataFrame({"weight": _numbers(w_col, tab).fillna(0.0).groupby(by_name).sum()})
        else:
            raise ValueError("Holdings CSV must contain a 'shares' (or 'quantity') or 'weight' column.")
        df.index = df.index.astype(str)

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
        net_val = float(mkt_val.sum())
        use_file_nav = (
            cash_balance is not None
            and (net_val + float(cash_balance)) > 0.0
            and (gross_val + abs(float(cash_balance))) > 0.0
        )
        if use_file_nav:
            # The file describes the whole account: NAV = marked-to-market positions + broker cash balance
            eff_cap = net_val + float(cash_balance)
            eff_cash_attr: Optional[float] = float(cash_balance)
            cap_src = "holdings file (positions + CASH row)"
        else:
            eff_cap = max(float(capital), gross_val) if gross_val > 0.0 else float(capital)
            eff_cash_attr = None
            cap_src = "--capital" if eff_cap == float(capital) else "holdings market value (exceeds --capital)"
        w = mkt_val / eff_cap if eff_cap > 0.0 else pd.Series(0.0, index=all_idx, dtype=float)
        sh.attrs["resolved_prices"] = px_all.to_dict()
        sh.attrs["cash_balance"] = eff_cash_attr
        sh.attrs["holdings_value"] = net_val
        sh.attrs["capital_source"] = cap_src
        return sh, w, eff_cap

    w = df["weight"].reindex(all_idx).fillna(0.0).astype(float)
    sh = np.trunc((w * float(capital)) / px_all.where(px_all > 0.0)).fillna(0.0)
    holdings_val = float((sh * px_all.where(px_all > 0.0)).fillna(0.0).sum())
    if cash_balance is not None and float(capital) > 0.0:
        if float(cash_balance) > 1.0:
            cash_dollars = float(cash_balance)
            eff_cap_w = holdings_val + cash_dollars
            cap_src_w = "holdings file (weight positions + CASH amount)"
        else:
            tot_w = float(w.sum()) + float(cash_balance)
            eff_cap_w = tot_w * float(capital) if tot_w > 0.0 else float(capital)
            cash_dollars = eff_cap_w - holdings_val
            cap_src_w = "holdings file (weights + CASH weight)" if abs(tot_w - 1.0) > 1e-4 else "--capital"
        w_eff = ((sh * px_all.where(px_all > 0.0)).fillna(0.0) / eff_cap_w) if eff_cap_w > 0.0 else w
        sh.attrs["resolved_prices"] = px_all.to_dict()
        sh.attrs["cash_balance"] = cash_dollars
        sh.attrs["holdings_value"] = holdings_val
        sh.attrs["capital_source"] = cap_src_w
        return sh, w_eff, eff_cap_w
    sh.attrs["resolved_prices"] = px_all.to_dict()
    sh.attrs["cash_balance"] = None
    sh.attrs["holdings_value"] = holdings_val
    sh.attrs["capital_source"] = "--capital"
    return sh, w, float(capital)


def _euler_decompose_fallback(
    weights_vec: np.ndarray,
    cov_mat: np.ndarray,
    tickers: Sequence[str],
) -> pd.Series:
    """Exact Euler percentage risk contributions ``100 * (h_i * (Sigma h)_i) / (h' Sigma h)``."""
    var_tot = float(weights_vec @ cov_mat @ weights_vec)
    if var_tot <= 1e-18:
        return pd.Series(0.0, index=tickers, dtype=float)
    rc = (weights_vec * (cov_mat @ weights_vec)) / var_tot * 100.0
    return pd.Series(rc, index=tickers, dtype=float)


def apply_max_names(
    weights: pd.Series,
    max_names: Optional[int],
    scores: Optional[pd.Series] = None,
    benchmark: Optional[pd.Series] = None,
) -> Tuple[pd.Series, List[str]]:
    """
    Keep only the ``max_names`` highest-priority positions and renormalise (cardinality cap for small accounts).

    Long and short books are capped and rescaled separately (``ceil(N/2)`` longs and ``floor(N/2)``
    shorts when both exist) so the long/short gross exposures and dollar neutrality are preserved.
    When ``benchmark`` is provided (benchmark-relative mandates), positive-alpha active overweights
    take priority over passive negative-alpha benchmark-anchoring underweights, and standalone
    redistribution caps negative-alpha underweights at their benchmark weight.
    """
    w = weights.astype(float).copy()
    if max_names is None:
        return w, []
    if isinstance(max_names, bool) or int(max_names) < 1:
        raise ValueError(f"max_names must be an integer >= 1 when specified, got {max_names!r}.")
    n_cap = int(max_names)
    live = w[w.abs() > 1e-8]
    longs, shorts = live[live > 0.0], live[live < 0.0]
    if len(longs) and len(shorts) and n_cap < 2:
        raise ValueError("max_names must be >= 2 for long-short / dollar-neutral portfolios.")
    if len(live) <= n_cap:
        return w, []
    score_s = scores.reindex(w.index).fillna(0.0).astype(float) if scores is not None else pd.Series(0.0, index=w.index)
    tie = score_s * 1e-9
    if len(longs) and len(shorts):
        n_long = min(len(longs), int(np.ceil(n_cap / 2.0)))
        n_short = min(len(shorts), n_cap - n_long)
        n_long = min(len(longs), n_cap - n_short)
    else:
        n_long, n_short = min(len(longs), n_cap), min(len(shorts), n_cap)
    if benchmark is not None and len(longs):
        bench_l = benchmark.reindex(longs.index).fillna(0.0).astype(float)
        sc_l = score_s.reindex(longs.index)
        act_l = longs - bench_l
        is_pos_ow = (act_l > 1e-6) & (sc_l >= 0.0)
        long_key = pd.Series(
            np.where(is_pos_ow, 10.0 + act_l + 0.1 * longs, longs + 0.05 * sc_l),
            index=longs.index,
            dtype=float,
        ) + tie.reindex(longs.index)
        keep_long = list(long_key.sort_values(ascending=False).index[:n_long])
    else:
        keep_long = list((longs + tie.reindex(longs.index)).sort_values(ascending=False).index[:n_long])
    keep_short = list((shorts.abs() - tie.reindex(shorts.index)).sort_values(ascending=False).index[:n_short])
    keep = set(keep_long) | set(keep_short)
    dropped = [t for t in live.index if t not in keep]
    long_sum, short_sum = float(longs.sum()), float(shorts.sum())
    w.loc[[t for t in w.index if t not in keep]] = 0.0
    kept_long_sum = float(w[w > 0.0].sum())
    kept_short_sum = float(w[w < 0.0].sum())
    if kept_long_sum > 1e-12:
        if benchmark is not None and scores is not None:
            kept_idx = w[w > 0.0].index
            bench_k = benchmark.reindex(kept_idx).fillna(0.0).astype(float)
            sc_k = score_s.reindex(kept_idx)
            cap_at_bench = (sc_k < 0.0) & (w.loc[kept_idx] <= bench_k + 1e-8)
            free_idx = kept_idx[~cap_at_bench]
            capped_idx = kept_idx[cap_at_bench]
            if len(free_idx) > 0 and len(capped_idx) > 0:
                rem = long_sum - float(w.loc[capped_idx].sum())
                free_sum = float(w.loc[free_idx].sum())
                if free_sum > 1e-12 and rem > 0.0:
                    w.loc[free_idx] *= rem / free_sum
                else:
                    w[w > 0.0] *= long_sum / kept_long_sum
            else:
                w[w > 0.0] *= long_sum / kept_long_sum
        else:
            w[w > 0.0] *= long_sum / kept_long_sum
    if kept_short_sum < -1e-12:
        w[w < 0.0] *= short_sum / kept_short_sum
    return w, dropped


def construct_optimal_portfolios(
    panel: pd.DataFrame,
    forecast_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    market: EquityMarket,
    latest_date: pd.Timestamp,
    portfolio_mode: str = "benchmark_relative",
    primary_optimizer: str = "garleanu_pedersen",
    current_weights: Optional[pd.Series] = None,
    max_names: Optional[int] = None,
    capital: Optional[float] = None,
    fractional: bool = False,
    current_shares: Optional[pd.Series] = None,
    long_only_guard: str = "evidence",
    tax_lots_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Construct optimal portfolios using BOTH ``ConstrainedMeanVarianceOptimizer`` and ``GarleanuPedersenOptimizer``.

    Expected return vectors are passed directly in **1-day active return units**
    (``mu_1d = E[R_active, 21d] / 21``, ``ic=None``) so that all three terms of the
    Markowitz/Gârleanu-Pedersen objective — 1-day expected return ``mu_1d' w``,
    1-day variance ``gamma * x' Sigma_1d x``, and amortized transaction/FTT cost
    ``(c / H)' |Delta w|`` — share an exact common 1-day time unit.
    """
    if portfolio_mode not in ("long_only", "benchmark_relative", "market_neutral"):
        raise ValueError("portfolio_mode must be 'long_only', 'benchmark_relative', or 'market_neutral'.")
    if primary_optimizer not in ("garleanu_pedersen", "constrained_mvo"):
        raise ValueError("primary_optimizer must be 'garleanu_pedersen' or 'constrained_mvo'.")
    if long_only_guard not in LONG_ONLY_GUARD_CHOICES:
        raise ValueError(f"long_only_guard must be one of {LONG_ONLY_GUARD_CHOICES}, got {long_only_guard!r}.")
    if max_names is not None:
        if isinstance(max_names, bool) or int(max_names) < 1:
            raise ValueError(f"max_names must be an integer >= 1 when specified, got {max_names!r}.")
        if portfolio_mode == "market_neutral" and int(max_names) < 2:
            raise ValueError("max_names must be >= 2 for market_neutral (dollar-neutral long/short) portfolios.")

    ftable: pd.DataFrame = forecast_bundle["forecast_table"]
    tickers = sorted(ftable.index.astype(str))
    n_assets = len(tickers)
    risk_model: FactorRiskModel = risk_bundle["risk_model"]
    regime_scalar = float(risk_bundle["regime_scalar"])
    eff_ic_21d = float(np.clip(forecast_bundle["effective_ic_21d"], 0.0, 0.10))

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

    # Cap-weighted benchmark: the median for a stock without a market cap, equal weights when under half have one
    bench_w = benchmark_weights_from_caps(ftable["mkt_cap_bn"].reindex(tickers).astype(float))

    buy_cost_s = (ftable["buy_cost_bps"].reindex(tickers) / 1e4).astype(float)
    sell_cost_s = (ftable["sell_cost_bps"].reindex(tickers) / 1e4).astype(float)

    sector_s = ftable["sector"].reindex(tickers)
    country_s = ftable["country"].reindex(tickers)
    multi_country = market.calendar_min_share is not None and int(country_s.nunique()) > 1

    has_existing_holdings = bool(current_weights is not None and float(current_weights.abs().sum()) > 1e-8)
    # On Day-1 initial cash entry in long/benchmark mandates, amortize one-time purchase FTT over a 63d core
    # holding horizon (rather than disabling buy_cost with prev_w=None) so 40 bps French / 20 bps Italian &
    # Spanish FTT is priced directly into initial stock selection.
    eff_holding_period = 21 if (has_existing_holdings or portfolio_mode == "market_neutral") else 63
    prev_w: Optional[pd.Series]
    if has_existing_holdings:
        prev_w = current_weights
    elif portfolio_mode in ("long_only", "benchmark_relative"):
        prev_w = pd.Series(0.0, index=tickers, dtype=float)
    else:
        prev_w = None

    # Exact 1-day expected active return vectors calibrated with specific volatility & 1/sqrt(21) horizon scaling
    mu_1d_comp = (ftable["exp_active_21d_pct"].reindex(tickers).astype(float) / 100.0) / 21.0
    spec_vol_1d = (ftable["spec_vol_ann_pct"].reindex(tickers).astype(float) / 100.0) / np.sqrt(float(ANN_FACTOR))
    unit_scale_1d = (eff_ic_21d / np.sqrt(21.0)) * spec_vol_1d
    alpha_scores = ftable["alpha_composite"].reindex(tickers).astype(float) if "alpha_composite" in ftable else mu_1d_comp

    # Cross-model epistemic alpha standard error (1-day decimal units) for Ceria-Stubbs (2006) / Markowitz++ (2024)
    # net-zero ellipsoidal alpha-uncertainty SOCP regularization, plus causal Empirical-Bayes AR(1) sleeve decays.
    eff_sleeve_decays = dict(forecast_bundle.get("empirical_sleeve_decays") or HORIZON_DECAYS)
    eff_decay_matrix = forecast_bundle.get("empirical_decay_matrix")
    alpha_se_s: Optional[pd.Series] = None
    if "alpha_se_1d_bps" in ftable.columns:
        cand_se = (pd.to_numeric(ftable["alpha_se_1d_bps"], errors="coerce").reindex(tickers) / 1e4).clip(lower=0.0)
        if cand_se.notna().any() and float(cand_se.max()) > 0.0:
            # A stock without a standard error gets the largest known one: zero would call its forecast certain
            alpha_se_s = cand_se.fillna(float(cand_se.max()))
    alpha_unc_kappa = (0.35 / max(regime_scalar, 0.55)) if alpha_se_s is not None else 0.0

    # Configure mandate constraints (ic=None because signals are calibrated 1-day expected active returns)
    common_kwargs: Dict[str, Any] = {
        "risk_model": risk_model,
        "ic": None,
        "buy_cost": buy_cost_s,
        "sell_cost": sell_cost_s,
        "holding_period": eff_holding_period,
        "alpha_uncertainty": alpha_unc_kappa,
        "alpha_se": alpha_se_s,
        "net_zero_uncertainty": True,
        "on_infeasible": "relax",
    }

    base_asset_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    unaffordable_whole_share: List[str] = []
    sh_curr_map = current_shares.reindex(tickers).fillna(0.0).astype(float) if current_shares is not None else pd.Series(0.0, index=tickers)
    w_curr_map = current_weights.reindex(tickers).fillna(0.0).astype(float) if current_weights is not None else pd.Series(0.0, index=tickers)

    if portfolio_mode == "benchmark_relative":
        max_act = max(0.035, min(0.08, 1.5 / float(n_assets))) * (0.75 + 0.25 * regime_scalar)
        te_cap = 0.045 * regime_scalar
        max_w_bm = min(1.0, max(0.25, float(bench_w.max()) + max_act + 0.01))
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
            "max_weight": max_w_bm,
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
        # The style-beta band is set below (``_reachable_beta_band``), once the per-name bounds are known.
        # Penalize active benchmark-relative variance (active_risk=True) while keeping absolute group/style bounds
        # (relative=False) so long_only pursues genuine cross-sectional alpha convictions rather than degenerating
        # into a low-beta global-minimum-variance basket of negative-alpha defensive stocks.
        mandate_kwargs = {
            "risk_aversion": 2.5 / regime_scalar,
            "benchmark": bench_w,
            "active_risk": True,
            "relative": False,
            "min_weight": 0.0,
            "max_weight": max_w,
            "budget": 1.0,
            "fully_invested": True,
            "dollar_neutral": False,
            "groups": groups,
            "group_bounds": group_bounds,
            "factor_bounds": None,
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

    # Whole-share small-account affordability filter: when fractional=False and 1 single share of an unheld stock
    # costs > max(max_weight, 20%) of account capital (e.g. ASML €1,295 or ARGX €1,067 on a €2,500 account),
    # exclude it up front so it cannot waste --max-names slots and round down to 0 whole shares in Stage 7.
    if (
        portfolio_mode in ("long_only", "benchmark_relative")
        and not fractional
        and capital is not None
        and np.isfinite(float(capital))
        and float(capital) > 0.0
        and "price" in ftable.columns
    ):
        px_s = pd.to_numeric(ftable["price"], errors="coerce").reindex(tickers)
        one_sh_cost = px_s * (1.0 + buy_cost_s.fillna(0.0))
        max_single_sh_budget = max(float(mandate_kwargs["max_weight"]), 0.20) * float(capital)
        cand_unaff = [
            t
            for t in tickers
            if np.isfinite(one_sh_cost.loc[t])
            and float(one_sh_cost.loc[t]) > max_single_sh_budget + 1e-9
            and abs(float(sh_curr_map.loc[t])) <= 1e-9
            and abs(float(w_curr_map.loc[t])) <= 1e-8
        ]
        min_pool_needed = max((int(max_names) + 2) if max_names else 8, 8)
        n_left = n_assets - len(cand_unaff)
        if cand_unaff and n_left >= min_pool_needed:
            unaffordable_whole_share = sorted(cand_unaff)
            for t in unaffordable_whole_share:
                base_asset_bounds[t] = (0.0, 0.0)
            # The names that are left must be able to take the whole account, with some room
            mandate_kwargs["max_weight"] = max(float(mandate_kwargs["max_weight"]), min(0.20, 1.30 / float(n_left)))

    # Long-only guard: open no new position in a stock the forecasts mark down, as long as the stocks left have
    # ample room across names, sectors and countries. Which stocks count as marked down is ``long_only_guard``:
    # "evidence" needs a forecast below zero by more than LONG_ONLY_GUARD_SE standard errors, "sign" any negative
    # forecast or score, "off" none (see LONG_ONLY_GUARD_CHOICES).
    guard_info: Dict[str, Any] = {}
    if portfolio_mode == "long_only":
        ub_lo = float(mandate_kwargs["max_weight"])
        mu_arr = mu_1d_comp.reindex(tickers).astype(float)
        score_arr = alpha_scores.reindex(tickers).astype(float)
        t_ratio = forecast_t_ratio(forecast_bundle).reindex(tickers).fillna(0.0)
        if long_only_guard == "sign":
            marked_down = (mu_arr <= 0.0) | (score_arr <= 0.0)
        elif long_only_guard == "evidence":
            marked_down = t_ratio < -LONG_ONLY_GUARD_SE
        else:
            marked_down = pd.Series(False, index=tickers)
        marked_down = marked_down.reindex(tickers).fillna(False).astype(bool)
        eligible_pos = [t for t in tickers if t not in base_asset_bounds and not bool(marked_down.loc[t])]
        min_pos_names = max((int(max_names) + 2) if max_names else 8, int(np.ceil(1.30 / max(ub_lo, 1e-6))))
        pos_sec_n = int(sector_s.reindex(eligible_pos).nunique()) if eligible_pos else 0
        pos_cty_n = int(country_s.reindex(eligible_pos).nunique()) if (multi_country and eligible_pos) else 3
        room = len(eligible_pos) >= min_pos_names and pos_sec_n >= 4 and pos_cty_n >= (3 if multi_country else 1)
        barred: List[str] = []
        if room and long_only_guard != "off":
            for t in tickers:
                if t in base_asset_bounds:
                    continue
                if bool(marked_down.loc[t]) and abs(float(w_curr_map.loc[t])) <= 1e-8:
                    base_asset_bounds[t] = (0.0, 0.0)
                    barred.append(t)
        guard_info = {
            "rule": long_only_guard,
            "se_multiple": float(LONG_ONLY_GUARD_SE) if long_only_guard == "evidence" else None,
            "lowest_t_ratio": float(t_ratio.min()) if len(t_ratio) else None,
            "n_marked_down": int(marked_down.sum()),
            "barred": sorted(barred),
            "n_barred": len(barred),
            "n_universe": int(n_assets),
            "applied": bool(room and long_only_guard != "off"),
            "barred_benchmark_weight": float(bench_w.reindex(barred).sum()) if barred else 0.0,
        }

    init_bounds_arg = base_asset_bounds if base_asset_bounds else None

    # Long-only: a limit on the style beta that the caps in force can actually meet. The exposures are
    # standardized on the cap-weighted universe, so the benchmark sits at 0; a portfolio capped at
    # ``max_weight`` per name cannot hold a concentrated benchmark (seven US mega caps are over 60% of a
    # 50-stock universe) and may be unable to come within +/-0.25 of it. A limit that cannot be met is
    # relaxed by the optimizer by the smallest amount first, which fixes the whole portfolio at the corner
    # nearest to the limit and leaves the forecasts no say. The band is therefore widened just enough to
    # hold +/-0.25 around the exposure of the no-view portfolio (smallest active risk under the same caps).
    neutral_info: Dict[str, Any] = {}
    exp_beta = (
        risk_bundle["exposures_latest"]["beta"].reindex(tickers).fillna(0.0).astype(float)
        if "beta" in risk_bundle["exposures_latest"].columns
        else None
    )

    def _no_view_portfolio(bounds_now: Optional[Dict[str, Any]], mandate_now: Dict[str, Any]) -> Optional[pd.Series]:
        try:
            plain = {k: v for k, v in mandate_now.items() if k != "factor_bounds"}
            plain["risk_aversion"] = 1.0
            ref_opt = ConstrainedMeanVarianceOptimizer(
                risk_model=risk_model, ic=None, on_infeasible="relax", asset_bounds=bounds_now, **plain
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ref_opt.fit(ret_wide)
                return ref_opt.transform(signals=None, current_weights=None).reindex(tickers).fillna(0.0)
        except Exception:
            return None

    def _reachable_beta_band(
        bounds_now: Optional[Dict[str, Any]], mandate_now: Dict[str, Any], half_width: float = 0.25
    ) -> Tuple[Optional[Dict[str, Tuple[float, float]]], Optional[pd.Series]]:
        if exp_beta is None or "beta" not in risk_bundle["style_columns"]:
            return None, None
        w_ref = _no_view_portfolio(bounds_now, mandate_now)
        if w_ref is None:
            return {"beta": (-half_width, half_width)}, None
        beta_ref = float(exp_beta.to_numpy(dtype=float) @ w_ref.to_numpy(dtype=float))
        band = (min(-half_width, beta_ref - half_width), max(half_width, beta_ref + half_width))
        return {"beta": band}, w_ref

    if portfolio_mode == "long_only":
        lo_band, w_no_view = _reachable_beta_band(init_bounds_arg, mandate_kwargs)
        mandate_kwargs["factor_bounds"] = lo_band
        if w_no_view is not None and lo_band is not None:
            neutral_info = {
                "weights": w_no_view,
                "beta_exposure": float(exp_beta.to_numpy(dtype=float) @ w_no_view.to_numpy(dtype=float)),
                "beta_band": tuple(float(v) for v in lo_band["beta"]),
                "band_widened": bool(lo_band["beta"] != (-0.25, 0.25)),
            }

    # 1. Static Single-Period Tax- & Alpha-Uncertainty-Aware Conic MVO
    cmvo = ConstrainedMeanVarianceOptimizer(
        turnover_penalty=0.0005,
        asset_bounds=init_bounds_arg,
        **common_kwargs,
        **mandate_kwargs,
    )
    cmvo.fit(ret_wide)
    w_cmvo = cmvo.transform(signals=mu_1d_comp, current_weights=prev_w).reindex(tickers).fillna(0.0)

    # 2. Multi-Period Dynamic Gârleanu-Pedersen (2013) Aim-Portfolio Optimizer (with Empirical-Bayes AR(1) sleeve decays)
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
        alpha_decay=float(eff_sleeve_decays.get("alpha_21d", 0.12)),
        discount_factor=0.99,
        sleeve_decays=eff_sleeve_decays,
        decay_matrix=eff_decay_matrix,
        asset_bounds=init_bounds_arg,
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
    w_uncapped = w_target.copy()
    w_cand, max_names_dropped = apply_max_names(
        w_target,
        max_names,
        scores=alpha_scores,
        benchmark=bench_w if portfolio_mode == "benchmark_relative" else None,
    )
    active_tax_bounds = init_bounds_arg
    active_tax_mandate = dict(mandate_kwargs)
    if max_names_dropped:
        kept_set = set(w_cand[w_cand.abs() > 1e-8].index)
        n_kept = max(1, len(kept_set))
        mandate_kwargs_cap = dict(mandate_kwargs)
        budget_val = float(mandate_kwargs_cap.get("budget", 1.0))
        if portfolio_mode == "market_neutral":
            n_side = max(1, n_kept // 2)
            eff_ls = max(float(mandate_kwargs_cap["max_weight"]), min(0.50, 1.6 * (0.5 * budget_val) / float(n_side)))
            mandate_kwargs_cap["max_weight"] = eff_ls
            mandate_kwargs_cap["min_weight"] = -eff_ls
        else:
            eff_ub = max(float(mandate_kwargs_cap["max_weight"]), min(1.0, 1.6 * budget_val / float(n_kept)))
            mandate_kwargs_cap["max_weight"] = eff_ub
        cap_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = {
            **base_asset_bounds,
            **{t: (0.0, 0.0) for t in tickers if t not in kept_set},
        }
        if portfolio_mode == "long_only":
            cap_band, _ = _reachable_beta_band(cap_bounds, mandate_kwargs_cap)
            mandate_kwargs_cap["factor_bounds"] = cap_band
        if portfolio_mode == "benchmark_relative":
            ub_def = float(mandate_kwargs_cap["max_weight"])
            neg_under = [
                t
                for t in kept_set
                if (float(mu_1d_comp.loc[t]) < 0.0 or float(alpha_scores.loc[t]) < 0.0)
                and float(w_uncapped.loc[t]) <= float(bench_w.loc[t]) + 1e-6
            ]
            cap_sum = sum(float(bench_w.loc[t]) if t in set(neg_under) else ub_def for t in kept_set)
            if neg_under and cap_sum >= 1.02 * budget_val:
                for t in neg_under:
                    cap_bounds[t] = (0.0, float(bench_w.loc[t]))
        active_tax_bounds = cap_bounds
        active_tax_mandate = dict(mandate_kwargs_cap)
        try:
            if primary_optimizer == "garleanu_pedersen":
                gp_cap = GarleanuPedersenOptimizer(
                    tcost_aversion=6.0,
                    alpha_decay=float(eff_sleeve_decays.get("alpha_21d", 0.12)),
                    discount_factor=0.99,
                    sleeve_decays=eff_sleeve_decays,
                    decay_matrix=eff_decay_matrix,
                    asset_bounds=cap_bounds,
                    **common_kwargs,
                    **mandate_kwargs_cap,
                )
                gp_cap.fit(ret_wide)
                w_target = gp_cap.transform(signals=gp_signals, current_weights=prev_w).reindex(tickers).fillna(0.0)
                w_gp = w_target
                w_aim = (
                    gp_cap.aim_weights_.reindex(tickers).fillna(0.0)
                    if gp_cap.aim_weights_ is not None
                    else w_gp.copy()
                )
                primary_diag = dict(gp_cap.diagnostics_)
            else:
                cmvo_cap = ConstrainedMeanVarianceOptimizer(
                    turnover_penalty=0.0005,
                    asset_bounds=cap_bounds,
                    **common_kwargs,
                    **mandate_kwargs_cap,
                )
                cmvo_cap.fit(ret_wide)
                w_target = cmvo_cap.transform(signals=mu_1d_comp, current_weights=prev_w).reindex(tickers).fillna(0.0)
                w_cmvo = w_target
                primary_diag = dict(cmvo_cap.diagnostics_)
        except Exception:
            w_target = w_cand
    else:
        w_target = w_cand

    # 3. Optional Two-Pass Convex Tax-Lot & 30-Day Wash-Sale Portfolio Optimization (--tax-lots)
    w_tax: Optional[pd.Series] = None
    tax_lot_trades = pd.DataFrame()
    tax_summary: Optional[Dict[str, Any]] = None
    if tax_lots_path is not None and portfolio_mode in ("long_only", "benchmark_relative"):
        tax_opt = TaxAwarePortfolioOptimizer(
            turnover_penalty=0.0005,
            tax_aversion=1.0,
            asset_bounds=active_tax_bounds,
            **common_kwargs,
            **active_tax_mandate,
        )
        tax_opt.fit(ret_wide)
        w_tax = (
            tax_opt.optimize_with_lots(
                signals=mu_1d_comp,
                tax_lots=tax_lots_path,
                prices=ftable["price"].reindex(tickers),
                as_of=latest_date,
                capital=capital,
            )
            .reindex(tickers)
            .fillna(0.0)
        )
        tax_lot_trades = tax_opt.lot_trades_.copy()
        tax_summary = dict(tax_opt.tax_summary_)
        w_target = w_tax

    # Exact ex-ante risk & expected return metrics under FactorRiskModel covariance
    cov_mat = risk_bundle["cov_latest"].reindex(index=tickers, columns=tickers).fillna(0.0).to_numpy(dtype=float)
    w_arr = w_target.to_numpy(dtype=float)
    has_bench_ref = portfolio_mode in ("benchmark_relative", "long_only")
    b_arr = bench_w.to_numpy(dtype=float) if has_bench_ref else np.zeros(n_assets)
    act_arr = w_arr - b_arr
    pred_vol_ann = float(np.sqrt(max(float(w_arr @ cov_mat @ w_arr), 0.0) * float(ANN_FACTOR)))
    pred_te_ann = float(np.sqrt(max(float(act_arr @ cov_mat @ act_arr), 0.0) * float(ANN_FACTOR)))
    # Expected active return against the cap-weighted benchmark: the active weights (w - b) times the forecasts,
    # which are relative to the benchmark. A market-neutral book has no benchmark and uses its weights.
    exp_port_active_21d_pct = float(np.dot(act_arr, ftable["exp_active_21d_pct"].reindex(tickers).fillna(0.0)))
    exp_port_active_ann_pct = float(np.dot(act_arr, ftable["exp_active_ann_pct"].reindex(tickers).fillna(0.0)))

    # Exact Euler Risk & Systematic/Specific Variance Attribution (FactorRiskModel.decompose)
    try:
        total_decomp = risk_model.decompose(w_target, latest_date, benchmark=None)
        euler_total_pct = total_decomp["asset_contribution"].reindex(tickers, fill_value=0.0) * 100.0
        total_group_pct = {k: float(v) * 100.0 for k, v in total_decomp["group_contribution"].items()}
        total_factor_contrib_pct = total_decomp["factor_contribution"] * 100.0
    except ValueError:
        euler_total_pct = _euler_decompose_fallback(w_arr, cov_mat, tickers)
        total_group_pct = {"factor": 100.0, "specific": 0.0}
        total_factor_contrib_pct = pd.Series(dtype=float)

    can_decomp_active = has_bench_ref and float(np.abs(act_arr).sum()) > 1e-9
    if can_decomp_active:
        try:
            active_decomp = risk_model.decompose(w_target, latest_date, benchmark=bench_w)
            euler_active_pct = active_decomp["asset_contribution"].reindex(tickers, fill_value=0.0) * 100.0
            active_group_pct = {k: float(v) * 100.0 for k, v in active_decomp["group_contribution"].items()}
            active_factor_contrib_pct = active_decomp["factor_contribution"] * 100.0
        except ValueError:
            euler_active_pct = _euler_decompose_fallback(act_arr, cov_mat, tickers)
            active_group_pct = dict(total_group_pct)
            active_factor_contrib_pct = total_factor_contrib_pct
    else:
        euler_active_pct = euler_total_pct.copy()
        active_group_pct = dict(total_group_pct)
        active_factor_contrib_pct = total_factor_contrib_pct

    has_active = portfolio_mode == "benchmark_relative" and can_decomp_active
    euler_primary_pct = (
        euler_active_pct if has_active else euler_total_pct
    ).rename("euler_risk_share_pct")
    primary_group_pct = active_group_pct if has_active else total_group_pct
    spec_share_pct = float(primary_group_pct.get("specific", 0.0))
    factor_share_pct = float(sum(v for k, v in primary_group_pct.items() if k != "specific"))

    # Ex-ante CAPM market beta vs Barra style-beta z-exposure & Index-ETF Pure-Alpha Hedge Overlay
    b_full = bench_w.to_numpy(dtype=float)
    bench_var_1d = float(b_full @ cov_mat @ b_full)
    port_market_beta = float((w_arr @ cov_mat @ b_full) / bench_var_1d) if bench_var_1d > 1e-16 else 0.0
    hedged_w_arr = w_arr - port_market_beta * b_full
    hedged_alpha_vol_ann = float(np.sqrt(max(float(hedged_w_arr @ cov_mat @ hedged_w_arr), 0.0) * float(ANN_FACTOR)))
    exp_lat = risk_bundle["exposures_latest"].reindex(tickers).fillna(0.0)
    style_beta_z = (
        float(exp_lat["beta"].to_numpy(dtype=float) @ w_arr) if "beta" in exp_lat.columns else 0.0
    )
    active_style_beta_z = (
        float(exp_lat["beta"].to_numpy(dtype=float) @ (w_arr - b_full))
        if ("beta" in exp_lat.columns and has_bench_ref)
        else style_beta_z
    )
    market_exposure = {
        "benchmark_etf": str(market.benchmark),
        "portfolio_market_beta": port_market_beta,
        "style_beta_z": style_beta_z,
        "active_style_beta_z": active_style_beta_z,
        "total_market_var_share_pct": float(total_group_pct.get("market", 0.0)),
        "active_market_var_share_pct": float(active_group_pct.get("market", 0.0)) if can_decomp_active else 0.0,
        "active_specific_var_share_pct": float(active_group_pct.get("specific", 0.0)) if can_decomp_active else spec_share_pct,
        "hedged_pure_alpha_vol_ann": hedged_alpha_vol_ann,
        "benchmark_vol_ann": float(np.sqrt(max(bench_var_1d, 0.0) * float(ANN_FACTOR))),
    }

    # Ledoit & Wolf (2022) Nonlinear Quadratic-Inverse Shrinkage (QIS) volatility & TE cross-check
    try:
        ret_qis_in = ret_wide.dropna(how="all")
        min_qis_obs = max(30, len(ret_qis_in) // 2)
        well_covered = [
            t for t in tickers if t in ret_qis_in.columns and int(ret_qis_in[t].notna().sum()) >= min_qis_obs
        ]
        if len(well_covered) >= 2:
            qis_raw = qis_covariance(ret_qis_in[well_covered])
            qis_df = pd.DataFrame(cov_mat, index=tickers, columns=tickers, dtype=float)
            covered_in = [t for t in well_covered if t in qis_raw.index]
            if len(covered_in) >= 2:
                qis_df.loc[covered_in, covered_in] = qis_raw.loc[covered_in, covered_in]
            qis_mat = qis_df.to_numpy(dtype=float)
            pred_vol_qis_ann = float(np.sqrt(max(float(w_arr @ qis_mat @ w_arr), 0.0) * float(ANN_FACTOR)))
            pred_te_qis_ann = float(np.sqrt(max(float(act_arr @ qis_mat @ act_arr), 0.0) * float(ANN_FACTOR)))
        else:
            pred_vol_qis_ann = pred_vol_ann
            pred_te_qis_ann = pred_te_ann
    except ValueError:
        pred_vol_qis_ann = pred_vol_ann
        pred_te_qis_ann = pred_te_ann

    risk_attribution = {
        "basis": "active_tracking_error" if has_active else "total_volatility",
        "factor_risk_share_pct": factor_share_pct,
        "specific_risk_share_pct": spec_share_pct,
        "group_risk_share_pct": primary_group_pct,
        "total_group_risk_share_pct": total_group_pct,
        "active_group_risk_share_pct": active_group_pct,
        "factor_contributions_pct": active_factor_contrib_pct if has_active else total_factor_contrib_pct,
        "euler_risk_share_pct": euler_primary_pct,
        "euler_total_risk_share_pct": euler_total_pct.rename("euler_total_risk_share_pct"),
        "euler_active_risk_share_pct": euler_active_pct.rename("euler_active_risk_share_pct"),
        "predicted_vol_qis_ann": pred_vol_qis_ann,
        "predicted_te_qis_ann": pred_te_qis_ann,
    }

    return {
        "portfolio_mode": portfolio_mode,
        "target_weights": w_target.rename("target_weight"),
        "gp_weights": w_gp.rename("gp_weight"),
        "gp_aim_weights": w_aim.rename("gp_aim_weight"),
        "cmvo_weights": w_cmvo.rename("cmvo_weight"),
        "tax_weights": w_tax.rename("tax_weight") if w_tax is not None else None,
        "tax_lot_trades": tax_lot_trades,
        "tax_summary": tax_summary,
        "benchmark_weights": bench_w.rename("benchmark_weight"),
        "gp_trade_rate": float(gp_opt.trade_rate_),
        "gp_effective_trade_rate": float(getattr(gp_opt, "effective_trade_rate_", gp_opt.trade_rate_)),
        "gp_sleeve_multipliers": dict(gp_opt.sleeve_multipliers_),
        "gp_empirical_sleeve_decays": eff_sleeve_decays,
        "gp_decay_matrix": eff_decay_matrix,
        "alpha_uncertainty_penalty": float(primary_diag.get("alpha_uncertainty_penalty", 0.0) or 0.0),
        "gp_diagnostics": dict(gp_opt.diagnostics_),
        "cmvo_diagnostics": dict(cmvo.diagnostics_),
        "primary_diagnostics": primary_diag,
        "predicted_vol_ann": pred_vol_ann,
        "predicted_te_ann": pred_te_ann,
        "predicted_vol_qis_ann": pred_vol_qis_ann,
        "predicted_te_qis_ann": pred_te_qis_ann,
        "risk_attribution": risk_attribution,
        "market_exposure": market_exposure,
        "exp_portfolio_active_21d_pct": exp_port_active_21d_pct,
        "exp_portfolio_active_ann_pct": exp_port_active_ann_pct,
        "max_names": int(max_names) if max_names else None,
        "max_names_dropped": list(max_names_dropped),
        "unaffordable_whole_share": unaffordable_whole_share,
        "uncapped_target_weights": w_uncapped.rename("uncapped_target_weight"),
        "n_target_names": int((w_target.abs() > 1e-8).sum()),
        "long_only_no_view": neutral_info,
        "long_only_guard": guard_info,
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
    no_trade_band: float = 0.0,
    fractional: bool = False,
    min_order: Optional[float] = None,
    limit_buffer_bps: float = DEFAULT_LIMIT_BUFFER_BPS,
    commission_rate: float = COMMISSION_RATE,
    min_commission: float = 0.0,
    members: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Convert target portfolio weights and current holdings into a whole-share order blotter
    with itemized commission, half-spread, and European FTT tax estimates.

    Includes explicit liquidation (``SELL`` / short-cover ``BUY``) orders for any non-zero
    existing holdings that have exited the active investable universe. A holding that is still in
    ``members`` (the requested universe) but has no forecast today, because its price is missing or it is not
    trading, has not left: it is kept and marked ``REVIEW``, and so is any holding without a price, for which no
    sensible order can be written (``summary["frozen_holdings"]``).

    Practitioner controls (all off by default):

    * ``no_trade_band`` (fraction of NAV, e.g. ``0.005``): a trade is skipped and the current
      position kept when ``|Δw| < no_trade_band`` or when its expected 21-day alpha gain
      (``|Δvalue| × exp_active_21d`` in the trade's direction) does not cover the round-trip
      cost (commission + half-spread both ways + purchase FTT). Liquidations of names that left
      the universe and buys that deploy idle cash in a long-only cash account (idle cash costs
      the equity premium against the benchmark) are exempt from the alpha hurdle but not the band.
    * ``fractional``: share quantities to 4 decimals (brokers with fractional shares) instead of
      whole shares; the cash budget is then met by scaling buys down pro rata.
    * ``min_order``: minimum order value in account currency (overrides the capital-scaled dust floor).
    * ``commission_rate`` / ``min_commission``: the broker's commission as a share of the trade value and its
      minimum per order (account currency). Each order is charged ``max(min_commission, rate x value)``; the
      cash budget and the alpha hurdle of the no-trade band use the same amount, and unless ``min_order`` is
      given no order is sent whose minimum commission exceeds ``MAX_MIN_COMMISSION_SHARE`` (1%) of its value.

    Every order also gets a suggested ``limit_price`` (last close ``± limit_buffer_bps``; buys above,
    sells below), the forecast ``rank`` and a plain-language ``reason``.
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

    still_members = {str(t) for t in members} if members is not None else set()
    frozen_holdings: Dict[str, str] = {}
    for t in exited_tickers:
        px_now = float(prices.loc[t]) if pd.notna(prices.loc[t]) else float("nan")
        if not (np.isfinite(px_now) and px_now > 0.0):
            frozen_holdings[t] = "no price was found: check the ticker and the live quote; the position is not in the account value"
        elif t in still_members:
            frozen_holdings[t] = "no price or forecast today although it is still in the universe: kept, valued at its last known price"
    exited_tickers = [t for t in exited_tickers if t not in frozen_holdings]

    w_target = portfolio_bundle["target_weights"].reindex(tickers).fillna(0.0)
    w_bench = portfolio_bundle["benchmark_weights"].reindex(tickers).fillna(0.0)
    w_curr = current_weights.reindex(tickers).fillna(0.0)
    sh_curr = current_shares.reindex(tickers).fillna(0.0)

    comm_rate = float(commission_rate)
    min_comm = float(min_commission or 0.0)
    if not np.isfinite(comm_rate) or comm_rate < 0.0:
        raise ValueError(f"commission_rate must be finite and >= 0, got {commission_rate!r}.")
    if not np.isfinite(min_comm) or min_comm < 0.0:
        raise ValueError(f"min_commission must be finite and >= 0, got {min_commission!r}.")
    half_spread_rate = (
        forecast_table["sell_cost_bps"].reindex(tickers).fillna((comm_rate + DEFAULT_HALF_SPREAD) * 1e4) / 1e4
        - comm_rate
    ).clip(lower=0.0)
    default_ftt = pd.Series(
        [market.tax_rate_of(t) if market is not None else 0.0 for t in tickers],
        index=tickers,
        dtype=float,
    )
    ftt_rate = (forecast_table["ftt_bps"].reindex(tickers) / 1e4).where(
        forecast_table["ftt_bps"].reindex(tickers).notna(), default_ftt
    ).clip(lower=0.0)

    if not np.isfinite(float(capital)) or float(capital) < 0.0:
        raise ValueError(f"capital must be finite and >= 0, got {capital!r}.")
    ntb_val = float(no_trade_band or 0.0)
    if not np.isfinite(ntb_val) or ntb_val < 0.0 or ntb_val >= 1.0:
        raise ValueError(f"no_trade_band must be finite and in [0, 1), got {no_trade_band!r}.")
    if min_order is not None:
        mo_val = float(min_order)
        if not np.isfinite(mo_val) or mo_val < 0.0:
            raise ValueError(f"min_order must be finite and >= 0 when specified, got {min_order!r}.")

    # Scale minimum trade dust threshold smoothly with account capital ($12.50 at $2,500; $150 at $100k; $375 at $250k)
    min_trade_val = (
        max(10.0, min(150.0, 0.005 * float(capital)), float(min_trade_fraction) * float(capital))
        if capital > 0.0
        else 0.0
    )
    if min_order is not None:
        min_trade_val = float(min_order)
    elif min_comm > 0.0 and capital > 0.0:
        # An order on which the broker's minimum commission is more than 1% of the value is not worth sending
        min_trade_val = max(min_trade_val, min_comm / MAX_MIN_COMMISSION_SHARE)
    lot_decimals = 4 if fractional else 0

    def _round_lots(x: pd.Series, mode: str = "round") -> pd.Series:
        scale = 10.0 ** lot_decimals
        fn = {"round": np.round, "trunc": np.trunc}[mode]
        return pd.Series(fn(x.astype(float) * scale) / scale, index=x.index, dtype=float)

    # What is kept without a forecast takes its share of the account: the others are sized on the rest
    frozen_value = float((sh_curr * prices).reindex(list(frozen_holdings)).fillna(0.0).clip(lower=0.0).sum()) if frozen_holdings else 0.0
    if frozen_value > 0.0 and capital > 0.0:
        w_target = w_target * max(1.0 - frozen_value / float(capital), 0.0)
    is_cash_long_book = (
        capital > 0.0
        and bool((w_target >= -1e-6).all())
        and bool((sh_curr >= -1e-9).all())
        and (0.90 <= float(w_target.sum()) + frozen_value / float(capital) <= 1.01)
    )
    # Targets too small to be worth an order would be cancelled below and leave their money idle for good: move it to
    # the positions that are large enough, starting from the smallest target.
    w_sized = w_target.copy()
    below_minimum: List[str] = []
    if is_cash_long_book and min_trade_val > 0.0:
        room = pd.Series(
            np.maximum(np.maximum(w_target * 2.5, np.minimum(0.20, w_target + 0.08)), 1.25 * min_trade_val / float(capital)), index=tickers
        )
        fresh = w_target.index[(w_target > 1e-6) & (sh_curr <= 0.0)].difference(list(frozen_holdings))
        total_w = float(w_target.sum())
        while len(fresh) > 1:
            order_value = w_sized.reindex(fresh) * float(capital)
            if not fractional:                                 # 9.4 shares of 32 are an order of 288, not of 300
                px_fresh = prices.reindex(fresh)
                order_value = (np.round(order_value / px_fresh) * px_fresh).fillna(order_value)
            smallest = order_value.idxmin()
            if float(order_value.loc[smallest]) >= min_trade_val:
                break
            w_sized.loc[smallest] = 0.0
            below_minimum.append(str(smallest))
            fresh = fresh.drop(smallest)
            others = [t for t in w_sized.index[w_sized > 1e-9] if t not in frozen_holdings]
            for _ in range(20):                                # spread what is missing in proportion, up to each cap
                missing_w = total_w - float(w_sized.sum())
                open_names = [t for t in others if float(w_sized.loc[t]) < float(room.loc[t]) - 1e-9]
                if missing_w <= 1e-9 or not open_names:
                    break
                part = w_target.reindex(open_names)
                w_sized.loc[open_names] = np.minimum(
                    w_sized.loc[open_names] + missing_w * part / float(part.sum()), room.loc[open_names]
                )
    exact_target_val = w_sized * float(capital)
    raw_target_shares = _round_lots(
        (exact_target_val / prices.where(prices > 0.0)).fillna(0.0), "trunc" if fractional else "round"
    )
    # Exited / out-of-universe holdings always target 0 shares; frozen ones keep what they have
    if exited_tickers:
        raw_target_shares.loc[exited_tickers] = 0.0
    if frozen_holdings:
        raw_target_shares.loc[list(frozen_holdings)] = sh_curr.loc[list(frozen_holdings)]

    buy_unit_rate = comm_rate + half_spread_rate + ftt_rate
    sell_unit_rate = comm_rate + half_spread_rate

    def _min_commission_topup(abs_val: Any) -> Any:
        """Amount by which the minimum commission exceeds the proportional one, per order (0 where no order)."""
        if min_comm <= 0.0:
            return np.zeros_like(np.asarray(abs_val, dtype=float))
        v = np.asarray(abs_val, dtype=float)
        return np.where(v > 1e-9, np.maximum(min_comm - v * comm_rate, 0.0), 0.0)

    dropped_cap = set(map(str, portfolio_bundle.get("max_names_dropped", []) or []))
    max_names_cap = portfolio_bundle.get("max_names")

    def _total_cash_used(sh_vec: pd.Series) -> float:
        d_sh = sh_vec - sh_curr
        t_val = (d_sh * prices).fillna(0.0)
        c_val = np.where(d_sh >= 0.0, t_val.abs() * buy_unit_rate, t_val.abs() * sell_unit_rate)
        # A buy filled at its limit costs more than the close, a sale brings in less: the account must be able to pay
        c_val = c_val + _min_commission_topup(t_val.abs()) + t_val.abs() * float(limit_buffer_bps) / 1e4
        return float((sh_vec * prices).fillna(0.0).sum() + np.sum(c_val))

    # No-trade band + alpha-vs-round-trip-cost hurdle: frozen names keep their current shares.
    # Exits required by --max-names are exempt from freezing so cardinality caps cannot be breached,
    # and funding sells in a long cash book are scored against the replacement buy basket's expected return.
    band_frozen: List[str] = []
    band_reasons: Dict[str, str] = {}
    if ntb_val > 0.0 and capital > 0.0:
        exp_21 = forecast_table["exp_active_21d_pct"].reindex(tickers).fillna(0.0).astype(float) / 100.0
        cash_now = float(capital) - float((sh_curr * prices).fillna(0.0).sum())
        prop_buy_notional = ((raw_target_shares - sh_curr).clip(lower=0.0) * prices).fillna(0.0)
        has_replacement_buys = float(prop_buy_notional.sum()) > 1e-6
        replacement_exp_21 = (
            float((prop_buy_notional * exp_21).sum() / float(prop_buy_notional.sum()))
            if has_replacement_buys
            else 0.0
        )
        replacement_buy_rate = (
            float((prop_buy_notional * buy_unit_rate).sum() / float(prop_buy_notional.sum()))
            if has_replacement_buys
            else 0.0
        )
        for t in tickers:
            d_sh = float(raw_target_shares.loc[t] - sh_curr.loc[t])
            px_t = float(prices.loc[t]) if np.isfinite(prices.loc[t]) else np.nan
            if abs(d_sh) < 1e-12 or not np.isfinite(px_t) or px_t <= 0.0 or t in set(exited_tickers) or t in frozen_holdings:
                continue
            if max_names_cap and abs(float(raw_target_shares.loc[t])) < 1e-12:
                continue
            dw = d_sh * px_t / float(capital)
            if abs(dw) < ntb_val:
                band_frozen.append(t)
                band_reasons[t] = f"|dw| {abs(dw) * 100:.2f}% < band {ntb_val * 100:.2f}%"
                continue
            deploys_cash = is_cash_long_book and d_sh > 0.0 and cash_now > 0.01 * float(capital)
            if deploys_cash:
                continue
            # Both legs of the round trip pay at least the broker's minimum commission (as a fraction of NAV)
            min_comm_rt = 2.0 * float(_min_commission_topup(abs(d_sh) * px_t)) / float(capital)
            if is_cash_long_book and d_sh < 0.0 and has_replacement_buys:
                gain = abs(dw) * (replacement_exp_21 - float(exp_21.loc[t]))
                rt_cost = abs(dw) * float(sell_unit_rate.loc[t] + replacement_buy_rate) + min_comm_rt
            else:
                gain = abs(dw) * float(np.sign(d_sh)) * float(exp_21.loc[t])
                rt_cost = abs(dw) * float(buy_unit_rate.loc[t] + sell_unit_rate.loc[t]) + min_comm_rt
            if gain < rt_cost:
                band_frozen.append(t)
                band_reasons[t] = (
                    f"exp. alpha gain {gain * 1e4:+.1f} bps NAV < round-trip cost {rt_cost * 1e4:.1f} bps NAV"
                )
        if band_frozen:
            raw_target_shares.loc[band_frozen] = sh_curr.loc[band_frozen]
    frozen_set = {*band_frozen, *frozen_holdings}

    # Whole-share cash-budget & small-tranche lot reconciliation for long-only / benchmark-relative cash accounts:
    # (a) trims 1-share rounding overshoots so invested notional + execution/FTT costs never exceed available capital;
    # (b) deploys stranded whole-share rounding cash (e.g. --capital 2500 across 50 stocks) into under-allocated
    #     positive-alpha targets within per-name concentration bounds.
    # Names frozen by the no-trade band are never resized here.
    alpha_s = forecast_table["alpha_composite"].reindex(tickers).fillna(0.0).astype(float)
    exp_act_s = forecast_table["exp_active_21d_pct"].reindex(tickers).fillna(0.0).astype(float)
    active_set = set(active_tickers) - frozen_set

    def _deploy_idle_cash(shares: pd.Series, skip: Set[str]) -> None:
        """Step B: buy the whole shares that rounding left out, when more than 4% of the target is still in cash."""
        target_invest_budget = float(w_target.sum()) * float(capital)
        if fractional or float((shares * prices).fillna(0.0).sum()) >= 0.96 * target_invest_budget:
            return
        for _ in range(max(len(active_tickers) * 4, 50)):
            rem_cash = float(capital) - _total_cash_used(shares)
            if rem_cash <= 1e-6:
                break
            tier1_cands: List[Tuple[float, str]] = []
            tier2_cands: List[Tuple[float, str]] = []
            for t in active_tickers:
                if t not in active_set or t in skip or float(w_sized.loc[t]) <= 1e-4:
                    continue
                px_t = float(prices.loc[t])
                if not np.isfinite(px_t) or px_t <= 0.0:
                    continue
                # Incremental cash required to hold 1 more share of t
                going_from_sell_to_less_sell = float(shares.loc[t]) < float(sh_curr.loc[t])
                inc_cash = px_t * (1.0 - float(sell_unit_rate.loc[t])) if going_from_sell_to_less_sell else px_t * (1.0 + float(buy_unit_rate.loc[t]))
                if inc_cash > rem_cash + 1e-9:
                    continue
                new_sh_t = float(shares.loc[t]) + 1.0
                # Ensure resulting trade (if non-zero) clears min_trade_val so dust suppression will not revert it
                new_delta_notional = abs(new_sh_t - float(sh_curr.loc[t])) * px_t
                if new_delta_notional > 0.0 and new_delta_notional < min_trade_val:
                    continue
                if ntb_val > 0.0 and new_delta_notional > 0.0 and new_delta_notional < ntb_val * float(capital):
                    continue
                post_w = (new_sh_t * px_t) / float(capital)
                w_cap_t = max(
                    float(w_sized.loc[t]),
                    float(w_target.loc[t]) * 2.5,
                    min(0.20, float(w_target.loc[t]) + 0.08),
                    0.16 if (float(exp_act_s.loc[t]) > 0.0 and float(alpha_s.loc[t]) > 0.0) else 0.0,
                )
                if post_w > w_cap_t + 1e-9:
                    continue
                shortfall = float(exact_target_val.loc[t]) - float(shares.loc[t]) * px_t
                if shortfall > 0.0:
                    score1 = shortfall + 0.15 * float(alpha_s.loc[t]) * px_t
                    tier1_cands.append((score1, t))
                elif float(exp_act_s.loc[t]) > 0.0 or float(alpha_s.loc[t]) > 0.0:
                    score2 = float(exp_act_s.loc[t]) + 0.25 * float(alpha_s.loc[t]) - 5.0 * max(post_w - float(w_target.loc[t]), 0.0)
                    tier2_cands.append((score2, t))
            # One more share of a position below its target is part of an order that is sent anyway; going above a
            # target takes at least the cash of an order of its own
            chosen_pool = tier1_cands if tier1_cands else (tier2_cands if rem_cash >= min_trade_val else [])
            if not chosen_pool:
                break
            _, best_add = max(chosen_pool, key=lambda item: item[0])
            shares.loc[best_add] += 1.0

    if is_cash_long_book:
        if fractional:
            # Fractional shares: scale every buy down pro rata until notional + costs fit the cash budget
            for _ in range(8):
                excess = _total_cash_used(raw_target_shares) - float(capital)
                if excess <= 1e-6:
                    break
                d_buy = (raw_target_shares - sh_curr).clip(lower=0.0)
                d_buy[list(frozen_set)] = 0.0
                buy_cash = float((d_buy * prices * (1.0 + buy_unit_rate)).fillna(0.0).sum())
                if buy_cash <= 1e-9:
                    break
                shrink = max(0.0, 1.0 - (excess + 1e-4) / buy_cash)
                raw_target_shares = sh_curr + (raw_target_shares - sh_curr).where(d_buy <= 0.0, _round_lots(d_buy * shrink, "trunc"))
        # Step A: Never allow whole-share rounding + transaction/FTT costs to exceed cash capital
        for _ in range(max(len(tickers) * 40, 500)):
            over = _total_cash_used(raw_target_shares) - float(capital)
            if over <= 1e-6:
                break
            step = 10.0 ** (-lot_decimals) if fractional else 1.0
            trim_cands = [
                t
                for t in tickers
                if t not in frozen_set
                and float(raw_target_shares.loc[t]) >= step
                and np.isfinite(prices.loc[t])
                and float(prices.loc[t]) > 0.0
            ]
            if not trim_cands:
                break
            # Trim the position with the largest dollar overweight above exact_target_val (tie-break: lowest alpha)
            best_trim = max(
                trim_cands,
                key=lambda t: (
                    float(raw_target_shares.loc[t] * prices.loc[t] - exact_target_val.loc[t]),
                    -float(alpha_s.loc[t]),
                ),
            )
            if fractional:
                cut = max(step, np.ceil(over / float(prices.loc[best_trim]) / step) * step)
                raw_target_shares.loc[best_trim] = max(float(raw_target_shares.loc[best_trim]) - cut, 0.0)
            else:
                # Half of what is needed from this stock, so that the trimming spreads and still ends for cheap shares
                cut = min(np.floor(0.5 * over / float(prices.loc[best_trim])), np.floor(0.5 * float(raw_target_shares.loc[best_trim])))
                raw_target_shares.loc[best_trim] -= max(cut, 1.0)

        _deploy_idle_cash(raw_target_shares, set())

    # Suppress tiny dust trades below min_trade_val unless closing an existing position completely
    proposed_delta = raw_target_shares - sh_curr
    proposed_notional = (proposed_delta * prices).abs()
    closing_all = (raw_target_shares == 0.0) & (sh_curr != 0.0)
    keep_trade = (proposed_notional >= min_trade_val) | closing_all
    target_shares = pd.Series(np.where(keep_trade, raw_target_shares, sh_curr), index=tickers, dtype=float)
    if is_cash_long_book and not fractional:
        # The money of an order cancelled for its size goes to the orders that are sent
        cancelled = {str(t) for t in target_shares.index[~keep_trade & (proposed_delta > 0.0)]}
        if cancelled:
            _deploy_idle_cash(target_shares, cancelled)

    # Post-dust cash-budget guard: if dust suppression cancelled small funding sells while keeping a buy,
    # trim unfrozen buys (dropping any buy whose remaining notional falls below min_trade_val) so cash_after >= 0.
    if is_cash_long_book and _total_cash_used(target_shares) > float(capital) + 1e-6:
        step = 10.0 ** (-lot_decimals) if fractional else 1.0
        for _ in range(max(len(tickers) * 40, 500)):
            over = _total_cash_used(target_shares) - float(capital)
            if over <= 1e-6:
                break
            buy_cands = [
                t
                for t in tickers
                if t not in frozen_set
                and float(target_shares.loc[t] - sh_curr.loc[t]) >= step - 1e-12
                and np.isfinite(prices.loc[t])
                and float(prices.loc[t]) > 0.0
            ]
            if buy_cands:
                best_b = max(
                    buy_cands,
                    key=lambda t: (
                        float(target_shares.loc[t] * prices.loc[t] - exact_target_val.loc[t]),
                        -float(alpha_s.loc[t]),
                    ),
                )
                px_b = float(prices.loc[best_b])
                if fractional:
                    cut = max(step, np.ceil(over / (px_b * (1.0 + float(buy_unit_rate.loc[best_b]))) / step) * step)
                    cand_sh = max(float(sh_curr.loc[best_b]), float(target_shares.loc[best_b]) - cut)
                else:
                    cut = max(np.floor(0.5 * over / px_b), 1.0)
                    cand_sh = max(float(sh_curr.loc[best_b]), float(target_shares.loc[best_b]) - cut)
                if 0.0 < abs(cand_sh - float(sh_curr.loc[best_b])) * px_b < min_trade_val - 1e-9:
                    cand_sh = float(sh_curr.loc[best_b])
                target_shares.loc[best_b] = cand_sh
            else:
                # No unfrozen buys left (e.g. initial negative cash / margin): sell down an unfrozen holding clearing min_trade_val
                sell_cands = [
                    t
                    for t in tickers
                    if t not in frozen_set
                    and float(target_shares.loc[t]) >= step
                    and np.isfinite(prices.loc[t])
                    and float(prices.loc[t]) > 0.0
                ]
                if not sell_cands:
                    break
                best_s = max(
                    sell_cands,
                    key=lambda t: (
                        float(target_shares.loc[t] * prices.loc[t] - exact_target_val.loc[t]),
                        -float(alpha_s.loc[t]),
                    ),
                )
                px_s = float(prices.loc[best_s])
                min_lots = max(step, np.ceil(max(min_trade_val, over) / px_s / step) * step) if not fractional else max(step, np.ceil(over / px_s / step) * step)
                cand_sh = max(0.0, float(target_shares.loc[best_s]) - min_lots)
                if cand_sh > 0.0 and abs(cand_sh - float(sh_curr.loc[best_s])) * px_s < min_trade_val - 1e-9:
                    cand_sh = 0.0
                target_shares.loc[best_s] = cand_sh

    trade_shares = target_shares - sh_curr

    trade_value = (trade_shares * prices).fillna(0.0)
    abs_trade_val = trade_value.abs()
    is_buy = trade_shares > 0.0
    is_sell = trade_shares < 0.0

    commission_cost = pd.Series(
        abs_trade_val.to_numpy(dtype=float) * comm_rate + _min_commission_topup(abs_trade_val), index=tickers, dtype=float
    )
    comm_and_spread = commission_cost + abs_trade_val * half_spread_rate
    # Statutory purchase FTT applies to net share purchases (and short covers; positive trade_shares)
    ftt_cost = np.where(is_buy, abs_trade_val * ftt_rate, 0.0)
    total_cost = comm_and_spread + ftt_cost
    cost_bps = np.where(abs_trade_val > 0.0, (total_cost / abs_trade_val) * 1e4, 0.0)

    actions = np.where(is_buy, "BUY", np.where(is_sell, "SELL", "HOLD"))
    exec_weights = ((target_shares * prices).fillna(0.0) / float(capital)) if capital > 0.0 else w_target

    unranked = [*exited_tickers, *frozen_holdings]
    cls_extra = market.classification(unranked) if (market is not None and unranked) else pd.DataFrame()
    comp_col = forecast_table["company"].reindex(tickers)
    sec_col = forecast_table["sector"].reindex(tickers)
    cty_col = forecast_table["country"].reindex(tickers)
    exch_col = forecast_table["exchange"].reindex(tickers)
    for ex_t in unranked:
        comp_col.loc[ex_t] = f"{market.names.get(ex_t, ex_t) if market is not None else ex_t}" + (
            " (Exited Universe)" if ex_t not in frozen_holdings else ""
        )
        sec_col.loc[ex_t] = str(cls_extra.loc[ex_t, "sector"]) if ex_t in cls_extra.index else "Exited"
        cty_col.loc[ex_t] = str(cls_extra.loc[ex_t, "country"]) if ex_t in cls_extra.index else ""
        exch_col.loc[ex_t] = str(cls_extra.loc[ex_t, "exchange"]) if ex_t in cls_extra.index else ""

    euler_col = (
        portfolio_bundle.get("risk_attribution", {})
        .get("euler_risk_share_pct", pd.Series(0.0, index=tickers))
        .reindex(tickers)
        .fillna(0.0)
    )

    whole = all(
        bool(np.allclose(s.fillna(0.0).to_numpy(dtype=float), np.round(s.fillna(0.0).to_numpy(dtype=float)), atol=1e-9))
        for s in (sh_curr, target_shares)
    )

    def _qty(s: pd.Series) -> pd.Series:
        return s.round().astype(int) if whole else s.astype(float).round(4)

    rank_col = (
        pd.to_numeric(forecast_table["rank"], errors="coerce").reindex(tickers)
        if "rank" in forecast_table.columns
        else pd.Series(np.nan, index=tickers, dtype=float)
    )
    alpha_col = pd.to_numeric(forecast_table["alpha_composite"], errors="coerce").reindex(tickers)
    exp_col = pd.to_numeric(forecast_table["exp_active_21d_pct"], errors="coerce").reindex(tickers)
    buf = float(limit_buffer_bps) / 1e4
    # On a price step the exchange accepts: a cent in the US, the tick size of the price band on European exchanges
    limit_px = pd.Series(
        [
            broker_limit_price(float(px), bool(b), buf, us="." not in str(t)) if (b or v) and pd.notna(px) and float(px) > 0.0 else np.nan
            for t, px, b, v in zip(tickers, prices, is_buy, is_sell)
        ],
        index=tickers,
        dtype=float,
    )
    n_universe = int(len(active_tickers))
    reasons: List[str] = []
    for t, act in zip(tickers, actions):
        a_z, rk, ex = alpha_col.get(t, np.nan), rank_col.get(t, np.nan), exp_col.get(t, np.nan)
        base = (
            f"alpha z {float(a_z):+.2f}"
            + (f", rank {int(rk)}/{n_universe}" if np.isfinite(rk) else "")
            + (f", E[r_active 21d] {float(ex):+.2f}%" if np.isfinite(ex) else "")
            if np.isfinite(a_z)
            else ""
        )
        if t in frozen_holdings:
            why = frozen_holdings[t]
        elif t in below_minimum and abs(float(target_shares.loc[t])) < 1e-12:
            why = f"target below the smallest order worth its commission ({min_trade_val:,.0f}): the money goes to the other positions"
        elif t in set(exited_tickers):
            why = "left the investable universe: liquidate"
        elif act == "HOLD":
            why = f"no trade ({band_reasons[t]})" if t in band_reasons else "hold"
        elif float(target_shares.loc[t]) == 0.0 and t in dropped_cap:
            why = "exit: outside the --max-names cap"
        elif float(target_shares.loc[t]) == 0.0:
            why = "exit: optimizer target 0%"
        elif float(sh_curr.loc[t]) == 0.0:
            why = f"new position to {float(exec_weights.loc[t]) * 100:.1f}% NAV"
        else:
            why = f"{'add to' if act == 'BUY' else 'trim to'} {float(exec_weights.loc[t]) * 100:.1f}% NAV"
        reasons.append(f"{why}; {base}" if base else why)

    pmode = str(portfolio_bundle.get("portfolio_mode", ""))
    is_mn_book = pmode == "market_neutral" or bool((w_target < -1e-6).any())
    w_bench_ref = pd.Series(0.0, index=tickers, dtype=float) if is_mn_book else w_bench

    adv_col = (
        pd.to_numeric(forecast_table["adv_20d"], errors="coerce").reindex(tickers)
        if "adv_20d" in forecast_table.columns
        else pd.Series(np.nan, index=tickers, dtype=float)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        adv_pos = adv_col.where(adv_col > 0.0)
        pct_adv_col = pd.Series(
            np.where(abs_trade_val <= 1e-9, 0.0, (abs_trade_val / adv_pos) * 100.0),
            index=tickers,
            dtype=float,
        )
        spec_vol_ann_s = (
            pd.to_numeric(forecast_table["spec_vol_ann_pct"], errors="coerce").reindex(tickers)
            if "spec_vol_ann_pct" in forecast_table.columns
            else pd.Series(np.nan, index=tickers, dtype=float)
        )
        daily_vol_bps = ((spec_vol_ann_s / np.sqrt(float(ANN_FACTOR))) * 100.0).fillna(150.0)
        pred_impact_col = pd.Series(
            np.where(
                abs_trade_val <= 1e-9,
                0.0,
                np.where(adv_pos.notna(), 0.5 * daily_vol_bps * np.sqrt(abs_trade_val / adv_pos), 0.0),
            ),
            index=tickers,
            dtype=float,
        )

    a5_col = (
        pd.to_numeric(forecast_table["alpha_5d"], errors="coerce").reindex(tickers).fillna(0.0)
        if "alpha_5d" in forecast_table.columns
        else pd.Series(0.0, index=tickers, dtype=float)
    )
    exited_set = set(exited_tickers)
    urgencies: List[str] = []
    exec_styles: List[str] = []
    for idx_t, t in enumerate(tickers):
        act_t = actions[idx_t]
        a5_t = float(a5_col.loc[t])
        padv_t = float(pct_adv_col.loc[t]) if np.isfinite(pct_adv_col.loc[t]) else 0.0
        if act_t == "HOLD":
            urg = "NONE"
            sty = "HOLD"
        else:
            if (act_t == "BUY" and a5_t > 0.75) or (act_t == "SELL" and (a5_t < -0.75 or t in exited_set)):
                urg = "HIGH"
            elif (act_t == "BUY" and a5_t < 0.0) or (act_t == "SELL" and a5_t > 0.0):
                urg = "LOW"
            else:
                urg = "MEDIUM"
            if padv_t >= 5.0:
                sty = "VWAP_MULTI_DAY"
            elif padv_t >= 1.0:
                sty = "TWAP_FULL_DAY"
            elif urg == "HIGH":
                sty = "IS_ADAPTIVE"
            else:
                sty = "PASSIVE_LIMIT"
        urgencies.append(urg)
        exec_styles.append(sty)

    blotter = pd.DataFrame(
        {
            "company": comp_col,
            "sector": sec_col,
            "country": cty_col,
            "exchange": exch_col,
            "action": actions,
            "current_shares": _qty(sh_curr),
            "target_shares": _qty(target_shares),
            "trade_shares": _qty(trade_shares),
            "price": prices,
            "limit_price": limit_px,
            "current_weight_pct": w_curr * 100.0,
            "target_weight_pct": w_target * 100.0,
            "executed_weight_pct": exec_weights * 100.0,
            "active_weight_pct": (w_target - w_bench_ref) * 100.0,
            "euler_risk_share_pct": euler_col,
            "trade_value": trade_value,
            "comm_spread_cost": comm_and_spread,
            "ftt_tax_cost": ftt_cost,
            "total_cost": total_cost,
            "cost_bps": cost_bps,
            "exp_active_21d_pct": forecast_table["exp_active_21d_pct"].reindex(tickers),
            "alpha_composite": forecast_table["alpha_composite"].reindex(tickers),
            "rank": rank_col,
            "reason": reasons,
            "frozen": [frozen_holdings.get(t, "") for t in tickers],
            "adv_20d": adv_col,
            "pct_adv": pct_adv_col,
            "pred_impact_bps": pred_impact_col,
            "urgency": urgencies,
            "exec_style": exec_styles,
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
    current_val = float((sh_curr * prices).fillna(0.0).sum())
    one_way_turnover = float(0.5 * abs_trade_val.sum() / float(capital)) if capital > 0.0 else 0.0
    cash_attr = current_shares.attrs.get("cash_balance")
    mkt_exp = dict(portfolio_bundle.get("market_exposure") or {})
    hedge_overlay: Optional[Dict[str, Any]] = None
    if mkt_exp and not is_mn_book and pmode != "long_only" and invested_val > 0.0:   # a long-only account cannot sell short
        beta_p = float(mkt_exp.get("portfolio_market_beta", 0.0) or 0.0)
        hedge_etf = str(mkt_exp.get("benchmark_etf", market.benchmark if market is not None else ""))
        etf_px = float(extra_prices.get(hedge_etf, np.nan)) if (extra_prices is not None and hedge_etf in extra_prices.index) else np.nan
        short_notional = round(beta_p * invested_val, 2)
        hedge_overlay = {
            "benchmark_etf": hedge_etf,
            "portfolio_market_beta": round(beta_p, 4),
            "short_hedge_notional": short_notional,
            "short_hedge_shares": round(short_notional / etf_px, 2) if (np.isfinite(etf_px) and etf_px > 0.0) else None,
            "benchmark_etf_price": round(etf_px, 2) if (np.isfinite(etf_px) and etf_px > 0.0) else None,
            "hedged_pure_alpha_vol_ann": round(float(mkt_exp.get("hedged_pure_alpha_vol_ann", 0.0) or 0.0), 5),
        }
    summary = {
        "capital": float(capital),
        "n_buys": int((blotter["action"] == "BUY").sum()),
        "n_sells": int((blotter["action"] == "SELL").sum()),
        "n_holds": int((blotter["action"] == "HOLD").sum()),
        "n_exited_liquidations": int(len(exited_tickers)),
        "frozen_holdings": dict(frozen_holdings),
        "unpriced_holdings": [t for t in frozen_holdings if not (pd.notna(prices.loc[t]) and float(prices.loc[t]) > 0.0)],
        "gross_traded_notional": float(abs_trade_val.sum()),
        "one_way_turnover_pct": one_way_turnover * 100.0,
        "total_comm_spread_cost": float(comm_and_spread.sum()),
        "total_commission": float(commission_cost.sum()),
        "commission_bps": comm_rate * 1e4,
        "min_commission": min_comm,
        "total_ftt_tax_cost": float(np.sum(ftt_cost)),
        "total_execution_cost": float(total_cost.sum()),
        "total_execution_cost_bps_of_nav": float(total_cost.sum() / float(capital) * 1e4) if capital > 0.0 else 0.0,
        "invested_notional": invested_val,
        "gross_notional": gross_val_out,
        "cash_residual": float(capital - invested_val - float(np.sum(total_cost))),
        "cash_before": float(cash_attr) if cash_attr is not None else float(capital - current_val),
        "cash_source": "CASH row in holdings file" if cash_attr is not None else "capital - holdings value",
        "holdings_value_before": current_val,
        "min_order_value": float(min_trade_val),
        "fractional": bool(fractional),
        "no_trade_band_pct": ntb_val * 100.0,
        "n_band_skipped": int(sum(1 for t in band_frozen if t in band_reasons)),
        "band_skipped": {t: band_reasons[t] for t in band_frozen},
        "limit_buffer_bps": float(limit_buffer_bps),
        "market_hedge_overlay": hedge_overlay,
    }
    summary["cash_after"] = float(summary["cash_before"] - float(trade_value.sum()) - float(np.sum(total_cost)))
    return {"blotter": blotter, "summary": summary}


def _md_cell(val: Any) -> str:
    """Markdown-table-safe text (pipes escaped, CR/LF flattened)."""
    return str(val).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _use_later_closes(
    forecast_table: pd.DataFrame, fallback: pd.Series, later: Optional[pd.DataFrame]
) -> Dict[str, List[str]]:
    """
    Put the newest closes into the order prices when some exchanges traded after the day of the scores.

    On 24 and 31 December most European exchanges trade while Frankfurt and Milan are closed. The day is too thin to
    rank the stocks on, but an order priced from the close before it can miss the market. Changes ``forecast_table``
    and ``fallback`` in place; returns date -> tickers priced on it. (The paper portfolio stays on the panel's days.)
    """
    used: Dict[str, List[str]] = {}
    if later is None or not len(later):
        return used
    for t in later.columns:
        s = later[t].dropna()
        if s.empty or not float(s.iloc[-1]) > 0.0:
            continue
        if t in forecast_table.index:
            forecast_table.loc[t, "price"] = float(s.iloc[-1])
        elif t not in fallback.index:
            continue
        if t in fallback.index:
            fallback.loc[t] = float(s.iloc[-1])
        used.setdefault(pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d"), []).append(str(t))
    return used


def _without_keys(text: Any) -> str:
    """An error message that can be printed: API keys in a web address or taken from the environment are left out."""
    out = re.sub(r"(?i)\b(api_?key|token|access_key|key)=[^&\s\"')]+", r"\1=...", str(text))
    for name, value in os.environ.items():
        if value and len(value) >= 8 and re.search(r"KEY|TOKEN|SECRET|PASSWORD", name.upper()):
            out = out.replace(value, "...")
    return out


def describe_data_gaps(notes: Mapping[str, Any]) -> List[str]:
    """What today's list of stocks lacks, one sentence each: prices, capitalizations, accounts, fresh last bars."""

    def names(key: str, limit: int = 12) -> Tuple[int, str]:
        items = [str(x) for x in (notes.get(key) or [])]
        return len(items), ", ".join(items[:limit]) + (" ..." if len(items) > limit else "")

    out: List[str] = []
    if notes.get("simulated"):
        return out
    out += [str(x) for x in notes.get("members_from_copy") or []]
    n, txt = names("members_without_price")
    if n:
        out.append(f"No price today for {n} stock(s) of the universe, which are therefore not ranked: {txt}.")
    carried = dict(notes.get("carried_bars") or {})
    if carried:
        out.append(
            "The last bar has not arrived for " + ", ".join(f"{t} (last price of {d})" for t, d in list(carried.items())[:12])
            + "; the last known price is used. Check the live quote before trading them."
        )
    recent = [d for d in (notes.get("benchmark_days_without_price") or []) if pd.Timestamp(d) >= pd.Timestamp(notes["as_of"]) - pd.Timedelta(days=10)] if notes.get("as_of") else []
    if recent:
        out.append(f"The benchmark fund has no close on {', '.join(recent)}; the size-weighted return of the universe is used for these days.")
    n, txt = names("members_without_cap")
    if n:
        out.append(f"No market value is known for {n} stock(s), which get an average index weight: {txt}.")
    n, txt = names("caps_from_earlier_count")
    if n:
        out.append(f"The newest filing of {n} stock(s) gives no share count or one that cannot be right; an earlier count is used: {txt}.")
    n, txt = names("caps_from_public_float")
    if n:
        out.append(f"{n} stock(s) report no single share count; the market value comes from the public float in the annual report: {txt}.")
    n, txt = names("members_without_accounts")
    if n:
        out.append(f"No earnings are known for {n} stock(s), whose score rests on prices alone: {txt}.")
    return out


def render_broker_orders_markdown(
    blotter: pd.DataFrame,
    summary: Mapping[str, Any],
    as_of: str,
    market_name: str = "",
    currency_symbol: str = "",
    portfolio_mode: str = "",
    warnings_list: Optional[Sequence[str]] = None,
) -> str:
    """
    Render a broker-ready order ticket list as Markdown: all ``SELL`` orders first (they raise the cash),
    then all ``BUY`` orders, each with ticker, name, shares, suggested limit price, estimated value,
    estimated cost (commission + half-spread + purchase FTT where modelled), review status and reason.

    The header shows cash before/after, the number of trades, one-way turnover and the warnings
    (market regime, ``REVIEW`` price flags, survivorship, data-source notes).
    """
    ccy = currency_symbol
    orders = blotter[blotter["action"].astype(str).isin(["SELL", "BUY"])].copy()
    orders["__abs"] = orders["trade_value"].abs()
    sells = orders[orders["action"] == "SELL"].sort_values("__abs", ascending=False)
    buys = orders[orders["action"] == "BUY"].sort_values("__abs", ascending=False)
    n_review = int((orders.get("status", pd.Series("", index=orders.index)).astype(str) == "REVIEW").sum())

    def _qty(v: Any) -> str:
        f = abs(float(v))
        return f"{int(round(f)):,d}" if abs(f - round(f)) < 1e-9 else f"{f:,.4f}"

    def _block(df: pd.DataFrame, side: str, start_no: int) -> List[str]:
        if df.empty:
            return [f"_No {side} orders._", ""]
        lines = [
            f"| # | Ticker | Name | Side | Shares | Limit ({ccy}) | Last close | Est. value ({ccy}) | Est. cost ({ccy}) | Status | Reason |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for k, (t, r) in enumerate(df.iterrows(), start=start_no):
            status = str(r.get("status", "") or "OK")
            reason = str(r.get("reason", "") or "")
            if status == "REVIEW" and str(r.get("review_reason", "")):
                reason = f"**REVIEW:** {r['review_reason']} — {reason}"
            lim = r.get("limit_price", np.nan)
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(k),
                        f"**{_md_cell(t)}**",
                        _md_cell(r.get("company", "") if pd.notna(r.get("company", "")) else ""),
                        side,
                        _qty(r["trade_shares"]),
                        f"{float(lim):,.2f}" if pd.notna(lim) else "MKT",
                        f"{float(r['price']):,.2f}" if pd.notna(r["price"]) else "n/a",
                        f"{abs(float(r['trade_value'])):,.2f}",
                        f"{float(r['total_cost']):,.2f}" + (f" (FTT {float(r['ftt_tax_cost']):,.2f})" if float(r.get("ftt_tax_cost", 0.0) or 0.0) > 0.0 else ""),
                        status,
                        _md_cell(reason),
                    ]
                )
                + " |"
            )
        lines.append("")
        return lines

    sell_val = float(sells["trade_value"].abs().sum()) if not sells.empty else 0.0
    buy_val = float(buys["trade_value"].abs().sum()) if not buys.empty else 0.0
    md: List[str] = [
        f"# Broker orders for {as_of}" + (f" — {market_name}" if market_name else ""),
        "",
        f"*Mandate: {portfolio_mode or 'n/a'} | generated by FactorLab daily_alpha_forecast_and_portfolio.py*",
        "",
        "| Item | Value |",
        "|---|---:|",
        f"| Account value used (NAV) | {ccy}{float(summary.get('capital', 0.0)):,.2f} |",
        f"| Cash before trades ({_md_cell(summary.get('cash_source', ''))}) | {ccy}{float(summary.get('cash_before', 0.0)):,.2f} |",
        f"| SELL proceeds (est.) | {ccy}{sell_val:,.2f} |",
        f"| BUY cost (est.) | {ccy}{buy_val:,.2f} |",
        f"| Execution costs incl. FTT (est.) | {ccy}{float(summary.get('total_execution_cost', 0.0)):,.2f} (FTT {ccy}{float(summary.get('total_ftt_tax_cost', 0.0)):,.2f}) |",
        *(
            [
                f"| Commission assumed | {float(summary['commission_bps']):.1f} bps of the value, minimum "
                f"{ccy}{float(summary.get('min_commission', 0.0)):,.2f} an order (total {ccy}{float(summary.get('total_commission', 0.0)):,.2f}) |"
            ]
            if "commission_bps" in summary
            else []
        ),
        f"| Cash after trades (est.) | {ccy}{float(summary.get('cash_after', summary.get('cash_residual', 0.0))):,.2f} |",
        f"| Number of trades | {len(orders)} ({len(sells)} SELL, {len(buys)} BUY) |",
        f"| One-way turnover | {float(summary.get('one_way_turnover_pct', 0.0)):.1f}% of NAV |",
        f"| Orders flagged REVIEW | {n_review} |",
        "",
        "## Warnings",
        "",
    ]
    warn = [w for w in (warnings_list or []) if str(w).strip()]
    md.extend([f"- {_md_cell(w)}" for w in warn] if warn else ["- None."])
    hedge_ov = summary.get("market_hedge_overlay")
    if isinstance(hedge_ov, Mapping) and float(hedge_ov.get("short_hedge_notional", 0.0) or 0.0) > 0.0:
        sh_txt = (
            f" (~{float(hedge_ov['short_hedge_shares']):,.1f} shares @ {ccy}{float(hedge_ov['benchmark_etf_price']):,.2f})"
            if hedge_ov.get("short_hedge_shares") is not None and hedge_ov.get("benchmark_etf_price") is not None
            else ""
        )
        md.extend(
            [
                "",
                "## Optional Pure-Alpha Market Hedge Overlay",
                "",
                f"- Long-only equity baskets carry market beta (`CAPM beta = {float(hedge_ov['portfolio_market_beta']):.2f}`). "
                f"To eliminate market exposure and isolate pure cross-sectional factor alpha (hedged vol "
                f"`{float(hedge_ov.get('hedged_pure_alpha_vol_ann', 0.0)) * 100:.2f}%`), short **{ccy}{float(hedge_ov['short_hedge_notional']):,.2f}** "
                f"of **`{_md_cell(hedge_ov.get('benchmark_etf', ''))}`**{sh_txt} (or run `--portfolio-mode market_neutral`).",
            ]
        )
    md.extend(
        [
            "",
            "## How to place these orders",
            "",
            "1. Enter the **SELL** orders first; they free up the cash the BUY orders need.",
            f"2. Use **limit** orders (DAY). Suggested limits are the last close {float(summary.get('limit_buffer_bps', DEFAULT_LIMIT_BUFFER_BPS)) / 100:+.1f}% "
            f"for buys and {-float(summary.get('limit_buffer_bps', DEFAULT_LIMIT_BUFFER_BPS)) / 100:+.1f}% for sells; check the live quote first.",
            "3. Skip or double-check any order marked **REVIEW** (the data sources disagree on its last price).",
            "4. Tomorrow, update your holdings file (ticker,shares plus a `CASH` row) from the broker and pass it with `--holdings`.",
            "",
            "## 1. SELL orders (execute first)",
            "",
        ]
    )
    md.extend(_block(sells, "SELL", 1))
    md.extend(["## 2. BUY orders", ""])
    md.extend(_block(buys, "BUY", len(sells) + 1))
    band_skipped = dict(summary.get("band_skipped", {}) or {})
    if band_skipped:
        md.extend(["## Skipped by the no-trade band", ""])
        md.extend([f"- **{_md_cell(t)}**: {_md_cell(why)}" for t, why in band_skipped.items()])
        md.append("")
    md.extend(
        [
            "---",
            "*Estimates use the last close; real fills, fees and taxes depend on your broker. Not investment advice.*",
            "",
        ]
    )
    return "\n".join(md)


# ---------------------------------------------------------------------------
# Stage 7.5: Optional Walk-Forward Historical Backtest & CPCV Validation
# ---------------------------------------------------------------------------


class _CSZScoreStep(BaseTransform):
    """Stateless cross-sectional MAD-winsorized z-score step for CPCV ML pipelines."""

    is_stateful = False

    def __init__(
        self,
        input_col: str = "raw_ml_sig",
        output_col: str = "signal",
        universe_col: str = "in_universe",
        scale_col: Optional[str] = None,
    ) -> None:
        super().__init__(name="CSZScoreStep", description="Cross-sectional MAD-winsorized z-score.")
        self.input_col = input_col
        self.output_col = output_col
        self.universe_col = universe_col
        self.scale_col = scale_col

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Any = None) -> "_CSZScoreStep":
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        univ = out[self.universe_col] if self.universe_col in out.columns else None
        z_s = _cs_zscore_series(out[self.input_col], universe=univ)
        if self.scale_col and self.scale_col in out.columns:
            z_s = z_s * pd.to_numeric(out[self.scale_col], errors="coerce")
        out[self.output_col] = z_s
        return out


def _summarize_walk_forward_series(
    net_ret: pd.Series,
    gross_ret: pd.Series,
    bench_ret: pd.Series,
    rf_daily: pd.Series,
    turnover_s: pd.Series,
    costs_s: pd.Series,
    portfolio_mode: str,
    capital: float,
) -> Dict[str, Any]:
    """Compute net, gross, excess, and active performance metrics over an out-of-sample window."""
    r = net_ret.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    n_obs = len(r)
    if n_obs < 5:
        return {"n_days": int(n_obs)}
    g = gross_ret.reindex(r.index).fillna(0.0)
    b = bench_ret.reindex(r.index).fillna(0.0)
    rf = rf_daily.reindex(r.index).fillna(0.0)

    eq = (1.0 + r).cumprod()
    total_ret = float(eq.iloc[-1] - 1.0)
    cagr = float(max(float(eq.iloc[-1]), 1e-12) ** (float(ANN_FACTOR) / float(n_obs)) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if n_obs > 1 else 0.0
    ex_r = r - (0.0 if portfolio_mode == "market_neutral" else rf)
    ex_vol = float(ex_r.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if n_obs > 1 else 0.0
    net_sharpe = float((ex_r.mean() * float(ANN_FACTOR)) / ex_vol) if ex_vol > 1e-12 else 0.0

    ex_g = g - (0.0 if portfolio_mode == "market_neutral" else rf)
    g_vol = float(ex_g.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if n_obs > 1 else 0.0
    gross_sharpe = float((ex_g.mean() * float(ANN_FACTOR)) / g_vol) if g_vol > 1e-12 else 0.0

    act_r = (r - b) if portfolio_mode in ("benchmark_relative", "long_only") else ex_r
    # Beta-neutral active return stream for DSR comparison against dollar-neutral Stage 5 TrialRegistry trials
    dsr_r = (r - b) if portfolio_mode in ("benchmark_relative", "long_only") else r
    te_ann = float(act_r.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if n_obs > 1 else 0.0
    act_ann = float(act_r.mean() * float(ANN_FACTOR))
    info_ratio = float(act_ann / te_ann) if te_ann > 1e-12 else 0.0
    max_dd = float(((eq / eq.cummax()) - 1.0).min())

    rebal_to = turnover_s.reindex(r.index).fillna(0.0)
    rebal_days = rebal_to[rebal_to > 1e-8]
    avg_1w_to_pct = float(0.5 * rebal_days.mean() * 100.0) if len(rebal_days) else 0.0
    ann_1w_to_pct = float(0.5 * rebal_to.sum() * (float(ANN_FACTOR) / float(n_obs)) * 100.0)
    tot_cost = float(costs_s.reindex(r.index).fillna(0.0).sum())

    return {
        "n_days": int(n_obs),
        "start": r.index[0].strftime("%Y-%m-%d"),
        "end": r.index[-1].strftime("%Y-%m-%d"),
        "total_return": total_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "net_sharpe": net_sharpe,
        "gross_sharpe": gross_sharpe,
        "active_ann_return": act_ann,
        "tracking_error": te_ann,
        "information_ratio": info_ratio,
        "max_drawdown": max_dd,
        "avg_rebalance_one_way_turnover_pct": avg_1w_to_pct,
        "ann_one_way_turnover_pct": ann_1w_to_pct,
        "total_costs": tot_cost,
        "total_costs_bps_of_initial_cap": (tot_cost / float(capital) * 1e4) if capital > 0.0 else 0.0,
        "eval_series": act_r,
        "dsr_series": dsr_r,
        "net_returns": r,
        "equity_curve": eq,
    }


def run_walk_forward_backtest_validation(
    panel: pd.DataFrame,
    alpha_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    forecast_bundle: Dict[str, Any],
    market: EquityMarket,
    benchmark_ret: pd.Series,
    rf_annual: pd.Series,
    latest_date: pd.Timestamp,
    portfolio_mode: str = "benchmark_relative",
    primary_optimizer: str = "garleanu_pedersen",
    capital: float = 100_000.0,
    run_cpcv: bool = False,
    commission_rate: float = COMMISSION_RATE,
    min_commission: float = 0.0,
    ic_prior: str = "sceptical",
) -> Dict[str, Any]:
    """
    Strictly causal walk-forward historical simulation comparing ``GarleanuPedersenOptimizer``
    against ``ConstrainedMeanVarianceOptimizer`` and the market benchmark via ``BacktestEngine``.

    The backtest follows the rules of the daily run where a rebalance every 21 bars can:

    * Forecast size. On every date the forecasts are sized by the IC a run on that date would have used
      (``causal_ic_path``): the Stage 5 calibration under ``ic_prior`` on the daily ICs known by then. Under the
      sceptical prior the forecasts start at zero, the portfolio starts as the lowest-active-risk one, and it
      takes active risk only as the record of the signal grows. (Before, a fixed IC of 0.030 sized every
      forecast, about twice the active risk the daily run takes on the two live universes.)
    * Mandate. The limits of ``construct_optimal_portfolios`` per mode. In ``long_only`` no absolute limit on
      the style beta is set: the live limit is a band around the no-view portfolio of the day
      (``_reachable_beta_band``), which a fixed limit cannot express, and a fixed +/-0.25 cannot be met under
      the caps per name on a concentrated index, where the optimizer's relax step then ignores the forecasts.
    * Costs. Spread, taxes and the broker's commission with its minimum per order (``min_commission``); as on
      the order sheet, no trade is made whose minimum commission exceeds ``MAX_MIN_COMMISSION_SHARE`` of it.

    Not mirrored, and stated in the report: the daily run trades every day inside a no-trade band where the
    backtest rebalances every 21 bars; the regime scalar of the day; the long-only bar on stocks with a forecast
    more than one standard error below zero; whole shares. Risk comes from point-in-time ``FactorRiskModel``
    forecasts, so no end-of-sample volatility leaks backward. The out-of-sample active or excess return stream
    is evaluated with ``PSR``, ``DSR`` (against the full Stage 5 ``TrialRegistry``), ``MinTRL``, the Ledoit-Wolf
    (2008) HAC Sharpe test, and optionally ``BacktestEngine.run_cpcv()`` on the ``RandomFourierFeaturesRidge``
    sleeve.
    """
    if ic_prior not in IC_PRIOR_CHOICES:
        raise ValueError(f"ic_prior must be one of {IC_PRIOR_CHOICES}, got {ic_prior!r}.")
    min_comm = float(min_commission or 0.0)
    if not np.isfinite(min_comm) or min_comm < 0.0:
        raise ValueError(f"min_commission must be finite and >= 0, got {min_commission!r}.")
    import copy
    from factorlab.backtesting.cpcv import PrecomputedPipeline

    sub = panel.loc[panel.index.get_level_values(0) <= latest_date].copy()
    combs_hist = alpha_bundle["combinations"]
    bt_df = sub[["open", "high", "low", "close", "ret", "in_universe"]].copy()
    bt_df["signal"] = combs_hist["alpha_composite"].reindex(bt_df.index)

    u_dates = bt_df.index.get_level_values(0).unique().sort_values()
    tickers_all = sorted(bt_df.index.get_level_values(1).unique().astype(str))
    n_assets = len(tickers_all)
    risk_model: FactorRiskModel = risk_bundle["risk_model"]
    is_multi_exchange = market.calendar_min_share is not None

    # Locate earliest bar where BOTH FactorRiskModel and walk-forward alpha_composite are populated
    sig_counts = bt_df["signal"].notna().groupby(level=0).sum().reindex(u_dates, fill_value=0).to_numpy(dtype=int)
    k_sig = next((idx for idx, cnt in enumerate(sig_counts) if cnt >= min(3, n_assets)), len(u_dates))
    k_risk = len(u_dates)
    for idx in range(max(40, k_sig), len(u_dates)):
        try:
            b_mat, _, _ = risk_model.factor_structure(u_dates[idx], tickers_all, on_missing="drop")
            if len(b_mat) >= min(3, n_assets):
                k_risk = idx
                break
        except ValueError:
            continue

    signal_lag = 1
    bt_window = max(63, k_risk + 1, k_sig + 1 + signal_lag)
    if len(u_dates) <= bt_window + 20:
        return {
            "enabled": True,
            "available": False,
            "reason": f"Insufficient post-warmup history ({len(u_dates)} bars vs {bt_window} warmup).",
        }

    # Causal point-in-time universe benchmark by the live rule of Stage 6 on every date: capitalization weights
    # once at least half the members have a market cap (the median for a member without one), equal weights
    # before. Capitalizations alone, where known, made this an index of one stock for the weeks in which the
    # first share counts of a history arrive. Weights are carried over up to 3 closed-exchange holiday bars.
    bench_cap_from: Optional[pd.Timestamp] = None
    w_bench_cap_days = pd.Series(False, index=u_dates)
    if "mkt_cap" in sub.columns and sub["mkt_cap"].gt(0.0).any():
        basis_s, cap_days = cap_weight_basis(sub, return_coverage=True)
        cap_wide = basis_s.where(sub["in_universe"]).unstack(level=1).reindex(index=u_dates, columns=tickers_all)
        w_bench_cap_days = cap_days.reindex(u_dates).fillna(False).astype(bool)
        if w_bench_cap_days.any():
            bench_cap_from = pd.Timestamp(w_bench_cap_days.index[int(np.argmax(w_bench_cap_days.to_numpy()))])
        if is_multi_exchange:
            cap_wide = cap_wide.ffill(limit=3)
        cap_sum = cap_wide.sum(axis=1)
        w_bench_wide = cap_wide.div(cap_sum.where(cap_sum > 0.0), axis=0)
        empty_d = w_bench_wide.sum(axis=1).fillna(0.0) <= 0.0
        if empty_d.any():
            w_bench_wide.loc[empty_d] = 1.0 / float(max(n_assets, 1))
        w_bench_wide = w_bench_wide.fillna(0.0)
    else:
        w_bench_wide = pd.DataFrame(1.0 / float(max(n_assets, 1)), index=u_dates, columns=tickers_all, dtype=float)
    hist_bench: Any = w_bench_wide.stack(future_stack=True).reindex(bt_df.index).fillna(0.0)

    # Exact mark-to-market return stream of the tracked in-universe cap-weighted benchmark (matching BacktestEngine holiday hold)
    px_wide_bt = sub["close"].unstack(level=1).reindex(index=u_dates, columns=tickers_all)
    if is_multi_exchange:
        px_wide_bt = px_wide_bt.ffill(limit=3)
    else:
        px_wide_bt = px_wide_bt.ffill(limit=1)
    ret_wide_bt = px_wide_bt.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    univ_bench_ret = (w_bench_wide.shift(1).fillna(w_bench_wide) * ret_wide_bt).sum(axis=1)

    sector_hist = sub["sector"]
    country_hist = sub["country"]
    multi_country = is_multi_exchange and int(country_hist.nunique()) > 1
    groups_hist = {"sector": sector_hist, "country": country_hist} if multi_country else {"sector": sector_hist}

    # The IC a run on each date would have used (Stage 5 on what was known then) times the causal Barra specific
    # volatility: the Grinold-Kahn scaling of Stage 5/6 in 1-day units (ic=None in the optimizers)
    in_univ_hist: pd.Series = alpha_bundle["in_universe"].reindex(combs_hist.index).fillna(False).astype(bool)
    ml_live = (
        combs_hist["wf_cost_sdf_21d"].notna() if "wf_cost_sdf_21d" in combs_hist.columns else combs_hist["alpha_21d"].notna()
    )
    fwd_21_hist = _causal_forward_returns(sub["close"], 21, latest_date)
    prior_means = IC_PRIOR_MEANS[ic_prior]
    ic_floor = float(IC_PRIOR_FLOORS[ic_prior])
    ic_comp_path = causal_ic_path(
        combs_hist["alpha_composite"].where(in_univ_hist),
        fwd_21_hist,
        21,
        u_dates,
        prior_ic=float(prior_means["composite_21"]),
        ic_floor=ic_floor,
        preferred=in_univ_hist & ml_live,
    )
    ic_21_path = causal_ic_path(
        combs_hist["alpha_21d"].where(in_univ_hist),
        fwd_21_hist,
        21,
        u_dates,
        prior_ic=float(prior_means[21]),
        ic_floor=ic_floor,
        preferred=in_univ_hist & ml_live,
    )
    row_dates = bt_df.index.get_level_values(0)
    ic_comp_rows = pd.Series(ic_comp_path.reindex(row_dates).to_numpy(dtype=float), index=bt_df.index).clip(0.0, 0.10)
    ic_21_rows = pd.Series(ic_21_path.reindex(row_dates).to_numpy(dtype=float), index=bt_df.index).clip(0.0, 0.10)
    spec_var_wide = (
        risk_model.specific_variances()
        .reindex(index=u_dates, columns=tickers_all)
        .clip(lower=1e-10)
    )
    if is_multi_exchange:
        spec_var_wide = spec_var_wide.ffill(limit=3)
    row_med_var = spec_var_wide.median(axis=1).fillna(0.015 ** 2)
    spec_vol_wide = np.sqrt(spec_var_wide.T.fillna(row_med_var).T.clip(lower=1e-10))
    spec_rows = spec_vol_wide.stack(future_stack=True).reindex(bt_df.index).fillna(0.015) / np.sqrt(21.0)
    spec_scale = ic_comp_rows * spec_rows  # the scale of the three Gârleanu-Pedersen sleeves (``unit_scale_1d``)
    raw_bt_sig = bt_df["signal"].copy()
    # The single-period forecast of Stage 5: 0.65 of the 21-day sleeve and 0.35 of the composite, each at its IC
    z21_hist = combs_hist["alpha_21d"].reindex(bt_df.index) if "alpha_21d" in combs_hist.columns else raw_bt_sig
    blend_hist = 0.65 * ic_21_rows * z21_hist.fillna(0.0) + 0.35 * ic_comp_rows * raw_bt_sig.fillna(0.0)
    bt_df["signal"] = blend_hist.where(raw_bt_sig.notna()) * spec_rows

    common_bt_kw: Dict[str, Any] = {
        "window_size": int(bt_window),
        "risk_model": risk_model,
        "ic": None,
        "buy_cost": sub["buy_cost"],
        "sell_cost": sub["sell_cost"],
        "holding_period": 21,
        "on_infeasible": "relax",
    }

    if portfolio_mode == "benchmark_relative":
        max_act = max(0.035, min(0.08, 1.5 / float(max(n_assets, 1))))
        g_bounds: Dict[str, Any] = {"sector": {"*": (-0.06, 0.06)}}
        if multi_country:
            g_bounds["country"] = {"*": (-0.08, 0.08)}
        f_bounds = {"beta": (-0.15, 0.15)} if "beta" in risk_bundle["style_columns"] else None
        mandate_bt_kw: Dict[str, Any] = {
            "risk_aversion": 3.0,
            "benchmark": hist_bench,
            "tracking_error": 0.045,
            "max_active_weight": max_act,
            "min_weight": 0.0,
            "max_weight": 1.0,
            "budget": 1.0,
            "fully_invested": True,
            "dollar_neutral": False,
            "groups": groups_hist,
            "group_bounds": g_bounds,
            "factor_bounds": f_bounds,
        }
    elif portfolio_mode == "long_only":
        max_w = min(0.15, max(0.06, 2.5 / float(max(n_assets, 1))))
        g_bounds = {"sector": {"*": (0.0, 0.30)}}
        if multi_country:
            g_bounds["country"] = {"*": (0.0, 0.40)}
        f_bounds = None  # the live band moves with the no-view portfolio of the day (see the docstring)
        mandate_bt_kw = {
            "risk_aversion": 2.5,
            "benchmark": hist_bench,
            "active_risk": True,
            "relative": False,
            "min_weight": 0.0,
            "max_weight": max_w,
            "budget": 1.0,
            "fully_invested": True,
            "dollar_neutral": False,
            "groups": groups_hist,
            "group_bounds": g_bounds,
            "factor_bounds": f_bounds,
        }
    else:
        max_ls = min(0.08, max(0.04, 2.0 / float(max(n_assets, 1))))
        g_bounds = {"sector": {"*": (-0.05, 0.05)}}
        if multi_country:
            g_bounds["country"] = {"*": (-0.06, 0.06)}
        f_bounds = {k: (-0.10, 0.10) for k in ("beta", "size") if k in risk_bundle["style_columns"]}
        mandate_bt_kw = {
            "risk_aversion": 6.0,
            "benchmark": None,
            "max_volatility": 0.10,
            "min_weight": -max_ls,
            "max_weight": max_ls,
            "budget": 1.0,
            "fully_invested": False,
            "dollar_neutral": True,
            "groups": groups_hist,
            "group_bounds": g_bounds,
            "factor_bounds": f_bounds or None,
        }

    def _build_cost_model() -> CompositeCostModel:
        models: List[Any] = [
            (
                PerTradeCommissionModel(min_fee=min_comm, rate=float(commission_rate))
                if min_comm > 0.0
                else FixedCommissionModel(rate=float(commission_rate))
            ),
            SpreadCostModel(
                spreads=2.0 * sub["half_spread"],
                half_spread_factor=0.5,
                default_spread=2.0 * DEFAULT_HALF_SPREAD,
            ),
        ]
        tax_map = {t: float(market.tax_rate_of(t)) for t in tickers_all if float(market.tax_rate_of(t)) > 0.0}
        if tax_map:
            models.append(TransactionTaxModel(rates=tax_map))
        if portfolio_mode == "market_neutral" and float(market.short_borrow_rate) > 0.0:
            models.append(
                FundingCostModel(
                    rates=float(market.short_borrow_rate),
                    mode="short_borrow",
                    rates_are_annual=True,
                    ann_factor=ANN_FACTOR,
                )
            )
        return CompositeCostModel(models)

    # Pre-attenuate the 3 multi-horizon sleeves by their exact Gârleanu-Pedersen persistence multipliers m(phi_k)
    gp_gamma = float(mandate_bt_kw["risk_aversion"])
    gp_kappa, gp_rho = 6.0, 0.99
    # The decays, the discount and the cost aversion are per bar and this portfolio is rebuilt every 21 bars, so the
    # policy is solved per step of 21 bars. The sleeves are average daily returns over 21 days already.
    gp_step: Dict[str, float] = {"bars_per_step": 21.0, "signal_horizon": 21.0}
    bt_df_gp = bt_df.copy()
    if {"alpha_5d", "alpha_21d", "alpha_63d"} <= set(combs_hist.columns):
        gp_blend = pd.Series(0.0, index=bt_df.index, dtype=float)
        gp_has = pd.Series(False, index=bt_df.index, dtype=bool)
        for s_key in ("alpha_5d", "alpha_21d", "alpha_63d"):
            m_k = GarleanuPedersenOptimizer.step_multiplier(HORIZON_DECAYS[s_key], gp_gamma, gp_kappa, gp_rho, **gp_step)
            s_val = combs_hist[s_key].reindex(bt_df.index)
            gp_has = gp_has | s_val.notna()
            gp_blend = gp_blend + float(HORIZON_PRIORS[s_key] * m_k) * s_val.fillna(0.0)
        bt_df_gp["signal"] = gp_blend.where(gp_has, np.nan) * spec_scale

    gp_bt_opt = GarleanuPedersenOptimizer(
        tcost_aversion=gp_kappa,
        alpha_decay=0.0,
        discount_factor=gp_rho,
        **gp_step,
        **common_bt_kw,
        **mandate_bt_kw,
    )
    cmvo_bt_opt = ConstrainedMeanVarianceOptimizer(
        turnover_penalty=0.0005,
        **common_bt_kw,
        **mandate_bt_kw,
    )

    strat_gp = Strategy(
        name="WalkForward_GarleanuPedersen",
        data_pipeline=PrecomputedPipeline(bt_df_gp),
        optimizer=gp_bt_opt,
        cost_model=_build_cost_model(),
        rebal_freq=21,
        verbose=False,
    )
    strat_cmvo = Strategy(
        name="WalkForward_ConstrainedMVO",
        data_pipeline=PrecomputedPipeline(bt_df),
        optimizer=cmvo_bt_opt,
        cost_model=_build_cost_model(),
        rebal_freq=21,
        verbose=False,
    )

    eng_kw = {
        "initial_capital": float(capital),
        "verbose": False,
        "ann_factor": ANN_FACTOR,
        "signal_lag": signal_lag,
        "tradable_col": "in_universe",
        "holiday_hold_bars": 3 if is_multi_exchange else 0,
        # As on the order sheet: no order whose minimum commission is more than MAX_MIN_COMMISSION_SHARE of it
        "min_trade_notional": (min_comm / MAX_MIN_COMMISSION_SHARE) if min_comm > 0.0 else 0.0,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        eng_gp = BacktestEngine(strat_gp, bt_df_gp, **eng_kw)
        res_gp = eng_gp.run_backtest()
        eng_cmvo = BacktestEngine(strat_cmvo, bt_df, **eng_kw)
        res_cmvo = eng_cmvo.run_backtest()

    rf_daily = (1.0 + rf_annual.loc[:latest_date]) ** (1.0 / float(ANN_FACTOR)) - 1.0
    ext_b_ret = benchmark_ret.loc[:latest_date]
    b_ret = univ_bench_ret.loc[:latest_date]
    gp_stats = _summarize_walk_forward_series(
        res_gp["returns"],
        res_gp["gross_returns"],
        b_ret,
        rf_daily,
        res_gp["turnover"],
        res_gp["t-costs"],
        portfolio_mode,
        capital,
    )
    cmvo_stats = _summarize_walk_forward_series(
        res_cmvo["returns"],
        res_cmvo["gross_returns"],
        b_ret,
        rf_daily,
        res_cmvo["turnover"],
        res_cmvo["t-costs"],
        portfolio_mode,
        capital,
    )
    if gp_stats.get("n_days", 0) < 10:
        return {"enabled": True, "available": False, "reason": "Fewer than 10 active out-of-sample backtest bars."}

    # Tracked in-universe benchmark & external ETF benchmark reference metrics on exact same OOS window
    oos_idx = gp_stats["net_returns"].index
    b_oos = b_ret.reindex(oos_idx).fillna(0.0)
    rf_oos = rf_daily.reindex(oos_idx).fillna(0.0)
    b_eq = (1.0 + b_oos).cumprod()
    b_vol = float(b_oos.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if len(b_oos) > 1 else 0.0
    b_ex = b_oos - rf_oos
    b_ex_vol = float(b_ex.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if len(b_ex) > 1 else 0.0
    ext_oos = ext_b_ret.reindex(oos_idx).fillna(0.0)
    ext_eq = (1.0 + ext_oos).cumprod()
    bench_stats = {
        "n_days": int(len(b_oos)),
        "cagr": float(max(float(b_eq.iloc[-1]), 1e-12) ** (float(ANN_FACTOR) / float(len(b_oos))) - 1.0),
        "ann_vol": b_vol,
        "net_sharpe": float((b_ex.mean() * float(ANN_FACTOR)) / b_ex_vol) if b_ex_vol > 1e-12 else 0.0,
        "max_drawdown": float(((b_eq / b_eq.cummax()) - 1.0).min()),
        "external_etf_cagr": float(max(float(ext_eq.iloc[-1]), 1e-12) ** (float(ANN_FACTOR) / float(len(ext_oos))) - 1.0),
        "equity_curve": b_eq,
    }
    ext_ex = ext_oos - rf_oos
    ext_ex_vol = float(ext_ex.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if len(ext_ex) > 1 else 0.0
    bench_stats["fund"] = {
        "cagr": bench_stats["external_etf_cagr"],
        "ann_vol": float(ext_oos.std(ddof=1) * np.sqrt(float(ANN_FACTOR))) if len(ext_oos) > 1 else 0.0,
        "net_sharpe": float((ext_ex.mean() * float(ANN_FACTOR)) / ext_ex_vol) if ext_ex_vol > 1e-12 else 0.0,
        "max_drawdown": float(((ext_eq / ext_eq.cummax()) - 1.0).min()),
    }

    # PSR, DSR (on beta-neutral active returns against Stage 5 TrialRegistry), MinTRL & Ledoit-Wolf HAC test
    reg_eval = copy.deepcopy(forecast_bundle["trial_registry"])
    tid_gp = reg_eval.log(
        gp_stats["dsr_series"],
        name="walk_forward_garleanu_pedersen",
        params={"optimizer": "garleanu_pedersen", "portfolio_mode": portfolio_mode},
    )
    tid_cmvo = reg_eval.log(
        cmvo_stats["dsr_series"],
        name="walk_forward_constrained_mvo",
        params={"optimizer": "constrained_mvo", "portfolio_mode": portfolio_mode},
    )
    dsr_tbl = reg_eval.deflated_sharpe(method="mc")
    for st_dict, tid in ((gp_stats, tid_gp), (cmvo_stats, tid_cmvo)):
        st_dict["psr"] = float(dsr_tbl.loc[tid, "psr"]) if tid in dsr_tbl.index else np.nan
        st_dict["dsr"] = float(dsr_tbl.loc[tid, "dsr"]) if tid in dsr_tbl.index else np.nan
        mtrl = float(
            minimum_track_record_length(
                st_dict["dsr_series"], benchmark_sr=0.0, confidence=0.95, ann_factor=ANN_FACTOR
            ).iloc[0]
        )
        st_dict["min_trl_days"] = mtrl if np.isfinite(mtrl) else None
        st_dict["min_trl_years"] = (mtrl / float(ANN_FACTOR)) if np.isfinite(mtrl) else None

    try:
        lw_diff = sharpe_difference_test(
            gp_stats["dsr_series"], cmvo_stats["dsr_series"], method="hac", ann_factor=ANN_FACTOR
        )
    except ValueError:
        lw_diff = None

    cpcv_summary: Optional[Dict[str, Any]] = None
    ml_frame: pd.DataFrame = alpha_bundle.get("ml_frame", pd.DataFrame())
    sleeve_cols: List[str] = list(alpha_bundle.get("sleeve_cols", []))
    if run_cpcv:
        if ml_frame.empty or len(sleeve_cols) < 2 or len(u_dates) < bt_window + 60:
            cpcv_summary = {
                "available": False,
                "reason": f"Insufficient post-warmup history for 5-fold CPCV ({len(u_dates)} bars vs {bt_window + 60} required).",
            }
        else:
            cpcv_in = sub[["open", "high", "low", "close", "ret", "in_universe"]].join(
                ml_frame[[*sleeve_cols, "target_21d"]], how="left"
            )
            cpcv_in["spec_scale"] = spec_scale
            cpcv_pipe = Pipeline(
                [
                    (
                        "rff_alpha",
                        RandomFourierFeaturesRidge(
                            feature_cols=sleeve_cols,
                            target_col="target_21d",
                            output_col="raw_ml_sig",
                            n_random_features=96,
                            gamma=(0.5, 1.0, 2.0),
                            shrinkage=2.0,
                            horizon=22,
                            random_state=42,
                        ),
                    ),
                    ("cs_norm", _CSZScoreStep("raw_ml_sig", "signal", "in_universe", scale_col="spec_scale")),
                ]
            )
            if primary_optimizer == "garleanu_pedersen":
                opt_cpcv: Any = GarleanuPedersenOptimizer(
                    tcost_aversion=gp_kappa,
                    alpha_decay=0.12,
                    discount_factor=gp_rho,
                    **gp_step,
                    **common_bt_kw,
                    **mandate_bt_kw,
                )
            else:
                opt_cpcv = copy.deepcopy(cmvo_bt_opt)
            strat_cpcv = Strategy(
                name=f"CPCV_{primary_optimizer}",
                data_pipeline=cpcv_pipe,
                optimizer=opt_cpcv,
                cost_model=_build_cost_model(),
                rebal_freq=21,
                verbose=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", UserWarning)
                try:
                    eng_cpcv = BacktestEngine(strat_cpcv, cpcv_in, **eng_kw)
                    cpcv_res = eng_cpcv.run_cpcv(n_splits=5, n_test_splits=2, embargo_pct=0.01, log=None)
                    c_sum = cpcv_res.summary()
                    eval_paths = (
                        cpcv_res.paths.sub(b_ret.reindex(cpcv_res.paths.index).fillna(0.0), axis=0)
                        if portfolio_mode != "market_neutral"
                        else cpcv_res.paths
                    )
                    act_srs: List[float] = []
                    for col_p in eval_paths.columns:
                        s_p = eval_paths[col_p].dropna().astype(float)
                        sd_p = float(s_p.std(ddof=1)) if len(s_p) > 1 else 0.0
                        act_srs.append(
                            float(s_p.mean() / sd_p * np.sqrt(float(ANN_FACTOR))) if sd_p > 1e-12 else 0.0
                        )
                    sr_series = pd.Series(act_srs, dtype=float)
                    cpcv_summary = {
                        "available": True,
                        "n_splits": 5,
                        "n_test_splits": 2,
                        "n_paths": int(c_sum.get("n_paths", len(cpcv_res.path_stats))),
                        "n_fits": int(c_sum.get("n_fits", 0)),
                        "purge_bars": int(cpcv_res.config.get("purge_bars", 0)),
                        "sharpe_median": float(sr_series.median()),
                        "sharpe_mean": float(sr_series.mean()),
                        "sharpe_min": float(sr_series.min()),
                        "sharpe_max": float(sr_series.max()),
                        "positive_sharpe_share": float((sr_series > 0.0).mean()),
                        "raw_total_sharpe_median": float(cpcv_res.path_stats["sharpe"].median()),
                    }
                except Exception as exc:
                    cpcv_summary = {"available": False, "reason": str(exc)}

    # How the forecasts were sized over the evaluated window, and what of the daily run is not mirrored
    ic_window = ic_comp_path.loc[pd.Timestamp(gp_stats["start"]) : pd.Timestamp(gp_stats["end"])]
    with_view = ic_window[ic_window > 0.0]
    construction = {
        "ic_prior": ic_prior,
        "ic_first": float(ic_window.iloc[0]) if len(ic_window) else None,
        "ic_last": float(ic_window.iloc[-1]) if len(ic_window) else None,
        "ic_mean": float(ic_window.mean()) if len(ic_window) else None,
        "ic_max": float(ic_window.max()) if len(ic_window) else None,
        "first_date_with_forecasts": str(with_view.index[0].date()) if len(with_view) else None,
        "share_of_days_with_forecasts": float(len(with_view) / len(ic_window)) if len(ic_window) else 0.0,
        "rebalance_bars": 21,
        "commission_rate": float(commission_rate),
        "min_commission": min_comm,
        "min_trade_value": (min_comm / MAX_MIN_COMMISSION_SHARE) if min_comm > 0.0 else 0.0,
        # The index of the backtest: capitalization weights from this date (half the members have a market cap),
        # equal weights before it; None when it is equal-weighted throughout
        "benchmark_cap_weighted_from": str(bench_cap_from.date()) if bench_cap_from is not None else None,
        "benchmark_equal_weighted_days": int((~w_bench_cap_days.loc[pd.Timestamp(gp_stats["start"]) : pd.Timestamp(gp_stats["end"])]).sum()),
        "not_mirrored": [
            "daily trading inside the no-trade band (the backtest rebalances every 21 bars)",
            "the regime scalar of the day",
            "the long-only bar on stocks with a forecast more than one standard error below zero",
            "whole shares",
        ],
    }

    return {
        "enabled": True,
        "available": True,
        "construction": construction,
        "n_trials_total": int(dsr_tbl.attrs.get("n_trials", reg_eval.n_trials)),
        "n_trials_effective": float(dsr_tbl.attrs.get("n_effective", reg_eval.n_trials)),
        "expected_max_sharpe_null": float(dsr_tbl.attrs.get("expected_max_sharpe", 0.0)),
        "garleanu_pedersen": gp_stats,
        "constrained_mvo": cmvo_stats,
        "benchmark": bench_stats,
        "sharpe_diff_gp_vs_cmvo": lw_diff,
        "cpcv": cpcv_summary,
    }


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
    backtest_bundle: Optional[Dict[str, Any]] = None,
) -> List[Tuple[plt.Figure, str]]:
    """Build clean Matplotlib figures for embedding into the self-contained HTML report."""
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

    # Figure 3: Risk Model Style Exposures, Sector Allocation & Euler Systematic/Specific Variance Breakdown
    fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(13.2, 4.2))
    w_t = portfolio_bundle["target_weights"]
    has_bm_fig = portfolio_mode in ("benchmark_relative", "long_only")
    w_b = portfolio_bundle["benchmark_weights"] if has_bm_fig else pd.Series(0.0, index=w_t.index)
    act_w = w_t - w_b
    exp_lat = risk_bundle["exposures_latest"].reindex(w_t.index).fillna(0.0)
    style_cols = [c for c in risk_bundle["style_columns"] if c in exp_lat.columns]
    if style_cols:
        port_style_exp = (exp_lat[style_cols].T @ act_w).sort_values()
        ax3a.barh(port_style_exp.index, port_style_exp.to_numpy(dtype=float), color="#1b64be", alpha=0.85)
        ax3a.axvline(0.0, color="#444444", linewidth=0.9)
        ax3a.set_title("Active Barra Style Exposures (z)", fontsize=10)
        ax3a.grid(axis="x", alpha=0.25)
    sec_df = pd.DataFrame(
        {
            "Target": w_t.groupby(enriched_forecasts["sector"]).sum() * 100.0,
            "Benchmark": w_b.groupby(enriched_forecasts["sector"]).sum() * 100.0,
        }
    ).fillna(0.0).sort_values("Target", ascending=True)
    y3 = np.arange(len(sec_df))
    ax3b.barh(y3 + 0.16, sec_df["Target"], height=0.32, color="#1b64be", label="Target (%)")
    if has_bm_fig:
        ax3b.barh(y3 - 0.16, sec_df["Benchmark"], height=0.32, color="#bdbdbd", label="Benchmark (%)")
    ax3b.set_yticks(y3)
    ax3b.set_yticklabels(list(sec_df.index), fontsize=8.5)
    ax3b.set_title("Sector Allocation (%)", fontsize=10)
    ax3b.legend(loc="lower right", frameon=False, fontsize=8)
    ax3b.grid(axis="x", alpha=0.25)

    ra = portfolio_bundle.get("risk_attribution", {})
    grp_shares = pd.Series(ra.get("group_risk_share_pct", {"factor": 50.0, "specific": 50.0}), dtype=float).sort_values()
    c3 = ["#2ca25f" if idx == "specific" else "#1b64be" for idx in grp_shares.index]
    ax3c.barh(list(grp_shares.index), grp_shares.to_numpy(dtype=float), color=c3, alpha=0.88)
    ax3c.axvline(0.0, color="#444444", linewidth=0.9)
    ax3c.set_xlabel("Variance Share (%)")
    ax3c.set_title("Euler Risk Attribution (%)", fontsize=10)
    ax3c.grid(axis="x", alpha=0.25)
    fig3.tight_layout()
    figs.append(
        (
            fig3,
            f"Ex-ante FactorRiskModel active style exposures, sector weights, and Euler risk decomposition "
            f"(Systematic Factor {ra.get('factor_risk_share_pct', 0.0):.1f}% vs Specific {ra.get('specific_risk_share_pct', 0.0):.1f}%; "
            f"Ledoit-Wolf QIS Vol cross-check {portfolio_bundle.get('predicted_vol_qis_ann', 0.0) * 100:.1f}%).",
        )
    )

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

    # Optional Figure 6: Walk-Forward Historical Backtest Net Equity Curve & Drawdown (--backtest)
    if backtest_bundle and backtest_bundle.get("available"):
        gp_bt = backtest_bundle["garleanu_pedersen"]
        cm_bt = backtest_bundle["constrained_mvo"]
        bm_bt = backtest_bundle["benchmark"]
        fig6, (ax6a, ax6b) = plt.subplots(2, 1, figsize=(9.8, 4.8), sharex=True)
        eq_gp = gp_bt["equity_curve"]
        eq_cm = cm_bt["equity_curve"]
        eq_bm = bm_bt["equity_curve"]
        ax6a.plot(eq_gp.index, eq_gp.to_numpy(dtype=float), color="#1b64be", linewidth=1.6, label=f"Dynamic GP (Net SR {gp_bt['net_sharpe']:+.2f})")
        ax6a.plot(eq_cm.index, eq_cm.to_numpy(dtype=float), color="#2ca25f", linewidth=1.3, label=f"Constrained Conic MVO (Net SR {cm_bt['net_sharpe']:+.2f})")
        if portfolio_mode != "market_neutral":
            ax6a.plot(eq_bm.index, eq_bm.to_numpy(dtype=float), color="#444444", linestyle="--", linewidth=1.1, label=f"The same stocks by market value (SR {bm_bt['net_sharpe']:+.2f})")
        ax6a.set_ylabel(f"Net Wealth ({ccy}1.00)")
        ax6a.set_title(
            f"Walk-Forward Out-of-Sample Net Performance ({gp_bt['start']} to {gp_bt['end']}, Net of Spread/Comm/FTT)",
            fontsize=11,
        )
        ax6a.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax6a.grid(alpha=0.25)

        dd_gp = (eq_gp / eq_gp.cummax() - 1.0) * 100.0
        dd_cm = (eq_cm / eq_cm.cummax() - 1.0) * 100.0
        ax6b.plot(dd_gp.index, dd_gp.to_numpy(dtype=float), color="#1b64be", linewidth=1.2, label="Dynamic GP Drawdown (%)")
        ax6b.plot(dd_cm.index, dd_cm.to_numpy(dtype=float), color="#2ca25f", linewidth=1.0, alpha=0.85, label="Conic MVO Drawdown (%)")
        ax6b.set_ylabel("Drawdown (%)")
        ax6b.legend(loc="lower left", frameon=False, fontsize=8.5)
        ax6b.grid(alpha=0.25)
        fig6.tight_layout()
        figs.append(
            (
                fig6,
                f"Walk-forward OOS simulation (signal_lag=1, 21d rebalance): GP DSR={gp_bt.get('dsr', np.nan):.2f} "
                f"across {backtest_bundle['n_trials_total']} trials ({backtest_bundle['n_trials_effective']:.1f} effective).",
            )
        )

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
    backtest_bundle: Optional[Dict[str, Any]] = None,
    data_quality: Optional[Dict[str, Any]] = None,
    paper_bundle: Optional[Dict[str, Any]] = None,
    sizing: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Write ``latest.html``, ``forecast_<date>.html``, ``latest_forecasts.csv``,
    ``latest_orders.csv``, ``orders_<date>.md`` (broker-ready SELL-then-BUY ticket list),
    ``whats_new.md``, ``latest.json``, and update ``signal_state.json``. With a paper portfolio
    (``paper_bundle``) the report gains its section and ``paper_portfolio_history.csv``.
    """
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    as_of_str = latest_date.strftime("%Y-%m-%d")
    ccy = market.currency_symbol

    # Combine forecast table with portfolio weights & Euler risk contributions for CSV & HTML display
    ftable = forecast_bundle["forecast_table"].copy()
    ftable["target_weight_pct"] = portfolio_bundle["target_weights"].reindex(ftable.index) * 100.0
    ftable["gp_weight_pct"] = portfolio_bundle["gp_weights"].reindex(ftable.index) * 100.0
    ftable["gp_aim_weight_pct"] = portfolio_bundle["gp_aim_weights"].reindex(ftable.index) * 100.0
    ftable["cmvo_weight_pct"] = portfolio_bundle["cmvo_weights"].reindex(ftable.index) * 100.0
    ftable["benchmark_weight_pct"] = portfolio_bundle["benchmark_weights"].reindex(ftable.index) * 100.0
    release_risk = risk_bundle.get("release_risk")
    if release_risk is not None and len(release_risk["table"]):    # daily specific volatility, ordinary day and day of results
        release_table = release_risk["table"].reindex(ftable.index)
        ftable["ordinary_day_vol_pct"] = release_table["ordinary_day_vol"] * 100.0
        ftable["release_day_vol_pct"] = release_table["release_day_vol"] * 100.0
    ftable["active_weight_pct"] = ftable["target_weight_pct"] - (
        0.0 if portfolio_mode == "market_neutral" else ftable["benchmark_weight_pct"]
    )
    ra = portfolio_bundle.get("risk_attribution", {})
    mkt_exp = dict(portfolio_bundle.get("market_exposure") or {})
    ftable["euler_risk_share_pct"] = (
        ra.get("euler_risk_share_pct", pd.Series(0.0, index=ftable.index)).reindex(ftable.index).fillna(0.0)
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

    data_gaps = describe_data_gaps(notes)
    status_items: List[Tuple[str, str]] = [("warning", g) for g in data_gaps]
    done = dict(portfolio_bundle.get("executed") or {})
    if done and portfolio_mode != "market_neutral" and float(done.get("idle_cash_share", 0.0)) > 0.10:
        status_items.append(
            (
                "watch",
                f"After the orders {float(done['idle_cash_share']) * 100:.0f}% of the account stays in cash: {int(done['n_names'])} of "
                f"{int(done['n_names_target'])} target positions are large enough to buy. A larger --capital, --max-names or an index fund fits this account better.",
            )
        )
    if done and float(done.get("unranked_share", 0.0)) > 0.005:
        status_items.append(
            (
                "watch",
                f"{', '.join(done['unranked'])} ({float(done['unranked_share']) * 100:.0f}% of the account) has no price or forecast today and is kept. "
                "The volatility, beta and tracking error leave it out.",
            )
        )
    if bsum.get("unpriced_holdings"):
        status_items.append(("warning", f"No price for the holding(s) {', '.join(bsum['unpriced_holdings'])}: the account value is incomplete. Do not trade before this is solved."))
    if notes.get("simulated"):
        status_items.append(
            ("warning", "SIMULATED DATA: prices and fundamentals come from SyntheticYahoo, not live market quotes.")
        )
    surv = notes.get("survivorship")
    price_info = dict(notes.get("price_source") or {})
    recovered_delisted = list(price_info.get("recovered_delisted", []) or [])
    recovered_all = list(price_info.get("recovered", []) or [])
    survivorship_warning = ""
    if surv is not None and getattr(surv, "severity", "none") != "none":
        if "sp500_pit" in str(notes.get("universe", "")).lower() or getattr(surv, "point_in_time", False):
            miss_dep = list(getattr(surv, "departed_missing_ids", []) or [])
            survivorship_warning = (
                f"Survivorship audit ({surv.severity.upper()}): {notes['universe']}. "
                + (
                    f"{len(recovered_delisted)} delisted/departed name(s) recovered from Tiingo/Massive "
                    f"({', '.join(recovered_delisted[:10])}{'...' if len(recovered_delisted) > 10 else ''}); "
                    if recovered_delisted
                    else ""
                )
                + (
                    f"{len(miss_dep)} departed member(s) still lack prices "
                    f"({', '.join(map(str, miss_dep[:10]))}{'...' if len(miss_dep) > 10 else ''}), so historical factor "
                    "statistics remain somewhat optimistic."
                    if miss_dep
                    else "historical statistics may still be mildly optimistic."
                )
                + (
                    ""
                    if price_info.get("mode") == "delisting_aware" or notes.get("simulated")
                    else f" Set {TIINGO_API_KEY_ENV} / {MASSIVE_API_KEY_ENV} to recover delisted names (--price-source auto)."
                )
            )
        else:
            survivorship_warning = (
                f"Survivorship audit ({surv.severity.upper()}): {notes['universe']}. "
                f"Historical factor statistics are overstated on fixed current constituent lists; use --universe sp500_pit for survivorship-aware US research."
            )
        status_items.append(("warning", survivorship_warning))
    elif recovered_delisted:
        status_items.append(
            (
                "good",
                f"Survivorship: {len(recovered_delisted)} delisted name(s) recovered from Tiingo/Massive "
                f"({', '.join(recovered_delisted[:10])}{'...' if len(recovered_delisted) > 10 else ''}).",
            )
        )
    if price_info and not notes.get("simulated"):
        counts = dict(price_info.get("source_counts", {}) or {})
        cnt_txt = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -int(kv[1])))
        lvl = "warning" if price_info.get("error") else ("good" if recovered_all else "info")
        extra = ""
        if recovered_all:
            extra += f" Recovered: {', '.join(recovered_all[:12])}{'...' if len(recovered_all) > 12 else ''}."
        if price_info.get("not_fetched"):
            nf = list(price_info["not_fetched"])
            extra += f" Not fetched (request cap; retried next run): {', '.join(nf[:10])}{'...' if len(nf) > 10 else ''}."
        if price_info.get("name_mismatches"):
            extra += f" Rejected for company-name mismatch: {', '.join(list(price_info['name_mismatches'])[:8])}."
        status_items.append(
            (lvl, f"Price source ({price_info.get('mode', 'yahoo')}): {price_info.get('reason', '')}. Tickers by source: {cnt_txt}.{extra}")
        )
    dq = dict(data_quality or {})
    if dq.get("flags"):
        flag_txt = "; ".join(
            f"{f['ticker']} Yahoo {f['yahoo_close']:,.2f} vs {f['reference_source']} {f['reference_close']:,.2f} ({f['diff_pct']:+.2f}%)"
            for f in dq["flags"][:8]
        )
        status_items.append(
            (
                "warning",
                f"Cross-source price check: {len(dq['flags'])} of {dq.get('checked', 0)} order(s) differ by more than "
                f"{dq.get('tolerance_pct', 2.0):.1f}% and are marked REVIEW in latest_orders.csv: {flag_txt}.",
            )
        )
    elif dq.get("enabled") and int(dq.get("checked", 0) or 0) == 0:
        status_items.append(
            (
                "watch",
                "Cross-source price check: no order price could be compared with a second source"
                + (f" ({_without_keys(list(dq['errors'])[0])[:160]})" if dq.get("errors") else "")
                + ". Compare the last closes with your broker before sending orders.",
            )
        )
    elif dq.get("enabled"):
        status_items.append(
            (
                "good",
                f"Cross-source price check: {dq.get('checked', 0)} largest order(s) agree with Tiingo/Massive within "
                f"{dq.get('tolerance_pct', 2.0):.1f}%"
                + (f" ({len(dq.get('unverified', []))} unverified)" if dq.get("unverified") else "")
                + ".",
            )
        )
    unaff_ws = list(portfolio_bundle.get("unaffordable_whole_share", []) or [])
    if unaff_ws:
        status_items.append(
            (
                "info",
                f"Whole-share affordability ({ccy}{bsum['capital']:,.0f} capital): excluded {len(unaff_ws)} high-ticket "
                f"stock(s) whose 1-share price exceeds 20% of NAV ({', '.join(unaff_ws[:10])}); pass --fractional if your broker supports fractional shares.",
            )
        )
    if portfolio_bundle.get("max_names_dropped"):
        status_items.append(
            (
                "info",
                f"--max-names {portfolio_bundle.get('max_names')}: kept the {portfolio_bundle.get('n_target_names')} largest "
                f"positions and dropped {len(portfolio_bundle['max_names_dropped'])} small one(s).",
            )
        )
    if bsum.get("n_band_skipped"):
        status_items.append(
            (
                "info",
                f"No-trade band {bsum.get('no_trade_band_pct', 0.0):.2f}% NAV: {bsum['n_band_skipped']} small or "
                f"cost-ineffective trade(s) skipped ({', '.join(list(bsum.get('band_skipped', {}))[:10])}).",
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
    n_cat_all = len(EQUITY_FACTORS) + len([c for c in factor_bundle["available_names"] if c in FINNHUB_FACTOR_META])
    status_items.append(
        (
            "info",
            f"Factor catalogue: {len(factor_bundle['available_names'])}/{n_cat_all} factors active "
            f"({len(factor_bundle['by_origin']['style'])} style, {len(factor_bundle['by_origin']['published'])} published SOTA, "
            f"{len(factor_bundle['by_origin']['new'])} novel FactorLab) + walk-forward Cost-Aware SDF/Ridge/GBDT/IPCA/RFF/PP sleeves; "
            f"{len(passing_factors)} pass BHY FDR <= 10%.",
        )
    )
    status_items.append(
        (
            "info",
            f"Euler risk attribution ({ra.get('basis', 'portfolio')}): "
            f"{ra.get('factor_risk_share_pct', 0.0):.1f}% systematic factor risk vs "
            f"{ra.get('specific_risk_share_pct', 0.0):.1f}% stock-specific risk "
            f"(Ledoit-Wolf QIS vol cross-check {portfolio_bundle.get('predicted_vol_qis_ann', 0.0) * 100:.2f}%)."
            + (
                f" CAPM market beta {float(mkt_exp.get('portfolio_market_beta', 0.0)):.2f} "
                f"(Barra style beta {float(mkt_exp.get('active_style_beta_z', 0.0)):+.2f}z; "
                f"market = {float(mkt_exp.get('total_market_var_share_pct', 0.0)):.1f}% of unhedged total variance, "
                f"{float(mkt_exp.get('active_market_var_share_pct', 0.0)):.1f}% of active TE variance)."
                if mkt_exp and portfolio_mode != "market_neutral"
                else ""
            ),
        )
    )
    if backtest_bundle and backtest_bundle.get("available"):
        gp_bt = backtest_bundle["garleanu_pedersen"]
        cm_bt = backtest_bundle["constrained_mvo"]
        status_items.append(
            (
                "good" if gp_bt["net_sharpe"] > 0.0 else "info",
                f"Walk-forward OOS backtest ({gp_bt['start']}..{gp_bt['end']}): "
                f"GP Net Sharpe {gp_bt['net_sharpe']:+.2f} (IR {gp_bt['information_ratio']:+.2f}, "
                f"PSR {gp_bt.get('psr', np.nan):.2f}, DSR {gp_bt.get('dsr', np.nan):.2f}, "
                f"1-way TO {gp_bt['avg_rebalance_one_way_turnover_pct']:.1f}%) vs "
                f"Conic MVO Net Sharpe {cm_bt['net_sharpe']:+.2f} (1-way TO {cm_bt['avg_rebalance_one_way_turnover_pct']:.1f}%).",
            )
        )
    elif backtest_bundle and backtest_bundle.get("enabled"):
        status_items.append(
            ("watch", f"Walk-forward OOS backtest skipped: {backtest_bundle.get('reason', 'insufficient history')}")
        )

    # How much of the forecast rests on the signal's own record
    ic_cal = forecast_bundle["ic_calibration"]
    ic_prior_mode = str(forecast_bundle.get("ic_prior", "sceptical"))
    c21 = ic_cal["composite_21"]
    eff_h = dict(forecast_bundle.get("effective_ic_by_horizon") or {})
    raw_txt = (
        f"{float(c21['raw_ic']):+.3f} (t {float(c21['ic_t']):+.2f}) over {int(c21['n_dates'])} days"
        if np.isfinite(float(c21.get("raw_ic", np.nan)))
        else f"not measurable yet ({int(c21['n_dates'])} days)"
    )
    if float(forecast_bundle["effective_ic_21d"]) <= 0.0:
        status_items.append(
            (
                "watch",
                f"Forecast calibration ({ic_prior_mode} prior): the composite signal's out-of-sample 21-day IC is "
                f"{raw_txt}, which is no evidence of skill. Its return forecasts are set to zero"
                + (
                    ", so the portfolio has no view today: the target is the lowest-active-risk portfolio the limits allow."
                    if float(eff_h.get("21", 0.0)) <= 0.0
                    else "; the 21-day signal still carries a forecast."
                ),
            )
        )
    else:
        status_items.append(
            (
                "info",
                f"Forecast calibration ({ic_prior_mode} prior): the composite signal's out-of-sample 21-day IC is "
                f"{raw_txt}; its record carries {float(c21.get('evidence_weight', 0.0)):.0%} of the weight, so the "
                f"forecasts use an IC of {float(forecast_bundle['effective_ic_21d']):+.3f}."
                + (
                    " By horizon: "
                    + ", ".join(f"{k}d {float(eff_h[k]):+.3f}" for k in ("5", "21", "63") if k in eff_h)
                    + " (a horizon at +0.000 adds no forecast)."
                    if eff_h
                    else ""
                ),
            )
        )
    history_table: Optional[pd.DataFrame] = None
    hist_ev = forecast_bundle.get("history_evidence")
    if hist_ev and int((hist_ev.get("skill") or {}).get("n", 0) or 0) > 0:
        hist_item, history_table = _history_evidence_status_and_table(hist_ev)
        status_items.append(hist_item)
    if ic_prior_mode == "literature":
        status_items.append(
            (
                "watch",
                "The 'literature' prior credits the signal with the skill of published factors before its own record "
                "shows any; use the default 'sceptical' prior for orders you intend to trade.",
            )
        )
    releases_soon, releases_later = release_lines(
        dict(notes.get("releases_ahead") or {}), release_risk, latest_date, weights_after_orders(blotter).to_dict(),
        float(bsum.get("capital", 0.0) or 0.0), market.currency, whole="portfolio",
    )
    status_items.extend(("warning", line) for line in releases_soon)
    if releases_later:
        status_items.append(("info", releases_later))
    release_sentence = release_check_sentence(release_risk)
    if release_sentence:
        status_items.append(("info", release_sentence))
    elif notes.get("release_risk_error"):
        status_items.append(("info", f"The calendar of results could not be fitted ({notes['release_risk_error']}). No forecast or order depends on it."))
    relaxed = {str(k): float(v) for k, v in dict((portfolio_bundle.get("primary_diagnostics") or {}).get("relaxed") or {}).items()}
    if relaxed:
        status_items.append(
            (
                "warning",
                "The optimizer could not meet every limit and gave way on: "
                + ", ".join(f"{k} by {v:.4f}" for k, v in sorted(relaxed.items(), key=lambda kv: -abs(kv[1]))[:6])
                + ". The weights then follow the limits more than the forecasts; review the target before trading.",
            )
        )
    no_view = dict(portfolio_bundle.get("long_only_no_view") or {})
    if no_view.get("band_widened") and abs(float(no_view.get("beta_exposure", 0.0))) > 0.25:
        band_lo, band_hi = no_view["beta_band"]
        status_items.append(
            (
                "info",
                f"Long-only style-beta limit set to {band_lo:+.2f} .. {band_hi:+.2f} (z-score against the cap-weighted "
                f"benchmark): with the per-name cap the lowest-active-risk portfolio sits at "
                f"{float(no_view['beta_exposure']):+.2f}, so +/-0.25 around the benchmark itself cannot be reached.",
            )
        )
    guard = dict(portfolio_bundle.get("long_only_guard") or {})
    if guard:
        g_rule = str(guard.get("rule", "evidence"))
        g_n, g_univ = int(guard.get("n_barred", 0) or 0), int(guard.get("n_universe", 0) or 0)
        g_share = float(guard.get("barred_benchmark_weight", 0.0) or 0.0)
        g_names = ", ".join(list(guard.get("barred") or [])[:12]) + (" ..." if g_n > 12 else "")
        if g_rule == "evidence":
            g_k = float(guard.get("se_multiple") or LONG_ONLY_GUARD_SE)
            g_low = guard.get("lowest_t_ratio")
            if g_n:
                g_text = (
                    f"Long-only bar (evidence rule): {g_n} of {g_univ} stocks ({g_share:.0%} of the benchmark) are barred "
                    f"from new purchases, their forecast being more than {g_k:g} standard error(s) below zero: {g_names}. "
                    "Any other stock with a negative forecast may be held, under its benchmark weight, where that keeps "
                    "the portfolio near the index."
                )
            elif int(guard.get("n_marked_down", 0) or 0) and not bool(guard.get("applied")):
                g_text = (
                    f"Long-only bar (evidence rule): no stock is barred. {int(guard['n_marked_down'])} stock(s) have a "
                    f"forecast more than {g_k:g} standard error(s) below zero, but barring them would leave too few "
                    "names, sectors or countries to fill the caps."
                )
            else:
                g_text = (
                    "Long-only bar (evidence rule): no stock is barred. The signal's record puts the lowest forecast "
                    f"{abs(float(g_low or 0.0)):.2f} standard errors below zero and a bar needs more than {g_k:g}, so a stock "
                    "with a negative forecast may be held, under its benchmark weight, where that keeps the portfolio "
                    "near the index."
                )
        elif g_rule == "sign":
            g_text = (
                f"Long-only bar (sign rule): {g_n} of {g_univ} stocks ({g_share:.0%} of the benchmark) are barred from new "
                "purchases because their forecast or score is not positive, whatever its size"
                + ("." if bool(guard.get("applied")) else " (not applied: too few stocks would be left).")
            )
        else:
            g_text = "Long-only bar is off: the optimizer alone trades each forecast against active risk."
        status_items.append(("info", g_text))
    comm_info = dict(notes.get("commission") or {})
    if comm_info:
        status_items.append(
            (
                "info",
                f"Broker costs assumed ({comm_info.get('source', 'market default')}): commission "
                f"{float(comm_info.get('commission_bps', 0.0)):.1f} bps of the trade value, minimum "
                f"{ccy}{float(comm_info.get('min_commission', 0.0)):.2f} per order; no order under "
                f"{ccy}{float(bsum.get('min_order_value', 0.0)):,.0f} is sent. Commission on this sheet: "
                f"{ccy}{float(bsum.get('total_commission', 0.0)):,.2f}.",
            )
        )
    if sizing and sizing.get("available"):
        share = float(sizing.get("share_of_account", 0.0))
        status_items.append(
            (
                "info" if share > 0.0 else "watch",
                f"Sizing guide (Treynor-Black): expected active return {float(sizing['alpha_gross_ann']) * 100:+.2f}% a year, "
                f"{float(sizing['alpha_net_ann']) * 100:+.2f}% after trading costs ({sizing.get('turnover_source')}), "
                f"against {float(sizing['residual_vol_ann']) * 100:.1f}% of risk the index does not carry. "
                + (
                    "That supports the whole account in this stock portfolio."
                    if share >= 0.995
                    else (
                        f"That supports about {share:.0%} of the account in this stock portfolio and the rest in the "
                        f"index fund ({market.benchmark})."
                        if share > 0.0
                        else f"That supports no stock portfolio today: the index fund ({market.benchmark}) is the better holding."
                    )
                )
                + " A guide only; the orders below are sized for the whole capital.",
            )
        )
    paper_table: Optional[pd.DataFrame] = None
    if paper_bundle is not None and paper_bundle.get("scorecard"):
        paper_items, paper_table = _paper_status_and_table(paper_bundle, ccy)
        status_items.extend(paper_items)

    # Persist run summary into signal_state.json
    current_summary = _jsonable(
        {
            "as_of": as_of_str,
            "run_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
            "market": market.key,
            "portfolio_mode": portfolio_mode,
            "optimizer": primary_optimizer,
            "score": "alpha_composite",
            "regime": risk_bundle["regime_label"],
            "regime_scalar": round(float(risk_bundle["regime_scalar"]), 4) if np.isfinite(float(risk_bundle["regime_scalar"])) else None,
            "long": top_names,
            "short": bot_names,
            "passing": passing_factors,
            "scores": {t: float(v) for t, v in ftable["alpha_composite"].items()},
            "exp_active_21d_pct": {t: float(v) for t, v in ftable["exp_active_21d_pct"].items()},
            "target_weights": {t: float(v) / 100.0 for t, v in ftable["target_weight_pct"].items()},
        },
        digits=6,
    )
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

    after = {**portfolio_bundle, **dict(portfolio_bundle.get("executed") or {})}   # what the orders lead to
    html_rep.key_figures(
        [
            (
                "21d Portfolio Active Alpha",
                f"{after['exp_portfolio_active_21d_pct']:+.2f}%",
                f"{after['exp_portfolio_active_ann_pct']:+.2f}% annualized",
            ),
            (
                "Ex-Ante Vol / TE",
                f"{after['predicted_vol_ann'] * 100:.1f}%",
                (
                    f"TE {after['predicted_te_ann'] * 100:.2f}% | "
                    f"Specific risk {ra.get('specific_risk_share_pct', 0.0):.0f}%"
                )
                if portfolio_mode == "benchmark_relative"
                else f"QIS {portfolio_bundle.get('predicted_vol_qis_ann', 0.0) * 100:.1f}% | Specific {ra.get('specific_risk_share_pct', 0.0):.0f}%",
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

    if paper_bundle is not None and paper_table is not None:
        html_rep.heading("Paper Portfolio (hypothetical, carried from run to run)")
        html_rep.paragraph(
            "Each run fills the previous run's orders at the close of the next trading day (commission with its "
            "minimum, half-spread and purchase tax included), credits dividends and marks the positions to market. "
            "The benchmark account puts the same capital into the index fund at the close of the first fills and pays "
            "no costs. Today's orders are measured against these positions.",
            muted=True,
        )
        paper_fig = _paper_portfolio_figure(paper_bundle.get("history"), ccy, str(market.benchmark))
        if paper_fig is not None:
            html_rep.figure(paper_fig, caption="Value of the paper account and of the benchmark account, marked at each close.")
        html_rep.table(
            paper_table,
            index_label="Measure",
            caption=(
                "Bias statistic: standard deviation of daily returns divided by the volatility predicted the day before. "
                "Realised IC: rank correlation of each stored forecast with the return that followed."
            ),
        )

    if history_table is not None:
        html_rep.heading("Forecast Evidence on the Out-of-Sample History")
        html_rep.paragraph(
            "Each past day is scored as the paper portfolio scores a live day: the composite scores of the 21 trading "
            "days before it, each as a portfolio long the favoured and short the disfavoured stocks with no market "
            "exposure, on that day's returns alone. The scores are walk-forward (models trained on earlier data only), "
            "but this is a backtest of today's code on today's universe: it shows how the daily check would have read "
            "and on what kind of days the scores earn, and it is no substitute for the live record.",
            muted=True,
        )
        html_rep.table(
            history_table,
            index_label="Measure",
            caption=(
                "Odds: capital of a bet against 'the scores earn nothing' at fair odds; 20 to 1 is the 5% level and holds "
                "however often it is read. The return of a score portfolio on a day is the correlation between scores and "
                "returns times how far stocks moved apart, so the fifths show where the money is made and lost."
            ),
        )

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
        backtest_bundle=backtest_bundle,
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
        "euler_risk_share_pct",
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
        "euler_risk_share_pct": "{:+.2f}%",
    }
    html_rep.table(
        ftable[forecast_cols],
        formats=forecast_formats,
        index_label="Ticker",
        caption=f"All {len(ftable)} investable universe stocks ranked by 21-day calibrated active return forecast (Euler risk shares sum to 100.0%).",
    )

    html_rep.heading("Actionable Order Blotter (Whole Shares)" if not bsum.get("fractional") else "Actionable Order Blotter (Fractional Shares)")
    orders_md_name = f"orders_{as_of_str}.md"
    try:
        import html as _html_mod

        html_rep._parts.append(  # raw link: HtmlReport.paragraph escapes all markup
            f'<p><strong>Broker-ready ticket list:</strong> <a href="{_html_mod.escape(orders_md_name)}">'
            f"{_html_mod.escape(orders_md_name)}</a> (SELL orders first, then BUY; suggested limit prices, "
            f"est. costs incl. FTT, REVIEW flags). Machine-readable: <a href=\"latest_orders.csv\">latest_orders.csv</a>.</p>"
        )
    except Exception:
        html_rep.paragraph(f"Broker-ready ticket list: {orders_md_name} (SELL first, then BUY).")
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
        "limit_price",
        "current_weight_pct",
        "executed_weight_pct",
        "euler_risk_share_pct",
        "trade_value",
        "comm_spread_cost",
        "ftt_tax_cost",
        "total_cost",
        "cost_bps",
        "exp_active_21d_pct",
        "status",
    ]
    order_cols = [c for c in order_cols if c in blotter.columns]
    qty_fmt = "{:,.4f}" if bsum.get("fractional") else "{:,d}"
    order_formats = {
        "current_shares": qty_fmt if blotter["current_shares"].dtype.kind == "i" or bsum.get("fractional") else "{:,.4f}",
        "target_shares": qty_fmt if blotter["target_shares"].dtype.kind == "i" or bsum.get("fractional") else "{:,.4f}",
        "trade_shares": ("{:+,.4f}" if bsum.get("fractional") or blotter["trade_shares"].dtype.kind != "i" else "{:+,d}"),
        "price": "{:,.2f}",
        "limit_price": "{:,.2f}",
        "current_weight_pct": "{:.2f}%",
        "executed_weight_pct": "{:.2f}%",
        "euler_risk_share_pct": "{:+.2f}%",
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
            f"(cash before {ccy}{bsum.get('cash_before', bsum['capital']):,.2f}, "
            f"cash residual {ccy}{bsum['cash_residual']:,.2f})."
        ),
    )

    html_rep.heading("Fundamental Factor Risk Model, Euler Attribution & Market Regime")
    html_rep.figure(figs[2][0], caption=figs[2][1])
    html_rep.figure(figs[3][0], caption=figs[3][1])

    if backtest_bundle and backtest_bundle.get("available") and len(figs) >= 6:
        html_rep.heading("Walk-Forward Historical Backtest & Multiple-Testing Deflation")
        bt_how = dict(backtest_bundle.get("construction") or {})
        if bt_how:
            ccy_bt = market.currency_symbol
            first_view = bt_how.get("first_date_with_forecasts")
            html_rep.paragraph(
                "The backtest follows the rules of the daily run where a rebalance every "
                f"{int(bt_how.get('rebalance_bars', 21))} bars can. On every date the forecasts are sized by the IC a "
                f"run on that date would have used ({bt_how.get('ic_prior')} prior, only the ICs known by then): "
                f"{float(bt_how.get('ic_first') or 0.0):+.3f} at the start of the window, "
                f"{float(bt_how.get('ic_mean') or 0.0):+.3f} on average, {float(bt_how.get('ic_last') or 0.0):+.3f} at "
                "the end"
                + (
                    f"; the first date with a forecast is {first_view}, and before it the portfolio is the one with "
                    "the lowest active risk the limits allow"
                    if first_view
                    else "; no date has a forecast, so the portfolio is the one with the lowest active risk throughout"
                )
                + ". Costs are spread, taxes and commission"
                + (
                    f" with its minimum of {ccy_bt}{float(bt_how.get('min_commission', 0.0)):,.2f} an order (no trade "
                    f"under {ccy_bt}{float(bt_how.get('min_trade_value', 0.0)):,.0f})"
                    if float(bt_how.get("min_commission", 0.0) or 0.0) > 0.0
                    else ""
                )
                + ". Not mirrored: "
                + "; ".join(str(x) for x in bt_how.get("not_mirrored", []))
                + "."
                + (
                    (
                        f" The index it is measured against is equal-weighted on "
                        f"{int(bt_how['benchmark_equal_weighted_days']):,} days of the window"
                        + (
                            f" and weighted by market value from {bt_how['benchmark_cap_weighted_from']}, the first "
                            "date on which half its members have a known share count"
                            if bt_how.get("benchmark_cap_weighted_from")
                            else ", since no share counts are known"
                        )
                        + "."
                    )
                    if int(bt_how.get("benchmark_equal_weighted_days", 0) or 0) > 0
                    else ""
                ),
                muted=True,
            )
        html_rep.figure(figs[5][0], caption=figs[5][1])
        gp_bt = backtest_bundle["garleanu_pedersen"]
        cm_bt = backtest_bundle["constrained_mvo"]
        bm_bt = backtest_bundle["benchmark"]
        bt_rows = pd.DataFrame(
            [
                {
                    "Strategy": "Gârleanu-Pedersen Dynamic",
                    "CAGR": gp_bt["cagr"] * 100.0,
                    "Ann Vol": gp_bt["ann_vol"] * 100.0,
                    "Net Sharpe": gp_bt["net_sharpe"],
                    "Info Ratio": gp_bt["information_ratio"],
                    "Max DD": gp_bt["max_drawdown"] * 100.0,
                    "1W TO / Rebal": gp_bt["avg_rebalance_one_way_turnover_pct"],
                    "Total Costs": gp_bt["total_costs"],
                    "PSR": gp_bt.get("psr", np.nan),
                    "DSR": gp_bt.get("dsr", np.nan),
                },
                {
                    "Strategy": "Constrained Conic MVO",
                    "CAGR": cm_bt["cagr"] * 100.0,
                    "Ann Vol": cm_bt["ann_vol"] * 100.0,
                    "Net Sharpe": cm_bt["net_sharpe"],
                    "Info Ratio": cm_bt["information_ratio"],
                    "Max DD": cm_bt["max_drawdown"] * 100.0,
                    "1W TO / Rebal": cm_bt["avg_rebalance_one_way_turnover_pct"],
                    "Total Costs": cm_bt["total_costs"],
                    "PSR": cm_bt.get("psr", np.nan),
                    "DSR": cm_bt.get("dsr", np.nan),
                },
                {
                    "Strategy": "Benchmark (the same stocks by market value)",
                    "CAGR": bm_bt["cagr"] * 100.0,
                    "Ann Vol": bm_bt["ann_vol"] * 100.0,
                    "Net Sharpe": bm_bt["net_sharpe"],
                    "Info Ratio": 0.0,
                    "Max DD": bm_bt["max_drawdown"] * 100.0,
                    "1W TO / Rebal": 0.0,
                    "Total Costs": 0.0,
                    "PSR": np.nan,
                    "DSR": np.nan,
                },
                {
                    "Strategy": f"Index fund ({market.benchmark})",
                    "CAGR": bm_bt.get("fund", {}).get("cagr", np.nan) * 100.0,
                    "Ann Vol": bm_bt.get("fund", {}).get("ann_vol", np.nan) * 100.0,
                    "Net Sharpe": bm_bt.get("fund", {}).get("net_sharpe", np.nan),
                    "Info Ratio": np.nan,
                    "Max DD": bm_bt.get("fund", {}).get("max_drawdown", np.nan) * 100.0,
                    "1W TO / Rebal": 0.0,
                    "Total Costs": 0.0,
                    "PSR": np.nan,
                    "DSR": np.nan,
                },
            ]
        ).set_index("Strategy")
        html_rep.table(
            bt_rows,
            formats={
                "CAGR": "{:+.2f}%",
                "Ann Vol": "{:.2f}%",
                "Net Sharpe": "{:+.2f}",
                "Info Ratio": "{:+.2f}",
                "Max DD": "{:.2f}%",
                "1W TO / Rebal": "{:.1f}%",
                "Total Costs": "{:,.2f}",
                "PSR": "{:.2f}",
                "DSR": "{:.2f}",
            },
            index_label="Strategy",
            caption=(
                f"Out-of-sample walk-forward simulation ({gp_bt['start']} to {gp_bt['end']}, {gp_bt['n_days']} trading days); "
                f"DSR deflated against {backtest_bundle['n_trials_total']} logged trials."
            ),
        )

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
    orders_md_p = out_dir / orders_md_name
    md_p = out_dir / "whats_new.md"
    json_p = out_dir / "latest.json"

    html_rep.save(latest_html_p)
    write_text_atomic(dated_html_p, latest_html_p.read_text(encoding="utf-8"))
    write_text_atomic(forecasts_csv_p, ftable.to_csv())
    write_text_atomic(orders_csv_p, blotter.to_csv())
    tax_lots_df = portfolio_bundle.get("tax_lot_trades")
    tax_lots_csv_p = out_dir / "latest_tax_lot_disposals.csv"
    has_tax_lots_csv = isinstance(tax_lots_df, pd.DataFrame) and not tax_lots_df.empty
    if has_tax_lots_csv:
        write_text_atomic(tax_lots_csv_p, tax_lots_df.to_csv(index=False))
    paper_history_p = out_dir / PAPER_HISTORY_NAME
    if paper_bundle is not None and isinstance(paper_bundle.get("history"), pd.DataFrame):
        write_text_atomic(paper_history_p, paper_bundle["history"].to_csv())

    # Broker-ready ticket list (SELL first, then BUY) with the warnings a trader must see before sending orders
    order_warnings: List[str] = []
    if notes.get("simulated"):
        order_warnings.append("SIMULATED DATA (SyntheticYahoo): do not trade these orders.")
    if bsum.get("unpriced_holdings"):
        order_warnings.append(
            f"DO NOT TRADE before checking {', '.join(bsum['unpriced_holdings'])}: no price was found for these holdings, so the account "
            "value above is too small and every order is sized on it. Correct the ticker, or add a 'price' column to the holdings file."
        )
    kept_txt = [t for t in dict(bsum.get("frozen_holdings") or {}) if t not in (bsum.get("unpriced_holdings") or [])]
    if kept_txt:
        order_warnings.append(f"Kept without a forecast today (no fresh price): {', '.join(kept_txt)}. Look at them yourself.")
    order_warnings.extend(data_gaps)
    order_warnings.extend(releases_soon)
    if dq.get("enabled") and int(dq.get("checked", 0) or 0) == 0:
        order_warnings.append("No order price could be compared with a second source: compare the last closes with your broker first.")
    for d, names_then in dict(notes.get("prices_after_the_scores") or {}).items():
        order_warnings.append(
            f"The order prices of {len(names_then)} stock(s) are the closes of {d}, a day on which only some of the exchanges "
            f"were open; the scores are of {latest_date.date()}."
        )
    if risk_bundle["regime_label"] != "calm":
        order_warnings.append(
            f"Market regime {risk_bundle['regime_label'].upper()} (stress prob {risk_bundle['stress_prob']:.0%}): "
            f"risk budget scaled to {risk_bundle['regime_scalar']:.2f}x; consider smaller or staggered orders."
        )
    for f_rec in dq.get("flags", []) or []:
        order_warnings.append(
            f"REVIEW {f_rec['ticker']}: Yahoo close {f_rec['yahoo_close']:,.2f} vs {f_rec['reference_source']} "
            f"{f_rec['reference_close']:,.2f} ({f_rec['diff_pct']:+.2f}% on {f_rec['date']}); check the live quote."
        )
    if survivorship_warning:
        order_warnings.append(survivorship_warning)
    if price_info.get("error"):
        order_warnings.append(f"Price source fallback: {price_info.get('reason', '')}")
    if float(bsum.get("cash_after", 0.0)) < -0.005 * max(float(bsum.get("capital", 0.0)), 1.0):
        order_warnings.append(
            f"Estimated cash after trades is negative ({ccy}{float(bsum['cash_after']):,.2f}): this needs margin or short sale proceeds."
        )
    if relaxed:
        order_warnings.append(
            "The optimizer could not meet every limit ("
            + ", ".join(sorted(relaxed))
            + "): the target follows the limits more than the forecasts. Review it before sending any order."
        )
    if float(forecast_bundle["effective_ic_21d"]) <= 0.0 and float(eff_h.get("21", 0.0)) <= 0.0:
        order_warnings.append(
            "No forecasting skill is measured today: these orders move the account to the lowest-active-risk portfolio "
            "the limits allow, not toward stocks the model favours."
        )
    if sizing and sizing.get("available") and float(sizing.get("share_of_account", 1.0)) < 0.995:
        order_warnings.append(
            f"Sizing guide (Treynor-Black): the evidence supports about {float(sizing['share_of_account']):.0%} of the "
            f"account in this stock portfolio and the rest in the index fund ({market.benchmark}); the orders below are "
            "sized for the whole account value."
        )
    if paper_bundle is not None:
        order_warnings.append(
            "Paper portfolio: these orders are booked in the ledger at the next trading day's close; nothing is sent to a broker."
        )
    write_text_atomic(
        orders_md_p,
        render_broker_orders_markdown(
            blotter,
            bsum,
            as_of=as_of_str,
            market_name=f"{market.name} ({market.currency})",
            currency_symbol=ccy,
            portfolio_mode=f"{portfolio_mode}, {primary_optimizer}",
            warnings_list=order_warnings,
        ),
    )

    hedge_ov = bsum.get("market_hedge_overlay")
    hedge_md_line = (
        f"- **Market Beta & Pure-Alpha Hedge Overlay**: CAPM `beta = {float(hedge_ov['portfolio_market_beta']):.2f}` "
        f"(Barra style beta `{float(mkt_exp.get('active_style_beta_z', 0.0)):+.2f}z`) -> optional short "
        f"`{ccy}{float(hedge_ov['short_hedge_notional']):,.2f}` of `{hedge_ov['benchmark_etf']}` isolates pure alpha "
        f"(hedged vol `{float(hedge_ov.get('hedged_pure_alpha_vol_ann', 0.0)) * 100:.2f}%`)"
        if isinstance(hedge_ov, Mapping) and float(hedge_ov.get("short_hedge_notional", 0.0) or 0.0) > 0.0
        else ""
    )

    md_lines = [
        f"# {title}",
        f"*{subtitle}*",
        "",
        "## Key Portfolio & Forecast Metrics",
        f"- **Expected 21-Day Active Return**: `{after['exp_portfolio_active_21d_pct']:+.2f}%` "
        f"(`{after['exp_portfolio_active_ann_pct']:+.2f}%` annualized)",
        f"- **Ex-Ante Annualized Vol / Tracking Error**: `{after['predicted_vol_ann'] * 100:.2f}%` / "
        f"`{after['predicted_te_ann'] * 100:.2f}%` (Ledoit-Wolf QIS Vol `{portfolio_bundle.get('predicted_vol_qis_ann', 0.0) * 100:.2f}%`)",
        f"- **Euler Risk Attribution**: `{ra.get('factor_risk_share_pct', 0.0):.1f}%` systematic factor risk vs "
        f"`{ra.get('specific_risk_share_pct', 0.0):.1f}%` stock-specific risk",
        *([hedge_md_line] if hedge_md_line else []),
        f"- **Gârleanu-Pedersen Trade Rate**: `a = {portfolio_bundle['gp_trade_rate']:.3f}`",
        f"- **Orders**: `{bsum['n_buys']} BUY`, `{bsum['n_sells']} SELL`, 1-way turnover `{bsum['one_way_turnover_pct']:.1f}%`, "
        f"total cost `{ccy}{bsum['total_execution_cost']:,.2f}` (incl. FTT `{ccy}{bsum['total_ftt_tax_cost']:,.2f}`)",
        f"- **Cash**: before `{ccy}{bsum.get('cash_before', 0.0):,.2f}` -> after `{ccy}{bsum.get('cash_after', bsum['cash_residual']):,.2f}` (est.)",
        f"- **Broker ticket list**: [`{orders_md_name}`]({orders_md_name}) (SELL first, then BUY, with limit prices"
        + (f"; {len(dq.get('flags', []))} order(s) marked REVIEW" if dq.get("flags") else "")
        + ")",
        "",
        "## What Is New",
        *[f"- **[{lvl.upper()}]** {txt}" for lvl, txt in status_items],
        "",
        f"## Top {min(10, len(ftable))} Alpha Convictions ({as_of_str})",
        "```text",
        ftable[
            [
                "rank",
                "company",
                "sector",
                "alpha_composite",
                "exp_active_21d_pct",
                "net_edge_21d_bps",
                "target_weight_pct",
                "euler_risk_share_pct",
            ]
        ]
        .head(10)
        .round(3)
        .to_string(),
        "```",
        "",
    ]
    write_text_atomic(md_p, "\n".join(md_lines))

    def _clean_json_scalar(val: Any, digits: int = 5) -> Any:
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, (float, np.floating)):
            return round(float(val), digits) if np.isfinite(val) else None
        return val

    def _clean_bt_metrics(d: Mapping[str, Any]) -> Dict[str, Any]:
        skip = {"eval_series", "dsr_series", "net_returns", "equity_curve"}
        out_m: Dict[str, Any] = {}
        for k_m, v_m in d.items():
            if k_m in skip:
                continue
            out_m[k_m] = _clean_json_scalar(v_m, 5)
        return out_m

    bt_payload: Optional[Dict[str, Any]] = None
    if backtest_bundle and backtest_bundle.get("enabled"):
        if backtest_bundle.get("available"):
            bt_payload = {
                "available": True,
                "n_trials_total": int(backtest_bundle["n_trials_total"]),
                "n_trials_effective": _clean_json_scalar(backtest_bundle["n_trials_effective"], 3),
                "expected_max_sharpe_null": _clean_json_scalar(backtest_bundle["expected_max_sharpe_null"], 4),
                "construction": _jsonable(backtest_bundle.get("construction")),
                "garleanu_pedersen": _clean_bt_metrics(backtest_bundle["garleanu_pedersen"]),
                "constrained_mvo": _clean_bt_metrics(backtest_bundle["constrained_mvo"]),
                "benchmark": _clean_bt_metrics(backtest_bundle["benchmark"]),
                "sharpe_diff_gp_vs_cmvo": (
                    _clean_bt_metrics(backtest_bundle["sharpe_diff_gp_vs_cmvo"])
                    if isinstance(backtest_bundle.get("sharpe_diff_gp_vs_cmvo"), Mapping)
                    else None
                ),
                "cpcv": (
                    _clean_bt_metrics(backtest_bundle["cpcv"])
                    if isinstance(backtest_bundle.get("cpcv"), Mapping)
                    else None
                ),
            }
        else:
            bt_payload = {"available": False, "reason": backtest_bundle.get("reason", "")}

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
            "bull_prob": _clean_json_scalar(risk_bundle["bull_prob"], 4),
            "stress_prob": _clean_json_scalar(risk_bundle["stress_prob"], 4),
            "turbulence_percentile": _clean_json_scalar(risk_bundle["turbulence_percentile"], 4),
            "risk_scalar": _clean_json_scalar(risk_bundle["regime_scalar"], 4),
        },
        "ic_calibration": {
            str(k): {sk: _clean_json_scalar(sv, 5) for sk, sv in v.items()}
            for k, v in forecast_bundle["ic_calibration"].items()
        },
        "conformal_diagnostics": _jsonable(forecast_bundle.get("conformal_diagnostics")),
        "history_evidence": _jsonable(forecast_bundle.get("history_evidence")),
        "release_risk": (
            _jsonable(
                {
                    **{k: v for k, v in release_risk.items() if k != "table"},
                    "ahead": {str(t): str(pd.Timestamp(d).date()) for t, d in dict(notes.get("releases_ahead") or {}).items()},
                }
            )
            if release_risk is not None
            else None
        ),
        "portfolio_metrics": {
            "predicted_vol_ann": _clean_json_scalar(portfolio_bundle["predicted_vol_ann"], 5),
            "predicted_te_ann": _clean_json_scalar(portfolio_bundle["predicted_te_ann"], 5),
            "predicted_vol_qis_ann": _clean_json_scalar(portfolio_bundle.get("predicted_vol_qis_ann", portfolio_bundle["predicted_vol_ann"]), 5),
            "predicted_te_qis_ann": _clean_json_scalar(portfolio_bundle.get("predicted_te_qis_ann", portfolio_bundle["predicted_te_ann"]), 5),
            "factor_risk_share_pct": _clean_json_scalar(ra.get("factor_risk_share_pct", 0.0), 4),
            "specific_risk_share_pct": _clean_json_scalar(ra.get("specific_risk_share_pct", 0.0), 4),
            "group_risk_share_pct": {k: _clean_json_scalar(v, 4) for k, v in ra.get("group_risk_share_pct", {}).items()},
            "active_group_risk_share_pct": {k: _clean_json_scalar(v, 4) for k, v in ra.get("active_group_risk_share_pct", {}).items()},
            "market_exposure": {k: _clean_json_scalar(v, 5) for k, v in mkt_exp.items()} if mkt_exp else None,
            "exp_portfolio_active_21d_pct": _clean_json_scalar(portfolio_bundle["exp_portfolio_active_21d_pct"], 4),
            "exp_portfolio_active_ann_pct": _clean_json_scalar(portfolio_bundle["exp_portfolio_active_ann_pct"], 4),
            "gp_trade_rate": _clean_json_scalar(portfolio_bundle["gp_trade_rate"], 5),
            "gp_sleeve_multipliers": {k: _clean_json_scalar(v, 5) for k, v in portfolio_bundle["gp_sleeve_multipliers"].items()},
            "gp_empirical_sleeve_decays": {
                k: _clean_json_scalar(v, 5)
                for k, v in dict(portfolio_bundle.get("gp_empirical_sleeve_decays") or {}).items()
            },
            "alpha_uncertainty_penalty_bps": _clean_json_scalar(
                float(portfolio_bundle.get("alpha_uncertainty_penalty", 0.0)) * 1e4, 4
            ),
        },
        "tax_summary": _jsonable(portfolio_bundle.get("tax_summary")) if portfolio_bundle.get("tax_summary") else None,
        # What the account holds after the orders: whole shares, smallest order, no-trade band (the figures above are the target's)
        "after_orders": (
            {k: _clean_json_scalar(v, 5) for k, v in portfolio_bundle["executed"].items() if k != "weights"}
            if portfolio_bundle.get("executed")
            else None
        ),
        "execution_summary": _jsonable(bsum),
        "walk_forward_backtest": _jsonable(bt_payload) if bt_payload is not None else None,
        "top_convictions": top_names,
        "bottom_convictions": bot_names,
        "passing_factors": passing_factors,
        "price_source": _jsonable(price_info) if price_info else None,
        "data_quality": _jsonable(dq) if dq else None,
        "order_controls": {
            "max_names": portfolio_bundle.get("max_names"),
            "max_names_dropped": list(portfolio_bundle.get("max_names_dropped", []) or []),
            "unaffordable_whole_share": list(portfolio_bundle.get("unaffordable_whole_share", []) or []),
            "no_trade_band_pct": _clean_json_scalar(bsum.get("no_trade_band_pct", 0.0), 4),
            "fractional": bool(bsum.get("fractional", False)),
            "min_order_value": _clean_json_scalar(bsum.get("min_order_value", 0.0), 2),
            "limit_buffer_bps": _clean_json_scalar(bsum.get("limit_buffer_bps", DEFAULT_LIMIT_BUFFER_BPS), 2),
        },
        "review_orders": [str(f.get("ticker")) for f in (dq.get("flags", []) or [])],
        "finnhub": _jsonable(notes.get("finnhub")) if notes.get("finnhub") else None,
        "jkp_prior": _jsonable(notes.get("jkp_prior")) if notes.get("jkp_prior") else None,
        "openap_prior": _jsonable(notes.get("openap_prior")) if notes.get("openap_prior") else None,
        "orders_md": orders_md_name,
        "calibration": {
            "ic_prior": ic_prior_mode,
            "effective_ic_by_horizon": {k: _clean_json_scalar(v, 5) for k, v in eff_h.items()},
        },
        "commission": _jsonable(comm_info) if comm_info else None,
        "relaxed_constraints": {k: _clean_json_scalar(v, 6) for k, v in relaxed.items()},
        "long_only_no_view": (
            {
                "beta_exposure": _clean_json_scalar(no_view.get("beta_exposure"), 4),
                "beta_band": [_clean_json_scalar(v, 4) for v in no_view.get("beta_band", ())],
                "band_widened": bool(no_view.get("band_widened", False)),
            }
            if no_view
            else None
        ),
        "long_only_guard": _jsonable(guard) if guard else None,
        "sizing_guide": _jsonable(sizing) if sizing else None,
        "paper_portfolio": (
            {
                **_jsonable(dict(paper_bundle.get("scorecard") or {})),
                "ledger": PAPER_LEDGER_NAME,
                "history_csv": PAPER_HISTORY_NAME,
                "started_this_run": bool(paper_bundle.get("created")),
                "fills_this_run": _jsonable(list((paper_bundle.get("roll") or {}).get("fills", []))),
                "held_vol_ann": _clean_json_scalar(paper_bundle.get("held_vol_ann"), 5),
                "held_te_ann": _clean_json_scalar(paper_bundle.get("held_te_ann"), 5),
            }
            if paper_bundle is not None and paper_bundle.get("scorecard")
            else None
        ),
    }
    write_text_atomic(json_p, json.dumps(_jsonable(payload), indent=2, allow_nan=False))

    out_paths = {
        "html": str(latest_html_p),
        "dated_html": str(dated_html_p),
        "forecasts_csv": str(forecasts_csv_p),
        "orders_csv": str(orders_csv_p),
        "orders_md": str(orders_md_p),
        "whats_new_md": str(md_p),
        "json": str(json_p),
        "state_json": str(state_path),
    }
    if has_tax_lots_csv:
        out_paths["tax_lots_csv"] = str(tax_lots_csv_p)
    if paper_bundle is not None:
        out_paths["paper_ledger"] = str(paper_bundle.get("path", out_dir / PAPER_LEDGER_NAME))
        out_paths["paper_history_csv"] = str(paper_history_p)
    return out_paths


# ---------------------------------------------------------------------------
# Paper portfolio (--paper) & evidence-based sizing guide
# ---------------------------------------------------------------------------


def open_paper_portfolio(
    report_dir: Union[str, Path],
    panel: pd.DataFrame,
    market: EquityMarket,
    benchmark_ret: pd.Series,
    latest_date: pd.Timestamp,
    capital: float,
    portfolio_mode: str,
    fractional: bool = False,
    simulated: bool = False,
) -> Dict[str, Any]:
    """
    Load (or start) the paper-portfolio ledger of ``report_dir`` and bring it to ``latest_date``.

    The orders of the previous run are filled at the close of the trading day after their decision date,
    dividends are credited, splits rescale the shares and every day in between is marked to market
    (``factorlab.research.paper_portfolio.roll_forward``). The positions and the cash that result are the
    holdings this run starts from. A new ledger holds ``capital`` in cash.
    """
    path = Path(report_dir) / PAPER_LEDGER_NAME
    ledger = paper_ledger.load_ledger(path)
    created = ledger is None
    if ledger is None:
        ledger = paper_ledger.new_ledger(
            market.key,
            market.currency,
            capital,
            latest_date,
            benchmark=str(market.benchmark),
            portfolio_mode=portfolio_mode,
            fractional=fractional,
        )
        ledger["simulated"] = bool(simulated)
    else:
        if str(ledger.get("market")) != str(market.key):
            raise ValueError(
                f"{path} tracks market '{ledger.get('market')}', not '{market.key}'; give each market its own --report-dir."
            )
        if bool(ledger.get("simulated", False)) != bool(simulated):
            raise ValueError(
                f"{path} was started on {'simulated' if ledger.get('simulated') else 'live'} data; "
                "use another --report-dir so simulated and live prices are never mixed in one ledger."
            )
    sub = panel.loc[panel.index.get_level_values(0) <= latest_date]
    closes = sub["raw_close"].unstack(level=1)
    rets = sub["ret"].unstack(level=1)
    splits = sub["splits"].unstack(level=1) if "splits" in sub.columns else None
    roll = paper_ledger.roll_forward(ledger, closes, rets, benchmark_ret.loc[:latest_date], latest_date, splits=splits)
    if not created and str(ledger.get("portfolio_mode")) != str(portfolio_mode):
        ledger.setdefault("events", []).append(
            {
                "date": latest_date.strftime("%Y-%m-%d"),
                "kind": "mode",
                "text": f"portfolio mode changed from {ledger.get('portfolio_mode')} to {portfolio_mode}",
            }
        )
        ledger["portfolio_mode"] = str(portfolio_mode)
    ledger["fractional"] = bool(fractional)
    shares, cash = paper_ledger.ledger_holdings(ledger)
    return {"path": path, "ledger": ledger, "created": created, "roll": roll, "shares": shares, "cash": cash}


def close_paper_portfolio(
    paper_bundle: Dict[str, Any],
    panel: pd.DataFrame,
    forecast_bundle: Dict[str, Any],
    portfolio_bundle: Dict[str, Any],
    blotter_bundle: Dict[str, Any],
    risk_bundle: Dict[str, Any],
    current_weights: pd.Series,
    market: EquityMarket,
    latest_date: pd.Timestamp,
    commission_rate: float,
    min_commission: float,
    portfolio_mode: str,
) -> Dict[str, Any]:
    """
    Queue this run's orders (filled at the next trading day's close), store its forecasts and the predicted
    risk of the holdings carried into the next day, save the ledger and compute the scorecard.
    """
    ledger = paper_bundle["ledger"]
    ft = forecast_bundle["forecast_table"]
    blot = blotter_bundle["blotter"]
    orders = blot.loc[blot["action"] != "HOLD", ["trade_shares", "price"]]
    half_spread = (
        (pd.to_numeric(ft["sell_cost_bps"], errors="coerce") / 1e4 - float(commission_rate))
        .clip(lower=0.0)
        .reindex(orders.index)
        .fillna(DEFAULT_HALF_SPREAD)
    )
    tax = (pd.to_numeric(ft["ftt_bps"], errors="coerce") / 1e4).reindex(orders.index)
    tax = tax.where(tax.notna(), pd.Series({t: float(market.tax_rate_of(t)) for t in orders.index}, dtype=float))
    n_pending = paper_ledger.set_pending_orders(
        ledger,
        orders,
        latest_date,
        commission_rate=commission_rate,
        min_commission=min_commission,
        half_spread=half_spread,
        tax_rate=tax,
        allow_short=portfolio_mode == "market_neutral",
    )

    # Predicted risk of the holdings carried into the next trading day (the orders fill at its close)
    cov_df = risk_bundle["cov_latest"]
    names = [t for t in cov_df.index.astype(str)]
    cov = cov_df.reindex(index=names, columns=names).fillna(0.0).to_numpy(dtype=float)
    w_held = current_weights.reindex(names).fillna(0.0).to_numpy(dtype=float)
    b_ref = (
        portfolio_bundle["benchmark_weights"].reindex(names).fillna(0.0).to_numpy(dtype=float)
        if portfolio_mode != "market_neutral"
        else np.zeros(len(names))
    )
    held_vol = float(np.sqrt(max(float(w_held @ cov @ w_held), 0.0) * float(ANN_FACTOR)))
    held_te = float(np.sqrt(max(float((w_held - b_ref) @ cov @ (w_held - b_ref)), 0.0) * float(ANN_FACTOR)))
    # Market betas and the forecast returns go with the scores: the portfolio that scores the forecasts each day
    # then carries no market exposure, and the evidence knows the size of what the forecasts claim
    exposures = risk_bundle.get("exposures_latest")
    betas = exposures["beta"] if (isinstance(exposures, pd.DataFrame) and "beta" in exposures.columns) else None
    expected_1d = (
        pd.to_numeric(ft["exp_active_21d_pct"], errors="coerce") / 100.0 / 21.0 if "exp_active_21d_pct" in ft else None
    )
    paper_ledger.record_run(
        ledger,
        latest_date,
        scores=ft["alpha_composite"],
        expected_ic=float(forecast_bundle["effective_ic_21d"]),
        held_vol_ann=held_vol,
        held_te_ann=held_te,
        betas=betas,
        expected_returns=expected_1d,
    )
    paper_ledger.save_ledger(ledger, paper_bundle["path"])
    adj = panel.loc[panel.index.get_level_values(0) <= latest_date, "close"].unstack(level=1)
    paper_bundle.update(
        {
            "scorecard": paper_ledger.paper_scorecard(ledger, adjusted_close=adj),
            "history": paper_ledger.history_frame(ledger),
            "n_pending": int(n_pending),
            "held_vol_ann": held_vol,
            "held_te_ann": held_te,
        }
    )
    return paper_bundle


def evidence_based_allocation(
    portfolio_bundle: Dict[str, Any],
    forecast_table: pd.DataFrame,
    turnover_one_way_ann: Optional[float] = None,
    extra_cost_rate: float = 0.0,
) -> Dict[str, Any]:
    """
    Treynor & Black (1973): the share of the account the stock portfolio earns next to the benchmark fund.

    For a portfolio with expected active return ``alpha`` (net of trading costs), market beta ``beta`` and
    residual variance ``s2`` against a benchmark with premium ``ERP`` and variance ``v``, the weight that
    maximises the Sharpe ratio of the mix is ``w0 / (1 + (1 - beta) w0)`` with ``w0 = (alpha / s2) / (ERP / v)``,
    held between 0 and 1. The forecasts are already shrunk for their own record (Stage 5), so a signal
    without measured skill gets a share of zero and the answer is the index fund.

    Trading costs: the weighted round-trip cost of the target times a yearly one-way turnover
    (``turnover_one_way_ann``; 100% is assumed until the paper portfolio has measured it). ``extra_cost_rate`` is what
    the broker's minimum commission adds to the proportional one on each trade, as a share of the value traded.
    The result is a guide printed in the report; it does not change the orders.
    """
    if str(portfolio_bundle.get("portfolio_mode")) == "market_neutral":
        return {"available": False, "reason": "a market-neutral book has no benchmark fund to share the account with"}
    mx = dict(portfolio_bundle.get("market_exposure") or {})
    sigma_m = float(mx.get("benchmark_vol_ann", 0.0) or 0.0)
    te = float(portfolio_bundle.get("predicted_te_ann", 0.0) or 0.0)
    beta = float(mx.get("portfolio_market_beta", 1.0) or 1.0)
    alpha_gross = float(portfolio_bundle.get("exp_portfolio_active_ann_pct", 0.0) or 0.0) / 100.0
    w = portfolio_bundle["target_weights"].reindex(forecast_table.index).fillna(0.0)
    rt_cost = float((w * pd.to_numeric(forecast_table["roundtrip_cost_bps"], errors="coerce").fillna(0.0)).sum()) / 1e4
    rt_cost += 2.0 * max(float(extra_cost_rate), 0.0) * float(w.abs().sum())
    measured = turnover_one_way_ann is not None and np.isfinite(float(turnover_one_way_ann))
    turnover = float(turnover_one_way_ann) if measured else 1.0
    cost_drag = rt_cost * turnover
    alpha_net = alpha_gross - cost_drag
    resid_var = max(te**2 - (beta - 1.0) ** 2 * sigma_m**2, 0.0)
    out: Dict[str, Any] = {
        "available": True,
        "alpha_gross_ann": alpha_gross,
        "cost_drag_ann": cost_drag,
        "alpha_net_ann": alpha_net,
        "turnover_one_way_ann": turnover,
        "turnover_source": "paper portfolio" if measured else "assumed 100% a year",
        "residual_vol_ann": float(np.sqrt(resid_var)),
        "beta": beta,
        "benchmark_vol_ann": sigma_m,
        "erp_ann": float(ASSUMED_ERP_ANNUAL),
    }
    if sigma_m <= 1e-8 or resid_var <= 1e-10:
        # No residual risk against the benchmark: the portfolio is the benchmark, any share is the same thing
        out.update({"share_of_account": 1.0, "unconstrained_share": None, "information_ratio": 0.0})
        return out
    w0 = (alpha_net / resid_var) / (float(ASSUMED_ERP_ANNUAL) / sigma_m**2)
    denom = 1.0 + (1.0 - beta) * w0
    w_star = w0 / denom if denom > 1e-8 else float("inf")
    out.update(
        {
            "share_of_account": float(np.clip(w_star, 0.0, 1.0)) if alpha_net > 0.0 else 0.0,
            "unconstrained_share": float(w_star) if np.isfinite(w_star) else None,
            "information_ratio": alpha_net / float(np.sqrt(resid_var)),
            # Net expected active return at which the whole account would follow the portfolio (beta of 1)
            "alpha_for_full_share_ann": float(ASSUMED_ERP_ANNUAL) * resid_var / sigma_m**2,
        }
    )
    return out


def _commission_above_the_rate(
    blotter: pd.DataFrame, weights: pd.Series, capital: float, rate: float, minimum: float
) -> float:
    """
    What a minimum commission adds to the proportional one, as a share of the value traded: on the orders of today
    when there are at least five, otherwise on trades of the size of the positions held.
    """
    if not float(minimum) > 0.0 or not float(capital) > 0.0:
        return 0.0
    values = blotter["trade_value"].astype(float).abs()
    values = values[values > 0.0]
    if len(values) < 5:
        values = weights.abs()[weights.abs() > 1e-9] * float(capital)
    if values.empty:
        return 0.0
    paid = np.maximum(values * float(rate), float(minimum)).sum()
    return float(max(paid / float(values.sum()) - float(rate), 0.0))


def describe_executed_portfolio(
    portfolio_bundle: Dict[str, Any], blotter: pd.DataFrame, forecast_table: pd.DataFrame, risk_bundle: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Risk and expected return of the portfolio the orders lead to, in place of the fractional target.

    Whole shares and the smallest order worth its commission change a small account a lot: on 5,000 euro only a few
    of thirty targets are bought and most of the money stays in cash. The figures of the report describe what the
    account will hold after the orders; those of the target stay in ``portfolio_bundle``.
    """
    names = list(forecast_table.index.astype(str))
    w = (blotter["executed_weight_pct"].astype(float) / 100.0).reindex(names).fillna(0.0)
    cov = risk_bundle["cov_latest"].reindex(index=names, columns=names).fillna(0.0).to_numpy(dtype=float)
    bench = portfolio_bundle["benchmark_weights"].reindex(names).fillna(0.0).to_numpy(dtype=float)
    neutral = str(portfolio_bundle.get("portfolio_mode")) == "market_neutral"
    x = w.to_numpy(dtype=float)
    active = x if neutral else x - bench
    annual = float(ANN_FACTOR)
    bench_var = float(bench @ cov @ bench)
    # The forecasts are relative to the index, so idle cash falls short of it by the equity premium
    # A holding kept without a price or forecast today is not in the ranking, but it is no cash either
    kept = blotter["executed_weight_pct"].astype(float) / 100.0
    kept = kept[[str(t) not in set(names) and str(t).upper() != "CASH" for t in kept.index]].fillna(0.0)
    unranked = float(kept.sum())
    idle = 0.0 if neutral else max(1.0 - float(w.sum()) - unranked, 0.0)
    e21 = float(active @ forecast_table["exp_active_21d_pct"].astype(float).fillna(0.0).to_numpy())
    ann = float(active @ forecast_table["exp_active_ann_pct"].astype(float).fillna(0.0).to_numpy())
    return {
        "predicted_vol_ann": float(np.sqrt(max(float(x @ cov @ x), 0.0) * annual)),
        "predicted_te_ann": float(np.sqrt(max(float(active @ cov @ active), 0.0) * annual)),
        "exp_portfolio_active_21d_pct": e21,
        "exp_portfolio_active_ann_pct": ann,
        "portfolio_market_beta": float(x @ cov @ bench) / bench_var if bench_var > 1e-16 else 0.0,
        "invested_share": float(w.sum()) + unranked,
        "unranked_share": unranked,
        "unranked": [str(t) for t in kept.index[kept.abs() > 1e-9]],
        "idle_cash_share": idle,
        "n_names": int((w.abs() > 1e-9).sum()),
        "n_names_target": int((portfolio_bundle["target_weights"].abs() > 1e-4).sum()),
        "weights": w,
    }


def _paper_portfolio_figure(history: pd.DataFrame, ccy: str, benchmark_label: str) -> Optional[plt.Figure]:
    """Value of the paper account against the benchmark account since inception."""
    if history is None or len(history) < 2:
        return None
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.plot(history.index, history["nav"], color="#1b64be", linewidth=2.0, label="Paper portfolio")
    ax.plot(
        history.index,
        history["benchmark_nav"],
        color="#444444",
        linewidth=1.5,
        linestyle="--",
        label=f"{benchmark_label} account (same start, no costs)",
    )
    ax.set_ylabel(f"Account value ({ccy})")
    ax.set_title("Paper portfolio against the benchmark account", fontsize=11.5)
    ax.legend(loc="best", frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _history_evidence_status_and_table(hist_ev: Mapping[str, Any]) -> Tuple[Tuple[str, str], pd.DataFrame]:
    """Status line and table for the replay of the forecast history (``replay_forecast_history``)."""
    skill = dict(hist_ev.get("skill") or {})
    level = 1.0 / float(paper_ledger.EVIDENCE_ALPHA)
    band = skill.get("sharpe_band")
    claimed = skill.get("assumed_sharpe")
    wide, rest = hist_ev.get("wide_fifth_ret"), hist_ev.get("other_days_ret")
    text = (
        f"Forecast history check (a backtest, {skill.get('from')} to {skill.get('to')}, {int(skill['n'])} days): scored "
        "day by day as the paper portfolio scores a live day, the composite's long-short portfolio has a Sharpe ratio of "
        f"{float(skill.get('sharpe') or 0.0):+.2f}"
        + (
            f", between {float(band[0]):+.1f} and {float(band[1]):+.1f} with 95% confidence on every day at once"
            if band
            else ""
        )
        + (f"; forecasts of today's size claim {float(claimed):+.2f}" if claimed is not None else "")
        + f". Evidence that the scores earn money: {float(skill.get('e_value') or 1.0):,.1f} to 1 ({level:.0f} to 1 is "
        "the 5% level)."
        + (
            f" On the fifth of days when stocks moved furthest apart it earned {float(wide) * 1e4:+.1f} bp a day, on "
            f"the other days {float(rest) * 1e4:+.1f} bp."
            if (wide is not None and rest is not None)
            else ""
        )
    )
    kind = "info"
    if skill.get("status") == "short":
        kind = "watch"
        text += " The forecasts claim more than their own history supports."
    rows: List[Tuple[str, str]] = [
        ("Days scored", f"{int(skill['n'])} ({skill.get('from')} to {skill.get('to')})"),
        (
            f"Evidence that the scores earn money (decided at {level:.0f} to 1)",
            f"{float(skill.get('e_value') or 1.0):,.2f} to 1"
            + (f"; reached {level:.0f} on {skill.get('first_rejection')}" if skill.get("rejected") else ""),
        ),
        (
            "Sharpe ratio of the scores' long-short portfolio (band valid on every day at once)",
            f"{float(skill.get('sharpe') or 0.0):+.2f} "
            + (f"({float(band[0]):+.1f} to {float(band[1]):+.1f})" if band else "(too few days for a band)"),
        ),
    ]
    if claimed is not None:
        rows.append(("Sharpe ratio that forecasts of today's size claim", f"{float(claimed):+.2f}"))
    if skill.get("years_to_decision") is not None and not skill.get("rejected"):
        years = float(skill["years_to_decision"])
        rows.append(
            (
                "Years of daily record needed to decide, if the forecasts are right",
                "more than 100" if years > 100.0 else f"{max(years, 1.0):,.0f}",
            )
        )
    if skill.get("mean_rank_ic") is not None:
        rows.append(
            ("Mean daily rank IC (counts every day alike; for comparison)", f"{float(skill['mean_rank_ic']):+.4f}")
        )
    fifths = list(hist_ev.get("by_dispersion") or [])
    if len(fifths) == 5:
        rows.append(
            (
                "Return of that portfolio by fifth of days, calm to wide (bp a day)",
                ", ".join(f"{float(f['ret']) * 1e4:+.1f}" for f in fifths),
            )
        )
        rows.append(
            (
                "Rank IC by the same fifths",
                ", ".join("n/a" if f.get("rank_ic") is None else f"{float(f['rank_ic']):+.3f}" for f in fifths),
            )
        )
    table = pd.DataFrame(rows, columns=["Measure", "Value"]).set_index("Measure")
    return (kind, text), table


def _paper_status_and_table(
    paper_bundle: Mapping[str, Any], ccy: str
) -> Tuple[List[Tuple[str, str]], pd.DataFrame]:
    """Status lines and the summary table of the paper portfolio for the dashboard and ``whats_new.md``."""
    card = dict(paper_bundle.get("scorecard") or {})
    roll = dict(paper_bundle.get("roll") or {})
    items: List[Tuple[str, str]] = []

    def _pct(v: Any, signed: bool = True) -> str:
        return "n/a" if v is None else (f"{float(v) * 100:+.2f}%" if signed else f"{float(v) * 100:.2f}%")

    if paper_bundle.get("created"):
        items.append(
            (
                "new",
                f"Paper portfolio started on {card.get('inception_date')} with {ccy}{card.get('initial_capital', 0.0):,.0f} "
                f"in cash; today's {paper_bundle.get('n_pending', 0)} order(s) are filled at the next trading day's close.",
            )
        )
    else:
        fills = list(roll.get("fills", []))
        fill_txt = (
            f" {len(fills)} order(s) of the previous run filled "
            f"(cost {ccy}{sum(float(f.get('cost') or 0.0) for f in fills):,.2f})"
            + (
                f", {sum(1 for f in fills if f.get('note'))} cut to the cash or shares available"
                if any(f.get("note") for f in fills)
                else ""
            )
            + "."
            if fills
            else ""
        )
        div_txt = f" Dividends received {ccy}{float(roll.get('dividends', 0.0)):,.2f}." if float(roll.get("dividends", 0.0)) > 0.0 else ""
        split_txt = "".join(f" {e['text']}." for e in roll.get("events", []) if e.get("kind") == "split")
        items.append(
            (
                "info",
                f"Paper portfolio (since {card.get('inception_date')}): value {ccy}{float(card.get('nav') or 0.0):,.2f} "
                f"({_pct(card.get('total_return'))}) against {_pct(card.get('benchmark_return'))} for the benchmark account "
                f"(difference {_pct(card.get('active_return'))}); {card.get('n_positions', 0)} positions, "
                f"cash {ccy}{float(card.get('cash') or 0.0):,.2f}.{fill_txt}{div_txt}{split_txt}",
            )
        )
        if not card.get("enough_history"):
            items.append(
                (
                    "watch",
                    f"Paper portfolio: {card.get('n_invested_days', 0)} invested day(s) of the {card.get('min_days', 60)} "
                    "needed before its return, risk and forecast numbers say anything; read them as a log until then.",
                )
            )
        # Checks that stay valid however often the record is read (factorlab.research.anytime). A 95% band read
        # every day is left by chance sooner or later, so the warnings come from these and not from the band.
        evidence = dict(card.get("evidence") or {})
        level = float(evidence.get("threshold") or 20.0)
        for key, what, bias_key in (
            ("risk_total", "volatility", "bias_total"),
            ("risk_active", "tracking error", "bias_active"),
        ):
            risk_ev = dict(evidence.get(key) or {})
            if risk_ev.get("rejected"):
                bias_txt = (
                    f" Realised daily moves are {float(card[bias_key]):.2f} times the predicted ones."
                    if card.get(bias_key) is not None
                    else ""
                )
                items.append(
                    (
                        "warning",
                        f"Paper portfolio risk check: realised {what} has run above the predicted one. The evidence "
                        f"reached {level:.0f} to 1 on {risk_ev.get('first_rejection')} (now {float(risk_ev.get('e_value') or 0.0):,.1f} "
                        f"to 1), a level a model that does not understate risk reaches in at most 1 record in "
                        f"{level:.0f}, however often it is read.{bias_txt} Treat the predicted {what} as too low.",
                    )
                )
        band = card.get("bias_band")
        if (
            band
            and card.get("enough_history")
            and card.get("bias_total") is not None
            and float(card["bias_total"]) < float(band[0])
        ):
            items.append(
                (
                    "info",
                    f"Paper portfolio risk check: realised daily moves are {float(card['bias_total']):.2f} times the "
                    f"predicted volatility over {card.get('bias_total_n')} days, under the {float(band[0]):.2f} to "
                    f"{float(band[1]):.2f} of a calibrated model at a single look; the risk numbers may overstate the "
                    "risk taken.",
                )
            )
        skill = dict(evidence.get("skill") or {})
        if int(skill.get("n", 0) or 0) > 0:
            conf = f"{1.0 - float(evidence.get('alpha') or 0.05):.0%}"
            band_sr = skill.get("sharpe_band")
            claimed = skill.get("assumed_sharpe")
            facts = (
                "a portfolio long the stocks the stored forecasts favour and short those they disfavour, scored on "
                f"each following day alone, has a Sharpe ratio of {float(skill.get('sharpe') or 0.0):+.2f} over "
                f"{int(skill['n'])} day(s)"
                + (
                    f", between {float(band_sr[0]):+.1f} and {float(band_sr[1]):+.1f} with {conf} confidence on every "
                    "day at once"
                    if band_sr
                    else ", too few for a band"
                )
                + (f"; the forecasts claim {float(claimed):+.2f}" if claimed is not None else "")
            )
            if skill.get("status") == "shown":
                items.append(
                    (
                        "new" if str(skill.get("first_rejection")) == str(card.get("last_mark_date")) else "info",
                        f"Forecast check: the stored forecasts have earned a return. The evidence reached {level:.0f} to 1 "
                        f"on {skill.get('first_rejection')} (now {float(skill.get('e_value') or 0.0):,.1f} to 1); {facts}.",
                    )
                )
            elif skill.get("status") == "short":
                items.append(
                    (
                        "warning",
                        f"Forecast check: the record falls short of what the forecasts claim ({facts}). The forecasts, "
                        "and the positions sized on them, are larger than the live record supports.",
                    )
                )
            else:
                years = skill.get("years_to_decision")
                wait_txt = (
                    " If the forecasts are right, the record takes "
                    + ("more than 100 years" if float(years) > 100.0 else f"about {max(float(years), 1.0):,.0f} year(s)")
                    + " to reach that level: the live record can warn of a failure, the proof of a skill this small "
                    "has to come from the longer out-of-sample history."
                    if years is not None
                    else ""
                )
                items.append(
                    (
                        "info",
                        f"Forecast check: evidence of skill so far {float(skill.get('e_value') or 1.0):,.2f} to 1 ({level:.0f} "
                        f"to 1 is the {float(evidence.get('alpha') or 0.05):.0%} level, and this number may be read every "
                        f"day without wearing it out); {facts}.{wait_txt}",
                    )
                )

    def _num(v: Any, fmt: str) -> str:
        return "n/a" if v is None else fmt.format(float(v))

    ic = dict(card.get("forecast_ic") or {})
    rows: List[Tuple[str, str]] = [
        ("Started / invested since", f"{card.get('inception_date')} / {card.get('invested_since') or 'not yet invested'}"),
        ("Days marked / invested", f"{card.get('n_days', 0)} / {card.get('n_invested_days', 0)}"),
        ("Account value", f"{ccy}{float(card.get('nav') or 0.0):,.2f}"),
        ("Return since inception", _pct(card.get("total_return"))),
        ("Benchmark account return", _pct(card.get("benchmark_return"))),
        ("Difference", _pct(card.get("active_return"))),
        ("Positions / cash", f"{card.get('n_positions', 0)} / {ccy}{float(card.get('cash') or 0.0):,.2f}"),
        ("Realised volatility (annual)", _pct(card.get("realised_vol_ann"), signed=False)),
        ("Predicted volatility (mean, annual)", _pct(card.get("mean_pred_vol_ann"), signed=False)),
        ("Realised tracking error (annual)", _pct(card.get("realised_te_ann"), signed=False)),
        ("Predicted tracking error (mean, annual)", _pct(card.get("mean_pred_te_ann"), signed=False)),
        (
            "Bias statistic, total risk (1 = calibrated)",
            (_num(card.get("bias_total"), "{:.2f}") if int(card.get("bias_total_n", 0) or 0) >= 20 else "n/a")
            + f" ({card.get('bias_total_n', 0)} days; shown from 20)",
        ),
        (
            "Bias statistic, active risk (1 = calibrated)",
            (_num(card.get("bias_active"), "{:.2f}") if int(card.get("bias_active_n", 0) or 0) >= 20 else "n/a")
            + f" ({card.get('bias_active_n', 0)} days; shown from 20)",
        ),
        ("Largest drawdown", _pct(card.get("max_drawdown"))),
        ("One-way turnover (annual)", _pct(card.get("turnover_one_way_ann"), signed=False)),
        (
            "Trading costs paid",
            f"{ccy}{float(card.get('total_costs') or 0.0):,.2f} ({float(card.get('costs_pct_of_capital') or 0.0):.2f}% of the starting capital)",
        ),
        ("Dividends received", f"{ccy}{float(card.get('total_dividends') or 0.0):,.2f}"),
        ("Orders waiting for the next close", str(card.get("n_pending_orders", 0))),
    ]
    evidence_tbl = dict(card.get("evidence") or {})
    skill_tbl = dict(evidence_tbl.get("skill") or {})
    active_tbl = dict(evidence_tbl.get("active") or {})
    level_tbl = float(evidence_tbl.get("threshold") or 20.0)

    def _odds(block: Mapping[str, Any]) -> str:
        return f"{float(block.get('e_value') or 1.0):,.2f} to 1 after {int(block['n'])} day(s)" + (
            f"; reached {level_tbl:.0f} on {block.get('first_rejection')}" if block.get("rejected") else ""
        )

    def _ratio(value: Any, band: Any) -> str:
        return f"{float(value or 0.0):+.2f} " + (
            f"({float(band[0]):+.1f} to {float(band[1]):+.1f})" if band else "(too few days for a band)"
        )

    if int(skill_tbl.get("n", 0) or 0) > 0:
        rows.append((f"Evidence that the forecasts earn a return (decided at {level_tbl:.0f} to 1; valid under daily reading)", _odds(skill_tbl)))
        rows.append(
            (
                "Sharpe ratio of the stored forecasts' long-short portfolio (band valid on every day at once)",
                _ratio(skill_tbl.get("sharpe"), skill_tbl.get("sharpe_band"))
                + (
                    f"; the forecasts claim {float(skill_tbl['assumed_sharpe']):+.2f}"
                    if skill_tbl.get("assumed_sharpe") is not None
                    else ""
                ),
            )
        )
        if skill_tbl.get("years_to_decision") is not None and not skill_tbl.get("rejected"):
            rows.append(
                (
                    "Years of record needed to decide, if the forecasts are right",
                    "more than 100"
                    if float(skill_tbl["years_to_decision"]) > 100.0
                    else f"{max(float(skill_tbl['years_to_decision']), 1.0):,.0f}",
                )
            )
        if skill_tbl.get("mean_rank_ic") is not None:
            rows.append(
                (
                    "Mean daily rank IC of the stored forecasts (counts every day alike; for comparison)",
                    f"{float(skill_tbl['mean_rank_ic']):+.4f}",
                )
            )
    if int(active_tbl.get("n", 0) or 0) > 0:
        rows.append((f"Evidence that the account beats its benchmark (decided at {level_tbl:.0f} to 1)", _odds(active_tbl)))
        rows.append(
            (
                "Information ratio of the account (active return over predicted tracking error)",
                _ratio(active_tbl.get("information_ratio"), active_tbl.get("information_ratio_band")),
            )
        )
    for key, label in (("risk_total", "volatility"), ("risk_active", "tracking error")):
        risk_tbl = dict(evidence_tbl.get(key) or {})
        if int(risk_tbl.get("n", 0) or 0) > 0:
            rows.append((f"Evidence that {label} is under-predicted (warning at {level_tbl:.0f} to 1)", _odds(risk_tbl)))
    for h in sorted(ic, key=lambda k: int(k)):
        rec = ic[h]
        rows.append(
            (
                f"Realised IC of stored forecasts, {h} days",
                (
                    f"{float(rec['realised_ic']):+.3f} over {int(rec['n_forecasts'])} forecast(s)"
                    + (f", t {float(rec['t_stat']):+.2f}" if rec.get("t_stat") is not None else "")
                    + (f"; the runs assumed {float(rec['assumed_ic']):+.3f}" if rec.get("assumed_ic") is not None else "")
                )
                if rec.get("realised_ic") is not None
                else "no forecast is old enough yet",
            )
        )
    table = pd.DataFrame(rows, columns=["Measure", "Value"]).set_index("Measure")
    return items, table


# ---------------------------------------------------------------------------
# Master End-to-End Orchestrator & CLI
# ---------------------------------------------------------------------------


def _validate_runner_controls(
    capital: float = 100_000.0,
    portfolio_mode: str = "benchmark_relative",
    max_names: Optional[int] = None,
    no_trade_band: float = 0.0,
    min_order: Optional[float] = None,
    max_tiingo_requests: Optional[int] = 40,
    max_massive_requests: Optional[int] = 10,
    finnhub_mode: str = "auto",
    max_finnhub_requests: Optional[int] = 165,
    market_vol: str = "default",
    ic_prior: str = "sceptical",
    commission_bps: Optional[float] = None,
    min_commission: Optional[float] = None,
    long_only_guard: str = "evidence",
) -> None:
    """Validate practitioner and price-source parameters eagerly."""
    if ic_prior not in IC_PRIOR_CHOICES:
        raise ValueError(f"ic_prior must be one of {IC_PRIOR_CHOICES}, got {ic_prior!r}.")
    if long_only_guard not in LONG_ONLY_GUARD_CHOICES:
        raise ValueError(f"long_only_guard must be one of {LONG_ONLY_GUARD_CHOICES}, got {long_only_guard!r}.")
    if commission_bps is not None:
        cb = float(commission_bps)
        if not np.isfinite(cb) or cb < 0.0 or cb > 500.0:
            raise ValueError(f"commission_bps must be finite and in [0, 500], got {commission_bps!r}.")
    if min_commission is not None:
        mc = float(min_commission)
        if not np.isfinite(mc) or mc < 0.0:
            raise ValueError(f"min_commission must be finite and >= 0, got {min_commission!r}.")
    if not np.isfinite(float(capital)) or float(capital) <= 0.0:
        raise ValueError(f"capital must be finite and > 0, got {capital!r}.")
    if market_vol not in ("default", "garch", "gjr", "none"):
        raise ValueError(f"market_vol must be 'default', 'garch', 'gjr', or 'none', got {market_vol!r}.")
    if finnhub_mode not in FINNHUB_MODE_CHOICES:
        raise ValueError(f"finnhub_mode must be one of {FINNHUB_MODE_CHOICES}, got {finnhub_mode!r}.")
    if max_names is not None:
        if isinstance(max_names, bool) or int(max_names) < 1:
            raise ValueError(f"max_names must be an integer >= 1 when specified, got {max_names!r}.")
        if portfolio_mode == "market_neutral" and int(max_names) < 2:
            raise ValueError("max_names must be >= 2 for market_neutral (dollar-neutral long/short) portfolios.")
    if no_trade_band is not None:
        ntb = float(no_trade_band)
        if not np.isfinite(ntb) or ntb < 0.0 or ntb >= 1.0:
            raise ValueError(f"no_trade_band must be finite and in [0, 1), got {no_trade_band!r}.")
    if min_order is not None:
        mo = float(min_order)
        if not np.isfinite(mo) or mo < 0.0:
            raise ValueError(f"min_order must be finite and >= 0 when specified, got {min_order!r}.")
    if max_tiingo_requests is not None and (isinstance(max_tiingo_requests, bool) or int(max_tiingo_requests) < 0):
        raise ValueError(f"max_tiingo_requests must be >= 0, got {max_tiingo_requests!r}.")
    if max_massive_requests is not None and (isinstance(max_massive_requests, bool) or int(max_massive_requests) < 0):
        raise ValueError(f"max_massive_requests must be >= 0, got {max_massive_requests!r}.")
    if max_finnhub_requests is not None and (isinstance(max_finnhub_requests, bool) or int(max_finnhub_requests) < 0):
        raise ValueError(f"max_finnhub_requests must be >= 0, got {max_finnhub_requests!r}.")


def research_market(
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
    price_source: str = "auto",
    max_tiingo_requests: Optional[int] = 40,
    max_massive_requests: Optional[int] = 10,
    finnhub_mode: str = "auto",
    max_finnhub_requests: Optional[int] = 165,
    price_fetcher: Any = None,
    tiingo_client: Any = None,
    massive_client: Any = None,
    finnhub_client: Any = None,
    use_jkp_prior: bool = False,
    use_openap_prior: bool = False,
    jkp_client: Any = None,
    openap_client: Any = None,
    market_vol: str = "default",
    commission_bps: Optional[float] = None,
    min_commission: Optional[float] = None,
    n_boot: int = 1000,
    ic_prior: str = "sceptical",
    evidence: bool = True,
) -> Dict[str, Any]:
    """
    Stages 1 to 5 for one market: data, factor catalogue, risk model, combined forecasts and their calibration.

    ``evidence=False`` leaves out Stage 5 (the calibrated table and the multiple-testing run over every factor),
    which the account of :func:`run_private_account` does not need: it calibrates the forecasts date by date.
    """
    # Stage 1: Data & Enriched Multi-Statement PIT Fundamentals (+ Finnhub consensus/insider on US runs)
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
        price_source=price_source,
        max_tiingo_requests=max_tiingo_requests,
        max_massive_requests=max_massive_requests,
        finnhub_mode=finnhub_mode,
        max_finnhub_requests=max_finnhub_requests,
        price_fetcher=price_fetcher,
        tiingo_client=tiingo_client,
        massive_client=massive_client,
        finnhub_client=finnhub_client,
    )
    panel: pd.DataFrame = ingested["panel"]
    mkt: EquityMarket = ingested["market"]
    latest_date: pd.Timestamp = ingested["latest_date"]
    notes: Dict[str, Any] = ingested["notes"]

    # Broker commission: the panel's proportional costs feed the cost-aware combiners, the forecast table and
    # both optimizers; the minimum per order enters the order sheet (cash budget, dust floor, no-trade hurdle).
    comm_rate, min_comm = resolve_commission(mkt, commission_bps, min_commission)
    apply_commission_rate(panel, comm_rate)
    notes["commission"] = {
        "commission_bps": comm_rate * 1e4,
        "min_commission": min_comm,
        "source": "market default (BROKER_COMMISSIONS)" if commission_bps is None and min_commission is None else "user",
    }

    # Stage 2: Full Equity Factor Catalogue (+ optional Finnhub consensus/insider columns)
    factor_bundle = compute_full_factor_catalogue(panel, mkt)

    # Stage 3: Fundamental FactorRiskModel & Online Regime Detection
    risk_bundle = fit_fundamental_risk_model_and_regimes(
        panel, mkt, ingested["benchmark_ret"], latest_date, market_vol=market_vol
    )

    # What the calendar of results adds to a share's risk, for the report only (a second fit of the same model)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            risk_bundle["release_risk"] = release_day_risk(panel, risk_bundle, latest_date)
    except Exception as exc:  # no forecast and no order depends on it
        risk_bundle["release_risk"] = None
        notes["release_risk_error"] = f"{type(exc).__name__}: {exc}"

    # Stage 4: Multi-Horizon & Macro-Residual ML Walk-Forward Alpha Combinations (5d, 21d, 63d; Cost-Aware & Nonlinear RFF SDF, Ridge, GBDT, IPCA, RFF, PP, JKP, OpenAP)
    alpha_bundle = combine_multi_horizon_alphas(
        panel,
        factor_bundle,
        mkt,
        use_jkp_prior=bool(use_jkp_prior),
        use_openap_prior=bool(use_openap_prior),
        simulated=bool(notes.get("simulated")),
        jkp_client=jkp_client,
        openap_client=openap_client,
        cache_dir=cache_dir,
    )
    notes["jkp_prior"] = alpha_bundle.get("jkp_prior")
    notes["openap_prior"] = alpha_bundle.get("openap_prior")

    # Stage 5: Calibrated % Expected Return Forecasts & Multiple-Testing Evidence
    forecast_bundle: Optional[Dict[str, Any]] = None
    if evidence:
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
            ic_prior=ic_prior,
        )
    return {
        "ingested": ingested,
        "commission": (comm_rate, min_comm),
        "factors": factor_bundle,
        "risk": risk_bundle,
        "alphas": alpha_bundle,
        "forecasts": forecast_bundle,
    }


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
    run_backtest: bool = False,
    run_cpcv: bool = False,
    verbose: bool = True,
    price_source: str = "auto",
    max_tiingo_requests: Optional[int] = 40,
    max_massive_requests: Optional[int] = 10,
    finnhub_mode: str = "auto",
    max_finnhub_requests: Optional[int] = 165,
    price_check: bool = True,
    max_names: Optional[int] = None,
    no_trade_band: float = 0.0,
    fractional: bool = False,
    min_order: Optional[float] = None,
    use_jkp_prior: bool = False,
    use_openap_prior: bool = False,
    market_vol: str = "default",
    ic_prior: str = "sceptical",
    commission_bps: Optional[float] = None,
    min_commission: Optional[float] = None,
    paper: bool = False,
    long_only_guard: str = "evidence",
    tax_lots_path: Optional[str] = None,
    tiingo_client: Any = None,
    massive_client: Any = None,
    finnhub_client: Any = None,
    price_fetcher: Any = None,
    jkp_client: Any = None,
    openap_client: Any = None,
) -> Dict[str, Any]:
    """
    Execute the complete end-to-end daily alpha forecasting & portfolio construction workflow.

    Data controls: ``price_source`` (``auto`` / ``yahoo`` / ``delisting_aware``), ``max_tiingo_requests``,
    ``max_massive_requests``, ``finnhub_mode`` (``auto`` / ``on`` / ``off`` for US consensus EPS surprises,
    analyst recommendations & Form 4 insider MSPR via ``FINNHUB_API_KEY``), ``max_finnhub_requests``,
    ``price_check`` (cross-source sanity check of the largest orders' last close against Massive/Tiingo/Finnhub),
    ``use_jkp_prior`` (causal point-in-time Jensen-Kelly-Pedersen 2023 global theme priors, CC BY-NC 4.0), and
    ``use_openap_prior`` (causal point-in-time Chen-Zimmermann Open Source Asset Pricing US theme priors).

    Risk & Order controls: ``market_vol`` (``default`` / ``garch`` / ``gjr`` / ``none`` for the
    FactorRiskModel market factor), ``max_names`` (cardinality cap), ``no_trade_band`` (fraction of NAV),
    ``fractional`` shares and ``min_order`` (minimum order value in account currency).

    Calibration & cost controls: ``ic_prior`` (``sceptical``: the forecast has the size the signal's own
    out-of-sample record supports and is zero without one; ``literature``: the positive prior of published
    signals with a floor), ``commission_bps`` and ``min_commission`` (the broker's commission as bps of the
    trade value and its minimum per order; ``None`` takes the market's entry in ``BROKER_COMMISSIONS``),
    ``long_only_guard`` (which stocks ``long_only`` mode bars from new purchases: ``evidence``, a forecast below
    zero by more than one standard error; ``sign``, any negative forecast; ``off``, none).

    ``paper=True`` carries a hypothetical portfolio from run to run in ``<report_dir>/paper_portfolio.json``:
    the previous run's orders are filled at the next close, the account is marked to market against a
    benchmark account, and today's orders start from its positions (``capital`` only funds a new ledger).
    """
    if paper and (holdings_path or tax_lots_path):
        raise ValueError("paper=True keeps its own positions in the ledger; do not combine it with a holdings or tax-lots file.")
    _validate_runner_controls(
        capital=capital,
        portfolio_mode=portfolio_mode,
        max_names=max_names,
        no_trade_band=no_trade_band,
        min_order=min_order,
        max_tiingo_requests=max_tiingo_requests,
        max_massive_requests=max_massive_requests,
        finnhub_mode=finnhub_mode,
        max_finnhub_requests=max_finnhub_requests,
        market_vol=market_vol,
        ic_prior=ic_prior,
        commission_bps=commission_bps,
        min_commission=min_commission,
        long_only_guard=long_only_guard,
    )
    # Stages 1 to 5: data, factors, risk, combined forecasts and their calibration
    research = research_market(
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
        price_source=price_source,
        max_tiingo_requests=max_tiingo_requests,
        max_massive_requests=max_massive_requests,
        finnhub_mode=finnhub_mode,
        max_finnhub_requests=max_finnhub_requests,
        price_fetcher=price_fetcher,
        tiingo_client=tiingo_client,
        massive_client=massive_client,
        finnhub_client=finnhub_client,
        use_jkp_prior=use_jkp_prior,
        use_openap_prior=use_openap_prior,
        jkp_client=jkp_client,
        openap_client=openap_client,
        market_vol=market_vol,
        commission_bps=commission_bps,
        min_commission=min_commission,
        n_boot=n_boot,
        ic_prior=ic_prior,
    )
    ingested = research["ingested"]
    panel: pd.DataFrame = ingested["panel"]
    mkt: EquityMarket = ingested["market"]
    latest_date: pd.Timestamp = ingested["latest_date"]
    notes: Dict[str, Any] = ingested["notes"]
    comm_rate, min_comm = research["commission"]
    factor_bundle = research["factors"]
    risk_bundle = research["risk"]
    alpha_bundle = research["alphas"]
    forecast_bundle = research["forecasts"]
    if report_dir is None:
        report_dir = f"factorlab_daily_alpha_{mkt.key}"

    # Parse existing holdings (if supplied) before portfolio construction so turnover/FTT penalties anchor on them
    all_latest_px = (
        panel["raw_close"]
        .loc[panel.index.get_level_values(0) <= latest_date]
        .groupby(level=1)
        .last()
        .astype(float)
    )
    bench_px_note = notes.get("benchmark_price")
    if bench_px_note is not None and np.isfinite(float(bench_px_note)) and float(bench_px_note) > 0.0:
        if str(mkt.benchmark) not in all_latest_px.index or not np.isfinite(all_latest_px.get(str(mkt.benchmark), np.nan)):
            all_latest_px.loc[str(mkt.benchmark)] = float(bench_px_note)
    if not paper:
        notes["prices_after_the_scores"] = _use_later_closes(
            forecast_bundle["forecast_table"], all_latest_px, ingested.get("later_closes")
        )
    paper_bundle: Optional[Dict[str, Any]] = None
    if paper:
        # Fill the previous run's orders, mark the ledger to today's close and start from its positions and cash
        paper_bundle = open_paper_portfolio(
            report_dir,
            panel,
            mkt,
            ingested["benchmark_ret"],
            latest_date,
            capital,
            portfolio_mode,
            fractional=fractional,
            simulated=bool(notes.get("simulated")),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_holdings = Path(tmp_dir) / "paper_holdings.json"
            tmp_holdings.write_text(
                json.dumps(
                    {
                        "shares": {str(t): float(v) for t, v in paper_bundle["shares"].items()},
                        "CASH": float(paper_bundle["cash"]),
                    }
                ),
                encoding="utf-8",
            )
            curr_shares, curr_weights, eff_capital = parse_current_holdings(
                str(tmp_holdings),
                forecast_bundle["forecast_table"]["price"],
                capital,
                fallback_prices=all_latest_px,
            )
        curr_shares.attrs["capital_source"] = f"paper portfolio ledger ({PAPER_LEDGER_NAME})"
    elif holdings_path is None and tax_lots_path is not None:
        lots_in = parse_tax_lots(tax_lots_path)
        agg_sh: Dict[str, float] = {}
        for lt in lots_in:
            agg_sh[lt.asset] = agg_sh.get(lt.asset, 0.0) + float(lt.shares)
        px_ref = forecast_bundle["forecast_table"]["price"]
        lot_val = sum(
            sh_v * float(px_ref.get(sym, all_latest_px.get(sym, 0.0)))
            for sym, sh_v in agg_sh.items()
            if np.isfinite(float(px_ref.get(sym, all_latest_px.get(sym, np.nan))))
        )
        cash_rem = max(0.0, float(capital) - float(lot_val))
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_lot_h = Path(tmp_dir) / "tax_lot_holdings.json"
            tmp_lot_h.write_text(
                json.dumps({"shares": agg_sh, "CASH": cash_rem}),
                encoding="utf-8",
            )
            curr_shares, curr_weights, eff_capital = parse_current_holdings(
                str(tmp_lot_h),
                px_ref,
                capital,
                fallback_prices=all_latest_px,
            )
        curr_shares.attrs["capital_source"] = f"tax lots file ({Path(tax_lots_path).name})"
    else:
        curr_shares, curr_weights, eff_capital = parse_current_holdings(
            holdings_path,
            forecast_bundle["forecast_table"]["price"],
            capital,
            fallback_prices=all_latest_px,
        )

    # Stage 6: Tax- & Cost-Aware Conic MVO + Gârleanu-Pedersen Dynamic Portfolio + Euler Risk Attribution
    portfolio_bundle = construct_optimal_portfolios(
        panel,
        forecast_bundle,
        risk_bundle,
        mkt,
        latest_date,
        portfolio_mode=portfolio_mode,
        primary_optimizer=primary_optimizer,
        current_weights=curr_weights,
        max_names=max_names,
        capital=eff_capital,
        fractional=fractional,
        current_shares=curr_shares,
        long_only_guard=long_only_guard,
        tax_lots_path=tax_lots_path,
    )

    # Stage 7: Whole-Share (or fractional) Order Execution Blotter
    blotter_bundle = build_holdings_and_order_blotter(
        forecast_bundle["forecast_table"],
        portfolio_bundle,
        curr_shares,
        curr_weights,
        eff_capital,
        extra_prices=all_latest_px,
        market=mkt,
        no_trade_band=no_trade_band,
        fractional=fractional,
        min_order=min_order,
        commission_rate=comm_rate,
        min_commission=min_comm,
        members=notes.get("members_now"),
    )
    blotter_bundle["summary"]["capital_source"] = str(curr_shares.attrs.get("capital_source", "--capital"))
    if paper:
        # The paper holdings reach the parser through a temporary file; name the ledger, not that file.
        blotter_bundle["summary"]["cash_source"] = f"paper portfolio ledger ({PAPER_LEDGER_NAME})"

    # Stage 7.1: Cross-source last-close sanity check of the largest orders (US live + API keys; never raises)
    data_quality = cross_source_price_check(
        blotter_bundle["blotter"],
        panel,
        latest_date,
        mkt,
        simulated=bool(notes.get("simulated")),
        enabled=bool(price_check),
        tiingo=tiingo_client,
        massive=massive_client,
        finnhub=finnhub_client,
    )
    blotter_bundle["blotter"] = apply_review_flags(blotter_bundle["blotter"], data_quality)
    blotter_bundle["summary"]["n_review"] = int((blotter_bundle["blotter"]["status"] == "REVIEW").sum())

    # Paper portfolio: queue today's orders for the next close, store the forecasts and the predicted risk
    if paper_bundle is not None:
        close_paper_portfolio(
            paper_bundle,
            panel,
            forecast_bundle,
            portfolio_bundle,
            blotter_bundle,
            risk_bundle,
            curr_weights,
            mkt,
            latest_date,
            commission_rate=comm_rate,
            min_commission=min_comm,
            portfolio_mode=portfolio_mode,
        )
    # Share of the account the evidence supports for this stock portfolio (a guide; the orders are unchanged)
    measured_turnover = (
        (paper_bundle.get("scorecard") or {}).get("turnover_one_way_ann")
        if (paper_bundle is not None and (paper_bundle.get("scorecard") or {}).get("enough_history"))
        else None
    )
    executed = describe_executed_portfolio(portfolio_bundle, blotter_bundle["blotter"], forecast_bundle["forecast_table"], risk_bundle)
    portfolio_bundle["executed"] = executed
    sizing = evidence_based_allocation(
        {
            **portfolio_bundle,
            **{k: executed[k] for k in ("predicted_vol_ann", "predicted_te_ann", "exp_portfolio_active_21d_pct", "exp_portfolio_active_ann_pct")},
            "target_weights": executed["weights"],
            "market_exposure": {**dict(portfolio_bundle.get("market_exposure") or {}), "portfolio_market_beta": executed["portfolio_market_beta"]},
        }
        if executed["invested_share"] >= 0.5
        else portfolio_bundle,
        forecast_bundle["forecast_table"],
        turnover_one_way_ann=measured_turnover,
        extra_cost_rate=_commission_above_the_rate(blotter_bundle["blotter"], executed["weights"], eff_capital, comm_rate, min_comm),
    )

    # Optional Stage 7.5: Walk-Forward Historical Backtest & CPCV Validation (--backtest, --cpcv)
    backtest_bundle: Optional[Dict[str, Any]] = None
    if run_backtest or run_cpcv:
        backtest_bundle = run_walk_forward_backtest_validation(
            panel=panel,
            alpha_bundle=alpha_bundle,
            risk_bundle=risk_bundle,
            forecast_bundle=forecast_bundle,
            market=mkt,
            benchmark_ret=ingested["benchmark_ret"],
            rf_annual=ingested["rf_annual"],
            latest_date=latest_date,
            portfolio_mode=portfolio_mode,
            primary_optimizer=primary_optimizer,
            capital=eff_capital,
            run_cpcv=bool(run_cpcv),
            commission_rate=comm_rate,
            min_commission=min_comm,
            ic_prior=ic_prior,
        )

    # Results ahead of the shares the portfolio holds after the orders (live runs; at most 40 look-ups)
    if risk_bundle.get("release_risk") is not None and not notes.get("simulated"):
        held_after = list(weights_after_orders(blotter_bundle["blotter"]).sort_values(ascending=False).index[:40])
        try:
            if yf_module is None:
                import yfinance as release_source
            else:
                release_source = yf_module
            notes["releases_ahead"] = upcoming_reports(release_source, held_after, latest_date, within_days=RELEASE_LOOK_AHEAD_DAYS)
        except Exception as exc:  # a calendar that does not answer must not stop the orders
            notes["releases_ahead_error"] = f"{type(exc).__name__}: {exc}"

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
        backtest_bundle=backtest_bundle,
        data_quality=data_quality,
        paper_bundle=paper_bundle,
        sizing=sizing,
    )

    if verbose:
        ccy = mkt.currency_symbol
        bsum = blotter_bundle["summary"]
        ft = forecast_bundle["forecast_table"]
        ra = portfolio_bundle.get("risk_attribution", {})
        p_info = dict(notes.get("price_source") or {})
        fh_info = dict(notes.get("finnhub") or {})
        print("=" * 100)
        print(
            f"FACTORLAB DAILY ALPHA FORECAST & PORTFOLIO RUNNER [{mkt.region.upper()} | {as_of or latest_date.strftime('%Y-%m-%d')}] "
            + ("(SIMULATED)" if notes.get("simulated") else "(LIVE)")
        )
        print("=" * 100)
        n_cat_total = len(EQUITY_FACTORS) + len([c for c in factor_bundle["available_names"] if c in FINNHUB_FACTOR_META])
        print(
            f"[1-2] Universe: {len(ft)} investable stocks ({mkt.name}, {mkt.currency}) | "
            f"Fundamentals: {notes['fundamentals_source']} | "
            f"Active factors: {len(factor_bundle['available_names'])}/{n_cat_total}"
        )
        if p_info:
            print(
                f"      Prices: {p_info.get('mode', 'yahoo')} ({p_info.get('reason', '')}) | by source: "
                + ", ".join(f"{k}={v}" for k, v in dict(p_info.get("source_counts", {})).items())
                + (f" | recovered delisted: {', '.join(p_info['recovered_delisted'][:8])}" if p_info.get("recovered_delisted") else "")
            )
        if fh_info.get("active"):
            print(
                f"      Finnhub PIT: {len(fh_info.get('columns', []))} signals active "
                f"({', '.join(fh_info.get('columns', []))}; {fh_info.get('requests_spent', 0)} reqs)"
            )
        risk_structure = risk_bundle["risk_structure"]
        print(
            f"[3]   Risk Model: {risk_structure.describe()} "
            f"({risk_structure.n_free_factors} free factors for {risk_structure.n_names} stocks)"
            + f" | Regime: {risk_bundle['regime_label'].upper()} "
            f"(stress={risk_bundle['stress_prob']:.0%}, turb_pct={risk_bundle['turbulence_percentile']:.0%}, scalar={risk_bundle['regime_scalar']:.2f})"
        )
        print(
            f"[4-5] Alpha Calibration: shrunk 21d OOS IC = {forecast_bundle['effective_ic_21d']:+.3f} | "
            f"Portfolio E[r_active_21d] = {executed['exp_portfolio_active_21d_pct']:+.2f}% "
            f"({executed['exp_portfolio_active_ann_pct']:+.2f}% ann.)"
        )
        print(
            f"[6-7] Portfolio ({portfolio_mode}, {primary_optimizer}): "
            f"Vol={executed['predicted_vol_ann'] * 100:.2f}% (target {portfolio_bundle['predicted_vol_ann'] * 100:.2f}%, QIS {portfolio_bundle.get('predicted_vol_qis_ann', 0.0) * 100:.2f}%), "
            f"TE={executed['predicted_te_ann'] * 100:.2f}% (target {portfolio_bundle['predicted_te_ann'] * 100:.2f}%), "
            f"Specific Risk={ra.get('specific_risk_share_pct', 0.0):.1f}%, "
            f"GP trade rate a={portfolio_bundle['gp_trade_rate']:.2f} | "
            f"Orders: {bsum['n_buys']} BUY / {bsum['n_sells']} SELL on {ccy}{bsum['capital']:,.0f} "
            f"(est. cost {ccy}{bsum['total_execution_cost']:,.2f}, FTT {ccy}{bsum['total_ftt_tax_cost']:,.2f}; "
            f"cash {ccy}{bsum.get('cash_before', 0.0):,.2f} -> {ccy}{bsum.get('cash_after', 0.0):,.2f})"
        )
        if data_quality.get("enabled") or data_quality.get("flags"):
            print(
                f"[7.1] Cross-source price check: {data_quality.get('checked', 0)} compared, "
                f"{len(data_quality.get('flags', []))} REVIEW flag(s) (> {data_quality.get('tolerance_pct', 2.0):.1f}%)"
            )
        if backtest_bundle and backtest_bundle.get("available"):
            gp_bt = backtest_bundle["garleanu_pedersen"]
            cm_bt = backtest_bundle["constrained_mvo"]
            print(
                f"[7.5] Walk-Forward OOS Backtest ({gp_bt['start']}..{gp_bt['end']}): "
                f"GP Net SR={gp_bt['net_sharpe']:+.2f} (IR={gp_bt['information_ratio']:+.2f}, "
                f"PSR={gp_bt.get('psr', np.nan):.2f}, DSR={gp_bt.get('dsr', np.nan):.2f}) | "
                f"Conic MVO Net SR={cm_bt['net_sharpe']:+.2f}"
            )
        elif backtest_bundle and backtest_bundle.get("enabled"):
            print(f"[7.5] Walk-Forward OOS Backtest skipped: {backtest_bundle.get('reason', 'insufficient history')}")
        print(f"[8]   Artifacts written to {report_dir}:")
        print(f"      - HTML dashboard : {paths['html']}")
        print(f"      - Forecasts CSV  : {paths['forecasts_csv']}")
        print(f"      - Order blotter  : {paths['orders_csv']}")
        print(f"      - Broker orders  : {paths['orders_md']}")
        if paper_bundle is not None:
            card = dict(paper_bundle.get("scorecard") or {})
            print(f"      - Paper ledger   : {paths.get('paper_ledger')}")
            print(
                f"[P]   Paper portfolio since {card.get('inception_date')}: value {ccy}{float(card.get('nav') or 0.0):,.2f} "
                f"({float(card.get('total_return') or 0.0) * 100:+.2f}% vs benchmark account "
                f"{float(card.get('benchmark_return') or 0.0) * 100:+.2f}%), {card.get('n_positions', 0)} positions, "
                f"{card.get('n_pending_orders', 0)} order(s) waiting for the next close"
            )
        if sizing.get("available"):
            print(
                f"[S]   Sizing guide (Treynor-Black): {float(sizing.get('share_of_account', 0.0)):.0%} of the account in this "
                f"portfolio, any rest in {mkt.benchmark} (net expected active return "
                f"{float(sizing['alpha_net_ann']) * 100:+.2f}% a year on {float(sizing['residual_vol_ann']) * 100:.1f}% residual risk)"
            )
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
        "benchmark_ret": ingested["benchmark_ret"],
        "rf_annual": ingested["rf_annual"],
        "notes": notes,
        "factors": factor_bundle,
        "risk": risk_bundle,
        "alphas": alpha_bundle,
        "forecasts": forecast_bundle,
        "portfolio": portfolio_bundle,
        "blotter": blotter_bundle,
        "backtest": backtest_bundle,
        "data_quality": data_quality,
        "paper": paper_bundle,
        "sizing": sizing,
        "paths": paths,
    }


# ---------------------------------------------------------------------------
# Private account: one euro account over both markets, at a broker with a fee for every order (--account fineco)
# ---------------------------------------------------------------------------


def index_members_on_dates(simulated: bool = False) -> Dict[str, Optional[Callable[[pd.Timestamp], List[str]]]]:
    """
    Date -> members of the Nasdaq-100 (``nasdaq100``) and of the S&P 500 (``sp500``) on it.

    Without the change log of the Nasdaq-100 its pinned list of today is used; without the one of the S&P 500 the entry
    is None and the whole universe counts as the index. ``from_copy`` of a function tells whether it reads an older copy.
    """
    out: Dict[str, Optional[Callable[[pd.Timestamp], List[str]]]] = {"nasdaq100": lambda day: list(NASDAQ100_MEMBERS), "sp500": None}

    def on_dates(universe: PointInTimeUniverse) -> Callable[[pd.Timestamp], List[str]]:
        cache: Dict[pd.Timestamp, List[str]] = {}

        def members(day: pd.Timestamp) -> List[str]:
            key = min(pd.Timestamp(day).normalize(), pd.Timestamp(universe.known_through))
            if key not in cache:
                cache[key] = [str(t) for t in universe.members(key)]
            return cache[key]

        members(pd.Timestamp(universe.known_through))
        members.from_copy = any(str(n).startswith(COPY_IN_USE) for n in universe.notes)  # type: ignore[attr-defined]
        return members

    sources = {"nasdaq100": fetch_nasdaq100_universe, "sp500": fetch_sp500_universe}
    for key, fetch in (sources if not simulated else {}).items():
        try:
            out[key] = on_dates(read_index_universe(key, fetch))
        except Exception as exc:  # the weights inside a few funds are then less exact, and the measured difference shows it
            warnings.warn(f"The members of the index {key} could not be read ({type(exc).__name__}: {exc}).")
    return out


def daily_skill(score: pd.Series, forward: pd.Series, horizon: int, dates: pd.DatetimeIndex, live: pd.Series) -> Dict[str, Any]:
    """
    Rank correlation of a score with the return over the next ``horizon`` bars, one value for each day.

    ``all`` has every day, ``live`` the days on which the walk-forward models had been trained (``live`` marks their
    rows), ``names`` the number of shares behind each value and ``known`` the bar on which the return was complete.
    """
    both = pd.concat({"score": score, "forward": forward}, axis=1, join="inner")
    every = cross_sectional_ic(both["score"], both["forward"], min_names=5).iloc[:, 0].dropna()
    keep = live.reindex(both.index).fillna(False).astype(bool)
    trained = every.iloc[:0]
    if bool(keep.any()):
        trained = cross_sectional_ic(both["score"].where(keep), both["forward"], min_names=5).iloc[:, 0].dropna()
    days = pd.DatetimeIndex(dates)
    at = days.get_indexer(every.index) + int(horizon)
    return {
        "all": every,
        "live": trained,
        "live_dates": pd.DatetimeIndex(sorted(keep[keep].index.get_level_values(0).unique())),
        "names": both.dropna().groupby(level=0).size().reindex(every.index),
        "known": pd.Series([days[p] if p < len(days) else pd.Timestamp("2200-01-01") for p in at], index=every.index),
    }


def pool_account_skill(records: Sequence[Dict[str, Any]], ic_prior: str = "sceptical", ic_floor: float = 0.0) -> pd.DataFrame:
    """
    One measure of skill for all markets of an account, written into the ``paths`` of each record.

    The markets share one ranking, so their forecasts need one yardstick. With a yardstick of its own the euro area
    would win: its shares are the members of today, a list that already knows who did well, and its measured skill is
    too high for that reason. The daily rank correlations are averaged over the markets, each with the square root of
    its number of shares as weight, and calibrated date by date as in :func:`causal_ic_path`, with nothing that was
    not known then. ``ic_floor`` is the least that is used: a list of top picks needs an order even when no skill has
    been shown. Returns the table for the report.
    """
    prior, floor = IC_PRIOR_MEANS[ic_prior], max(float(IC_PRIOR_FLOORS[ic_prior]), float(ic_floor))
    signals = (("alpha_21d", 21, prior[21], "one month"), ("alpha_63d", 63, prior[63], "three months"), ("alpha_composite", 21, prior["composite_21"], "all horizons"))
    days = records[0]["dates"]
    for r in records[1:]:
        days = days.union(r["dates"])
    rows = []

    def average(parts: Sequence[pd.Series], weights: Sequence[pd.Series]) -> pd.Series:
        v = pd.concat(list(parts), axis=1, sort=True)
        w = pd.concat([x.reindex(v.index) for x in weights], axis=1).to_numpy(dtype=float) * v.notna().to_numpy()
        return pd.Series(np.nansum(v.to_numpy(dtype=float) * w, axis=1) / np.nansum(w, axis=1), index=v.index).sort_index()

    def row(market: str, signal: str, values: pd.Series, horizon: int, mean: float, used: Optional[float]) -> Dict[str, Any]:
        stat = _shrink_ic_values(values.to_numpy(dtype=float), horizon, float(mean))
        return {
            "Market": market, "Signal": signal, "Measured rank correlation": f"{stat['raw_ic']:+.3f}", "t statistic": f"{stat['ic_t']:+.1f}",
            "Used": "" if used is None else f"{used:.3f}" + (" (the least)" if floor > 0.0 and used <= floor + 1e-12 else ""), "Days": int(stat["n_dates"]),
        }

    for column, horizon, mean, label in signals:
        parts = [r["signals"][column] for r in records]
        weights = [np.sqrt(p["names"]) for p in parts]
        every = average([p["all"] for p in parts], weights)
        trained = average([p["live"] for p in parts], weights) if any(len(p["live"]) for p in parts) else every.iloc[:0]
        done = pd.concat([p["known"] for p in parts], axis=1, sort=True).reindex(every.index).max(axis=1).cummax()
        live_dates = parts[0]["live_dates"]
        for p in parts[1:]:
            live_dates = live_dates.union(p["live_dates"])
        path = np.full(len(days), max(float(mean), floor))
        vals, vals_live = every.to_numpy(dtype=float), trained.to_numpy(dtype=float)
        n_all = np.searchsorted(done.to_numpy(), days.to_numpy(), side="right")
        n_live = np.searchsorted(done.reindex(trained.index).to_numpy(), days.to_numpy(), side="right")
        enough = np.searchsorted(live_dates.to_numpy(), days.to_numpy(), side="right") >= 120
        for i in range(int(horizon), len(days)):
            seen = vals_live[: n_live[i]] if enough[i] else vals[: n_all[i]]
            path[i] = max(float(_shrink_ic_values(seen, horizon, float(mean))["shrunk_ic"]), floor)
        pooled = pd.Series(path, index=days).clip(0.0, 0.10)
        for r in records:
            r["paths"][column] = pooled.reindex(r["dates"])
            own = r["signals"][column]
            if len(records) > 1:
                rows.append(row(r["market"], label, own["live"] if len(own["live"]) >= 120 else own["all"], horizon, mean, None))
        rows.append(row("both together" if len(records) > 1 else records[0]["market"], label, trained if len(trained) >= 120 else every, horizon, mean, float(pooled.iloc[-1])))
    table = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(dict.fromkeys(table["Market"]))}
    return table.sort_values("Market", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


#: What the report calls the groups of factors and the models behind a forecast.
ACCOUNT_THEMES: Dict[str, str] = {
    "momentum": "momentum", "value": "low valuation", "profitability": "profitability", "quality": "quality", "investment": "careful investment",
    "risk": "low risk", "volume": "trading activity", "reversal": "short-term reversal", "events_peers": "news and peers",
}
ACCOUNT_MODELS: Tuple[str, ...] = (
    "ew_all", "fmom_all", "wf_cost_sdf_21d", "wf_rff_sdf_21d", "wf_ridge_21d", "wf_gbdt_21d", "wf_ipca_21d", "wf_rff_21d",
)


def account_market_data(
    research: Dict[str, Any],
    holding_days: float = 126.0,
    ic_prior: str = "sceptical",
    indices: Optional[Mapping[str, Optional[Callable[[pd.Timestamp], Iterable[str]]]]] = None,
) -> Tuple[MarketData, Dict[str, Any]]:
    """
    One market's research as the account needs it, on any date and with nothing later than that date.

    The forecast of a share on a date is the one Stage 5 makes: the skill measured until then times the specific
    volatility times the score, for 21 and for 63 days. Each is carried to the holding period of the account with the
    speed at which its score has faded so far (``blend_alpha``). The skill is read from the ``paths`` of the second
    result, the record of this market; :func:`pool_account_skill` fills them from the records of all markets.
    ``indices`` is :func:`index_members_on_dates`.
    """
    panel: pd.DataFrame = research["ingested"]["panel"]
    mkt: EquityMarket = research["ingested"]["market"]
    latest = pd.Timestamp(research["ingested"]["latest_date"])
    combs: pd.DataFrame = research["alphas"]["combinations"]
    model: FactorRiskModel = research["risk"]["risk_model"]
    in_univ = research["alphas"]["in_universe"].reindex(combs.index).fillna(False).astype(bool)
    names = panel.index.get_level_values(1).unique()
    dates = pd.DatetimeIndex(panel.index.get_level_values(0).unique()).sort_values()

    def wide(series: pd.Series) -> pd.DataFrame:
        return series.unstack(level=1).reindex(index=dates, columns=names)

    trained = in_univ & (combs["wf_cost_sdf_21d"].notna() if "wf_cost_sdf_21d" in combs.columns else combs["alpha_21d"].notna())
    record: Dict[str, Any] = {"market": mkt.name, "dates": dates, "signals": {}, "paths": {}}
    for column, horizon in (("alpha_21d", 21), ("alpha_63d", 63), ("alpha_composite", 21)):
        record["signals"][column] = daily_skill(
            combs[column].where(in_univ), _causal_forward_returns(panel["close"], horizon, latest), horizon, dates, trained
        )
    pool_account_skill([record], ic_prior)
    paths: Dict[str, pd.Series] = record["paths"]
    scores = {c: wide(combs[c].where(in_univ)) for c in ("alpha_21d", "alpha_63d", "alpha_composite")}
    spec = np.sqrt(model.specific_variances().reindex(index=dates, columns=names))
    sleeves = combs[["alpha_21d", "alpha_63d"]]
    decays: Dict[pd.Timestamp, Dict[str, float]] = {}

    def day_of(day: pd.Timestamp) -> pd.Timestamp:
        return dates[max(int(dates.searchsorted(pd.Timestamp(day), side="right")) - 1, 0)]

    def alpha(day: pd.Timestamp) -> pd.Series:
        t = day_of(day)
        if t not in decays:
            decays[t] = GarleanuPedersenOptimizer.estimate_sleeve_decays(
                sleeves, as_of=t, universe=in_univ, prior_decays={k: HORIZON_DECAYS[k] for k in ("alpha_21d", "alpha_63d")}
            )
        z = {c: scores[c].loc[:t].iloc[-5:].ffill().iloc[-1].fillna(0.0) for c in scores}
        vol = spec.loc[:t].iloc[-5:].ffill().iloc[-1]
        vol = vol.fillna(float(vol.median()) if vol.notna().any() else 0.015)
        month = (
            0.65 * float(paths["alpha_21d"].at[t]) * z["alpha_21d"] + 0.35 * float(paths["alpha_composite"].at[t]) * z["alpha_composite"]
        ) * vol * np.sqrt(21.0)
        quarter = float(paths["alpha_63d"].at[t]) * z["alpha_63d"] * vol * np.sqrt(63.0)
        return blend_alpha({21.0: month, 63.0: quarter}, {21.0: decays[t]["alpha_21d"], 63.0: decays[t]["alpha_63d"]}, holding_days)

    themes = research["alphas"].get("ml_frame")
    theme_cols = [c for c in themes.columns if str(c).startswith("sleeve_")] if isinstance(themes, pd.DataFrame) else []
    model_cols = [c for c in ACCOUNT_MODELS if c in combs.columns]

    def detail(day: pd.Timestamp) -> pd.DataFrame:
        """Standard score of each share in each group of factors, and how many of the models place it above the middle."""
        t = day_of(day)
        here = in_univ.xs(t, level=0)
        here = here.index[here.to_numpy(dtype=bool)]
        out = pd.DataFrame(index=here)
        if theme_cols:
            z = themes.xs(t, level=0)[theme_cols].reindex(here).astype(float)
            z = (z - z.mean()) / z.std(ddof=0).where(lambda s: s > 0.0)
            for c in theme_cols:
                key = str(c)[len("sleeve_"):]
                out[f"theme:{ACCOUNT_THEMES.get(key, key.replace('_', ' '))}"] = z[c]
        votes = combs.xs(t, level=0)[model_cols].reindex(here).astype(float) if model_cols else pd.DataFrame(index=here)
        votes = votes.dropna(axis=1, how="all")
        out["models_for"] = votes.gt(votes.median()).sum(axis=1).astype(float)
        out["models"] = float(votes.shape[1])
        return out

    close = wide(panel["raw_close"])
    priced = close.notna()
    later = research["ingested"].get("later_closes")
    if later is not None and len(later):
        # Days on which only some of the exchanges were open (24 December): no scores, but their closes are the last prices
        extra = later.reindex(columns=names)
        close = pd.concat([close, extra.loc[extra.index > dates[-1]].dropna(how="all")])

    def model_on(day: pd.Timestamp) -> Tuple[pd.Timestamp, pd.DataFrame]:
        """Covariance per bar and its date; a share without a bar on ``day`` is found in the matrix of one of the days before."""
        pos = int(dates.searchsorted(pd.Timestamp(day), side="right")) - 1
        want = set(names[priced.iloc[max(pos - 4, 0) : pos + 1].any().to_numpy()])
        best, on = pd.DataFrame(), dates[max(pos, 0)]
        for back in range(5):
            if pos - back < 0:
                break
            cov = model.covariance(dates[pos - back], on_missing="drop")
            if len(cov) > len(best):
                best, on = cov, dates[pos - back]
            if len(want - set(best.index)) == 0:
                break
        return on, best

    def covariance(day: pd.Timestamp) -> pd.DataFrame:
        """Annual covariance matrix."""
        return model_on(day)[1] * float(ANN_FACTOR)

    def factors(day: pd.Timestamp) -> MarketFactors:
        """What is behind that matrix, so that the account knows which risks two markets share."""
        on, _ = model_on(day)
        exposures, factor_cov, _ = model.factor_structure(on, on_missing="drop")
        return MarketFactors(exposures, factor_cov * float(ANN_FACTOR), model.factor_returns_.loc[:on])

    def day_of_factors(day: pd.Timestamp) -> Optional[FactorDay]:
        """What the model says about the returns of one day, to divide the result of the account."""
        return factor_day(model, day)

    company = {**dict(panel.attrs.get("company_names", {})), **dict(mkt.names)}
    fixed = bool(research["ingested"]["universe"].is_survivor_only)      # today's list for every past day
    last = panel.groupby(level=1)[["sector", "country"]].last()
    data = MarketData(
        key="us" if mkt.edgar else "eurozone",
        currency=mkt.currency,
        close=close,
        ret=wide(panel["ret"]),
        size=wide(cap_weight_basis(panel)),
        # A share without a bar is still a member when only its own exchange was closed
        member=wide(panel["in_universe"]).astype(float).ffill(limit=3).fillna(0.0) > 0.5,
        alpha=alpha,
        covariance=covariance,
        factors=factors,
        factor_day=day_of_factors,
        half_spread=wide(panel["half_spread"]),
        names={str(t): str(company.get(t, t)) for t in names},
        # "Unknown" marks companies that have left the index: as a sector of its own it would tell the past who was going to leave
        sectors={str(t): "" if str(v) in ("Unknown", "nan", "None") else str(v) for t, v in last["sector"].items()},
        countries=last["country"].astype(str).to_dict(),
        nasdaq100=(indices or {}).get("nasdaq100") if mkt.edgar else None,
        index_members=(indices or {}).get("sp500") if mkt.edgar else None,
        detail=detail,
        fixed_members=fixed,
        expected=tuple(str(t) for t in research["ingested"]["notes"].get("members_now") or ()),
    )
    groups = group_returns(data.ret, data.size, data.member, data.sectors)
    tables: Dict[pd.Timestamp, pd.DataFrame] = {}

    def sectors_on(day: pd.Timestamp) -> pd.DataFrame:
        t = day_of(day)
        if t not in tables:
            tables[t] = sector_view(groups, data.index_ret, t, holding_days)
        return tables[t]

    data.sector_view = lambda day: sectors_on(day)["view"]
    record["sectors"] = sectors_on
    return data, record


def signal_trial_data(
    research: Mapping[str, Any], members: Optional[Callable[[pd.Timestamp], Iterable[str]]], universe_mode: str, simulated: bool
) -> Union[TrialData, str, None]:
    """
    What the signals on trial read, or why they have to wait, or None where their rule cannot be followed: it ranks the members
    the S&P 500 had on each day, so it needs live prices of all of them.
    """
    if simulated or universe_mode not in PIT_UNIVERSE_MODES:
        return None
    panel, notes = research["ingested"]["panel"], research["ingested"]["notes"]
    if members is None or getattr(members, "from_copy", False) or notes.get("members_from_copy"):
        return "the members of the index could not be read today"
    # Yahoo's research spending has other definitions and dates than the reports to the SEC the rule was tested on
    table = panel[["ret", "mkt_cap", "close_unadj", "volume", *(["rd_expense"] if notes["fundamentals_source"] == "edgar" else [])]].copy()
    # A bar that was carried forward (no volume) has a return of zero that nobody measured
    table["ret"] = table["ret"].where(table["volume"].notna())
    return TrialData.from_panel(table, members)


def follow_signal_trials(path: Path, inputs: Union[TrialData, str], picks: Sequence[str], names: Mapping[str, str]) -> Dict[str, Any]:
    """Move the record at ``path`` to today and return what the page shows of it. With a text for ``inputs`` it only says why it waits."""
    trial = SignalTrial.load(path, default_signals())
    if isinstance(inputs, str):
        trial.problems = dict.fromkeys(trial.signals, inputs)
    else:
        trial.advance(inputs)
        write_text_atomic(path, json.dumps(trial.to_dict()))
    return trial.report(picks, names)


def account_macro_shocks(days: pd.DatetimeIndex, simulated: bool = False, seed: int = 0) -> pd.DataFrame:
    """
    Daily changes of the ten-year Treasury yield (percentage points) and of the oil price (log returns) on the days of
    an account. From FRED, which needs no key; with ``FRED_API_KEY`` in the environment through its API, which some
    networks reach when they do not reach the download. Offline: random numbers of the size of the real series.
    """
    if simulated:
        rng = np.random.default_rng(int(seed) + 977)
        return pd.DataFrame({"rate": rng.normal(0.0, 0.05, len(days)), "oil": rng.normal(0.0, 0.025, len(days))}, index=days)
    from factorlab.data.sources import FredClient

    levels = FredClient().macro_levels(start=days[0] - pd.Timedelta(days=10), end=days[-1], series=ACCOUNT_MACRO_SERIES)
    return macro_shocks(levels, days)


def upcoming_reports(source: Any, tickers: Sequence[str], day: pd.Timestamp, within_days: int = 10) -> Dict[str, pd.Timestamp]:
    """Next earnings date of each ticker that falls within ``within_days`` days of ``day``, from Yahoo; silent when unknown."""
    out: Dict[str, pd.Timestamp] = {}
    for t in tickers:
        try:
            calendar = source.Ticker(t).calendar
            stamps = calendar.get("Earnings Date") if isinstance(calendar, Mapping) else None
            for stamp in stamps or []:
                when = pd.Timestamp(stamp).normalize()
                if day < when <= day + pd.Timedelta(days=int(within_days)):
                    out[str(t)] = when
                    break
        except Exception:  # a missing calendar must not stop the orders
            continue
    return out


def _record_figure(lines: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(lines.index, lines["gross"], color="#8a8a8a", lw=1.3, label="before costs")
    ax.plot(lines.index, lines["net"], color="#1f4e79", lw=1.6, label="after costs")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_ylabel("Against the index, %")
    ax.plot(lines.index, lines["average"], color="#b0413e", lw=1.1, ls="--", label="average share of the same markets")
    ax.set_title("The lists of the past", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def _account_figure(history: pd.DataFrame, title: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(history.index, history["account"], color="#1f4e79", lw=1.6, label="Account")
    axes[0].plot(history.index, history["reference"], color="#8a8a8a", lw=1.4, label="Index funds only")
    axes[0].set_ylabel("Value, start = 100")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_title(title, loc="left", fontsize=11)
    axes[1].plot(history.index, (history["account"] / history["reference"] - 1.0) * 100.0, color="#b0413e", lw=1.4)
    axes[1].axhline(0.0, color="#444444", lw=0.8)
    axes[1].set_ylabel("Difference, %")
    for ax in axes:
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def _sources_figure(result: AccountAttribution, title: str) -> plt.Figure:
    """The cumulative parts of a result in four groups, and their sum."""
    curves = result.curves() * 100.0
    colours = ("#257de0", "#e8590c", "#7c4dd6", "#0f9d74")       # told apart by colour-blind readers too
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axhline(0.0, color="#444444", lw=0.8)
    for name, colour in zip([c for c in curves.columns if c != "Difference"], colours):
        ax.plot(curves.index, curves[name], color=colour, lw=1.5, label=name)
    ax.plot(curves.index, curves["Difference"], color="#191919", lw=2.0, label="Difference to the index funds" if result.returns is not None else "Difference to the indices")
    ax.set_ylabel("Since the start, %")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(frameon=False, loc="lower center", fontsize=9, ncol=3)      # below the lines, which can go anywhere
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    return fig


def account_sources(
    data: AccountData,
    past: Optional[Mapping[str, Any]] = None,
    ledger: Optional[PaperAccount] = None,
    diary: Optional[AccountDiary] = None,
    simulation: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Where the results come from, for :func:`~factorlab.portfolio.account.account_html`: the real account, the paper
    account, the lists of the past and the simulation, as far as they are there. A record that cannot be divided says so.
    """
    out: List[Dict[str, Any]] = []
    end = data.calendar()[-1]

    def add(name: str, divide: Callable[[], AccountAttribution], who: str, against: str, title: Optional[str], more: str = "", shares: bool = True) -> None:
        try:
            result = divide()
        except Exception as exc:  # the other records can still be shown
            out.append({"name": name, "summary": {"days": 0}, "text": f"{who} could not be divided ({type(exc).__name__}: {exc})."})
            return
        out.append(
            {
                "name": name, "summary": result.summary(), "text": (result.describe(who, against) + more).strip(), "factors": result.factor_table(),
                "shares": result.share_table() if shares else None,
                "figure": (_sources_figure(result, title), "The parts add up to the black line.") if title and len(result.parts) >= 20 else None,
            }
        )

    def until_now(days: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [d for d in days if pd.Timestamp(d["date"]) <= end]      # the page of a past day does not know the later ones

    own = until_now(diary.paired_days()) if diary is not None else []
    if diary is not None and (diary.history or diary.waiting):
        note = (
            " Orders are read from the changes in the holdings file and counted at the closing price of the first trading day after the file before, with "
            "the estimated fees; money that they do not explain counts as paid in or out."
        )
        if diary.waiting:
            note += f" The file of {diary.waiting[-1]['day']} counts with the next run, once every market of the account has closed on that day and its prices are there."
        if diary.passed_over:
            names = ", ".join(diary.passed_over["shares"])
            note += (
                f" The file of {diary.passed_over['day']} was passed over, and the account stands still since the last file before it: {names} had a split or a "
                f"spin-off, and the file has the number of shares from before. Correct it, or if the number is right run once with --shares-checked {names.replace(' ', '')}."
            )
        if diary.left_out:
            note += f" Left out, because there are no prices for them: {', '.join(diary.left_out)}."
        if own:
            add("Your account", lambda: attribute_account(own, data), "Your account", "the core index funds in the mix of your settings", "Your account", note)
        else:
            start = diary.history[0]["date"] if diary.history else diary.waiting[0]["day"]
            out.append({"name": "Your account", "summary": {"days": 0}, "text": f"Your account is followed from {start} on; the first result comes with the next trading day.{note}"})
    paper = until_now(ledger.paired_days()) if ledger is not None else []
    if paper:
        add("Paper account", lambda: attribute_account(paper, data), "The paper account", "the core funds only", None if own else "Paper account")
    if past is not None and len(past["daily"]):
        add(
            "Past lists", lambda: attribute_lists(past, data), "The lists of the past", "the indices of their markets, after costs and the tax on dividends", "The lists of the past",
            shares=False,
        )
    if simulation is not None and simulation.get("sources"):
        out.append({"name": "Simulation", **simulation["sources"]})
    return out


def account_rules(
    style: str = "picks",
    top: int = 10,
    risk_aversion: Optional[float] = None,
    max_stock_weight: Optional[float] = None,
    max_sector_weight: Optional[float] = None,
    max_stocks: Optional[int] = None,
    stock_share: Optional[float] = None,
    cash_buffer: float = 0.01,
    hurdle: Optional[Union[str, float]] = None,
    max_etf_share: float = 0.30,
    max_market_weight: float = 0.70,
) -> Dict[str, Any]:
    """
    The rules of the private account, with the defaults of its style where nothing is given.

    ``picks``: ``top`` places of about the same size, nearly all of the money in them, at most 30% in one sector, 30%
    in funds and 70% in one market. ``core``: index funds, and single shares only where they pay for themselves.
    ``hurdle`` is how many times an order has to earn its costs. ``"auto"`` works out from the costs and the forecasts of
    the day what the exchange of a pick has to bring (:class:`~factorlab.portfolio.account.SwitchRule`).
    """
    if isinstance(hurdle, str) and hurdle != "auto":
        raise ValueError(f"hurdle must be a number or 'auto', got {hurdle!r}.")
    def pick(value: Optional[float], default: float) -> float:
        return float(default if value is None else value)

    if style == "core":
        if hurdle == "auto":
            raise ValueError("hurdle='auto' is for the exchange of picks: give an account of index funds a number.")
        return {
            "style": "core", "risk_aversion": pick(risk_aversion, 3.0), "max_stock_weight": pick(max_stock_weight, 0.10), "max_stocks": max_stocks,
            "min_stock_share": pick(stock_share, 0.0), "cash_buffer": float(cash_buffer), "hurdle": pick(hurdle, ACCOUNT_HURDLE),
        }
    if style != "picks":
        raise ValueError(f"style must be 'picks' or 'core', got {style!r}.")
    places = int(top if max_stocks is None else max_stocks)
    if places < 1:
        raise ValueError(f"The number of picks must be at least 1, got {places}.")
    # A little more than an equal part: shares come in whole numbers
    return {
        "style": "picks", "risk_aversion": pick(risk_aversion, 0.1), "max_stock_weight": pick(max_stock_weight, min(1.1 / places, 1.0)),
        "max_stocks": places, "min_stock_share": pick(stock_share, 0.9), "cash_buffer": float(cash_buffer),
        "hurdle": "auto" if hurdle == "auto" else pick(hurdle, ACCOUNT_HURDLE),
        "max_sector_weight": pick(max_sector_weight, 0.30), "max_market_weight": float(max_market_weight), "max_fund_share": float(max_etf_share),
    }


def _failed_account_run(out_dir: Path, exc: BaseException, simulated: bool) -> Dict[str, Any]:
    """Replace the pages of the last run by one that says that there are no orders today, and why."""
    reason = _without_keys(f"{type(exc).__name__}: {exc}")
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    page = HtmlReport(title="Daily account report" + (" (SIMULATED DATA)" if simulated else ""), subtitle=f"The run of {now} did not finish.")
    page.status_list([("warning", f"DO NOT TRADE: there are no orders from this run. {reason}")])
    page.paragraph("The holdings, the paper account and what the last run saw are unchanged. Run the script again; the pages of earlier days are still in this folder.")
    text = f"# DO NOT TRADE\n\nThe run of {now} did not finish, so there are no orders.\n\n- {reason}\n"
    return {
        "html": str(write_text_atomic(out_dir / "latest.html", page.to_html())),
        "orders_md": str(write_text_atomic(out_dir / f"orders_{now[:10]}.md", text)),
        "orders_csv": str(write_text_atomic(out_dir / "latest_orders.csv", "ticker,name,side,shares\nDO NOT TRADE,the run did not finish,,0\n")),
        "json": str(write_text_atomic(out_dir / "latest.json", to_json({"as_of": None, "run": now, "trade": False, "blocking": [reason], "orders": []}))),
    }


def run_private_account(
    fineco_plan: str = "standard",
    style: str = "picks",
    top: int = 10,
    markets: Sequence[str] = ("us", "eurozone"),
    us_universe: str = "us_large",
    us_share: float = 0.70,
    capital: Optional[float] = None,
    holdings_path: Optional[str] = None,
    holding_days: float = 126.0,
    risk_aversion: Optional[float] = None,
    max_stock_weight: Optional[float] = None,
    max_sector_weight: Optional[float] = None,
    max_stocks: Optional[int] = None,
    max_etf_share: float = 0.30,
    stock_share: Optional[float] = None,
    cash_buffer: float = 0.01,
    hurdle: Optional[Union[str, float]] = None,
    fund_menu: str = "all",
    free_etfs: Sequence[str] = (),
    multicurrency: bool = False,
    my_ideas: Sequence[str] = (),
    ticket: Optional[float] = None,
    shares_checked: Sequence[str] = (),
    start: str = "2021-01-01",
    as_of: Optional[str] = None,
    report_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    refresh: bool = False,
    simulate: bool = False,
    paper: bool = False,
    signal_trials: bool = True,
    yf_module: Any = None,
    seed: int = 7,
    ic_prior: str = "sceptical",
    verbose: bool = True,
    **research_options: Any,
) -> Dict[str, Any]:
    """
    Top picks and daily orders for one private account in euro: US and euro-area shares and ETFs in one ranking.

    Runs Stages 1 to 4 for each market, puts them together with the funds and the exchange rate
    (:mod:`factorlab.portfolio.account`) and ranks every share and every fund on a part of a market by its expected
    return after the broker's fees and the taxes. With ``style="picks"`` the account holds up to ``top`` of the best in
    places of about the same size, long only, in whole shares; index funds are the yardstick. ``style="core"`` is an
    account of index funds in which single shares have to earn their place. :func:`account_rules` has the limits.

    Writes ``latest.html``, ``account_<date>.html``, ``orders_<date>.md``, ``latest_picks.csv`` (the list),
    ``latest_orders.csv``, ``latest_ideas.csv`` (the whole ranking), ``latest_positions.csv`` and ``latest.json`` into
    ``report_dir``. ``result["exit_code"]`` is 0 when the orders can be placed and 3 when a check says not to
    (``result["blocking"]``) or when data were missing. A run that does not finish replaces the pages of the last one
    by a page that says so.

    ``multicurrency=True`` is for an account that keeps dollars: a sale of a US share pays for the next one, and the
    ``CASH.USD`` row of the holdings file is used before euros are changed.

    ``hurdle`` is how many times an order has to earn its costs before it is placed. At 1 an account that is looked at
    every day trades at the first small gain and again when the forecasts have moved on, and the fees eat what the
    forecasts add. ``"auto"`` works out each day what the exchange of a pick has to bring, from its costs and the
    forecasts; with about 10,000 euro it leaves a little more, with 25,000 the same. ``docs/private_account.md`` has the
    measurements behind both.

    The account is what ``holdings_path`` says. Without a file it is a new one that starts with ``capital`` in cash.

    ``simulate=True`` also runs the same rules over the past; the result is kept in ``account_simulation.json`` and
    shown on later days too. ``paper=True`` keeps a hypothetical account in ``paper_account.json``; it starts with
    ``capital``, or with what the account is worth on its first day.

    ``signal_trials=True`` follows two signals on paper in ``signal_trials.json`` (:mod:`factorlab.research.signal_trial`). They
    change no forecast, pick or order. It needs live data and a US universe with the members of each past day.
    """
    fees = fineco_fees(fineco_plan, free_etfs)
    if multicurrency:
        fees = fees.with_multicurrency()
    if not markets or any(m not in ("us", "eurozone") for m in markets):
        raise ValueError("markets must name 'us', 'eurozone' or both.")
    if not 0.0 <= float(us_share) <= 1.0:
        raise ValueError(f"us_share must be in [0, 1], got {us_share!r}.")
    rules = account_rules(style, top, risk_aversion, max_stock_weight, max_sector_weight, max_stocks, stock_share, cash_buffer, hurdle, max_etf_share)
    holdings = read_holdings(holdings_path) if holdings_path else Holdings(pd.Series(dtype=float), pd.Series(dtype=float))
    if holdings.empty and not holdings.cash and capital is None:
        raise ValueError("Say what the account holds: --holdings with a file (its CASH row is the money not invested), or --capital for a new account.")
    out_dir = Path(report_dir or ACCOUNT_REPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    simulated = yf_module is not None
    settings = {
        "fees": fees.key, "holding_days": float(holding_days), "us_share": float(us_share), "markets": list(markets), "fund_menu": fund_menu,
        "us_universe": us_universe, "multicurrency": bool(multicurrency), **rules,
    }
    ledger: Optional[PaperAccount] = None
    if paper:                                                     # refused here, not after minutes of work, when the rules have changed
        ledger = PaperAccount.load(out_dir / PAPER_ACCOUNT_NAME, capital, {**settings, "simulated": simulated})
    try:
        return _private_account_day(
            fees, rules, settings, holdings, ledger, out_dir, markets=markets, us_universe=us_universe, us_share=us_share, capital=capital,
            holding_days=holding_days, fund_menu=fund_menu, my_ideas=my_ideas, ticket=ticket, shares_checked=shares_checked, start=start, as_of=as_of,
            cache_dir=cache_dir, refresh=refresh, simulate=simulate, signal_trials=signal_trials, yf_module=yf_module, seed=seed,
            ic_prior=ic_prior, verbose=verbose, research_options=research_options,
        )
    except Exception as exc:                                      # yesterday's orders must not look like today's
        paths = _failed_account_run(out_dir, exc, simulated)
        if not isinstance(exc, (RuntimeError, ValueError, KeyError, OSError)):
            raise
        traceback.print_exc()
        reason = _without_keys(f"{type(exc).__name__}: {exc}")
        print(f"\n[account] DO NOT TRADE: the run did not finish. {reason}", flush=True)
        return {"blocking": [reason], "paths": paths, "settings": settings, "exit_code": 3}


def _private_account_day(
    fees: BrokerFees,
    rules: Dict[str, Any],
    settings: Dict[str, Any],
    holdings: Holdings,
    ledger: Optional[PaperAccount],
    out_dir: Path,
    *,
    markets: Sequence[str],
    us_universe: str,
    us_share: float,
    capital: Optional[float],
    holding_days: float,
    fund_menu: str,
    my_ideas: Sequence[str],
    ticket: Optional[float],
    shares_checked: Sequence[str],
    start: str,
    as_of: Optional[str],
    cache_dir: Optional[str],
    refresh: bool,
    simulate: bool,
    signal_trials: bool,
    yf_module: Any,
    seed: int,
    ic_prior: str,
    verbose: bool,
    research_options: Mapping[str, Any],
) -> Dict[str, Any]:
    """The work of :func:`run_private_account` once its settings have been checked."""
    simulated = yf_module is not None
    picks = rules["style"] == "picks"
    mix = {"us": float(us_share), "eurozone": 1.0 - float(us_share)}
    mix = {m: mix[m] if len(markets) > 1 else 1.0 for m in markets}
    data_by_market: List[MarketData] = []
    records: List[Dict[str, Any]] = []
    release_by_market: Dict[str, Optional[Dict[str, Any]]] = {}
    taxes = PurchaseTaxes()
    problems: List[str] = []
    cash_rate = 0.02
    trial_data: Union[TrialData, str, None] = None
    for key in markets:
        if verbose:
            print(f"[account] researching {key} ...", flush=True)
        day_of = as_of
        if as_of is None and not simulated:
            day_of = last_completed_session(key).strftime("%Y-%m-%d")       # never the unfinished bar of today
        source = yf_module[key] if isinstance(yf_module, Mapping) else yf_module
        research = research_market(
            market="us" if key == "us" else "eurozone",
            universe_mode=us_universe if key == "us" else "default",
            start=start,
            as_of=day_of,
            yf_module=source,
            cache_dir=cache_dir,
            refresh=refresh,
            ic_prior=ic_prior,
            evidence=False,
            **research_options,
        )
        market_data, record = account_market_data(research, holding_days, ic_prior, index_members_on_dates(simulated) if key == "us" else None)
        data_by_market.append(market_data)
        records.append(record)
        release_by_market[key] = research["risk"].get("release_risk")
        if research["ingested"]["notes"].get("release_risk_error"):
            problems.append(
                f"{'US' if key == 'us' else 'Euro area'}: the calendar of results could not be fitted "
                f"({research['ingested']['notes']['release_risk_error']}). No pick or order depends on it."
            )
        mkt = research["ingested"]["market"]
        # The account names the shares without a price itself
        gaps = [gap for gap in describe_data_gaps(research["ingested"]["notes"]) if not gap.startswith("No price today")]
        problems += [f"{'US' if key == 'us' else 'Euro area'}: {gap}" for gap in gaps]
        if not mkt.edgar:
            taxes = PurchaseTaxes.of_market(mkt)
            rates = pd.Series(research["ingested"]["rf_annual"]).dropna()
            cash_rate = float(rates.iloc[-1]) if len(rates) else cash_rate
        elif signal_trials and as_of is None:
            try:
                trial_data = signal_trial_data(research, market_data.index_members, us_universe, simulated)
            except Exception as exc:  # the picks and the orders do not depend on it
                trial_data = f"the data could not be prepared ({type(exc).__name__}: {exc})"
        del research
        gc.collect()
    # One yardstick for one ranking; a list of picks needs an order even when no skill has been shown
    skill = pool_account_skill(records, ic_prior, ACCOUNT_LEAST_SKILL if picks else 0.0)

    latest = max(pd.Timestamp(m.close.dropna(how="all").index[-1]) for m in data_by_market)
    if simulated:
        fund_close, fund_ret, fx = simulated_account_prices(data_by_market, seed=seed)
        missing: List[str] = []
        prices_source: Any = None
    else:
        import yfinance as prices_source

        fund_close, fund_ret, fx, missing = fetch_account_prices(prices_source, start, latest)
    if missing:
        problems.append(f"No prices came back for {', '.join(missing)}: these funds are left out today.")
    data = AccountData(data_by_market, fund_close, fund_ret, fx, mix, taxes=taxes)

    researched = {t for m in data_by_market for t in (*m.close.columns, *m.expected)}
    outside = [t for t in holdings.shares.index if t not in fund_close.columns and t not in researched]
    other_prices = pd.Series(dtype=float)
    if outside and prices_source is not None:
        px, _ = fetch_closes(prices_source, outside, latest - pd.Timedelta(days=12), latest + pd.Timedelta(days=1), attempts=2)
        if len(px):
            rate = float(fx["USD"].dropna().iloc[-1]) if "USD" in fx.columns else np.nan
            ending = {str(t): str(t).rpartition(".")[2] if "." in str(t) else "" for t in px.columns}
            # London quotes in pence, Zurich in francs: without their exchange rates the value in euro is not known
            per_euro = pd.Series({t: 1.0 if e in EURO_LISTINGS else (rate if e == "" else np.nan) for t, e in ending.items()})
            other_prices = px.ffill().iloc[-1] / per_euro.reindex(px.columns)

    state_path = out_dir / ACCOUNT_STATE_NAME
    last_run = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    # Neither a trial with simulated prices nor a page for a day in the past may replace what the last real run saw
    keep_state = last_run is not None and (bool(last_run.get("simulated")) != simulated or pd.Timestamp(last_run["as_of"]) > latest)
    if keep_state:
        last_run = None
    day = plan_day(
        data,
        fees,
        holdings,
        capital=capital,
        now=None if as_of is None else pd.Timestamp(as_of) + pd.Timedelta(hours=23, minutes=59),
        holding_days=holding_days,
        funds=fund_menu,
        simulated=simulated,
        ticket=ticket,
        last_run=last_run,
        other_prices=other_prices,
        shares_checked=shares_checked,
        alternative_fees=None if fees.multicurrency or fees.key == "trading" else {"With the Multicurrency service": fees.with_multicurrency()},
        **rules,
    )
    serious = [p for p in problems if COPY_IN_USE in p or p.startswith("No prices came back")]
    day.warnings[:0] = serious
    day.notes += [p for p in problems if p not in serious]
    past_page = as_of is not None and not simulated and pd.Timestamp(as_of) < last_completed_session("eurozone")
    if past_page:
        day.blocking.append(f"this page is for {pd.Timestamp(as_of).date()}, a day in the past.")
    if ledger is not None and ledger.last is not None and holdings.empty and not holdings.cash:
        day.warnings.insert(0, "The orders on this page are for a new account with the capital given. What the paper account holds is in its own section below.")
    # Results ahead of the shares held after the orders: the date, and how far the share moves on such a day
    release_tables = [r["table"] for r in release_by_market.values() if r is not None]
    release_all = {"table": pd.concat(release_tables)} if release_tables else None
    if release_all is not None:   # a ticker belongs to one market; should two tables ever name it, the first one counts
        release_all["table"] = release_all["table"][~release_all["table"].index.duplicated()]
    if prices_source is not None:
        positions = day.plan.positions
        single = [t for t in positions.index if not bool(positions.at[t, "is_fund"])]
        soon, later = release_lines(
            upcoming_reports(prices_source, single[:40], latest, within_days=RELEASE_LOOK_AHEAD_DAYS),
            release_all,
            latest,
            {str(t): float(positions.at[t, "weight"]) for t in single},
            float(day.plan.summary.get("account_value", 0.0) or 0.0),
            str(day.plan.summary.get("currency", "EUR")),
        )
        day.warnings.extend(soon)
        if later:
            day.notes.append(later)
    for key, found in release_by_market.items():
        sentence = release_check_sentence(found, f" ({'US' if key == 'us' else 'euro area'} shares)")
        if sentence:
            day.notes.append(sentence)

    # What rates, oil and the dollar did to the holdings after the orders: it describes them, nothing is decided on it
    macro: Optional[Dict[str, Any]] = None
    try:
        calendar = data.calendar()
        calendar = calendar[calendar <= latest][-300:]
        series: Optional[pd.DataFrame] = None
        try:
            series = account_macro_shocks(calendar, simulated, seed)
        except Exception as exc:  # the currencies of the account need no download
            day.notes.append(f"Yields and the oil price could not be read today ({type(exc).__name__}: {exc}); the holdings are read against the currencies only.")
        after = day.plan.positions["weight"][day.plan.positions["shares"] > 0]
        if len(after):
            macro = macro_block(account_macro_reading(data, after, series, latest), data.currency)
    except Exception as exc:
        day.notes.append(f"What rates, oil and the dollar did to the holdings could not be worked out ({type(exc).__name__}: {exc}). The picks and the orders do not depend on it.")

    # What the same list earned in the past: a few seconds, on every run
    past: Optional[Dict[str, Any]] = None
    if picks:
        same = dict(
            top=int(rules["max_stocks"]), ticket=float(day.plan.summary["capital"]) / int(rules["max_stocks"]),
            max_sector_weight=rules["max_sector_weight"], max_market_weight=rules["max_market_weight"], holding_days=holding_days,
        )
        try:
            past = picks_record(data, fees, **same)
            us = [m for m in data_by_market if m.key == "us" and not m.fixed_members]
            if us and len(data_by_market) > 1:          # the only market whose members of each past day are known
                past["us"] = picks_record(AccountData(us, fund_close, fund_ret, fx, {"us": 1.0}, taxes=taxes), fees, **same)["summary"]
        except Exception as exc:  # the orders of today do not depend on it
            day.warnings.append(f"The record of the list in the past could not be computed ({type(exc).__name__}: {exc}).")

    # The same rules in the past, on demand, and the last such run on every other day
    sim_path = out_dir / (ACCOUNT_SIMULATION_NAME.replace(".json", "_offline.json") if simulated else ACCOUNT_SIMULATION_NAME)
    simulation: Optional[Dict[str, Any]] = None
    if simulate:
        try:
            simulation = json.loads(to_json(simulate_private_account(data, fees, float(day.plan.summary["account_value"]), settings, verbose=verbose)))
            write_text_atomic(sim_path, to_json(simulation))
        except Exception as exc:  # the orders of today do not depend on it
            day.warnings.append(f"The same rules in the past could not be computed ({type(exc).__name__}: {exc}).")
    if simulation is None and sim_path.exists():
        stored = json.loads(sim_path.read_text(encoding="utf-8"))
        if stored.get("settings") == json.loads(to_json(settings)):
            simulation = stored

    # The real account since the last run: what the holdings file of today says about the days between
    diary: Optional[AccountDiary] = None
    diary_path = out_dir / (ACCOUNT_DIARY_NAME.replace(".json", "_offline.json") if simulated else ACCOUNT_DIARY_NAME)
    if not (holdings.empty and not holdings.cash) and not past_page:
        try:
            diary = AccountDiary.load(diary_path)
            # the last day of which the file can hold an order; the funds of every account trade in Milan
            opened = None if simulated else max(last_started_session(k) for k in {"eurozone", *(m.key for m in data.markets)})
            if diary.advance(data, fees, holdings, latest, shares_checked, opened):
                write_text_atomic(diary_path, to_json(diary.to_dict()))
        except Exception as exc:  # the orders of today do not depend on it
            day.warnings.append(f"What the account has earned could not be worked out ({type(exc).__name__}: {exc}).")
            diary = None

    figures: List[Tuple[Any, str]] = []
    sim_block: Optional[Dict[str, Any]] = None
    if past is not None and len(past["daily"]):
        figures.append((_record_figure(past["daily"].cumsum() * 100.0), "The lists of every month, each held for the holding period, against the indices of their markets (sum of the daily differences)."))
    if simulation:
        sim_block = {"text": simulation["text"], "table": pd.DataFrame(simulation["table"]).set_index("ticker").rename_axis("")}
        curve = pd.DataFrame(simulation["curve"]).drop(columns="ticker")
        curve.index = pd.to_datetime(curve.pop("date"))
        figures.append((_account_figure(curve, "The same rules in the past"), "The account against the same money in the core funds only, after all fees and taxes."))

    paper_block: Optional[Dict[str, Any]] = None
    if ledger is not None:
        paper_path = out_dir / PAPER_ACCOUNT_NAME
        if ledger.last is None and capital is None:
            ledger = PaperAccount(float(day.plan.summary["account_value"]), ledger.settings)
        try:
            ledger.advance(data, fees, latest, holding_days, fund_menu, **rules)
        except Exception as exc:  # today's orders do not depend on it: say so and leave the stored account as it was
            day.warnings.append(f"The paper account could not be moved to today ({type(exc).__name__}: {exc}); it stays as it was.")
            ledger = PaperAccount.load(paper_path, None, ledger.settings)
        else:
            write_text_atomic(paper_path, to_json(ledger.to_dict()))
        card = ledger.scorecard()
        text = "It starts with the next run."
        if card["days"] or ledger.history:
            text = (
                f"Started on {card['start']} with {ledger.capital:,.0f} euro: on {ledger.last} {card['value']:,.2f}, against {card['reference']:,.2f} in "
                f"the core funds only, after {card['orders']} orders that cost {card['costs']:,.2f}. Cash {ledger.account.cash:,.2f} euro."
            )
        if np.isfinite(card.get("t_stat", np.nan)):
            text += f" The difference is {card['difference'] * 100:+.2f}% (t statistic {card['t_stat']:+.1f}; it takes years to tell skill from luck)."
        paper_block = {"text": text, "table": ledger.holdings_table()}

    sources: List[Dict[str, Any]] = []
    try:
        sources = account_sources(data, past, ledger, diary, simulation)
    except Exception as exc:  # nor do they depend on this
        day.warnings.append(f"The results could not be divided into their sources ({type(exc).__name__}: {exc}).")

    as_of_by_market = {m.key: str(pd.Timestamp(m.close.dropna(how="all").index[-1]).date()) for m in data_by_market}
    evidence = skill.set_index("Market")
    held = list(day.plan.positions.index[day.plan.positions["shares"] > 0])
    detail = pd.concat([m.detail(latest) for m in data_by_market if m.detail is not None]) if picks else None
    why = reasons(detail[~detail.index.duplicated()], list(dict.fromkeys([*day.listed, *held]))) if detail is not None else None
    views = (
        pd.concat({MARKET_NAMES.get(m.key, m.key): r["sectors"](latest) for m, r in zip(data_by_market, records)}, names=["Market"]).reset_index().set_index("sector")
        if picks else None
    )
    title = ("Top picks and account orders" if picks else "Daily account report") + (" (SIMULATED DATA)" if simulated else "")

    def page_with(parts: Sequence[Mapping[str, Any]], trials: Optional[Mapping[str, Any]] = None) -> str:
        return account_html(
            day.plan, day.inputs, day.sheet, day.ideas, fees, as_of_by_market, mix, day.status, evidence=evidence, alternatives=day.alternatives,
            simulation=sim_block, unresearched=day.unresearched, my_ideas=[t.upper() for t in my_ideas], paper=paper_block, figures=figures,
            title=title, listed=day.listed, why=why, record=past, views=views, cash_rate=cash_rate, own=day.own, trials=trials,
            sources=parts, macro=macro,
        )

    try:
        html = page_with(sources)
    except Exception as exc:  # the orders are worth more than the section on the past
        if not sources:
            raise
        day.warnings.append(f"The section on the sources of the results could not be written ({type(exc).__name__}: {exc}).")
        html, sources = page_with(()), []
    orders_md = orders_markdown(day.sheet, day.plan, fees, as_of_by_market, day.blocking, day.warnings, day.inputs.spot)
    stamp = day.date.strftime("%Y-%m-%d")
    listed = day.ideas.loc[day.listed].assign(place=[int(day.ideas.index.get_loc(t)) + 1 for t in day.listed], why=[(why if why is not None else {}).get(t, "") for t in day.listed])
    paths = {
        "html": write_text_atomic(out_dir / "latest.html", html),
        "html_dated": write_text_atomic(out_dir / f"account_{stamp}.html", html),
        "orders_md": write_text_atomic(out_dir / f"orders_{stamp}.md", orders_md),
        "orders_csv": write_text_atomic(out_dir / "latest_orders.csv", day.sheet.round(6).to_csv()),
        "picks_csv": write_text_atomic(out_dir / "latest_picks.csv", listed.round(6).to_csv()),
        "ideas_csv": write_text_atomic(out_dir / "latest_ideas.csv", day.ideas.round(6).to_csv()),
        "positions_csv": write_text_atomic(out_dir / "latest_positions.csv", day.plan.positions.round(6).to_csv()),
        "json": write_text_atomic(
            out_dir / "latest.json",
            to_json(
                {
                    "as_of": stamp, "prices_of": as_of_by_market, "trade": not day.blocking, "blocking": day.blocking, "warnings": day.warnings,
                    "settings": settings, "summary": day.plan.summary, "orders": day.sheet, "picks": listed,
                    "record": past["summary"] if past is not None else None, "fund_basis": day.inputs.info["fund_basis"],
                    "release_risk": {k: ({x: y for x, y in r.items() if x != "table"} if r is not None else None) for k, r in release_by_market.items()},
                    "sources": [{"name": x["name"], "summary": x["summary"]} for x in sources],
                    "macro": macro["reading"] if macro else None,
                }
            ),
        ),
    }
    if not keep_state:
        write_text_atomic(state_path, to_json({**run_state(day, data, holdings, last_run), "simulated": simulated}))

    # Signals followed on paper, after everything else is written: no pick and no order depends on them
    trial_block: Optional[Dict[str, Any]] = None
    if trial_data is not None:
        if verbose:
            print("[account] following the signals on trial (a new list reads five quarters of fund holdings: some minutes the first time) ...", flush=True)
        try:
            trial_block = follow_signal_trials(out_dir / SIGNAL_TRIAL_NAME, trial_data, day.listed, next(m.names for m in data_by_market if m.key == "us"))
        except Exception as exc:
            day.notes.append(f"The signals on trial could not be followed today ({type(exc).__name__}: {exc}). The picks and the orders do not depend on them.")
        try:
            html = page_with(sources, trial_block)
            for key in ("html", "html_dated"):
                write_text_atomic(paths[key], html)
        except Exception as exc:  # the page written before is complete but for this section
            print(f"[account] the signals on trial could not be added to the page ({type(exc).__name__}: {exc}).", flush=True)
    if verbose:
        s = day.plan.summary
        print("=" * 100)
        print(f"PRIVATE ACCOUNT, {fees.name}, prices of " + ", ".join(f"{k} {v}" for k, v in as_of_by_market.items()))
        print("=" * 100)
        for kind, text in day.status:
            print(f"  [{kind}] {text}")
        if picks:
            print("\n  Top picks, best first (percent over the holding period, against the index fund of their market):")
            show = listed[["place", "name", "kind", "market", "forecast", "cost", "dividend_tax", "net", "weight"]].copy()
            for c in ("forecast", "cost", "dividend_tax", "net", "weight"):
                show[c] = show[c] * 100.0
            print(show.round(2).to_string())
            print()
        print(
            f"  Account {s['account_value']:,.2f} EUR | funds {s['fund_share']:.0%}, shares {s['stock_share']:.0%} | cost of the orders "
            f"{s['costs']:,.2f} EUR | " + (f"tax on gains {s['gains_tax']:,.2f} EUR | " if s["gains_tax"] > 0 else "")
            + f"tracking error {s['te_after']:.1%} | volatility {s['vol_after']:.1%}"
        )
        if day.sheet.empty:
            print("  No orders today.")
        else:
            print(day.sheet[["name", "side", "shares", "limit", "currency", "value", "total", "cost_pct"]].round(2).to_string())
        print(f"  Report: {paths['html']}")
        print("=" * 100)
    return {
        "day": day, "data": data, "fees": fees, "evidence": evidence, "record": past, "simulation": simulation, "paper": ledger, "settings": settings,
        "diary": diary, "sources": sources, "trials": trial_block, "macro": macro,
        "blocking": day.blocking, "paths": {k: str(v) for k, v in paths.items()}, "exit_code": 3 if day.blocking else 0,
    }


def simulate_private_account(
    data: AccountData,
    fees: BrokerFees,
    capital: float,
    settings: Mapping[str, Any],
    first: Any = None,
    step: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    The account over the past beside one that only holds the core funds, as plain data for the report.

    Starts on the first day with a full year of returns behind every estimate: earlier the risk of the funds is not
    known. Until a signal has shown skill the account holds funds only, as it would have.
    """
    calendar = data.calendar()
    begin = pd.Timestamp(first) if first is not None else calendar[min(504, len(calendar) // 2)]
    rules = {k: v for k, v in settings.items() if k not in ("fees", "holding_days", "us_share", "markets", "fund_menu", "us_universe", "multicurrency")}
    if verbose:
        print(f"[account] simulating the account since {begin.date()} ...", flush=True)
    account = simulate_account(
        data, fees, capital, begin, step=step, holding_days=settings["holding_days"], funds=settings["fund_menu"], **rules
    )
    reference = simulate_account(
        data, fees, capital, begin, step=step, holding_days=settings["holding_days"], stocks=False, funds="core", **index_rules(rules),
    )
    gap = compare_accounts(account, reference)
    a, r = account.summary(), reference.summary()
    rows = {
        "Return a year": (f"{a['return_ann'] * 100:.1f}%", f"{r['return_ann'] * 100:.1f}%"),
        "Volatility": (f"{a['vol_ann'] * 100:.1f}%", f"{r['vol_ann'] * 100:.1f}%"),
        "Largest loss from a peak": (f"{a['max_drawdown'] * 100:.1f}%", f"{r['max_drawdown'] * 100:.1f}%"),
        "In single shares, average": (f"{a['stock_share'] * 100:.0f}%", f"{r['stock_share'] * 100:.0f}%"),
        "Orders a year": (f"{a['orders_per_year']:.0f}", f"{r['orders_per_year']:.0f}"),
        "Costs of trading a year": (f"{a['trading_cost_ann'] * 100:.2f}%", f"{r['trading_cost_ann'] * 100:.2f}%"),
    }
    try:
        parts = attribute_account(pair_days(account.days, reference.days), data)
        sources = {"summary": parts.summary(), "text": parts.describe("The same rules in the past", "the core funds only")}
    except Exception as exc:  # the simulation itself does not depend on it
        sources = {"summary": {"days": 0}, "text": f"The same rules in the past could not be divided ({type(exc).__name__}: {exc})."}
    curve = pd.DataFrame({"account": account.history["value"], "reference": reference.history["value"]})
    curve = (curve / curve.iloc[0] * 100.0).iloc[::5]
    curve.insert(0, "date", [d.strftime("%Y-%m-%d") for d in curve.index])
    end = account.history.index[-1]
    text = (
        f"From {begin.date()} to {end.date()}, {capital:,.0f} euro at the start, one review of the orders every {step} trading days, all fees and "
        "taxes paid. "
    )
    if float(gap["tracking_error"]) < 5e-4 or not np.isfinite(float(gap["t_stat"])):
        text += (
            "The account earned the same as the core funds alone, because it held nothing else: in these years no forecast was strong enough to "
            "pay for the orders of a single share."
        )
    else:
        text += (
            f"The account earned {gap['active_return_ann'] * 100:+.1f}% a year against the core funds alone (tracking error "
            f"{gap['tracking_error'] * 100:.1f}%, t statistic {gap['t_stat']:+.1f}). A t statistic below 2 in absolute value cannot tell skill from luck."
        )
        known = fixed_lists_text([m.key for m in data.markets if m.fixed_members])
        text += f" {known}, so the true figure is lower." if known else ""
    return {
        "settings": dict(settings), "computed_for": end, "text": text, "comparison": gap, "account": a, "reference": r,
        "table": pd.DataFrame(rows, index=["Account", "Core funds only"]).T, "curve": curve.reset_index(drop=True),
        "sources": sources,
    }


def _hurdle_arg(text: str) -> Union[str, float]:
    """``auto`` or a number of at least 1."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not (np.isfinite(value) and value >= 1.0):
        raise argparse.ArgumentTypeError(f"'auto' or a number of at least 1, got {text!r}")
    return value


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
        choices=UNIVERSE_MODES,
        default="default",
        help=(
            "Universe construction mode on US runs: 'sp500_pit' uses point-in-time S&P 500 membership, 'us_large' the "
            "S&P 500 and the Nasdaq-100 together (about 520 stocks today, more than 600 since 2021)."
        ),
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
    p.add_argument("--capital", type=float, default=None, help="Portfolio capital in the market's currency ($ or €; default 100000). With --account: the euros of a new account, not needed with --holdings.")
    p.add_argument(
        "--holdings",
        default=None,
        help=(
            "Optional path to current holdings CSV (ticker,shares or ticker,weight) or JSON. Add a 'CASH,1234.56' row "
            "with your broker cash balance and the account value (positions + cash) replaces --capital. "
            "See examples/my_holdings_template.csv."
        ),
    )
    p.add_argument(
        "--tax-lots",
        default=None,
        help=(
            "Optional path to taxable-account tax lots CSV (ticker,shares,cost_basis,acquired_date[,lot_id]) for "
            "Moehle-Kochenderfer-Boyd-Ang (2021) two-pass convex tax-loss harvesting and 30-day wash-sale optimization. "
            "US rules and rates (37%% on lots held up to a year, 20%% on older ones), in every market; give the whole "
            "account value with --capital, what the lots do not cover counts as cash. Not with --account or --paper."
        ),
    )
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
    p.add_argument(
        "--market-vol",
        choices=("default", "garch", "gjr", "none"),
        default="default",
        help=(
            "Market-factor volatility forecast in FactorRiskModel ('garch' / 'gjr' use expanding out-of-sample "
            "GARCH(1,1) / GJR-GARCH scaling per Barra Risk Model Handbook; 'default' uses FactorRiskModel default)."
        ),
    )
    p.add_argument("--backtest", action="store_true", help="Run causal walk-forward historical BacktestEngine validation (GP vs Conic MVO + PSR/DSR/MinTRL).")
    p.add_argument("--cpcv", action="store_true", help="Also run Combinatorial Purged Cross-Validation (CPCV) on the nonlinear RFF sleeve.")
    p.add_argument("--offline", action="store_true", help="Run offline on SyntheticYahoo(..., rich_statements=True).")
    p.add_argument("--seed", type=int, default=7, help="Random seed for --offline SyntheticYahoo simulation.")
    p.add_argument("--quiet", action="store_true", help="Suppress console summary printout.")
    g_data = p.add_argument_group("free & API-key data sources (US listings: Tiingo / Massive / Finnhub / OpenAP; global: JKP)")
    g_data.add_argument(
        "--price-source",
        choices=PRICE_SOURCE_CHOICES,
        default="auto",
        help=(
            "Equity price source. 'auto' (default): Yahoo Finance, and on live US runs with TIINGO_API_KEY or "
            "MASSIVE_API_KEY set, tickers Yahoo lacks or covers thinly (e.g. delisted --universe sp500_pit names) are "
            "filled from Tiingo then Massive. 'yahoo': Yahoo only. 'delisting_aware': like auto but warns when no key is set."
        ),
    )
    g_data.add_argument(
        "--max-tiingo-requests",
        type=int,
        default=40,
        help="Cap on new Tiingo downloads per run (free plan: ~50/hour, 1000/day, 500 symbols/month; cached tickers are free).",
    )
    g_data.add_argument(
        "--max-massive-requests",
        type=int,
        default=10,
        help="Cap on tickers fetched from Massive per run (free plan: 5 calls/minute, ~2 years of history).",
    )
    g_data.add_argument(
        "--finnhub",
        choices=FINNHUB_MODE_CHOICES,
        default="auto",
        help=(
            "Finnhub PIT consensus EPS surprises, analyst recommendations & Form 4 insider MSPR (US only; free key "
            "FINNHUB_API_KEY at https://finnhub.io/register, 60 calls/min). 'auto' enables when FINNHUB_API_KEY is set."
        ),
    )
    g_data.add_argument(
        "--max-finnhub-requests",
        type=int,
        default=165,
        help="Cap on live Finnhub API requests per run (free plan: 60 calls/minute, three calls a stock). The stocks that have waited longest are asked first; the others keep what the local archive holds.",
    )
    g_data.add_argument(
        "--no-price-check",
        action="store_true",
        help="Skip the cross-source check of the largest orders' last close against Massive/Tiingo/Finnhub (US only).",
    )
    g_data.add_argument(
        "--jkp-prior",
        action="store_true",
        help=(
            "Tilt cross-sectional theme composites by causal point-in-time Jensen-Kelly-Pedersen (2023) global "
            "factor theme priors (free download, no API key, CC BY-NC 4.0 non-commercial license)."
        ),
    )
    g_data.add_argument(
        "--openap-prior",
        action="store_true",
        help=(
            "Tilt US cross-sectional theme composites by causal point-in-time Chen-Zimmermann (2022/2026) Open Source "
            "Asset Pricing 212-predictor theme priors from Hugging Face (free download, no API key)."
        ),
    )
    g_ord = p.add_argument_group("order generation")
    g_ord.add_argument(
        "--max-names",
        type=int,
        default=None,
        help="Hold at most N names: keep the N largest target positions and rescale (handy for small accounts).",
    )
    g_ord.add_argument(
        "--no-trade-band",
        type=float,
        default=0.0,
        help=(
            "No-trade band as a fraction of NAV (e.g. 0.005 = 0.5%%): skip trades with |dw| below it or whose expected "
            "21d alpha gain does not cover the round-trip cost; in-band holdings are kept. Default 0 (off)."
        ),
    )
    g_ord.add_argument("--fractional", action="store_true", help="Allow fractional share quantities (4 decimals) if your broker supports them.")
    g_ord.add_argument(
        "--min-order",
        type=float,
        default=None,
        help=(
            "Minimum order value in account currency (default: max(10, min(150, 0.5%% of NAV), 0.15%% of NAV), and "
            "at least 100 times the minimum commission)."
        ),
    )
    g_ord.add_argument(
        "--commission-bps",
        type=float,
        default=None,
        help=(
            "Broker commission in basis points of the trade value (default: 2 for US, 5 for Eurozone listings; "
            "an Italian bank account is typically near 19)."
        ),
    )
    g_ord.add_argument(
        "--min-commission",
        type=float,
        default=None,
        help="Broker's minimum commission per order in account currency (default: 1.00 US, 3.00 Eurozone; 0 = none).",
    )
    g_ord.add_argument(
        "--paper",
        action="store_true",
        help=(
            "Carry a hypothetical portfolio from run to run in <report-dir>/paper_portfolio.json: the previous run's "
            "orders are filled at the next close, the account is marked to market against the index fund, and "
            "today's orders start from its positions (--capital only funds a new ledger; not with --holdings). "
            "With --account fineco: a second, hypothetical account in <report-dir>/paper_account.json that places the orders of "
            "every run, beside the real one of --holdings or on its own."
        ),
    )
    g_ord.add_argument(
        "--no-signal-trials",
        action="store_true",
        help=(
            "With --account fineco: do not follow the two signals on trial in <report-dir>/signal_trials.json. They change no pick and no "
            "order; the first run downloads about 500 MB of fund holdings from the SEC, each later quarter about 110 MB."
        ),
    )
    g_cal = p.add_argument_group("forecast calibration")
    g_cal.add_argument(
        "--ic-prior",
        choices=IC_PRIOR_CHOICES,
        default="sceptical",
        help=(
            "Belief the measured out-of-sample IC is shrunk toward. 'sceptical' (default): zero skill until the "
            "signal's own record shows it, so forecasts are zero when the record is flat or negative. 'literature': "
            "the IC of published signals (0.02 to 0.035) with a floor of 0.005, for demonstrations."
        ),
    )
    g_cal.add_argument(
        "--long-only-guard",
        choices=LONG_ONLY_GUARD_CHOICES,
        default="evidence",
        help=(
            "Which stocks --portfolio-mode long_only bars from new purchases. 'evidence' (default): a forecast below "
            "zero by more than one standard error, so the bar follows the signal's own record and lifts when that "
            "record is weak. 'sign': every stock with a negative forecast, whatever its size (the rule before). "
            "'off': none; the optimizer alone trades forecast against active risk."
        ),
    )
    g_acc = p.add_argument_group(
        "private account (--account fineco)",
        "One ranking and one euro account over US and euro-area shares and ETFs at FinecoBank: long only, whole shares, "
        "every commission, currency spread and tax counted. Uses --start, --as-of, --capital, --holdings, --report-dir, "
        "--cache-dir, --fundamentals, --ic-prior and --paper; the portfolio options above do not apply.",
    )
    g_acc.add_argument("--account", choices=("fineco",), default=None, help="Plan the orders of one private account in euro instead of one market's portfolio.")
    g_acc.add_argument(
        "--fineco-plan",
        choices=tuple(FINECO_PLANS),
        default=None,
        help=f"Fineco's price list: 'standard', 'band2' to 'band4' (many orders a month), 'under30' or 'trading' (default: {FINECO_PLAN_ENV} or 'standard').",
    )
    g_acc.add_argument("--account-markets", default="us,eurozone", help="Markets of the account, comma separated (default: us,eurozone).")
    g_acc.add_argument(
        "--us-universe",
        choices=("us_large", "sp500_pit", "us_50", "default"),
        default="us_large",
        help="US shares researched: 'us_large' the S&P 500 and the Nasdaq-100 (default, slow the first time), 'us_50' fifty large ones (fast).",
    )
    g_acc.add_argument(
        "--style",
        choices=("picks", "core"),
        default="picks",
        help="'picks' (default): the account holds the shares and ETFs with the highest expected return after costs. 'core': index funds, and single shares only where they pay for themselves.",
    )
    g_acc.add_argument("--top", type=int, default=10, help="Number of top picks, each about the same part of the account (default 10; 8 is better below 10,000 euro).")
    g_acc.add_argument("--max-sector-weight", type=float, default=None, help="Part of the places that one sector may take, rounded down (default 0.30: 3 of 10); counts what is inside ETFs.")
    g_acc.add_argument("--max-etf-share", type=float, default=0.30, help="Part of the places that sector, country and Nasdaq ETFs may take together, rounded down (default 0.30: 3 of 10; 0: none).")
    g_acc.add_argument("--us-share", type=float, default=0.70, help="US part of the index mix the account is compared with (default 0.70; the rest is the euro area).")
    g_acc.add_argument("--holding-days", type=float, default=126.0, help="Trading days a position is expected to be kept: the fees are spread over them (default 126, half a year).")
    g_acc.add_argument("--risk-aversion", type=float, default=None, help="Weight of the squared distance from the index mix (default 0.1 for picks, which only decides between forecasts that are nearly equal; 3 for core; higher keeps closer to the index).")
    g_acc.add_argument("--max-stock-weight", type=float, default=None, help="Largest weight of one pick when it is bought (default 1.1 divided by --top; 0.10 for core).")
    g_acc.add_argument("--max-stocks", type=int, default=None, help="Largest number of single shares (core), or the same as --top.")
    g_acc.add_argument("--stock-share", type=float, default=None, help="Least part of the account in picks, whatever the fees (default 0.9 for picks, 0 for core).")
    g_acc.add_argument("--cash-buffer", type=float, default=0.01, help="Part of the account kept in cash (default 0.01).")
    g_acc.add_argument("--hurdle", type=_hurdle_arg, default=None, metavar="auto|N", help=f"How many times an order has to earn its costs over the holding period before it is placed (default {ACCOUNT_HURDLE:g}; 1 trades more often and leaves less after fees, higher waits for clearer forecasts). 'auto', for picks, works out every day what an exchange has to bring, from the costs of the share to buy and from how far apart and how lasting the forecasts are.")
    g_acc.add_argument("--fund-menu", choices=("all", "core"), default="all", help="'all': also Nasdaq-100, sector and country funds; 'core': one fund for each market.")
    g_acc.add_argument("--free-etfs", default=None, help="Comma-separated ETF tickers whose purchase is free this month (Fineco's list changes every month).")
    g_acc.add_argument("--multicurrency", action="store_true", help="The account keeps dollars (Fineco's Multicurrency service): the currency spread is paid only on the net amount changed. Put the dollars in a CASH.USD row of --holdings.")
    g_acc.add_argument("--ideas", default=None, help="Comma-separated tickers of your own ideas: the report shows forecast and break-even for each.")
    g_acc.add_argument("--ticket", type=float, default=None, help="Order size in euro at which your own ideas are costed (default: one place of the account; for core 5%% of it, 500 to 5,000, and all candidates).")
    g_acc.add_argument("--shares-checked", default=None, help="Comma-separated tickers whose number of shares in --holdings is right although old prices changed (after a spin-off): lifts the share-split block once.")
    g_acc.add_argument("--simulate", action="store_true", help="Also run the account's rules over the past (takes a few minutes; the result stays in later reports).")
    return p


def _csv(text: Optional[str]) -> Tuple[str, ...]:
    return tuple(t.strip() for t in str(text or "").split(",") if t.strip())


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    # yfinance announces a change of its own for every stock whose share count is read
    warnings.filterwarnings("ignore", message=".*fast_info.*", category=DeprecationWarning)
    if args.account and args.tax_lots:
        # Ignoring the file would leave the impression that the account's orders had been weighed against taxes
        parser.error(
            "--tax-lots does not go with --account: the lot optimizer follows US rules (a short- and a long-term rate, "
            "the 30-day wash sale, lots chosen one by one), and the account mode plans an Italian account, taxed at one "
            "rate on the average cost. Give the account's positions with --holdings."
        )
    if args.account:
        account_markets = _csv(args.account_markets)
        return run_private_account(
            fineco_plan=args.fineco_plan or os.environ.get(FINECO_PLAN_ENV, "").strip() or "standard",
            style=args.style,
            top=args.top,
            markets=account_markets,
            us_universe=args.us_universe,
            us_share=args.us_share,
            capital=args.capital,
            holdings_path=args.holdings,
            holding_days=args.holding_days,
            risk_aversion=args.risk_aversion,
            max_stock_weight=args.max_stock_weight,
            max_sector_weight=args.max_sector_weight,
            max_stocks=args.max_stocks,
            max_etf_share=args.max_etf_share,
            stock_share=args.stock_share,
            cash_buffer=args.cash_buffer,
            hurdle=args.hurdle,
            fund_menu=args.fund_menu,
            free_etfs=[t.upper() for t in _csv(args.free_etfs)],
            multicurrency=args.multicurrency,
            my_ideas=_csv(args.ideas),
            ticket=args.ticket,
            shares_checked=[t.upper() for t in _csv(args.shares_checked)],
            start=args.start,
            as_of=args.as_of,
            report_dir=args.report_dir,
            cache_dir=args.cache_dir,
            refresh=args.refresh,
            simulate=args.simulate,
            paper=args.paper,
            signal_trials=not args.no_signal_trials,
            yf_module=(
                {m: build_offline_yahoo("us_50" if m == "us" else m, seed=args.seed, today=args.as_of, rich_statements=True) for m in account_markets}
                if args.offline
                else None
            ),
            seed=args.seed,
            ic_prior=args.ic_prior,
            verbose=not args.quiet,
            fundamentals=args.fundamentals,
            price_source=args.price_source,
            max_tiingo_requests=args.max_tiingo_requests,
            max_massive_requests=args.max_massive_requests,
            finnhub_mode=args.finnhub,
            max_finnhub_requests=args.max_finnhub_requests,
            use_jkp_prior=args.jkp_prior,
            use_openap_prior=args.openap_prior,
            market_vol=args.market_vol,
        )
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
        capital=100_000.0 if args.capital is None else args.capital,
        holdings_path=args.holdings,
        fundamentals=args.fundamentals,
        yf_module=yf_mod,
        report_dir=args.report_dir,
        cache_dir=args.cache_dir,
        refresh=args.refresh,
        n_boot=args.n_boot,
        run_backtest=args.backtest,
        run_cpcv=args.cpcv,
        verbose=not args.quiet,
        price_source=args.price_source,
        max_tiingo_requests=args.max_tiingo_requests,
        max_massive_requests=args.max_massive_requests,
        finnhub_mode=args.finnhub,
        max_finnhub_requests=args.max_finnhub_requests,
        price_check=not args.no_price_check,
        max_names=args.max_names,
        no_trade_band=args.no_trade_band,
        fractional=args.fractional,
        min_order=args.min_order,
        commission_bps=args.commission_bps,
        min_commission=args.min_commission,
        ic_prior=args.ic_prior,
        long_only_guard=args.long_only_guard,
        paper=args.paper,
        tax_lots_path=args.tax_lots,
        use_jkp_prior=args.jkp_prior,
        use_openap_prior=args.openap_prior,
        market_vol=args.market_vol,
    )


if __name__ == "__main__":
    import sys

    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    outcome = main()
    sys.exit(int(outcome.get("exit_code", 0)))
