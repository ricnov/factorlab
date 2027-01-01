"""
Multi-statement point-in-time (PIT) fundamentals extractor for Yahoo Finance.

Yahoo Finance serves annual and interim balance sheets, income statements,
cash-flow statements, and earnings announcement dates for both US and
international (e.g. Eurozone IFRS) equities. Unlike SEC EDGAR XBRL filings,
Yahoo does not serve the historical filing acceptance timestamp of each
statement and only retains the last ~4 fiscal years and ~5-6 interim periods
as restated today.

This module turns Yahoo's statement tables into a strictly causal ``(date,
ticker)`` panel suitable for :data:`~factorlab.factors.library.equity.EQUITY_FACTORS`
and :func:`~factorlab.risk.characteristics.style_characteristics`:

* **Market-aware publication lags**: statements only enter the panel after
  ``period_end + annual_filing_lag_days`` (e.g. 60d US, 120d EU Transparency
  Directive) or ``period_end + interim_filing_lag_days`` (e.g. 60d US, 90d
  Eurozone).
* **Quarterly and semi-annual IFRS TTM flows**: trailing-twelve-month flows are
  summed across 4 consecutive quarters (~274d span) or 2 consecutive half-year
  IFRS interim periods (~182d span), falling back to audited annual 12-month
  totals whenever an annual report is newer than the latest complete interim
  TTM window. Skipped quarters are never summed into fake 12-month totals.
* **Positive cash-outflow normalization**: cash-flow outflows (capital
  expenditure, dividends paid, share buybacks, debt repayments) and financing
  inflows (stock/debt issuance) are normalized to positive magnitudes via
  ``abs(...)`` to match the SEC XBRL convention expected by the equity factor
  library.
* **IAS 21 / ASC 830 FX translation**: companies reporting in a currency other
  than the share price currency (such as ``TTE.PA`` or ``ABI.BR`` reporting in
  USD while trading in EUR) have balance-sheet instants translated at the
  fiscal-period-end exchange rate and TTM income/cash-flow flows translated at
  the trailing period-average exchange rate (``fx_mode="ias21"``), or at daily
  spot rates (``fx_mode="spot"``). Share counts are never FX-translated.
* **Split-basis share alignment**: share counts are put on the same split basis
  as Yahoo's restated ``Close``, whether Yahoo served the statement share count
  as-reported or already restated.
* **Spin-offs**: Yahoo divides ``Close`` before a spin-off as if it were a
  split, but no share count changes. The capitalization multiplies the count by
  the price without that division (see :mod:`factorlab.data.share_basis`);
  otherwise every value before the spin-off would be too low by its ratio.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd

from factorlab.data.markets import EquityMarket, get_market
from factorlab.data.share_basis import event_days, share_split_table, spin_off_table, split_table_events
from factorlab.data.sources.synthetic import SyntheticYahoo

__all__ = [
    "YAHOO_BALANCE_CONCEPTS",
    "YAHOO_INCOME_CONCEPTS",
    "YAHOO_CASHFLOW_CONCEPTS",
    "YAHOO_FUNDAMENTAL_FIELDS",
    "shares_on_current_split_basis",
    "fetch_yahoo_pit_fundamentals",
]

#: Balance-sheet concepts (point-in-time instants).
YAHOO_BALANCE_CONCEPTS: Mapping[str, Tuple[str, ...]] = {
    "shares_outstanding": ("Ordinary Shares Number", "Share Issued"),
    "total_assets": ("Total Assets",),
    "total_liabilities": ("Total Liabilities Net Minority Interest", "Total Liabilities"),
    "book_equity": (
        "Stockholders Equity",
        "Common Stock Equity",
        "Total Equity Gross Minority Interest",
    ),
    "cash": (
        "Cash And Cash Equivalents",
        "Cash Cash Equivalents And Short Term Investments",
        "Cash Financial",
    ),
    "current_assets": ("Current Assets", "Total Current Assets"),
    "current_liabilities": ("Current Liabilities", "Total Current Liabilities"),
    "long_term_debt": ("Long Term Debt", "Long Term Debt And Capital Lease Obligation"),
    "short_term_debt": (
        "Current Debt",
        "Current Debt And Capital Lease Obligation",
        "Short Long Term Debt",
    ),
    "goodwill": ("Goodwill",),
    "intangibles": ("Other Intangible Assets", "Goodwill And Other Intangible Assets"),
    "receivables": ("Accounts Receivable", "Receivables"),
    "inventory": ("Inventory",),
    "payables": ("Accounts Payable", "Payables", "Payables And Accrued Expenses"),
    "deferred_revenue": ("Current Deferred Revenue", "Non Current Deferred Revenue"),
    "retained_earnings": ("Retained Earnings",),
    "ppe_net": ("Net PPE",),
}

#: Income-statement concepts (flows summed to TTM, except ``weighted_shares`` which is a period level).
YAHOO_INCOME_CONCEPTS: Mapping[str, Tuple[str, ...]] = {
    "revenue": ("Total Revenue", "Operating Revenue"),
    "cost_of_revenue": ("Cost Of Revenue", "Reconciled Cost Of Revenue"),
    "gross_profit": ("Gross Profit",),
    "operating_income": ("Operating Income", "Total Operating Income As Reported", "EBIT"),
    "net_income": (
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest",
    ),
    "rd_expense": ("Research And Development",),
    "sga_expense": ("Selling General And Administration",),
    "depreciation": (
        "Reconciled Depreciation",
        "Depreciation And Amortization In Income Statement",
        "Depreciation Amortization Depletion",
    ),
    "interest_expense": ("Interest Expense", "Interest Expense Non Operating"),
    "income_tax": ("Tax Provision",),
    "weighted_shares": ("Basic Average Shares", "Diluted Average Shares"),
}

#: Cash-flow concepts: ``field -> (row_aliases, normalize_magnitude_positive)``.
YAHOO_CASHFLOW_CONCEPTS: Mapping[str, Tuple[Tuple[str, ...], bool]] = {
    "operating_cash_flow": (
        ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
        False,
    ),
    "capex": (("Capital Expenditure", "Capital Expenditure Reported"), True),
    "dividends_paid": (("Cash Dividends Paid", "Common Stock Dividend Paid"), True),
    "buybacks": (("Repurchase Of Capital Stock", "Common Stock Payments"), True),
    "stock_issued": (("Issuance Of Capital Stock", "Common Stock Issuance"), True),
    "debt_issued": (("Issuance Of Debt", "Long Term Debt Issuance"), True),
    "debt_repaid": (("Repayment Of Debt", "Long Term Debt Payments"), True),
}

#: All canonical fundamental fields produced by :func:`fetch_yahoo_pit_fundamentals`.
YAHOO_FUNDAMENTAL_FIELDS: Tuple[str, ...] = (
    *YAHOO_BALANCE_CONCEPTS.keys(),
    *YAHOO_INCOME_CONCEPTS.keys(),
    *YAHOO_CASHFLOW_CONCEPTS.keys(),
)

_SHARE_FIELDS = frozenset({"shares_outstanding", "weighted_shares"})
_INSTANT_FIELDS = frozenset(YAHOO_BALANCE_CONCEPTS.keys()) | frozenset({"weighted_shares"})
_POSITIVE_ONLY_FIELDS = frozenset({"shares_outstanding", "weighted_shares", "total_assets"})


def shares_on_current_split_basis(
    shares_by_period: pd.Series,
    splits: Optional[pd.Series],
    reference_shares: Optional[pd.Series] = None,
    current_shares: Optional[float] = None,
) -> pd.Series:
    """
    Put statement share counts on the current split basis of Yahoo's ``Close``.

    Yahoo restates ``Close`` for every split up to the download date, while its
    statement share counts may be either restated already or left as reported on
    each period's balance-sheet date.

    * ``reference_shares`` combines annual and interim share observations so an
      annual table ending before a split is adjusted consistently with later
      interim reports.
    * When a split occurred after the newest filed statement (``after.empty``),
      ``current_shares`` (e.g. ``Ticker.fast_info["shares"]``) or an earlier
      verified as-reported split determines whether pre-split counts require
      adjustment.
    """
    if splits is None or shares_by_period.empty:
        return shares_by_period
    events = pd.to_numeric(splits, errors="coerce").dropna()
    events = events[(events > 0.0) & (events != 1.0)].sort_index()
    if events.empty:
        return shares_by_period

    norm_events = pd.Series(
        events.to_numpy(dtype=float),
        index=pd.DatetimeIndex([pd.Timestamp(d).tz_localize(None) for d in events.index]),
    )
    norm_events = norm_events.groupby(level=0).prod().sort_index()

    out = shares_by_period.astype(float).copy()
    if reference_shares is not None and not reference_shares.empty:
        ref = pd.to_numeric(reference_shares, errors="coerce").dropna()
        ref = ref[ref > 0.0].sort_index().astype(float).copy()
    else:
        ref = out.dropna()
        ref = ref[ref > 0.0].sort_index().copy()
    if ref.empty:
        return out

    has_curr = current_shares is not None and np.isfinite(float(current_shares)) and float(current_shares) > 0.0
    curr_val = float(current_shares) if has_curr else np.nan
    verified_as_reported = False
    verified_restated = False

    for split_ts, ratio_val in norm_events.items():
        ratio = float(ratio_val)
        before_ref = ref.loc[ref.index < split_ts]
        after_ref = ref.loc[ref.index >= split_ts]
        if before_ref.empty or before_ref.iloc[-1] <= 0.0:
            continue

        should_adjust = False
        if not after_ref.empty and after_ref.iloc[0] > 0.0:
            jump = float(after_ref.iloc[0] / before_ref.iloc[-1])
            if abs(np.log(jump / ratio)) < abs(np.log(jump)) and 0.67 <= jump / ratio <= 1.5:
                should_adjust = True
                verified_as_reported = True
            elif 0.67 <= jump <= 1.5:
                verified_restated = True
        elif has_curr:
            # All remaining splits >= split_ts sit after the latest statement observation.
            rem_ratio = float(norm_events.loc[norm_events.index >= split_ts].prod())
            jump_to_curr = float(curr_val / before_ref.iloc[-1])
            if (
                rem_ratio > 0.0
                and rem_ratio != 1.0
                and abs(np.log(jump_to_curr / rem_ratio)) < abs(np.log(jump_to_curr))
                and 0.67 <= jump_to_curr / rem_ratio <= 1.5
            ):
                should_adjust = True
                verified_as_reported = True
        elif verified_as_reported and not verified_restated:
            should_adjust = True

        if should_adjust:
            out.loc[out.index < split_ts] *= ratio
            ref.loc[ref.index < split_ts] *= ratio
    return out


def _statement_period_dates(stmt: Optional[pd.DataFrame]) -> pd.DatetimeIndex:
    """Return sorted tz-naive period-end column dates of a Yahoo statement DataFrame."""
    if stmt is None or not isinstance(stmt, pd.DataFrame) or stmt.empty:
        return pd.DatetimeIndex([])
    dt_idx = pd.to_datetime(stmt.columns, errors="coerce")
    if getattr(dt_idx, "tz", None) is not None:
        dt_idx = dt_idx.tz_localize(None)
    valid = ~pd.isna(dt_idx)
    if not np.any(valid):
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(dt_idx[valid]).normalize().unique().sort_values()


def _has_quarterly_cadence(dates: pd.DatetimeIndex) -> bool:
    """True when a period-end sequence contains any adjacent interval < 135 days (~quarterly)."""
    if len(dates) < 2:
        return False
    gaps = np.diff(dates.to_numpy().astype("datetime64[D]")).astype(int)
    return bool(np.any((gaps >= 45) & (gaps < 135)))


def _read_statement_row(stmt: Optional[pd.DataFrame], row_candidates: Sequence[str]) -> pd.Series:
    """Extract one row from a Yahoo statement table, indexed by sorted tz-naive period-end dates."""
    if stmt is None or not isinstance(stmt, pd.DataFrame) or stmt.empty:
        return pd.Series(dtype=float)
    idx_map = {str(i).strip().lower(): i for i in stmt.index}
    matched = None
    for cand in row_candidates:
        key = cand.strip().lower()
        if key in idx_map:
            matched = idx_map[key]
            break
    if matched is None:
        return pd.Series(dtype=float)
    raw = stmt.loc[matched]
    if isinstance(raw, pd.DataFrame):
        raw = raw.iloc[0]
    vals = pd.to_numeric(raw, errors="coerce").dropna()
    if vals.empty:
        return pd.Series(dtype=float)
    dt_idx = pd.to_datetime(vals.index, errors="coerce")
    if getattr(dt_idx, "tz", None) is not None:
        dt_idx = dt_idx.tz_localize(None)
    valid = ~pd.isna(dt_idx)
    if not np.any(valid):
        return pd.Series(dtype=float)
    out = pd.Series(vals.to_numpy(dtype=float)[valid], index=pd.DatetimeIndex(dt_idx[valid]).normalize())
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out


def _interim_ttm_observations(
    series: pd.Series,
    allow_semiannual: bool = True,
) -> List[Tuple[pd.Timestamp, float, int]]:
    """
    Convert interim flow observations into trailing-twelve-month ``(period_end, ttm_value, span_days)``.

    Supports:
    * **Quarterly reporters** (US & some EU firms): sum of 4 consecutive quarters
      whose 3-quarter span is in ``[240, 310]`` days and each adjacent gap is in
      ``[60, 120]`` days.
    * **Semi-annual IFRS reporters** (many Eurozone firms): sum of 2 consecutive
      half-year periods whose gap is in ``[160, 205]`` days — enabled only when
      ``allow_semiannual=True`` and ``series`` itself shows no quarterly
      (``< 135d``) intervals, so a quarterly filer missing one quarter is never
      mistaken for a semi-annual reporter.
    """
    if series.empty:
        return []
    dates = series.index
    vals = series.to_numpy(dtype=float)
    m = len(series)
    can_semiannual = bool(allow_semiannual) and not _has_quarterly_cadence(pd.DatetimeIndex(dates))
    out: List[Tuple[pd.Timestamp, float, int]] = []
    for i in range(m):
        if not np.isfinite(vals[i]):
            continue
        if i >= 3:
            gaps = [(dates[k] - dates[k - 1]).days for k in range(i - 2, i + 1)]
            span3 = (dates[i] - dates[i - 3]).days
            window_vals = vals[i - 3 : i + 1]
            if 240 <= span3 <= 310 and all(60 <= g <= 120 for g in gaps) and np.all(np.isfinite(window_vals)):
                out.append((dates[i], float(np.sum(window_vals)), 365))
                continue
        if can_semiannual and i >= 1:
            gap1 = (dates[i] - dates[i - 1]).days
            if 160 <= gap1 <= 205 and np.isfinite(vals[i - 1]):
                out.append((dates[i], float(vals[i - 1] + vals[i]), 365))
    return out


def _fx_rate_for_observation(
    fx_series: pd.Series,
    period_end: pd.Timestamp,
    available_date: pd.Timestamp,
    first_trading_date: pd.Timestamp,
    is_flow: bool,
    span_days: int = 365,
) -> float:
    """
    Causal IAS 21 exchange rate (units of reporting currency per 1 unit of market currency).

    * Instants use the closing FX rate on or immediately before ``period_end``.
    * Flows use the trailing ``span_days`` average FX rate ending on ``period_end``.
    * If ``fx_series`` starts after ``period_end`` (because price history was
      fetched from a more recent ``start`` date), falls back only up to
      ``max(available_date, first_trading_date)`` so no future FX rate after any
      evaluated trading day is ever used.
    """
    if fx_series.empty:
        return np.nan
    idx = fx_series.index
    vals = fx_series.to_numpy(dtype=float)
    if is_flow:
        lo = idx.searchsorted(period_end - pd.Timedelta(days=int(span_days)), side="left")
        hi = idx.searchsorted(period_end, side="right")
        if hi > lo:
            sub = vals[lo:hi]
            sub = sub[np.isfinite(sub) & (sub > 0.0)]
            if len(sub) > 0:
                return float(np.mean(sub))
    pos = int(idx.searchsorted(period_end, side="right")) - 1
    if pos >= 0:
        rate = float(vals[pos])
        return rate if np.isfinite(rate) and rate > 0.0 else np.nan
    # Fallback strictly causal with respect to every date >= max(available_date, first_trading_date).
    anchor = max(available_date, first_trading_date)
    pos_anchor = int(idx.searchsorted(anchor, side="right")) - 1
    if pos_anchor >= 0:
        rate = float(vals[pos_anchor])
        return rate if np.isfinite(rate) and rate > 0.0 else np.nan
    return np.nan


def _resolve_pit_timeline(
    observations: Sequence[Tuple[pd.Timestamp, pd.Timestamp, float, int]],
    trading_dates: pd.DatetimeIndex,
) -> Tuple[pd.Series, pd.Series]:
    """
    Step-forward PIT series on ``trading_dates`` from ``(period_end, available_date, value, priority)``.

    On each trading date ``d``, among all observations already public
    (``available_date <= d``), selects the one with the newest ``period_end``
    (breaking ties by higher ``priority``, e.g. audited annual = 1 over interim = 0).
    Returns ``(values, period_ends)``.
    """
    val_out = np.full(len(trading_dates), np.nan, dtype=float)
    per_out = np.full(len(trading_dates), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    if not observations or len(trading_dates) == 0:
        return (
            pd.Series(val_out, index=trading_dates, dtype=float),
            pd.Series(per_out, index=trading_dates, dtype="datetime64[ns]"),
        )
    # Sort by available_date ascending, then period_end ascending, then priority ascending.
    ordered = sorted(
        (obs for obs in observations if np.isfinite(obs[2])),
        key=lambda r: (r[1], r[0], r[3]),
    )
    if not ordered:
        return (
            pd.Series(val_out, index=trading_dates, dtype=float),
            pd.Series(per_out, index=trading_dates, dtype="datetime64[ns]"),
        )
    # Keep only envelope observations whose (period_end, priority) improves upon earlier available_dates.
    envelope: List[Tuple[pd.Timestamp, pd.Timestamp, float, int]] = []
    best_key: Optional[Tuple[pd.Timestamp, int]] = None
    for per_end, avail, val, prio in ordered:
        key = (per_end, prio)
        if best_key is None or key >= best_key:
            best_key = key
            if envelope and envelope[-1][1] == avail:
                envelope[-1] = (per_end, avail, val, prio)
            else:
                envelope.append((per_end, avail, val, prio))

    avail_arr = np.array([e[1].to_datetime64() for e in envelope], dtype="datetime64[ns]")
    per_arr = np.array([e[0].to_datetime64() for e in envelope], dtype="datetime64[ns]")
    val_arr = np.array([e[2] for e in envelope], dtype=float)
    ask_arr = trading_dates.to_numpy().astype("datetime64[ns]")
    pos = np.searchsorted(avail_arr, ask_arr, side="right") - 1
    valid = pos >= 0
    val_out[valid] = val_arr[pos[valid]]
    per_out[valid] = per_arr[pos[valid]]
    return (
        pd.Series(val_out, index=trading_dates, dtype=float),
        pd.Series(per_out, index=trading_dates, dtype="datetime64[ns]"),
    )


def _exchange_tz_and_close_hour(symbol: str, market: EquityMarket) -> Tuple[str, float]:
    """Return ``(iana_timezone, local_close_hour)`` for mapping earnings timestamps to reaction sessions."""
    sym_u = str(symbol).upper()
    if sym_u.endswith(".HE"):
        return "Europe/Helsinki", 18.5
    if sym_u.endswith(".L") or sym_u.endswith(".IR"):
        return "Europe/Dublin", 16.5
    if any(sym_u.endswith(sfx) for sfx in (".PA", ".DE", ".AS", ".BR", ".MI", ".MC", ".VI", ".LS")):
        return "Europe/Paris", 17.5
    if str(market.currency).upper() == "EUR":
        return "Europe/Paris", 17.5
    return "America/New_York", 16.0


def _parse_local_earnings_timestamps(index: pd.Index, exchange_tz: str) -> pd.Series:
    """
    Parse naive, single-timezone, or mixed-DST-offset earnings timestamps into
    tz-naive local exchange wall-clock timestamps without raising on mixed offsets.
    """
    if isinstance(index, pd.DatetimeIndex):
        if index.tz is not None:
            return pd.Series(index.tz_convert(exchange_tz).tz_localize(None))
        return pd.Series(index)

    parsed_vals: List[pd.Timestamp] = []
    for item in index:
        try:
            ts = pd.Timestamp(item)
            if pd.isna(ts):
                parsed_vals.append(pd.NaT)
            elif ts.tzinfo is not None:
                parsed_vals.append(ts.tz_convert(exchange_tz).tz_localize(None))
            else:
                parsed_vals.append(ts)
        except Exception:
            parsed_vals.append(pd.NaT)
    return pd.Series(parsed_vals, dtype="datetime64[ns]")


def _extract_earnings_announcements(
    tk: Any,
    trading_dates: pd.DatetimeIndex,
    as_of_ts: pd.Timestamp,
    close_hour: float = 16.0,
    exchange_tz: str = "America/New_York",
) -> pd.Series:
    """
    Build a causal ``1.0 / 0.0`` reaction-session series from Yahoo earnings dates.

    Announcements at or after ``close_hour`` (in ``exchange_tz`` wall-clock time)
    map to the next trading session; future unannounced rows (after ``as_of_ts``)
    are strictly excluded. A release made before ``trading_dates`` starts marks
    nothing, unless it was made after the close of the last business day before
    the first session. Returns an all-``NaN`` series when the ticker object
    provides no earnings date table.
    """
    nan_s = pd.Series(np.nan, index=trading_dates, dtype=float)
    if len(trading_dates) == 0:
        return nan_s
    table = None
    for getter in (
        lambda: tk.get_earnings_dates(limit=24),
        lambda: getattr(tk, "earnings_dates", None),
    ):
        try:
            cand = getter()
            if isinstance(cand, pd.DataFrame) and not cand.empty:
                table = cand
                break
        except Exception:
            continue
    if table is None or table.empty:
        return nan_s

    raw_ser = _parse_local_earnings_timestamps(table.index, exchange_tz=exchange_tz)
    valid = raw_ser.notna().to_numpy()
    if not np.any(valid):
        return nan_s
    stamps = pd.DatetimeIndex(raw_ser.iloc[np.flatnonzero(valid)])
    sub = table.iloc[np.flatnonzero(valid)]
    # Exclude unannounced future scheduled dates: either after end of as_of_ts day, or Reported EPS is NaN after as_of_ts.
    cutoff = as_of_ts.normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    past_mask = np.asarray(stamps <= cutoff, dtype=bool)
    if "Reported EPS" in sub.columns:
        rep = pd.to_numeric(sub["Reported EPS"], errors="coerce").notna().to_numpy()
        # Keep rows <= cutoff that were actually reported (or historical rows where Yahoo omitted EPS estimate).
        past_mask = past_mask & (rep | np.asarray(stamps < as_of_ts.normalize() - pd.Timedelta(days=7), dtype=bool))
    stamps = stamps[past_mask]
    if len(stamps) == 0:
        return pd.Series(0.0, index=trading_dates, dtype=float)

    days = stamps.normalize()
    late = (stamps - days) >= pd.Timedelta(hours=float(close_hour))
    # A release made before the panel starts has no session in it: only one made after the close of the last
    # business day before the first session reacts on that session. Without the extra day every earlier
    # release of the table landed on the first session.
    # Only the dates of the sessions are read: with a panel stamped at the close, a release made after that close
    # would otherwise stay on the same session.
    session_days = pd.DatetimeIndex(trading_dates)
    if session_days.tz is not None:
        session_days = session_days.tz_localize(None)
    session_days = session_days.normalize()
    before = pd.bdate_range(end=session_days[0] - pd.Timedelta(days=1), periods=1)
    calendar = before.append(session_days)
    pos = np.where(
        late,
        calendar.searchsorted(days.to_numpy(), side="right"),
        calendar.searchsorted(days.to_numpy(), side="left"),
    ) - len(before)
    pos = pos[(pos >= 0) & (pos < len(trading_dates))]
    flags = pd.Series(0.0, index=trading_dates, dtype=float)
    if len(pos):
        flags.iloc[np.unique(pos)] = 1.0
    return flags


def _read_current_shares_anchor(tk: Any, info_cache: Optional[Mapping[str, Any]] = None) -> Optional[float]:
    """Read current post-split share count from ``fast_info`` or ``info`` when needed to disambiguate a recent split."""
    try:
        fi = getattr(tk, "fast_info", None)
        if fi is not None:
            val = fi.get("shares") if isinstance(fi, Mapping) else getattr(fi, "shares", None)
            if val is None and hasattr(fi, "__getitem__"):
                try:
                    val = fi["shares"]
                except Exception:
                    val = None
            if val is not None and np.isfinite(float(val)) and float(val) > 0.0:
                return float(val)
    except Exception:
        pass
    try:
        info = info_cache if isinstance(info_cache, Mapping) else getattr(tk, "info", None)
        if isinstance(info, Mapping):
            val = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
            if val is not None and np.isfinite(float(val)) and float(val) > 0.0:
                return float(val)
    except Exception:
        pass
    return None


def _fetch_single_yahoo_ticker(
    symbol: str,
    yf_source: Any,
    read_currency: bool,
    include_earnings_dates: bool,
    trading_dates: pd.DatetimeIndex,
    as_of_ts: pd.Timestamp,
    latest_split_ts: Optional[pd.Timestamp] = None,
    exchange_tz: str = "America/New_York",
    close_hour: float = 16.0,
) -> Dict[str, Any]:
    """Fetch raw Yahoo tables and optional financialCurrency / current shares / earnings dates for one ticker."""
    out: Dict[str, Any] = {
        "bs_a": pd.DataFrame(),
        "bs_q": pd.DataFrame(),
        "inc_a": pd.DataFrame(),
        "inc_q": pd.DataFrame(),
        "cf_a": pd.DataFrame(),
        "cf_q": pd.DataFrame(),
        "currency": None,
        "current_shares": None,
        "earnings_announcement": pd.Series(np.nan, index=trading_dates, dtype=float),
    }
    try:
        tk = yf_source.Ticker(symbol)
    except Exception:
        return out

    for key, attr in (
        ("bs_a", "balance_sheet"),
        ("bs_q", "quarterly_balance_sheet"),
        ("inc_a", "income_stmt"),
        ("inc_q", "quarterly_income_stmt"),
        ("cf_a", "cashflow"),
        ("cf_q", "quarterly_cashflow"),
    ):
        try:
            tbl = getattr(tk, attr, None)
            if isinstance(tbl, pd.DataFrame):
                out[key] = tbl
        except Exception:
            pass

    info_obj: Optional[Mapping[str, Any]] = None
    if read_currency:
        try:
            cand_info = getattr(tk, "info", None)
            if isinstance(cand_info, Mapping):
                info_obj = cand_info
                out["currency"] = cand_info.get("financialCurrency")
        except Exception:
            out["currency"] = None

    if latest_split_ts is not None:
        bs_dates = _statement_period_dates(out["bs_q"]).union(_statement_period_dates(out["bs_a"]))
        if len(bs_dates) == 0 or latest_split_ts > bs_dates.max():
            out["current_shares"] = _read_current_shares_anchor(tk, info_cache=info_obj)
    elif info_obj is not None:
        out["current_shares"] = _read_current_shares_anchor(tk, info_cache=info_obj)

    if include_earnings_dates:
        try:
            out["earnings_announcement"] = _extract_earnings_announcements(
                tk, trading_dates, as_of_ts, close_hour=close_hour, exchange_tz=exchange_tz
            )
        except Exception:
            out["earnings_announcement"] = pd.Series(np.nan, index=trading_dates, dtype=float)
    return out


def _statement_share_counts(
    raw_map: Mapping[str, Mapping[str, Any]], annual_lag: int, interim_lag: int, as_of_ts: pd.Timestamp
) -> pd.DataFrame:
    """
    The balance-sheet share counts public by ``as_of_ts``, for :func:`~factorlab.data.share_basis.share_split_events`.

    Yahoo restates old counts for later splits in some statements and not in others, so they are marked as
    ``restated``: a jump at an event shows a split, a level count shows nothing. The current count of the quote
    stands in for the first count after an event that is younger than the last statement.
    """
    rows: List[Tuple[str, pd.Timestamp, float]] = []
    for symbol, raw in raw_map.items():
        for table, lag in (("bs_q", interim_lag), ("bs_a", annual_lag)):
            series = _read_statement_row(raw[table], YAHOO_BALANCE_CONCEPTS["shares_outstanding"])
            rows += [(symbol, day, float(value)) for day, value in series.items() if day + pd.Timedelta(days=lag) <= as_of_ts]
        if raw.get("current_shares") is not None:
            rows.append((symbol, as_of_ts, float(raw["current_shares"])))
    counts = pd.DataFrame(rows, columns=["ticker", "date", "shares"]).drop_duplicates(["ticker", "date"])
    return counts.assign(restated=True)


def fetch_yahoo_pit_fundamentals(
    tickers: Sequence[str],
    trading_dates: pd.DatetimeIndex,
    market: Union[str, EquityMarket, None] = None,
    close_prices: Optional[pd.DataFrame] = None,
    splits: Optional[pd.DataFrame] = None,
    fx_prices: Optional[pd.DataFrame] = None,
    annual_filing_lag_days: Optional[int] = None,
    interim_filing_lag_days: Optional[int] = None,
    fx_mode: str = "ias21",
    include_fiscal_periods: bool = True,
    include_earnings_dates: bool = True,
    as_of: Optional[Any] = None,
    yf_module: Any = None,
    max_workers: int = 6,
) -> pd.DataFrame:
    """
    Extract multi-statement point-in-time fundamentals from Yahoo Finance.

    Parameters
    ----------
    tickers : sequence of str
        Equity symbols to query.
    trading_dates : pd.DatetimeIndex
        Sorted trading calendar onto which fundamentals are mapped causally.
    market : str or EquityMarket, optional
        Market definition providing filing lags, base currency, known foreign
        reporting currencies, and FX ticker mappings. Defaults to ``"us"``.
    close_prices : pd.DataFrame, optional
        Wide ``dates x tickers`` split-adjusted (unadjusted for dividends)
        closing prices. When given, computes ``mkt_cap``.
    splits : pd.DataFrame, optional
        Wide ``dates x tickers`` split ratio table used to align statement share
        counts with ``close_prices``. Spin-offs that Yahoo lists in it are told
        from the splits; ``attrs["split_events"]`` of the result lists
        ``(date, ticker, ratio, share_ratio)``, the last being what one share
        became.
    fx_prices : pd.DataFrame, optional
        Wide ``dates x fx_tickers`` exchange rates quoting units of reporting
        currency per one unit of ``market.currency`` (e.g. ``EURUSD=X``).
    annual_filing_lag_days, interim_filing_lag_days : int, optional
        Override the market's default publication lags.
    fx_mode : {"ias21", "spot"}
        ``"ias21"`` (default): translate balance-sheet instants at the fiscal
        period-end exchange rate and TTM flows at the trailing period-average
        exchange rate. ``"spot"``: translate at each trading day's spot rate.
    include_fiscal_periods : bool
        Include ``net_income_fiscal_period`` and ``revenue_fiscal_period``
        (``datetime64[ns]``) for standardized earnings/revenue surprise factors.
    include_earnings_dates : bool
        Include ``earnings_announcement`` (``1.0`` on reaction sessions, ``0.0``
        otherwise, ``NaN`` when unavailable).
    as_of : date-like, optional
        Causal cutoff date; statements becoming public after ``as_of`` and
        announcements after ``as_of`` are excluded.
    yf_module : module or SyntheticYahoo, optional
        Stand-in for ``yfinance`` (defaults to ``import yfinance``).
    max_workers : int
        Thread pool size for live ``Ticker`` fetches.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, ticker)`` with :data:`YAHOO_FUNDAMENTAL_FIELDS`,
        optional ``mkt_cap``, ``net_income_fiscal_period``,
        ``revenue_fiscal_period``, and ``earnings_announcement``.
    """
    if fx_mode not in ("ias21", "spot"):
        raise ValueError("fx_mode must be 'ias21' or 'spot'.")
    mkt = get_market(market)
    symbols = list(dict.fromkeys(str(t) for t in tickers))
    dates = pd.DatetimeIndex(pd.to_datetime(trading_dates)).tz_localize(None).sort_values().unique()
    if as_of is not None:
        as_of_ts = pd.Timestamp(as_of).tz_localize(None).normalize()
        dates = dates[dates <= as_of_ts]
    else:
        as_of_ts = dates[-1].normalize() if len(dates) else pd.Timestamp.today().normalize()

    if len(dates) == 0 or not symbols:
        return pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=["date", "ticker"]))

    if yf_module is None:
        import yfinance as _yf  # lazy import so core data module does not require network setup
        yf_source: Any = _yf
    else:
        yf_source = yf_module

    simulated = isinstance(yf_source, SyntheticYahoo)
    ann_lag = int(mkt.annual_filing_lag_days if annual_filing_lag_days is None else annual_filing_lag_days)
    int_lag = int(mkt.interim_filing_lag_days if interim_filing_lag_days is None else interim_filing_lag_days)

    if splits is not None:
        splits = splits.set_axis(event_days(splits.index), axis=0)

    # Check financialCurrency dynamically for live tickers not explicitly listed in mkt.reporting_currency.
    ask_ccy = {
        sym: bool(mkt.fx_tickers) and not simulated and sym not in mkt.reporting_currency
        for sym in symbols
    }
    latest_splits: Dict[str, Optional[pd.Timestamp]] = {}
    for sym in symbols:
        sp_ts: Optional[pd.Timestamp] = None
        if splits is not None and sym in splits.columns:
            ev = pd.to_numeric(splits[sym], errors="coerce").dropna()
            ev = ev[(ev > 0.0) & (ev != 1.0)]
            if not ev.empty:
                sp_ts = pd.Timestamp(ev.index.max()).tz_localize(None)
                if sp_ts > as_of_ts:
                    ev_past = ev.loc[[pd.Timestamp(d).tz_localize(None) <= as_of_ts for d in ev.index]]
                    sp_ts = pd.Timestamp(ev_past.index.max()).tz_localize(None) if not ev_past.empty else None
        latest_splits[sym] = sp_ts
    tz_close = {sym: _exchange_tz_and_close_hour(sym, mkt) for sym in symbols}

    def _fetch_one(sym_k: str) -> Dict[str, Any]:
        return _fetch_single_yahoo_ticker(
            sym_k,
            yf_source,
            ask_ccy[sym_k],
            include_earnings_dates,
            dates,
            as_of_ts,
            latest_split_ts=latest_splits[sym_k],
            exchange_tz=tz_close[sym_k][0],
            close_hour=tz_close[sym_k][1],
        )

    if simulated or max_workers <= 1 or len(symbols) <= 1:
        raw_map = {sym: _fetch_one(sym) for sym in symbols}
    else:
        import time

        # Warm up yfinance's shared cookie/crumb/SQLite cache synchronously on symbols[0] before fanning out threads.
        raw_map = {symbols[0]: _fetch_one(symbols[0])}
        n_workers = max(1, min(int(max_workers), 3))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {sym: pool.submit(_fetch_one, sym) for sym in symbols[1:]}
            for sym, fut in futs.items():
                raw_map[sym] = fut.result()
        # Sequential retry when either balance-sheet or income-statement tables were dropped by SQLite/HTTP contention.
        for attempt in range(2):
            incomplete = [
                sym
                for sym in symbols
                if (raw_map[sym]["bs_q"].empty and raw_map[sym]["bs_a"].empty)
                or (raw_map[sym]["inc_q"].empty and raw_map[sym]["inc_a"].empty)
            ]
            if not incomplete:
                break
            for sym in incomplete:
                time.sleep(0.35 * (attempt + 1))
                retried = _fetch_one(sym)
                for tbl_k in ("bs_a", "bs_q", "inc_a", "inc_q", "cf_a", "cf_q"):
                    if raw_map[sym][tbl_k].empty and not retried[tbl_k].empty:
                        raw_map[sym][tbl_k] = retried[tbl_k]
                if raw_map[sym]["currency"] is None and retried["currency"] is not None:
                    raw_map[sym]["currency"] = retried["currency"]
                if raw_map[sym]["current_shares"] is None and retried["current_shares"] is not None:
                    raw_map[sym]["current_shares"] = retried["current_shares"]
                if not raw_map[sym]["earnings_announcement"].notna().any() and retried["earnings_announcement"].notna().any():
                    raw_map[sym]["earnings_announcement"] = retried["earnings_announcement"]

    # Spin-offs are listed among the splits: they move the price basis (``price_only``) and no share count (``splits``).
    price_only: Optional[pd.DataFrame] = None
    settled: List[Tuple[Any, ...]] = []
    if splits is not None:
        counts = _statement_share_counts(raw_map, ann_lag, int_lag, as_of_ts)
        splits = splits[splits.index <= as_of_ts]
        events = split_table_events(splits, counts=counts)
        settled = list(events[["date", "ticker", "ratio", "share_ratio"]].itertuples(index=False, name=None))
        price_only = spin_off_table(splits, dates, warn=True, counts=counts)
        splits = share_split_table(splits, counts=counts)

    fx_clean: Dict[str, pd.Series] = {}
    if fx_prices is not None and not fx_prices.empty:
        fx_idx = pd.to_datetime(fx_prices.index).tz_localize(None)
        fx_df = fx_prices.copy()
        fx_df.index = fx_idx
        fx_df = fx_df[~fx_df.index.duplicated(keep="last")].sort_index()
        for col in fx_df.columns:
            s = pd.to_numeric(fx_df[col], errors="coerce").dropna()
            s = s[s > 0.0]
            if not s.empty:
                fx_clean[str(col)] = s

    converted: Dict[str, str] = {}
    not_converted: List[str] = []
    no_share_count: List[str] = []
    frames: List[pd.DataFrame] = []
    first_day = dates[0]

    for sym in symbols:
        raw = raw_map[sym]
        sym_splits = splits[sym] if (splits is not None and sym in splits.columns) else None
        if sym_splits is not None:
            sp_idx = pd.DatetimeIndex([pd.Timestamp(d).tz_localize(None) for d in sym_splits.index])
            sym_splits = pd.Series(sym_splits.to_numpy(), index=sp_idx).loc[sp_idx <= as_of_ts]
        curr_shares_anchor = raw.get("current_shares")
        # Detect whether this ticker's interim statements follow a quarterly (~90d) cadence across raw table columns.
        ticker_is_quarterly = any(
            _has_quarterly_cadence(_statement_period_dates(raw[tbl_k]))
            for tbl_k in ("bs_q", "inc_q", "cf_q")
        )
        allow_semiannual_ttm = not ticker_is_quarterly and not bool(mkt.edgar)

        ccy = str(raw.get("currency") or mkt.reporting_currency_of(sym)).upper()
        needs_fx = ccy != mkt.currency.upper()
        fx_ticker = mkt.fx_tickers.get(ccy) if needs_fx else None
        fx_series = fx_clean.get(fx_ticker, pd.Series(dtype=float)) if fx_ticker else pd.Series(dtype=float)

        if needs_fx and fx_series.empty:
            not_converted.append(f"{sym} ({ccy})")
        elif needs_fx:
            converted[sym] = ccy

        spot_fx: Optional[pd.Series] = None
        if needs_fx and not fx_series.empty and fx_mode == "spot":
            union_idx = fx_series.index.union(dates)
            spot_fx = fx_series.reindex(union_idx).ffill().reindex(dates)
            # Causal fallback at start of trading_dates if first FX bar is on dates[0]
            spot_fx = spot_fx.where(spot_fx > 0.0)

        sym_cols: Dict[str, Any] = {}
        period_cols: Dict[str, pd.Series] = {}

        def _build_field(
            field_name: str,
            ann_series: pd.Series,
            int_series: pd.Series,
            is_flow: bool,
            positive_magnitude: bool = False,
        ) -> None:
            is_shares = field_name in _SHARE_FIELDS
            if positive_magnitude:
                ann_series = ann_series.abs()
                int_series = int_series.abs()
            if is_shares:
                joint_ref = int_series.combine_first(ann_series).sort_index()
                ann_series = shares_on_current_split_basis(
                    ann_series, sym_splits, reference_shares=joint_ref, current_shares=curr_shares_anchor
                )
                int_series = shares_on_current_split_basis(
                    int_series, sym_splits, reference_shares=joint_ref, current_shares=curr_shares_anchor
                )

            # If FX conversion is required but unavailable, monetary fields stay NaN (never mixed currencies).
            if needs_fx and not is_shares and fx_series.empty:
                sym_cols[field_name] = np.full(len(dates), np.nan, dtype=float)
                if field_name in ("net_income", "revenue"):
                    period_cols[f"{field_name}_fiscal_period"] = pd.Series(
                        pd.NaT, index=dates, dtype="datetime64[ns]"
                    )
                return

            obs: List[Tuple[pd.Timestamp, pd.Timestamp, float, int]] = []
            # Annual observations (priority = 1)
            for per_end, val in ann_series.items():
                if not np.isfinite(val):
                    continue
                avail = per_end + pd.Timedelta(days=ann_lag)
                if avail > as_of_ts:
                    continue
                v = float(val)
                if needs_fx and not is_shares and fx_mode == "ias21":
                    rate = _fx_rate_for_observation(fx_series, per_end, avail, first_day, is_flow=is_flow, span_days=365)
                    v = v / rate if np.isfinite(rate) and rate > 0.0 else np.nan
                obs.append((per_end, avail, v, 1))

            # Interim observations (priority = 0)
            if is_flow:
                for per_end, val, span_d in _interim_ttm_observations(
                    int_series, allow_semiannual=allow_semiannual_ttm
                ):
                    avail = per_end + pd.Timedelta(days=int_lag)
                    if avail > as_of_ts:
                        continue
                    v = float(val)
                    if needs_fx and not is_shares and fx_mode == "ias21":
                        rate = _fx_rate_for_observation(
                            fx_series, per_end, avail, first_day, is_flow=True, span_days=span_d
                        )
                        v = v / rate if np.isfinite(rate) and rate > 0.0 else np.nan
                    obs.append((per_end, avail, v, 0))
            else:
                for per_end, val in int_series.items():
                    if not np.isfinite(val):
                        continue
                    avail = per_end + pd.Timedelta(days=int_lag)
                    if avail > as_of_ts:
                        continue
                    v = float(val)
                    if needs_fx and not is_shares and fx_mode == "ias21":
                        rate = _fx_rate_for_observation(fx_series, per_end, avail, first_day, is_flow=False)
                        v = v / rate if np.isfinite(rate) and rate > 0.0 else np.nan
                    obs.append((per_end, avail, v, 0))

            val_s, per_s = _resolve_pit_timeline(obs, dates)
            if needs_fx and not is_shares and fx_mode == "spot" and spot_fx is not None:
                val_s = val_s / spot_fx
                per_s = per_s.where(val_s.notna())
            if field_name in _POSITIVE_ONLY_FIELDS:
                val_s = val_s.where(val_s > 0.0)
                per_s = per_s.where(val_s.notna())

            sym_cols[field_name] = val_s.to_numpy(dtype=float)
            if field_name in ("net_income", "revenue"):
                period_cols[f"{field_name}_fiscal_period"] = per_s

        # 1. Balance sheet instants
        for field_name, aliases in YAHOO_BALANCE_CONCEPTS.items():
            _build_field(
                field_name,
                _read_statement_row(raw["bs_a"], aliases),
                _read_statement_row(raw["bs_q"], aliases),
                is_flow=False,
            )

        # Derive total_liabilities = total_assets - book_equity where Yahoo omits explicit total liabilities.
        ta = sym_cols["total_assets"]
        be = sym_cols["book_equity"]
        tl = sym_cols["total_liabilities"]
        derived_tl = np.where(np.isfinite(ta) & np.isfinite(be) & (ta >= be), ta - be, np.nan)
        sym_cols["total_liabilities"] = np.where(np.isfinite(tl), tl, derived_tl)

        # 2. Income statement flows (plus weighted_shares instant)
        for field_name, aliases in YAHOO_INCOME_CONCEPTS.items():
            _build_field(
                field_name,
                _read_statement_row(raw["inc_a"], aliases),
                _read_statement_row(raw["inc_q"], aliases),
                is_flow=(field_name != "weighted_shares"),
            )

        # 3. Cash-flow statement flows (outflows & financing magnitudes normalized positive)
        for field_name, (aliases, pos_mag) in YAHOO_CASHFLOW_CONCEPTS.items():
            _build_field(
                field_name,
                _read_statement_row(raw["cf_a"], aliases),
                _read_statement_row(raw["cf_q"], aliases),
                is_flow=True,
                positive_magnitude=pos_mag,
            )

        shares_eff = pd.Series(sym_cols["shares_outstanding"], index=dates, dtype=float)
        w_shares = pd.Series(sym_cols["weighted_shares"], index=dates, dtype=float)
        shares_eff = shares_eff.where(shares_eff.notna() & (shares_eff > 0.0), w_shares)
        if not shares_eff.notna().any():
            no_share_count.append(sym)

        if close_prices is not None:
            if sym in close_prices.columns:
                px = pd.to_numeric(close_prices[sym], errors="coerce")
                px.index = pd.to_datetime(px.index).tz_localize(None)
                px = px[~px.index.duplicated(keep="last")].reindex(dates)
                if price_only is not None and sym in price_only.columns:
                    px = px * price_only[sym].to_numpy(dtype=float)
                cap = (px * shares_eff).where((px > 0.0) & (shares_eff > 0.0))
                sym_cols["mkt_cap"] = cap.to_numpy(dtype=float)
            else:
                sym_cols["mkt_cap"] = np.full(len(dates), np.nan, dtype=float)

        if include_fiscal_periods:
            for p_col, p_ser in period_cols.items():
                sym_cols[p_col] = p_ser.to_numpy()

        if include_earnings_dates:
            sym_cols["earnings_announcement"] = raw["earnings_announcement"].reindex(dates).to_numpy(dtype=float)

        sym_df = pd.DataFrame(sym_cols)
        sym_df["date"] = dates
        sym_df["ticker"] = sym
        frames.append(sym_df)

    if not_converted:
        warnings.warn(
            f"No exchange rate into {mkt.currency} for the accounts of {not_converted}: "
            f"their monetary fundamentals are NaN (nothing is substituted).",
            RuntimeWarning,
            stacklevel=2,
        )

    out = pd.concat(frames, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    out.attrs["accounts_converted"] = converted
    out.attrs["accounts_unconverted"] = not_converted
    out.attrs["no_share_count"] = no_share_count
    out.attrs["split_events"] = settled
    out.attrs["fx_mode"] = fx_mode
    out.attrs["annual_filing_lag_days"] = ann_lag
    out.attrs["interim_filing_lag_days"] = int_lag
    return out
