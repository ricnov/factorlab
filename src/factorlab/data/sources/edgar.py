"""
SEC EDGAR: point-in-time fundamentals, industry codes and a filer universe
that keeps dead companies.

Three public, key-free EDGAR services are used:

``companyfacts`` (XBRL API)
    Every number a company reported in its 10-K/10-Q filings, each tagged with
    the date the filing was made public (``filed``). Keying on that date rather
    than on the fiscal period end is what makes the fundamentals point-in-time:
    a value enters the panel only once the market could have read it, and a
    later restatement only replaces it from the day the restatement was filed.
    The API serves delisted companies too.

``submissions``
    Company profile, including the SIC industry code.

``full-index``
    One file per quarter listing every filing made. From it we rebuild, for
    any past date, the set of companies that were filing annual/quarterly
    reports at that time, *including the ones that have since disappeared*.

Limits that free data cannot remove, stated here so nobody has to find out the
hard way:

* ``company_tickers.json`` (ticker <-> CIK) lists **currently listed**
  companies only. Dead companies are identified by CIK and have no ticker.
* EDGAR has no prices. Prices for dead companies must come from a price source
  that keeps them; Yahoo Finance does not.
* The SIC code is the company's **current** code, not its history.
* XBRL data starts in 2009-2011, depending on company size.
* The SEC asks every automated client to identify itself. Pass ``user_agent``
  or set ``SEC_USER_AGENT`` (for example ``"Jane Doe jane@example.com"``);
  nothing is sent by default.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import inspect
import io
import os
import pickle
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient
from factorlab.data.sources._meta import SharedList
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index, _ns_series, _ts

__all__ = [
    "SEC_USER_AGENT_ENV",
    "PERIODIC_FORMS",
    "DEREGISTRATION_FORMS",
    "DELISTING_FORMS",
    "FUNDAMENTAL_FORMS",
    "FundamentalConcept",
    "DEFAULT_CONCEPTS",
    "EXTENDED_CONCEPTS",
    "EdgarClient",
    "normalize_cik",
    "filer_universe",
    "point_in_time_fundamentals",
    "fundamentals_as_of",
]

SEC_USER_AGENT_ENV = "SEC_USER_AGENT"

_DATA_URL = "https://data.sec.gov"
_WWW_URL = "https://www.sec.gov"

#: Annual and quarterly reports (amendments, ``/A``, are matched as well).
PERIODIC_FORMS: Tuple[str, ...] = (
    "10-K", "10-K405", "10-KSB", "10-KSB40", "10-KT", "10-Q", "10-QSB", "10-QT", "20-F", "40-F",
)
#: Termination / suspension of the duty to report.
DEREGISTRATION_FORMS: Tuple[str, ...] = ("15", "15-12B", "15-12G", "15-15D", "15F-12B", "15F-12G", "15F-15D")
#: Removal of a security from exchange listing (issuer ``25`` or exchange ``25-NSE``).
DELISTING_FORMS: Tuple[str, ...] = ("25", "25-NSE")
#: Filings whose XBRL numbers feed the fundamentals.
FUNDAMENTAL_FORMS: Tuple[str, ...] = (
    "10-K", "10-K/A", "10-KT", "10-KT/A", "10-Q", "10-Q/A", "10-QT", "10-QT/A", "20-F", "20-F/A", "40-F", "40-F/A",
)

_INDEX_COLUMNS = ["cik", "name", "form", "date", "filename"]
_FACT_COLUMNS = ["key", "unit", "start", "end", "val", "accn", "fy", "fp", "form", "filed", "frame"]
_EVENT_COLUMNS = ["field", "available", "filed", "period_end", "value"]


def normalize_cik(cik: Any) -> str:
    """Ten-digit, zero-padded CIK string (``320193`` -> ``"0000320193"``)."""
    text = str(cik).strip().upper()
    if text.startswith("CIK"):
        text = text[3:]
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"Not a CIK: {cik!r}")
    return f"{int(text):010d}"


def _base_form(forms: pd.Series) -> pd.Series:
    """Form type without the amendment suffix (``10-K/A`` -> ``10-K``)."""
    return forms.astype(str).str.strip().str.upper().str.replace(r"/A$", "", regex=True)


# ---------------------------------------------------------------------------
# Fundamental concepts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FundamentalConcept:
    """
    A fundamental field and the XBRL tags that report it.

    Parameters
    ----------
    name : str
        Output column name.
    tags : tuple of str
        ``"taxonomy:Tag"`` candidates in priority order. Companies switch tags
        over time (revenue did in 2018), so several are usually needed.
    kind : {"instant", "duration"}
        Balance-sheet items are measured at an instant; income-statement and
        cash-flow items over a period.
    unit : str
        XBRL unit to keep (``"USD"``, ``"shares"``).
    agg : {"ttm", "annual", "latest"}
        Only for ``duration``: trailing twelve months (default), last fiscal
        year, or the most recent reported period as is.
    """

    name: str
    tags: Tuple[str, ...]
    kind: str
    unit: str = "USD"
    agg: str = "ttm"

    def __post_init__(self) -> None:
        if self.kind not in ("instant", "duration"):
            raise ValueError(f"kind must be 'instant' or 'duration', got {self.kind!r}.")
        if self.agg not in ("ttm", "annual", "latest"):
            raise ValueError(f"agg must be 'ttm', 'annual' or 'latest', got {self.agg!r}.")
        if not self.tags or any(":" not in t for t in self.tags):
            raise ValueError("tags must be non-empty 'taxonomy:Tag' strings, e.g. 'us-gaap:Assets'.")


def _concepts(*items: FundamentalConcept) -> Dict[str, FundamentalConcept]:
    return {c.name: c for c in items}


_C = FundamentalConcept

#: Fields returned by default. Flows are trailing-twelve-month sums.
DEFAULT_CONCEPTS: Dict[str, FundamentalConcept] = _concepts(
    _C("total_assets", ("us-gaap:Assets", "ifrs-full:Assets"), "instant"),
    _C("total_liabilities", ("us-gaap:Liabilities", "ifrs-full:Liabilities"), "instant"),
    _C(
        "book_equity",
        (
            "us-gaap:StockholdersEquity",
            "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "ifrs-full:EquityAttributableToOwnersOfParent",
            "ifrs-full:Equity",
        ),
        "instant",
    ),
    _C(
        "cash",
        (
            "us-gaap:CashAndCashEquivalentsAtCarryingValue",
            "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
            "us-gaap:Cash",
            "ifrs-full:CashAndCashEquivalents",
        ),
        "instant",
    ),
    _C("current_assets", ("us-gaap:AssetsCurrent", "ifrs-full:CurrentAssets"), "instant"),
    _C("current_liabilities", ("us-gaap:LiabilitiesCurrent", "ifrs-full:CurrentLiabilities"), "instant"),
    _C(
        "long_term_debt",
        ("us-gaap:LongTermDebtNoncurrent", "us-gaap:LongTermDebt", "us-gaap:LongTermDebtAndCapitalLeaseObligations"),
        "instant",
    ),
    _C(
        "shares_outstanding",
        ("dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding"),
        "instant",
        unit="shares",
    ),
    # Market value of shares held by non-affiliates, stated on the 10-K cover. It gives a size measure for
    # every filer, dead ones included, without needing a price source.
    _C("public_float", ("dei:EntityPublicFloat",), "instant"),
    _C(
        "revenue",
        (
            "us-gaap:Revenues",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
            "us-gaap:SalesRevenueNet",
            "us-gaap:SalesRevenueGoodsNet",
            "us-gaap:SalesRevenueServicesNet",
            "ifrs-full:Revenue",
        ),
        "duration",
    ),
    _C(
        "cost_of_revenue",
        ("us-gaap:CostOfRevenue", "us-gaap:CostOfGoodsAndServicesSold", "us-gaap:CostOfGoodsSold", "ifrs-full:CostOfSales"),
        "duration",
    ),
    _C("gross_profit", ("us-gaap:GrossProfit", "ifrs-full:GrossProfit"), "duration"),
    _C("operating_income", ("us-gaap:OperatingIncomeLoss", "ifrs-full:ProfitLossFromOperatingActivities"), "duration"),
    _C(
        "net_income",
        (
            "us-gaap:NetIncomeLoss",
            "us-gaap:ProfitLoss",
            "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic",
            "ifrs-full:ProfitLossAttributableToOwnersOfParent",
            "ifrs-full:ProfitLoss",
        ),
        "duration",
    ),
    _C(
        "operating_cash_flow",
        (
            "us-gaap:NetCashProvidedByUsedInOperatingActivities",
            "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
            "ifrs-full:CashFlowsFromUsedInOperatingActivities",
        ),
        "duration",
    ),
    _C(
        "capex",
        (
            "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment",
            "us-gaap:PaymentsToAcquireProductiveAssets",
            "ifrs-full:PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
        ),
        "duration",
    ),
    _C(
        "dividends_paid",
        ("us-gaap:PaymentsOfDividendsCommonStock", "us-gaap:PaymentsOfDividends", "us-gaap:PaymentsOfOrdinaryDividends"),
        "duration",
    ),
    _C("rd_expense", ("us-gaap:ResearchAndDevelopmentExpense",), "duration"),
    _C("sga_expense", ("us-gaap:SellingGeneralAndAdministrativeExpense",), "duration"),
    _C(
        "weighted_shares",
        ("us-gaap:WeightedAverageNumberOfSharesOutstandingBasic", "us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding"),
        "duration",
        unit="shares",
        agg="latest",
    ),
)


#: More fields, known by name to every ``fields=`` argument but not returned by default. They are what the
#: accounting factors of :mod:`factorlab.factors.library.equity` need beyond the default set.
EXTENDED_CONCEPTS: Dict[str, FundamentalConcept] = _concepts(
    _C("inventory", ("us-gaap:InventoryNet",), "instant"),
    _C("receivables", ("us-gaap:AccountsReceivableNetCurrent", "us-gaap:ReceivablesNetCurrent"), "instant"),
    _C("payables", ("us-gaap:AccountsPayableCurrent", "us-gaap:AccountsPayableAndAccruedLiabilitiesCurrent"), "instant"),
    _C("ppe_net", ("us-gaap:PropertyPlantAndEquipmentNet",), "instant"),
    _C("goodwill", ("us-gaap:Goodwill",), "instant"),
    _C("intangibles", ("us-gaap:IntangibleAssetsNetExcludingGoodwill", "us-gaap:FiniteLivedIntangibleAssetsNet"), "instant"),
    _C(
        "short_term_debt",
        ("us-gaap:DebtCurrent", "us-gaap:LongTermDebtCurrent", "us-gaap:ShortTermBorrowings", "us-gaap:CommercialPaper"),
        "instant",
    ),
    _C(
        "deferred_revenue",
        ("us-gaap:ContractWithCustomerLiabilityCurrent", "us-gaap:DeferredRevenueCurrent", "us-gaap:ContractWithCustomerLiability"),
        "instant",
    ),
    _C("retained_earnings", ("us-gaap:RetainedEarningsAccumulatedDeficit",), "instant"),
    _C("interest_expense", ("us-gaap:InterestExpense", "us-gaap:InterestExpenseDebt", "us-gaap:InterestExpenseNonoperating"), "duration"),
    _C("income_tax", ("us-gaap:IncomeTaxExpenseBenefit",), "duration"),
    _C(
        "depreciation",
        (
            "us-gaap:DepreciationDepletionAndAmortization",
            "us-gaap:DepreciationAndAmortization",
            "us-gaap:DepreciationAmortizationAndAccretionNet",
            "us-gaap:Depreciation",
        ),
        "duration",
    ),
    _C("buybacks", ("us-gaap:PaymentsForRepurchaseOfCommonStock", "us-gaap:PaymentsForRepurchaseOfEquity"), "duration"),
    _C(
        "stock_issued",
        ("us-gaap:ProceedsFromIssuanceOfCommonStock", "us-gaap:ProceedsFromIssuanceOrSaleOfEquity"),
        "duration",
    ),
    _C(
        "debt_issued",
        ("us-gaap:ProceedsFromIssuanceOfLongTermDebt", "us-gaap:ProceedsFromIssuanceOfDebt", "us-gaap:ProceedsFromIssuanceOfSeniorLongTermDebt"),
        "duration",
    ),
    _C("debt_repaid", ("us-gaap:RepaymentsOfLongTermDebt", "us-gaap:RepaymentsOfDebt", "us-gaap:RepaymentsOfSeniorDebt"), "duration"),
    _C("stock_compensation", ("us-gaap:ShareBasedCompensation", "us-gaap:AllocatedShareBasedCompensationExpense"), "duration"),
)


def _resolve_concepts(
    fields: Optional[Iterable[str]], concepts: Optional[Mapping[str, FundamentalConcept]]
) -> List[FundamentalConcept]:
    catalogue = dict(DEFAULT_CONCEPTS)
    if concepts:
        catalogue.update(concepts)
    if fields is None:
        return list(catalogue.values())
    catalogue = {**EXTENDED_CONCEPTS, **catalogue}
    unknown = [f for f in fields if f not in catalogue]
    if unknown:
        raise ValueError(f"Unknown fundamental field(s) {unknown}. Known: {sorted(catalogue)}")
    return [catalogue[f] for f in fields]


# ---------------------------------------------------------------------------
# Point-in-time resolution of reported facts
# ---------------------------------------------------------------------------

_Known = Dict[Tuple[int, int], float]  # (period start day, period end day) -> value; start is _INSTANT for instants
_INSTANT = -(10 ** 9)


def _resolve_instant(known: _Known) -> Optional[Tuple[int, float]]:
    end = max(e for _, e in known)
    return end, known[(_INSTANT, end)]


def _resolve_latest(known: _Known) -> Optional[Tuple[int, float]]:
    end = max(e for _, e in known)
    shortest = min((e - s, v) for (s, e), v in known.items() if e == end)
    return end, shortest[1]


def _resolve_annual(known: _Known) -> Optional[Tuple[int, float]]:
    annual = [(e, abs((e - s) - 365), v) for (s, e), v in known.items() if 350 <= e - s <= 380]
    if not annual:
        return None
    end = max(a[0] for a in annual)
    best = min((a for a in annual if a[0] == end), key=lambda a: a[1])
    return end, best[2]


def _resolve_ttm(known: _Known) -> Optional[Tuple[int, float]]:
    """
    Trailing-twelve-month total for the latest period end known.

    A 10-K reports the fiscal year directly. A 10-Q reports the fiscal
    year-to-date and the same span one year earlier, so
    ``TTM = last fiscal year + year-to-date - prior year-to-date``.
    This works for cash-flow items too, which 10-Qs only give year-to-date.
    When a piece is missing, four consecutive discrete quarters are summed
    instead; if that fails as well the value is left unknown.
    """
    end = max(e for _, e in known)
    at_end = [(e - s, s, v) for (s, e), v in known.items() if e == end]

    annual = [c for c in at_end if 350 <= c[0] <= 380]
    if annual:
        return end, min(annual, key=lambda c: abs(c[0] - 365))[2]

    partial = [c for c in at_end if 60 <= c[0] < 350]
    if not partial:
        return None
    span, fiscal_start, year_to_date = max(partial)

    prior_year: Optional[float] = None
    prior_span: Optional[float] = None
    best_year, best_span = 8, 21
    for (s, e), v in known.items():
        length = e - s
        if 350 <= length <= 380:
            miss = abs(e - (fiscal_start - 1))
            if miss < best_year:
                best_year, prior_year = miss, v
        miss = abs(e - (end - 365)) + abs(length - span)
        if abs(e - (end - 365)) <= 10 and abs(length - span) <= 10 and miss < best_span:
            best_span, prior_span = miss, v
    if prior_year is not None and prior_span is not None:
        return end, prior_year + year_to_date - prior_span

    # Build discrete quarters (direct 75..120d facts, plus differences of consecutive YTD facts sharing fiscal start s)
    discrete: List[Tuple[int, int, float]] = [
        (s, e, v) for (s, e), v in known.items() if 75 <= (e - s) <= 120
    ]
    by_start: Dict[int, List[Tuple[int, float]]] = {}
    for (s, e), v in known.items():
        if 60 <= (e - s) <= 380:
            by_start.setdefault(s, []).append((e, v))
    existing_spans = {(s, e) for s, e, _ in discrete}
    for s0, items in by_start.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: x[0])
        for idx_q in range(1, len(items_sorted)):
            e_prev, v_prev = items_sorted[idx_q - 1]
            e_curr, v_curr = items_sorted[idx_q]
            q_start = e_prev + 1
            if 75 <= (e_curr - q_start) <= 120 and (q_start, e_curr) not in existing_spans:
                discrete.append((q_start, e_curr, v_curr - v_prev))
                existing_spans.add((q_start, e_curr))

    total, cursor = 0.0, end
    for _ in range(4):
        quarters = [(abs(e - cursor), s, v) for s, e, v in discrete if abs(e - cursor) <= 7]
        if not quarters:
            return None
        _, start, value = min(quarters)
        total += value
        cursor = start - 1
    return end, total


def _resolver(concept: FundamentalConcept) -> Callable[[_Known], Optional[Tuple[int, float]]]:
    if concept.kind == "instant":
        return _resolve_instant
    return {"ttm": _resolve_ttm, "annual": _resolve_annual, "latest": _resolve_latest}[concept.agg]


def _to_days(values: pd.Series) -> np.ndarray:
    return values.to_numpy().astype("datetime64[D]").astype("int64")


def _concept_timeline(facts: pd.DataFrame, concept: FundamentalConcept, forms: Optional[Sequence[str]]) -> pd.DataFrame:
    """Rows ``(filed, period_end, value)``: what was known about one concept after each filing."""
    empty = pd.DataFrame(
        {"filed": pd.Series(dtype="datetime64[ns]"), "period_end": pd.Series(dtype="datetime64[ns]"),
         "value": pd.Series(dtype=float)}
    )
    rank = {tag: i for i, tag in enumerate(concept.tags)}
    sel = facts[facts["key"].isin(rank) & (facts["unit"] == concept.unit)]
    if forms is not None:
        sel = sel[sel["form"].isin(forms)]
    sel = sel.dropna(subset=["end", "filed", "val"])
    sel = sel[sel["start"].isna()] if concept.kind == "instant" else sel[sel["start"].notna()]
    if sel.empty:
        return empty

    has_frame = sel["frame"].notna() & (sel["frame"].astype(str).str.strip() != "")
    sel = sel.assign(_rank=sel["key"].map(rank), _no_frame=(~has_frame).astype(int))
    # Within a filing date, prefer consolidated (framed) facts, then higher-priority tags, then later accession numbers.
    sel = sel.sort_values(
        ["filed", "_no_frame", "_rank", "accn"],
        ascending=[True, True, True, False],
        kind="mergesort",
    )
    sel = sel.drop_duplicates(["filed", "start", "end"], keep="first")

    end_days = _to_days(sel["end"])
    start_days = np.full(len(sel), _INSTANT, dtype="int64") if concept.kind == "instant" else _to_days(sel["start"])
    filed_days = _to_days(sel["filed"])
    values = sel["val"].to_numpy(dtype=float)
    resolve = _resolver(concept)

    known: _Known = {}
    rows: List[Tuple[int, int, float]] = []
    last: Optional[Tuple[int, float]] = None
    i, n = 0, len(sel)
    while i < n:
        day = filed_days[i]
        while i < n and filed_days[i] == day:  # everything made public on the same day arrives together
            known[(int(start_days[i]), int(end_days[i]))] = float(values[i])
            i += 1
        result = resolve(known)
        if result is not None and result != last:
            rows.append((int(day), result[0], result[1]))
            last = result
    if not rows:
        return empty
    arr = np.array(rows, dtype=float)
    return pd.DataFrame(
        {
            "filed": arr[:, 0].astype("int64").astype("datetime64[D]").astype("datetime64[ns]"),
            "period_end": arr[:, 1].astype("int64").astype("datetime64[D]").astype("datetime64[ns]"),
            "value": arr[:, 2],
        }
    )


def _shift_business_days(dates: pd.Series, n: int) -> np.ndarray:
    days = dates.to_numpy().astype("datetime64[D]")
    return np.busday_offset(days, int(n), roll="forward").astype("datetime64[ns]")


def point_in_time_fundamentals(
    facts: pd.DataFrame,
    fields: Optional[Iterable[str]] = None,
    concepts: Optional[Mapping[str, FundamentalConcept]] = None,
    forms: Optional[Sequence[str]] = FUNDAMENTAL_FORMS,
    availability_lag: int = 1,
) -> pd.DataFrame:
    """
    Turn a company's reported XBRL facts into a timeline of what was known when.

    Parameters
    ----------
    facts : pd.DataFrame
        Output of :meth:`EdgarClient.company_facts`.
    fields : iterable of str, optional
        Subset of concept names. Defaults to every default concept.
    concepts : mapping, optional
        Extra or overriding :class:`FundamentalConcept` definitions.
    forms : sequence of str, optional
        Filing types to trust. ``None`` accepts all.
    availability_lag : int
        Business days between the filing date and the first date the value may
        be used. EDGAR gives the filing *date*, not the time, and most reports
        land after the close, so the default of 1 makes a figure usable from
        the next business day. Use 0 only if you trade after filings are out.

    Returns
    -------
    pd.DataFrame
        One row per change in knowledge: ``field``, ``available`` (first usable
        date), ``filed``, ``period_end`` (fiscal period the value refers to)
        and ``value``. A restatement shows up as a new row dated when the
        restating filing was made, never as a rewrite of an earlier row.
    """
    if availability_lag < 0:
        raise ValueError("availability_lag must be >= 0; a negative lag would look into the future.")
    missing = set(_FACT_COLUMNS) - set(facts.columns)
    if missing:
        raise ValueError(f"facts is missing column(s): {sorted(missing)}")
    pieces = []
    for concept in _resolve_concepts(fields, concepts):
        timeline = _concept_timeline(facts, concept, forms)
        if len(timeline):
            pieces.append(timeline.assign(field=concept.name))
    if not pieces:
        return pd.DataFrame(
            {
                "field": pd.Series(dtype=object),
                "available": pd.Series(dtype="datetime64[ns]"),
                "filed": pd.Series(dtype="datetime64[ns]"),
                "period_end": pd.Series(dtype="datetime64[ns]"),
                "value": pd.Series(dtype=float),
            }
        )
    events = pd.concat(pieces, ignore_index=True)
    events["available"] = _shift_business_days(events["filed"], availability_lag)
    return events[_EVENT_COLUMNS].sort_values(["available", "field"], kind="mergesort").reset_index(drop=True)


def fundamentals_as_of(
    events: pd.DataFrame,
    dates: Iterable[Any],
    max_staleness_days: Optional[int] = 456,
    period_end_for: Sequence[str] = (),
    filed_for: Sequence[str] = (),
) -> pd.DataFrame:
    """
    Read a knowledge timeline at given dates: the last value available on or before each.

    Parameters
    ----------
    events : pd.DataFrame
        Output of :func:`point_in_time_fundamentals` for one company.
    dates : iterable of dates
        Dates to evaluate (for example the trading calendar).
    max_staleness_days : int or None
        A value older than this many calendar days (since it became available)
        is dropped. This stops a company that quit filing from carrying its
        last numbers forever. ``None`` disables the cap.
    period_end_for : sequence of str
        Fields for which a ``<field>_period_end`` column is added.
    filed_for : sequence of str
        Fields for which a ``<field>_filed`` column is added: the filing date
        of the report the value comes from. A share count needs it, because
        accounts filed after a split state their counts on the new basis even
        for a period that ended before it (see
        :func:`factorlab.data.sources.equity.market_cap`).

    Returns
    -------
    pd.DataFrame
        Indexed by ``dates``, one float column per field. Dates before a
        field's first filing are NaN: nothing is ever back-filled.
    """
    index = _ns_index(list(dates) if not isinstance(dates, (pd.Index, pd.Series, np.ndarray)) else dates)
    index = index.unique().sort_values()
    index.name = "date"
    fields = list(dict.fromkeys(events["field"].tolist()))
    if events.empty or len(index) == 0:
        return pd.DataFrame(index=index, columns=fields, dtype=float)

    latest = events.sort_values(["available", "filed"], kind="mergesort").drop_duplicates(["available", "field"], keep="last")
    grid = latest["available"].drop_duplicates().sort_values()
    full = pd.DatetimeIndex(grid).union(index)

    def _as_of(column: str) -> pd.DataFrame:
        wide = latest.pivot(index="available", columns="field", values=column)
        return wide.reindex(full).ffill().reindex(index)

    values = _as_of("value").astype(float)
    anchor = latest.assign(_anchor=latest["available"]).pivot(index="available", columns="field", values="_anchor")
    anchor = anchor.reindex(full).ffill().reindex(index)
    if max_staleness_days is not None:
        limit = np.timedelta64(int(max_staleness_days), "D")
        for column in values.columns:
            age = index.to_numpy() - anchor[column].to_numpy().astype("datetime64[ns]")
            values[column] = values[column].where(~(age > limit))
    out = values.reindex(columns=fields)
    for what, wanted in (("period_end", period_end_for), ("filed", filed_for)):
        if len(wanted):
            stamps = _as_of(what)
            for name in wanted:
                out[f"{name}_{what}"] = stamps[name].where(out[name].notna()) if name in stamps.columns else pd.NaT
    out.columns.name = None
    return out


# ---------------------------------------------------------------------------
# Filer universe (survivorship-free list of reporting companies)
# ---------------------------------------------------------------------------


def filer_universe(
    filings: pd.DataFrame,
    max_gap_days: int = 400,
    known_through: Optional[Any] = None,
    name: str = "EDGAR periodic filers",
) -> PointInTimeUniverse:
    """
    Point-in-time universe of companies that were filing 10-K/10-Q reports.

    A company is a member on date ``t`` when it filed an annual or quarterly
    report in the ``max_gap_days`` before ``t`` and has not filed a
    deregistration notice (Form 15) since that report. Both conditions look
    backwards only, so membership on ``t`` never depends on what happened
    later, and companies that went on to fail or be acquired are members for
    as long as they were reporting.

    Parameters
    ----------
    filings : pd.DataFrame
        Output of :meth:`EdgarClient.filing_history` (``cik``, ``name``,
        ``form``, ``date``).
    max_gap_days : int
        How long after its last report a company still counts as reporting.
        400 days keeps annual-only filers (20-F, 40-F) in between reports.
    known_through : date-like, optional
        Last date covered by ``filings``. Defaults to the latest filing date.
    name : str
        Universe label.

    Returns
    -------
    PointInTimeUniverse
        Ids are ten-digit CIK strings. ``metadata`` holds, per company, its
        name, first/last report dates and a ``status`` (``active``,
        ``deregistered``, ``delisted`` or ``stopped_filing``). The status is
        hindsight: it describes what eventually happened and is meant for the
        survivorship audit, not for trading rules.

    Notes
    -----
    Not every member is a listed common stock: trusts, partnerships and shell
    companies file 10-Ks too. Screen them with the SIC code or with the
    ``public_float`` fundamental, both of which exist for dead companies as
    well. Do not screen on whether a survivor-only price source has data for
    a company: that puts the survivorship bias straight back. A corporate
    reorganisation that creates a new legal entity shows up as one CIK ending
    and another starting.
    """
    need = {"cik", "form", "date"}
    if not need.issubset(filings.columns):
        raise ValueError(f"filings needs columns {sorted(need)}, got {list(filings.columns)}")
    if max_gap_days < 1:
        raise ValueError("max_gap_days must be >= 1.")

    frame = pd.DataFrame(
        {
            "cik": filings["cik"].map(normalize_cik).to_numpy(),
            "form": _base_form(filings["form"]).to_numpy(),
            "date": _ns_series(filings["date"].to_numpy()).to_numpy(),
        }
    ).dropna(subset=["date"])
    horizon = _ts(known_through) if known_through is not None else frame["date"].max()

    periodic = frame[frame["form"].isin(PERIODIC_FORMS)].drop_duplicates(["cik", "date"])
    if periodic.empty:
        raise ValueError("filings holds no annual or quarterly reports; cannot build a filer universe.")
    periodic = periodic.sort_values(["cik", "date"], kind="mergesort").reset_index(drop=True)
    periodic["next"] = periodic.groupby("cik")["date"].shift(-1)
    # Each report vouches for the company until the next report takes over or the look-back runs out.
    lapse = periodic["date"] + pd.Timedelta(days=int(max_gap_days))
    periodic["end"] = lapse.where(periodic["next"].isna() | (lapse <= periodic["next"]), periodic["next"])

    dereg = frame[frame["form"].isin(DEREGISTRATION_FORMS)].drop_duplicates(["cik", "date"])
    if len(dereg):
        dereg = dereg.rename(columns={"date": "dereg"})[["cik", "dereg"]].sort_values("dereg", kind="mergesort")
        merged = pd.merge_asof(
            periodic.sort_values("date", kind="mergesort"), dereg, left_on="date", right_on="dereg", by="cik",
            direction="forward",
        )
        # A deregistration notice filed after the report, before anything else, ends the membership early.
        stops = merged["dereg"].notna() & (merged["dereg"] < merged["end"])
        merged["end"] = merged["end"].where(~stops, merged["dereg"])
        periodic = merged
    periodic["end"] = periodic["end"].where(periodic["end"] <= horizon, pd.NaT)

    intervals = periodic.rename(columns={"cik": "id", "date": "start"})[["id", "start", "end"]]

    # Hindsight description of each company's fate, for audits and reports.
    stats = periodic.groupby("cik").agg(first_report=("date", "min"), last_report=("date", "max"), n_reports=("date", "size"))
    if "name" in filings.columns:
        names = pd.DataFrame({"cik": filings["cik"].map(normalize_cik).to_numpy(), "name": filings["name"].to_numpy(),
                              "date": _ns_series(filings["date"].to_numpy()).to_numpy()})
        stats["name"] = names.sort_values("date", kind="mergesort").groupby("cik")["name"].last()
    for label, forms in (("deregistration_date", DEREGISTRATION_FORMS), ("delisting_notice_date", DELISTING_FORMS)):
        events = frame[frame["form"].isin(forms)].groupby("cik")["date"].max()
        stats[label] = events.reindex(stats.index)
    quiet = stats["last_report"] + pd.Timedelta(days=int(max_gap_days)) <= horizon
    dereg_after = stats["deregistration_date"].notna() & (stats["deregistration_date"] >= stats["last_report"])
    delist_near = stats["delisting_notice_date"].notna() & (
        stats["delisting_notice_date"] >= stats["last_report"] - pd.Timedelta(days=180)
    )
    status = pd.Series("active", index=stats.index, dtype=object)
    status[quiet] = "stopped_filing"
    status[(quiet | dereg_after) & delist_near] = "delisted"
    status[dereg_after & ~delist_near] = "deregistered"
    stats["status"] = status

    return PointInTimeUniverse(
        intervals,
        name=name,
        known_from=frame["date"].min(),
        known_through=horizon,
        metadata=stats,
        source="SEC EDGAR full-index (annual and quarterly report filers)",
        notes=[
            "Ids are SEC CIK numbers. Tickers exist only for companies listed today.",
            "Members include every 10-K/10-Q filer, not only listed common stocks.",
        ],
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class EdgarClient:
    """
    Access to the SEC EDGAR public data services.

    Parameters
    ----------
    user_agent : str, optional
        Identification the SEC requires from automated clients, for example
        ``"Jane Doe jane@example.com"``. Falls back to the ``SEC_USER_AGENT``
        environment variable. There is deliberately no built-in default.
    cache_dir : str, Path, False or None
        Response cache location (``None``: ``~/.cache/factorlab``; ``False``:
        no cache).
    requests_per_second : float
        Client-side rate limit. The SEC's ceiling is 10.
    max_age_days : float
        How long cached company data (facts, profiles, ticker list) is reused
        before being downloaded again.
    http : HttpClient, optional
        Pre-configured transport; overrides the arguments above.
    """

    def __init__(
        self,
        user_agent: Optional[str] = None,
        cache_dir: Union[str, Path, bool, None] = None,
        requests_per_second: float = 8.0,
        max_age_days: float = 1.0,
        http: Optional[HttpClient] = None,
    ):
        if http is None:
            agent = (user_agent or os.environ.get(SEC_USER_AGENT_ENV) or "").strip()
            if not agent:
                raise DataSourceError(
                    "The SEC requires automated clients to identify themselves. Pass "
                    "EdgarClient(user_agent='Your Name your@email') or set the SEC_USER_AGENT environment "
                    "variable. See https://www.sec.gov/os/accessing-edgar-data"
                )
            if not 0 < requests_per_second <= 10:
                raise ValueError("requests_per_second must be in (0, 10]: the SEC blocks faster clients.")
            http = HttpClient(user_agent=agent, cache_dir=cache_dir, min_interval=1.0 / requests_per_second)
        self.http = http
        self.max_age = float(max_age_days) * 86400.0
        self._tickers: Optional[pd.DataFrame] = None

    # ------------------------------------------------------- identifiers
    def ticker_table(self) -> pd.DataFrame:
        """
        Ticker <-> CIK table of **currently listed** companies.

        Columns ``cik``, ``ticker``, ``name``, ``exchange``. This is a list of
        survivors: a company that was delisted is not in it, so it must never
        be used on its own as a historical universe.
        """
        if self._tickers is None:
            try:
                raw = self.http.get_json(f"{_WWW_URL}/files/company_tickers_exchange.json", max_age=self.max_age)
                frame = pd.DataFrame(raw["data"], columns=raw["fields"])
            except (DataNotFoundError, KeyError, TypeError, ValueError):
                raw = self.http.get_json(f"{_WWW_URL}/files/company_tickers.json", max_age=self.max_age)
                frame = pd.DataFrame(list(raw.values())).rename(columns={"cik_str": "cik", "title": "name"})
                frame["exchange"] = None
            frame = frame[["cik", "ticker", "name", "exchange"]].copy()
            frame["cik"] = frame["cik"].map(normalize_cik)
            frame["ticker"] = frame["ticker"].astype(str).str.strip().str.upper()
            self._tickers = frame.reset_index(drop=True)
        out = self._tickers.copy()
        out.attrs["survivor_only"] = True
        return out

    def resolve_ciks(
        self, ids: Iterable[Hashable], universe: Optional[PointInTimeUniverse] = None
    ) -> pd.Series:
        """
        Map tickers and/or CIKs to ten-digit CIKs (index: the ids as given).

        When ``universe`` carries ``metadata["cik"]``, those historical CIKs
        are used first; for departed tickers without a stored CIK, ``metadata["name"]``
        is checked against the SEC's current holder so recycled tickers do not
        inherit a newcomer's filings.
        """
        from factorlab.data.sources._prices import names_agree

        labels = [str(i).strip() for i in ids]
        out: Dict[str, Any] = {}
        lookup: Optional[Dict[str, str]] = None
        name_lookup: Optional[Dict[str, str]] = None
        meta = getattr(universe, "metadata", None) if universe is not None else None
        meta_ciks: Dict[str, str] = {}
        meta_names: Dict[str, str] = {}
        departed_set: set = set()
        if meta is not None:
            if "cik" in meta.columns:
                for k, v in meta["cik"].dropna().items():
                    try:
                        meta_ciks[str(k).strip()] = normalize_cik(v)
                    except ValueError:
                        pass
            if "name" in meta.columns:
                meta_names = {str(k).strip(): str(v).strip() for k, v in meta["name"].dropna().items() if str(v).strip()}
        if universe is not None and not universe.is_survivor_only:
            try:
                departed_set = set(universe.departed())
            except Exception:
                departed_set = set()

        for label in labels:
            try:
                out[label] = normalize_cik(label)
                continue
            except ValueError:
                pass
            if label in meta_ciks:
                out[label] = meta_ciks[label]
                continue
            if lookup is None:
                table = self.ticker_table()
                lookup = dict(zip(table["ticker"], table["cik"]))
                name_lookup = dict(zip(table["ticker"], table["name"].fillna("").astype(str)))
            symbol = label.upper()
            matched_sym = symbol if symbol in lookup else (symbol.replace(".", "-") if symbol.replace(".", "-") in lookup else None)
            if matched_sym is None:
                out[label] = np.nan
                continue
            if label in departed_set and label in meta_names and name_lookup is not None:
                sec_name = name_lookup.get(matched_sym, "")
                if sec_name and not names_agree(meta_names[label], sec_name, ticker=label):
                    out[label] = np.nan
                    continue
            out[label] = lookup[matched_sym]
        return pd.Series(out, name="cik", dtype=object)

    def cik_to_ticker(self) -> Dict[str, str]:
        """``CIK -> primary ticker`` for currently listed companies (first share class listed)."""
        table = self.ticker_table().drop_duplicates("cik", keep="first")
        return dict(zip(table["cik"], table["ticker"]))

    # ----------------------------------------------------------- profile
    def submissions(self, cik: Any) -> Dict[str, Any]:
        """Raw ``submissions`` document for one company."""
        return self.http.get_json(f"{_DATA_URL}/submissions/CIK{normalize_cik(cik)}.json", max_age=self.max_age)

    def filings(
        self,
        cik: Any,
        forms: Optional[Iterable[str]] = None,
        start: Optional[Any] = None,
        end: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Every filing a company made, newest first: what was filed, and when the public could read it.

        Parameters
        ----------
        cik : str or int
            Company CIK (dead companies included).
        forms : iterable of str, optional
            Form types to keep, for example ``["8-K"]`` or ``["10-K", "10-Q"]``. Amendments (``"8-K/A"``)
            are separate types.
        start, end : date-like, optional
            Keep filings made on or between these dates. Older pages of the filing list are only
            downloaded when ``start`` reaches into them.

        Returns
        -------
        pd.DataFrame
            Columns ``accession``, ``form``, ``filed`` (the filing date), ``accepted`` (the time EDGAR
            accepted the filing, US Eastern time, without a time zone: the filing became public then,
            and one accepted after 16:00 can only be traded on the next session), ``report_date``,
            ``items`` (the item numbers of an 8-K, comma separated: ``"2.02"`` is an earnings release)
            and ``primary_document``.
        """
        first = None if start is None else _ts(start)
        last = None if end is None else _ts(end)
        block = (self.submissions(cik).get("filings") or {})
        pages: List[Mapping[str, Any]] = [block.get("recent") or {}]
        for extra in block.get("files") or []:
            name, newest = extra.get("name"), extra.get("filingTo")
            if not name:
                continue
            if first is not None and newest and pd.Timestamp(newest) < first:
                continue
            pages.append(self.http.get_json(f"{_DATA_URL}/submissions/{name}", max_age=self.max_age))
        columns = {"accession": "accessionNumber", "form": "form", "filed": "filingDate", "accepted": "acceptanceDateTime",
                   "report_date": "reportDate", "items": "items", "primary_document": "primaryDocument"}
        frames = []
        for page in pages:
            n = len(page.get("accessionNumber") or [])
            if n:
                frames.append(pd.DataFrame({out: (page.get(key) or [None] * n) for out, key in columns.items()}))
        if not frames:
            return pd.DataFrame(columns=list(columns))
        table = pd.concat(frames, ignore_index=True).drop_duplicates("accession")
        table["filed"] = pd.to_datetime(table["filed"], errors="coerce")
        accepted = pd.to_datetime(table["accepted"], errors="coerce", utc=True)
        table["accepted"] = accepted.dt.tz_convert("America/New_York").dt.tz_localize(None)
        table["report_date"] = pd.to_datetime(table["report_date"].replace("", None), errors="coerce")
        table["items"] = table["items"].fillna("").astype(str)
        table["form"] = table["form"].astype(str)
        if forms is not None:
            table = table[table["form"].isin({str(f) for f in forms})]
        if first is not None:
            table = table[table["filed"] >= first]
        if last is not None:
            table = table[table["filed"] <= last]
        return table.sort_values(["filed", "accepted"], ascending=False, kind="mergesort").reset_index(drop=True)

    def company_profiles(
        self, ids: Iterable[Hashable], universe: Optional[PointInTimeUniverse] = None
    ) -> pd.DataFrame:
        """
        Name, SIC code, listing status and fiscal year end per company.

        Returns one row per id (index: the ids as given). ``sic`` is the code
        on file today. ``tickers`` is empty for companies no longer listed.
        """
        ciks = self.resolve_ciks(ids, universe=universe)
        rows: List[Dict[str, Any]] = []
        for label, cik in ciks.items():
            row: Dict[str, Any] = {"id": label, "cik": cik}
            if isinstance(cik, str):
                try:
                    doc = self.submissions(cik)
                except DataNotFoundError:
                    doc = {}
                sic = str(doc.get("sic") or "").strip()
                recent = (doc.get("filings") or {}).get("recent") or {}
                filed = recent.get("filingDate") or []
                row.update(
                    name=doc.get("name"),
                    sic=int(sic) if sic.isdigit() else np.nan,
                    sic_description=doc.get("sicDescription") or None,
                    tickers="|".join(doc.get("tickers") or []),
                    exchanges="|".join(str(x) for x in (doc.get("exchanges") or []) if x),
                    entity_type=doc.get("entityType") or None,
                    category=doc.get("category") or None,
                    fiscal_year_end=doc.get("fiscalYearEnd") or None,
                    state_of_incorporation=doc.get("stateOfIncorporation") or None,
                    former_names="|".join(str(f.get("name")) for f in (doc.get("formerNames") or []) if f.get("name")),
                    last_filing=max(filed) if filed else None,
                )
            rows.append(row)
        columns = ["cik", "name", "sic", "sic_description", "tickers", "exchanges", "entity_type", "category",
                   "fiscal_year_end", "state_of_incorporation", "former_names", "last_filing"]
        frame = pd.DataFrame(rows, columns=None if rows else ["id"]).set_index("id").reindex(columns=columns)
        frame["last_filing"] = pd.to_datetime(frame["last_filing"], errors="coerce")
        frame.index.name = "id"
        return frame

    def sic_codes(self, ids: Iterable[Hashable], universe: Optional[PointInTimeUniverse] = None) -> pd.Series:
        """
        SIC industry code per id (NaN when unknown).

        The code is the one on file today, for live and dead companies alike.
        Codes change rarely, but this is not a historical record.
        """
        codes = self.company_profiles(ids, universe=universe)["sic"].astype(float).rename("sic")
        codes.attrs["point_in_time"] = False
        return codes

    # ------------------------------------------------------ fundamentals
    def _facts_url(self, cik: Any) -> str:
        return f"{_DATA_URL}/api/xbrl/companyfacts/CIK{normalize_cik(cik)}.json"

    def _facts_max_age(self, cik: Any) -> Optional[float]:
        """
        How old the stored facts of a company may be: ``None`` (any age) when it has filed nothing since.

        The facts are several megabytes a company and change with its next report, four to eight times a year. The
        filing list is a small file that a daily run reads anyway. A copy made three days or more after the last
        filing with financial data holds everything there is.
        """
        path = self.http.cache_path(self._facts_url(cik))
        if path is None or not path.is_file():
            return self.max_age
        stored = path.stat().st_mtime
        if time.time() - stored <= self.max_age:
            return self.max_age
        try:
            recent = (self.submissions(cik).get("filings") or {}).get("recent") or {}
        except DataSourceError:
            return self.max_age
        filed, xbrl = recent.get("filingDate") or [], recent.get("isXBRL") or []
        dates = [day for i, day in enumerate(filed) if day and (len(xbrl) != len(filed) or xbrl[i])]
        if not dates:
            return self.max_age
        return None if pd.Timestamp(max(dates)).timestamp() + 3 * 86400.0 <= stored else self.max_age

    def from_facts(
        self,
        cik: Any,
        function: Callable[[pd.DataFrame], pd.DataFrame],
        tags: Optional[Iterable[str]] = None,
        key: Any = (),
    ) -> pd.DataFrame:
        """
        ``function(self.company_facts(cik, tags))``, kept on disk until the company files again.

        Reading the facts of 600 companies takes ten minutes, and on most days none of them has changed. ``key`` holds
        the settings ``function`` depends on (its name is added). A stored result is used only when the facts file,
        the settings and the source code of this module and of ``function`` are the same; without a cache every call
        computes.
        """
        number = normalize_cik(cik)
        wanted = None if tags is None else sorted(set(tags))
        path = self.http.cache_path(self._facts_url(number))
        if path is None:
            return function(self.company_facts(number, tags=wanted))
        max_age = self._facts_max_age(number)
        if not self.http._is_fresh(path, max_age):
            self.http.get(self._facts_url(number), max_age=max_age)
        name = getattr(function, "__name__", "result")
        settings = hashlib.sha1(repr((name, key, wanted)).encode("utf-8")).hexdigest()[:12]
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size, _source_digest(function), pd.__version__)
        store = path.parent.parent / "edgar_derived" / f"CIK{number}_{name}_{settings}.pkl"
        try:
            with open(store, "rb") as handle:
                saved = pickle.load(handle)
            if saved["stamp"] == stamp:
                return saved["result"]
        except Exception:  # none yet, half written, or of another version: work it out
            pass
        result = function(self.company_facts(number, tags=wanted))
        try:
            store.parent.mkdir(parents=True, exist_ok=True)
            temporary = store.with_name(f".{store.name}.{os.getpid()}.tmp")
            with open(temporary, "wb") as handle:
                pickle.dump({"stamp": stamp, "result": result}, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, store)
        except OSError:
            pass                                                   # a full disk costs time, not the result
        return result

    def company_facts(self, cik: Any, tags: Optional[Iterable[str]] = None) -> pd.DataFrame:
        """
        Every XBRL fact a company reported, one row per (fact, filing).

        Parameters
        ----------
        cik : str or int
            Company CIK.
        tags : iterable of str, optional
            ``"taxonomy:Tag"`` keys to keep; ``None`` keeps all.

        Returns
        -------
        pd.DataFrame
            Columns ``key`` (``taxonomy:Tag``), ``unit``, ``start`` (NaT for
            balance-sheet items), ``end``, ``val``, ``accn``, ``fy``, ``fp``,
            ``form``, ``filed``, ``frame``. Note that ``fy``/``fp`` describe
            the *filing*, not the fact: a 2020 10-K reports 2019 figures with
            ``fy=2020``. Use ``start``/``end`` to identify the period.
        """
        payload = self.http.get_json(self._facts_url(cik), max_age=self._facts_max_age(cik))
        return _flatten_facts(payload, set(tags) if tags is not None else None)

    def fundamentals(
        self,
        ids: Iterable[Hashable],
        dates: Iterable[Any],
        fields: Optional[Iterable[str]] = None,
        concepts: Optional[Mapping[str, FundamentalConcept]] = None,
        forms: Optional[Sequence[str]] = FUNDAMENTAL_FORMS,
        availability_lag: int = 1,
        max_staleness_days: Optional[int] = 456,
        period_end_for: Sequence[str] = (),
        progress: bool = False,
        universe: Optional[PointInTimeUniverse] = None,
        filed_for: Sequence[str] = (),
    ) -> pd.DataFrame:
        """
        Point-in-time fundamentals as a ``(date, ticker)`` panel.

        Each cell is the latest figure that had been filed with the SEC (plus
        ``availability_lag`` business days) on that date. See
        :func:`point_in_time_fundamentals` and :func:`fundamentals_as_of` for
        the rules.

        Parameters
        ----------
        ids : iterable
            Tickers and/or CIKs. CIKs work for dead companies; tickers only
            resolve for companies listed today (unless ``universe`` carries CIKs).
        dates : iterable of dates
            Dates to evaluate, typically the trading calendar of the prices.

        Returns
        -------
        pd.DataFrame
            ``attrs["unresolved"]`` lists ids with no CIK and
            ``attrs["no_xbrl"]`` ids with no XBRL data; both are absent from
            the panel rather than filled with anything.
        """
        chosen = _resolve_concepts(fields, concepts)
        tags = {tag for c in chosen for tag in c.tags}
        names = [c.name for c in chosen]
        index = _ns_index(list(dates) if not isinstance(dates, (pd.Index, pd.Series, np.ndarray)) else dates)
        index = index.unique().sort_values()
        ciks = self.resolve_ciks(ids, universe=universe)

        iterator: Iterable[Tuple[Any, Any]] = ciks.items()
        if progress:
            from tqdm import tqdm

            iterator = tqdm(list(iterator), desc="EDGAR fundamentals")

        pieces: List[pd.DataFrame] = []
        unresolved: List[str] = []
        no_xbrl: List[str] = []
        for label, cik in iterator:
            if not isinstance(cik, str):
                unresolved.append(str(label))
                continue

            def fundamental_events(facts: pd.DataFrame) -> pd.DataFrame:
                return point_in_time_fundamentals(
                    facts, fields=names, concepts=concepts, forms=forms, availability_lag=availability_lag
                )

            try:
                events = self.from_facts(
                    cik, fundamental_events, tags=tags,
                    key=(tuple(chosen), None if forms is None else tuple(forms), int(availability_lag)),
                )
            except DataNotFoundError:
                no_xbrl.append(str(label))
                continue
            if events.empty:
                no_xbrl.append(str(label))
                continue
            table = fundamentals_as_of(
                events, index, max_staleness_days=max_staleness_days, period_end_for=period_end_for, filed_for=filed_for
            )
            table = table.reindex(columns=[*names, *[c for c in table.columns if c not in names]])
            table = table.dropna(how="all", subset=names)
            if table.empty:
                continue
            table.index = pd.MultiIndex.from_product([table.index, [str(label)]], names=["date", "ticker"])
            pieces.append(table)

        if pieces:
            panel = pd.concat(pieces).sort_index()
        else:
            panel = pd.DataFrame(
                index=pd.MultiIndex.from_arrays([pd.DatetimeIndex([]), []], names=["date", "ticker"]),
                columns=names, dtype=float,
            )
        panel.attrs["unresolved"] = SharedList(unresolved)
        panel.attrs["no_xbrl"] = SharedList(no_xbrl)
        if unresolved:
            warnings.warn(
                f"{len(unresolved)} id(s) have no CIK in the SEC's current ticker list and get no fundamentals: "
                f"{', '.join(unresolved[:10])}{' ...' if len(unresolved) > 10 else ''}. Tickers of delisted "
                "companies are not in that list; pass their CIK instead.",
                UserWarning,
                stacklevel=2,
            )
        return panel

    # ------------------------------------------------------ filing index
    def quarterly_index(self, year: int, quarter: int) -> pd.DataFrame:
        """
        Annual/quarterly reports and delisting notices filed in one calendar quarter.

        Parsed from the EDGAR ``full-index``. Only the form types needed to
        track who was reporting (:data:`PERIODIC_FORMS`,
        :data:`DEREGISTRATION_FORMS`, :data:`DELISTING_FORMS` and their
        amendments) are kept, and that filtered table is what gets cached.
        """
        if quarter not in (1, 2, 3, 4):
            raise ValueError("quarter must be 1, 2, 3 or 4.")
        quarter_end = pd.Timestamp(year=int(year), month=3 * quarter, day=1) + pd.offsets.MonthEnd(0)
        today = pd.Timestamp(_dt.date.today())
        finished = today > quarter_end + pd.Timedelta(days=5)

        store: Optional[Path] = None
        if self.http.cache_dir is not None:
            store = self.http.cache_dir / "edgar_full_index" / f"{int(year)}Q{quarter}.csv.gz"
            if store.is_file():
                age = (_dt.datetime.now().timestamp() - store.stat().st_mtime)
                if finished or age <= self.max_age:
                    cached = pd.read_csv(store, dtype=str, keep_default_na=False)
                    cached["date"] = _ns_series(cached["date"].to_numpy()).to_numpy()
                    return cached[_INDEX_COLUMNS]

        url = f"{_WWW_URL}/Archives/edgar/full-index/{int(year)}/QTR{quarter}/master.idx"
        text = self.http.get_text(url, encoding="latin-1", cache=False)
        table = _parse_master_index(text)
        wanted = set(PERIODIC_FORMS) | set(DEREGISTRATION_FORMS) | set(DELISTING_FORMS)
        table = table[_base_form(table["form"]).isin(wanted)].reset_index(drop=True)

        if store is not None:
            store.parent.mkdir(parents=True, exist_ok=True)
            tmp = store.with_name(store.name + f".{os.getpid()}.tmp")
            table.to_csv(tmp, index=False, compression="gzip")
            os.replace(tmp, store)
        return table

    def filing_history(self, start: Any, end: Optional[Any] = None, progress: bool = False) -> pd.DataFrame:
        """
        All annual/quarterly reports and delisting notices filed between two dates.

        One index file (several MB) is downloaded per calendar quarter the
        first time; later calls read the cache. Feed the result to
        :func:`filer_universe`.
        """
        first = _ts(start)
        last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
        if first > last:
            raise ValueError("start must not be after end.")
        quarters = pd.period_range(first, last, freq="Q")
        iterator: Iterable[pd.Period] = quarters
        if progress:
            from tqdm import tqdm

            iterator = tqdm(list(quarters), desc="EDGAR filing index")
        pieces = []
        for period in iterator:
            try:
                pieces.append(self.quarterly_index(period.year, period.quarter))
            except DataNotFoundError:
                continue  # the index of a quarter that has only just begun may not exist yet
        if not pieces:
            return pd.DataFrame(columns=_INDEX_COLUMNS)
        history = pd.concat(pieces, ignore_index=True)
        history = history[(history["date"] >= first) & (history["date"] <= last)]
        return history.sort_values(["date", "cik"], kind="mergesort").reset_index(drop=True)

    def filer_universe(
        self, start: Any, end: Optional[Any] = None, max_gap_days: int = 400, progress: bool = False
    ) -> PointInTimeUniverse:
        """
        Convenience wrapper: download the filing history and build :func:`filer_universe`.

        ``start`` should be about ``max_gap_days`` earlier than the first date
        you intend to use, so that companies already reporting at that date
        are recognised as members.
        """
        last = _ts(end) if end is not None else pd.Timestamp(_dt.date.today())
        history = self.filing_history(start, last, progress=progress)
        universe = filer_universe(history, max_gap_days=max_gap_days, known_through=last)
        # Membership is only reliable once a full look-back window of filings has been seen.
        universe.known_from = _ts(start) + pd.Timedelta(days=int(max_gap_days))
        return universe


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------


_SOURCE_DIGESTS: Dict[str, str] = {}


def _source_digest(function: Callable[..., Any]) -> str:
    """A mark of the code a stored result came from: this module and the one ``function`` is written in."""
    parts = []
    for file in (__file__, inspect.getsourcefile(inspect.unwrap(function)) or ""):
        if file not in _SOURCE_DIGESTS:
            try:
                _SOURCE_DIGESTS[file] = hashlib.sha1(Path(file).read_bytes()).hexdigest()
            except OSError:
                _SOURCE_DIGESTS[file] = ""
        parts.append(_SOURCE_DIGESTS[file])
    return "-".join(parts)


def _flatten_facts(payload: Mapping[str, Any], wanted: Optional[set] = None) -> pd.DataFrame:
    rows: List[Tuple[Any, ...]] = []
    for taxonomy, concepts in (payload.get("facts") or {}).items():
        for tag, body in (concepts or {}).items():
            key = f"{taxonomy}:{tag}"
            if wanted is not None and key not in wanted:
                continue
            for unit, items in ((body or {}).get("units") or {}).items():
                for item in items or []:
                    rows.append(
                        (key, unit, item.get("start"), item.get("end"), item.get("val"), item.get("accn"),
                         item.get("fy"), item.get("fp"), item.get("form"), item.get("filed"), item.get("frame"))
                    )
    frame = pd.DataFrame(rows, columns=_FACT_COLUMNS)
    for column in ("start", "end", "filed"):
        frame[column] = _ns_series(frame[column].to_numpy()).to_numpy() if len(frame) else pd.Series(dtype="datetime64[ns]")
    frame["val"] = pd.to_numeric(frame["val"], errors="coerce")
    return frame


def _parse_master_index(text: str) -> pd.DataFrame:
    """Parse an EDGAR ``master.idx`` file (``CIK|Company Name|Form Type|Date Filed|Filename``)."""
    marker = text.find("CIK|Company Name|Form Type|Date Filed|Filename")
    if marker < 0:
        raise DataSourceError("Unrecognised EDGAR index file: the column header line is missing.")
    body = text[marker:]
    lines = body.split("\n", 2)
    data = lines[2] if len(lines) > 2 and set(lines[1].strip()) <= {"-"} else body.split("\n", 1)[-1]
    table = pd.read_csv(
        io.StringIO(data), sep="|", header=None, names=_INDEX_COLUMNS, dtype=str, quoting=3,
        on_bad_lines="skip", keep_default_na=False,
    )
    table = table[table["cik"].str.strip().str.isdigit()].copy()
    table["cik"] = table["cik"].map(normalize_cik)
    table["form"] = table["form"].str.strip()
    table["name"] = table["name"].str.strip()
    table["date"] = _ns_series(table["date"].str.strip().to_numpy()).to_numpy()
    return table.dropna(subset=["date"]).reset_index(drop=True)
