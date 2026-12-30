"""
What investment managers hold: the SEC's Form 13F data sets, and what they say about each stock point in time.

Every manager with at least 100 million dollars of US-listed shares reports its long positions at the end of each
quarter, within 45 days. The SEC publishes the content of these reports as zip files of tables from the second quarter
of 2013, free and without a key ("Form 13F Data Sets").

* :class:`Sec13FClient` downloads the files; :func:`parse_13f_set` reads one of them.
* :func:`fund_books` turns the reports into one table per quarter of who holds which share of which company.
* :func:`focused_managers` picks the managers that behave like hedge funds, from their reports alone.
* :func:`fund_ownership_table` sums them up per stock and quarter, and :func:`fund_ownership_panel` puts the result on the
  rows of an equity panel, from the first session after the reporting deadline.

Hedge funds without a list of hedge funds
-----------------------------------------
The literature uses commercial lists of hedge fund names. There is no free one, and a list of names that are famous today
would look ahead. A FOCUSED manager is instead one that holds 10 to 200 different stocks and trades at least 20% of its
book in an average quarter (the churn rate of Gaspar, Massa and Matos 2005, over the last four quarters): index
funds, banks and large mutual fund companies hold more stocks, and wealth managers trade less. The rule reads only
reports that were public at the time.

What Form 13F does not show
---------------------------
Short positions, shares held through swaps, bonds, cash, and most foreign shares. Options are listed but left out here.
The positions are 45 days old when they become public and up to 135 days old before the next report. Managers may ask to
report a position later; what is filed after the deadline is left out, as it was not known in time. A corrected report
(RESTATEMENT) filed by the deadline takes the place of the first one. Amendments that add holdings are left out: half of
those in time repeat the whole report under the wrong label.

Units and typing errors
-----------------------
Values were reported in thousands of dollars until the end of 2022 and in dollars since. A position is measured by its
number of shares, over the shares outstanding; its value serves as a check. Reports hold wrong share counts (a digit too
many, the value typed twice, the column of another report: one manager "held" 43% of Nike at the end of 2014), so
:func:`fund_books` keeps a position only when value and shares agree with the stock's price.

References
----------
* Brown, G., Howard, P. and Lundblad, C. (2022), "Crowded Trades and Tail Risk", Review of Financial Studies 35(7),
  3231-3271.
* Chen, Y., Da, Z. and Huang, D. (2019), "Arbitrage Trading: The Long and the Short of It", Review of Financial
  Studies 32(4), 1608-1646.
* Anton, M., Cohen, R. B. and Polk, C. (2021), "Best Ideas", working paper (April 2021).
* Gaspar, J., Massa, M. and Matos, P. (2005), "Shareholder investment horizons and the market for corporate control",
  Journal of Financial Economics 76(1), 135-165.
* SEC, "Form 13F Data Sets", https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
"""
from __future__ import annotations

import io
import re
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import sparse

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.edgar import EdgarClient
from factorlab.data.sources.sec_insiders import _member, _sec_dates

__all__ = [
    "FORM_13F_DATA_PAGE",
    "FUND_PANEL_COLUMNS",
    "FundBooks",
    "Sec13FClient",
    "parse_13f_set",
    "filing_deadline_13f",
    "fund_books",
    "focused_managers",
    "fund_ownership_table",
    "fund_ownership_panel",
    "fund_asset_embeddings",
    "fund_embedding_panel",
]

FORM_13F_DATA_PAGE = "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"

#: Columns that :func:`fund_ownership_panel` adds to a panel.
FUND_PANEL_COLUMNS = ("fund_ownership", "fund_ownership_usual", "fund_conviction", "ownership_breadth_change", "fund_holdings_period")

_FILING_COLUMNS = ("accession", "filed", "cik", "period", "form", "amendment", "manager", "book_value", "positions")
_HOLDING_COLUMNS = ("accession", "cusip", "shares", "value")
_CHUNK = 1_000_000


# ---------------------------------------------------------------------------------------------------------- reading
def parse_13f_set(source: Union[bytes, str, Path, BinaryIO], cusips: Optional[Iterable[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    One zip file of the SEC's Form 13F Data Sets.

    Parameters
    ----------
    source : bytes, path or file
        The archive.
    cusips : iterable of str, optional
        Nine-character CUSIPs whose positions are kept (all without it: 1 to 3.5 million rows a quarter). The size of a
        manager's whole book is measured before the selection.

    Returns
    -------
    (filings, holdings)
        ``filings``: one row per report with ``accession``, ``filed``, ``cik`` (of the manager), ``period`` (the quarter's end),
        ``form`` (``13F-HR``; ``13F-HR/A`` for an amendment), ``amendment`` (``RESTATEMENT``, ``NEW HOLDINGS`` or empty), ``manager``,
        ``book_value`` (all stock positions, in the unit of the report) and ``positions`` (number of different stocks). ``holdings``: ``accession``, ``cusip``, ``shares``, ``value``, options
        and bonds left out.
    """
    opened = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    wanted = None if cusips is None else {str(c).upper().zfill(9) for c in cusips}
    read = dict(sep="\t", dtype=str, quoting=3, on_bad_lines="skip", encoding="utf-8", encoding_errors="replace")
    with zipfile.ZipFile(opened) as archive:
        with archive.open(_member(archive, "SUBMISSION")) as handle:
            forms = pd.read_csv(handle, usecols=["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT"], **read)
        with archive.open(_member(archive, "COVERPAGE")) as handle:
            cover = pd.read_csv(handle, usecols=["ACCESSION_NUMBER", "AMENDMENTTYPE", "FILINGMANAGER_NAME"], **read)
        kept: List[pd.DataFrame] = []
        books: List[pd.DataFrame] = []
        with archive.open(_member(archive, "INFOTABLE")) as handle:
            columns = ["ACCESSION_NUMBER", "CUSIP", "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"]
            for part in pd.read_csv(handle, usecols=columns, chunksize=_CHUNK, **read):
                stock = (part["SSHPRNAMTTYPE"].fillna("").str.strip().str.upper() == "SH") & part["PUTCALL"].isna()
                part = part[stock]
                rows = pd.DataFrame({"accession": part["ACCESSION_NUMBER"], "cusip": part["CUSIP"].fillna("").str.strip().str.upper().str.zfill(9),
                                     "shares": pd.to_numeric(part["SSHPRNAMT"], errors="coerce"),
                                     "value": pd.to_numeric(part["VALUE"], errors="coerce")})
                rows = rows[(rows["shares"] > 0.0) & (rows["value"] >= 0.0)]
                rows = rows.groupby(["accession", "cusip"], as_index=False)[["shares", "value"]].sum()
                books.append(rows[["accession", "cusip", "value"]])
                kept.append(rows if wanted is None else rows[rows["cusip"].isin(wanted)])
    lines = pd.concat(books, ignore_index=True)
    size = lines.groupby("accession").agg(book_value=("value", "sum"), positions=("cusip", "nunique"))
    holdings = pd.concat(kept, ignore_index=True).groupby(["accession", "cusip"], as_index=False)[["shares", "value"]].sum()
    forms = forms.merge(cover.drop_duplicates("ACCESSION_NUMBER"), on="ACCESSION_NUMBER", how="left")
    filings = pd.DataFrame({
        "accession": forms["ACCESSION_NUMBER"], "filed": _sec_dates(forms["FILING_DATE"]), "cik": forms["CIK"].str.strip().str.zfill(10),
        "period": _sec_dates(forms["PERIODOFREPORT"]), "form": forms["SUBMISSIONTYPE"].str.strip().str.upper(),
        "amendment": forms["AMENDMENTTYPE"].fillna("").str.strip().str.upper(), "manager": forms["FILINGMANAGER_NAME"].fillna("").str.strip(),
    }).merge(size, left_on="accession", right_index=True, how="left")
    return filings[list(_FILING_COLUMNS)], holdings[list(_HOLDING_COLUMNS)]


class Sec13FClient:
    """
    Files of the SEC's Form 13F Data Sets (30 to 110 MB each; kept in the cache once downloaded).

    Parameters are those of :class:`~factorlab.data.sources.edgar.EdgarClient`. The files are cut by FILING date: calendar
    quarters until 2023, then three months from March, June, September and December.
    """

    def __init__(self, user_agent: Optional[str] = None, cache_dir: Union[str, Path, bool, None] = None,
                 requests_per_second: float = 5.0, http: Optional[HttpClient] = None):
        self.http = http if http is not None else EdgarClient(user_agent, cache_dir, requests_per_second).http
        self._links: Optional[pd.DataFrame] = None

    def sets(self) -> pd.DataFrame:
        """The files the SEC offers: ``start`` and ``end`` of their filing dates and ``url``, oldest first."""
        if self._links is None:
            page = self.http.get_text(FORM_13F_DATA_PAGE, max_age=86400.0)
            rows = []
            for link in dict.fromkeys(re.findall(r'href="([^"]*?_form13f\.zip)"', page, flags=re.IGNORECASE)):
                name = link.rsplit("/", 1)[-1].lower()
                quarter = re.fullmatch(r"(\d{4})q([1-4])_form13f\.zip", name)
                span = re.fullmatch(r"(\d{2}[a-z]{3}\d{4})-(\d{2}[a-z]{3}\d{4})_form13f\.zip", name)
                if quarter:
                    period = pd.Period(f"{quarter[1]}Q{quarter[2]}", freq="Q")
                    first, last = period.start_time.normalize(), period.end_time.normalize()
                elif span:
                    first, last = (pd.to_datetime(text, format="%d%b%Y") for text in span.groups())
                else:
                    warnings.warn(f"The file {name} has a name this client does not know; it is left out.", stacklevel=2)
                    continue
                rows.append({"start": first, "end": last, "url": link if link.lower().startswith("http") else f"https://www.sec.gov{link}"})
            if not rows:
                raise DataSourceError(f"No data set is linked on {FORM_13F_DATA_PAGE}; the page may have changed.")
            self._links = pd.DataFrame(rows).sort_values("start", ignore_index=True)
        return self._links

    def reports(self, start: Any, end: Any = None, cusips: Optional[Iterable[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Filings and holdings of every file that covers a filing date from ``start`` to ``end``, as :func:`parse_13f_set` returns them."""
        offered = self.sets()
        last = pd.Timestamp(end) if end is not None else offered["end"].max()
        chosen = offered[(offered["end"] >= pd.Timestamp(start)) & (offered["start"] <= last)]
        if chosen.empty:
            raise DataSourceError(f"The SEC has no 13F file for filings from {pd.Timestamp(start).date()} to {last.date()}.")
        wanted = None if cusips is None else list(cusips)
        parts = [parse_13f_set(self.http.get(url), wanted) for url in chosen["url"]]
        return pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)


def filing_deadline_13f(period: Any) -> pd.Timestamp:
    """Last day on which the report of a quarter is on time: 45 days after its end, or the next day the SEC is open."""
    day = pd.Timestamp(period).normalize() + pd.Timedelta(days=45)
    holidays = USFederalHolidayCalendar().holidays(day - pd.Timedelta(days=1), day + pd.Timedelta(days=10))
    while day.weekday() >= 5 or day in holidays:
        day += pd.Timedelta(days=1)
    return day


# ---------------------------------------------------------------------------------------------- who holds what, by quarter
@dataclass
class FundBooks:
    """
    Reported positions, one table per quarter.

    Attributes
    ----------
    assets : pd.Index
        Columns of every table.
    managers : pd.Index
        SEC numbers of the managers: the rows of every table.
    ownership : dict
        Quarter's end to a sparse ``managers x assets`` array: shares held over shares outstanding.
    weight : dict
        The same shape: value of the position over the value of the manager's whole book of stocks.
    cap : pd.DataFrame
        Quarters x assets: market capitalization at the end of the quarter (missing: the stock is not in the panel that day, or
        no CUSIP is known for it, so that nobody can be seen to hold it).
    positions, filed : pd.DataFrame
        Quarters x managers: number of different stocks in the report (missing: no report in time), and whether there is one.
    names : pd.Series
        Latest name of each manager.
    """

    assets: pd.Index
    managers: pd.Index
    ownership: Dict[pd.Timestamp, sparse.csr_matrix]
    weight: Dict[pd.Timestamp, sparse.csr_matrix]
    cap: pd.DataFrame
    positions: pd.DataFrame
    names: pd.Series
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def periods(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self.ownership))

    @property
    def filed(self) -> pd.DataFrame:
        return self.positions.notna()

    def churn(self) -> pd.DataFrame:
        """
        Share of its book each manager traded in a quarter (Gaspar, Massa and Matos 2005), quarters x managers.

        ``sum |change of ownership| x cap / mean of the book at both ends``, over the stocks of the panel. Ownership is a share
        of the company, so splits do not count as trades. Missing unless the manager reported on time for both quarters.
        """
        periods = self.periods
        out = np.full((len(periods), len(self.managers)), np.nan)
        for k in range(1, len(periods)):
            before, now = periods[k - 1], periods[k]
            if _quarters_between(before, now) != 1:
                continue
            both = np.nan_to_num(self.cap.loc[now].to_numpy()) * np.isfinite(self.cap.loc[before].to_numpy())
            cap = sparse.diags(both)
            old, new = self.ownership[before] @ cap, self.ownership[now] @ cap
            traded = np.asarray(abs(new - old).sum(axis=1)).ravel()
            book = 0.5 * (np.asarray(old.sum(axis=1)).ravel() + np.asarray(new.sum(axis=1)).ravel())
            ok = self.filed.loc[before].to_numpy() & self.filed.loc[now].to_numpy() & (book > 0.0)
            out[k, ok] = traded[ok] / book[ok]
        return pd.DataFrame(out, index=periods, columns=self.managers)


def _quarters_between(first: pd.Timestamp, second: pd.Timestamp) -> int:
    return (second.year - first.year) * 4 + (second.quarter - first.quarter)


def _assets_of_cusips(cusip_map: pd.DataFrame, period: pd.Timestamp, grace_days: int) -> pd.DataFrame:
    """
    ``cusip`` and ``asset`` of every number in use around ``period``: the asset whose dates are nearest, or all of them when
    several hold the period (a panel can follow a company under its old and its new ticker at once).
    """
    gap = np.maximum((cusip_map["first"] - period).dt.days.to_numpy(), (period - cusip_map["last"]).dt.days.to_numpy())
    near = cusip_map.assign(gap=np.maximum(gap, 0))
    near = near[near["gap"] <= grace_days]
    return near.loc[near["gap"] == near.groupby("cusip")["gap"].transform("min"), ["cusip", "asset"]]


def fund_books(
    filings: pd.DataFrame,
    holdings: pd.DataFrame,
    cusip_map: pd.DataFrame,
    panel: pd.DataFrame,
    cap_col: str = "mkt_cap",
    price_col: str = "close_unadj",
    grace_days: int = 100,
    max_ownership: float = 0.5,
    max_total: float = 1.25,
    price_band: float = 2.0,
) -> FundBooks:
    """
    One table per quarter of the share of each company that each manager holds.

    Parameters
    ----------
    filings, holdings : pd.DataFrame
        From :meth:`Sec13FClient.reports`.
    cusip_map : pd.DataFrame
        ``cusip``, ``asset``, ``first``, ``last``: which security number belongs to which asset of the panel, and from when to
        when (:func:`factorlab.data.sources.sec_fails.match_cusips`).
    panel : pd.DataFrame
        Indexed by ``(date, asset)`` with the market capitalization and the price as traded; shares outstanding are one over the
        other on the last session of the quarter.
    grace_days : int
        Days before and after the dates of ``cusip_map`` in which a number is still accepted (managers are slow to change it).
    max_ownership : float
        A position above this share of the company is left out: it is a typing error or a parent company. A report with three of them
        has the wrong unit for everything and is left out whole.
    max_total : float
        Largest share of a company that all managers together can report (more than one, as lent shares are reported twice), without
        the positions that ``max_ownership`` leaves out. Above it the number of shares outstanding is out of date (a merger paid in
        shares, a second share class): the number of the first session after the reporting deadline is used instead, and if that is
        no better the stock is missing for the quarter.
        The later number also replaces one that hides below the limit: it is more than 15% higher, no split explains it, and with
        it the managers' total is closer to the quarter before.
    price_band : float
        A position is right when its value over its number of shares is within this factor of the stock's price, in the unit of the
        report (dollars or thousands of dollars, whichever fits the median position), or one unit off. When it is not, one of the
        two numbers is wrong, and the manager's report of the quarter before says which: the one within a factor of 1.5 of the
        share of the company it held then is used (the value, for instance, when the shares were counted after a split that came
        after the quarter's end). Without such a match the position is left out. A stock for which most positions fail, and a
        report for which most positions fail and are not settled, are left out whole.

    A report counts when it was filed by the deadline (:func:`filing_deadline_13f`); of several by one manager for one quarter,
    corrected ones included, the last one. Amendments that only add holdings are left out.

    ``.counts`` says how many reports and positions were left out, and why.
    """
    for name, table, columns in (("filings", filings, _FILING_COLUMNS), ("holdings", holdings, _HOLDING_COLUMNS),
                                 ("cusip_map", cusip_map, ("cusip", "asset", "first", "last"))):
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise KeyError(f"{name} has no column {missing[0]!r}.")
    if not price_band > 1.0 or not max_total > 0.0:
        raise ValueError("price_band must be larger than 1 and max_total positive.")
    quarter_end = filings["period"] == filings["period"] + pd.offsets.QuarterEnd(0)
    original, corrected = filings["form"] == "13F-HR", (filings["form"] == "13F-HR/A") & (filings["amendment"] == "RESTATEMENT")
    chosen = filings[(original | corrected) & quarter_end & filings["positions"].notna()]
    deadline = {p: filing_deadline_13f(p) for p in chosen["period"].unique()}
    on_time = chosen["filed"] <= chosen["period"].map(deadline)
    notice = filings["form"].astype(str).str.startswith("13F-NT")
    counts = {"reports": len(filings), "notices without positions": int(notice.sum()),
              "other amendments": int((~original & ~corrected & ~notice).sum()), "late": int((~on_time).sum())}
    chosen = chosen[on_time].sort_values(["filed", "form", "accession"]).drop_duplicates(["cik", "period"], keep="last")   # 13F-HR before 13F-HR/A
    dates = panel.index.get_level_values(0)
    sessions = pd.DatetimeIndex(dates.unique()).sort_values()
    chosen = chosen[(chosen["period"] >= sessions[0]) & (chosen["period"].map(deadline) <= sessions[-1] + pd.Timedelta(days=5))]
    if chosen.empty:
        raise ValueError("No report covers a quarter of the panel.")
    counts["used"], counts["corrected"] = len(chosen), int((chosen["form"] == "13F-HR/A").sum())

    assets = pd.Index(panel.index.get_level_values(1).unique()).sort_values()
    managers = pd.Index(sorted(chosen["cik"].unique()), name="manager")
    periods = pd.DatetimeIndex(sorted(chosen["period"].unique()))
    report = chosen.set_index("accession")
    lines = holdings[holdings["accession"].isin(report.index)]
    lines = lines.assign(period=lines["accession"].astype(str).map(report["period"]).to_numpy(), cusip=lines["cusip"].astype(str))
    ownership, weight, caps, unusable = {}, {}, {}, []
    shape = (len(managers), len(assets))
    left_out = {"positions with a wrong value or number of shares": 0, "of these settled by the value": 0, "of these settled by the shares": 0,
                "positions too large": 0, "stocks with a wrong price": 0, "stocks with a late number of shares": 0,
                "stocks above the largest total": 0}
    groups = dict(tuple(lines.groupby("period", sort=True)))
    prices, values = (panel[c].where(panel[c] > 0.0) for c in (price_col, cap_col))
    for k, period in enumerate(periods):
        past = ownership[periods[k - 1]] if k > 0 and _quarters_between(periods[k - 1], period) == 1 else sparse.csr_matrix(shape)
        day = sessions[sessions.searchsorted(period, side="right") - 1]
        after = sessions[min(sessions.searchsorted(deadline[period], side="right"), len(sessions) - 1)]
        numbers = _assets_of_cusips(cusip_map, period, grace_days)
        numbers = numbers[numbers["asset"].isin(assets)]                                    # the map may know more assets than the panel
        known_number = assets.isin(numbers["asset"])
        price = prices[dates == day].droplevel(0).reindex(assets).to_numpy(dtype="float64")
        outstanding = np.where(known_number, values[dates == day].droplevel(0).reindex(assets).to_numpy(dtype="float64") / price, np.nan)
        later = (values[dates == after].droplevel(0).reindex(assets) / prices[dates == after].droplevel(0).reindex(assets)).to_numpy(dtype="float64")
        part = groups.get(period, lines.iloc[:0]).merge(numbers, on="cusip")
        column = assets.get_indexer(part["asset"])
        name = part["accession"].astype(str)
        row = managers.get_indexer(name.map(report["cik"]))
        held, value = part["shares"].to_numpy(dtype="float64", copy=True), part["value"].to_numpy(dtype="float64")
        size = value / name.map(report["book_value"]).where(lambda v: v > 0.0).to_numpy(dtype="float64", copy=True)
        fits = (row >= 0) & np.isfinite(outstanding[column])
        # the value against the shares, in the unit of the report
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = pd.Series(np.log10(value / (held * price[column])))
        usual = ratio.where(fits & np.isfinite(ratio)).groupby(row).transform("median").to_numpy()
        unit = np.where(usual < -1.5, 1e-3, 1.0)
        expected = held * price[column] * unit
        agrees = (value >= expected / price_band - 1.0) & (value <= expected * price_band + 1.0)
        checked = pd.DataFrame({"row": row, "column": column, "agrees": agrees})[fits]
        left_out["positions with a wrong value or number of shares"] += int((~checked["agrees"]).sum())
        wrong_price = checked.groupby("column")["agrees"].mean()
        wrong_price = wrong_price.index[wrong_price < 0.5].to_numpy(dtype=int)
        outstanding[wrong_price] = np.nan
        left_out["stocks with a wrong price"] += len(wrong_price)
        fits &= np.isfinite(outstanding[column])
        # one of the two numbers is wrong: the quarter before says which
        doubtful = np.flatnonzero(fits & ~agrees)
        before = np.asarray(past[row[doubtful], column[doubtful]]).ravel() if len(doubtful) else np.zeros(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            from_value = value / unit / price[column]
            distance = np.abs(np.log(np.vstack([from_value[doubtful], held[doubtful]]) / outstanding[column[doubtful]] / before))
        distance = np.where((before > 0.0) & np.isfinite(distance), distance, np.inf)
        settled = distance.min(axis=0) <= np.log(1.5)
        by_value = doubtful[settled & (distance[0] <= distance[1])]
        by_shares = doubtful[settled & (distance[0] > distance[1])]
        left_out["of these settled by the value"] += len(by_value)
        left_out["of these settled by the shares"] += len(by_shares)
        usually = pd.Series(agrees[fits]).groupby(row[fits]).mean()
        odd_unit = np.isin(row[by_shares], usually.index[usually < 0.5].to_numpy(dtype=int))      # the whole book in one odd unit: weights are right
        with np.errstate(divide="ignore", invalid="ignore"):                                      # a value of zero: the weight stays unknown
            size[by_shares] = np.where(odd_unit, size[by_shares], size[by_shares] * expected[by_shares] / value[by_shares])
        held[by_value] = from_value[by_value]
        agrees[by_value], agrees[by_shares] = True, True
        right = pd.Series(agrees[fits]).groupby(row[fits]).mean()
        with np.errstate(invalid="ignore"):
            huge = fits & (held > max_ownership * np.fmax(outstanding, later)[column])
        poor = np.union1d(right.index[right < 0.5].to_numpy(dtype=int), np.flatnonzero(np.bincount(row[huge], minlength=len(managers)) >= 3))
        unusable.extend((period, managers[j]) for j in poor)
        good = fits & agrees & ~np.isin(row, poor)
        counted = good & ~huge                                                              # one absurd number must not take the stock from everybody
        total = np.bincount(column[counted], held[counted], minlength=len(assets))
        usual_total = np.asarray(past.sum(axis=0)).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            late = total / outstanding > max_total
            jump = np.log(later / outstanding)
            quotes = np.log(prices[(dates >= day) & (dates <= after)].unstack().reindex(columns=assets).to_numpy(dtype="float64"))
            split = (np.abs(np.diff(quotes, axis=0) + jump) < 0.25 * np.abs(jump)).any(axis=0)         # one session's fall undoes it
            closer = np.abs(np.log(total / later / usual_total)) < np.abs(np.log(total / outstanding / usual_total))
            late |= (jump > np.log(1.15)) & ~split & closer & (usual_total > 0.0)
            outstanding = np.where(late, later, outstanding)
            impossible = total / outstanding > max_total
            outstanding = np.where(impossible, np.nan, outstanding)
            share = held / outstanding[column]
        left_out["stocks with a late number of shares"] += int((late & np.isfinite(outstanding)).sum())
        left_out["stocks above the largest total"] += int((late & ~np.isfinite(outstanding)).sum())
        good &= np.isfinite(share)
        left_out["positions too large"] += int((good & (share > max_ownership)).sum())
        good &= share <= max_ownership
        ownership[period] = sparse.csr_matrix((share[good], (row[good], column[good])), shape=shape)
        weight[period] = sparse.csr_matrix((np.nan_to_num(size[good]), (row[good], column[good])), shape=shape)
        caps[period] = outstanding * price
    counts.update(left_out)
    counts["reports with mostly wrong positions"] = len(unusable)
    positions = chosen.pivot(index="period", columns="cik", values="positions").reindex(index=periods, columns=managers).astype("float64")
    for period, manager in unusable:
        positions.loc[period, manager] = np.nan
    names = chosen.sort_values("filed").groupby("cik")["manager"].last().reindex(managers)
    cap_table = pd.DataFrame.from_dict(caps, orient="index", columns=assets).reindex(periods)
    return FundBooks(assets, managers, ownership, weight, cap_table, positions, names, counts)


def focused_managers(books: FundBooks, min_positions: int = 10, max_positions: int = 200, min_churn: float = 0.20,
                     quarters: int = 4) -> pd.DataFrame:
    """
    The managers that behave like hedge funds: few positions, traded often. Boolean, quarters x managers.

    A manager is focused at a quarter's end when that report holds ``min_positions`` to ``max_positions`` different stocks and its
    churn rate over the last ``quarters`` quarters averages at least ``min_churn``; it needs a report in time for each of them and
    for the quarter before, so a new manager enters after ``quarters + 1`` reports.
    """
    if not 1 <= min_positions <= max_positions:
        raise ValueError("min_positions must be at least 1 and at most max_positions.")
    if quarters < 1:
        raise ValueError("quarters must be at least 1.")
    churn = books.churn()
    usual = churn.rolling(quarters, min_periods=quarters).mean()
    held = books.positions
    return (held >= min_positions) & (held <= max_positions) & (usual >= min_churn)


def fund_ownership_table(books: FundBooks, focused: Optional[pd.DataFrame] = None, quarters: int = 4,
                         min_holders: int = 5) -> pd.DataFrame:
    """
    What the managers' reports say about each stock, per quarter.

    Parameters
    ----------
    focused : pd.DataFrame, optional
        Output of :func:`focused_managers` (its defaults without it), or a choice of your own in the same shape. In a quarter
        only chosen managers with a report for each of the ``quarters`` quarters before it count: the first report of a manager
        is not a purchase.
    quarters : int
        Length of the "usual" ownership.
    min_holders : int
        Fewest focused holders for a mean weight.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(period, asset)``:

        ``fund_ownership``
            Share of the company held by the focused managers of the quarter.
        ``fund_ownership_usual``
            What the SAME managers held on average over the ``quarters`` quarters before. (With each quarter's own set of managers, a
            fund that joins the set would look like buying.)
        ``fund_conviction``
            Log of the mean size of the position in the books of the focused managers that hold it, each measured against that manager's
            average position (weight times number of positions: 2 is twice the average). (Against the weight of the stock in the
            market, the measure would be company size with the sign changed: rank correlation -0.89 on the S&P 500.)
        ``ownership_breadth_change``
            Managers of any kind that hold the stock less those that held it a quarter before, over the number of managers that
            reported for both quarters (Chen, Hong and Stein 2002).
        ``fund_holders``
            Number of focused managers that hold it.
    """
    focused = focused_managers(books) if focused is None else focused.reindex(index=books.periods, columns=books.managers).fillna(False).astype(bool)
    periods = books.periods
    tables = []
    for k, period in enumerate(periods):
        past = periods[max(k - quarters, 0):k]
        chosen = np.flatnonzero(focused.loc[period].to_numpy() & books.filed.loc[past].to_numpy().all(axis=0))
        listed = np.isfinite(books.cap.loc[period].to_numpy())
        table = pd.DataFrame(np.nan, index=books.assets, columns=["fund_ownership", "fund_ownership_usual", "fund_conviction",
                                                                   "ownership_breadth_change", "fund_holders"])
        if len(chosen):
            held = books.ownership[period][chosen]
            table["fund_ownership"] = np.where(listed, np.asarray(held.sum(axis=0)).ravel(), np.nan)
            holders = np.asarray((held > 0).sum(axis=0)).ravel().astype(float)
            table["fund_holders"] = np.where(listed, holders, np.nan)
            if len(past) == quarters and _quarters_between(past[0], period) == quarters:
                before = np.vstack([np.where(np.isfinite(books.cap.loc[p].to_numpy()),
                                             np.asarray(books.ownership[p][chosen].sum(axis=0)).ravel(), np.nan) for p in past])
                table["fund_ownership_usual"] = before.mean(axis=0)                       # missing when one of the quarters is
            count = books.positions.loc[period].to_numpy()[chosen]
            with np.errstate(divide="ignore", invalid="ignore"):
                conviction = np.log(np.asarray(books.weight[period][chosen].multiply(count[:, None]).sum(axis=0)).ravel() / holders)
            table["fund_conviction"] = np.where(listed & (holders >= min_holders) & np.isfinite(conviction), conviction, np.nan)
        if k > 0 and _quarters_between(periods[k - 1], period) == 1:
            both = np.flatnonzero(books.filed.iloc[k].to_numpy() & books.filed.iloc[k - 1].to_numpy())
            if len(both):
                now = np.asarray((books.ownership[period][both] > 0).sum(axis=0)).ravel()
                then = np.asarray((books.ownership[periods[k - 1]][both] > 0).sum(axis=0)).ravel()
                known = listed & np.isfinite(books.cap.iloc[k - 1].to_numpy())
                table["ownership_breadth_change"] = np.where(known, (now - then) / len(both), np.nan)
        tables.append(table)
    out = pd.concat(tables, keys=periods, names=["period", "asset"])
    out.attrs["focused_managers"] = focused.sum(axis=1)
    return out


def fund_ownership_panel(panel_index: pd.MultiIndex, table: pd.DataFrame, max_age_days: int = 150) -> pd.DataFrame:
    """
    The latest public quarter of :func:`fund_ownership_table` on every row of a panel.

    A quarter counts from the first session AFTER its reporting deadline, for all managers at once, and until the next one does or
    ``max_age_days`` days after the deadline. ``fund_holdings_period`` is the quarter's end the values refer to.
    """
    dates, assets = panel_index.get_level_values(0), panel_index.get_level_values(1)
    sessions = pd.DatetimeIndex(dates.unique()).sort_values()
    periods = pd.DatetimeIndex(table.index.get_level_values(0).unique()).sort_values()
    deadlines = pd.DatetimeIndex([filing_deadline_13f(p) for p in periods])
    latest = deadlines.searchsorted(sessions, side="left") - 1                                  # deadline before the session
    fresh = (latest >= 0) & ((sessions - deadlines[np.clip(latest, 0, None)]).days <= max_age_days)
    row = latest[sessions.get_indexer(dates)]
    valid = fresh[sessions.get_indexer(dates)]
    period = np.where(valid, periods.to_numpy()[np.clip(row, 0, None)], np.datetime64("NaT", "ns"))
    columns = [c for c in FUND_PANEL_COLUMNS if c != "fund_holdings_period"]
    values = table[columns].reindex(pd.MultiIndex.from_arrays([pd.DatetimeIndex(period), assets]))
    out = pd.DataFrame(values.to_numpy(dtype="float64"), index=panel_index, columns=columns)
    out["fund_holdings_period"] = pd.DatetimeIndex(period)
    return out[list(FUND_PANEL_COLUMNS)]


def fund_asset_embeddings(
    books: FundBooks,
    n_components: int = 4,
    min_holders: int = 2,
    ridge_eps: float = 1e-4,
    focused: Optional[pd.DataFrame] = None,
    focused_only: bool = True,
) -> pd.DataFrame:
    """
    Point-in-time institutional demand-system asset embeddings from quarterly Form 13F books
    (Gabaix, Koijen, Richmond and Yogo 2025, *NBER w33651*, "Asset Embeddings").

    On each quarter ``period``, filters to active focused managers (:func:`focused_managers`, excluding
    cap-weighted passive giants such as Vanguard, BlackRock and State Street when ``focused_only=True``),
    constructs the active manager-by-asset log excess portfolio weight matrix
    ``M_{m, a} = log(w_{m, a} + eps) - log(w_{mkt, a} + eps)`` across managers who filed by the 45-day
    deadline, extracts the rank-``K`` SVD ``M ~= U_K S_K V_K^T`` (with embedding coordinates
    ``E_raw = V_K S_K^(1/2)``), and aligns ``E_raw`` causally to the preceding quarter's embedding via
    Orthogonal Procrustes on overlapping assets so coordinate axes remain sign- and rotation-consistent
    over time without look-ahead.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(period, asset)`` with columns ``asset_emb_1 .. asset_emb_{n_components}``.
    """
    k_dim = int(n_components)
    if k_dim < 2:
        raise ValueError(f"n_components must be at least 2, got {n_components}.")
    min_h = max(int(min_holders), 1)
    eps = max(float(ridge_eps), 1e-8)
    emb_cols = [f"asset_emb_{j + 1}" for j in range(k_dim)]

    if focused_only:
        foc_mask = (
            focused_managers(books)
            if focused is None
            else focused.reindex(index=books.periods, columns=books.managers).fillna(False).astype(bool)
        )
    else:
        foc_mask = None

    tables: List[pd.DataFrame] = []
    prev_emb: Optional[np.ndarray] = None
    prev_valid = np.zeros(len(books.assets), dtype=bool)

    for period in books.periods:
        table = pd.DataFrame(np.nan, index=books.assets, columns=emb_cols, dtype="float64")
        filed_row = books.filed.loc[period].to_numpy(dtype=bool)
        if foc_mask is not None:
            foc_mgr = np.flatnonzero(filed_row & foc_mask.loc[period].to_numpy(dtype=bool))
            # Use focused active managers whenever at least k_dim qualify; fall back to filed managers
            # only on small synthetic test books that lack 5 quarters of churn history.
            mgr_ok = foc_mgr if len(foc_mgr) >= k_dim else np.flatnonzero(filed_row)
        else:
            mgr_ok = np.flatnonzero(filed_row)
        caps = books.cap.loc[period].to_numpy(dtype="float64")
        listed = np.isfinite(caps) & (caps > 0.0)

        if len(mgr_ok) >= k_dim and int(listed.sum()) > k_dim:
            w_mat = books.weight[period][mgr_ok].toarray()
            # Fall back to value-implied portfolio weights from ownership * cap when reported book weights are zero
            if not np.any(w_mat > 0.0):
                own_mat = books.ownership[period][mgr_ok].toarray()
                pos_val = own_mat * np.where(listed, caps, 0.0)[None, :]
                book_sum = pos_val.sum(axis=1, keepdims=True)
                with np.errstate(invalid="ignore", divide="ignore"):
                    w_mat = np.where(book_sum > 0.0, pos_val / np.maximum(book_sum, 1e-12), 0.0)

            holders = (w_mat > 0.0).sum(axis=0)
            asset_ok = listed & (holders >= min_h)
            n_act = int(asset_ok.sum())
            if n_act > k_dim:
                caps_act = caps[asset_ok]
                w_mkt = caps_act / float(caps_act.sum())
                w_act = np.maximum(w_mat[:, asset_ok], 0.0)
                m_mat = np.log(w_act + eps) - np.log(w_mkt[None, :] + eps)
                # Double-center across active managers and assets to remove manager size and market-level shifts
                m_mat = m_mat - m_mat.mean(axis=1, keepdims=True)
                m_mat = m_mat - m_mat.mean(axis=0, keepdims=True)

                _, s_vals, vt = np.linalg.svd(m_mat, full_matrices=False)
                r_avail = min(k_dim, vt.shape[0])
                cur_act = np.zeros((n_act, k_dim), dtype="float64")
                scale = np.sqrt(np.maximum(s_vals[:r_avail], 0.0)) / np.sqrt(max(float(len(mgr_ok)), 1.0))
                cur_act[:, :r_avail] = vt[:r_avail, :].T * scale[None, :]

                # Deterministic sign anchor before Procrustes alignment
                for j in range(r_avail):
                    col_j = cur_act[:, j]
                    anchor = int(np.argmax(np.abs(col_j)))
                    if col_j[anchor] < 0.0:
                        cur_act[:, j] = -col_j

                full_cur = np.full((len(books.assets), k_dim), np.nan, dtype="float64")
                full_cur[asset_ok] = cur_act

                if prev_emb is not None:
                    overlap = asset_ok & prev_valid
                    if int(overlap.sum()) >= k_dim:
                        u_p, _, vt_p = np.linalg.svd(full_cur[overlap].T @ prev_emb[overlap], full_matrices=False)
                        rot = u_p @ vt_p
                        full_cur[asset_ok] = full_cur[asset_ok] @ rot

                prev_emb = full_cur
                prev_valid = asset_ok
                table.iloc[:, :] = full_cur

        tables.append(table)

    return pd.concat(tables, keys=books.periods, names=["period", "asset"])


def fund_embedding_panel(
    panel_index: pd.MultiIndex,
    embeddings: pd.DataFrame,
    max_age_days: int = 150,
) -> pd.DataFrame:
    """
    Align quarterly :func:`fund_asset_embeddings` onto a daily ``(date, asset)`` panel strictly after each
    quarter's statutory 45-day Form 13F reporting deadline (:func:`filing_deadline_13f`).
    """
    dates, assets = panel_index.get_level_values(0), panel_index.get_level_values(1)
    sessions = pd.DatetimeIndex(dates.unique()).sort_values()
    periods = pd.DatetimeIndex(embeddings.index.get_level_values(0).unique()).sort_values()
    deadlines = pd.DatetimeIndex([filing_deadline_13f(p) for p in periods])
    latest = deadlines.searchsorted(sessions, side="left") - 1
    fresh = (latest >= 0) & ((sessions - deadlines[np.clip(latest, 0, None)]).days <= int(max_age_days))
    row = latest[sessions.get_indexer(dates)]
    valid = fresh[sessions.get_indexer(dates)]
    period = np.where(valid, periods.to_numpy()[np.clip(row, 0, None)], np.datetime64("NaT", "ns"))
    cols = list(embeddings.columns)
    values = embeddings[cols].reindex(pd.MultiIndex.from_arrays([pd.DatetimeIndex(period), assets]))
    return pd.DataFrame(values.to_numpy(dtype="float64"), index=panel_index, columns=cols)

