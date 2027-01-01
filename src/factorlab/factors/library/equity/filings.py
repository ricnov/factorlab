"""
What a company's SEC filings reveal beyond the numbers: how the reports themselves change.

These are NEW factors of factorlab, built on the structured data the SEC publishes for free. "Lazy Prices"
(Cohen, Malloy and Nguyen 2020) showed that companies whose annual report *text* changes a lot earn lower
returns afterwards. Since 2009 every figure in a report is also filed as a tagged XBRL fact, which allows the
same question to be asked of the numbers, without downloading a single document:

``tag_change``
    How different the set of accounting concepts in this report is from the set in the same report a year
    before (one minus the Jaccard similarity of the two sets of tags). A company that starts or stops
    reporting many line items has changed its business or its disclosure.
``restatement_share``
    The share of previously filed figures that this report repeats with a different value.
``filing_delay_change``
    Days from the end of the fiscal period to the filing, minus the same a year before.
``benford_deviation``
    Distance of the first digits of the reported amounts from Benford's law, the measure Amiram, Bozanic and
    Rouen (2015) relate to accounting errors.

:func:`filing_structure` computes the four per report from the facts of one company
(:meth:`factorlab.data.sources.EdgarClient.company_facts`). :func:`red_flag_filings` counts filings that
signal trouble. :func:`as_of_filing` puts either on a daily panel on the day after the filing, and
:func:`sec_filing_panel` does all of it, with the earnings dates, for a whole universe.

Two more columns read the 8-K filings themselves. :func:`catalyst_8k_flags` marks the session that can first react to
a material 8-K that is not an earnings release (the drift after it is published: Lerman and Livnat 2010).
:func:`voluntary_8k_delta` is the change in how often a company files the items it is free to file; as a predictor
of returns it is new, and its docstring gives the hypothesis behind its sign.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["STRUCTURE_COLUMNS", "RED_FLAG_ITEMS", "RED_FLAG_FORMS", "CATALYST_8K_ITEMS", "VOLUNTARY_8K_ITEMS",
           "SEC_PANEL_COLUMNS", "filing_structure", "red_flag_filings", "catalyst_8k_flags", "voluntary_8k_delta",
           "as_of_filing", "sec_filing_panel"]

STRUCTURE_COLUMNS = ("tag_change", "restatement_share", "filing_delay_change", "benford_deviation")

#: 8-K items that report trouble: exit or restructuring costs (2.05), material impairments (2.06), notice of
#: delisting (3.01), change of auditor (4.01) and financial statements that can no longer be relied on (4.02).
RED_FLAG_ITEMS = ("2.05", "2.06", "3.01", "4.01", "4.02")
#: Forms that report trouble: notices of a late annual or quarterly report.
RED_FLAG_FORMS = ("NT 10-K", "NT 10-Q")
#: Material non-earnings Form 8-K catalyst items (Lerman and Livnat 2010, *Review of Accounting Studies* 15(4)): material definitive agreements (1.01),
#: asset acquisitions/dispositions (2.01), Regulation FD disclosures (7.01) and other material events (8.01).
CATALYST_8K_ITEMS = ("1.01", "2.01", "7.01", "8.01")
#: Form 8-K items a company files at its own discretion: Regulation FD disclosures (7.01) and other events (8.01).
#: He and Plumlee (2020, *Review of Accounting Studies* 25(3)) class items 2.02, 7.01 and 8.01 as voluntary; 2.02, the
#: earnings release, is left out here because it has its own factors.
VOLUNTARY_8K_ITEMS = ("7.01", "8.01")

_BENFORD = np.log10(1.0 + 1.0 / np.arange(1, 10))


def _first_digits(values: np.ndarray) -> np.ndarray:
    x = np.abs(values[np.isfinite(values)])
    x = x[x >= 1.0]
    if len(x) == 0:
        return np.zeros(0, dtype=int)
    return (x / 10.0 ** np.floor(np.log10(x))).astype(int).clip(1, 9)


def filing_structure(facts: pd.DataFrame, forms: Sequence[str] = ("10-K", "10-Q"), min_tags: int = 30,
                     min_amounts: int = 100) -> pd.DataFrame:
    """
    One row per annual or quarterly report of one company.

    Parameters
    ----------
    facts : pd.DataFrame
        Every XBRL fact of the company with ``key``, ``unit``, ``start``, ``end``, ``val``, ``accn``,
        ``form`` and ``filed`` (``EdgarClient.company_facts(cik)``).
    forms : sequence of str
        Report types to keep. Amendments are left out.
    min_tags, min_amounts : int
        Fewer distinct tags or dollar amounts than this and the measure is left missing.

    Returns
    -------
    pd.DataFrame
        Sorted by ``filed`` with ``accession``, ``form``, ``filed``, ``period_end``, ``n_tags`` and the
        columns of :data:`STRUCTURE_COLUMNS`. A report is compared with the same type of report whose period
        ended 11 to 13 months earlier.
    """
    columns = ["accession", "form", "filed", "period_end", "n_tags", *STRUCTURE_COLUMNS]
    if facts is None or len(facts) == 0:
        return pd.DataFrame(columns=columns)
    table = facts[facts["form"].isin(list(forms))].copy()
    if table.empty:
        return pd.DataFrame(columns=columns)
    table["filed"] = pd.to_datetime(table["filed"], errors="coerce")
    table["end"] = pd.to_datetime(table["end"], errors="coerce")
    table["start"] = pd.to_datetime(table["start"], errors="coerce") if "start" in table.columns else pd.NaT
    table = table.dropna(subset=["filed", "end", "accn"]).sort_values(["filed", "accn"], kind="mergesort").reset_index(drop=True)
    # one integer per fact (concept, unit, period): the same fact in two reports is a repetition
    table["fact"] = table.groupby(["key", "unit", "start", "end"], dropna=False, sort=False).ngroup()
    table["val"] = pd.to_numeric(table["val"], errors="coerce")
    latest = np.full(int(table["fact"].max()) + 1, np.nan)          # fact -> value in the latest report so far
    is_usd = (table["unit"] == "USD").to_numpy()

    reports = []
    for accession, rows in table.groupby("accn", sort=False).indices.items():
        block = table.iloc[rows]
        filed = block["filed"].iloc[0]
        tags = set(block["key"])
        # the fiscal period is where the flows (revenue, cash flows) end; the cover page carries later dates,
        # such as the day the share count was taken
        ends = block.loc[block["end"] <= filed, ["start", "end"]]
        flows = ends.loc[ends["start"].notna(), "end"]
        period_end = flows.max() if len(flows) else ends["end"].max()
        values = block["val"].to_numpy(dtype=float)
        facts = block["fact"].to_numpy()
        before = latest[facts]
        both = np.isfinite(before) & np.isfinite(values)
        repeated = int(both.sum())
        changed = int((both & (np.abs(values - before) > 1e-3 * np.maximum(np.abs(before), 1.0))).sum())
        latest[facts] = np.where(np.isfinite(values), values, before)
        dollars = _first_digits(values[is_usd[rows]])
        benford = np.nan
        if len(dollars) >= min_amounts:
            share = np.bincount(dollars, minlength=10)[1:] / len(dollars)
            benford = float(np.abs(share - _BENFORD).mean())
        reports.append({
            "accession": accession, "form": block["form"].iloc[0], "filed": filed, "period_end": period_end,
            "n_tags": len(tags), "tags": tags, "restatement_share": changed / repeated if repeated >= min_amounts else np.nan,
            "benford_deviation": benford, "delay": (filed - period_end).days if pd.notna(period_end) else np.nan,
        })
    out = pd.DataFrame(reports)
    out["tag_change"] = np.nan
    out["filing_delay_change"] = np.nan
    for form, group in out.groupby("form"):
        ends = group["period_end"].to_numpy()
        for i, row in zip(group.index, group.itertuples()):
            if pd.isna(row.period_end):
                continue
            gap = (row.period_end - pd.DatetimeIndex(ends)).days.to_numpy()
            earlier = group.index[(gap >= 330) & (gap <= 400) & (group["filed"] < row.filed).to_numpy()]
            if len(earlier) == 0:
                continue
            base = out.loc[earlier[-1]]
            if min(len(row.tags), len(base["tags"])) >= min_tags:
                out.loc[i, "tag_change"] = 1.0 - len(row.tags & base["tags"]) / len(row.tags | base["tags"])
            if np.isfinite(row.delay) and np.isfinite(base["delay"]):
                out.loc[i, "filing_delay_change"] = float(row.delay - base["delay"])
    return out.sort_values("filed", kind="mergesort").reset_index(drop=True)[columns]


def red_flag_filings(filings: pd.DataFrame, items: Iterable[str] = RED_FLAG_ITEMS,
                     forms: Iterable[str] = RED_FLAG_FORMS) -> pd.DataFrame:
    """
    The filings of one company that report trouble: 8-Ks with one of ``items`` and any of ``forms``.

    Returns ``filed`` and ``available`` (the first day the filing can be acted on: the filing date, or the
    next day when EDGAR accepted it at or after 16:00 or the time is not known) for each, sorted. ``filings`` is the
    output of ``EdgarClient.filings``.
    """
    if filings is None or len(filings) == 0:
        return pd.DataFrame(columns=["filed", "available", "form", "items"])
    wanted, late_forms = set(items), set(forms)
    form = filings["form"].astype(str)
    numbers = filings["items"].fillna("").astype(str).str.split(",").map(lambda parts: {p.strip() for p in parts})
    hit = ((form == "8-K") & numbers.map(lambda s: bool(s & wanted))) | form.isin(late_forms)
    out = filings.loc[hit, ["filed", "form", "items"]].copy()
    accepted = pd.to_datetime(filings.loc[hit, "accepted"], errors="coerce") if "accepted" in filings.columns else pd.Series(pd.NaT, index=out.index)
    # A comparison with a missing time is False, so the missing case is named: it is the rule of ``reaction_sessions``.
    late = accepted.isna() | ((accepted - accepted.dt.normalize()) >= pd.Timedelta(hours=16))
    out["available"] = pd.to_datetime(out["filed"]) + pd.to_timedelta(late.astype(int), unit="D")
    return out.sort_values("available", kind="mergesort").reset_index(drop=True)[["filed", "available", "form", "items"]]


def _sessions_per_business_day(sessions: pd.DatetimeIndex, min_sessions: int = 126) -> float:
    """
    Share of the business days inside the panel that are sessions: 1 on a calendar without holidays, about 0.965 on a
    US or European exchange.

    A panel shorter than ``min_sessions`` gives 1: exchange holidays are not spread evenly over the year (five of the
    nine US ones fall between late November and February), so a few months say little about a year. The value is kept
    between 0.9 and 1, so that a calendar with gaps or with weekend sessions cannot stretch or shrink the past.
    """
    if len(sessions) < int(min_sessions):
        return 1.0
    first = sessions[0].to_datetime64().astype("datetime64[D]")
    last = sessions[-1].to_datetime64().astype("datetime64[D]")
    days = int(np.busday_count(first, last + np.timedelta64(1, "D")))
    return float(np.clip(len(sessions) / max(days, 1), 0.9, 1.0))


def as_of_filing(
    events: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    columns: Optional[Sequence[str]] = None,
    date_col: str = "filed",
    lag: int = 1,
    max_age_days: Optional[int] = 400,
    count_window: Optional[int] = None,
) -> pd.DataFrame:
    """
    Dated filing values on a daily calendar, point in time.

    Each value becomes visible ``lag`` sessions after its ``date_col`` and stays until a newer filing brings
    a value for the same column, or until it is ``max_age_days`` calendar days old. With ``count_window``
    the result is instead one column ``count``: the number of events visible in the last ``count_window``
    sessions (at least 1).

    An event dated before the first session is counted for as long as it is inside the window. On a calendar without
    holidays the count of a session is then the same wherever the panel starts. On an exchange calendar the sessions
    before the panel are estimated from the panel's own share of business days that are sessions, so such an event
    can leave the window a few sessions early or late: four at most on the US holiday calendar and five on a
    calendar with the German holidays, for a window of 252 sessions and panels that start on any day of four years
    (up to eleven early when business days stood in for sessions). With fewer than 126 sessions the panel cannot
    say how many business days are sessions, business days stand in, and the event leaves up to about ten sessions
    early per year of distance, never late.
    """
    sessions = pd.DatetimeIndex(sessions)
    if count_window is not None:
        window = int(count_window)
        if window < 1:
            raise ValueError(f"count_window must be at least 1, got {count_window!r}.")
        n_rows = len(sessions)
        change = np.zeros(n_rows + 1)
        when = pd.to_datetime(events[date_col], errors="coerce").dropna() if events is not None and len(events) else []
        if n_rows and len(when):
            position = sessions.searchsorted(when.to_numpy(), side="left").astype(float)
            # An event dated before the panel is counted while it is still inside the window and no longer. Placed on
            # the first row instead, every event of the history read before the panel was counted for the first
            # ``count_window`` sessions. The panel's calendar does not reach back, so the sessions between such an
            # event and the first one are its business days times the panel's own share of business days that are
            # sessions (:func:`_sessions_per_business_day`).
            first_day = sessions[0].to_datetime64().astype("datetime64[D]")
            gap = np.busday_count(when.to_numpy().astype("datetime64[D]"), first_day)
            earlier = (position == 0) & (gap >= 1)
            position[earlier] = -np.maximum(np.rint(gap[earlier] * _sessions_per_business_day(sessions)), 1.0)
            # Visible from row ``position + lag`` for ``window`` rows: a running sum of +1 and -1 over the rows.
            first = position + int(lag)
            inside = (first < n_rows) & (first + window > 0)
            np.add.at(change, np.clip(first[inside], 0, n_rows).astype(int), 1.0)
            np.add.at(change, np.clip(first[inside] + window, 0, n_rows).astype(int), -1.0)
        return pd.DataFrame({"count": np.cumsum(change)[:n_rows]}, index=sessions)
    columns = list(columns if columns is not None else [c for c in events.columns if c in STRUCTURE_COLUMNS])
    out = pd.DataFrame(np.nan, index=sessions, columns=columns)
    if events is None or len(events) == 0:
        return out
    dated = events.sort_values(date_col, kind="mergesort")
    when = pd.to_datetime(dated[date_col])
    position = sessions.searchsorted(when.to_numpy(), side="left") + lag
    for column in columns:
        values = dated[column].to_numpy(dtype=float)
        keep = np.isfinite(values) & (position < len(sessions))
        if not keep.any():
            continue
        placed = pd.Series(values[keep], index=position[keep]).groupby(level=0).last()
        stamp = pd.Series(when.to_numpy()[keep], index=position[keep]).groupby(level=0).last()
        column_values = pd.Series(np.nan, index=np.arange(len(sessions)))
        column_values.loc[placed.index] = placed.to_numpy()
        filled = column_values.ffill()
        if max_age_days is not None:
            source = pd.Series(pd.NaT, index=np.arange(len(sessions)), dtype="datetime64[ns]")
            source.loc[stamp.index] = stamp.to_numpy()
            age = (sessions.to_numpy() - source.ffill().to_numpy()).astype("timedelta64[D]").astype(float)
            filled = filled.where(age <= max_age_days)
        out[column] = filled.to_numpy()
    return out


def catalyst_8k_flags(
    filings: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    close_hour: float = 16.0,
    items: Iterable[str] = CATALYST_8K_ITEMS,
    exclude_items: Iterable[str] = ("2.02", *RED_FLAG_ITEMS),
) -> pd.Series:
    """
    First tradable reaction session for standalone material non-earnings Form 8-K filings
    (Lerman and Livnat 2010, *Review of Accounting Studies* 15(4)).

    Returns 1.0 on sessions where a Form 8-K carrying any of ``items`` (and none of ``exclude_items``)
    first became actionable (same session if accepted before ``close_hour``, next session otherwise), else 0.0.
    A filing made before the first session marks nothing
    (:func:`~factorlab.factors.library.equity.events.reaction_sessions`).
    """
    sessions = pd.DatetimeIndex(sessions)
    flags = pd.Series(0.0, index=sessions)
    if filings is None or len(filings) == 0 or len(sessions) == 0:
        return flags
    wanted, excluded = set(items), set(exclude_items)
    form = filings["form"].astype(str)
    numbers = filings["items"].fillna("").astype(str).str.split(",").map(lambda parts: {p.strip() for p in parts if p.strip()})
    chosen = filings[(form == "8-K") & numbers.map(lambda s: bool(s & wanted) and not bool(s & excluded))]
    if chosen.empty:
        return flags
    from factorlab.factors.library.equity.events import reaction_sessions

    position = reaction_sessions(chosen, sessions, close_hour)
    if len(position):
        flags.iloc[np.unique(position)] = 1.0
    return flags


def voluntary_8k_delta(
    filings: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    window: int = 126,
    close_hour: float = 16.0,
    items: Iterable[str] = VOLUNTARY_8K_ITEMS,
) -> pd.Series:
    """
    Point-in-time change in voluntary Form 8-K disclosure frequency (items 7.01 and 8.01): count of actionable
    voluntary 8-Ks in the trailing ``window`` trading sessions minus the count in the preceding ``window``
    sessions.

    NEW (factorlab) as a predictor of returns, with sign +1: a company that tells more of its own accord is taken to
    have good news and to lower the uncertainty about itself. The papers behind it study when managers disclose and
    test no return: Guay, Samuels and Taylor (2016, *JAE*) find more voluntary disclosure where the statements are
    complex, and Noh, So and Weber (2019, *JAE* 68(1)) find that guidance and 8-Ks substitute for each other (there
    the 8-K as a whole is the mandatory disclosure). The items follow He and Plumlee (2020), see
    :data:`VOLUNTARY_8K_ITEMS`.

    Uses an extended pre-session business-day calendar so short ``sessions`` slices supplied alongside pre-session
    ``filings`` history still evaluate full trailing and prior ``window`` counts cleanly.
    """
    sessions = pd.DatetimeIndex(sessions)
    if len(sessions) == 0:
        return pd.Series(dtype=float, index=sessions)
    w = max(int(window), 1)
    if filings is None or len(filings) == 0:
        return pd.Series(0.0, index=sessions)

    pre = pd.bdate_range(end=sessions[0], periods=2 * w + 5)[:-1]
    ext_sessions = pre.append(sessions)
    wanted = set(items)
    form = filings["form"].astype(str)
    numbers = filings["items"].fillna("").astype(str).str.split(",").map(lambda parts: {p.strip() for p in parts if p.strip()})
    chosen = filings[(form == "8-K") & numbers.map(lambda s: bool(s & wanted))]
    counts = np.zeros(len(ext_sessions), dtype=float)
    if not chosen.empty:
        stamp = pd.to_datetime(chosen["accepted"], errors="coerce") if "accepted" in chosen.columns else pd.Series(pd.NaT, index=chosen.index)
        stamp = stamp.fillna(pd.to_datetime(chosen["filed"], errors="coerce") + pd.Timedelta(hours=close_hour))
        stamp = stamp.dropna()
        if not stamp.empty:
            day = stamp.dt.normalize()
            late = (stamp - day) >= pd.Timedelta(hours=close_hour)
            pos = np.where(late, ext_sessions.searchsorted(day.to_numpy(), side="right"),
                           ext_sessions.searchsorted(day.to_numpy(), side="left"))
            pos = pos[(pos >= 0) & (pos < len(ext_sessions))]
            if len(pos):
                np.add.at(counts, pos, 1.0)
    cum = np.concatenate([[0.0], np.cumsum(counts)])
    rows = np.arange(len(pre), len(ext_sessions))
    recent = cum[rows + 1] - cum[np.clip(rows + 1 - w, 0, None)]
    prior = cum[np.clip(rows + 1 - w, 0, None)] - cum[np.clip(rows + 1 - 2 * w, 0, None)]
    return pd.Series(recent - prior, index=sessions)


#: The panel columns :func:`sec_filing_panel` builds, which the catalogue's filing and earnings factors read.
SEC_PANEL_COLUMNS = ("earnings_announcement", "sec_red_flags", "sec_catalyst_8k", "sec_voluntary_8k_delta",
                     "filing_tag_change", "filing_restatement_share", "filing_delay_change", "filing_benford_deviation")


def sec_filing_panel(
    client: Any,
    ciks: Mapping[Any, Any],
    sessions: pd.DatetimeIndex,
    red_flag_window: int = 252,
    history_days: int = 800,
    progress: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """
    The SEC filing columns of an equity panel, for many companies, point in time.

    Parameters
    ----------
    client : EdgarClient
        Anything with ``filings(cik, start=...)`` and ``company_facts(cik)``
        (``factorlab.data.sources.edgar.EdgarClient``).
    ciks : mapping
        Asset -> CIK, or asset -> list of CIKs when a company's history sits under a predecessor too.
    sessions : pd.DatetimeIndex
        Trading days of the panel, sorted.
    red_flag_window : int
        Sessions over which trouble filings are counted.
    history_days : int
        Calendar days of filings read before the first session (the comparison of a report with the one a
        year earlier, and the red-flag count, need them).
    progress : callable, optional
        Called with ``(done, total)`` after each company.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(date, asset)`` with the columns of :data:`SEC_PANEL_COLUMNS`:

        ``earnings_announcement``
            1.0 on the first session an earnings release (8-K item 2.02) could be traded, else 0.0.
        ``sec_red_flags``
            trouble filings (:data:`RED_FLAG_ITEMS`, :data:`RED_FLAG_FORMS`) over ``red_flag_window`` sessions.
        ``sec_catalyst_8k``
            1.0 on the first session a standalone material non-earnings 8-K (:data:`CATALYST_8K_ITEMS`) could be traded, else 0.0.
        ``sec_voluntary_8k_delta``
            change in voluntary 8-K (:data:`VOLUNTARY_8K_ITEMS`) count over the last 126 sessions versus the 126 sessions before.
        ``filing_tag_change``, ``filing_restatement_share``, ``filing_delay_change``, ``filing_benford_deviation``
            the measures of :func:`filing_structure` of the latest 10-K or 10-Q, visible from the session
            after it was filed.

        A company without any filing in the period gets missing values, not zeros.
    """
    from factorlab.data.sources._http import DataNotFoundError
    from factorlab.factors.library.equity.events import earnings_announcement_flags

    def fetch(call: Callable[..., pd.DataFrame], *args: Any, **kwargs: Any) -> Optional[pd.DataFrame]:
        try:                                    # a company the SEC has nothing for (no XBRL, wrong number) is
            return call(*args, **kwargs)        # a gap in the data, not a reason to stop
        except DataNotFoundError:
            return None

    sessions = pd.DatetimeIndex(sessions)
    first = sessions[0] - pd.Timedelta(days=int(history_days))
    pieces, assets = [], list(ciks)
    for done, asset in enumerate(assets, start=1):
        codes = ciks[asset]
        codes = [codes] if isinstance(codes, (str, int)) else [c for c in codes if c is not None and c == c]
        lists = [fetch(client.filings, code, start=first) for code in codes]
        lists = [f for f in lists if f is not None and len(f)]
        filings = pd.concat(lists, ignore_index=True) if lists else None
        frame = pd.DataFrame(np.nan, index=sessions, columns=list(SEC_PANEL_COLUMNS))
        if filings is not None:
            filings = filings.drop_duplicates("accession")
            frame["earnings_announcement"] = earnings_announcement_flags(filings, sessions).to_numpy()
            flags = red_flag_filings(filings)
            frame["sec_red_flags"] = as_of_filing(flags, sessions, date_col="available", lag=0,
                                                  count_window=red_flag_window)["count"].to_numpy()
            frame["sec_catalyst_8k"] = catalyst_8k_flags(filings, sessions).to_numpy()
            frame["sec_voluntary_8k_delta"] = voluntary_8k_delta(filings, sessions).to_numpy()
            structure = None
            if len(codes) == 1 and hasattr(client, "from_facts"):       # kept on disk until the company files again
                structure = fetch(client.from_facts, codes[0], filing_structure)
            else:
                facts = [fetch(client.company_facts, code) for code in codes]
                facts = [f for f in facts if f is not None and len(f)]
                if facts:
                    structure = filing_structure(pd.concat(facts, ignore_index=True))
            if structure is not None and len(structure):
                daily = as_of_filing(structure, sessions, columns=list(STRUCTURE_COLUMNS))
                for column in STRUCTURE_COLUMNS:
                    name = column if column.startswith("filing_") else f"filing_{column}"
                    frame[name] = daily[column].to_numpy()
        frame.index = pd.MultiIndex.from_product([sessions, [asset]], names=["date", "asset"])
        pieces.append(frame)
        if progress is not None:
            progress(done, len(assets))
    if not pieces:
        return pd.DataFrame(columns=list(SEC_PANEL_COLUMNS),
                            index=pd.MultiIndex.from_arrays([[], []], names=["date", "asset"]))
    return pd.concat(pieces).sort_index()
