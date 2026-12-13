"""
Helpers shared by the price sources that serve raw (as traded) daily bars.

Yahoo hands over prices already restated for splits. Tiingo and Massive hand
over the bar as it traded plus the corporate actions, and the functions here
put those on the conventions of :data:`factorlab.data.sources.yahoo.PRICE_COLUMNS`
so that panels from the three sources can be stacked.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.data.sources._meta import SharedList
from factorlab.data.sources.yahoo import PRICE_COLUMNS, _empty_panel, split_event_table
from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index

__all__ = [
    "RAW_BAR_COLUMNS",
    "clean_symbols",
    "is_cik_id",
    "split_factor_after",
    "total_return_close",
    "raw_bars_to_panel",
    "drop_untraded_tail",
    "need_windows",
    "keep_needed_security",
    "unbroken_until",
    "names_agree",
    "set_split_events",
]

#: Columns of a raw daily frame: the bar as traded, the split ratio effective that day
#: (1.0 when none) and the cash dividend per share going ex that day (0.0 when none).
RAW_BAR_COLUMNS: List[str] = ["open", "high", "low", "close", "volume", "split_ratio", "dividend"]

Window = Tuple[pd.Timestamp, pd.Timestamp]


def clean_symbols(tickers: Iterable[Any]) -> List[str]:
    """Stripped, de-duplicated ticker strings, in the order given."""
    return list(dict.fromkeys(str(t).strip() for t in tickers if str(t).strip()))


def is_cik_id(asset_id: str) -> bool:
    """True for a bare 10-digit CIK: a company the SEC knows but that has no ticker today."""
    return asset_id.isdigit() and len(asset_id) == 10


def split_factor_after(split_ratio: pd.Series) -> pd.Series:
    """Product of the split ratios dated strictly after each row (1.0 on the last row)."""
    ratio = pd.to_numeric(split_ratio, errors="coerce").astype(float)
    ratio = ratio.where(ratio > 0.0, 1.0).fillna(1.0)
    log_ratio = np.log(ratio.to_numpy())
    return pd.Series(np.exp(log_ratio.sum() - np.cumsum(log_ratio)), index=split_ratio.index)


def total_return_close(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """
    Dividend-adjusted close from a split-adjusted close and split-adjusted dividends.

    Every close before an ex-dividend date is scaled by
    ``close / (close + dividend)`` of that date, so that the return over the
    ex-date is exactly ``(close + dividend) / previous close - 1``: the
    dividend reinvested at the ex-date close, the definition CRSP and Tiingo
    use. (Yahoo scales by ``1 - dividend / previous close``; the two agree to
    about a hundredth of a basis point per dividend.) The last row is left
    equal to the close.
    """
    price = pd.to_numeric(close, errors="coerce").astype(float)
    cash = pd.to_numeric(dividends, errors="coerce").astype(float).fillna(0.0)
    usable = ((cash > 0.0) & (price > 0.0)).to_numpy()
    factor = np.where(usable, price.to_numpy() / (price.to_numpy() + cash.to_numpy()), 1.0)
    backwards = np.cumprod(factor[::-1])[::-1]  # product from each row to the end, itself included
    after = np.append(backwards[1:], 1.0)
    return price * after


def raw_bars_to_panel(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Stack raw daily frames per ticker into a ``(date, ticker)`` panel with :data:`PRICE_COLUMNS`.

    Parameters
    ----------
    frames : mapping of ticker -> pd.DataFrame
        Each frame is indexed by date and holds :data:`RAW_BAR_COLUMNS`:
        prices and volume as traded, ``split_ratio`` (4.0 on the day a 4-for-1
        split takes effect, 1.0 otherwise) and ``dividend`` (cash per share on
        the ex-date, as paid). An optional ``adj_close`` column (adjusted for
        splits and dividends) is used as is; without it the adjustment is
        computed from the dividends.

    Returns
    -------
    pd.DataFrame
        ``open``, ``high``, ``low`` and ``close`` are restated for the splits
        in the frame (not for dividends), ``volume`` and ``dividends``
        likewise, ``splits`` holds the ratio on split days and 0.0 otherwise,
        and ``close * split_factor`` is the price that traded. A frame should
        run up to the download date, otherwise later splits are unknown and
        the split basis is that of its last row.
    """
    pieces = []
    for ticker, raw in frames.items():
        if raw is None or raw.empty:
            continue
        frame = raw.copy()
        frame.index = _ns_index(frame.index)
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        frame = frame[pd.to_numeric(frame["close"], errors="coerce").notna()]
        if frame.empty:
            continue
        if "split_ratio" in frame:
            ratio = pd.to_numeric(frame["split_ratio"], errors="coerce").astype(float)
            ratio = ratio.where(ratio > 0.0, 1.0).fillna(1.0)
        else:
            ratio = pd.Series(1.0, index=frame.index)
        after = split_factor_after(ratio)
        out = pd.DataFrame(index=frame.index)
        for column in ("open", "high", "low", "close"):
            out[column] = pd.to_numeric(frame[column], errors="coerce").astype(float) / after if column in frame else np.nan
        cash = pd.to_numeric(frame["dividend"], errors="coerce").astype(float).fillna(0.0) if "dividend" in frame else 0.0
        dividends = cash / after
        if "adj_close" in frame and pd.to_numeric(frame["adj_close"], errors="coerce").notna().any():
            out["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce").astype(float)
        else:
            out["adj_close"] = total_return_close(out["close"], dividends)
        out["volume"] = pd.to_numeric(frame["volume"], errors="coerce").astype(float) * after if "volume" in frame else np.nan
        out["dividends"] = dividends
        out["splits"] = ratio.where(ratio != 1.0, 0.0)
        out["split_factor"] = after
        out.index = pd.MultiIndex.from_arrays([out.index, [str(ticker)] * len(out)], names=["date", "ticker"])
        pieces.append(out.reindex(columns=PRICE_COLUMNS))
    if not pieces:
        return _empty_panel()
    return pd.concat(pieces).sort_index()


def drop_untraded_tail(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Cut the rows that follow the last day with a trade.

    Some sources go on repeating the last price of a delisted stock, with a
    volume of zero, for days or months after it stopped trading. Those rows
    are not prices anyone could trade at, and they make the stock look alive.
    A frame without a single day of positive volume is returned unchanged:
    the source then has no volume for that security and there is nothing to
    go by.
    """
    if frame.empty or "volume" not in frame.columns:
        return frame
    traded = np.flatnonzero(pd.to_numeric(frame["volume"], errors="coerce").to_numpy(dtype=float) > 0.0)
    if not len(traded) or traded[-1] == len(frame) - 1:
        return frame
    return frame.iloc[: traded[-1] + 1]


def need_windows(
    ids: Iterable[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    universe: Optional[PointInTimeUniverse] = None,
) -> Dict[str, Window]:
    """
    For each id, the first and last date between ``start`` and ``end`` on which its prices are needed.

    With a point-in-time universe that is the span of the id's membership
    inside the window. Without one, with a survivor-only list, or for an id
    that was not a member inside the window, it is the whole window.
    """
    ids = [str(i) for i in ids]
    whole = {i: (start, end) for i in ids}
    if universe is None or universe.is_survivor_only:
        return whole
    table = universe.to_frame()
    table = table[table["id"].isin(set(ids))]
    lo = table["start"].fillna(start).clip(lower=start)
    # Membership intervals are half-open, so the last member day is the day before `end`.
    hi = (table["end"] - pd.Timedelta(days=1)).fillna(end).clip(upper=end)
    table = table.assign(_lo=lo, _hi=hi)
    table = table[table["_hi"] >= table["_lo"]]
    spans = table.groupby("id", sort=False).agg(lo=("_lo", "min"), hi=("_hi", "max"))
    whole.update({str(i): (row.lo, row.hi) for i, row in spans.iterrows()})
    return whole


def keep_needed_security(
    panel: pd.DataFrame,
    windows: Mapping[str, Window],
    max_gap_days: int = 45,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Drop the rows of a ticker that belong to a later holder of the same symbol.

    Exchanges hand a dead company's ticker to a new one, and a price source
    queried by ticker then returns the newcomer, or both in one series. For
    each ticker the series is cut wherever more than ``max_gap_days`` calendar
    days pass without a bar, and only the stretches that begin on or before
    the last date the ticker is needed are kept. A stretch that begins after
    that date is another security. Tickers without a window are left alone.

    Returns
    -------
    (panel, dropped)
        The cleaned panel, and the tickers that lost every row because none of
        their prices falls inside their window.
    """
    if panel.empty:
        return panel, []
    dates = _ns_index(panel.index.get_level_values(0)).to_numpy()
    tickers = panel.index.get_level_values(1).astype(str).to_numpy()
    order = np.lexsort((dates, tickers))
    d, t = dates[order], tickers[order]
    new_ticker = np.r_[True, t[1:] != t[:-1]]
    gap = np.r_[True, (d[1:] - d[:-1]) > np.timedelta64(int(max_gap_days), "D")]
    stretch = np.cumsum(new_ticker | gap)
    frame = pd.DataFrame({"ticker": t, "date": d, "stretch": stretch})
    spans = frame.groupby("stretch", sort=False).agg(ticker=("ticker", "first"), lo=("date", "min"), hi=("date", "max"))
    always = pd.Timestamp("1700-01-01"), pd.Timestamp("2200-01-01")
    need_lo = spans["ticker"].map(lambda k: windows.get(k, always)[0])
    need_hi = spans["ticker"].map(lambda k: windows.get(k, always)[1])
    # Keep a stretch that starts by the last needed date, provided the ticker has a price inside its window at all.
    inside = (spans["lo"] <= need_hi) & (spans["hi"] >= need_lo)
    has_inside = inside.groupby(spans["ticker"]).transform("any")
    keep_stretch = (spans["lo"] <= need_hi) & has_inside
    keep_sorted = keep_stretch.reindex(stretch).to_numpy()
    keep = np.empty(len(panel), dtype=bool)
    keep[order] = keep_sorted
    dropped = sorted(set(t) - set(t[keep_sorted]))
    return panel[keep], dropped


def unbroken_until(dates: Any, after: Any, max_gap_days: int = 45) -> Optional[pd.Timestamp]:
    """
    Last date of the unbroken run of prices that is under way on ``after``.

    ``dates`` are the days a ticker has a price. Starting from the last one
    on or before ``after``, the run goes on until more than ``max_gap_days``
    calendar days pass without a price. ``None`` when there is no price on or
    before ``after``.
    """
    index = _ns_index(pd.DatetimeIndex(dates)).sort_values()
    start = int(index.searchsorted(pd.Timestamp(after), side="right")) - 1
    if start < 0:
        return None
    run = index[start:]
    pauses = np.flatnonzero(np.diff(run.to_numpy()) > np.timedelta64(int(max_gap_days), "D"))
    return run[pauses[0]] if len(pauses) else run[-1]


#: Words that say nothing about which company a name refers to.
_LEGAL_WORDS = frozenset(
    "inc incorporated corp corporation co company companies cos ltd limited plc lp llc sa nv ag se spa holdings "
    "holding group the class cl common stock shares ordinary adr ads trust new old and of com de".split()
)
#: Words shared by many unrelated companies: a match on these alone proves nothing.
_COMMON_WORDS = frozenset(
    "first american united national general international global financial energy resources technologies "
    "technology systems industries bank bancorp capital partners services solutions health healthcare "
    "pharmaceuticals communications entertainment properties realty enterprises worldwide brands products "
    "stores data power electric gas oil petroleum insurance life north south east west northern southern "
    "eastern western pacific atlantic us usa america acquisition".split()
)


def _name_words(name: Any) -> List[str]:
    """Lower-case words of a company name, without punctuation, legal forms and share-class letters."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)          # remarks in brackets, footnote markers
    text = re.sub(r"[.'`]", "", text.replace("&", " and "))    # R.R. -> rr, Macy's -> macys
    words: List[str] = []
    letters = ""
    for word in re.sub(r"[^a-z0-9]+", " ", text).split() + [""]:
        if len(word) == 1 and word.isalpha():
            letters += word                                    # "r r donnelley" -> "rr donnelley"
            continue
        if len(letters) > 1:
            words.append(letters)
        letters = ""
        if word and word not in _LEGAL_WORDS:
            words.append(word)
    return words


def names_agree(expected: Any, served: Any, ticker: Optional[str] = None) -> bool:
    """
    Whether two company names can be the same company.

    A check for the case a ticker cannot settle: a price source that files a
    reused ticker under its latest holder. The names agree when, legal forms
    aside, one is the beginning of the other or they share a word that is not
    in everyday use across company names ("Steel" counts, "First" or "Energy"
    do not). With ``ticker``, a served name that contains the ticker itself
    also agrees: companies rename themselves after a ticker they have long
    held (Allegheny Technologies is "ATI Inc." today, Consol Energy "CNX
    Resources"). When either name is empty there is nothing to compare and
    the answer is ``True``.

    It is a screen, not proof: a company renamed after it left your universe
    can fail it, and two different companies sharing a rare word pass it.
    """
    if expected is None or served is None or pd.isna(expected) or pd.isna(served):
        return True
    a, b = _name_words(expected), _name_words(served)
    if not a or not b:
        return True
    symbol = re.sub(r"[^a-z0-9]", "", str(ticker).lower()) if ticker is not None else ""
    if len(symbol) >= 2 and symbol not in _COMMON_WORDS and symbol in b:
        return True
    joined_a, joined_b = "".join(a), "".join(b)
    if joined_a == joined_b:
        return True
    if min(len(joined_a), len(joined_b)) >= 4 and (joined_a.startswith(joined_b) or joined_b.startswith(joined_a)):
        return True
    rare_a, rare_b = set(a) - _COMMON_WORDS, set(b) - _COMMON_WORDS
    if rare_a and rare_b:
        return bool(rare_a & rare_b)
    return set(a) <= set(b) or set(b) <= set(a)


def set_split_events(panel: pd.DataFrame) -> None:
    """Store the splits seen in ``panel`` in ``attrs["split_events"]`` as ``(date, ticker, ratio)`` tuples."""
    events = split_event_table(panel)
    panel.attrs["split_events"] = SharedList(
        (d.strftime("%Y-%m-%d"), t, float(r)) for d, t, r in events.itertuples(index=False, name=None)
    )
