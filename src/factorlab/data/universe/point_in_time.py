"""
Point-in-time universes.

A backtest universe has to answer one question honestly: *which assets could I
have traded on this date?* A plain list of today's tickers cannot answer it.
Every name on such a list is known to have survived until today, and names that
were delisted, acquired or dropped from an index are missing, so a backtest on
it suffers from survivorship bias (and from look-ahead in how the names were
picked).

:class:`PointInTimeUniverse` stores membership as half-open intervals
``[start, end)`` per asset and answers "who was a member on date t" using only
those intervals. Departed members stay in the object forever, which is what
lets :func:`factorlab.data.universe.survivorship.audit_survivorship` measure how
much of the historical universe a price panel is missing.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform

__all__ = ["PointInTimeUniverse", "UniverseFilter"]

DateLike = Union[str, pd.Timestamp, np.datetime64, _dt.date]

_INTERVAL_COLUMNS = ["id", "start", "end"]
# Stand-ins for "open" interval bounds while intervals are merged.
_OPEN_LO = pd.Timestamp("1700-01-01")
_OPEN_HI = pd.Timestamp("2200-01-01")


def _ts(value: Any) -> pd.Timestamp:
    """Timezone-naive, midnight-normalised timestamp (``NaT`` passes through)."""
    if value is None:
        return pd.NaT
    stamp = pd.Timestamp(value)
    if stamp is pd.NaT:
        return pd.NaT
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp.normalize()


def _ns_index(values: Any) -> pd.DatetimeIndex:
    """Timezone-naive ``datetime64[ns]`` index, whatever resolution pandas inferred."""
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.as_unit("ns").normalize()


def _ns_series(values: Any) -> pd.Series:
    """Timezone-naive ``datetime64[ns]`` series; what is not a date, or lies outside 1678 to 2261, is missing."""
    out = pd.to_datetime(pd.Series(values), errors="coerce")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    out = out.where((out > pd.Timestamp.min.ceil("D")) & (out < pd.Timestamp.max.floor("D")))         # "0202-02-01" in a filing
    return out.dt.as_unit("ns").dt.normalize()


def _merge_intervals(frame: pd.DataFrame) -> pd.DataFrame:
    """Union overlapping or touching intervals per id (``NaT`` start/end are open)."""
    if frame.empty:
        return pd.DataFrame(
            {"id": pd.Series(dtype=object), "start": pd.Series(dtype="datetime64[ns]"),
             "end": pd.Series(dtype="datetime64[ns]")}
        )
    work = pd.DataFrame(
        {
            "id": frame["id"].astype(str).to_numpy(),
            "start": _ns_series(frame["start"].to_numpy()).to_numpy(),
            "end": _ns_series(frame["end"].to_numpy()).to_numpy(),
        }
    )
    lo = work["start"].fillna(_OPEN_LO)
    hi = work["end"].fillna(_OPEN_HI)
    work = work.assign(_lo=lo, _hi=hi)
    work = work[work["_hi"] > work["_lo"]]  # drop empty intervals
    work = work.sort_values(["id", "_lo", "_hi"], kind="mergesort").reset_index(drop=True)
    running_hi = work.groupby("id", sort=False)["_hi"].cummax()
    prev_hi = running_hi.groupby(work["id"], sort=False).shift(1)
    new_block = prev_hi.isna() | (work["_lo"] > prev_hi)
    block = new_block.cumsum()
    merged = work.groupby(block, sort=False).agg(id=("id", "first"), _lo=("_lo", "min"), _hi=("_hi", "max"))
    out = pd.DataFrame(
        {
            "id": merged["id"].to_numpy(),
            "start": merged["_lo"].where(merged["_lo"] != _OPEN_LO, pd.NaT).to_numpy(),
            "end": merged["_hi"].where(merged["_hi"] != _OPEN_HI, pd.NaT).to_numpy(),
        }
    )
    out["start"] = _ns_series(out["start"].to_numpy()).to_numpy()
    out["end"] = _ns_series(out["end"].to_numpy()).to_numpy()
    return out.sort_values(["id", "start"], kind="mergesort", na_position="first").reset_index(drop=True)


class PointInTimeUniverse:
    """
    Asset membership through time, including members that later left.

    Parameters
    ----------
    intervals : pd.DataFrame
        Columns ``id``, ``start``, ``end``. An asset is a member on date ``t``
        when ``start <= t < end``. ``NaT`` in ``start`` means "since before the
        records begin"; ``NaT`` in ``end`` means "still a member".
    name : str
        Label used in reports and warnings.
    survivor_only : bool
        Set when the membership is known to be a list of survivors (for
        example a list of today's tickers). Loaders warn loudly on it.
    known_from, known_through : date-like, optional
        Span over which the membership records are complete. Outside it the
        universe refuses to answer rather than guess.
    metadata : pd.DataFrame, optional
        One row per id (index = id) with any descriptive columns (name, CIK,
        SIC code, reason for leaving).
    source : str, optional
        Where the membership came from.
    notes : sequence of str
        Data-quality remarks gathered while building the universe.
    """

    def __init__(
        self,
        intervals: pd.DataFrame,
        name: str = "universe",
        survivor_only: bool = False,
        known_from: Optional[DateLike] = None,
        known_through: Optional[DateLike] = None,
        metadata: Optional[pd.DataFrame] = None,
        source: Optional[str] = None,
        notes: Sequence[str] = (),
    ):
        missing = set(_INTERVAL_COLUMNS) - set(intervals.columns)
        if missing:
            raise ValueError(f"intervals is missing column(s): {sorted(missing)}")
        self._intervals = _merge_intervals(intervals[_INTERVAL_COLUMNS])
        self.name = str(name)
        self.survivor_only = bool(survivor_only)
        self.known_from = _ts(known_from)
        self.known_through = _ts(known_through)
        self.source = source
        self.notes: List[str] = [str(n) for n in notes]
        if metadata is not None:
            metadata = metadata.copy()
            metadata.index = metadata.index.astype(str)
            metadata = metadata[~metadata.index.duplicated(keep="last")]
        self.metadata = metadata

    # ------------------------------------------------------------ constructors
    @classmethod
    def static(
        cls,
        ids: Iterable[Hashable],
        start: Optional[DateLike] = None,
        name: str = "static list",
    ) -> "PointInTimeUniverse":
        """
        A fixed list of assets with no membership history.

        The result is flagged ``survivor_only=True``: a hand-picked or
        present-day list only contains names that still exist, so every loader
        and :func:`audit_survivorship` will warn about it.
        """
        unique = list(dict.fromkeys(str(i) for i in ids))
        frame = pd.DataFrame({"id": unique, "start": _ts(start), "end": pd.NaT})
        return cls(frame, name=name, survivor_only=True, source="static list of identifiers")

    @classmethod
    def from_intervals(cls, intervals: pd.DataFrame, **kwargs: Any) -> "PointInTimeUniverse":
        """Build from a frame with ``id``, ``start``, ``end`` columns."""
        return cls(intervals, **kwargs)

    @classmethod
    def from_snapshots(
        cls,
        snapshots: Mapping[DateLike, Iterable[Hashable]],
        known_through: Optional[DateLike] = None,
        **kwargs: Any,
    ) -> "PointInTimeUniverse":
        """
        Build from dated constituent lists (for example month-end index members).

        An asset on the list dated ``d_k`` is a member from ``d_k`` until the
        next snapshot ``d_{k+1}`` that no longer lists it. Membership is only
        known from the first snapshot on.
        """
        if not snapshots:
            raise ValueError("snapshots is empty.")
        ordered = sorted(((_ts(d), {str(i) for i in members}) for d, members in snapshots.items()), key=lambda x: x[0])
        rows: List[Tuple[str, pd.Timestamp, pd.Timestamp]] = []
        opened: Dict[str, pd.Timestamp] = {}
        for date, members in ordered:
            for gone in [i for i in opened if i not in members]:
                rows.append((gone, opened.pop(gone), date))
            for new in members:
                opened.setdefault(new, date)
        rows.extend((i, start, pd.NaT) for i, start in opened.items())
        frame = pd.DataFrame(rows, columns=_INTERVAL_COLUMNS)
        kwargs.setdefault("known_from", ordered[0][0])
        kwargs.setdefault("source", "dated constituent snapshots")
        return cls(frame, known_through=known_through if known_through is not None else ordered[-1][0], **kwargs)

    @classmethod
    def from_changes(
        cls,
        current_members: Iterable[Hashable],
        changes: pd.DataFrame,
        as_of: DateLike,
        start: Optional[DateLike] = None,
        current_start: Optional[Mapping[Hashable, DateLike]] = None,
        aliases: Optional[Mapping[Hashable, Hashable]] = None,
        **kwargs: Any,
    ) -> "PointInTimeUniverse":
        """
        Rebuild history by rolling today's membership back through a change log.

        This is how an index's past constituents are recovered from free data:
        start from the members on ``as_of`` and undo each addition and removal
        in reverse order.

        Parameters
        ----------
        current_members : iterable
            Members on ``as_of``.
        changes : pd.DataFrame
            Columns ``date``, ``added``, ``removed`` (either may be missing/NaN
            on a row). An asset *added* on ``date`` is a member from that date;
            one *removed* on ``date`` is a member up to the day before.
        as_of : date-like
            Date of ``current_members``; changes after it are ignored.
        start : date-like, optional
            Earliest date to reconstruct. Change logs get patchy far back, so
            set this to where you trust the log. Defaults to the first change.
        current_start : mapping, optional
            Known joining dates of current members, used when the change log
            does not record their addition (it then caps a too-early start).
        aliases : mapping, optional
            ``old id -> current id`` for assets that were renamed, so that an
            addition logged under the old ticker matches today's ticker.

        Notes
        -----
        Entries that contradict the roll-back (a removal of an asset that is
        still a member afterwards, an addition of one that never appears
        again) are skipped and reported in ``universe.notes``.
        """
        as_of_ts = _ts(as_of)
        need = {"date", "added", "removed"}
        if not need.issubset(changes.columns):
            raise ValueError(f"changes needs columns {sorted(need)}, got {list(changes.columns)}")
        alias = {str(k): str(v) for k, v in (aliases or {}).items()}

        def _clean(value: Any) -> Optional[str]:
            if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA or value is pd.NaT:
                return None
            text = str(value).strip()
            if not text or text.lower() in {"nan", "none", "<na>", "nat"}:
                return None
            return alias.get(text, text)

        log = changes[["date", "added", "removed"]].copy()
        log["date"] = _ns_series(log["date"].to_numpy()).to_numpy()
        log = log.dropna(subset=["date"])
        log = log[log["date"] <= as_of_ts]
        floor = _ts(start) if start is not None else (log["date"].min() if len(log) else as_of_ts)
        log = log[log["date"] >= floor].sort_values("date", ascending=False, kind="mergesort")

        open_end: Dict[str, pd.Timestamp] = {str(alias.get(str(i), str(i))): pd.NaT for i in current_members}
        rows: List[Tuple[str, pd.Timestamp, pd.Timestamp]] = []
        notes: List[str] = []
        for date, day_rows in log.groupby("date", sort=False):
            added_day = [a for a in (_clean(x) for x in day_rows["added"]) if a is not None]
            removed_day = [r for r in (_clean(x) for x in day_rows["removed"]) if r is not None]
            cancelled = set(added_day) & set(removed_day)
            for added in dict.fromkeys(a for a in added_day if a not in cancelled):
                if added in open_end:
                    rows.append((added, date, open_end.pop(added)))
                else:
                    notes.append(f"{date.date()}: '{added}' was added but is not a member afterwards (renamed ticker?); skipped.")
            for removed in dict.fromkeys(r for r in removed_day if r not in cancelled):
                if removed in open_end:
                    notes.append(f"{date.date()}: '{removed}' was removed but is still a member afterwards; skipped.")
                else:
                    open_end[removed] = date

        joined = {str(alias.get(str(k), str(k))): _ts(v) for k, v in (current_start or {}).items()}
        for asset, end in open_end.items():
            begin = floor
            known_join = joined.get(asset, pd.NaT)
            if pd.isna(end) and not pd.isna(known_join) and known_join > begin:
                begin = known_join  # the log missed this addition; do not backdate the membership
            rows.append((asset, begin, end))

        frame = pd.DataFrame(rows, columns=_INTERVAL_COLUMNS)
        kwargs.setdefault("known_from", floor)
        kwargs.setdefault("known_through", as_of_ts)
        kwargs.setdefault("source", "current members rolled back through a change log")
        extra_notes = list(kwargs.pop("notes", ()))
        return cls(frame, notes=[*extra_notes, *notes], **kwargs)

    # ------------------------------------------------------------- persistence
    def to_frame(self) -> pd.DataFrame:
        """Membership intervals (``id``, ``start``, ``end``) as a copy."""
        return self._intervals.copy()

    def to_csv(self, path: Union[str, Path]) -> None:
        self._intervals.to_csv(path, index=False)

    @classmethod
    def read_csv(cls, path: Union[str, Path], **kwargs: Any) -> "PointInTimeUniverse":
        """Load intervals written by :meth:`to_csv` (or your own ``id,start,end`` file)."""
        frame = pd.read_csv(path, dtype={"id": str}, parse_dates=["start", "end"])
        kwargs.setdefault("source", f"file {Path(path).name}")
        return cls(frame, **kwargs)

    # ------------------------------------------------------------------ basics
    @property
    def ids(self) -> List[str]:
        """Every asset that was ever a member, departed ones included."""
        return list(dict.fromkeys(self._intervals["id"].tolist()))

    def __len__(self) -> int:
        return int(self._intervals["id"].nunique())

    def __contains__(self, asset: Hashable) -> bool:
        return str(asset) in set(self._intervals["id"])

    def __repr__(self) -> str:
        kind = "SURVIVOR-ONLY" if self.is_survivor_only else "point-in-time"
        return f"<PointInTimeUniverse '{self.name}' [{kind}]: {len(self)} ids, {len(self._intervals)} intervals>"

    def _check_known(self, dates: pd.DatetimeIndex) -> None:
        if len(dates) == 0:
            return
        if not pd.isna(self.known_from) and dates.min() < self.known_from:
            raise ValueError(
                f"Universe '{self.name}' has no membership records before {self.known_from.date()} "
                f"(asked for {dates.min().date()}). Start the backtest later or supply older records."
            )

    # ----------------------------------------------------------------- queries
    def membership(self, dates: Iterable[DateLike], ids: Optional[Iterable[Hashable]] = None) -> pd.DataFrame:
        """
        Boolean ``dates x ids`` matrix, True where the asset was a member.

        Ids the universe has never heard of come back all False.
        """
        date_index = _ns_index(list(dates) if not isinstance(dates, (pd.Index, pd.Series, np.ndarray)) else dates)
        date_index = date_index.unique().sort_values()
        self._check_known(date_index)
        columns = [str(i) for i in ids] if ids is not None else self.ids
        columns = list(dict.fromkeys(columns))
        position = {asset: j for j, asset in enumerate(columns)}

        frame = self._intervals[self._intervals["id"].isin(position)]
        diff = np.zeros((len(date_index) + 1, len(columns)), dtype=np.int8)
        if len(frame) and len(date_index):
            cols = frame["id"].map(position).to_numpy()
            starts = frame["start"].to_numpy()
            ends = frame["end"].to_numpy()
            start_pos = np.where(np.isnat(starts), 0, date_index.searchsorted(starts, side="left"))
            end_pos = np.where(np.isnat(ends), len(date_index), date_index.searchsorted(ends, side="left"))
            np.add.at(diff, (start_pos, cols), 1)
            np.add.at(diff, (end_pos, cols), -1)
        matrix = np.cumsum(diff, axis=0, dtype=np.int8)[:-1] > 0
        out = pd.DataFrame(matrix, index=date_index, columns=pd.Index(columns, name="ticker"))
        out.index.name = "date"
        return out

    def members(self, as_of: DateLike) -> List[str]:
        """Members on ``as_of`` (sorted)."""
        row = self.membership([as_of]).iloc[0]
        return sorted(row.index[row.to_numpy(dtype=bool)].tolist())

    def counts(self, dates: Iterable[DateLike]) -> pd.Series:
        """Number of members on each date."""
        return self.membership(dates).sum(axis=1).astype(int).rename("n_members")

    def ever_members(self, start: Optional[DateLike] = None, end: Optional[DateLike] = None) -> List[str]:
        """Assets that were members at any point in ``[start, end]``."""
        frame = self._intervals
        keep = pd.Series(True, index=frame.index)
        if end is not None:
            keep &= frame["start"].isna() | (frame["start"] <= _ts(end))
        if start is not None:
            keep &= frame["end"].isna() | (frame["end"] > _ts(start))
        return list(dict.fromkeys(frame.loc[keep, "id"].tolist()))

    def departed(self, as_of: Optional[DateLike] = None, since: Optional[DateLike] = None) -> List[str]:
        """
        Assets that were members (after ``since``, if given) but no longer are on ``as_of``.

        These are the names a survivor-only dataset is missing.
        """
        cutoff = _ts(as_of) if as_of is not None else self.known_through
        if pd.isna(cutoff):
            still_in = set(self._intervals.loc[self._intervals["end"].isna(), "id"])
            return [i for i in self.ever_members(start=since) if i not in still_in]
        alive = set(self.members(cutoff))
        return [i for i in self.ever_members(start=since, end=cutoff) if i not in alive]

    def mask(self, index: pd.MultiIndex) -> pd.Series:
        """Boolean series aligned to a ``(date, ticker)`` index: was the row's asset a member that day?"""
        if not isinstance(index, pd.MultiIndex) or index.nlevels != 2:
            raise ValueError("mask() needs a two-level (date, ticker) MultiIndex.")
        dates = _ns_index(index.get_level_values(0))
        assets = index.get_level_values(1).astype(str)
        unique_dates = dates.unique().sort_values()
        unique_assets = pd.Index(assets.unique())
        matrix = self.membership(unique_dates, unique_assets).to_numpy()
        rows = unique_dates.get_indexer(dates)
        cols = unique_assets.get_indexer(assets)
        return pd.Series(matrix[rows, cols], index=index, name="in_universe")

    def filter_panel(self, panel: pd.DataFrame, flag_col: Optional[str] = None) -> pd.DataFrame:
        """
        Restrict a ``(date, ticker)`` panel to rows where the asset was a member.

        With ``flag_col`` the rows are kept and a boolean column of that name
        is added instead, which is the safer choice when later steps need the
        price history from before an asset joined (for example a 12-month
        momentum signal on the day it enters the index).
        """
        member = self.mask(panel.index)
        if flag_col is not None:
            out = panel.copy()
            out[flag_col] = member.to_numpy()
            return out
        return panel[member.to_numpy()]

    # ------------------------------------------------------------- transforms
    def rename_ids(self, mapping: Mapping[Hashable, Hashable]) -> "PointInTimeUniverse":
        """New universe with ids replaced through ``mapping`` (unmapped ids are kept)."""
        lookup = {str(k): str(v) for k, v in mapping.items()}
        frame = self._intervals.copy()
        frame["id"] = frame["id"].map(lambda i: lookup.get(i, i))
        metadata = None
        if self.metadata is not None:
            metadata = self.metadata.copy()
            metadata.index = metadata.index.map(lambda i: lookup.get(i, i))
        return self._replace(frame, metadata=metadata)

    def restrict(self, ids: Iterable[Hashable]) -> "PointInTimeUniverse":
        """New universe limited to ``ids`` (membership dates unchanged)."""
        keep = {str(i) for i in ids}
        frame = self._intervals[self._intervals["id"].isin(keep)]
        metadata = self.metadata.loc[self.metadata.index.isin(keep)] if self.metadata is not None else None
        return self._replace(frame, metadata=metadata)

    def union(self, other: "PointInTimeUniverse", name: Optional[str] = None) -> "PointInTimeUniverse":
        """
        Members of either universe: an asset belongs on every day on which it belongs to at least one of the two.

        The result is known only where both are. Where both describe an asset, the metadata of this universe comes
        first and gaps are filled from ``other``.
        """
        frame = pd.concat([self.to_frame()[_INTERVAL_COLUMNS], other.to_frame()[_INTERVAL_COLUMNS]], ignore_index=True)
        starts = [d for d in (self.known_from, other.known_from) if not pd.isna(d)]
        ends = [d for d in (self.known_through, other.known_through) if not pd.isna(d)]
        metadata = self.metadata
        if other.metadata is not None:
            metadata = other.metadata.copy() if metadata is None else metadata.combine_first(other.metadata)
        return PointInTimeUniverse(
            frame,
            name=name or f"{self.name} or {other.name}",
            survivor_only=self.survivor_only and other.survivor_only,
            known_from=max(starts) if starts else None,
            known_through=min(ends) if ends else None,
            metadata=metadata,
            source="; ".join(dict.fromkeys(s for s in (self.source, other.source) if s)) or None,
            notes=[*self.notes, *other.notes],
        )

    def _replace(self, frame: pd.DataFrame, metadata: Optional[pd.DataFrame]) -> "PointInTimeUniverse":
        return PointInTimeUniverse(
            frame,
            name=self.name,
            survivor_only=self.survivor_only,
            known_from=self.known_from,
            known_through=self.known_through,
            metadata=metadata,
            source=self.source,
            notes=self.notes,
        )

    # -------------------------------------------------------------- diagnosis
    @property
    def is_survivor_only(self) -> bool:
        """
        True when the membership cannot be told apart from a list of survivors.

        That is the case when it was flagged as such, or when not a single
        member ever leaves: a real investable universe always loses names to
        delistings, mergers and index changes.
        """
        if self.survivor_only:
            return True
        if self._intervals.empty:
            return False
        return bool(self._intervals["end"].isna().all()) and bool(self._intervals["start"].nunique(dropna=False) <= 1)

    def describe(self) -> Dict[str, Any]:
        """Headline numbers: how many names, how many are gone, over what span."""
        frame = self._intervals
        still_in = set(frame.loc[frame["end"].isna(), "id"])
        return {
            "name": self.name,
            "source": self.source,
            "point_in_time": not self.is_survivor_only,
            "n_ids_ever": len(self),
            "n_current": len(still_in),
            "n_departed": len(self) - len(still_in),
            "first_start": frame["start"].min(),
            "last_end": frame["end"].max(),
            "known_from": self.known_from,
            "known_through": self.known_through,
            "n_notes": len(self.notes),
        }


class UniverseFilter(BaseTransform):
    """
    Pipeline step that blanks a column wherever the asset was not a universe member.

    It is the membership counterpart of :class:`LiquidityFilter`: the panel
    keeps its rows (so rolling windows stay intact) and ``filter_col`` becomes
    NaN on dates the asset was outside the universe.

    Parameters
    ----------
    universe : PointInTimeUniverse
        Membership to enforce.
    filter_col : str
        Column to blank outside membership (typically the signal).
    """

    def __init__(self, universe: PointInTimeUniverse, filter_col: str = "signal"):
        super().__init__(name="UniverseFilter", description="Keeps a column only where the asset is a universe member.")
        if not isinstance(universe, PointInTimeUniverse):
            raise TypeError("universe must be a PointInTimeUniverse.")
        self.universe = universe
        self.filter_col = filter_col
        self.output_col = filter_col

    @property
    def inputs(self) -> List[str]:
        return [self.filter_col]

    def fit(self, X: pd.DataFrame, y: Any = None) -> "UniverseFilter":
        self.validate_inputs(X)
        if not isinstance(X.index, pd.MultiIndex):
            raise ValueError("UniverseFilter requires a MultiIndex (date, ticker) DataFrame.")
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")
        self.validate_inputs(X)
        out = X.copy()
        member = self.universe.mask(out.index).to_numpy()
        out[self.filter_col] = out[self.filter_col].where(member, np.nan)
        return out
