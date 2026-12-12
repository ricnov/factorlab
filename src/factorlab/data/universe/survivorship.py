"""
Survivorship-bias audit.

Free price feeds (Yahoo Finance in particular) only carry assets that still
trade. A backtest built on them quietly leaves out every company that went
bankrupt, was acquired or was delisted, and the names that remain are winners
by construction. Returns, Sharpe ratios and factor premia measured on such a
sample are biased upwards.

Nothing in this module can conjure the missing prices. What it does is make
the hole visible and measured: :func:`audit_survivorship` compares a price
panel against a :class:`PointInTimeUniverse` and reports how many historical
members have no data, date by date, and it warns with
:class:`SurvivorshipBiasWarning` whenever a dataset is survivor-only.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from factorlab.data.universe.point_in_time import PointInTimeUniverse, _ns_index

__all__ = [
    "SurvivorshipBiasWarning",
    "SurvivorshipBiasError",
    "SurvivorshipReport",
    "audit_survivorship",
]

_ACTIONS = ("warn", "raise", "ignore")


class SurvivorshipBiasWarning(UserWarning):
    """The data being used is (partly) limited to assets that survived."""


class SurvivorshipBiasError(RuntimeError):
    """Raised instead of the warning when ``on_bias='raise'``."""


# Always show these, even when the same line of code triggers them repeatedly:
# Python's default would print the first one and swallow the rest.
warnings.simplefilter("always", SurvivorshipBiasWarning)


@dataclass(eq=False)  # identity equality: pandas compares attrs with ==, which a Series field would break
class SurvivorshipReport:
    """
    Outcome of :func:`audit_survivorship`.

    Attributes
    ----------
    severity : str
        ``"none"``, ``"moderate"`` or ``"high"``.
    survivor_only : bool
        True when the data is in effect restricted to survivors: there is no
        membership history, or no departed member has any price.
    n_ever, n_survivors, n_departed : int
        Assets that were ever members in the window, still members at its
        end, and gone by its end.
    n_missing, n_departed_missing : int
        Members (all / departed) with no usable price while they were members.
    coverage : pd.Series
        Per date, the share of that day's members that have a price.
    missing_ids, departed_missing_ids : list of str
        The assets behind the two ``*_missing`` counts.
    messages : list of str
        Plain-language findings, worst first.
    """

    universe_name: str
    point_in_time: bool
    start: pd.Timestamp
    end: pd.Timestamp
    n_ever: int
    n_survivors: int
    n_departed: int
    n_with_data: int
    n_missing: int
    n_departed_with_data: int
    n_departed_missing: int
    mean_coverage: float
    min_coverage: float
    survivor_only: bool
    severity: str
    coverage: pd.Series = field(repr=False, default_factory=lambda: pd.Series(dtype=float))
    missing_ids: List[str] = field(repr=False, default_factory=list)
    departed_missing_ids: List[str] = field(repr=False, default_factory=list)
    messages: List[str] = field(default_factory=list)

    def __copy__(self) -> "SurvivorshipReport":
        return self

    def __deepcopy__(self, memo) -> "SurvivorshipReport":
        # A report is a finished record. pandas deep-copies DataFrame.attrs on nearly every operation, so a
        # report that copied its coverage series each time would slow down everything done with the panel.
        return self

    @property
    def biased(self) -> bool:
        return self.severity != "none"

    def to_dict(self) -> Dict[str, Any]:
        """Scalar fields only (no per-date series), handy for logging."""
        return {
            "universe": self.universe_name,
            "point_in_time": self.point_in_time,
            "start": self.start,
            "end": self.end,
            "n_ever": self.n_ever,
            "n_survivors": self.n_survivors,
            "n_departed": self.n_departed,
            "n_with_data": self.n_with_data,
            "n_missing": self.n_missing,
            "n_departed_with_data": self.n_departed_with_data,
            "n_departed_missing": self.n_departed_missing,
            "mean_coverage": self.mean_coverage,
            "min_coverage": self.min_coverage,
            "survivor_only": self.survivor_only,
            "severity": self.severity,
        }

    def summary(self) -> str:
        """Multi-line, human-readable account of the audit."""
        head = f"Survivorship audit of '{self.universe_name}' [{self.severity.upper()}]"
        if pd.notna(self.start) and pd.notna(self.end):
            head += f", {self.start.date()} to {self.end.date()}"
        lines = [head]
        lines.extend(f"  - {m}" for m in self.messages)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def emit(self, on_bias: str = "warn", stacklevel: int = 2) -> "SurvivorshipReport":
        """Warn (default), raise or stay silent according to ``on_bias``; no-op when unbiased."""
        if on_bias not in _ACTIONS:
            raise ValueError(f"on_bias must be one of {_ACTIONS}, got {on_bias!r}.")
        if not self.biased or on_bias == "ignore":
            return self
        if on_bias == "raise":
            raise SurvivorshipBiasError(self.summary())
        warnings.warn(self.summary(), SurvivorshipBiasWarning, stacklevel=stacklevel + 1)
        return self


def _availability(panel: pd.DataFrame, price_col: str) -> pd.DataFrame:
    """Boolean ``dates x tickers`` matrix: is there a finite price?"""
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise ValueError("panel must be indexed by a two-level (date, ticker) MultiIndex.")
    if price_col not in panel.columns:
        raise ValueError(f"panel has no '{price_col}' column.")
    prices = pd.to_numeric(panel[price_col], errors="coerce")
    ok = np.isfinite(prices.to_numpy(dtype=float))
    dates = _ns_index(panel.index.get_level_values(0))
    assets = panel.index.get_level_values(1).astype(str)
    flat = pd.Series(ok, index=pd.MultiIndex.from_arrays([dates, assets], names=["date", "ticker"]))
    flat = flat[flat]
    if flat.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=pd.Index([], name="ticker"), dtype=bool)
    flat = flat[~flat.index.duplicated(keep="last")]
    return flat.unstack("ticker").notna().sort_index()


def _static_report(have: pd.DataFrame, name: str, flagged: bool, ended_early_days: int) -> SurvivorshipReport:
    n_assets = have.shape[1]
    if have.empty:
        start = end = pd.NaT
        n_alive = n_early = 0
    else:
        start, end = have.index[0], have.index[-1]
        last_seen = have.apply(lambda col: col[col].index[-1] if col.any() else pd.NaT)
        tail = have.index[max(len(have.index) - 1 - ended_early_days, 0)]
        n_alive = int((last_seen >= tail).sum())
        n_early = n_assets - n_alive
    years = float((end - start).days / 365.25) if pd.notna(start) and pd.notna(end) else 0.0

    messages: List[str] = []
    all_survive = n_assets > 0 and n_early == 0
    if flagged or all_survive:
        severity, survivor_only = "high", True
        messages.append(
            f"SURVIVOR-ONLY DATA: {n_assets} assets and no membership history. "
            + (f"All {n_assets} still trade on the last date" if all_survive else f"{n_alive} of {n_assets} still trade on the last date")
            + (f" after {years:.1f} years" if years >= 1.0 else "")
            + ", so the list was (knowingly or not) picked from assets that exist today."
        )
        messages.append(
            "Companies that were delisted, went bankrupt or were acquired during the sample are absent, "
            "and backtested returns are biased upwards. Use a PointInTimeUniverse and a price source that "
            "keeps delisted assets, or treat the results as an upper bound."
        )
    else:
        severity, survivor_only = "moderate", False
        messages.append(
            f"No membership history supplied. {n_early} of {n_assets} assets stop trading before the end of the "
            "sample, so the panel is not purely survivors, but nothing shows that it holds every asset that was "
            "tradable. Pass a PointInTimeUniverse to measure what is missing."
        )
    return SurvivorshipReport(
        universe_name=name,
        point_in_time=False,
        start=start,
        end=end,
        n_ever=n_assets,
        n_survivors=n_alive,
        n_departed=n_early,
        n_with_data=n_assets,
        n_missing=0,
        n_departed_with_data=n_early,
        n_departed_missing=0,
        mean_coverage=float("nan"),
        min_coverage=float("nan"),
        survivor_only=survivor_only,
        severity=severity,
        messages=messages,
    )


def audit_survivorship(
    panel: pd.DataFrame,
    universe: Optional[PointInTimeUniverse] = None,
    price_col: str = "close",
    on_bias: str = "warn",
    coverage_tolerance: float = 0.98,
    ended_early_days: int = 5,
    max_listed: int = 15,
) -> SurvivorshipReport:
    """
    Measure how much of the historical universe a price panel is missing.

    Parameters
    ----------
    panel : pd.DataFrame
        ``(date, ticker)`` panel with a price column.
    universe : PointInTimeUniverse, optional
        Membership through time. Without it (or with a static list) the data
        cannot be shown to contain non-survivors and is reported as such.
    price_col : str
        Column whose finite values count as "has data".
    on_bias : {"warn", "raise", "ignore"}
        What to do when bias is found. The default emits a
        :class:`SurvivorshipBiasWarning`; ``"raise"`` turns it into a
        :class:`SurvivorshipBiasError` for pipelines that must not proceed.
    coverage_tolerance : float
        Mean share of member-days with a price above which a point-in-time
        panel is considered complete.
    ended_early_days : int
        Trading days before the panel's end within which an asset's last price
        still counts as "trading at the end".
    max_listed : int
        How many missing ids to spell out in the messages.

    Returns
    -------
    SurvivorshipReport
        Also carries the per-date coverage series and the missing ids.

    Notes
    -----
    The audit is deliberately descriptive: it is run after the fact on the
    full sample, so its counts ("how many members later left") use hindsight.
    That is fine for a diagnostic and must not be fed back into a strategy.
    """
    if on_bias not in _ACTIONS:
        raise ValueError(f"on_bias must be one of {_ACTIONS}, got {on_bias!r}.")
    have = _availability(panel, price_col)

    if universe is None or universe.is_survivor_only:
        name = universe.name if universe is not None else "panel without a universe"
        report = _static_report(have, name, flagged=universe is not None, ended_early_days=ended_early_days)
        return report.emit(on_bias, stacklevel=2)

    if have.empty:
        raise ValueError(f"panel has no finite '{price_col}' values to audit.")
    dates = have.index
    start, end = dates[0], dates[-1]
    ever = universe.ever_members(start=start, end=end)
    member = universe.membership(dates, ever)
    have = have.reindex(columns=member.columns, fill_value=False)
    member_np, have_np = member.to_numpy(), have.to_numpy()

    n_members = member_np.sum(axis=1)
    covered = (member_np & have_np).sum(axis=1)
    coverage = pd.Series(np.where(n_members > 0, covered / np.maximum(n_members, 1), np.nan), index=dates, name="coverage")

    was_member = member_np.any(axis=0)
    has_data = (member_np & have_np).any(axis=0)
    alive_at_end = set(universe.members(end))
    ids = member.columns.to_numpy()
    ever_ids = [i for i, m in zip(ids, was_member) if m]
    missing_ids = [i for i, m, h in zip(ids, was_member, has_data) if m and not h]
    departed_ids = [i for i in ever_ids if i not in alive_at_end]
    departed_missing = [i for i in departed_ids if i in set(missing_ids)]

    n_ever, n_departed = len(ever_ids), len(departed_ids)
    n_missing, n_dep_missing = len(missing_ids), len(departed_missing)
    mean_cov = float(np.nanmean(coverage.to_numpy())) if coverage.notna().any() else float("nan")
    min_cov = float(np.nanmin(coverage.to_numpy())) if coverage.notna().any() else float("nan")
    years = float((end - start).days / 365.25)

    def _listed(items: List[str]) -> str:
        shown = ", ".join(items[:max_listed])
        return shown + (f", ... (+{len(items) - max_listed} more)" if len(items) > max_listed else "")

    messages: List[str] = []
    survivor_only = False
    severity = "none"
    if n_departed > 0 and n_dep_missing == n_departed:
        survivor_only, severity = True, "high"
        messages.append(
            f"SURVIVOR-ONLY PRICES: {n_departed} of {n_ever} members left the universe during the sample and none "
            "of them has a price. The universe is point-in-time but the price panel only holds survivors."
        )
    elif n_departed == 0 and n_ever >= 20 and years >= 2.0:
        survivor_only, severity = True, "high"
        messages.append(
            f"NO DEPARTURES: none of the {n_ever} members leaves in {years:.1f} years. Real universes lose names "
            "every year, so this membership is most likely a list of survivors."
        )
    elif n_dep_missing > 0:
        share = n_dep_missing / n_departed
        severity = "high" if (share > 0.5 or (np.isfinite(mean_cov) and mean_cov < 0.80)) else "moderate"
        messages.append(
            f"PARTIAL SURVIVORSHIP BIAS: {n_dep_missing} of {n_departed} departed members ({share:.0%}) have no price."
        )
    elif np.isfinite(mean_cov) and mean_cov < coverage_tolerance:
        severity = "high" if mean_cov < 0.80 else "moderate"
        messages.append(
            "INCOMPLETE PRICES: every departed member has some price history, but members are missing prices on "
            "part of the dates they belonged to the universe."
        )

    if severity != "none":
        messages.append(
            f"Price coverage of the members on each date: mean {mean_cov:.1%}, worst {min_cov:.1%} "
            f"(on {coverage.idxmin().date()})."
        )
        if missing_ids:
            messages.append(f"{n_missing} of {n_ever} members have no price at all: {_listed(missing_ids)}.")
        messages.append(
            "Missing names are mostly delisted, bankrupt or acquired companies, so results are biased upwards. "
            "Supply prices for them (a source that keeps delisted assets) or treat the results as an upper bound."
        )
    else:
        messages.append(
            f"{n_ever} members, {n_departed} departed, mean price coverage {mean_cov:.1%}: no survivorship gap found."
        )

    report = SurvivorshipReport(
        universe_name=universe.name,
        point_in_time=True,
        start=start,
        end=end,
        n_ever=n_ever,
        n_survivors=n_ever - n_departed,
        n_departed=n_departed,
        n_with_data=n_ever - n_missing,
        n_missing=n_missing,
        n_departed_with_data=n_departed - n_dep_missing,
        n_departed_missing=n_dep_missing,
        mean_coverage=mean_cov,
        min_coverage=min_cov,
        survivor_only=survivor_only,
        severity=severity,
        coverage=coverage,
        missing_ids=missing_ids,
        departed_missing_ids=departed_missing,
        messages=messages,
    )
    return report.emit(on_bias, stacklevel=2)
