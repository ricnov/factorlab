"""
How many factors a universe can carry.

Every factor return of :class:`~factorlab.risk.factor_model.FactorRiskModel` is
estimated from one day's cross-section of stocks, so the number of stocks sets
how many factors a model can have. A regression of 20 returns on 13 exposures
leaves seven degrees of freedom: its factor returns are mostly the specific
returns of a few stocks, and the covariance built from them forecasts worse
than that of a smaller model. On 20 US stocks of the S&P 500 (2018 and 2024 to
2026) a model with 6 free parameters has a lower QLIKE than one with 13 on
every kind of long-only test portfolio and on most others, and 4 to 6
parameters score alike (README, section 5.7).

:func:`size_factor_structure` applies one rule to any universe:

* the regressions get one free parameter per ``names_per_factor`` stocks;
* the market comes first, then the industries and the countries that have
  ``min_group_names`` stocks, the others being pooled point in time with
  :func:`~factorlab.risk.groups.fold_thin_groups`;
* what is left goes to the style factors in the order of
  :data:`STYLE_PRIORITY`, each of which has to be known for most stocks and to
  last a month (:func:`style_stability`).

Nothing in it is tied to a market or a data source: the labels are read from
the panel and the styles from the table of characteristics it is given.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.risk.groups import fold_thin_groups

__all__ = ["STYLE_PRIORITY", "FactorStructure", "size_factor_structure", "style_stability"]

#: Style factors in the order in which they are given a place while the universe has room for one more:
#: how often the return of each was significant on S&P 500 stocks from 2016 to 2026 with all of them in
#: the model (README, section 5.7). A characteristic that is not listed comes after these.
STYLE_PRIORITY: Tuple[str, ...] = (
    "beta", "momentum", "size", "reversal", "leverage", "long_term_reversal", "residual_volatility", "liquidity",
    "dividend_yield", "book_to_price", "nonlinear_beta", "growth", "profitability", "earnings_yield", "earnings_quality",
    "earnings_variability", "nonlinear_size", "investment_quality",
)

_POOL_LABELS = {"industry": "Other industries", "country": "Other countries"}


def style_stability(styles: pd.DataFrame, step: int = 21, until: Optional[Any] = None) -> pd.Series:
    """
    How long a style characteristic lasts: the rank correlation across stocks between its values and its
    values ``step`` bars earlier, averaged over the dates up to ``until``.

    The Barra USE4 notes (section 2.1) want a factor's exposures a month apart to correlate above 0.90 and
    call a factor below 0.80 too unstable to be used; a 21-day reversal is close to zero by construction.

    Parameters
    ----------
    styles : DataFrame indexed by (date, asset)
        One column per characteristic, as :func:`~factorlab.risk.characteristics.style_characteristics`
        returns them.
    step : int
        Bars between the two cross-sections that are compared.
    until : date, optional
        Last date that counts. Default: every date.

    Returns
    -------
    Series, one value per column; NaN where no two cross-sections ``step`` bars apart can be compared.
    """
    out: Dict[str, float] = {}
    for name in styles.columns:
        wide = styles[name].unstack()
        if until is not None:
            wide = wide.loc[:until]
        ranks = wide.rank(axis=1)
        lasting = ranks.corrwith(ranks.shift(int(step)), axis=1)
        out[name] = float(lasting.mean()) if lasting.notna().any() else np.nan
    return pd.Series(out, dtype=float)


@dataclass(eq=False)        # holds tables: two structures are equal only when they are the same object
class FactorStructure:
    """
    The factors :func:`size_factor_structure` chose for a universe, and what it left out.

    Attributes
    ----------
    style_factors : list of str
        The style factors, in the order of the priority list.
    groups : dict
        ``"industry"`` and ``"country"``, where they became factors: the labels by (date, asset) with the
        thin groups pooled. A kind that is absent gets no factors.
    group_info : dict
        For each kind in ``groups``: ``labels`` (all labels in use), ``names`` (stocks behind each label on
        the latest date) and ``pooled`` (the original labels that are in a pool on the latest date).
    n_names : int
        Stocks a day's regression can use: the median of the last year.
    max_free_factors, n_free_factors : int
        The free parameters the universe has room for, and those of the chosen structure: the market, one
        less than the labels of each group, and the styles.
    min_assets : int
        Stocks a day needs for its regression, 2.5 per free parameter: ``FactorRiskModel(min_assets=...)``.
    weights_known : bool
        Whether the weight column is known for at least half of the stocks with a return.
    coverage, stability : Series
        For every characteristic: the smallest share of stocks with a value on the dates that were checked,
        and the rank correlation of its values a month apart.
    left_out : dict
        Why a group or a characteristic is not a factor, in words: one entry for ``"industry"`` or
        ``"country"`` when its labels gave no factor (none when the column holds a single label
        throughout, which is no candidate), and one for every characteristic of the table and every name
        of the priority list that is not among ``style_factors``.
    as_of : Timestamp
        The latest date with a return.
    fine_industries : bool
        Whether the industry labels are those of ``fine_industry_col``, with the rest of each sector.
    """

    style_factors: List[str]
    groups: Dict[str, pd.Series]
    group_info: Dict[str, Dict[str, Any]]
    n_names: int
    max_free_factors: int
    n_free_factors: int
    min_assets: int
    weights_known: bool
    coverage: pd.Series
    stability: pd.Series
    left_out: Dict[str, str] = field(default_factory=dict)
    as_of: Optional[pd.Timestamp] = None
    fine_industries: bool = False

    def apply(self, panel: pd.DataFrame, styles: Optional[pd.DataFrame] = None, prefix: str = "risk_") -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        The panel a model is fitted on, and the arguments that describe the structure to it.

        Returns the panel with the chosen style columns joined from ``styles`` (when they are not in it
        already) and one column ``<prefix><kind>`` per group, and a dict with ``style_factors``,
        ``industry_col``, ``country_col`` and ``min_assets`` for
        :class:`~factorlab.risk.factor_model.FactorRiskModel`.
        """
        out = panel.copy()
        missing = [name for name in self.style_factors if name not in out.columns]
        if missing:
            if styles is None or any(name not in styles.columns for name in missing):
                raise ValueError(f"The style column(s) {missing} are neither in the panel nor in `styles`.")
            out = out.join(styles[missing], how="left")
        columns: Dict[str, Optional[str]] = {"industry": None, "country": None}
        for kind, labels in self.groups.items():
            columns[kind] = f"{prefix}{kind}"
            out[columns[kind]] = labels.reindex(out.index)
        return out, {
            "style_factors": list(self.style_factors),
            "industry_col": columns["industry"],
            "country_col": columns["country"],
            "min_assets": int(self.min_assets),
        }

    def describe(self) -> str:
        """The structure in a few words: ``"market, 4 industries, 5 countries, 8 styles"``."""
        parts = ["market"]
        for kind, plural in (("industry", "industries"), ("country", "countries")):
            if kind in self.group_info:
                parts.append(f"{len(self.group_info[kind]['labels'])} {plural}")
        n = len(self.style_factors)
        if n:
            parts.append(f"{n} style{'s' if n != 1 else ''}")
        return ", ".join(parts)


def size_factor_structure(
    panel: pd.DataFrame,
    styles: Optional[pd.DataFrame] = None,
    industry_col: Optional[str] = None,
    country_col: Optional[str] = None,
    return_col: str = "ret",
    weight_col: Optional[str] = None,
    universe_col: Optional[str] = None,
    names_per_factor: float = 3.0,
    min_group_names: int = 5,
    min_coverage: float = 0.8,
    min_stability: Optional[float] = 0.80,
    priority: Sequence[str] = STYLE_PRIORITY,
    use_styles: Optional[Sequence[str]] = None,
    check_dates: Optional[Sequence[Any]] = None,
    stability_until: Optional[Any] = None,
    lookback_bars: int = 1,
    pool_labels: Optional[Mapping[str, str]] = None,
    fine_industry_col: Optional[str] = None,
    min_fine_names: int = 10,
) -> FactorStructure:
    """
    Choose the factors a universe can carry: the market, the groups with enough stocks, then styles.

    Parameters
    ----------
    panel : DataFrame indexed by (date, asset)
        Needs ``return_col`` and the columns named below.
    styles : DataFrame indexed like the panel, optional
        Candidate style characteristics, one column each
        (:func:`~factorlab.risk.characteristics.style_characteristics`). Without it the structure has no
        style factor.
    industry_col, country_col : str, optional
        Label columns. A label is a factor of its own when it has ``min_group_names`` stocks; the others are
        pooled, point in time (:func:`~factorlab.risk.groups.fold_thin_groups`). A column in which a single
        label is left gives no factor, because it would repeat the market, and a column whose labels need
        more parameters than the universe has room for is dropped, countries before industries.
    return_col, weight_col, universe_col : str
        The return, the capitalization the regressions are weighted by, and the membership flag of the
        estimation universe. A stock counts on a day when it has a return, is a member, and, when the
        weight is known for at least half of the stocks with a return, has a positive weight.
    names_per_factor : float
        Stocks per free parameter, at least 2. 3 is the value the library was tested with: 20 stocks carry
        the market and five styles, 50 stocks about sixteen parameters.
    min_group_names : int
        Stocks a label needs to be a factor of its own.
    min_coverage : float
        A style is a candidate when this share of the stocks has a value on every date of ``check_dates``.
    min_stability : float, optional
        And when its values a month apart correlate at least this much across stocks
        (:func:`style_stability`). 0.80 is the bar of the USE4 notes; it leaves the 21-day reversal out,
        whose exposures turn over within the month. ``None`` switches the test off.
    priority : sequence of str
        The order in which candidates are given a place. Columns of ``styles`` that are not listed follow in
        their own order.
    use_styles : sequence of str, optional
        Take these styles instead of choosing: the tests of coverage and stability and the budget are then
        not applied to the styles.
    check_dates : sequence of dates, optional
        Dates on which the coverage is read. Default: the middle date with a return and the latest one, so
        that a style has half of the history behind it.
    stability_until : date, optional
        Last date that counts for the stability. Default: the latest date.
    lookback_bars : int
        Bars a review of the labels looks back over, and the span within which a stock's latest bar counts
        as today's. More than 1 for a market spread over several exchanges, where a holiday on one of them
        would otherwise hide its stocks.
    pool_labels : mapping, optional
        The label of the pool of each kind. Default ``"Other industries"`` and ``"Other countries"``.
    fine_industry_col, min_fine_names : str, int
        A finer classification inside ``industry_col`` (the 49 Fama-French industries inside the 12, GICS
        industries inside sectors) and the stocks one of its labels needs to be a factor of its own. Such a
        label leaves its sector; the rest of the sector stays one group (``"<sector>: other"``) under the
        bar of ``min_group_names``, and a sector none of whose industries is large enough keeps its own
        name. The finer labels are used when at least one of them is a factor and the universe has room
        for them beside every style that qualifies; otherwise the structure is the one of ``industry_col``
        alone and ``left_out["fine industries"]`` says why. On the S&P 500, 2016 to 2026, lists of ten
        stocks of one industry had 17% more risk against the index than the model with twelve sectors
        forecast, and 7% more with the 49 industries folded at ten stocks; no other kind of list changed.

    Returns
    -------
    FactorStructure
        With fewer than twice ``names_per_factor`` stocks its ``max_free_factors`` is below 2: there is
        room for the market alone, or for nothing, and the caller decides whether to fit a model at all.

    Examples
    --------
    >>> styles = style_characteristics(panel)
    >>> structure = size_factor_structure(panel, styles, industry_col="sector", weight_col="mkt_cap")
    >>> risk_panel, chosen = structure.apply(panel, styles)
    >>> model = FactorRiskModel(**chosen, weight_col="mkt_cap").fit(risk_panel)
    """
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise TypeError("panel must be a DataFrame indexed by (date, asset).")
    if float(names_per_factor) < 2.0:
        raise ValueError("names_per_factor must be at least 2: a regression needs more stocks than parameters.")
    if int(lookback_bars) < 1:
        raise ValueError("lookback_bars must be >= 1.")
    if int(min_group_names) < 1:
        raise ValueError("min_group_names must be >= 1.")
    if fine_industry_col is not None and industry_col is None:
        raise ValueError("fine_industry_col needs industry_col: the sectors its thin labels fall back to.")
    if fine_industry_col is not None and int(min_fine_names) < 2:
        raise ValueError("min_fine_names must be at least 2: a single stock is not an industry.")
    if fine_industry_col is not None and int(min_fine_names) < int(min_group_names):
        raise ValueError("min_fine_names must be at least min_group_names: an industry is not held to a lower bar than its sector.")
    needed = [c for c in (return_col, weight_col, universe_col, industry_col, country_col, fine_industry_col) if c is not None]
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing column(s): {missing}")
    if styles is None:
        styles = pd.DataFrame(index=panel.index)
    elif not styles.index.equals(panel.index):
        styles = styles.reindex(panel.index)

    level = panel.index.get_level_values(0)
    priced = panel[return_col].notna()
    if universe_col is not None:
        flag = panel[universe_col]
        member = flag.where(flag.notna(), False).astype(bool)
    else:
        member = pd.Series(True, index=panel.index)
    traded = priced.groupby(level=0).any()
    dates = traded.index[traded.to_numpy()].sort_values()        # the days with a return; the latest one is "today"
    if len(dates) == 0:
        raise ValueError("The panel has no return.")
    last_day = dates[-1]
    recent = level >= dates[-min(len(dates), 252)]

    # The stocks a day's regression can use
    has_weight = panel[weight_col] > 0.0 if weight_col is not None else pd.Series(False, index=panel.index)
    weights_known = bool(weight_col is not None and (priced & has_weight)[recent].sum() >= 0.5 * priced[recent].sum())
    estimated = priced & member & has_weight if weights_known else priced & member
    per_day = estimated[recent].groupby(level=0).sum()
    n_names = int(per_day.median()) if len(per_day) else 0
    max_params = int(n_names // float(names_per_factor))

    def latest_bar(frame: pd.DataFrame) -> pd.DataFrame:
        # Today's row of each stock, or its latest one while its exchange is closed (within `lookback_bars` bars)
        lately = frame.loc[frame.index.get_level_values(0) >= dates[-min(len(dates), int(lookback_bars))]]
        return lately.groupby(level=1).tail(1).droplevel(0)

    # Industries and countries with enough stocks become factors; thin ones are pooled, point in time
    pools = {**_POOL_LABELS, **{str(k): str(v) for k, v in (pool_labels or {}).items()}}
    groups: Dict[str, pd.Series] = {}
    info: Dict[str, Dict[str, Any]] = {}
    left_out: Dict[str, str] = {}
    for kind, col in (("industry", industry_col), ("country", country_col)):
        if col is None or panel[col].nunique(dropna=True) < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # a single label left over is handled just below
            folded = fold_thin_groups(panel, col, min_names=int(min_group_names), universe_col=universe_col,
                                      other=pools[kind], lookback_bars=int(lookback_bars))
        labels = sorted(str(v) for v in folded.dropna().unique())
        if len(labels) < 2:
            left_out[kind] = f"no {col} has {int(min_group_names)} stocks"
            continue
        today = latest_bar(pd.DataFrame({"own": panel[col], "factor": folded})[member.to_numpy()].dropna())
        counts = today["factor"].value_counts()
        pooled = sorted(str(v) for v in today.loc[today["own"].astype(str) != today["factor"].astype(str), "own"].unique())
        groups[kind] = folded
        info[kind] = {"labels": labels, "names": {str(k): int(v) for k, v in counts.items()}, "pooled": pooled}

    def group_params() -> int:
        # the factor returns of a group sum to zero against the market, so a group of n labels has n - 1 free ones
        return 1 + sum(len(g["labels"]) - 1 for g in info.values())

    for kind in ("country", "industry"):
        if kind in info and group_params() > max_params:
            left_out[kind] = f"{n_names} stocks leave no room for {len(info[kind]['labels'])} more factors"
            del groups[kind], info[kind]

    # Finer industries inside the sectors: candidates only, they are given a place after the styles are known
    finer: Optional[pd.Series] = None
    finer_info: Dict[str, Any] = {}
    if fine_industry_col is not None and "industry" in info:
        finer, finer_info, reason = _finer_groups(
            panel, fine_industry_col, industry_col, groups["industry"], member, latest_bar, universe_col,
            int(min_fine_names), int(min_group_names), pools["industry"], int(lookback_bars),
        )
        if finer is None:
            left_out["fine industries"] = reason
    elif fine_industry_col is not None:
        left_out["fine industries"] = "the industries themselves gave no factor"

    # Styles: known for most stocks on the dates that are checked, lasting a month, in the order of the priority
    order = [str(name) for name in priority] + [str(c) for c in styles.columns if str(c) not in set(map(str, priority))]
    if check_dates is None:
        checked = list(dict.fromkeys([dates[len(dates) // 2], last_day]))
    else:
        checked = list(dict.fromkeys(pd.Timestamp(day) for day in check_dates))
        if not checked:
            raise ValueError("check_dates is empty.")
    until = last_day if stability_until is None else pd.Timestamp(stability_until)
    if styles.shape[1]:
        cover = styles.notna()[member.to_numpy()].groupby(level=0).mean().sort_index()
        cover = cover.reindex(checked, method="ffill").fillna(0.0)
        known = cover.min()
        lasting = style_stability(styles, until=until)
    else:
        cover = pd.DataFrame(index=checked)
        known = pd.Series(dtype=float)
        lasting = pd.Series(dtype=float)
    stable = pd.Series(True, index=lasting.index) if min_stability is None else lasting >= float(min_stability)
    if use_styles is not None:
        qualified = [str(name) for name in use_styles]
        unknown = [name for name in qualified if name not in styles.columns]
        if unknown:
            raise ValueError(f"The panel cannot give the style(s) {unknown}. Available: {list(styles.columns)}.")
    else:
        qualified = [name for name in order if name in styles.columns and known[name] >= float(min_coverage) and stable[name]]
    fine_used = False
    if finer is not None:
        # an industry factor is worth less than a style that describes every stock, so the finer labels never
        # take the place of one
        extra = len(finer_info["labels"]) - len(info["industry"]["labels"])
        if group_params() + extra + len(qualified) <= max_params:
            groups["industry"], info["industry"], fine_used = finer, finer_info, True
        else:
            left_out["fine industries"] = (
                f"{n_names} stocks leave no room for {len(finer_info['labels'])} industries beside {len(qualified)} styles"
            )
    room = max(0, max_params - group_params())
    chosen = qualified if use_styles is not None else qualified[:room]
    for name in order:
        if name in chosen:
            continue
        if name not in styles.columns:
            left_out[name] = "the table of characteristics has no such column"
        elif use_styles is not None:
            left_out[name] = "not among the styles asked for"
        elif known[name] < float(min_coverage):
            when = next(day for day in checked if cover.loc[day, name] < float(min_coverage))
            left_out[name] = f"known for {cover.loc[when, name]:.0%} of the stocks on {when:%Y-%m-%d}"
        elif not np.isfinite(lasting[name]):
            left_out[name] = f"too little history before {until:%Y-%m-%d} to tell whether its values last a month"
        elif not stable[name]:
            left_out[name] = (f"unstable: its values a month apart correlate {round(float(lasting[name]), 2) + 0.0:.2f} "
                              f"across stocks, below {float(min_stability):.2f}")
        else:
            left_out[name] = f"no room: {n_names} stocks carry {max_params} free factors"

    n_params = group_params() + len(chosen)
    return FactorStructure(
        style_factors=chosen,
        groups=groups,
        group_info=info,
        n_names=n_names,
        max_free_factors=max_params,
        n_free_factors=n_params,
        min_assets=max(2, min(n_names, int(np.ceil(2.5 * n_params)))),
        weights_known=weights_known,
        coverage=known,
        stability=lasting,
        left_out=left_out,
        as_of=pd.Timestamp(last_day),
        fine_industries=fine_used,
    )


def _finer_groups(
    panel: pd.DataFrame,
    fine_col: str,
    sector_col: str,
    sectors: pd.Series,
    member: pd.Series,
    latest_bar: Any,
    universe_col: Optional[str],
    min_fine: int,
    min_sector: int,
    pool: str,
    lookback_bars: int,
) -> Tuple[Optional[pd.Series], Dict[str, Any], str]:
    """
    The industries of ``fine_col`` that have enough stocks, with the rest of every sector as one group.

    ``sectors`` are the labels of ``sector_col`` after their own folding, so a sector that is too thin to be a
    factor is already in the common pool and its industries start from there. Returns ``(None, {}, reason)``
    when no industry is ever large enough.
    """
    suffix = ": other"
    own = panel[fine_col].astype(object)
    unlabelled = own.isna()
    # a stock without a finer label is an industry of its own: never large enough, so it stays with its sector
    assets = pd.Series(panel.index.get_level_values(1).astype(str), index=panel.index)
    own = own.where(~unlabelled, "(no industry) " + assets)
    work = pd.DataFrame({"fine": own, "sector": sectors}, index=panel.index)
    work.loc[work["sector"].isna(), "fine"] = None            # no sector: no industry either
    if universe_col is not None:
        work[universe_col] = panel[universe_col]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        folded = fold_thin_groups(work, "fine", parent_col="sector", min_names=min_fine, min_pool_names=min_sector,
                                  universe_col=universe_col, other=pool, pool_suffix=suffix, lookback_bars=lookback_bars)
    named = work["fine"].notna() & ~unlabelled
    kept = folded.notna() & named & (folded.astype(str) == work["fine"].astype(str))
    if not kept.any():
        return None, {}, f"no label of {fine_col} has {min_fine} stocks"

    # the rest of a sector that never loses an industry is the sector itself: it keeps the sector's name
    split = set(work.loc[kept, "sector"].dropna().astype(str).unique())
    in_use = set(folded.dropna().astype(str).unique())
    rename: Dict[str, str] = {}
    for name in sorted(str(v) for v in work["sector"].dropna().unique()):
        if name not in split and f"{name}{suffix}" in in_use and (name not in in_use or name == pool):
            rename[f"{name}{suffix}"] = name
    if rename:
        folded = folded.map(lambda v: rename.get(v, v) if isinstance(v, str) else v)
    labels = sorted(str(v) for v in folded.dropna().unique())
    if len(labels) < 2:
        return None, {}, f"a single label of {fine_col} is left"
    today = latest_bar(pd.DataFrame({"own": work["fine"], "factor": folded, "named": named})[member.to_numpy()].dropna())
    counts = today["factor"].value_counts()
    moved = today["named"].astype(bool) & (today["own"].astype(str) != today["factor"].astype(str))
    pooled = sorted(today.loc[moved, "own"].astype(str).unique())
    return folded, {"labels": labels, "names": {str(k): int(v) for k, v in counts.items()}, "pooled": pooled}, ""
