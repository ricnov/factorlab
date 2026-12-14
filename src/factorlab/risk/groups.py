"""
Industry and country labels for a factor risk model: folding thin groups.

Every label of an industry or country column becomes a factor of
:class:`~factorlab.risk.factor_model.FactorRiskModel`, estimated each day from
the stocks that carry the label. A label with a handful of stocks gives a
factor that is mostly the specific returns of those stocks. Finer industries
describe risk better only as long as enough stocks stand behind each of them,
which is why the Barra models avoid thin industries (USE4 methodology notes).

:func:`fold_thin_groups` keeps the labels with enough stocks and folds the
others, point in time, into the rest of their sector (``"<sector>: other"``)
or into one common label. It works for any classification and any market: the
labels and their parents are read from the panel, nothing is tied to US data.
"""
from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["fold_thin_groups"]


def _codes(values: pd.Series, what: str) -> Tuple[np.ndarray, List[str]]:
    cat = pd.Categorical(values)
    names = [str(c) for c in cat.categories]
    if len(set(names)) != len(names):
        raise ValueError(f"The labels of '{what}' are not unique once converted to text.")
    return np.asarray(cat.codes, dtype=np.int64), names


def fold_thin_groups(
    panel: pd.DataFrame,
    group_col: str,
    parent_col: Optional[str] = None,
    min_names: int = 10,
    min_keep: Optional[int] = None,
    universe_col: Optional[str] = None,
    review_months: Sequence[int] = (1,),
    other: str = "Other",
    pool_suffix: str = ": other",
    return_table: bool = False,
) -> Union[pd.Series, Tuple[pd.Series, pd.DataFrame]]:
    """
    Fold the labels of ``group_col`` that have too few stocks into larger groups, point in time.

    The labels are reviewed on the first date of the panel and then on the first date of every
    month in ``review_months`` (once a year by default). A review counts the stocks of each label
    on that date and decides the labels of all rows until the next review, so nothing depends on
    later data: folding a longer panel never changes the labels of earlier dates.

    At a review

    1. a label gets a factor of its own with ``min_names`` stocks or more, and keeps it for as long
       as it has at least ``min_keep``. The two thresholds stop a label near the limit from
       appearing and disappearing every year;
    2. the stocks of the other labels are pooled by ``parent_col`` (the sector of an industry, the
       region of a country) under the label ``"<parent><pool_suffix>"``, for example
       ``"Manuf: other"``. The parent is read stock by stock, so the fine classification does not
       have to be nested in the coarse one. A pool is kept by the same two thresholds;
    3. the stocks of a pool that is too small join the kept label that has the most stocks of the
       same parent, and when the parent has none, the common label ``other``. Without
       ``parent_col`` every thin label goes to ``other`` directly.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)``.
    group_col : str
        Column with the labels to fold (fine industries, countries).
    parent_col : str, optional
        Column with a coarser label of the same stock (sector, region).
    min_names : int
        Stocks a label or a pool needs to get a factor of its own.
    min_keep : int, optional
        Stocks below which a label or a pool loses its factor again. Default
        ``max(3, min_names // 2)``; pass ``min_names`` for no memory.
    universe_col : str, optional
        Boolean column of the estimation universe. Only its stocks are counted; every row is
        folded. Give the model's ``universe_col``.
    review_months : sequence of int
        Calendar months (1 to 12) whose first date is a review. Empty: one review on the first
        date only.
    other : str
        Label of the common pool.
    pool_suffix : str
        Text added to a parent label to name its pool.
    return_table : bool
        Also return what every review decided.

    Returns
    -------
    folded : pd.Series
        Indexed like the panel. Rows without a label keep a missing value.
    table : pd.DataFrame
        Only with ``return_table``: one row per review date, parent and label with ``n_names``
        (stocks of the universe on the review date) and ``folded`` (the label they got).

    Notes
    -----
    ``other`` collects stocks that have nothing in common, and it is kept however small it is: a
    warning tells when it is thin. A fine label that equals a pool label or ``other`` shares its
    factor. The folded labels change at reviews; the factor of a label that appears is phased in
    by the model like any factor that starts late.

    Examples
    --------
    >>> panel["industry49"] = fold_thin_groups(panel, "ff49", parent_col="ff12", min_names=10,
    ...                                        universe_col="in_universe")              # doctest: +SKIP
    >>> FactorRiskModel(styles, industry_col="industry49", weight_col="mkt_cap",
    ...                 universe_col="in_universe").fit(panel)                          # doctest: +SKIP
    """
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise TypeError("panel must be a DataFrame indexed by (date, asset).")
    missing = [c for c in (group_col, parent_col, universe_col) if c is not None and c not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing column(s): {missing}")
    if parent_col is not None and parent_col == group_col:
        raise ValueError("group_col and parent_col name the same column.")
    min_names = int(min_names)
    min_keep = min(max(min_names, 1), max(3, min_names // 2)) if min_keep is None else int(min_keep)
    if min_names < 1 or not 1 <= min_keep <= min_names:
        raise ValueError("min_names must be >= 1 and min_keep between 1 and min_names.")
    months = sorted({int(m) for m in review_months})
    if any(m < 1 or m > 12 for m in months):
        raise ValueError("review_months must hold calendar months, 1 to 12.")
    if len(panel) == 0:
        raise ValueError("panel is empty.")

    lab, lab_names = _codes(panel[group_col], group_col)
    L = len(lab_names)
    if L == 0:
        raise ValueError(f"Column '{group_col}' holds no label.")
    if parent_col is not None:
        par, par_names = _codes(panel[parent_col], parent_col)
    else:
        par, par_names = np.full(len(panel), -1, dtype=np.int64), []
    P = len(par_names)
    vocab = np.asarray(lab_names + [f"{name}{pool_suffix}" for name in par_names] + [str(other)], dtype=object)
    OTHER = L + P
    if universe_col is not None:
        flag = panel[universe_col]
        univ = flag.where(flag.notna(), False).astype(bool).to_numpy()
    else:
        univ = np.ones(len(panel), dtype=bool)

    level = panel.index.get_level_values(0)
    if not pd.api.types.is_datetime64_any_dtype(level.dtype):
        raise TypeError("The first index level of the panel must hold dates.")
    date_code, dates = pd.factorize(pd.DatetimeIndex(level), sort=True)
    dates = pd.DatetimeIndex(dates)
    order = np.argsort(date_code, kind="stable")
    starts = np.searchsorted(date_code[order], np.arange(len(dates) + 1))
    period = dates.year * 12 + dates.month
    first_of_month = np.r_[True, period[1:] != period[:-1]]
    reviews = np.flatnonzero(first_of_month & np.isin(dates.month, months))
    reviews = np.unique(np.r_[0, reviews])

    out = np.full(len(panel), -1, dtype=np.int64)
    kept_l = np.zeros(L, dtype=bool)
    kept_p = np.zeros(P, dtype=bool)
    target = np.full(P, -1, dtype=np.int64)
    rows: List[pd.DataFrame] = []
    thin_other: List[int] = []
    single = 0

    def fold(l: np.ndarray, p: np.ndarray) -> np.ndarray:
        res = np.full(len(l), OTHER, dtype=np.int64)
        if P:
            has_p = p >= 0
            pp = np.where(has_p, p, 0)
            res = np.where(has_p & (target[pp] >= 0), target[pp], res)
            res = np.where(has_p & kept_p[pp], L + pp, res)
        res = np.where(kept_l[np.where(l >= 0, l, 0)], l, res)
        res[l < 0] = -1
        return res

    for i, rc in enumerate(reviews):
        day = order[starts[rc]:starts[rc + 1]]
        day = day[univ[day] & (lab[day] >= 0)]
        n_l = np.bincount(lab[day], minlength=L)
        kept_l = n_l >= np.where(kept_l, min_keep, min_names)
        if P:
            is_kept, has_p = kept_l[lab[day]], par[day] >= 0
            n_p = np.bincount(par[day][~is_kept & has_p], minlength=P)
            kept_p = n_p >= np.where(kept_p, min_keep, min_names)
            # a pool that is too small joins the kept label with the most stocks of the same parent
            pair = np.zeros((P, L), dtype=np.int64)
            np.add.at(pair, (par[day][is_kept & has_p], lab[day][is_kept & has_p]), 1)
            target = np.where(pair.max(axis=1) > 0, pair.argmax(axis=1), -1)
        nxt = reviews[i + 1] if i + 1 < len(reviews) else len(dates)
        seg = order[starts[rc]:starts[nxt]]
        out[seg] = fold(lab[seg], par[seg])

        day_out = out[day]
        n_other = int(np.sum(vocab[day_out] == vocab[OTHER])) if len(day) else 0
        if 0 < n_other < min_keep:
            thin_other.append(n_other)
        if len(day) and len(np.unique(vocab[day_out])) < 2:
            single += 1
        if return_table and len(day):
            key, count = np.unique(np.stack([par[day], lab[day]]), axis=1, return_counts=True)
            rows.append(pd.DataFrame({
                "review_date": dates[rc],
                "parent": [par_names[p] if p >= 0 else None for p in key[0]],
                "label": [lab_names[l] for l in key[1]],
                "n_names": count,
                "folded": vocab[fold(key[1], key[0])],
            }))

    if thin_other:
        warnings.warn(
            f"fold_thin_groups: '{other}' holds fewer than {min_keep} stocks on {len(thin_other)} of {len(reviews)} "
            f"review dates (as few as {min(thin_other)}). Its factor is estimated from very few stocks: lower "
            "min_names, or give a coarser parent_col.",
            RuntimeWarning,
            stacklevel=2,
        )
    if single:
        warnings.warn(
            f"fold_thin_groups: one label only is left on {single} of {len(reviews)} review dates; as a factor it "
            "would repeat the market factor. Lower min_names.",
            RuntimeWarning,
            stacklevel=2,
        )

    values = np.full(len(panel), None, dtype=object)
    has = out >= 0
    values[has] = vocab[out[has]]
    folded = pd.Series(values, index=panel.index, name=group_col)
    if not return_table:
        return folded
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["review_date", "parent", "label", "n_names", "folded"]
    )
    return folded, table
