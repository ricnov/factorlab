"""
Signal monitor: what the factors and the stock-level signal say on the latest date, and what
changed since the last look.

The monitor answers three questions for a run made every day:

1. **Which factors have evidence behind them?** :func:`factor_evidence` measures each factor's
   information coefficient against realised forward returns, with a standard error that allows
   for overlapping horizons, and corrects for the number of factors tested (Benjamini-Yekutieli
   false discovery rate). Only returns that have fully played out are used, so the last
   ``horizon`` days of signals are never scored.
2. **What does the signal say today?** :func:`signal_snapshot` ranks the assets on the latest
   date and marks the long and short groups.
3. **What is new?** :func:`build_signal_report` compares today with the previous trading days
   and with the stored summary of the previous run: factors that started or stopped passing,
   names that entered or left a group, a regime change, stale data, and history that was
   revised after the fact.

With a factor risk model (``risk_model=``) the report also says how risky the long-short
portfolio of today's two groups is predicted to be and where that risk comes from
(:func:`signal_risk`).

>>> state = load_signal_state("reports/signal_state.json")
>>> report = build_signal_report(panel[factor_cols], panel["fwd_ret_21"], score="composite_alpha",
...                              horizon=21, previous=previous_summary(state, as_of=None))
>>> write_signal_report(report, "reports")      # latest.html, latest.json, whats_new.md, state

A daily check is a sequence of tests. A factor that crosses the line one day and falls back the
next is noise, so every status carries the number of consecutive runs it has held.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.factors.analysis.ic import _ic_by_date, _newey_west_se_mean

__all__ = [
    "SignalReport",
    "benjamini_yekutieli",
    "build_signal_report",
    "cross_sectional_ic",
    "describe_regime",
    "factor_evidence",
    "load_signal_state",
    "long_short_weights",
    "previous_summary",
    "signal_changes",
    "signal_risk",
    "signal_snapshot",
    "update_signal_state",
    "write_signal_report",
]

_STATE_VERSION = 1

#: Names shown for the sources of predicted risk (the groups of a factor risk model).
_RISK_SOURCES: Dict[str, str] = {
    "market": "Market", "industry": "Industries", "country": "Countries", "style": "Styles", "specific": "Stock-specific",
}


# --------------------------------------------------------------------------- factor evidence


def cross_sectional_ic(
    factors: Union[pd.Series, pd.DataFrame],
    forward_returns: pd.Series,
    method: str = "spearman",
    min_names: int = 5,
) -> pd.DataFrame:
    """
    Information coefficient per date for every factor column, without a Python loop over dates.

    Parameters
    ----------
    factors : pd.Series or pd.DataFrame
        Factor values on a MultiIndex (date, asset) panel. The value at date t must use data <= t.
    forward_returns : pd.Series
        Return earned after date t (for example over (t, t + 21]) on the same panel. Missing
        where the return has not been realised yet.
    method : {"spearman", "pearson"}
        Rank correlation (ties get the average rank) or linear correlation.
    min_names : int
        Dates with fewer assets that have both a factor value and a return give NaN.

    Returns
    -------
    pd.DataFrame indexed by date, one column per factor.
    """
    if method not in {"spearman", "pearson"}:
        raise ValueError("method must be 'spearman' or 'pearson'.")
    frame = factors.to_frame(factors.name or "factor") if isinstance(factors, pd.Series) else factors
    if not isinstance(frame.index, pd.MultiIndex):
        raise ValueError("factors must be indexed by (date, asset).")
    if int(min_names) < 3:
        raise ValueError("min_names must be at least 3.")
    target_series = forward_returns if forward_returns.index.equals(frame.index) else forward_returns.reindex(frame.index)
    target = target_series.to_numpy(dtype="float64")
    dates, by_col = _ic_by_date(frame, target, method=method, min_names=int(min_names))
    out = {column: ic for column, (ic, _) in by_col.items()}
    return pd.DataFrame(out, index=pd.Index(dates, name=frame.index.names[0] or "date"))


def benjamini_yekutieli(p_values: pd.Series) -> pd.Series:
    """
    False-discovery-rate q-values that stay valid when the tests are correlated
    (Benjamini and Yekutieli 2001), as recommended for factor research by Harvey, Liu and Zhu (2016).

    A factor with ``q <= 0.10`` belongs to a set in which at most about 10% are expected to be
    false discoveries. Missing p-values are ignored and stay missing.
    """
    p = pd.Series(p_values, dtype="float64")
    valid = p.dropna()
    q = pd.Series(np.nan, index=p.index, dtype="float64")
    m = len(valid)
    if m == 0:
        return q
    if ((valid < 0.0) | (valid > 1.0)).any():
        raise ValueError("p-values must lie in [0, 1].")
    order = np.argsort(valid.to_numpy(), kind="mergesort")
    ranked = valid.to_numpy()[order]
    harmonic = float(np.sum(1.0 / np.arange(1, m + 1)))
    raw = np.minimum(1.0, ranked * m * harmonic / np.arange(1, m + 1))
    adjusted = np.minimum.accumulate(raw[::-1])[::-1]
    q.loc[valid.index[order]] = adjusted
    return q


def _mean_test(ic: np.ndarray, horizon: int, sign: Optional[int] = None) -> Tuple[float, float, float]:
    """Mean, Newey-West t-statistic and p-value (two-sided, or one-sided when ``sign`` is +/-1) of an IC series."""
    n = len(ic)
    if n < 2:
        return (float(ic.mean()) if n else np.nan), np.nan, np.nan
    mean = float(ic.mean())
    se = _newey_west_se_mean(ic, max_lags=max(int(horizon) - 1, 0))
    if not np.isfinite(se) or se <= 0.0:
        return mean, np.nan, np.nan
    t_stat = mean / se
    # With an h-day horizon only about n / h of the observations are independent, so the
    # reference distribution is Student's t with that many degrees of freedom, not the normal.
    dof = max(n // max(int(horizon), 1) - 1, 1)
    from scipy import stats

    if sign in (-1, 1):
        p_val = float(stats.t.sf(float(sign) * t_stat, dof))
    else:
        p_val = float(2.0 * stats.t.sf(abs(t_stat), dof))
    return mean, float(t_stat), p_val


def factor_evidence(
    factors: Union[pd.Series, pd.DataFrame],
    forward_returns: pd.Series,
    horizon: int = 21,
    recent: int = 252,
    fdr: float = 0.10,
    min_names: int = 5,
    min_dates: int = 60,
    method: str = "spearman",
    ic: Optional[pd.DataFrame] = None,
    signs: Optional[Mapping[Any, int]] = None,
) -> pd.DataFrame:
    """
    Evidence that each factor predicts forward returns, corrected for the number of factors tested.

    Parameters
    ----------
    factors, forward_returns, method, min_names
        See :func:`cross_sectional_ic`. ``forward_returns`` must be the return over the next
        ``horizon`` bars, missing where it is not realised yet; those dates are left out.
    horizon : int
        Forecast horizon in bars. Overlapping horizons make consecutive ICs correlated; the
        t-statistic uses Newey-West standard errors with ``horizon - 1`` lags and the p-value a
        Student's t with ``n_dates / horizon - 1`` degrees of freedom.
    recent : int
        Number of latest realised dates used for the "recent" columns.
    fdr : float
        False discovery rate. A factor is ``significant`` when its Benjamini-Yekutieli q-value
        is at or below this level.
    min_dates : int
        Factors with fewer realised IC dates are reported but not tested.
    ic : pd.DataFrame, optional
        Precomputed output of :func:`cross_sectional_ic` for the same inputs.
    signs : mapping, optional
        Optional pre-committed directional signs ``{factor_name: +1 or -1}`` for one-sided tests.

    Returns
    -------
    pd.DataFrame indexed by factor, strongest first, with columns
        mean_ic, ic_std, t_stat, p_value, q_value, significant, recent_ic, recent_t_stat,
        hit_rate, n_dates, last_date.
    ``attrs`` holds horizon, fdr, n_tested, method and recent.

    Notes
    -----
    The whole history is used, so a factor that passes has evidence in sample; it has not been
    traded out of sample. Composite scores built from the same factors are tests too and should
    be passed in with them so the correction counts them.
    """
    if int(horizon) < 1:
        raise ValueError("horizon must be at least 1.")
    if not 0.0 < float(fdr) < 1.0:
        raise ValueError("fdr must be between 0 and 1.")
    ic_frame = cross_sectional_ic(factors, forward_returns, method=method, min_names=min_names) if ic is None else ic
    sign_map = dict(signs or {})
    rows: Dict[Any, Dict[str, Any]] = {}
    for column in ic_frame.columns:
        series = ic_frame[column].dropna()
        values = series.to_numpy(dtype="float64")
        n = len(values)
        col_sign = sign_map.get(column)
        dir_mult = -1.0 if (col_sign is not None and float(col_sign) < 0.0) else 1.0
        mean, t_stat, p_value = _mean_test(values, horizon, sign=col_sign)
        recent_mean, recent_t, _ = _mean_test(values[-int(recent):], horizon, sign=col_sign) if n else (np.nan, np.nan, np.nan)
        tested = n >= int(min_dates) and np.isfinite(t_stat)
        rows[column] = {
            "mean_ic": mean,
            "ic_std": float(values.std(ddof=1)) if n > 1 else np.nan,
            "t_stat": t_stat if tested else np.nan,
            "p_value": p_value if tested else np.nan,
            "recent_ic": recent_mean,
            "recent_t_stat": recent_t,
            "hit_rate": float(((values * dir_mult) > 0.0).mean()) if n else np.nan,
            "n_dates": n,
            "last_date": series.index[-1] if n else pd.NaT,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    if table.empty:
        table = pd.DataFrame(columns=["mean_ic", "ic_std", "t_stat", "p_value", "recent_ic", "recent_t_stat", "hit_rate", "n_dates", "last_date"])
    table["q_value"] = benjamini_yekutieli(table["p_value"])
    table["significant"] = (table["q_value"] <= float(fdr)).fillna(False).astype(bool)
    table = table[["mean_ic", "ic_std", "t_stat", "p_value", "q_value", "significant", "recent_ic", "recent_t_stat", "hit_rate", "n_dates", "last_date"]]
    order = table["t_stat"].abs().sort_values(ascending=False, na_position="last", kind="mergesort").index
    table = table.loc[order]
    table.index.name = "factor"
    table.attrs.update(
        {"horizon": int(horizon), "fdr": float(fdr), "n_tested": int(table["p_value"].notna().sum()), "method": method, "recent": int(recent)}
    )
    return table


# --------------------------------------------------------------------------- today's signal


def _group_size(n_names: int, quantile: float, top_n: Optional[int]) -> int:
    size = int(top_n) if top_n is not None else int(round(float(quantile) * n_names))
    return int(max(1, min(size, n_names // 2))) if n_names >= 2 else 0


def _sides(scores: pd.Series, quantile: float, top_n: Optional[int]) -> pd.Series:
    """'long' for the highest scores, 'short' for the lowest, 'neutral' in between; names without a score are left out."""
    valid = scores.dropna()
    side = pd.Series("neutral", index=valid.index, dtype=object)
    size = _group_size(len(valid), quantile, top_n)
    if size:
        # Ties are broken by name so the groups do not depend on the order of the input.
        ordered = valid.rename_axis("asset").reset_index().sort_values([valid.name or 0, "asset"], ascending=[False, True])["asset"]
        side.loc[ordered.iloc[:size].to_numpy()] = "long"
        side.loc[ordered.iloc[-size:].to_numpy()] = "short"
    return side


def long_short_weights(scores: pd.Series, quantile: float = 0.2, top_n: Optional[int] = None) -> pd.Series:
    """
    The long-short portfolio of one date's scores: the long group of :func:`signal_snapshot` equally
    weighted and summing to one, the short group to minus one.

    ``scores`` is indexed by asset. Returns the non-zero weights; empty when fewer than two assets
    have a score.
    """
    clean = pd.to_numeric(scores, errors="coerce").replace([np.inf, -np.inf], np.nan)
    side = _sides(clean, quantile, top_n)
    longs, shorts = side.index[side == "long"], side.index[side == "short"]
    if len(longs) == 0 or len(shorts) == 0:
        return pd.Series(dtype=float)
    weights = pd.Series(0.0, index=side.index)
    weights.loc[longs] = 1.0 / len(longs)
    weights.loc[shorts] = -1.0 / len(shorts)
    return weights[weights != 0.0]


def _wide_scores(scores: pd.Series) -> pd.DataFrame:
    if not isinstance(scores, pd.Series) or not isinstance(scores.index, pd.MultiIndex):
        raise ValueError("scores must be a Series indexed by (date, asset).")
    wide = pd.to_numeric(scores, errors="coerce").replace([np.inf, -np.inf], np.nan).unstack(level=1).sort_index()
    wide.columns = [str(column) for column in wide.columns]
    return wide


def signal_snapshot(
    scores: pd.Series,
    as_of: Optional[Union[str, pd.Timestamp]] = None,
    components: Optional[pd.DataFrame] = None,
    quantile: float = 0.2,
    top_n: Optional[int] = None,
    lookbacks: Sequence[int] = (1, 5, 21),
    min_names: int = 5,
) -> pd.DataFrame:
    """
    The signal on the latest date: score, rank, group, and how each moved.

    Parameters
    ----------
    scores : pd.Series
        Signal on a MultiIndex (date, asset) panel; higher means more attractive.
    as_of : date, optional
        Use the latest date on or before this one that has at least ``min_names`` scores.
        Default: the latest such date in the data.
    components : pd.DataFrame, optional
        Columns on the same panel (for example the sleeves behind a composite) to show next to
        the score.
    quantile, top_n
        Size of the long and short groups: a share of the names, or a fixed count.
    lookbacks : sequence of int
        Trading days back to compare with.

    Returns
    -------
    pd.DataFrame indexed by asset, best first, with columns score, rank (1 is best),
    percentile, side, and for each lookback k: ``score_chg_{k}d``, ``rank_chg_{k}d`` (positive
    means the name moved up) and ``side_{k}d_ago``; then the component columns.
    ``attrs`` holds as_of, n_names, group_size and reference_dates.
    """
    wide = _wide_scores(scores)
    enough = wide.index[wide.notna().sum(axis=1) >= int(min_names)]
    if as_of is not None:
        enough = enough[enough <= pd.Timestamp(as_of)]
    if len(enough) == 0:
        raise ValueError(f"No date has at least {min_names} scores" + (f" on or before {pd.Timestamp(as_of).date()}." if as_of is not None else "."))
    date = enough[-1]
    position = wide.index.get_loc(date)
    today = wide.loc[date].dropna().rename("score")
    snapshot = today.to_frame()
    snapshot["rank"] = today.rank(ascending=False, method="min").astype(int)
    snapshot["percentile"] = today.rank(pct=True)
    snapshot["side"] = _sides(today, quantile, top_n)

    reference_dates: Dict[str, str] = {}
    for k in lookbacks:
        k = int(k)
        if k < 1:
            raise ValueError("lookbacks must be positive.")
        if position - k < 0:
            snapshot[f"score_chg_{k}d"] = np.nan
            snapshot[f"rank_chg_{k}d"] = np.nan
            snapshot[f"side_{k}d_ago"] = None
            continue
        past_date = wide.index[position - k]
        past = wide.iloc[position - k].dropna().rename("score")
        reference_dates[f"{k}d"] = past_date.strftime("%Y-%m-%d")
        snapshot[f"score_chg_{k}d"] = today - past.reindex(today.index)
        snapshot[f"rank_chg_{k}d"] = past.rank(ascending=False, method="min").reindex(today.index) - snapshot["rank"]
        snapshot[f"side_{k}d_ago"] = _sides(past, quantile, top_n).reindex(today.index)

    if components is not None:
        level = components.index.get_level_values(0)
        at_date = components[level == date]
        at_date = at_date.set_axis(at_date.index.get_level_values(1).astype(str))
        for column in components.columns:
            snapshot[str(column)] = pd.to_numeric(at_date[column], errors="coerce").reindex(snapshot.index)

    snapshot = snapshot.rename_axis("asset").reset_index().sort_values(["rank", "asset"]).set_index("asset")
    snapshot.attrs.update(
        {
            "as_of": date.strftime("%Y-%m-%d"),
            "n_names": int(len(today)),
            "group_size": _group_size(len(today), quantile, top_n),
            "reference_dates": reference_dates,
        }
    )
    return snapshot


def signal_changes(snapshot: pd.DataFrame, lookback: int = 1) -> Dict[str, List[str]]:
    """
    Names that entered or left the long and short groups against ``lookback`` trading days ago.

    Returns a dict with ``entered_long``, ``left_long``, ``entered_short`` and ``left_short``.
    A name without a score on the earlier date counts as entering.
    """
    column = f"side_{int(lookback)}d_ago"
    if column not in snapshot.columns:
        raise ValueError(f"The snapshot has no '{column}' column; pass lookbacks=({int(lookback)}, ...) to signal_snapshot.")
    now, before = snapshot["side"], snapshot[column]
    if before.isna().all():
        return {"entered_long": [], "left_long": [], "entered_short": [], "left_short": []}
    result: Dict[str, List[str]] = {}
    for side in ("long", "short"):
        result[f"entered_{side}"] = sorted(snapshot.index[(now == side) & (before != side)])
        result[f"left_{side}"] = sorted(snapshot.index[(now != side) & (before == side)])
    return result


def _share(value: float, digits: int = 0, signed: bool = False) -> str:
    """A share as a percentage, without the minus sign of a rounded zero."""
    rounded = round(float(value), int(digits) + 2) + 0.0
    sign = "+" if signed and rounded != 0.0 else ""
    return f"{rounded:{sign}.{int(digits)}%}"


def _plain(name: Any, capital: bool = False) -> str:
    """A column name as words: ``residual_volatility`` reads "residual volatility"."""
    text = str(name).replace("_", " ")
    return text[:1].upper() + text[1:] if capital else text


def signal_risk(
    risk_model: Any,
    snapshot: pd.DataFrame,
    as_of: Optional[Union[str, pd.Timestamp]] = None,
    top: int = 5,
    source_names: Optional[Mapping[str, str]] = None,
    max_stale: int = 5,
) -> Optional[Dict[str, Any]]:
    """
    Predicted risk of the long-short portfolio of a snapshot's two groups, and where it comes from.

    Parameters
    ----------
    risk_model : object
        A fitted factor risk model: anything with ``decompose(weights, date)`` that returns what
        :meth:`factorlab.risk.FactorRiskModel.decompose` returns (``total_vol``,
        ``group_contribution``, ``factor_contribution``, ``exposures``, ``uncovered``, ``date``).
    snapshot : pd.DataFrame
        Output of :func:`signal_snapshot`. Each group is equally weighted; the long group sums to
        one and the short group to minus one.
    as_of : date, optional
        Date of the forecast. Default: the snapshot's own date.
    top : int
        Number of factors listed, by the size of their share of the predicted variance.
    source_names : mapping, optional
        Names shown for the groups of factors, for example ``{"industry": "Sectors"}`` when the
        model's industries are sectors. Default: Market, Industries, Countries, Styles,
        Stock-specific.
    max_stale : int
        A stock whose exchange was closed on ``as_of`` has no forecast on that date. The forecast
        is then taken from the latest of the ``max_stale`` model dates before it on which every
        name of the two groups has one (the model must list its dates in ``dates_``). When there
        is none, the names without a forecast are left out and listed in ``uncovered``.

    Returns
    -------
    dict or None
        ``None`` when a group is empty or the model has no forecast for these names on that date.
        Otherwise plain numbers and text only, so that the run summary can store it: ``date``
        (the model date the forecast is from), ``volatility`` (annualized), ``sources`` (share of
        the predicted variance per group of factors and for ``specific``; the shares sum to one
        and a negative one offsets other risk), ``source_names`` (the name shown for each
        source), ``factors`` (``factor``, ``group``, ``exposure`` and ``share`` of the ``top``
        factors), ``n_long``, ``n_short`` and ``uncovered`` (names of the two groups the model
        has no forecast for; they are left out).
    """
    if not hasattr(risk_model, "decompose"):
        raise ValueError("risk_model needs a decompose(weights, date) method, like factorlab.risk.FactorRiskModel.")
    longs, shorts = snapshot.index[snapshot["side"] == "long"], snapshot.index[snapshot["side"] == "short"]
    if len(longs) == 0 or len(shorts) == 0:
        return None
    weights = pd.concat([pd.Series(1.0 / len(longs), index=longs), pd.Series(-1.0 / len(shorts), index=shorts)])
    when = pd.Timestamp(as_of if as_of is not None else snapshot.attrs["as_of"])
    days: List[Any] = [when]
    if getattr(risk_model, "dates_", None) is not None and int(max_stale) > 0:
        known = pd.DatetimeIndex(risk_model.dates_)
        days += list(known[known < when][::-1][: int(max_stale)])
    split = None
    for day in days:
        try:
            attempt = risk_model.decompose(weights, day)
        except (ValueError, KeyError):
            continue                                        # no forecast on that date, or none of the names covered
        if split is None:
            split = attempt                                 # the latest forecast there is
        if not attempt.get("uncovered"):
            split = attempt                                 # the latest one that covers every name
            break
    if split is None:
        return None
    shares = split["group_contribution"]
    by_factor = split["factor_contribution"]
    group_of = {name: group for group, names in getattr(risk_model, "factor_groups_", {}).items() for name in names}
    largest = by_factor.abs().sort_values(ascending=False).index[: int(top)]
    named = {**_RISK_SOURCES, **{str(key): str(value) for key, value in (source_names or {}).items()}}
    return {
        "date": pd.Timestamp(split["date"]).strftime("%Y-%m-%d"),
        "volatility": round(float(split["total_vol"]), 6),
        "sources": {str(name): round(float(value), 6) + 0.0 for name, value in shares.items()},
        "source_names": {str(name): named.get(str(name), _plain(name)) for name in shares.index},
        "factors": [
            {"factor": str(name), "group": str(group_of.get(name, "")), "exposure": round(float(split["exposures"][name]), 6) + 0.0,
             "share": round(float(by_factor[name]), 6) + 0.0}
            for name in largest
        ],
        "n_long": int(len(longs)),
        "n_short": int(len(shorts)),
        "uncovered": [str(name) for name in split.get("uncovered", [])],
    }


def describe_regime(
    regime: pd.Series,
    as_of: Optional[Union[str, pd.Timestamp]] = None,
    labels: Optional[Mapping[Any, str]] = None,
) -> Dict[str, Any]:
    """
    The current market regime and how long it has held.

    Parameters
    ----------
    regime : pd.Series
        One discrete state per date (booleans, integers or names), known on that date.
    labels : mapping, optional
        State to the name shown, for example ``{0: "calm", 1: "stress"}``.

    Returns
    -------
    dict with state, since (first date of the current spell), days (its length in observations),
    previous_state and as_of.
    """
    series = regime.dropna().sort_index()
    if as_of is not None:
        series = series[series.index <= pd.Timestamp(as_of)]
    if series.empty:
        raise ValueError("regime holds no state on or before the as-of date.")

    def name(state: Any) -> str:
        if labels is not None:
            for key in (state, int(state) if isinstance(state, (float, np.floating)) and float(state).is_integer() else state):
                if key in labels:
                    return str(labels[key])
        return str(state)

    values = series.to_numpy()
    same = values == values[-1]
    breaks = np.flatnonzero(~same)
    start = int(breaks[-1]) + 1 if len(breaks) else 0
    return {
        "state": name(values[-1]),
        "since": series.index[start].strftime("%Y-%m-%d"),
        "days": int(len(values) - start),
        "previous_state": name(values[start - 1]) if start > 0 else None,
        "as_of": series.index[-1].strftime("%Y-%m-%d"),
    }


# --------------------------------------------------------------------------- the report


@dataclass
class SignalReport:
    """
    Result of :func:`build_signal_report`.

    Attributes
    ----------
    as_of : str
        Latest date with a signal (ISO format).
    run_date : str
        Calendar date of the run.
    news : list of dict
        What is new, most important first. Each item has ``kind`` (data, factor, names, regime,
        risk, revision), ``level`` (new, watch, warning, info) and ``text``.
    evidence : pd.DataFrame
        Output of :func:`factor_evidence`.
    snapshot : pd.DataFrame
        Output of :func:`signal_snapshot`.
    changes : dict
        Lookback label ("1d", "5d", ...) or "previous_run" to the output of :func:`signal_changes`.
    ic : pd.DataFrame
        Per-date IC of every factor, for charts.
    regime : dict or None
        Output of :func:`describe_regime`.
    summary : dict
        JSON-serialisable digest, stored between runs (see :func:`update_signal_state`).
    risk : dict or None
        Output of :func:`signal_risk` for today's two groups, when a risk model was given.
    """

    as_of: str
    run_date: str
    score_name: str
    horizon: int
    news: List[Dict[str, str]]
    evidence: pd.DataFrame
    snapshot: pd.DataFrame
    changes: Dict[str, Dict[str, List[str]]]
    ic: pd.DataFrame
    regime: Optional[Dict[str, Any]]
    notes: List[str]
    previous_as_of: Optional[str]
    summary: Dict[str, Any] = field(default_factory=dict)
    risk: Optional[Dict[str, Any]] = None

    @property
    def has_news(self) -> bool:
        """True when something changed since the last look (at least one ``new`` item)."""
        return any(item["level"] == "new" for item in self.news)

    def to_markdown(self) -> str:
        """The report as short Markdown: what is new, the factors that pass, and the two groups."""
        words = {"new": "NEW", "watch": "WATCH", "warning": "WARNING", "info": "NOTE"}
        lines = [f"## Signal report as of {self.as_of}", ""]
        lines += [f"Run on {self.run_date}. Signal: `{self.score_name}`, {self.horizon}-day horizon, {self.summary.get('n_names', 0)} names.", ""]
        lines += ["### What is new", ""]
        lines += [f"- **{words[item['level']]}** {item['text']}" for item in self.news] or ["- Nothing changed."]
        passing = self.evidence[self.evidence["significant"]]
        lines += ["", f"### Factors that pass the multiple-testing check ({len(passing)} of {self.evidence.attrs.get('n_tested', len(self.evidence))} tested)", ""]
        if passing.empty:
            lines.append("None.")
        else:
            lines += ["| Factor | Mean IC | t-stat | q-value | Recent IC | Runs in a row |", "|---|---:|---:|---:|---:|---:|"]
            streaks = self.summary.get("streaks", {})
            for factor_name, row in passing.iterrows():
                runs = streaks.get(str(factor_name), {}).get("runs", 1)
                lines.append(f"| {factor_name} | {row['mean_ic']:+.3f} | {row['t_stat']:+.2f} | {row['q_value']:.3f} | {row['recent_ic']:+.3f} | {runs} |")
        for side, title in (("long", "Long group (highest scores)"), ("short", "Short group (lowest scores)")):
            group = self.snapshot[self.snapshot["side"] == side]
            lines += ["", f"### {title}", "", ", ".join(f"{name} ({score:+.2f})" for name, score in group["score"].items()) or "None."]
        if self.risk:
            shown = self.risk.get("source_names", {})
            sources = ", ".join(f"{shown.get(name, _plain(name)).lower()} {_share(share)}" for name, share in self.risk["sources"].items())
            lines += ["", "### Risk of the long-short portfolio", "",
                      f"Predicted volatility {self.risk['volatility']:.1%} a year (risk model as of {self.risk['date']}). "
                      f"Shares of the predicted variance: {sources}."]
            if self.risk["factors"]:
                lines.append("Largest factors: " + ", ".join(
                    f"{_plain(item['factor'])} (exposure {item['exposure']:+.2f}, {_share(item['share'], signed=True)})"
                    for item in self.risk["factors"]) + ".")
        if self.regime:
            lines += ["", f"Regime: {self.regime['state']} since {self.regime['since']} ({self.regime['days']} days)."]
        if self.notes:
            lines += ["", "### Data notes", ""] + [f"- {note}" for note in self.notes]
        return "\n".join(lines) + "\n"


def _names(items: Sequence[str], limit: int = 12) -> str:
    items = list(items)
    return ", ".join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


def _streaks(evidence: pd.DataFrame, previous: Optional[Mapping[str, Any]], as_of: str) -> Dict[str, Dict[str, Any]]:
    """For each factor: whether it passes, for how many runs in a row, and since which date."""
    before = (previous or {}).get("streaks", {}) if previous else {}
    streaks: Dict[str, Dict[str, Any]] = {}
    for factor_name, passing in evidence["significant"].items():
        key, passing = str(factor_name), bool(passing)
        old = before.get(key)
        if old is not None and bool(old.get("passes")) == passing:
            streaks[key] = {"passes": passing, "runs": int(old.get("runs", 1)) + 1, "since": old.get("since", as_of)}
        else:
            streaks[key] = {"passes": passing, "runs": 1, "since": as_of}
    return streaks


def build_signal_report(
    factors: pd.DataFrame,
    forward_returns: pd.Series,
    score: Union[str, pd.Series],
    horizon: int = 21,
    components: Optional[Sequence[str]] = None,
    previous: Optional[Mapping[str, Any]] = None,
    regime: Optional[pd.Series] = None,
    regime_labels: Optional[Mapping[Any, str]] = None,
    as_of: Optional[Union[str, pd.Timestamp]] = None,
    run_date: Optional[Union[str, pd.Timestamp]] = None,
    quantile: float = 0.2,
    top_n: Optional[int] = None,
    fdr: float = 0.10,
    recent: int = 252,
    min_names: int = 5,
    min_dates: int = 60,
    lookbacks: Sequence[int] = (1, 5, 21),
    stale_after_days: int = 5,
    revision_tolerance: float = 0.10,
    notes: Iterable[str] = (),
    alerts: Iterable[str] = (),
    risk_model: Any = None,
    risk_change: float = 0.25,
    risk_source_names: Optional[Mapping[str, str]] = None,
) -> SignalReport:
    """
    Builds the daily report: factor evidence, today's signal, and what is new.

    Parameters
    ----------
    factors : pd.DataFrame
        Every factor and composite to test, on a MultiIndex (date, asset) panel. Values at date
        t must use data <= t.
    forward_returns : pd.Series
        Return over the next ``horizon`` bars on the same panel, missing where not realised yet.
    score : str or pd.Series
        The signal to rank on: a column of ``factors`` or a Series on the same panel.
    components : sequence of str, optional
        Columns of ``factors`` to show next to the score for each name.
    previous : mapping, optional
        ``summary`` of the last run with an earlier as-of date (see :func:`previous_summary`).
        Without it, changes are measured against the previous trading day only.
    regime : pd.Series, optional
        One market state per date; see :func:`describe_regime`.
    as_of : date, optional
        Report on the latest date on or before this one. Rows after it are ignored, so a past
        day can be replayed exactly as it would have been seen.
    run_date : date, optional
        Calendar date of the run, used to judge whether the data is stale. Default: today.
    stale_after_days : int
        Warn when the latest signal date is more than this many calendar days before the run.
    revision_tolerance : float
        Warn when a score stored by the previous run differs from the same date's score
        recomputed today by more than this.
    notes : iterable of str
        Remarks about the data, listed at the end of the report.
    alerts : iterable of str
        Remarks that must not be missed (simulated data, a survivor-only universe). They lead
        the "what is new" list as warnings on every run.
    risk_model : object, optional
        A fitted factor risk model (see :func:`signal_risk`). The report then gives the predicted
        volatility of the long-short portfolio of today's two groups and its sources.
    risk_change : float
        A predicted volatility that moved by more than this share since the previous run is
        reported as new (0.25: a quarter up, or a fifth down).
    risk_source_names : mapping, optional
        Names shown for the groups of factors of the risk model (see :func:`signal_risk`).

    Returns
    -------
    SignalReport
    """
    if not isinstance(factors, pd.DataFrame) or not isinstance(factors.index, pd.MultiIndex):
        raise ValueError("factors must be a DataFrame indexed by (date, asset).")
    if isinstance(score, str):
        if score not in factors.columns:
            raise ValueError(f"factors has no '{score}' column to rank on.")
        score_name, score_series = score, factors[score]
    else:
        score_name, score_series = str(score.name or "score"), score
    missing = [c for c in (components or []) if c not in factors.columns]
    if missing:
        raise ValueError(f"components not found in factors: {missing}")

    if as_of is not None:
        keep = factors.index.get_level_values(0) <= pd.Timestamp(as_of)
        factors, forward_returns = factors[keep], forward_returns.reindex(factors.index[keep])
        score_series = score_series[score_series.index.get_level_values(0) <= pd.Timestamp(as_of)]
        # A return that ends after the as-of date was not known on that date.
        dates = factors.index.get_level_values(0).unique().sort_values()
        if len(dates) > int(horizon):
            realised = factors.index.get_level_values(0) <= dates[-int(horizon) - 1]
            forward_returns = forward_returns.where(realised)
        else:
            forward_returns = forward_returns * np.nan

    ic = cross_sectional_ic(factors, forward_returns, min_names=min_names)
    evidence = factor_evidence(factors, forward_returns, horizon=horizon, recent=recent, fdr=fdr, min_names=min_names, min_dates=min_dates, ic=ic)
    component_frame = factors[list(components)] if components else None
    snapshot = signal_snapshot(score_series, components=component_frame, quantile=quantile, top_n=top_n, lookbacks=lookbacks, min_names=min_names)
    as_of_text = snapshot.attrs["as_of"]
    run_day = (pd.Timestamp(run_date) if run_date is not None else pd.Timestamp.today()).normalize()
    previous = dict(previous) if previous else None
    if previous is not None and str(previous.get("as_of", "")) >= as_of_text:
        raise ValueError(
            f"previous is the run for {previous.get('as_of')}, which is not before {as_of_text}. "
            f"Use previous_summary(state, as_of) to pick the last earlier run."
        )
    previous_as_of = str(previous["as_of"]) if previous else None

    news: List[Dict[str, str]] = []

    def add(kind: str, level: str, text: str) -> None:
        news.append({"kind": kind, "level": level, "text": text})

    for alert in alerts:
        add("data", "warning", str(alert))

    # Data freshness
    age = int((run_day - pd.Timestamp(as_of_text)).days)
    if age > int(stale_after_days):
        add("data", "warning", f"The latest signal date is {as_of_text}, {age} days before the run on {run_day.date()}. The data may not have refreshed.")
    if previous is None:
        add("data", "info", "First run: there is no earlier run to compare with, so changes are measured against the previous trading day.")

    # Factors
    streaks = _streaks(evidence, previous, as_of_text)
    if previous is not None:
        was = {name for name, item in previous.get("streaks", {}).items() if item.get("passes")}
        known = set(previous.get("streaks", {}))
        now = {str(name) for name in evidence.index[evidence["significant"]]}
        for name in sorted(now - was):
            row = evidence.loc[[n for n in evidence.index if str(n) == name][0]]
            origin = f"It did not on {previous_as_of}." if name in known else "It was not tested before."
            add("factor", "new", f"{name} now passes the multiple-testing check (mean IC {row['mean_ic']:+.3f}, t {row['t_stat']:+.2f}, q {row['q_value']:.3f}). {origin}")
        for name in sorted(was - now):
            matches = [n for n in evidence.index if str(n) == name]
            if matches:
                row = evidence.loc[matches[0]]
                add("factor", "new", f"{name} no longer passes the multiple-testing check (t {row['t_stat']:+.2f}, q {row['q_value']:.3f}). It passed on {previous_as_of}.")
            else:
                add("factor", "new", f"{name} passed on {previous_as_of} and is no longer among the factors tested.")
    for name, row in evidence[evidence["significant"]].iterrows():
        if np.isfinite(row["recent_ic"]) and np.sign(row["recent_ic"]) != np.sign(row["mean_ic"]):
            add("factor", "watch", f"{name} passes on the whole history (mean IC {row['mean_ic']:+.3f}) but its IC over the last {int(evidence.attrs['recent'])} realised days has the opposite sign ({row['recent_ic']:+.3f}). The edge may be fading.")

    # Names
    changes: Dict[str, Dict[str, List[str]]] = {}
    for k in lookbacks:
        if f"{int(k)}d" in snapshot.attrs["reference_dates"]:
            changes[f"{int(k)}d"] = signal_changes(snapshot, lookback=int(k))
    long_now = sorted(snapshot.index[snapshot["side"] == "long"])
    short_now = sorted(snapshot.index[snapshot["side"] == "short"])
    if previous is not None and "long" in previous and "short" in previous:
        long_before, short_before = set(previous["long"]), set(previous["short"])
        changes["previous_run"] = {
            "entered_long": sorted(set(long_now) - long_before),
            "left_long": sorted(long_before - set(long_now)),
            "entered_short": sorted(set(short_now) - short_before),
            "left_short": sorted(short_before - set(short_now)),
        }
        base, base_text = changes["previous_run"], f"since the run for {previous_as_of}"
    elif "1d" in changes:
        base, base_text = changes["1d"], f"since {snapshot.attrs['reference_dates']['1d']}"
    else:
        base, base_text = None, ""
    if base is not None:
        phrases = [
            ("entered_long", "Entered the long group"),
            ("left_long", "Left the long group"),
            ("entered_short", "Entered the short group"),
            ("left_short", "Left the short group"),
        ]
        moved = False
        for key, phrase in phrases:
            if base[key]:
                moved = True
                add("names", "new", f"{phrase} {base_text}: {_names(base[key])}.")
        if not moved:
            add("names", "info", f"The long and short groups are unchanged {base_text}.")

    # Regime
    regime_info = describe_regime(regime, as_of=as_of_text, labels=regime_labels) if regime is not None else None
    if regime_info is not None:
        before = (previous or {}).get("regime") or {}
        if before and before.get("state") != regime_info["state"]:
            add("regime", "new", f"The market regime changed from {before.get('state')} to {regime_info['state']} on {regime_info['since']}.")
        elif not before and regime_info["days"] <= 5 and regime_info["previous_state"] is not None:
            add("regime", "new", f"The market regime changed from {regime_info['previous_state']} to {regime_info['state']} on {regime_info['since']}.")
        else:
            add("regime", "info", f"Market regime: {regime_info['state']} since {regime_info['since']} ({regime_info['days']} days).")

    # Risk of the long-short portfolio of today's two groups
    risk = signal_risk(risk_model, snapshot, as_of=as_of_text, source_names=risk_source_names) if risk_model is not None else None
    if risk is not None:
        own = float(risk["sources"].get("specific", 0.0))
        text = (f"Predicted volatility of the long-short portfolio: {risk['volatility']:.1%} a year, {_share(own)} of the variance "
                f"stock-specific and {_share(1.0 - own)} from the factors the stocks share")
        if risk["factors"] and abs(risk["factors"][0]["share"]) >= 0.005:        # a factor that rounds to 0% is not worth naming
            lead = risk["factors"][0]
            text += f"; the largest is {_plain(lead['factor'])} ({_share(lead['share'], signed=True)})"
        text += "." + (f" The risk model's latest forecast for these stocks is from {risk['date']}." if risk["date"] != as_of_text else "")
        if risk["uncovered"]:
            text += f" It has no forecast for {_names(risk['uncovered'])}, left out here."
        # a previous run that ranked the names on another score held another portfolio: nothing to compare with
        same_score = (previous or {}).get("score") in (None, score_name)
        before = ((previous or {}).get("risk") or {}) if same_score else {}
        earlier = before.get("volatility")
        if earlier and np.isfinite(earlier) and earlier > 0.0 and abs(np.log(risk["volatility"] / earlier)) > np.log1p(float(risk_change)):
            moved = "rose" if risk["volatility"] > earlier else "fell"
            add("risk", "new", f"The predicted volatility of the long-short portfolio {moved} from {earlier:.1%} to "
                               f"{risk['volatility']:.1%} a year since the run for {previous_as_of}.")
        add("risk", "info", text)
    elif risk_model is not None:
        add("risk", "info", f"The risk model has no forecast for the long-short portfolio on {as_of_text}.")

    # Revisions: was the history the previous run saw changed afterwards?
    if previous is not None and previous.get("scores") and previous.get("score") in (None, score_name):
        wide = _wide_scores(score_series)
        stamp = pd.Timestamp(previous_as_of)
        if stamp in wide.index:
            stored = pd.Series(previous["scores"], dtype="float64")
            again = wide.loc[stamp].reindex(stored.index)
            gap = (again - stored).abs().dropna()
            changed = gap[gap > float(revision_tolerance)]
            if len(changed):
                add("revision", "warning", f"History was revised: scores for {previous_as_of} recomputed today differ from those stored that day for {len(changed)} of {len(gap)} names (largest change {gap.max():.2f}, {gap.idxmax()}). Prices are restated after dividends and splits and filings arrive late, so past signals as first seen are the ones to trust.")
        else:
            add("revision", "warning", f"The date of the previous run ({previous_as_of}) is no longer in the data, so its scores cannot be checked for revisions.")

    order = {"warning": 0, "new": 1, "watch": 2, "info": 3}
    news.sort(key=lambda item: order[item["level"]])

    def number(value: Any, digits: int = 4) -> Optional[float]:
        return round(float(value), digits) if value is not None and np.isfinite(value) else None

    summary: Dict[str, Any] = {
        "version": _STATE_VERSION,
        "as_of": as_of_text,
        "run_date": run_day.strftime("%Y-%m-%d"),
        "previous_as_of": previous_as_of,
        "score": score_name,
        "horizon": int(horizon),
        "fdr": float(fdr),
        "n_names": int(snapshot.attrs["n_names"]),
        "n_tested": int(evidence.attrs["n_tested"]),
        "significant": [str(name) for name in evidence.index[evidence["significant"]]],
        "streaks": streaks,
        "evidence": {
            str(name): {
                "mean_ic": number(row["mean_ic"]),
                "t_stat": number(row["t_stat"], 3),
                "q_value": number(row["q_value"]),
                "recent_ic": number(row["recent_ic"]),
                "n_dates": int(row["n_dates"]),
            }
            for name, row in evidence.iterrows()
        },
        "long": long_now,
        "short": short_now,
        "scores": {str(name): number(value) for name, value in snapshot["score"].items()},
        "regime": regime_info,
        "risk": risk,
        "news": news,
        "notes": [str(note) for note in notes],
    }
    return SignalReport(
        as_of=as_of_text,
        run_date=summary["run_date"],
        score_name=score_name,
        horizon=int(horizon),
        news=news,
        evidence=evidence,
        snapshot=snapshot,
        changes=changes,
        ic=ic,
        regime=regime_info,
        notes=summary["notes"],
        previous_as_of=previous_as_of,
        summary=summary,
        risk=risk,
    )


# --------------------------------------------------------------------------- state between runs


def load_signal_state(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Reads the stored run summaries. A missing file is an empty state; an unreadable one raises,
    because silently starting again would report every signal as new.
    """
    target = Path(path)
    if not target.exists():
        return {"version": _STATE_VERSION, "runs": []}
    try:
        state = json.loads(target.read_text(encoding="utf-8"))
        runs = state["runs"]
        if not isinstance(runs, list) or any("as_of" not in run for run in runs):
            raise KeyError("runs")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{target} is not a signal state file ({exc}). Move it away to start a new history.") from exc
    return state


def previous_summary(state: Mapping[str, Any], as_of: Optional[Union[str, pd.Timestamp]] = None) -> Optional[Dict[str, Any]]:
    """The stored run with the latest as-of date strictly before ``as_of`` (or the latest stored run)."""
    runs = sorted(state.get("runs", []), key=lambda run: run["as_of"])
    if as_of is not None:
        limit = pd.Timestamp(as_of).strftime("%Y-%m-%d")
        runs = [run for run in runs if run["as_of"] < limit]
    return dict(runs[-1]) if runs else None


def _rfc8259_clean(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and non-finite floats into strict RFC-8259 JSON values."""
    if isinstance(obj, Mapping):
        return {str(k): _rfc8259_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_rfc8259_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def update_signal_state(path: Union[str, Path], summary: Mapping[str, Any], keep: int = 750) -> Dict[str, Any]:
    """
    Stores a run summary. A second run for the same as-of date replaces the first, so running
    twice in a day never makes a run its own "previous". The oldest runs beyond ``keep`` are dropped.
    """
    target = Path(path)
    state = load_signal_state(target)
    runs = [run for run in state["runs"] if run["as_of"] != summary["as_of"]]
    runs.append(json.loads(json.dumps(_rfc8259_clean(dict(summary)), allow_nan=False)))
    runs.sort(key=lambda run: run["as_of"])
    state = {"version": _STATE_VERSION, "runs": runs[-int(keep):]}
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(target.suffix + ".tmp")
    scratch.write_text(json.dumps(_rfc8259_clean(state), indent=1, sort_keys=True, allow_nan=False), encoding="utf-8")
    scratch.replace(target)
    return state


# --------------------------------------------------------------------------- files


def _history_table(state: Mapping[str, Any], last: int = 30) -> pd.DataFrame:
    rows = []
    for run in sorted(state.get("runs", []), key=lambda run: run["as_of"])[-int(last):]:
        rows.append(
            {
                "as_of": run["as_of"],
                "factors_passing": len(run.get("significant", [])),
                "passing": ", ".join(run.get("significant", [])[:6]) + (" ..." if len(run.get("significant", [])) > 6 else ""),
                "new_items": sum(1 for item in run.get("news", []) if item.get("level") == "new"),
                "regime": (run.get("regime") or {}).get("state", ""),
            }
        )
    return pd.DataFrame(rows).set_index("as_of") if rows else pd.DataFrame()


def write_signal_report(
    report: SignalReport,
    out_dir: Union[str, Path],
    market: Optional[pd.Series] = None,
    stress: Optional[pd.Series] = None,
    indicator: Optional[pd.Series] = None,
    indicator_label: str = "Turbulence",
    strategy_returns: Optional[pd.Series] = None,
    benchmark_returns: Optional[pd.Series] = None,
    title: str = "Daily signal report",
    state_file: str = "signal_state.json",
    charts: bool = True,
    labels: Optional[Mapping[str, str]] = None,
) -> Dict[str, Path]:
    """
    Writes the report and stores the run.

    Files written in ``out_dir``:

    * ``latest.html`` and ``signals_<as-of date>.html``: the full report, self-contained;
    * ``latest.json``: the run summary;
    * ``whats_new.md``: the short text version;
    * ``signal_state.json``: every run so far, read by the next run to tell what is new.

    Parameters
    ----------
    market : pd.Series, optional
        Price or index level by date, drawn with the stress periods shaded.
    stress : pd.Series, optional
        Boolean by date: True in the stress regime.
    indicator : pd.Series, optional
        The measure behind the regime (for example a turbulence index), drawn under the market.
    strategy_returns, benchmark_returns : pd.Series, optional
        Daily returns of a strategy built on the signal (and of a benchmark) for a one-page
        performance summary.
    charts : bool
        Set False to write the tables only.
    labels : mapping, optional
        Column name to the name shown, for the score and its components
        (for example ``{"sleeve_momentum": "Momentum"}``).

    Returns
    -------
    dict of the paths written, keyed html, dated_html, json, markdown and state.
    """
    from factorlab.visualization.report import HtmlReport

    def _up_to_as_of(s: Optional[pd.Series]) -> Optional[pd.Series]:
        if s is None:
            return None
        try:
            cutoff = pd.Timestamp(report.as_of)
            return s[s.index <= cutoff]
        except Exception:
            return s

    market = _up_to_as_of(market)
    stress = _up_to_as_of(stress)
    indicator = _up_to_as_of(indicator)
    strategy_returns = _up_to_as_of(strategy_returns)
    benchmark_returns = _up_to_as_of(benchmark_returns)

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    state = update_signal_state(folder / state_file, report.summary)
    evidence, snapshot = report.evidence, report.snapshot
    n_pass, n_tested = int(evidence["significant"].sum()), int(evidence.attrs.get("n_tested", len(evidence)))
    n_new = sum(1 for item in report.news if item["level"] == "new")

    page = HtmlReport(
        title,
        subtitle=f"Signals as of {report.as_of}. Run on {report.run_date}."
        + (f" Compared with the run for {report.previous_as_of}." if report.previous_as_of else ""),
        footer="Research output, not investment advice. Factor evidence is measured in sample on realised returns and has not been traded out of sample.",
    )
    page.key_figures(
        [
            ("New since the last run", str(n_new), "items marked New below"),
            ("Factors that pass", f"{n_pass} of {n_tested}", f"false discovery rate {evidence.attrs.get('fdr', 0.10):.0%}"),
            ("Names ranked", f"{snapshot.attrs['n_names']}", f"{snapshot.attrs['group_size']} long, {snapshot.attrs['group_size']} short"),
            ("Market regime", report.regime["state"] if report.regime else "not tracked", f"since {report.regime['since']}" if report.regime else None),
        ]
        + ([("Predicted risk", f"{report.risk['volatility']:.1%}", "a year, long-short portfolio")] if report.risk else [])
    )
    page.heading("What is new")
    page.status_list([(item["level"], item["text"]) for item in report.news] or [("info", "Nothing changed.")])

    page.heading("Evidence for each factor")
    page.paragraph(
        f"Each factor's rank correlation with the return over the next {report.horizon} trading days, on the dates where that "
        f"return has fully played out. The t-statistic allows for overlapping horizons. A factor passes when its q-value, "
        f"which corrects for the {n_tested} factors tested, is at or below {evidence.attrs.get('fdr', 0.10):.2f}."
    )
    if charts and evidence["t_stat"].notna().any():
        from factorlab.visualization.research import plot_factor_evidence

        page.figure(plot_factor_evidence(evidence, max_rows=30, title="", subtitle="")[0],
                    caption="t-statistic of the mean IC per factor; highlighted bars pass the multiple-testing check.")
    table = evidence.copy()
    table["runs"] = [report.summary["streaks"].get(str(name), {}).get("runs", 1) for name in table.index]
    page.table(
        table[["mean_ic", "t_stat", "q_value", "significant", "runs", "recent_ic", "recent_t_stat", "hit_rate", "n_dates"]],
        formats={"mean_ic": "{:+.3f}", "t_stat": "{:+.2f}", "q_value": "{:.3f}", "recent_ic": "{:+.3f}", "recent_t_stat": "{:+.2f}", "hit_rate": "{:.0%}"},
        rename={"mean_ic": "Mean IC", "t_stat": "t-stat", "q_value": "q-value", "significant": "Passes", "runs": "Runs in this state",
                "recent_ic": "Recent IC", "recent_t_stat": "Recent t", "hit_rate": "Days IC > 0", "n_dates": "Days"},
        caption="A status that has held for one run only is weak evidence of a change.",
        index_label="Factor",
    )

    shown = dict(labels or {})
    score_label = shown.get(report.score_name, report.score_name)
    page.heading(f"Today's signal: {score_label}")
    component_cols = [c for c in snapshot.columns if c not in {"score", "rank", "percentile", "side"} and "_chg_" not in c and not c.startswith("side_")]
    change_cols = [c for c in snapshot.columns if c.startswith("rank_chg_") and snapshot[c].notna().any()]

    def rank_move(value: float) -> str:
        return "0" if value == 0 else f"{value:+.0f}"

    formats = {"score": "{:+.2f}", "percentile": "{:.0%}", **{c: rank_move for c in change_cols}, **{c: "{:+.2f}" for c in component_cols}}
    rename = {"score": "Score", "rank": "Rank", "side": "Group", **{c: f"Rank {c[len('rank_chg_'):]}" for c in change_cols},
              **{c: shown.get(c, c) for c in component_cols}}
    columns = ["score", "rank", *change_cols, *component_cols]
    if change_cols:
        page.paragraph("Rank columns show how many places a name moved up (+) or down (-) over that many trading days.", muted=True)
    for side, label in (("long", "Long group: highest scores"), ("short", "Short group: lowest scores")):
        page.heading(label, level=3)
        page.table(snapshot.loc[snapshot["side"] == side, columns], formats=formats, rename=rename, index_label="Name")
    if charts and len(snapshot) >= 2:
        from factorlab.visualization.research import plot_signal_changes, plot_signal_heatmap

        heat = snapshot[["score", *component_cols]].rename(columns={"score": score_label, **{c: shown.get(c, c) for c in component_cols}})
        if len(heat) > 40:
            heat = pd.concat([heat.head(20), heat.tail(20)])
        page.figure(plot_signal_heatmap(heat, sort_by=score_label, title="", subtitle="")[0],
                    caption="Score and its components by name on the as-of date; blue is positive, red is negative."
                    + (" The 20 highest and 20 lowest names are shown." if len(snapshot) > 40 else ""))
        for k in ("5d", "1d"):
            column = f"score_chg_{k}"
            if column in snapshot.columns and snapshot[column].abs().sum() > 0:
                earlier = snapshot["score"] - snapshot[column]
                page.figure(plot_signal_changes(earlier, snapshot["score"], previous_label=snapshot.attrs["reference_dates"][k],
                                                current_label=report.as_of, title="", subtitle="")[0],
                            caption=f"Largest score changes since {snapshot.attrs['reference_dates'][k]}; the number is the change.")
                break
    page.table(snapshot[["score", "rank", "side", *change_cols, *component_cols]], formats=formats, rename=rename, index_label="Name",
               collapsed=f"Show all {len(snapshot)} names")

    if report.risk:
        risk = report.risk
        named = {**_RISK_SOURCES, **risk.get("source_names", {})}
        page.heading("Risk of the long-short portfolio")
        page.paragraph(
            f"The long group and the short group above, each equally weighted ({risk['n_long']} names long, {risk['n_short']} short). "
            f"The factor risk model predicts a volatility of {risk['volatility']:.1%} a year for this portfolio and splits it into the "
            f"part that comes from the factors the stocks share and the part that is specific to each stock. Shares are of the "
            f"predicted variance and sum to 100%; a negative share means the exposure offsets other risk."
            + (f" The forecast is from {risk['date']}." if risk["date"] != report.as_of else "")
        )
        sources = pd.DataFrame({"share": pd.Series(risk["sources"], dtype=float)})
        sources.index = [named.get(name, _plain(name, capital=True)) for name in sources.index]

        def signed_share(value: float) -> str:
            return _share(value, digits=1, signed=True)

        page.table(sources, formats={"share": signed_share}, rename={"share": "Share of variance"}, index_label="Source")
        if risk["factors"]:
            largest = pd.DataFrame(risk["factors"]).set_index("factor")
            largest["group"] = [named.get(group, _plain(group, capital=True)) for group in largest["group"]]
            largest.index = [shown.get(name, _plain(name, capital=True)) for name in largest.index]
            page.table(
                largest[["group", "exposure", "share"]], formats={"exposure": "{:+.2f}", "share": signed_share},
                rename={"group": "Group", "exposure": "Exposure", "share": "Share of variance"}, index_label="Factor",
                caption="The factors that add most to the predicted risk or offset most of it. The exposure to a style is in "
                        "standard deviations of that style across stocks; to a sector or a country it is the net weight held in it.",
            )
        if risk["uncovered"]:
            page.paragraph(f"No forecast for {_names(risk['uncovered'])}: left out of this portfolio.", muted=True)

    score_ic = report.ic[report.score_name].dropna() if report.score_name in report.ic.columns else pd.Series(dtype=float)
    if charts and len(score_ic) >= 30:
        from factorlab.visualization.research import plot_ic_series

        page.heading("How the signal has predicted")
        page.figure(plot_ic_series(score_ic.rename(score_label), title="", subtitle="")[0],
                    caption=f"Daily IC of {score_label} against {report.horizon}-day forward returns, and its running total. "
                            f"The last {report.horizon} trading days are not scored yet.")
    if charts and strategy_returns is not None and len(strategy_returns.dropna()) >= 60:
        from factorlab.visualization.research import plot_strategy_tearsheet

        page.heading("Strategy built on the signal")
        page.figure(plot_strategy_tearsheet(strategy_returns.dropna(), benchmark=benchmark_returns)[0],
                    caption="Performance summary of the strategy returns passed to the report.")
    if charts and market is not None and stress is not None and len(market.dropna()) >= 30:
        from factorlab.visualization.research import plot_regime_timeline

        page.heading("Market regime")
        page.figure(plot_regime_timeline(market.dropna(), stress, indicator=indicator, indicator_label=indicator_label, title="")[0],
                    caption="Shaded periods are the stress regime, as it was known on each date.")

    history = _history_table(state)
    if len(history) > 1:
        page.heading("Recent runs")
        page.table(history.iloc[::-1], rename={"factors_passing": "Factors passing", "passing": "Which", "new_items": "New items", "regime": "Regime"},
                   index_label="As of")
    if report.notes:
        page.heading("Data notes")
        page.status_list([("info", note) for note in report.notes])

    paths = {
        "html": page.save(folder / "latest.html"),
        "dated_html": page.save(folder / f"signals_{report.as_of}.html"),
        "json": folder / "latest.json",
        "markdown": folder / "whats_new.md",
        "state": folder / state_file,
    }
    paths["json"].write_text(
        json.dumps(_rfc8259_clean(report.summary), indent=1, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    paths["markdown"].write_text(report.to_markdown(), encoding="utf-8")
    return paths
