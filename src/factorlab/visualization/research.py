"""
Research charts: factor evidence, signals, risk and strategy diagnostics.

Every function draws on Matplotlib, works headless (``Agg``) and returns
``(fig, ax)`` or ``(fig, axes)`` like the functions in
:mod:`factorlab.visualization.plot`.

The charts share one set of rules, so a report built from several reads as
one piece:

* one y-axis per panel. Two measures on different scales get two panels,
  never a second axis;
* colour has one job per chart. Series identity uses a fixed colour order
  that stays distinguishable under colour-blindness (``PALETTE``), ordered
  groups such as quantiles use one hue from light to dark, and signed values
  use blue for positive and red for negative around a neutral grey;
* two or more series always get a legend, and up to four are also named at
  the end of their line, so identity never rests on colour alone;
* reference levels (zero, a threshold, value-at-risk) are dashed grey lines
  that carry their name.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import Formatter

__all__ = [
    "PALETTE",
    "plot_drawdown",
    "plot_rolling_sharpe",
    "plot_ic_series",
    "plot_ic_decay",
    "plot_quantile_returns",
    "plot_factor_evidence",
    "plot_signal_heatmap",
    "plot_signal_changes",
    "plot_weights_history",
    "plot_return_distribution",
    "plot_regime_timeline",
    "plot_risk_contributions",
    "plot_correlation_matrix",
    "plot_strategy_tearsheet",
]

#: Colours for series identity, in the order they are assigned. The order is what keeps
#: neighbouring series apart for colour-blind readers; do not shuffle or extend it.
PALETTE: Tuple[str, ...] = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
_SEQUENTIAL = ("#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")
_INK = "#191919"
_MUTED = "#666666"
_GRID = "#e6e6e6"
_NEUTRAL = "#c4c4c4"
_SURFACE = "#ffffff"
_STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
#: Signed values: red below zero, neutral grey at zero, blue above.
_DIVERGING = LinearSegmentedColormap.from_list("factorlab_diverging", ["#b3262a", "#ec8f90", "#efefef", "#84b9f3", "#1757ac"])

Frame = Union[pd.Series, pd.DataFrame]


# --------------------------------------------------------------------------- helpers


def _frame(data: Frame, name: str = "value") -> pd.DataFrame:
    if isinstance(data, pd.Series):
        return data.to_frame(data.name if data.name is not None else name)
    return data


def _style(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(colors=_MUTED, length=0, labelsize=10)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _titles(fig, title: Optional[str], subtitle: Optional[str], source: Optional[str], top: Optional[float] = None) -> None:
    """
    Title block top-left and source bottom-left, measured in inches so that the block keeps
    its size, and stays clear of the plot, whatever the height of the figure.
    """
    fig.patch.set_facecolor(_SURFACE)
    title, subtitle = title or None, subtitle or None  # an empty string means "none", also where a default exists
    height = fig.get_size_inches()[1]
    head = 0.25 + (0.36 if title is not None else 0.0) + (0.30 if subtitle is not None else 0.0)
    fig.subplots_adjust(top=1.0 - (head + 0.18) / height, bottom=(0.62 if source else 0.48) / height)
    y = 1.0 - 0.16 / height
    if title is not None:
        fig.text(0.02, y, str(title), ha="left", va="top", fontsize=15, weight="bold", color=_INK)
        y -= 0.36 / height
    if subtitle is not None:
        fig.text(0.02, y, str(subtitle), ha="left", va="top", fontsize=11, color=_MUTED)
    if source is not None:
        fig.text(0.02, 0.10 / height, f"Source: {source}", ha="left", va="bottom", fontsize=9, color=_MUTED)


def _auto(text: Optional[str], automatic: str) -> str:
    """The text the caller gave, or the automatic one when none was given. An empty string switches it off."""
    return automatic if text is None else str(text)


def _date_axis(ax) -> None:
    """Few, short date labels that cannot run into each other."""
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, show_offset=False))


def _colors(n: int) -> list:
    if n > len(PALETTE):
        raise ValueError(
            f"{n} series is more than the {len(PALETTE)} colours that stay distinguishable. "
            f"Pass fewer series (keep the important ones and sum the rest into 'Other')."
        )
    return list(PALETTE[:n])


def _reference_line(ax, value: float, label: Optional[str] = None, axis: str = "y", align: str = "right") -> None:
    """A dashed grey line at a named level."""
    if axis == "y":
        ax.axhline(value, color=_MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
        if label:
            x = 0.995 if align == "right" else 0.005
            ax.annotate(label, xy=(x, value), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                        ha=align, va="bottom", fontsize=9, color=_MUTED)
    else:
        ax.axvline(value, color=_MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
        if label:
            ax.annotate(label, xy=(value, 0.98), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="top", fontsize=9, color=_MUTED, rotation=0)


def _end_labels(ax, data: pd.DataFrame, colors: Sequence[str], fmt) -> None:
    """Name up to four lines at their right end, nudged apart so the labels do not collide."""
    if data.shape[1] > 4 or data.empty:
        return
    last = data.ffill().iloc[-1].dropna()
    if last.empty:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    order = last.sort_values()
    placed, previous = {}, -np.inf
    for name, value in order.items():
        y = max(float(value), previous + gap)
        placed[name] = y
        previous = y
    x = data.index[-1]
    color_of = dict(zip(data.columns, colors))
    for name, y in placed.items():
        ax.annotate(f"{name}  {fmt(float(last[name]))}", xy=(x, y), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9.5, color=_INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc=_SURFACE, ec="none", alpha=0.85))
        ax.plot([x], [float(last[name])], marker="o", markersize=7, color=color_of[name],
                markeredgecolor=_SURFACE, markeredgewidth=1.6, zorder=5, clip_on=False)
    ax.margins(x=0.0)


def _legend(ax, **kwargs: Any) -> None:
    options = dict(loc="upper left", frameon=False, fontsize=9.5, labelcolor=_INK, handlelength=1.6, borderaxespad=0.2)
    options.update(kwargs)
    ax.legend(**options)


def _legend_above(fig, ax, handles: Optional[list] = None, ncol: int = 4) -> None:
    """Legend in its own row between the title block and the plot, so it never covers the data."""
    options: Dict[str, Any] = dict(loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=9.5,
                                   labelcolor=_INK, handlelength=1.6, borderaxespad=0.0, ncol=ncol, columnspacing=1.6)
    if handles is not None:
        options["handles"] = handles
    ax.legend(**options)
    fig.subplots_adjust(top=fig.subplotpars.top - 0.30 / fig.get_size_inches()[1])


class _PercentTicks(Formatter):
    """Percent tick labels with exactly the decimals the tick step needs (2.5% steps never read "2%", "5%", "8%")."""

    def __call__(self, x, pos=None):
        decimals = 0
        ticks = self.axis.get_majorticklocs() if self.axis is not None else []
        locs = np.unique(np.round(np.asarray(ticks, dtype=float) * 100.0, 9))
        if len(locs) > 1:
            step = float(np.min(np.diff(locs)))
            while decimals < 4 and abs(step * 10 ** decimals - round(step * 10 ** decimals)) > 1e-6:
                decimals += 1
        return f"{x * 100.0:.{decimals}f}%".replace("-", "\u2212")


def _pct(decimals: Optional[int] = None) -> Formatter:
    return _PercentTicks()


def _drawdowns(returns: pd.DataFrame) -> pd.DataFrame:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    return wealth / wealth.cummax() - 1.0


# --------------------------------------------------------------------------- performance


def plot_drawdown(
    returns: Frame,
    title: Optional[str] = "Drawdown",
    subtitle: Optional[str] = "Loss from the previous peak",
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (12, 5.5),
):
    """
    Underwater chart: how far each strategy sits below its previous peak.

    Parameters
    ----------
    returns : pd.Series or pd.DataFrame
        Simple returns per period, one column per strategy (at most eight).
    """
    data = _frame(returns, "strategy").dropna(how="all")
    dd = _drawdowns(data)
    colors = _colors(dd.shape[1])
    fig, ax = plt.subplots(figsize=fig_size)
    _style(ax)
    for column, color in zip(dd.columns, colors):
        ax.plot(dd.index, dd[column], color=color, linewidth=2, label=str(column), solid_capstyle="round", zorder=3)
    if dd.shape[1] == 1:
        ax.fill_between(dd.index, dd.iloc[:, 0], 0.0, color=to_rgba(colors[0], 0.10), linewidth=0, zorder=2)
        worst = dd.iloc[:, 0].idxmin()
        ax.annotate(f"Maximum drawdown {dd.iloc[:, 0].min():.1%}", xy=(worst, dd.iloc[:, 0].min()), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=9.5, color=_INK)
        ax.plot([worst], [dd.iloc[:, 0].min()], marker="o", markersize=7, color=colors[0], markeredgecolor=_SURFACE,
                markeredgewidth=1.6, zorder=5)
    ax.yaxis.set_major_formatter(_pct())
    ax.set_ylim(min(float(dd.min().min()) * 1.18, -0.01), 0.0)
    _date_axis(ax)
    _titles(fig, title, subtitle, source)
    if dd.shape[1] > 1:
        _legend_above(fig, ax, ncol=min(8, dd.shape[1]))
        _end_labels(ax, dd, colors, lambda v: f"{v:.0%}")
        fig.subplots_adjust(right=0.84)
    return fig, ax


def plot_rolling_sharpe(
    returns: Frame,
    window: int = 126,
    ann_factor: int = 252,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (12, 5.5),
):
    """
    Rolling annualised Sharpe ratio (mean over standard deviation of the returns passed in).

    Pass excess returns if the ratio should be net of the risk-free rate.
    """
    data = _frame(returns, "strategy").dropna(how="all")
    rolling = data.rolling(window, min_periods=window)
    sharpe = (rolling.mean() / rolling.std(ddof=1) * np.sqrt(ann_factor)).dropna(how="all")
    colors = _colors(sharpe.shape[1])
    fig, ax = plt.subplots(figsize=fig_size)
    _style(ax)
    for column, color in zip(sharpe.columns, colors):
        ax.plot(sharpe.index, sharpe[column], color=color, linewidth=2, label=str(column), solid_capstyle="round", zorder=3)
    _reference_line(ax, 0.0)
    _date_axis(ax)
    _titles(fig, _auto(title, f"Rolling Sharpe ratio ({window} periods)"),
            _auto(subtitle, "Annualised; a short window is noisy, so read the level, not the wiggles"), source)
    if sharpe.shape[1] > 1:
        _legend_above(fig, ax, ncol=min(8, sharpe.shape[1]))
    if 1 < sharpe.shape[1] <= 4 and not sharpe.empty:
        _end_labels(ax, sharpe, colors, lambda v: f"{v:.1f}")
        fig.subplots_adjust(right=0.84)
    return fig, ax


def plot_return_distribution(
    returns: pd.Series,
    alpha: float = 0.05,
    bins: int = 60,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (11, 5.5),
):
    """
    Histogram of returns with value-at-risk and expected shortfall at level ``alpha``,
    against a normal curve with the same mean and volatility.
    """
    clean = pd.Series(returns).dropna().astype(float)
    if clean.empty:
        raise ValueError("returns holds no values.")
    fig, ax = plt.subplots(figsize=fig_size)
    _style(ax)
    lo, hi = np.quantile(clean, [0.001, 0.999])
    span = max(hi - lo, 1e-12)
    edges = np.linspace(lo - 0.05 * span, hi + 0.05 * span, bins + 1)
    ax.hist(clean.clip(edges[0], edges[-1]), bins=edges, density=True, color=PALETTE[0], edgecolor=_SURFACE,
            linewidth=0.8, zorder=3, label="Observed returns")
    grid = np.linspace(edges[0], edges[-1], 400)
    mu, sd = float(clean.mean()), float(clean.std(ddof=1))
    if sd > 0:
        ax.plot(grid, np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=_INK, linewidth=1.5,
                linestyle=(0, (2, 2)), zorder=4, label="Normal, same mean and volatility")
    var = float(np.quantile(clean, alpha))
    tail = clean[clean <= var]
    es = float(tail.mean()) if len(tail) else var
    _reference_line(ax, var, f"VaR {1 - alpha:.0%}: {var:.2%}", axis="x")
    ax.axvline(es, color=_MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
    ax.annotate(f"Expected shortfall: {es:.2%}", xy=(es, 0.86), xycoords=("data", "axes fraction"), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=_MUTED)
    ax.xaxis.set_major_formatter(_pct(1))
    ax.set_yticks([])
    ax.grid(False)
    _legend(ax, loc="upper right")
    skew = float(clean.skew()) if len(clean) > 2 else np.nan
    kurt = float(clean.kurt()) if len(clean) > 3 else np.nan
    _titles(fig, _auto(title, "Distribution of returns"),
            _auto(subtitle, f"{len(clean):,} observations, skewness {skew:.2f}, excess kurtosis {kurt:.2f}"), source)
    return fig, ax


# --------------------------------------------------------------------------- factor evidence


def plot_ic_series(
    ic: pd.Series,
    window: int = 63,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (12, 7),
):
    """
    Information coefficient through time: each date's IC with its rolling mean (top) and the
    cumulative IC (bottom). A steadily rising cumulative line is a signal that keeps working;
    a flat stretch is a signal that has stopped.
    """
    series = pd.Series(ic).dropna().astype(float)
    fig, axes = plt.subplots(2, 1, figsize=fig_size, sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    top, bottom = axes
    _style(top)
    _style(bottom)
    width = max(1.0, (series.index[-1] - series.index[0]).days / max(len(series), 1) * 0.9) if len(series) > 1 and isinstance(
        series.index, pd.DatetimeIndex) else 0.8
    top.bar(series.index, series.to_numpy(), width=width, color=_NEUTRAL, linewidth=0, zorder=2, label="IC on each date")
    rolling = series.rolling(window, min_periods=max(5, window // 3)).mean()
    top.plot(rolling.index, rolling, color=PALETTE[0], linewidth=2, zorder=4, label=f"{window}-period mean")
    _reference_line(top, 0.0)
    mean_ic = float(series.mean()) if len(series) else np.nan
    _reference_line(top, mean_ic, f"Mean {mean_ic:+.3f}")
    top.set_ylabel("IC", color=_MUTED, fontsize=10)
    cumulative = series.cumsum()
    bottom.plot(cumulative.index, cumulative, color=PALETTE[0], linewidth=2, zorder=3)
    bottom.fill_between(cumulative.index, cumulative, 0.0, color=to_rgba(PALETTE[0], 0.10), linewidth=0, zorder=2)
    _reference_line(bottom, 0.0)
    bottom.set_ylabel("Cumulative IC", color=_MUTED, fontsize=10)
    name = series.name if series.name is not None else "signal"
    if isinstance(series.index, pd.DatetimeIndex):
        _date_axis(bottom)
    _titles(fig, _auto(title, f"Information coefficient of {name}"),
            _auto(subtitle, "Rank correlation between the signal and the return that followed"), source)
    _legend_above(fig, top, ncol=2)
    return fig, axes


def plot_ic_decay(
    decay: Frame,
    title: Optional[str] = "How long the signal lasts",
    subtitle: Optional[str] = "Mean information coefficient by forecast horizon",
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (10, 5.5),
):
    """
    Mean IC by forecast horizon.

    Parameters
    ----------
    decay : pd.Series or pd.DataFrame
        Indexed by horizon. A Series is one signal. A DataFrame with columns ``mean_ic``,
        ``lower`` and ``upper`` draws one signal with its confidence band; any other DataFrame
        draws one line per column.
    """
    data = _frame(decay, "mean_ic")
    banded = {"mean_ic", "lower", "upper"}.issubset(data.columns)
    lines = data[["mean_ic"]] if banded else data
    colors = _colors(lines.shape[1])
    fig, ax = plt.subplots(figsize=fig_size)
    _style(ax)
    for column, color in zip(lines.columns, colors):
        ax.plot(lines.index, lines[column], color=color, linewidth=2, marker="o", markersize=8, markeredgecolor=_SURFACE,
                markeredgewidth=1.6, label=str(column), zorder=4)
    if banded:
        ax.fill_between(data.index, data["lower"], data["upper"], color=to_rgba(colors[0], 0.12), linewidth=0, zorder=2,
                        label="Confidence band")
        _legend(ax, loc="upper right", handles=[Patch(color=to_rgba(colors[0], 0.25), label="95% confidence band")])
    elif lines.shape[1] > 1:
        _legend(ax, loc="upper right", ncol=min(4, lines.shape[1]))
    _reference_line(ax, 0.0)
    ax.margins(y=0.14)
    ax.set_xticks(list(lines.index))
    ax.set_xlabel("Horizon (periods ahead)", color=_MUTED, fontsize=10)
    ax.set_ylabel("Mean IC", color=_MUTED, fontsize=10)
    _titles(fig, title, subtitle, source)
    return fig, ax


def plot_quantile_returns(
    quantile_returns: pd.DataFrame,
    period_label: str = "period",
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (13, 5.5),
):
    """
    Returns of portfolios sorted on a signal: the mean return of each quantile (left) and the
    growth of one unit invested in each (right).

    Parameters
    ----------
    quantile_returns : pd.DataFrame
        Dates by quantile (lowest signal first), holding each quantile portfolio's simple
        return per period. Use non-overlapping periods, or daily returns of the sorted
        portfolios; overlapping forward returns would be compounded too often.
    """
    data = quantile_returns.dropna(how="all")
    n = data.shape[1]
    if n < 2:
        raise ValueError("quantile_returns needs at least two quantile columns.")
    if n > len(_SEQUENTIAL):
        raise ValueError(f"At most {len(_SEQUENTIAL)} quantiles can be drawn.")
    steps = np.linspace(0, len(_SEQUENTIAL) - 1, n).round().astype(int)
    colors = [_SEQUENTIAL[i] for i in steps]
    labels = [str(c) for c in data.columns]
    fig, (left, right) = plt.subplots(1, 2, figsize=fig_size, gridspec_kw={"width_ratios": [2, 3], "wspace": 0.22})
    _style(left)
    _style(right)

    means = data.mean()
    bars = left.bar(labels, means.to_numpy(), color=colors, width=0.62, edgecolor=_SURFACE, linewidth=2, zorder=3)
    for bar, value in zip(bars, means.to_numpy()):
        left.annotate(f"{value:+.2%}", xy=(bar.get_x() + bar.get_width() / 2, value), xytext=(0, 4 if value >= 0 else -12),
                      textcoords="offset points", ha="center", fontsize=9.5, color=_INK)
    left.axhline(0.0, color=_MUTED, linewidth=1.0, zorder=4)
    left.yaxis.set_major_formatter(_pct(1))
    left.margins(y=0.18)
    left.set_xlabel("Signal quantile (lowest to highest)", color=_MUTED, fontsize=10)
    left.set_title(f"Mean return per {period_label}", loc="left", fontsize=11, color=_INK)

    wealth = (1.0 + data.fillna(0.0)).cumprod()
    for column, color, label in zip(wealth.columns, colors, labels):
        edge = column in (wealth.columns[0], wealth.columns[-1])
        right.plot(wealth.index, wealth[column], color=color, linewidth=2.2 if edge else 1.4, label=label, zorder=4 if edge else 3)
    right.set_title("Growth of 1 invested in each quantile (colours as on the left)", loc="left", fontsize=11, color=_INK)
    if isinstance(wealth.index, pd.DatetimeIndex):
        _date_axis(right)
    ends = wealth[[wealth.columns[0], wealth.columns[-1]]].rename(
        columns={wealth.columns[0]: f"Lowest ({labels[0]})", wealth.columns[-1]: f"Highest ({labels[-1]})"}
    )
    spread = float(means.iloc[-1] - means.iloc[0])
    _titles(fig, _auto(title, "Returns by signal quantile"),
            _auto(subtitle, f"Highest minus lowest quantile: {spread:+.2%} per {period_label}"), source)
    _end_labels(right, ends, [colors[0], colors[-1]], lambda v: f"{v:.2f}")
    fig.subplots_adjust(right=0.86)
    return fig, (left, right)


def plot_factor_evidence(
    table: pd.DataFrame,
    value_col: str = "t_stat",
    flag_col: Optional[str] = "significant",
    threshold: Optional[float] = 1.96,
    max_rows: int = 40,
    flag_label: str = "Passes the multiple-testing check",
    title: Optional[str] = "Evidence for each factor",
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Optional[Tuple[float, float]] = None,
):
    """
    One bar per factor, ranked by a test statistic, with the factors that survive a
    multiple-testing correction picked out.

    Testing forty factors and keeping those with |t| above 2 finds two by luck alone, so the
    flag should come from a correction for the number tested (see
    :func:`factorlab.research.factor_evidence`), not from the single-test line.

    Parameters
    ----------
    table : pd.DataFrame
        One row per factor. ``value_col`` holds the statistic and ``flag_col`` (optional) a
        boolean: True for factors that pass.
    threshold : float, optional
        Level of the single-test reference lines drawn at plus and minus this value.
    """
    if value_col not in table.columns:
        raise ValueError(f"table has no '{value_col}' column.")
    data = table.dropna(subset=[value_col]).copy()
    if len(data) > max_rows:
        keep = data[value_col].abs().sort_values(ascending=False).index[:max_rows]
        data = data.loc[keep]
    data = data.sort_values(value_col)
    flags = data[flag_col].fillna(False).astype(bool) if flag_col and flag_col in data.columns else pd.Series(False, index=data.index)
    fig, ax = plt.subplots(figsize=fig_size or (10.5, max(3.5, 0.30 * len(data) + 1.8)))
    _style(ax, grid_axis="x")
    colors = [PALETTE[0] if flag else _NEUTRAL for flag in flags]
    positions = np.arange(len(data))
    ax.barh(positions, data[value_col].to_numpy(), color=colors, height=0.62, linewidth=0, zorder=3)
    ax.set_yticks(positions)
    ax.set_yticklabels([str(name) for name in data.index], fontsize=9.5, color=_INK)
    for tick, flag in zip(ax.get_yticklabels(), flags):
        tick.set_fontweight("bold" if flag else "normal")
    for pos, value, flag in zip(positions, data[value_col].to_numpy(), flags):
        # The word, not only the colour, says which factors pass.
        ax.annotate(f"{value:+.2f}" + ("  passes" if flag else ""), xy=(value, pos), xytext=(5 if value >= 0 else -5, 0),
                    textcoords="offset points", ha="left" if value >= 0 else "right", va="center", fontsize=9, color=_INK,
                    weight="bold" if flag else "normal", zorder=5,
                    bbox=dict(boxstyle="square,pad=0.12", facecolor=_SURFACE, edgecolor="none"))
    ax.axvline(0.0, color=_MUTED, linewidth=1.0, zorder=2)
    if threshold is not None:
        for level in (-abs(threshold), abs(threshold)):
            ax.axvline(level, color=_MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=2)
        ax.annotate(f"|t| = {abs(threshold):g}, a single test", xy=(abs(threshold), 0.0), xycoords=("data", "axes fraction"),
                    xytext=(5, 5), textcoords="offset points", ha="left", va="bottom", fontsize=9, color=_MUTED)
    limit = max(float(data[value_col].abs().max()) if len(data) else 1.0, abs(threshold or 0.0)) * (1.42 if flags.any() else 1.25)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.7, len(data) - 0.3)
    handles = [Patch(color=PALETTE[0], label=flag_label), Patch(color=_NEUTRAL, label="Does not")]
    n_pass = int(flags.sum())
    _titles(fig, title, _auto(subtitle, f"{n_pass} of {len(data)} shown pass after correcting for the number of factors tested"), source)
    _legend_above(fig, ax, handles=handles, ncol=2)
    fig.subplots_adjust(left=0.26, right=0.95)
    return fig, ax


# --------------------------------------------------------------------------- signals and positions


def plot_signal_heatmap(
    scores: pd.DataFrame,
    sort_by: Optional[str] = None,
    limit: float = 3.0,
    title: Optional[str] = "Signal scores by stock",
    subtitle: Optional[str] = "Cross-sectional scores; blue is positive, red is negative",
    source: Optional[str] = None,
    fig_size: Optional[Tuple[float, float]] = None,
):
    """
    Heatmap of signed scores: one row per asset, one column per signal.

    Parameters
    ----------
    scores : pd.DataFrame
        Assets by signals, typically z-scores on the latest date.
    sort_by : str, optional
        Column to rank the rows by (highest first). Defaults to the last column.
    limit : float
        Scores are coloured on a scale from ``-limit`` to ``+limit``.
    """
    if scores.empty:
        raise ValueError("scores is empty.")
    sort_col = sort_by if sort_by is not None else scores.columns[-1]
    data = scores.sort_values(sort_col, ascending=False)
    rows, cols = data.shape
    fig, ax = plt.subplots(figsize=fig_size or (max(7.0, 1.25 * cols + 3.0), max(4.0, 0.30 * rows + 2.2)))
    image = ax.imshow(data.to_numpy(dtype=float), cmap=_DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(np.arange(cols))
    ax.set_xticklabels([str(c) for c in data.columns], fontsize=9.5, color=_INK, rotation=0 if cols <= 7 else 35,
                       ha="center" if cols <= 7 else "right")
    ax.set_yticks(np.arange(rows))
    ax.set_yticklabels([str(i) for i in data.index], fontsize=9.5, color=_INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    # White gaps between cells instead of borders around them.
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=_SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    if rows <= 40 and cols <= 12:
        values = data.to_numpy(dtype=float)
        for i in range(rows):
            for j in range(cols):
                if np.isfinite(values[i, j]):
                    dark = abs(values[i, j]) > 0.62 * limit
                    ax.text(j, i, f"{values[i, j]:+.1f}", ha="center", va="center", fontsize=8.5,
                            color=_SURFACE if dark else _INK)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=9, colors=_MUTED)
    bar.set_label("Score", color=_MUTED, fontsize=9.5)
    _titles(fig, title, subtitle, source)
    fig.subplots_adjust(left=0.14)
    return fig, ax


def plot_signal_changes(
    previous: pd.Series,
    current: pd.Series,
    top: int = 12,
    previous_label: str = "Previous",
    current_label: str = "Now",
    title: Optional[str] = "Largest signal changes",
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Optional[Tuple[float, float]] = None,
):
    """
    The assets whose signal moved most between two dates: a hollow dot where the signal was,
    a filled dot where it is now, joined by a line.
    """
    both = pd.concat([pd.Series(previous, name="previous"), pd.Series(current, name="current")], axis=1).dropna()
    if both.empty:
        raise ValueError("previous and current share no asset with a value in both.")
    both["change"] = both["current"] - both["previous"]
    movers = both.loc[both["change"].abs().sort_values(ascending=False).index[:top]].sort_values("current")
    fig, ax = plt.subplots(figsize=fig_size or (9.5, max(3.5, 0.36 * len(movers) + 1.9)))
    _style(ax, grid_axis="x")
    positions = np.arange(len(movers))
    ax.hlines(positions, movers["previous"], movers["current"], color=_NEUTRAL, linewidth=2.2, zorder=2)
    ax.scatter(movers["previous"], positions, s=70, facecolors=_SURFACE, edgecolors=PALETTE[0], linewidths=1.8, zorder=3,
               label=previous_label)
    ax.scatter(movers["current"], positions, s=78, color=PALETTE[0], edgecolors=_SURFACE, linewidths=1.6, zorder=4,
               label=current_label)
    for pos, (_, row) in zip(positions, movers.iterrows()):
        right = row["current"] >= row["previous"]
        ax.annotate(f"{row['change']:+.2f}", xy=(row["current"], pos), xytext=(9 if right else -9, 0),
                    textcoords="offset points", ha="left" if right else "right", va="center", fontsize=9, color=_INK,
                    zorder=5, bbox=dict(boxstyle="square,pad=0.12", facecolor=_SURFACE, edgecolor="none"))
    ax.set_yticks(positions)
    ax.set_yticklabels([str(i) for i in movers.index], fontsize=9.5, color=_INK)
    ax.axvline(0.0, color=_MUTED, linewidth=1.0, zorder=1)
    ax.margins(x=0.14)
    ax.set_ylim(-0.7, len(movers) - 0.3)
    _titles(fig, title, _auto(subtitle, f"The {len(movers)} largest moves; the number is the change"), source)
    _legend_above(fig, ax, ncol=2)
    fig.subplots_adjust(left=0.14)
    return fig, ax


def plot_weights_history(
    weights: pd.DataFrame,
    top: int = 7,
    title: Optional[str] = "Portfolio weights through time",
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (12, 6),
):
    """
    Stacked portfolio weights through time. The ``top`` largest holdings by average absolute
    weight get their own colour and the rest are summed into "Other". Long weights stack above
    zero and short weights below it.
    """
    data = weights.fillna(0.0)
    if data.empty:
        raise ValueError("weights is empty.")
    top = min(int(top), len(PALETTE) - 1, data.shape[1])
    order = data.abs().mean().sort_values(ascending=False).index
    kept = list(order[:top])
    shown = data[kept].copy()
    if data.shape[1] > top:
        shown["Other"] = data[order[top:]].clip(lower=0.0).sum(axis=1)
        other_short = data[order[top:]].clip(upper=0.0).sum(axis=1)
    else:
        other_short = None
    colors = _colors(len(kept)) + ([_NEUTRAL] if "Other" in shown.columns else [])
    fig, ax = plt.subplots(figsize=fig_size)
    _style(ax)
    longs = shown.clip(lower=0.0)
    ax.stackplot(longs.index, longs.T.to_numpy(), colors=colors, labels=[str(c) for c in shown.columns],
                 edgecolor=_SURFACE, linewidth=1.2, zorder=3)
    shorts = shown[kept].clip(upper=0.0)
    if other_short is not None:
        shorts = shorts.assign(Other=other_short)
    if float(shorts.to_numpy().min()) < 0.0:
        ax.stackplot(shorts.index, shorts.T.to_numpy(), colors=colors, edgecolor=_SURFACE, linewidth=1.2, zorder=3)
        ax.axhline(0.0, color=_MUTED, linewidth=1.0, zorder=4)
    ax.yaxis.set_major_formatter(_pct())
    ax.margins(x=0.0)
    if isinstance(data.index, pd.DatetimeIndex):
        _date_axis(ax)
    gross = float(data.abs().sum(axis=1).iloc[-1])
    _titles(fig, title, _auto(subtitle, f"Latest gross exposure {gross:.0%} across {int((data.iloc[-1] != 0).sum())} holdings"), source)
    _legend_above(fig, ax, ncol=min(len(shown.columns), 8))
    return fig, ax


def plot_risk_contributions(
    contributions: pd.Series,
    title: Optional[str] = "Where the portfolio's risk comes from",
    subtitle: Optional[str] = "Share of portfolio variance",
    source: Optional[str] = None,
    fig_size: Optional[Tuple[float, float]] = None,
):
    """
    Share of portfolio risk by asset or factor, largest first.

    ``contributions`` is normalised to sum to one. A negative share is a position that lowers
    the portfolio's risk.
    """
    values = pd.Series(contributions).dropna().astype(float)
    total = float(values.sum())
    if values.empty or total == 0.0:
        raise ValueError("contributions is empty or sums to zero.")
    share = (values / total).sort_values()
    fig, ax = plt.subplots(figsize=fig_size or (9.5, max(3.2, 0.32 * len(share) + 1.8)))
    _style(ax, grid_axis="x")
    positions = np.arange(len(share))
    ax.barh(positions, share.to_numpy(), color=PALETTE[0], height=0.62, linewidth=0, zorder=3)
    for pos, value in zip(positions, share.to_numpy()):
        # Always to the right of the bar or of zero: a label left of a small negative bar would sit on the names.
        shown = round(float(value), 3) + 0.0                # a share that rounds to zero carries no minus sign
        ax.annotate(f"{shown:+.1%}" if shown < 0 else f"{shown:.1%}", xy=(max(value, 0.0), pos), xytext=(5, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=9, color=_INK)
    ax.set_yticks(positions)
    ax.set_yticklabels([str(i) for i in share.index], fontsize=9.5, color=_INK)
    ax.axvline(0.0, color=_MUTED, linewidth=1.0, zorder=2)
    ax.xaxis.set_major_formatter(_pct())
    ax.margins(x=0.16)
    ax.set_ylim(-0.7, len(share) - 0.3)
    _titles(fig, title, subtitle, source)
    fig.subplots_adjust(left=0.22)
    return fig, ax


def plot_correlation_matrix(
    corr: pd.DataFrame,
    cluster: bool = True,
    title: Optional[str] = "Correlation matrix",
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Optional[Tuple[float, float]] = None,
):
    """
    Correlation heatmap on a fixed -1 to +1 scale. With ``cluster=True`` the rows are reordered
    by hierarchical clustering, so groups that move together sit next to each other.
    """
    data = corr.copy()
    if data.shape[0] != data.shape[1]:
        raise ValueError("corr must be square.")
    if cluster and data.shape[0] > 2:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        clean = data.fillna(0.0).to_numpy(dtype=float)
        distance = np.sqrt(np.clip(0.5 * (1.0 - clean), 0.0, 1.0))
        distance = 0.5 * (distance + distance.T)
        np.fill_diagonal(distance, 0.0)
        order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
        data = data.iloc[order, order]
    n = data.shape[0]
    fig, ax = plt.subplots(figsize=fig_size or (max(6.0, 0.48 * n + 2.6), max(5.0, 0.44 * n + 2.2)))
    image = ax.imshow(data.to_numpy(dtype=float), cmap=_DIVERGING, vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels([str(c) for c in data.columns], rotation=45, ha="right", fontsize=9, color=_INK)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([str(i) for i in data.index], fontsize=9, color=_INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=_SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    if n <= 16:
        values = data.to_numpy(dtype=float)
        for i in range(n):
            for j in range(n):
                if np.isfinite(values[i, j]):
                    ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color=_SURFACE if abs(values[i, j]) > 0.62 else _INK)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=9, colors=_MUTED)
    bar.set_label("Correlation", color=_MUTED, fontsize=9.5)
    off_diagonal = data.to_numpy(dtype=float)[~np.eye(n, dtype=bool)]
    mean_corr = float(np.nanmean(off_diagonal)) if off_diagonal.size else np.nan
    _titles(fig, title, _auto(subtitle, f"Average pairwise correlation {mean_corr:.2f}"
            + ("; ordered by similarity" if cluster and n > 2 else "")), source)
    fig.subplots_adjust(left=0.16, bottom=0.18)
    return fig, ax


# --------------------------------------------------------------------------- regimes


def plot_regime_timeline(
    price: pd.Series,
    stress: pd.Series,
    indicator: Optional[pd.Series] = None,
    threshold: Optional[float] = None,
    indicator_label: str = "Turbulence",
    title: Optional[str] = "Market regime",
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (12, 7),
):
    """
    A price with the periods flagged as stressed shaded, and optionally the indicator behind
    the flag in its own panel.

    Parameters
    ----------
    price : pd.Series
        Price or cumulative-wealth series.
    stress : pd.Series
        Boolean (or 0/1) series on the same dates: True where the regime is stressed.
    indicator : pd.Series, optional
        The measure the regime is read from (turbulence, a regime probability, ...).
    threshold : float, optional
        Level of ``indicator`` above which the regime counts as stressed.
    """
    px = pd.Series(price).dropna().astype(float)
    flag = pd.Series(stress).reindex(px.index).fillna(False).astype(bool)
    panels = 2 if indicator is not None else 1
    fig, axes = plt.subplots(panels, 1, figsize=fig_size if panels == 2 else (fig_size[0], fig_size[1] * 0.7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2][:panels], "hspace": 0.12}, squeeze=False)
    axes = axes[:, 0]
    top = axes[0]
    _style(top)
    top.plot(px.index, px, color=PALETTE[0], linewidth=2, zorder=3, label=str(px.name or "Price"))

    def _shade(ax) -> None:
        change = flag.astype(int).diff().fillna(int(flag.iloc[0]) if len(flag) else 0)
        starts = list(flag.index[change == 1])
        ends = list(flag.index[change == -1])
        if len(flag) and flag.iloc[0] and (not starts or starts[0] != flag.index[0]):
            starts.insert(0, flag.index[0])
        if len(ends) < len(starts):
            ends.append(flag.index[-1])
        for begin, end in zip(starts, ends):
            ax.axvspan(begin, end, color=to_rgba(_STATUS["serious"], 0.22), linewidth=0, zorder=1)

    _shade(top)
    handles = [plt.Line2D([0], [0], color=PALETTE[0], linewidth=2, label=str(px.name or "Price")),
               Patch(color=to_rgba(_STATUS["serious"], 0.35), label="Stressed regime")]
    if indicator is not None:
        bottom = axes[1]
        _style(bottom)
        series = pd.Series(indicator).reindex(px.index).astype(float)
        bottom.plot(series.index, series, color=_INK, linewidth=1.4, zorder=3)
        _shade(bottom)
        if threshold is not None:
            _reference_line(bottom, float(threshold), f"Threshold {threshold:.3g}")
        bottom.set_ylabel(indicator_label, color=_MUTED, fontsize=10)
    share = float(flag.mean()) if len(flag) else 0.0
    now = "stressed" if len(flag) and bool(flag.iloc[-1]) else "calm"
    if isinstance(px.index, pd.DatetimeIndex):
        _date_axis(axes[-1])
    _titles(fig, title, _auto(subtitle, f"Latest reading: {now}. Stressed on {share:.0%} of days shown"), source)
    _legend_above(fig, top, handles=handles, ncol=2)
    return fig, axes


# --------------------------------------------------------------------------- tear sheet


def _summary_stats(returns: pd.Series, ann_factor: int) -> Dict[str, float]:
    clean = returns.dropna()
    if clean.empty:
        return {"cagr": np.nan, "vol": np.nan, "sharpe": np.nan, "max_dd": np.nan}
    years = len(clean) / float(ann_factor)
    wealth = (1.0 + clean).cumprod()
    vol = float(clean.std(ddof=1) * np.sqrt(ann_factor)) if len(clean) > 1 else np.nan
    return {
        "cagr": float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 and wealth.iloc[-1] > 0 else np.nan,
        "vol": vol,
        "sharpe": float(clean.mean() * ann_factor / vol) if vol and vol > 0 else np.nan,
        "max_dd": float((wealth / wealth.cummax() - 1.0).min()),
    }


def plot_strategy_tearsheet(
    returns: pd.Series,
    benchmark: Optional[pd.Series] = None,
    window: int = 126,
    ann_factor: int = 252,
    title: Optional[str] = None,
    source: Optional[str] = None,
    fig_size: Tuple[float, float] = (14, 10),
):
    """
    One-page summary of a strategy: headline numbers, growth against the benchmark, drawdown,
    rolling Sharpe ratio and calendar-month returns.

    Parameters
    ----------
    returns : pd.Series
        Simple returns of the strategy per period, indexed by date.
    benchmark : pd.Series, optional
        Simple returns of the benchmark on the same dates.
    """
    strat = pd.Series(returns).dropna().astype(float)
    if strat.empty or not isinstance(strat.index, pd.DatetimeIndex):
        raise ValueError("returns must be a non-empty Series indexed by date.")
    name = str(strat.name) if strat.name is not None else "Strategy"
    series = {name: strat}
    if benchmark is not None:
        bench = pd.Series(benchmark).reindex(strat.index).astype(float)
        series[str(bench.name) if bench.name is not None else "Benchmark"] = bench
    data = pd.DataFrame(series)
    colors = _colors(data.shape[1])

    fig = plt.figure(figsize=fig_size)
    grid = fig.add_gridspec(3, 2, height_ratios=[0.42, 3, 2.6], hspace=0.34, wspace=0.16,
                            left=0.06, right=0.90, top=0.90, bottom=0.07)
    fig.patch.set_facecolor(_SURFACE)

    # Headline numbers: the figure a reader wants first is stated, not left to be read off a chart.
    tiles = fig.add_subplot(grid[0, :])
    tiles.axis("off")
    stats = _summary_stats(strat, ann_factor)
    entries = [("Annual return", f"{stats['cagr']:.1%}"), ("Annual volatility", f"{stats['vol']:.1%}"),
               ("Sharpe ratio", f"{stats['sharpe']:.2f}"), ("Maximum drawdown", f"{stats['max_dd']:.1%}")]
    if benchmark is not None:
        active = (data.iloc[:, 0] - data.iloc[:, 1]).dropna()
        te = float(active.std(ddof=1) * np.sqrt(ann_factor)) if len(active) > 1 else np.nan
        entries.append(("Information ratio", f"{active.mean() * ann_factor / te:.2f}" if te and te > 0 else "n/a"))
    for i, (label, value) in enumerate(entries):
        x = i / len(entries)
        tiles.text(x, 0.95, label, ha="left", va="top", fontsize=10, color=_MUTED, transform=tiles.transAxes)
        tiles.text(x, 0.45, value, ha="left", va="top", fontsize=19, weight="bold", color=_INK, transform=tiles.transAxes)

    wealth_ax = fig.add_subplot(grid[1, 0])
    _style(wealth_ax)
    wealth = (1.0 + data.fillna(0.0)).cumprod()
    for column, color in zip(wealth.columns, colors):
        wealth_ax.plot(wealth.index, wealth[column], color=color, linewidth=2, label=str(column), zorder=3)
    wealth_ax.set_title("Growth of 1 invested", loc="left", fontsize=11, color=_INK)
    _date_axis(wealth_ax)
    if wealth.shape[1] > 1:
        _legend(wealth_ax)

    dd_ax = fig.add_subplot(grid[1, 1])
    _style(dd_ax)
    dd = _drawdowns(data[[name]])[name]
    dd_ax.plot(dd.index, dd, color=colors[0], linewidth=2, zorder=3)
    dd_ax.fill_between(dd.index, dd, 0.0, color=to_rgba(colors[0], 0.10), linewidth=0, zorder=2)
    dd_ax.yaxis.set_major_formatter(_pct())
    _date_axis(dd_ax)
    dd_ax.set_title(f"Drawdown of {name}", loc="left", fontsize=11, color=_INK)

    sharpe_ax = fig.add_subplot(grid[2, 0])
    _style(sharpe_ax)
    rolling = data.rolling(window, min_periods=window)
    sharpe = rolling.mean() / rolling.std(ddof=1) * np.sqrt(ann_factor)
    for column, color in zip(sharpe.columns, colors):
        sharpe_ax.plot(sharpe.index, sharpe[column], color=color, linewidth=2, label=str(column), zorder=3)
    _reference_line(sharpe_ax, 0.0)
    _date_axis(sharpe_ax)
    sharpe_ax.set_title(f"Rolling Sharpe ratio ({window} periods)", loc="left", fontsize=11, color=_INK)
    if sharpe.shape[1] > 1:
        _legend(sharpe_ax)

    month_ax = fig.add_subplot(grid[2, 1])
    monthly = (1.0 + strat).groupby([strat.index.year, strat.index.month]).prod() - 1.0
    table = monthly.unstack(level=1).reindex(columns=range(1, 13))
    limit = max(float(np.nanmax(np.abs(table.to_numpy()))) if table.size else 0.01, 1e-6)
    month_ax.imshow(table.to_numpy(dtype=float), cmap=_DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    month_ax.set_xticks(np.arange(12))
    month_ax.set_xticklabels(list("JFMAMJJASOND"), fontsize=9, color=_MUTED)
    month_ax.set_yticks(np.arange(len(table.index)))
    month_ax.set_yticklabels([str(y) for y in table.index], fontsize=9, color=_MUTED)
    month_ax.tick_params(length=0)
    for side in month_ax.spines.values():
        side.set_visible(False)
    month_ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
    month_ax.set_yticks(np.arange(-0.5, len(table.index), 1), minor=True)
    month_ax.grid(which="minor", color=_SURFACE, linewidth=2)
    month_ax.tick_params(which="minor", length=0)
    values = table.to_numpy(dtype=float)
    if values.shape[0] <= 12:
        for i in range(values.shape[0]):
            for j in range(12):
                if np.isfinite(values[i, j]):
                    month_ax.text(j, i, f"{values[i, j] * 100:.1f}", ha="center", va="center", fontsize=8,
                                  color=_SURFACE if abs(values[i, j]) > 0.62 * limit else _INK)
    month_ax.set_title(f"Monthly returns of {name} (%)", loc="left", fontsize=11, color=_INK)

    span = f"{strat.index[0]:%b %Y} to {strat.index[-1]:%b %Y}"
    fig.text(0.06, 0.975, _auto(title, f"{name}: performance summary"), ha="left", va="top", fontsize=15, weight="bold", color=_INK)
    fig.text(0.06, 0.945, span + (f". Source: {source}" if source else ""), ha="left", va="top", fontsize=10.5, color=_MUTED)
    return fig, {"tiles": tiles, "wealth": wealth_ax, "drawdown": dd_ax, "rolling_sharpe": sharpe_ax, "monthly": month_ax}
