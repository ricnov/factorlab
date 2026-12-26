"""
Net-of-cost factor evaluation for FactorLab:
    src/factorlab/factors/analysis/net_of_cost.py

A factor with a high gross quantile spread can be worthless after trading costs when its ranking
changes quickly. This module simulates the factor portfolio one bar at a time, measures turnover
against drifted weights (the same accounting as `BacktestEngine`), and reports gross and net
returns, the breakeven trading cost, and the cost / holding-period trade-off.

References
----------
- Jegadeesh, N., & Titman, S. (1993). Returns to Buying Winners and Selling Losers. Journal of
  Finance 48(1). (Overlapping cohorts for holding periods longer than one bar.)
- Novy-Marx, R., & Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. Review of
  Financial Studies 29(1). (Net-of-cost spreads, turnover and cost mitigation by slower trading.)
- DeMiguel, V., Martin-Utrera, A., Nogales, F. J., & Uppal, R. (2020). A Transaction-Cost
  Perspective on the Multitude of Firm Characteristics. Review of Financial Studies 33(5).
"""

from typing import Any, Dict, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

from factorlab.factors.analysis.ic import _newey_west_se_mean
from factorlab.factors.analysis.quantiles import _assign_cs_quantiles


def _as_panel_series(x: Union[pd.Series, pd.DataFrame], what: str) -> pd.Series:
    s = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x
    if not isinstance(s.index, pd.MultiIndex):
        raise ValueError(f"{what} must be indexed by a MultiIndex (date, ticker).")
    s = s.astype("float64").replace([np.inf, -np.inf], np.nan).sort_index()
    return s.loc[~s.index.duplicated(keep="last")]


def factor_portfolio_weights(
    factor: Union[pd.Series, pd.DataFrame],
    quantiles: int = 5,
    weighting: str = "equal",
    long_only: bool = False,
    holding_period: int = 1,
    lag: int = 0,
) -> pd.DataFrame:
    """
    Target weights of the factor portfolio on every date (wide: dates x tickers).

    Long-short portfolios hold +1 in the long leg and -1 in the short leg (gross exposure 2, net 0).
    Long-only portfolios hold +1. Rows are NaN on dates where no portfolio can be formed.

    Parameters
    ----------
    weighting : {"equal", "rank"}
        "equal": equal weights in the top quantile minus equal weights in the bottom quantile.
        "rank": weights proportional to the demeaned cross-sectional rank over the whole universe
        (`quantiles` is ignored).
    holding_period : int
        With h > 1 the target is the average of the portfolios formed on the last h dates
        (Jegadeesh-Titman overlapping cohorts), so roughly 1/h of the book is renewed each bar.
    lag : int
        Extra bars between observing the factor and trading on it.
    """
    q, h, lg = int(quantiles), int(holding_period), int(lag)
    if q < 2:
        raise ValueError("quantiles must be >= 2.")
    if h < 1 or lg < 0:
        raise ValueError("holding_period must be >= 1 and lag must be >= 0.")
    if weighting not in {"equal", "rank"}:
        raise ValueError("weighting must be 'equal' or 'rank'.")

    f_all = _as_panel_series(factor, "factor")
    all_dates = f_all.index.get_level_values(0).unique().sort_values()
    all_tickers = f_all.index.get_level_values(1).unique()
    s = f_all.dropna()
    min_names = q if weighting == "equal" else 2
    counts = s.groupby(level=0).transform("count")
    nuniq = s.groupby(level=0).transform("nunique")
    s = s[(counts >= min_names) & (nuniq >= 2)]
    if s.empty:
        return pd.DataFrame(np.nan, index=all_dates, columns=all_tickers, dtype="float64")

    if weighting == "equal":
        bins = _assign_cs_quantiles(s, q)
        top = (bins == q).astype("float64")
        w = top / top.groupby(level=0).transform("sum")
        if not long_only:
            bot = (bins == 1).astype("float64")
            w = w - bot / bot.groupby(level=0).transform("sum")
    else:
        rk = s.groupby(level=0).rank(method="average")
        x = rk - rk.groupby(level=0).transform("mean")
        pos = x.clip(lower=0.0)
        w = pos / pos.groupby(level=0).transform("sum")
        if not long_only:
            neg = (-x).clip(lower=0.0)
            w = w - neg / neg.groupby(level=0).transform("sum")

    wide = w.unstack(level=1).reindex(index=all_dates, columns=all_tickers)
    return _overlap(wide, h, lg)


def _overlap(wide: pd.DataFrame, holding_period: int, lag: int) -> pd.DataFrame:
    """Average of the portfolios formed on the last `holding_period` dates, traded `lag` bars later. NaN rows: no portfolio."""
    formed = wide.notna().any(axis=1)
    wide = wide.fillna(0.0)
    wide.loc[~formed] = np.nan
    if holding_period > 1:
        any_cohort = formed.astype(int).rolling(holding_period, min_periods=1).sum() > 0
        wide = wide.rolling(holding_period, min_periods=1).mean()
        wide.loc[~any_cohort] = np.nan
    if lag > 0:
        wide = wide.shift(lag)
    return wide


def _simulate(
    target: np.ndarray,
    rets: np.ndarray,
    cost: Optional[np.ndarray],
    delisting_return: Optional[float],
    trade_rate: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Bar-by-bar simulation. Weights set at the close of bar t earn the return of bar t+1; turnover at t is
    measured against the weights drifted through bar t. Returns (gross, turnover, cost_per_unit, exposure, short),
    each of length T. `cost_per_unit[t]` is the fraction of capital paid at the rebalance of bar t; it equals the
    turnover when `cost` is None (unit cost). The initial build of the portfolio is not charged. `exposure[t]` and
    `short[t]` are the sums of the absolute and of the short weights that earned the return of bar t. With a
    `trade_rate` below 1 only that share of the gap to the target is traded on every bar with a target. An asset
    without a return on the bar is then not traded (its exchange is closed), unless it has no later return either:
    it is gone, and what is held of it is closed in full.
    """
    n_t, n_a = rets.shape
    gross = np.full(n_t, np.nan)
    turnover = np.full(n_t, np.nan)
    cost_frac = np.zeros(n_t)
    exposure, short = np.full(n_t, np.nan), np.full(n_t, np.nan)
    w = np.zeros(n_a)
    invested = False
    had_ret = np.zeros(n_a, dtype=bool)
    if trade_rate < 1.0:
        priced = np.isfinite(rets)
        last_bar = np.where(priced.any(axis=0), n_t - 1 - priced[::-1].argmax(axis=0), -1)
    for t in range(n_t):
        r_t = rets[t]
        finite = np.isfinite(r_t)
        if invested:
            r_eff = np.where(finite, r_t, 0.0)
            if delisting_return is not None:
                r_eff = np.where((~finite) & had_ret & (w != 0.0), delisting_return, r_eff)
            g = float(w @ r_eff)
            gross[t] = g
            exposure[t], short[t] = np.abs(w).sum(), -np.minimum(w, 0.0).sum()
            denom = 1.0 + g
            w = (w * (1.0 + r_eff)) / denom if denom > 1e-12 else np.zeros(n_a)
        had_ret = finite
        tgt = target[t]
        if np.isfinite(tgt[0]):
            if invested:
                if trade_rate < 1.0:
                    tgt = np.where(finite, w + trade_rate * (tgt - w), np.where(t > last_bar, 0.0, w))
                trade = np.abs(tgt - w)
                turnover[t] = float(trade.sum())
                cost_frac[t] = turnover[t] if cost is None else float((trade * cost[t]).sum())
            w = tgt.copy()
            invested = True
        elif invested:
            turnover[t] = 0.0
    return gross, turnover, cost_frac, exposure, short


def _rate(trade_rate: float) -> float:
    rate = float(trade_rate)
    if not 0.0 < rate <= 1.0:
        raise ValueError("trade_rate must be above 0 and at most 1.")
    return rate


def _prepare(factor, returns, quantiles, weighting, long_only, holding_period, lag):
    r_s = _as_panel_series(returns, "returns")
    wide_r = r_s.unstack(level=1).sort_index()
    w = factor_portfolio_weights(
        factor, quantiles=quantiles, weighting=weighting, long_only=long_only, holding_period=holding_period, lag=lag
    )
    cols = wide_r.columns.union(w.columns)
    wide_r = wide_r.reindex(columns=cols)
    w = w.reindex(index=wide_r.index, columns=cols)
    formed = w.notna().any(axis=1)
    w = w.fillna(0.0)
    w.loc[~formed] = np.nan
    return wide_r, w


def _stats(gross: pd.Series, net: pd.Series, turnover: pd.Series, ann_factor: int, nw_lags: Optional[int]) -> Dict[str, float]:
    g = gross.dropna()
    n = net.reindex(g.index).dropna()
    n_obs = len(g)
    if n_obs < 2:
        keys = ["mean_gross", "mean_net", "ann_gross", "ann_net", "gross_sharpe", "net_sharpe", "gross_t_stat",
                "net_t_stat", "mean_turnover", "ann_turnover", "cost_drag_ann", "breakeven_cost_bps"]
        return {**{k: np.nan for k in keys}, "n_obs": n_obs}
    lags = int(nw_lags) if nw_lags is not None else int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))

    def _sharpe(x: pd.Series) -> float:
        sd = float(x.std(ddof=1))
        return float(x.mean() / sd * np.sqrt(ann_factor)) if sd > 0.0 else np.nan

    def _t(x: pd.Series) -> float:
        se = _newey_west_se_mean(x.to_numpy(dtype="float64"), max_lags=lags)
        return float(x.mean() / se) if (np.isfinite(se) and se > 0.0) else np.nan

    mean_to = float(turnover.dropna().mean()) if turnover.notna().any() else np.nan
    mean_g, mean_n = float(g.mean()), float(n.mean())
    return {
        "mean_gross": mean_g,
        "mean_net": mean_n,
        "ann_gross": mean_g * ann_factor,
        "ann_net": mean_n * ann_factor,
        "gross_sharpe": _sharpe(g),
        "net_sharpe": _sharpe(n),
        "gross_t_stat": _t(g),
        "net_t_stat": _t(n),
        "mean_turnover": mean_to,
        "ann_turnover": mean_to * ann_factor if np.isfinite(mean_to) else np.nan,
        "cost_drag_ann": (mean_g - mean_n) * ann_factor,
        "breakeven_cost_bps": (mean_g / mean_to * 1e4) if (np.isfinite(mean_to) and mean_to > 0.0) else np.nan,
        "n_obs": n_obs,
    }


def _net_from(gross: np.ndarray, cost_frac: np.ndarray) -> np.ndarray:
    """Cost paid at the rebalance of bar t reduces the capital that earns the return of bar t+1."""
    prev_cost = np.concatenate([[0.0], cost_frac[:-1]])
    return (1.0 - prev_cost) * (1.0 + gross) - 1.0


def _account(
    w: pd.DataFrame,
    wide_r: pd.DataFrame,
    cost_bps: Union[float, pd.Series, pd.DataFrame],
    caller: str,
    delisting_return: Optional[float],
    ann_factor: int,
    nw_lags: Optional[int],
    borrow_bps: float = 0.0,
    trade_rate: float = 1.0,
) -> Dict[str, Any]:
    """Costs, simulation and statistics of the target weights `w` on the returns `wide_r` (same dates and assets)."""
    rate = _rate(trade_rate)
    if rate < 1.0:                                                  # towards the newest target on every bar, also between two of them
        w = w.ffill()
    if np.isscalar(cost_bps):
        if not np.isfinite(float(cost_bps)) or float(cost_bps) < 0.0:
            raise ValueError("cost_bps must be finite and >= 0.")
        cost_arr = None
        unit = float(cost_bps) / 1e4
    else:
        c_wide = _as_panel_series(cost_bps, "cost_bps").unstack(level=1).reindex(index=wide_r.index, columns=wide_r.columns)
        if not bool(c_wide.notna().any().any()):
            raise ValueError("cost_bps has no finite value on the dates and assets of `returns`.")
        if bool((c_wide < 0.0).any().any()):
            raise ValueError("cost_bps must be >= 0.")
        # An asset trades on the dates it is held and on the date it leaves the portfolio. Missing costs
        # are always filled, so no trade is ever free by accident.
        held = w.ffill().fillna(0.0).ne(0.0)
        if rate < 1.0:                                              # a position outlives its target: keep the asset's last known cost
            held, c_wide = held.cummax(), c_wide.ffill()
        traded = held | held.shift(1, fill_value=False)
        n_missing = int((c_wide.isna() & traded).sum().sum())
        fill = float(np.nanmedian(c_wide.to_numpy(dtype=float)))
        if n_missing > 0:
            warn(
                f"{caller}: {n_missing} asset-dates in the portfolio have no cost data; using the "
                f"panel median ({fill:.2f} bps).",
                RuntimeWarning,
            )
        cost_arr = c_wide.fillna(fill).to_numpy(dtype=float) / 1e4
        unit = 1.0

    gross, turnover, cost_frac, exposure, short = _simulate(
        w.to_numpy(dtype=float), wide_r.to_numpy(dtype=float), cost_arr,
        None if delisting_return is None else float(delisting_return), rate,
    )
    cost_frac = cost_frac * unit
    net = _net_from(gross, cost_frac)
    if borrow_bps > 0.0:
        net = net - short * borrow_bps / 1e4 / ann_factor

    idx = wide_r.index
    gross_s = pd.Series(gross, index=idx, name="gross")
    net_s = pd.Series(net, index=idx, name="net")
    to_s = pd.Series(turnover, index=idx, name="turnover")
    cost_s = pd.Series(np.where(np.isfinite(turnover), cost_frac, np.nan), index=idx, name="cost")
    out: Dict[str, Any] = {"gross_series": gross_s, "net_series": net_s, "turnover_series": to_s, "cost_series": cost_s,
                           "exposure_series": pd.Series(exposure, index=idx, name="exposure")}
    out.update(_stats(gross_s, net_s, to_s, ann_factor, nw_lags))
    return out


def net_factor_returns(
    factor: Union[pd.Series, pd.DataFrame],
    returns: Union[pd.Series, pd.DataFrame],
    quantiles: int = 5,
    cost_bps: Union[float, pd.Series, pd.DataFrame] = 10.0,
    holding_period: int = 1,
    weighting: str = "equal",
    long_only: bool = False,
    lag: int = 0,
    ann_factor: int = 252,
    delisting_return: Optional[float] = None,
    nw_lags: Optional[int] = None,
    trade_rate: float = 1.0,
) -> Dict[str, Any]:
    """
    Gross and net-of-cost returns of a factor portfolio.

    Parameters
    ----------
    factor : pd.Series or pd.DataFrame
        Factor values on a MultiIndex (date, ticker) panel. The value at date t must use data <= t.
    returns : pd.Series or pd.DataFrame
        One-period simple returns; the value at date t is the return earned over (t-1, t].
    cost_bps : float, pd.Series or pd.DataFrame
        One-way trading cost in basis points of traded notional (half-spread plus commission plus
        impact). A MultiIndex Series gives a cost per asset and date.
    holding_period, weighting, long_only, lag
        See `factor_portfolio_weights`.
    delisting_return : float, optional
        Return applied to a held asset on the first bar its return goes missing (for example -0.30).
        If None, a missing return counts as 0%.
    nw_lags : int, optional
        Newey-West lags for the t-statistics. Default: floor(4 * (T / 100) ** (2 / 9)).
    trade_rate : float
        Share of the gap to the target weights traded on every bar, see `net_portfolio_returns`.

    Returns
    -------
    dict with
        gross_series, net_series : pd.Series of per-bar portfolio returns.
        turnover_series : pd.Series, sum of absolute weight changes per rebalance (both legs, as a
            fraction of the capital of one leg). The initial build is excluded and not charged.
        cost_series : pd.Series, fraction of capital paid in costs at each rebalance.
        mean_gross, mean_net, ann_gross, ann_net, gross_sharpe, net_sharpe, gross_t_stat, net_t_stat,
        mean_turnover, ann_turnover, cost_drag_ann, n_obs : summary statistics.
        breakeven_cost_bps : the uniform one-way cost at which the average net return is zero
            (mean gross return divided by mean turnover).
    """
    if delisting_return is not None and (not np.isfinite(float(delisting_return)) or float(delisting_return) < -1.0):
        raise ValueError("delisting_return must be finite and >= -1.0.")
    wide_r, w = _prepare(factor, returns, quantiles, weighting, long_only, holding_period, lag)

    out = _account(w, wide_r, cost_bps, "net_factor_returns", delisting_return, int(ann_factor), nw_lags, trade_rate=trade_rate)
    del out["exposure_series"]
    return out


def net_portfolio_returns(
    weights: pd.DataFrame,
    returns: Union[pd.Series, pd.DataFrame],
    cost_bps: Union[float, pd.Series, pd.DataFrame] = 10.0,
    holding_period: int = 1,
    lag: int = 0,
    borrow_bps: float = 0.0,
    ann_factor: int = 252,
    delisting_return: Optional[float] = None,
    nw_lags: Optional[int] = None,
    trade_rate: float = 1.0,
) -> Dict[str, Any]:
    """
    Gross and net-of-cost returns of any table of target weights, with the accounting of `net_factor_returns`.

    Parameters
    ----------
    weights : pd.DataFrame
        dates x assets. The row of date t must use data <= t. A missing row means no portfolio is formed on that
        date; a missing cell in a row with other weights means no position. The rows need not add up to anything.
    returns : pd.Series or pd.DataFrame
        One-period simple returns on a (date, asset) index; the value at date t is earned over (t-1, t].
    holding_period, lag
        Both count bars of `returns`. With a holding period of h the portfolio held is the average of the rows of the
        last h bars, traded `lag` bars later. With one row per bar this is what `net_factor_returns` does; that
        function counts the dates of the factor instead, so a weekly factor is held h weeks there. When no row falls
        in the last h bars, the last portfolio is held on.
    borrow_bps : float
        Annual fee in basis points on the value of the short positions.
    trade_rate : float
        Share of the gap between the portfolio held and its target that is traded on every bar (Garleanu and Pedersen
        2013: with trading costs, move part of the way). 1 trades all of it, on the bars that have a target. Below 1 the
        newest target is pursued on every bar of ``returns`` until the next one comes, so the speed does not depend on
        how often there is a new one: with ``trade_rate=0.05`` and ``holding_period=1`` half of a new position is built
        after 14 bars. The daily drift of the weights is hardly traded back. An asset without a return on a bar is not
        traded on it; one that has no later return either is closed in full.
    cost_bps, delisting_return, nw_lags
        See `net_factor_returns`.

    Returns
    -------
    dict
        The entries of `net_factor_returns`, and `exposure_series`: the sum of the absolute weights that earned each
        bar's return. `net_series` is after trading costs and the borrow fee.
    """
    h, lg, borrow = int(holding_period), int(lag), float(borrow_bps)
    if h < 1 or lg < 0:
        raise ValueError("holding_period must be >= 1 and lag must be >= 0.")
    if not np.isfinite(borrow) or borrow < 0.0:
        raise ValueError("borrow_bps must be finite and >= 0.")
    if delisting_return is not None and (not np.isfinite(float(delisting_return)) or float(delisting_return) < -1.0):
        raise ValueError("delisting_return must be finite and >= -1.0.")
    if weights.index.has_duplicates or weights.columns.has_duplicates:
        raise ValueError("weights has duplicate dates or assets.")
    wide_r = _as_panel_series(returns, "returns").unstack(level=1).sort_index()
    table = weights.astype("float64").replace([np.inf, -np.inf], np.nan).sort_index()
    if not table.index.isin(wide_r.index).all():
        raise ValueError("weights has dates that are not among the dates of `returns`.")
    cols = wide_r.columns.union(table.columns)
    wide_r = wide_r.reindex(columns=cols)
    w = _overlap(table.reindex(index=wide_r.index, columns=cols), h, lg)
    return _account(w, wide_r, cost_bps, "net_portfolio_returns", delisting_return, int(ann_factor), nw_lags, borrow, trade_rate)


def cost_sensitivity(
    factor: Union[pd.Series, pd.DataFrame],
    returns: Union[pd.Series, pd.DataFrame],
    cost_grid_bps: Sequence[float] = (0.0, 5.0, 10.0, 20.0, 50.0),
    holding_periods: Sequence[int] = (1, 5, 21),
    quantiles: int = 5,
    weighting: str = "equal",
    long_only: bool = False,
    lag: int = 0,
    ann_factor: int = 252,
    delisting_return: Optional[float] = None,
) -> Dict[str, Union[pd.DataFrame, pd.Series]]:
    """
    Net performance of a factor portfolio across one-way trading costs and holding periods.

    Longer holding periods trade less and keep more of a slow signal; faster signals lose their edge
    when held too long. The table shows which combination survives the costs you actually pay.

    Returns
    -------
    dict with
        ann_net_return, net_sharpe : pd.DataFrame (index: holding period, columns: cost in bps).
        ann_gross_return, ann_turnover, breakeven_cost_bps : pd.Series indexed by holding period.
    """
    costs = [float(c) for c in cost_grid_bps]
    if not costs or min(costs) < 0.0:
        raise ValueError("cost_grid_bps must contain non-negative costs.")
    hps = sorted({int(h) for h in holding_periods})
    if not hps or hps[0] < 1:
        raise ValueError("holding_periods must be positive integers.")

    ann_net = pd.DataFrame(index=hps, columns=costs, dtype="float64")
    sharpe = pd.DataFrame(index=hps, columns=costs, dtype="float64")
    ann_gross, ann_to, breakeven = {}, {}, {}
    for h in hps:
        wide_r, w = _prepare(factor, returns, quantiles, weighting, long_only, h, lag)
        gross, turnover, unit_cost, _, _ = _simulate(
            w.to_numpy(dtype=float), wide_r.to_numpy(dtype=float), None,
            None if delisting_return is None else float(delisting_return),
        )
        valid = np.isfinite(gross)
        for c in costs:
            net = _net_from(gross, unit_cost * (c / 1e4))[valid]
            if net.size < 2:
                continue
            ann_net.loc[h, c] = float(net.mean() * ann_factor)
            sd = float(net.std(ddof=1))
            sharpe.loc[h, c] = float(net.mean() / sd * np.sqrt(ann_factor)) if sd > 0.0 else np.nan
        mean_g = float(np.mean(gross[valid])) if valid.any() else np.nan
        mean_to = float(np.nanmean(turnover)) if np.isfinite(turnover).any() else np.nan
        ann_gross[h] = mean_g * ann_factor
        ann_to[h] = mean_to * ann_factor
        breakeven[h] = (mean_g / mean_to * 1e4) if (np.isfinite(mean_to) and mean_to > 0.0) else np.nan
    for df in (ann_net, sharpe):
        df.index.name = "holding_period"
        df.columns.name = "cost_bps"
    return {
        "ann_net_return": ann_net,
        "net_sharpe": sharpe,
        "ann_gross_return": pd.Series(ann_gross, name="ann_gross_return").rename_axis("holding_period"),
        "ann_turnover": pd.Series(ann_to, name="ann_turnover").rename_axis("holding_period"),
        "breakeven_cost_bps": pd.Series(breakeven, name="breakeven_cost_bps").rename_axis("holding_period"),
    }
