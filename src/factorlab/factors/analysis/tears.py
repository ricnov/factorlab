from typing import Any, Dict, Optional, Sequence, Union
import pandas as pd

from factorlab.factors.analysis.ic import compute_ic, ic_decay, ic_summary
from factorlab.factors.analysis.net_of_cost import net_factor_returns
from factorlab.factors.analysis.quantiles import compute_quantile_returns, quantile_spread
from factorlab.factors.analysis.turnover import factor_autocorrelation, quantile_turnover


def create_factor_tear_sheet(
    factor: Union[pd.Series, pd.DataFrame],
    forward_returns: Union[pd.Series, pd.DataFrame],
    quantiles: int = 5,
    method: str = "spearman",
    ann_factor: int = 252,
    horizon: int = 1,
    ret_type: str = "simple",
    returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
    cost_bps: Optional[Union[float, pd.Series, pd.DataFrame]] = None,
    holding_period: int = 1,
    decay_horizons: Optional[Sequence[int]] = (1, 5, 10, 21),
) -> Dict[str, Any]:
    """
    Builds a complete factor tear-sheet dictionary containing IC series & summary,
    quantile bucket returns, top-minus-bottom spread stats, autocorrelation, and turnover.

    When `returns` (one-period simple returns, the value at date t earned over (t-1, t]) is given, the
    tear sheet also contains `ic_decay` (IC by horizon; skipped if `decay_horizons` is None) and, if
    `cost_bps` is given, `net_spread_stats` (gross and net-of-cost returns of the top-minus-bottom
    portfolio, its turnover and breakeven cost; see `net_factor_returns`).
    """
    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    r_s = forward_returns.iloc[:, 0] if isinstance(forward_returns, pd.DataFrame) else forward_returns.copy()

    ic_s = compute_ic(f_s, r_s, method=method)
    ic_stats = ic_summary(ic_s, ann_factor=ann_factor, horizon=horizon)
    q_rets = compute_quantile_returns(f_s, r_s, quantiles=quantiles, ret_type=ret_type)
    sp_stats = quantile_spread(q_rets, ann_factor=ann_factor, horizon=horizon)
    ac_s = factor_autocorrelation(f_s, lag=1, method=method)
    to_df = quantile_turnover(f_s, quantiles=quantiles, lag=1)

    extras: Dict[str, Any] = {}
    if returns is not None:
        if decay_horizons is not None:
            extras["ic_decay"] = ic_decay(f_s, returns, horizons=decay_horizons, method=method, ann_factor=ann_factor)
        if cost_bps is not None:
            extras["net_spread_stats"] = net_factor_returns(
                f_s, returns, quantiles=quantiles, cost_bps=cost_bps, holding_period=holding_period, ann_factor=ann_factor
            )

    return {
        **extras,
        "ic_series": ic_s,
        "ic_summary": ic_stats,
        "quantile_returns": q_rets,
        "spread_stats": sp_stats,
        "autocorrelation": ac_s,
        "mean_autocorrelation": float(ac_s.dropna().mean()) if ac_s.notna().any() else float("nan"),
        "quantile_turnover": to_df,
    }
