from typing import Any, Dict, Union
import pandas as pd

from factorlab.factors.analysis.ic import compute_ic, ic_summary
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
) -> Dict[str, Any]:
    """
    Builds a complete factor tear-sheet dictionary containing IC series & summary,
    quantile bucket returns, top-minus-bottom spread stats, autocorrelation, and turnover.
    """
    f_s = factor.iloc[:, 0] if isinstance(factor, pd.DataFrame) else factor.copy()
    r_s = forward_returns.iloc[:, 0] if isinstance(forward_returns, pd.DataFrame) else forward_returns.copy()

    ic_s = compute_ic(f_s, r_s, method=method)
    ic_stats = ic_summary(ic_s, ann_factor=ann_factor, horizon=horizon)
    q_rets = compute_quantile_returns(f_s, r_s, quantiles=quantiles, ret_type=ret_type)
    sp_stats = quantile_spread(q_rets, ann_factor=ann_factor, horizon=horizon)
    ac_s = factor_autocorrelation(f_s, lag=1, method=method)
    to_df = quantile_turnover(f_s, quantiles=quantiles, lag=1)

    return {
        "ic_series": ic_s,
        "ic_summary": ic_stats,
        "quantile_returns": q_rets,
        "spread_stats": sp_stats,
        "autocorrelation": ac_s,
        "mean_autocorrelation": float(ac_s.dropna().mean()) if ac_s.notna().any() else float("nan"),
        "quantile_turnover": to_df,
    }
