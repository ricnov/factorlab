import inspect
from functools import partial
from importlib import resources
from itertools import product
from typing import Any, Callable, Dict, Iterable, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from PIL import Image

from factorlab.analytics.performance import Performance
from factorlab.core.base_transform import BaseTransform
from factorlab.signals.signal import Signal


def _extract_scalar_metric(val: Any) -> float:
    """Safely extract a scalar float from a DataFrame, Series, ndarray, or scalar metric."""
    if isinstance(val, pd.DataFrame):
        return float(val.iloc[0, 0]) if val.size > 0 else np.nan
    if isinstance(val, pd.Series):
        return float(val.iloc[0]) if len(val) > 0 else np.nan
    if isinstance(val, np.ndarray):
        return float(val.ravel()[0]) if val.size > 0 else np.nan
    return float(val)


def feat_partial(feature: Callable,
                 df: pd.DataFrame,
                 **kwargs: Any,
                 ) -> Any:
    """
    Creates an initialized factor/feature object or V2 deferred runner for `df`.
    """
    if inspect.isclass(feature) and issubclass(feature, BaseTransform):
        # V2 BaseTransform / Factor takes hyper-parameters in __init__, not `df`
        return (feature, df, dict(kwargs))
    return partial(feature, df, **kwargs)()


def algo_partial(feat_part: Any,
                 algo: str,
                 **kwargs: Any
                 ) -> Union[pd.Series, pd.DataFrame]:
    """
    Calls the method/algorithm for the specified factor (supporting both V1 and V2 Factor/BaseTransform).
    """
    if isinstance(feat_part, tuple) and len(feat_part) == 3 and inspect.isclass(feat_part[0]) and issubclass(feat_part[0], BaseTransform):
        cls, df, init_kw = feat_part
        merged = {**init_kw, **kwargs}
        sig = inspect.signature(cls.__init__).parameters
        if algo and algo not in {'compute', 'fit_transform', 'transform'} and 'method' in sig and 'method' not in merged:
            merged['method'] = algo
        inst = cls(**merged)
        out = inst.compute(df) if hasattr(inst, 'compute') else inst.fit_transform(df)
        new_cols = [c for c in out.columns if c not in df.columns]
        if new_cols:
            return out[new_cols[0]] if len(new_cols) == 1 else out[new_cols]
        if hasattr(inst, 'output_col') and inst.output_col in out.columns:
            return out[inst.output_col]
        return out.iloc[:, -1]

    return getattr(feat_part, algo)(**kwargs)


def feat(df: pd.DataFrame,
         feature: Callable,
         algo: str,
         feat_args: Dict,
         algo_args: Dict
         ) -> Union[pd.Series, pd.DataFrame]:
    """
    Constructs an alpha/risk factor (feature) from the specified parameters.
    """
    feat_part = feat_partial(feature, df, **feat_args)
    return algo_partial(feat_part, algo, **algo_args)


def factor_partial(*args: Union[pd.Series, pd.DataFrame],
                   **kwargs: Any
                   ) -> Signal:
    """
    Creates a Signal strategy instance from factor scores and asset returns.
    """
    if len(args) >= 2:
        factors, ret = args[0], args[1]
        if isinstance(factors, pd.Series):
            factors = factors.to_frame(name=factors.name or 'factor')
        return Signal(factors, returns=ret, **kwargs)
    return Signal(*args, **kwargs)


def ret_partial(factor_part: Signal,
                **kwargs: Any
                ) -> Union[pd.Series, pd.DataFrame]:
    """
    Calls `compute_signal_returns` (or callable `returns`) for the specified factor strategy (`Signal`).
    """
    ret_attr = getattr(factor_part, 'returns', None)
    if callable(ret_attr):
        return ret_attr(**kwargs)
    return factor_part.compute_signal_returns(**kwargs)


def factor_ret(factors: Union[pd.Series, pd.DataFrame],
               ret: Union[pd.Series, pd.DataFrame],
               factor_args: Dict,
               ret_args: Dict
               ) -> Union[pd.Series, pd.DataFrame]:
    """
    Computes factor returns with factor and return arguments.
    """
    factor_part = factor_partial(factors, ret, **factor_args)
    return ret_partial(factor_part, **ret_args)


def grid_parameters(parameters: dict[str, Iterable[Any]]) -> Iterable[dict[str, Any]]:
    """
    Yields all parameter combinations/pairs.
    """
    if not parameters:
        yield {}
        return
    for params in product(*parameters.values()):
        yield dict(zip(parameters.keys(), params))


def compute_metric(
        factor: Union[pd.Series, pd.DataFrame],
        ret: Union[pd.Series, pd.DataFrame],
        factor_args: Dict,
        ret_args: Dict,
        metric: str
):
    """
    Compute performance metric to be used in grid search.
    """
    factor_part = factor_partial(factor, ret, **factor_args)
    strat_ret = ret_partial(factor_part, **ret_args)
    if isinstance(strat_ret.index, pd.MultiIndex):
        sigs = getattr(factor_part, "signals", None)
        if isinstance(sigs, pd.DataFrame) and isinstance(sigs.index, pd.MultiIndex):
            gross = sigs.reindex(strat_ret.index).abs().groupby(level=0).sum().replace(0.0, np.nan)
            strat_ret = strat_ret.groupby(level=0).sum(min_count=1).div(gross)
        else:
            strat_ret = strat_ret.groupby(level=0).mean()
    perf = Performance(strat_ret)
    return getattr(perf, metric)()


def factor_param_grid_search(
        df: Union[pd.Series, pd.DataFrame],
        ret: Union[pd.Series, pd.DataFrame],
        feature: Callable,
        algo: str,
        feat_args: Dict,
        algo_args: Dict,
        factor_args: Dict,
        ret_args: Dict,
        metric: str = 'sharpe_ratio',
        n_jobs: int = 1,
):
    """
    Factor parameter grid search. Computes metric across all pairs/combinations
    of parameter values for factor (feature) and method/algorithms.
    """
    combos = [
        (feat_param, algo_param)
        for feat_param in grid_parameters(feat_args)
        for algo_param in grid_parameters(algo_args)
    ]
    raw_metrics = Parallel(n_jobs=n_jobs)(
        delayed(compute_metric)(
            feat(df, feature, algo, feat_param, algo_param),
            ret,
            factor_args,
            ret_args,
            metric,
        )
        for feat_param, algo_param in combos
    )

    scores = [_extract_scalar_metric(m) for m in raw_metrics]
    params = [(fp | ap) for fp, ap in combos]
    out_df = pd.DataFrame(params)
    out_df.insert(0, metric, scores)
    return out_df.sort_values(by=metric, ascending=False).reset_index(drop=True)


def strategy_param_grid_search(
        factor: Union[pd.Series, pd.DataFrame],
        ret: Union[pd.Series, pd.DataFrame],
        factor_args: Dict,
        ret_args: Dict,
        metric: str = 'sharpe_ratio',
        n_jobs: int = 1,
):
    """
    Factor strategy parameter grid search. Computes metric across all pairs/combinations
    of parameter values for strategy and returns method.
    """
    if isinstance(factor, pd.DataFrame):
        if factor.shape[1] != 1:
            raise TypeError("Factor must be a Series or single-column DataFrame for parameter grid search.")
        factor_s = factor.iloc[:, 0]
    elif isinstance(factor, pd.Series):
        factor_s = factor
    else:
        raise TypeError("Factor must be a Series or single-column DataFrame for parameter grid search.")

    combos = [
        (factor_param, ret_param)
        for factor_param in grid_parameters(factor_args)
        for ret_param in grid_parameters(ret_args)
    ]
    raw_metrics = Parallel(n_jobs=n_jobs)(
        delayed(compute_metric)(factor_s, ret, factor_param, ret_param, metric)
        for factor_param, ret_param in combos
    )
    scores = [_extract_scalar_metric(m) for m in raw_metrics]
    params = [(fp | rp) for fp, rp in combos]
    out_df = pd.DataFrame(params)
    out_df.insert(0, metric, scores)
    return out_df.sort_values(by=metric, ascending=False).reset_index(drop=True)


def param_heatmap(
        param_df: pd.DataFrame,
        metric: str,
        fixed_params: Dict,
        plot_params: Union[Sequence[str], Dict[str, Any]]
):
    """
    Creates a parameter heatmap for the performance metric across all combinations/pairs of parameter values
    computed in the parameter grid search.
    """
    work_df = param_df.copy()
    if work_df.shape[1] > 3 and fixed_params:
        for param, val in fixed_params.items():
            if pd.isna(val):
                work_df = work_df[work_df[param].isna()]
            else:
                work_df = work_df[work_df[param] == val]

    axis_params = list(plot_params.keys()) if isinstance(plot_params, dict) else list(plot_params)
    if len(axis_params) != 2:
        raise ValueError(f"plot_params must specify exactly 2 parameters (index, columns), got {axis_params}.")

    cols_keep = [axis_params[0], axis_params[1], metric]
    work_df = work_df[cols_keep].drop_duplicates(subset=axis_params)
    param_matrix = work_df.pivot(index=axis_params[0], columns=axis_params[1], values=metric)

    style_name = 'seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default'
    plt.style.use(style_name)
    plt.rcParams['font.family'] = 'serif'
    fig_w = max(5, param_matrix.shape[1] * 3)
    fig_h = max(4, param_matrix.shape[0] * 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        param_matrix,
        cmap="vlag_r",
        center=0,
        cbar=False,
        annot=True,
        square=True,
        ax=ax,
    )

    try:
        logo_ref = resources.files("factorlab").joinpath("systamental_logo.png")
        if logo_ref.is_file():
            with resources.as_file(logo_ref) as img_path:
                img = Image.open(img_path)
                fig.figimage(img, origin='upper')
    except Exception:
        pass

    ax.set_title('Parameter Heatmap', loc='left', weight='bold', pad=20, fontsize=14)
    ax.text(x=0, y=-0.05, s=f"{metric.title()}", ha='left', fontsize=12, alpha=0.8, transform=ax.transAxes)
    return fig, ax
