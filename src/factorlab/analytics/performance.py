from typing import List, Optional, Union

import pandas as pd

from factorlab.analytics.metrics import Metrics, _safe_stack
from factorlab.portfolio.construction.factor_mimicking import PortfolioAnalysis


class Performance:
    """
    Performance metrics and multi-factor attribution for asset or strategy returns.
    """

    available_metrics = [
        'Cumulative returns', 'Annual return', 'Winning percentage', 'Annual volatility', 'Skewness', 'Kurtosis',
        'Max drawdown', 'VaR', 'Tail ratio', 'Expected shortfall', 'Conditional drawdown risk', 'Sharpe ratio',
        'Sortino ratio', 'Calmar ratio', 'Omega ratio', 'Profit factor', 'Stability', 'Annual alpha', 'Beta'
    ]

    _METRICS_DICT = {
        'Cumulative returns': 'cumulative_returns',
        'Annual return': 'annualized_return',
        'Winning percentage': 'winning_percentage',
        'Drawdown': 'drawdown',
        'Max drawdown': 'max_drawdown',
        'Conditional drawdown risk': 'conditional_drawdown_risk',
        'Annual volatility': 'annualized_vol',
        'Skewness': 'skewness',
        'Kurtosis': 'kurtosis',
        'VaR': 'value_at_risk',
        'Expected shortfall': 'expected_shortfall',
        'Tail ratio': 'tail_ratio',
        'Sharpe ratio': 'sharpe_ratio',
        'Sortino ratio': 'sortino_ratio',
        'Calmar ratio': 'calmar_ratio',
        'Omega ratio': 'omega_ratio',
        'Profit factor': 'profit_factor',
        'Stability': 'stability',
        'Annual alpha': 'alpha',
        'Beta': 'beta',
    }

    def __init__(self,
                 returns: Union[pd.Series, pd.DataFrame],
                 risk_free_rate: Optional[Union[pd.DataFrame, pd.Series, float]] = None,
                 as_excess_returns: bool = False,
                 factor_returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
                 ret_type: str = 'log',
                 window_type: str = 'fixed',
                 window_size: Optional[int] = None,
                 ann_factor: Optional[int] = None
                 ):
        if isinstance(returns, pd.Series):
            self.returns = returns.to_frame(name=returns.name if returns.name is not None else 'strategy')
        elif isinstance(returns, pd.DataFrame):
            self.returns = returns.copy()
        else:
            raise TypeError("returns must be a pandas Series or DataFrame.")

        self.risk_free_rate = risk_free_rate
        self.as_excess_returns = as_excess_returns
        self.factor_returns = factor_returns
        self.ret_type = ret_type
        self.window_type = window_type
        self.window_size = window_size
        self.ann_factor = ann_factor

    def get_metrics(self) -> Metrics:
        """Returns a configured `Metrics` instance."""
        return Metrics(
            self.returns,
            risk_free_rate=self.risk_free_rate,
            as_excess_returns=self.as_excess_returns,
            factor_returns=self.factor_returns,
            ret_type=self.ret_type,
            window_type=self.window_type,
            window_size=self.window_size,
            ann_factor=self.ann_factor,
        )

    def cumulative_ret(self) -> Union[pd.Series, pd.DataFrame]:
        """Convenience alias returning final cumulative return (or rolling/expanding cumulative returns)."""
        cum = self.get_metrics().cumulative_returns()
        return cum.iloc[-1] if self.window_type == 'fixed' else cum

    def __getattr__(self, name: str):
        # Delegate direct metric method calls (e.g. Performance(ret).sharpe_ratio()) to Metrics
        if name in Metrics.available_methods():
            return getattr(self.get_metrics(), name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def _resolve_metric_names(self, metrics: Union[str, List[str]]) -> List[str]:
        if metrics == 'key_metrics':
            return ['Annual return', 'Annual volatility', 'Max drawdown', 'Sharpe ratio', 'Calmar ratio']
        if metrics == 'all':
            return list(self.available_metrics)
        if metrics == 'alpha_beta':
            return ['Annual alpha', 'Beta']
        if metrics == 'returns':
            return ['Cumulative returns', 'Annual return', 'Winning percentage']
        if metrics == 'risks':
            return [
                'Annual volatility', 'Skewness', 'Kurtosis', 'Max drawdown', 'VaR', 'Tail ratio',
                'Expected shortfall', 'Conditional drawdown risk'
            ]
        if metrics == 'ratios':
            return ['Sharpe ratio', 'Sortino ratio', 'Calmar ratio', 'Omega ratio', 'Stability', 'Profit factor']
        if isinstance(metrics, str):
            return [metrics]
        return list(metrics)

    def get_table(self, metrics: Union[str, List[str]] = 'key_metrics', rank_on: str = None) -> pd.DataFrame:
        """
        Computes performance metrics table across `fixed`, `rolling`, or `expanding` windows.
        """
        m_obj = self.get_metrics()
        selected = self._resolve_metric_names(metrics)

        if self.window_type == 'fixed':
            metrics_df = pd.DataFrame(index=m_obj.returns.columns)
            for metric in selected:
                if metric == 'Cumulative returns':
                    metrics_df[metric] = m_obj.cumulative_returns().iloc[-1]
                elif metric == 'Annual alpha':
                    a_res = m_obj.alpha()
                    metrics_df[metric] = a_res['alpha']
                    metrics_df['Alpha p-val'] = a_res['p_val']
                elif metric == 'Beta':
                    b_res = m_obj.beta()
                    metrics_df[metric] = b_res['beta']
                    metrics_df['Beta p-val'] = b_res['p_val']
                else:
                    val = getattr(m_obj, self._METRICS_DICT[metric])()
                    metrics_df[metric] = val.iloc[:, 0] if isinstance(val, pd.DataFrame) else val

            if rank_on is not None:
                metrics_df = metrics_df.sort_values(by=rank_on, ascending=False)
            return metrics_df.astype(float).round(decimals=4)

        # Rolling or expanding window -> stack (date, ticker) panel (or single date index if 1 column)
        single_col = m_obj.returns.shape[1] == 1
        cols_dict = {}
        for metric in selected:
            if metric == 'Annual alpha':
                a_res = m_obj.alpha()
                if single_col:
                    cols_dict[metric] = a_res['alpha'].droplevel(1)
                    cols_dict['Alpha p-val'] = a_res['p_val'].droplevel(1)
                else:
                    cols_dict[metric] = a_res['alpha']
                    cols_dict['Alpha p-val'] = a_res['p_val']
            elif metric == 'Beta':
                b_res = m_obj.beta()
                if single_col:
                    cols_dict[metric] = b_res['beta'].droplevel(1)
                    cols_dict['Beta p-val'] = b_res['p_val'].droplevel(1)
                else:
                    cols_dict[metric] = b_res['beta']
                    cols_dict['Beta p-val'] = b_res['p_val']
            else:
                val = getattr(m_obj, self._METRICS_DICT[metric])()
                if isinstance(val, pd.DataFrame):
                    if single_col:
                        cols_dict[metric] = val.iloc[:, 0]
                    else:
                        val_c = val.copy()
                        val_c.columns.name = 'ticker'
                        cols_dict[metric] = _safe_stack(val_c)
                else:
                    cols_dict[metric] = val

        panel_df = pd.DataFrame(cols_dict)
        if rank_on is not None and rank_on in panel_df.columns:
            panel_df = panel_df.sort_values(by=rank_on, ascending=False)
        return panel_df.astype(float).round(decimals=4)

    def _prepare_attribution_inputs(
        self,
        factor_returns: Optional[Union[pd.Series, pd.DataFrame]],
        factors_are_excess: bool = True,
    ):
        fac_raw = factor_returns if factor_returns is not None else self.factor_returns
        if fac_raw is None:
            raise ValueError(
                "factor_returns must be provided either in Performance.__init__ or in the attribution method call."
            )
        m_obj = self.get_metrics()
        ex_ret = m_obj._get_excess_returns()
        fac_df = (
            fac_raw.to_frame(name=fac_raw.name or "factor")
            if isinstance(fac_raw, pd.Series)
            else fac_raw.copy()
        )
        fac_df.index = pd.to_datetime(fac_df.index)
        fac_df = fac_df.sort_index().astype(float)
        if factors_are_excess:
            ex_fac = fac_df
        elif isinstance(m_obj.risk_free_rate, pd.Series):
            rf_fac = Metrics._causal_align_series(m_obj.risk_free_rate, fac_df.index)
            ex_fac = fac_df.sub(rf_fac, axis=0)
        else:
            ex_fac = fac_df - float(m_obj.risk_free_rate)
        return m_obj, ex_ret, ex_fac

    def compute_factor_exposure(
        self,
        factor_returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
        factor_exposures: Optional[pd.DataFrame] = None,
        factors_are_excess: bool = True,
    ) -> pd.DataFrame:
        """
        Computes regression factor exposures (betas and alpha) of strategy returns against `factor_returns`
        (or evaluates alpha/R^2 given pre-supplied `factor_exposures` betas DataFrame).
        """
        import numpy as np

        m_obj, ex_ret, ex_fac = self._prepare_attribution_inputs(factor_returns, factors_are_excess=factors_are_excess)
        if factor_exposures is not None:
            common = ex_ret.index.intersection(ex_fac.index).sort_values()
            r_sub = ex_ret.loc[common]
            f_sub = ex_fac.loc[common]
            b_df = factor_exposures.reindex(index=r_sub.columns, columns=f_sub.columns).astype(float).fillna(0.0)
            out = b_df.copy()
            fitted = pd.DataFrame(f_sub.to_numpy(dtype=float) @ b_df.to_numpy(dtype=float).T, index=common, columns=r_sub.columns)
            resid = r_sub - fitted
            out["alpha"] = resid.mean(axis=0)
            ss_res = (resid.sub(out["alpha"], axis=1) ** 2).sum(axis=0)
            ss_tot = ((r_sub.sub(r_sub.mean(axis=0), axis=1)) ** 2).sum(axis=0)
            out["r_squared"] = np.where(ss_tot > 1e-16, 1.0 - ss_res / ss_tot.replace(0.0, np.nan), 0.0)
            return out

        pa = PortfolioAnalysis(ex_ret, ex_fac, ann_factor=m_obj.ann_factor)
        out = pa._betas.copy()
        out['alpha'] = pa._alphas
        out['r_squared'] = pa._r2
        return out

    def risk_return_attribution(
        self,
        factor_returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
        factor_exposures: Optional[pd.DataFrame] = None,
        factors_are_excess: bool = True,
    ) -> pd.DataFrame:
        """
        Computes combined additive factor return attribution and Euler variance risk attribution.
        """
        import numpy as np

        m_obj, ex_ret, ex_fac = self._prepare_attribution_inputs(factor_returns, factors_are_excess=factors_are_excess)
        pa = PortfolioAnalysis(ex_ret, ex_fac, ann_factor=m_obj.ann_factor)
        if factor_exposures is not None:
            b_override = factor_exposures.reindex(index=pa.returns.columns, columns=pa.factors.columns).astype(float).fillna(0.0)
            pa._betas = b_override
            for col in pa.returns.columns:
                y_s = pa.returns[col]
                mask = y_s.notna()
                if mask.any():
                    b_vec = b_override.loc[col].to_numpy(dtype=float)
                    f_mat = pa.factors.loc[mask].to_numpy(dtype=float)
                    y_v = y_s.loc[mask].to_numpy(dtype=float)
                    alpha_c = float(np.mean(y_v - f_mat @ b_vec))
                    resid_c = y_v - (alpha_c + f_mat @ b_vec)
                    pa._alphas.loc[col] = alpha_c
                    pa._resids.loc[mask, col] = resid_c
                    ss_tot = float(np.sum((y_v - np.mean(y_v)) ** 2))
                    pa._r2.loc[col] = float(1.0 - float(np.sum(resid_c ** 2)) / ss_tot) if ss_tot > 1e-16 else 0.0
        ret_attr = pa.return_attribution(annualized=True).add_prefix('ret_')
        risk_attr = pa.risk_attribution().add_prefix('risk_')
        return pd.concat([ret_attr, risk_attr], axis=1)
