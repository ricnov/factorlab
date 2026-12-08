import pandas as pd
import numpy as np
from typing import Optional, Union

from factorlab.features.transforms.normalization import Normalization, PowerTransform
from factorlab.features.transforms.discretization import Quantize
from factorlab.features.transforms.ranking import Rank
from factorlab.signals.continuous import ScoreSignal, QuantileSignal, RankSignal


def _apply_colwise(df: pd.DataFrame, fn) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        res = fn(df[[col]], col)
        out[col] = res
    return out


class Signal:
    """
    Signal construction class.
    """
    def __init__(self,
                 factors: pd.DataFrame,
                 returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
                 strategy: str = 'time_series',
                 direction: str = 'long_short',
                 signal: str = 'continuous',
                 signal_thresh: float = 0.6,
                 bins: int = 5,
                 n_factors: Optional[int] = None,
                 normalize: bool = True,
                 transform: bool = False,
                 quantize: bool = False,
                 rank: bool = False,
                 combine: bool = False,
                 window_type: str = 'expanding',
                 window_size: int = 360,
                 ):
        self.factors = factors
        self.returns = returns
        self.strategy = strategy
        self.direction = direction
        self.signal = signal
        self.signal_thresh = signal_thresh
        self.bins = bins
        self.n_factors = n_factors
        self.normalize = normalize
        self.transform = transform
        self.quantize = quantize
        self.rank = rank
        self.combine = combine
        self.window_type = window_type
        self.window_size = window_size
        self.preprocess_data()
        self.signals = None
        self.signal_rets = None
        self.signal_disp = None
        self.signal_corr = None

    def check_params(self):
        if self.strategy not in ['time_series', 'cross_sectional', 'dual']:
            raise ValueError("Strategy type must be either time series, cross-sectional or dual.")
        if self.direction not in ['long_short', 'long', 'short']:
            raise ValueError("Direction must be either long_short, long_only or short_only.")
        if self.signal not in ['continuous', 'discrete']:
            raise ValueError("Signal type must be either continuous or discrete.")
        if self.signal_thresh > 1 or self.signal_thresh < 0:
            raise ValueError("Signal threshold must be between 0 and 1.")
        if self.bins < 2:
            raise ValueError("Number of bins must be larger than 1.")
        if self.window_type not in ['fixed', 'expanding', 'rolling']:
            raise ValueError("Window type must be either fixed, expanding or rolling.")
        if self.window_size < 2:
            raise ValueError("Window size must be larger than 1.")

    def preprocess_data(self) -> None:
        self.check_params()

        if isinstance(self.factors, pd.Series):
            self.factors = self.factors.to_frame().astype('float64')
        elif isinstance(self.factors, pd.DataFrame):
            self.factors = self.factors.astype('float64')

        if isinstance(self.returns, pd.Series):
            self.returns = self.returns.to_frame().astype('float64')
        elif isinstance(self.returns, pd.DataFrame):
            self.returns = self.returns.astype('float64')

    @staticmethod
    def _map_norm_method(method: str) -> str:
        alias = {
            'z-score': 'zscore',
            'zscore': 'zscore',
            'iqr': 'robust_zscore',
            'robust_zscore': 'robust_zscore',
            'mod_z': 'mod_zscore',
            'mod_zscore': 'mod_zscore',
            'min-max': 'min_max',
            'min_max': 'min_max',
            'percentile': 'percentile',
        }
        if method not in alias:
            raise ValueError(f"Unsupported normalization method: {method}")
        return alias[method]

    def _run_norm(self, df: pd.DataFrame, method: str, axis: str, centering: bool, winsorize: Optional[int]) -> pd.DataFrame:
        v2_method = self._map_norm_method(method)

        def _col_fn(sub: pd.DataFrame, col: str) -> pd.Series:
            kw = dict(input_col=col, output_col='_out', axis=axis, window_type=self.window_type, window_size=self.window_size)
            if v2_method != 'percentile':
                kw['centering'] = centering
            if winsorize is not None and v2_method in ('zscore', 'robust_zscore', 'mod_zscore'):
                kw['winsorize'] = winsorize
            return Normalization(method=v2_method, **kw).compute(sub)['_out']

        return _apply_colwise(df, _col_fn)

    def normalize_factors(self,
                          method: str = 'z-score',
                          centering: bool = False,
                          ts_norm: bool = False,
                          winsorize: Optional[int] = None
                          ) -> pd.DataFrame:
        if self.normalize:
            if self.strategy == 'time_series':
                self.factors = self._run_norm(self.factors, method, 'ts', centering, winsorize)
            elif self.strategy == 'cross_sectional':
                if ts_norm:
                    factor_norm_ts = self._run_norm(self.factors, method, 'ts', centering, winsorize)
                    self.factors = self._run_norm(factor_norm_ts, method, 'cs', centering, winsorize)
                else:
                    self.factors = self._run_norm(self.factors, method, 'cs', centering, winsorize)

        return self.factors

    def transform_factors(self, method: str = 'yeo-johnson') -> pd.DataFrame:
        if self.transform:
            axis = 'ts' if self.strategy == 'time_series' else 'cs'
            self.factors = _apply_colwise(
                self.factors,
                lambda sub, col: PowerTransform(
                    input_col=col, output_col='_out', method=method, axis=axis,
                    window_type=self.window_type, window_size=self.window_size
                ).compute(sub)['_out'],
            )
            return self.factors

    def quantize_factors(self) -> pd.DataFrame:
        if self.quantize:
            axis = 'ts' if self.strategy == 'time_series' else 'cs'
            self.factors = _apply_colwise(
                self.factors,
                lambda sub, col: Quantize(
                    input_col=col, output_col='_out', bins=self.bins, axis=axis,
                    window_type=self.window_type, window_size=self.window_size
                ).compute(sub)['_out'],
            )
            return self.factors

    def rank_factors(self) -> pd.DataFrame:
        if self.rank:
            if self.strategy == 'time_series':
                self.factors = _apply_colwise(
                    self.factors,
                    lambda sub, col: Rank(
                        input_col=col, output_col='_out', axis='ts', percentile=True,
                        window_type=self.window_type, window_size=self.window_size
                    ).compute(sub)['_out'],
                )
            else:
                if self.n_factors is not None and isinstance(self.factors.index, pd.MultiIndex):
                    counts = self.factors.groupby(level=0).transform('count')
                    self.factors = self.factors.where(counts >= self.n_factors * 2).dropna(how='all')
                self.factors = _apply_colwise(
                    self.factors,
                    lambda sub, col: Rank(input_col=col, output_col='_out', axis='cs').compute(sub)['_out'],
                )

        return self.factors

    def combine_factors(self, method: str = 'mean') -> pd.DataFrame:
        if self.combine:
            if method == 'mean':
                self.factors = self.factors.mean(axis=1)
            elif method == 'median':
                self.factors = self.factors.median(axis=1)
            elif method == 'min':
                self.factors = self.factors.min(axis=1)
            elif method == 'max':
                self.factors = self.factors.max(axis=1)
            elif method == 'sum':
                self.factors = self.factors.sum(axis=1, min_count=1)
            elif method == 'prod':
                self.factors = self.factors.prod(axis=1, min_count=1)
            elif method == 'value-weighted':
                abs_sum = self.factors.abs().sum(axis=1).replace(0.0, np.nan)
                weights = self.factors.abs().div(abs_sum, axis=0)
                self.factors = (self.factors * weights).sum(axis=1, min_count=1)
            else:
                raise ValueError(f"Combine method {method} is not available.")

            self.factors = self.factors.to_frame('combined_factor')
            return self.factors

    def factors_to_signals(self, transformation: str = 'norm') -> pd.DataFrame:
        if transformation in ['norm', 'logistic', 'adj_norm', 'min-max', 'min_max', 'percentile', 'tanh']:
            self.signals = _apply_colwise(
                self.factors,
                lambda sub, col: ScoreSignal(input_col=col, output_col='_out', mapping=transformation).compute(sub)['_out'],
            )
        elif transformation == 'sign':
            self.signals = np.sign(self.factors)
        else:
            self.signals = self.factors.copy()

        return self.signals

    def quantiles_to_signals(self) -> pd.DataFrame:
        axis = 'ts' if self.strategy == 'time_series' else 'cs'
        self.signals = _apply_colwise(
            self.factors,
            lambda sub, col: QuantileSignal(
                input_col=col, output_col='_out', axis=axis, bins=self.bins,
                window_type=self.window_type, window_size=self.window_size,
            ).compute(sub)['_out'],
        )
        return self.signals

    def ranks_to_signals(self) -> pd.DataFrame:
        axis = 'ts' if self.strategy == 'time_series' else 'cs'
        self.signals = _apply_colwise(
            self.factors,
            lambda sub, col: RankSignal(
                input_col=col, output_col='_out', axis=axis,
                window_type=self.window_type, window_size=self.window_size,
            ).compute(sub)['_out'],
        )
        return self.signals

    def discretize_signals(self) -> pd.DataFrame:
        if self.n_factors is not None and self.strategy == 'cross_sectional':
            if not isinstance(self.factors.index, pd.MultiIndex):
                raise ValueError("Cross-sectional discretize_signals with n_factors requires a MultiIndex DataFrame.")
            out = pd.DataFrame(data=0.0, index=self.factors.index, columns=self.factors.columns)
            for col in self.factors.columns:
                s = self.factors[col]
                cs_count = s.groupby(level=0).transform('count')
                s_valid = s.where(cs_count >= 2 * int(self.n_factors))
                r_desc = s_valid.groupby(level=0).rank(ascending=False, method='max')
                r_asc = s_valid.groupby(level=0).rank(ascending=True, method='max')
                has_spread = s_valid.groupby(level=0).transform('max') > s_valid.groupby(level=0).transform('min')
                is_long = has_spread & (r_desc <= int(self.n_factors))
                is_short = has_spread & (r_asc <= int(self.n_factors))
                c_sig = pd.Series(0.0, index=s.index, dtype='float64')
                c_sig.loc[is_long & ~is_short] = 1.0
                c_sig.loc[is_short & ~is_long] = -1.0
                c_sig.loc[s_valid.isna()] = np.nan
                out[col] = c_sig
            self.signals = out
        else:
            self.signals = self.signals.apply(
                lambda x: np.where(x.isna(), np.nan, np.where(np.abs(x) >= self.signal_thresh, np.sign(x), 0.0))
            )

        return self.signals

    def filter_direction(self):
        """
        Filters signals based on strategy direction.
        """
        if self.direction == 'long':
            self.signals = self.signals.clip(lower=0)
        elif self.direction == 'short':
            self.signals = self.signals.clip(upper=0)

        return self.signals

    def _shift_signals_causally(self, lags: Optional[int]) -> None:
        if lags is not None:
            if int(lags) < 0:
                raise ValueError("lags must be >= 0 (negative lags introduce future lookahead).")
            if int(lags) > 0:
                s_sorted = self.signals.sort_index()
                if isinstance(s_sorted.index, pd.MultiIndex):
                    shifted = s_sorted.groupby(level=1).shift(int(lags))
                else:
                    shifted = s_sorted.shift(int(lags))
                self.signals = shifted.reindex(self.signals.index)

    def compute_signals(self,
                        signal_type: str = 'signal',
                        transformation: str = 'norm',
                        norm_method: str = 'z-score',
                        norm_transformation: str = 'yeo-johnson',
                        centering: bool = False,
                        ts_norm: bool = False,
                        winsorize: int = 3,
                        leverage: Optional[int] = None,
                        lags: Optional[int] = None
                        ) -> pd.DataFrame:
        if self.signals is None:
            self.normalize_factors(method=norm_method, centering=centering, ts_norm=ts_norm, winsorize=winsorize)
            self.transform_factors(method=norm_transformation)
            self.quantize_factors()
            self.rank_factors()
            self.combine_factors()

            if signal_type is None:
                self.signals = self.factors.copy()
            elif signal_type == 'signal':
                if self.normalize is False:
                    raise ValueError("Normalization must be enabled to compute signals. Set normalize=True.")
                self.factors_to_signals(transformation=transformation)
            elif signal_type == 'signal_quantiles':
                if self.quantize is False:
                    raise ValueError("Quantization must be enabled to compute quantized signals. Set quantize=True.")
                self.quantiles_to_signals()
            elif signal_type == 'signal_ranks':
                if self.rank is False:
                    raise ValueError("Ranking must be enabled to compute ranked signals. Set rank=True.")
                self.ranks_to_signals()
            else:
                raise ValueError(f"Unsupported signal_type: {signal_type}")

            if self.signal == 'discrete':
                self.discretize_signals()

            if self.direction in ['long', 'short']:
                self.filter_direction()

            if leverage is not None:
                self.signals *= leverage

            self._shift_signals_causally(lags)

        return self.signals

    def compute_dual_signals(self,
                             summary_stat: str = 'mean',
                             signal_type: str = 'signal',
                             transformation: str = 'norm',
                             norm_method: str = 'z-score',
                             norm_transformation: str = 'yeo-johnson',
                             centering: bool = False,
                             ts_norm: bool = False,
                             winsorize: int = 3,
                             leverage: Optional[int] = None,
                             lags: Optional[int] = None
                             ):
        if self.strategy != 'dual':
            raise ValueError("Dual strategy must be selected to compute dual signals.")

        raw_factors = self.factors.copy()
        orig_signal = self.signal
        orig_direction = self.direction

        try:
            self.signal = 'continuous'
            self.direction = 'long_short'

            self.strategy = 'time_series'
            self.factors = raw_factors.copy()
            self.signals = None
            ts_factors = self.compute_signals(signal_type=None, transformation=transformation, norm_method=norm_method,
                                              norm_transformation=norm_transformation, centering=centering,
                                              ts_norm=ts_norm, winsorize=winsorize, leverage=None, lags=None).copy()

            self.strategy = 'cross_sectional'
            self.factors = raw_factors.copy()
            self.signals = None
            cs_factors = self.compute_signals(signal_type=None, transformation=transformation, norm_method=norm_method,
                                              norm_transformation=norm_transformation, centering=centering,
                                              ts_norm=ts_norm, winsorize=winsorize, leverage=None, lags=None).copy()
        finally:
            self.signal = orig_signal
            self.direction = orig_direction
            self.strategy = 'dual'

        factors = pd.concat([ts_factors, cs_factors], axis=1, join='inner', sort=False)
        dual_cols = [
            getattr(factors[factor], summary_stat)(axis=1, skipna=False).to_frame(factor)
            for factor in ts_factors.columns
        ]
        self.factors = pd.concat(dual_cols, axis=1, sort=False) if dual_cols else pd.DataFrame(index=factors.index)
        self.signals = None

        orig_flags = (self.transform, self.quantize, self.rank, self.combine)
        try:
            self.transform = False
            self.combine = False
            if signal_type is None:
                self.signals = self.factors.copy()
            elif signal_type == 'signal':
                if self.normalize is False:
                    raise ValueError("Normalization must be enabled to compute signals. Set normalize=True.")
                self.factors_to_signals(transformation=transformation)
            elif signal_type == 'signal_quantiles':
                if self.quantize is False:
                    raise ValueError("Quantization must be enabled to compute quantized signals. Set quantize=True.")
                self.quantiles_to_signals()
            elif signal_type == 'signal_ranks':
                if self.rank is False:
                    raise ValueError("Ranking must be enabled to compute ranked signals. Set rank=True.")
                self.ranks_to_signals()

            if self.signal == 'discrete':
                self.discretize_signals()
            if self.direction in ['long', 'short']:
                self.filter_direction()
            if leverage is not None:
                self.signals *= leverage
            self._shift_signals_causally(lags)
        finally:
            self.transform, self.quantize, self.rank, self.combine = orig_flags

        return self.signals

    def rebalance_signals(self, rebal_freq: Optional[Union[str, int]] = None) -> pd.DataFrame:
        """
        Rebalance signals based on rebalancing frequency.
        """
        freq_dict = {'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3, 'friday': 4, 'saturday': 5,
                     'sunday': 6, '15th': 15, 'month_end': 'is_month_end', 'month_start': 'is_month_start'}

        if rebal_freq is not None:
            if isinstance(self.signals.index, pd.MultiIndex):
                signals = self.signals.sort_index().unstack().copy()
            else:
                signals = self.signals.sort_index().copy()

            if rebal_freq in list(freq_dict.keys())[:7]:
                dow = getattr(signals.index, 'day_of_week', None)
                if dow is None:
                    dow = signals.index.dayofweek
                rebal_df = signals[dow == freq_dict[rebal_freq]]
            elif rebal_freq == '15th':
                rebal_df = signals[signals.index.day == 15]
            elif isinstance(rebal_freq, int):
                if rebal_freq < 1:
                    raise ValueError("Integer rebal_freq must be >= 1.")
                rebal_df = signals.iloc[::rebal_freq, :]
            elif rebal_freq in freq_dict:
                rebal_df = signals[getattr(signals.index, freq_dict[rebal_freq])]
            else:
                raise ValueError(f"Unsupported rebal_freq: {rebal_freq}")

            signals = rebal_df.reindex(signals.index).ffill().dropna(how='all')

            if isinstance(self.signals.index, pd.MultiIndex):
                signals = signals.stack(future_stack=True)
                self.signals = signals.reindex(index=self.signals.index)
            else:
                self.signals = signals

        return self.signals

    def compute_tcosts(self, t_cost: Optional[float] = None) -> pd.DataFrame:
        """
        Computes transaction costs from changes in weights, including initial position entry cost.
        """
        if t_cost is None:
            return pd.DataFrame(data=0.0, index=self.signals.index, columns=self.signals.columns)

        sig_sorted = self.signals.sort_index()
        if isinstance(sig_sorted.index, pd.MultiIndex):
            prev_sig = sig_sorted.groupby(level=1).shift(1).fillna(0.0)
        else:
            prev_sig = sig_sorted.shift(1).fillna(0.0)

        t_costs = ((sig_sorted - prev_sig).abs() * float(t_cost)).where(sig_sorted.notna(), np.nan)
        return t_costs.reindex(self.signals.index)

    def compute_gross_returns(self) -> pd.DataFrame:
        """
        Compute gross returns, supporting both 1-column return series and wide multi-asset return DataFrames.
        """
        if self.returns is None:
            raise ValueError("Returns must be provided to compute gross returns.")

        if self.returns.shape[1] == 1:
            ret_s = self.returns.iloc[:, 0].reindex(self.signals.index)
            self.signal_rets = self.signals.mul(ret_s, axis=0).dropna(how='all')
        elif set(self.signals.columns).issubset(set(self.returns.columns)):
            ret_aligned = self.returns.reindex(index=self.signals.index, columns=self.signals.columns)
            self.signal_rets = (self.signals * ret_aligned).dropna(how='all')
        elif self.returns.shape[1] == self.signals.shape[1]:
            ret_aligned = pd.DataFrame(
                self.returns.reindex(self.signals.index).to_numpy(dtype=float),
                index=self.signals.index,
                columns=self.signals.columns,
            )
            self.signal_rets = (self.signals * ret_aligned).dropna(how='all')
        else:
            raise ValueError(
                f"Cannot align signals columns ({list(self.signals.columns)}) with returns columns ({list(self.returns.columns)})."
            )

        return self.signal_rets

    def compute_net_returns(self, t_costs: pd.DataFrame) -> pd.DataFrame:
        """
        Compute net returns.
        """
        aligned_tc = t_costs.reindex(index=self.signal_rets.index, columns=self.signal_rets.columns).fillna(0.0)
        self.signal_rets = (self.signal_rets - aligned_tc).dropna(how='all')
        return self.signal_rets

    def compute_signal_returns(self,
                               summary_stat: str = 'mean',
                               signal_type: str = 'signal',
                               transformation: str = 'norm',
                               norm_method: str = 'z-score',
                               norm_transformation: str = 'yeo-johnson',
                               centering: bool = False,
                               ts_norm: bool = False,
                               winsorize: int = 3,
                               leverage: Optional[int] = None,
                               lags: int = 1,
                               rebal_freq: Optional[Union[str, int]] = None,
                               t_cost: Optional[float] = None,
                               ) -> pd.DataFrame:
        if self.returns is None:
            raise ValueError("Returns must be provided to compute signal returns.")

        # Compute decision-time signals first, sample on rebalance schedule, then shift by execution lags
        if self.signals is None:
            if self.strategy == 'dual':
                self.compute_dual_signals(summary_stat=summary_stat, signal_type=signal_type,
                                          transformation=transformation, norm_method=norm_method,
                                          norm_transformation=norm_transformation, centering=centering,
                                          ts_norm=ts_norm, winsorize=winsorize, leverage=leverage, lags=None)
            else:
                self.compute_signals(signal_type=signal_type, transformation=transformation, norm_method=norm_method,
                                     norm_transformation=norm_transformation, centering=centering, ts_norm=ts_norm,
                                     winsorize=winsorize, leverage=leverage, lags=None)
            self.rebalance_signals(rebal_freq=rebal_freq)
            self._shift_signals_causally(lags)
        else:
            self.rebalance_signals(rebal_freq=rebal_freq)

        t_costs = self.compute_tcosts(t_cost=t_cost)
        self.compute_gross_returns()
        self.compute_net_returns(t_costs=t_costs)

        return self.signal_rets

    def signal_dispersion(self, method: str = 'sign'):
        """
        Computes dispersion in the signal cross-section.
        """
        if method == 'sign':
            if isinstance(self.signals.index, pd.MultiIndex):
                pos = np.sign(self.signals[self.signals > 0]).groupby(level=0).sum()
                neg = np.sign(self.signals[self.signals < 0]).groupby(level=0).sum().abs()
            else:
                pos = np.sign(self.signals[self.signals > 0]).sum(axis=1)
                neg = np.sign(self.signals[self.signals < 0]).sum(axis=1).abs()

            denom = (pos + neg).replace(0.0, np.nan)
            self.signal_disp = (pos - neg) / denom

        elif method in {'std', 'stdev'}:
            if isinstance(self.signals.index, pd.MultiIndex):
                self.signal_disp = self.signals.groupby(level=0).std()
            else:
                self.signal_disp = self.signals.std(axis=1)

        elif method == 'skew':
            if isinstance(self.signals.index, pd.MultiIndex):
                self.signal_disp = self.signals.groupby(level=0).skew()
            else:
                self.signal_disp = self.signals.skew(axis=1)

        elif method == 'range':
            if isinstance(self.signals.index, pd.MultiIndex):
                self.signal_disp = self.signals.groupby(level=0).max() - self.signals.groupby(level=0).min()
            else:
                self.signal_disp = self.signals.max(axis=1) - self.signals.min(axis=1)
        else:
            raise ValueError(f"Unsupported dispersion method '{method}'. Must be 'sign', 'std'/'stdev', 'skew', or 'range'.")

        return self.signal_disp

    def signal_correlation(self, method: str = 'spearman'):
        """
        Computes the correlation of signals across factors or across assets (for 1-column MultiIndex panels).
        """
        if isinstance(self.signals.index, pd.MultiIndex) and self.signals.shape[1] == 1:
            self.signal_corr = self.signals.iloc[:, 0].unstack().corr(method=method)
        else:
            self.signal_corr = self.signals.corr(method=method)

        return self.signal_corr
