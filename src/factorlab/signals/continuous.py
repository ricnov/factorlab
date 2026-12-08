import pandas as pd
import numpy as np
from typing import Union, Dict
from scipy.stats import norm, logistic

from factorlab.signals.base import BaseSignal
from factorlab.core.utils.utils import grouped


class BuyHoldSignal(BaseSignal):
    """
    Generates a constant buy-and-hold signal of 1.0 for all assets.

    Parameters
    ----------
    output_col : str, default 'signal'
        Name of the output column to store the resulting signals.
    """

    def __init__(self,
                 input_col: str = 'ret',
                 **kwargs):
        super().__init__(input_col=input_col, **kwargs)

        self.name = "BuyHoldSignal"
        self.description = "Generates a constant buy-and-hold signal of 1.0 for all assets."
        self.input_col = input_col

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Generate constant buy-and-hold signals."""
        df = X[self.input_col].copy()

        signals = pd.Series(np.where(df.notna(), 1.0, np.nan), index=df.index)  # 1.0 for all non-NaN entries
        return signals


class RawSignal(BaseSignal):
    """
    Uses raw scores as signals without any transformation.

    Parameters
    ----------
    input_col : str
        Name of the input column containing raw scores.
    output_col : str, default 'signal'
        Name of the output column to store the resulting signals.

    """

    def __init__(self,
                 input_col: str,
                 **kwargs):
        super().__init__(input_col=input_col, **kwargs)

        self.name = "RawSignal"
        self.description = "Uses raw scores as signals without any transformation."
        self.input_col = input_col

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Use raw scores for signals transformation."""
        return X[self.input_col].copy()


class ScoreSignal(BaseSignal):
    """
    Converts scores to bounded signals in the range [-1, 1].

    Parameters
    ----------
    input_col : str, default 'zscore'
        Name of the input column containing standardized scores.
    output_col : str, default 'signal'
        Name of the output column to store the resulting signals.
    mapping : str, {'norm',  'logistic', 'adj_norm', 'tanh', 'percentile', 'min_max'}, default 'norm'
        The mathematical transformation to apply for mapping scores to signals.
            norm: normal cumulative distribution function.
            logistic: logistic cumulative distribution function.
            adj_norm: adjusted normal distribution.
            tanh: hyperbolic tangent.
            percentile: percentile rank.
            min-max: values between 0 and 1.
    """

    def __init__(self,
                 input_col: str = 'zscore',
                 mapping: str = 'norm',
                 aggression: float = 2.0,
                 method: str = None,
                 **kwargs):
        super().__init__(input_col=input_col, **kwargs)

        self.name = "ScoreToSignal"
        self.description = "Maps scores to bounded signals in the range [-1, 1] using mathematical transforms."
        self.input_col = input_col
        self.mapping = method if method is not None else mapping
        self.aggression = aggression

        if aggression <= 0:
            raise ValueError("Aggression parameter must be positive.")

        if self.mapping not in self._transformation_map:
            raise ValueError(f"Unsupported mapping: {self.mapping}")

    # transformation map
    _transformation_map: Dict[str, callable] = {
        # distribution free
        'ecdf': lambda df: 2 * df - 1,
        'percentile': lambda df: 2 * df - 1,
        'min_max': lambda df: 2 * df - 1,
        'min-max': lambda df: 2 * df - 1,
        'rank_tanh': lambda df, k: np.tanh(k * (df - 0.5)),

        # distribution based
        'norm': lambda df: pd.DataFrame(2 * norm.cdf(df) - 1, index=df.index, columns=df.columns),
        'logistic': lambda df: pd.DataFrame(2 * logistic.cdf(df) - 1, index=df.index, columns=df.columns),
        'adj_norm': lambda df: df * np.exp((-1 * df ** 2) / 4) / (np.sqrt(2.0) * np.exp(-0.5)),
        'tanh': lambda df, k: np.tanh(k * df),
    }

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Apply the scores to signals transformation."""
        df = X[[self.input_col]].copy()

        val_min = df[self.input_col].min()
        val_max = df[self.input_col].max()

        transform = self._transformation_map[self.mapping]

        if self.mapping in ['ecdf', 'percentile', 'min_max', 'min-max', 'rank_tanh']:
            if val_max > 1.0 + 1e-12 or val_min < -1e-12:
                raise ValueError(f"Input scores for method '{self.mapping}' must be in the range [0, 1]. "
                                 f"Found range: [{val_min}, {val_max}]")

        if self.mapping in ['rank_tanh', 'tanh']:
            signals = transform(df, self.aggression)
        else:
            signals = transform(df)

        return signals.clip(-1, 1)


def _causal_ts_minmax(
    s: pd.Series,
    window_type: str,
    window_size: int,
    fitted_params: dict,
) -> pd.Series:
    """
    Causal time-series [0, 1] min-max scaling for QuantileSignal and RankSignal:
      - 'fixed': uses static training bounds from `fitted_params` (raises on SingleIndex/MultiIndex mismatch).
      - 'expanding' / 'rolling': computes causal per-timestamp min/max along sorted index, prepending
        prior training history when `s` contains new OOS timestamps (e.g. 1-bar live OOS transform).
    """
    is_mi = isinstance(s.index, pd.MultiIndex)
    if window_type == "fixed":
        if fitted_params and "min" in fitted_params:
            if is_mi != bool(fitted_params.get("is_mi", False)):
                raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted signal parameters.")
            if is_mi:
                lvl1 = s.index.get_level_values(1)
                min_v = pd.Series(lvl1.map(fitted_params["min"]).to_numpy(dtype=float), index=s.index)
                max_v = pd.Series(lvl1.map(fitted_params["max"]).to_numpy(dtype=float), index=s.index)
            else:
                min_v = fitted_params["min"]
                max_v = fitted_params["max"]
        elif is_mi:
            min_v = s.groupby(level=1).transform("min")
            max_v = s.groupby(level=1).transform("max")
        else:
            min_v = float(s.min())
            max_v = float(s.max())
        rng = (max_v - min_v).replace(0.0, np.nan) if isinstance(max_v, pd.Series) else (np.nan if max_v == min_v else (max_v - min_v))
        return ((s - min_v) / rng).replace([np.inf, -np.inf], np.nan)

    s_sorted = s.sort_index()
    hist = fitted_params.get("history") if fitted_params else None
    if hist is not None and isinstance(hist, pd.Series) and (isinstance(hist.index, pd.MultiIndex) == is_mi):
        if not s_sorted.index.isin(hist.index).all():
            prior = hist.loc[~hist.index.isin(s_sorted.index)]
            if len(prior) > 0:
                if is_mi:
                    max_s_dt = s_sorted.index.get_level_values(0).min()
                    prior = prior.loc[prior.index.get_level_values(0) < max_s_dt]
                else:
                    prior = prior.loc[prior.index < s_sorted.index.min()]
                if len(prior) > 0:
                    s_work = pd.concat([prior, s_sorted], sort=False).sort_index()
                else:
                    s_work = s_sorted
            else:
                s_work = s_sorted
        else:
            s_work = s_sorted
    else:
        s_work = s_sorted

    def _win_mm(g: pd.Series) -> pd.Series:
        w = g.rolling(window_size, min_periods=1) if window_type == "rolling" else g.expanding(min_periods=1)
        mn = w.min()
        mx = w.max()
        rng = (mx - mn).replace(0.0, np.nan)
        return ((g - mn) / rng).replace([np.inf, -np.inf], np.nan)

    if is_mi:
        parts = [_win_mm(grp) for _, grp in s_work.groupby(level=1, sort=False)]
        scaled = pd.concat(parts, sort=False) if parts else pd.Series(dtype="float64", index=s_work.index)
    else:
        scaled = _win_mm(s_work)

    return scaled.reindex(s.index)


class QuantileSignal(BaseSignal):
    """
    Converts quantile ranks to signals in the range [-1, 1].
    """

    def __init__(self,
                 input_col: str = 'quantile',
                 bins: int = None,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 **kwargs):
        if window_type not in {'expanding', 'rolling', 'fixed'}:
            raise ValueError("window_type must be 'expanding', 'rolling', or 'fixed'.")
        if int(window_size) < 1:
            raise ValueError("window_size must be >= 1.")
        if bins is not None and int(bins) < 2:
            raise ValueError("bins must be >= 2.")
        super().__init__(input_col=input_col, **kwargs)

        self.name = "QuantileSignal"
        self.description = "Converts quantiles to signals in the range [-1, 1]."
        self.input_col = input_col
        self.bins = int(bins) if bins is not None else None
        self.window_type = window_type
        self.window_size = int(window_size)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'QuantileSignal':
        from factorlab.core.utils.utils import to_dataframe

        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._fitted_params = {}
        if self.axis == 'ts':
            s = df_input[self.input_col].astype('float64').sort_index()
            is_mi = isinstance(df_input.index, pd.MultiIndex)
            if self.window_type == 'fixed':
                self._fitted_params = (
                    {'is_mi': True, 'min': s.groupby(level=1).min(), 'max': s.groupby(level=1).max()}
                    if is_mi
                    else {'is_mi': False, 'min': float(s.min()), 'max': float(s.max())}
                )
            else:
                hist = (
                    s.groupby(level=1, group_keys=False).tail(self.window_size)
                    if (self.window_type == 'rolling' and is_mi)
                    else (s.iloc[-self.window_size :] if self.window_type == 'rolling' else s.copy())
                )
                self._fitted_params = {'is_mi': is_mi, 'history': hist}
        self._is_fitted = True
        return self

    def _time_series_scale(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies causal Min-Max scaling (0 to 1) by group (ts)."""
        s = df[self.input_col].astype('float64')
        fp = getattr(self, '_fitted_params', {})
        signals = _causal_ts_minmax(s, self.window_type, self.window_size, fp)
        return signals.to_frame(self.input_col)

    def _cross_sectional_scale(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handles cross-sectional scaling causally per date without peeking at future cross-sections."""
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError("Cross-section axis requires a MultiIndex DataFrame.")

        s = df[self.input_col].astype('float64')
        bins_eff = self.bins if self.bins is not None else 2

        cs_count = s.groupby(level=0).transform('count')
        if (cs_count >= bins_eff).sum() == 0:
            raise ValueError("Number of bins is larger than the number of observations in the cross-section.")

        s_valid = s.where(cs_count >= bins_eff)
        cs_min = s_valid.groupby(level=0).transform('min')
        cs_max = s_valid.groupby(level=0).transform('max')
        cs_range = (cs_max - cs_min).replace(0.0, np.nan)
        signals = ((s_valid - cs_min) / cs_range).replace([np.inf, -np.inf], np.nan)

        return signals.to_frame(self.input_col)

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Apply the quantiles to signals transformation."""
        df = X[[self.input_col]].copy()

        if self.axis == 'ts':
            signals = self._time_series_scale(df)
        elif self.axis == 'cs':
            signals = self._cross_sectional_scale(df)
        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' or 'cs'.")

        return ((signals * 2) - 1).clip(-1.0, 1.0)


class RankSignal(BaseSignal):
    """
    Converts ranks to signals in the range [-1, 1].
    """

    def __init__(self,
                 input_col: str = 'rank',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 **kwargs):
        if window_type not in {'expanding', 'rolling', 'fixed'}:
            raise ValueError("window_type must be 'expanding', 'rolling', or 'fixed'.")
        if int(window_size) < 1:
            raise ValueError("window_size must be >= 1.")
        super().__init__(input_col=input_col, **kwargs)

        self.name = "RankSignal"
        self.description = "Converts ranks to signals in the range [-1, 1]."
        self.input_col = input_col
        self.window_type = window_type
        self.window_size = int(window_size)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'RankSignal':
        from factorlab.core.utils.utils import to_dataframe

        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._fitted_params = {}
        if self.axis == 'ts':
            s = df_input[self.input_col].astype('float64').sort_index()
            is_mi = isinstance(df_input.index, pd.MultiIndex)
            if self.window_type == 'fixed':
                self._fitted_params = (
                    {'is_mi': True, 'min': s.groupby(level=1).min(), 'max': s.groupby(level=1).max()}
                    if is_mi
                    else {'is_mi': False, 'min': float(s.min()), 'max': float(s.max())}
                )
            else:
                hist = (
                    s.groupby(level=1, group_keys=False).tail(self.window_size)
                    if (self.window_type == 'rolling' and is_mi)
                    else (s.iloc[-self.window_size :] if self.window_type == 'rolling' else s.copy())
                )
                self._fitted_params = {'is_mi': is_mi, 'history': hist}
        self._is_fitted = True
        return self

    def _compute_signal(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Apply the ranks to signals transformation."""
        s = X[self.input_col].astype('float64').copy()

        if self.axis == 'ts':
            fp = getattr(self, '_fitted_params', {})
            signals = _causal_ts_minmax(s, self.window_type, self.window_size, fp)
        elif self.axis == 'cs':
            if isinstance(s.index, pd.MultiIndex):
                cs_min = s.groupby(level=0).transform('min')
                cs_max = s.groupby(level=0).transform('max')
                cs_range = (cs_max - cs_min).replace(0.0, np.nan)
                signals = (s - cs_min) / cs_range
            else:
                raise ValueError("Cross-section axis requires a MultiIndex DataFrame.")
        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' or 'cs'.")

        return ((signals * 2) - 1).clip(-1.0, 1.0).replace([np.inf, -np.inf], np.nan).to_frame(self.input_col)
