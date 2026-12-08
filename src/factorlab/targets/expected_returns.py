import pandas as pd
import numpy as np

from typing import Union, Optional


from factorlab.core.utils.utils import infer_freq_str


def _infer_ann_factor_int64(idx: pd.DatetimeIndex, freq_str: Optional[str]) -> np.int64:
    if freq_str is not None:
        f_up = freq_str.upper()
        if f_up in {"D", "C"}:
            return np.int64(365)
        if f_up.startswith("B"):
            return np.int64(252)
        if f_up.startswith("W"):
            return np.int64(52)
        if f_up.startswith(("M", "BM", "MS", "BMS")):
            return np.int64(12)
        if f_up.startswith(("Q", "BQ", "QS")):
            return np.int64(4)
        if f_up.startswith(("Y", "A")):
            return np.int64(1)
        if f_up in {"H", "1H"}:
            return np.int64(365 * 24)
    if len(idx) >= 2:
        diffs = idx.to_series().diff().dropna().dt.total_seconds().to_numpy(dtype=float) / 86400.0
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0:
            med_days = float(np.median(pos_diffs))
            if med_days <= 1.1:
                dow = idx.day_of_week if hasattr(idx, "day_of_week") else idx.dayofweek
                has_weekends = bool((dow >= 5).any())
                return np.int64(365 if has_weekends else 252)
            if med_days <= 1.6:
                return np.int64(252)
            if 5.0 <= med_days <= 9.0:
                return np.int64(52)
            if 25.0 <= med_days <= 35.0:
                return np.int64(12)
            if 80.0 <= med_days <= 100.0:
                return np.int64(4)
            return np.int64(max(1, int(round(365.25 / med_days))))
    return np.int64(252)


class ReturnEstimators:
    """
    Return estimators class.

    This class computes the expected returns of the assets or strategies
    using different methods.
    """
    def __init__(self,
                 returns: Union[pd.DataFrame, pd.Series],
                 method: str = 'historical_mean',
                 as_excess_returns: bool = False,
                 risk_free_rate: Optional[Union[pd.Series, pd.DataFrame, float]] = None,
                 as_ann_returns: bool = False,
                 ann_factor: Optional[int] = None,
                 window_size: Optional[int] = None
                 ):
        self.returns = returns
        self.method = method
        self.as_excess_returns = as_excess_returns
        self.risk_free_rate = risk_free_rate
        self.as_ann_returns = as_ann_returns
        self.ann_factor = ann_factor
        self.window_size = window_size
        self.exp_returns = None
        self.freq = None
        self.preprocess_data()

    def preprocess_data(self) -> None:
        """
        Preprocess the data for the return estimation.
        """
        if not isinstance(self.returns, pd.DataFrame) and not isinstance(self.returns, pd.Series):
            raise ValueError('rets must be a pd.DataFrame or pd.Series')

        if isinstance(self.returns.index, pd.MultiIndex):
            if isinstance(self.returns, pd.Series):
                self.returns = self.returns.astype('float64').unstack()
            elif self.returns.shape[1] == 1:
                self.returns = self.returns.iloc[:, 0].astype('float64').unstack()
            else:
                self.returns = self.returns.astype('float64').unstack()
        elif isinstance(self.returns, pd.Series):
            self.returns = self.returns.to_frame().astype('float64')
        else:
            self.returns = self.returns.astype('float64')

        self.returns.index = pd.to_datetime(self.returns.index)
        self.returns = self.returns.sort_index().dropna(how='all')

        if self.method not in ['historical_mean', 'historical_median', 'rolling_mean', 'rolling_median', 'ewma',
                               'rolling_sharpe', 'rolling_sortino']:
            raise ValueError("Method is not supported. Valid methods are: 'historical_mean', 'historical_median', "
                             "'rolling_mean', 'rolling_median', 'ewma', 'rolling_sharpe', 'rolling_sortino'.")

        if self.risk_free_rate is None:
            self.risk_free_rate = 0.0
        elif isinstance(self.risk_free_rate, (pd.Series, pd.DataFrame)):
            rf_s = self.risk_free_rate.iloc[:, 0].copy() if isinstance(self.risk_free_rate, pd.DataFrame) else self.risk_free_rate.copy()
            rf_s.index = pd.to_datetime(rf_s.index)
            rf_s = rf_s.sort_index()
            union_idx = self.returns.index.union(rf_s.index).sort_values()
            self.risk_free_rate = rf_s.reindex(union_idx).ffill().reindex(self.returns.index).astype('float64')
        else:
            self.risk_free_rate = float(self.risk_free_rate)

        self.freq = infer_freq_str(self.returns.index)

        if self.ann_factor is None:
            self.ann_factor = _infer_ann_factor_int64(self.returns.index, self.freq)
        else:
            self.ann_factor = np.int64(self.ann_factor)

        if self.window_size is None:
            self.window_size = np.int64(self.ann_factor)
        else:
            self.window_size = np.int64(self.window_size)

        self._rf_deannualized = False
        self._excess_computed = False

    def historical_mean(self) -> Union[pd.Series, pd.DataFrame]:
        """
        Compute expected returns using mean method.
        """
        self.exp_returns = self.returns.mean()

    def historical_median(self) -> Union[pd.Series, pd.DataFrame]:
        """
        Compute expected returns using median method.
        """
        self.exp_returns = self.returns.median()

    def rolling_mean(self):
        """
        Compute expected returns using rolling mean method.
        """
        self.exp_returns = self.returns.rolling(window=self.window_size).mean().iloc[-1]

    def rolling_median(self):
        """
        Compute expected returns using rolling median method.
        """
        self.exp_returns = self.returns.rolling(window=self.window_size).median().iloc[-1]

    def ewma(self):
        """
        Compute expected returns using EWMA method.
        """
        self.exp_returns = self.returns.ewm(span=self.window_size).mean().iloc[-1]

    def rolling_sharpe(self):
        """
        Compute expected returns using rolling Sharpe ratio.
        """
        self.exp_returns = (self.returns.rolling(window=self.window_size).mean() /
                            self.returns.rolling(window=self.window_size).std().replace(0.0, np.nan)).iloc[-1]

    def rolling_sortino(self):
        """
        Compute expected returns using rolling Sortino ratio (Sortino & Price 1994 LPM2).
        """
        downside_sq = np.minimum(self.returns, 0.0) ** 2
        downside_dev = np.sqrt(downside_sq.rolling(window=self.window_size, min_periods=1).mean()).replace(0.0, np.nan)
        self.exp_returns = (
            self.returns.rolling(window=self.window_size, min_periods=1).mean() / downside_dev
        ).iloc[-1]

    def annualize_returns(self):
        """
        Annualize the expected returns.
        """
        if self.as_ann_returns:
            if self.method in ['rolling_sharpe', 'rolling_sortino']:
                self.exp_returns = self.exp_returns * np.sqrt(self.ann_factor)
            else:
                self.exp_returns = self.exp_returns * self.ann_factor

    def deannualize_rf_rate(self):
        """
        De-annualize the risk-free rate (idempotent).
        """
        if not getattr(self, '_rf_deannualized', False):
            self.risk_free_rate = np.log(1 + self.risk_free_rate) / self.ann_factor
            self._rf_deannualized = True

    def compute_excess_returns(self):
        """
        Compute excess returns (idempotent, supports Series/DataFrame and scalar float risk_free_rate).
        """
        if self.as_excess_returns and not getattr(self, '_excess_computed', False):
            if isinstance(self.risk_free_rate, (pd.Series, pd.DataFrame)):
                self.deannualize_rf_rate()
                rf_s = self.risk_free_rate.iloc[:, 0] if isinstance(self.risk_free_rate, pd.DataFrame) else self.risk_free_rate
                self.returns = self.returns.sub(rf_s, axis=0)
            elif isinstance(self.risk_free_rate, (int, float, np.floating)) and float(self.risk_free_rate) != 0.0:
                self.deannualize_rf_rate()
                self.returns = self.returns - float(self.risk_free_rate)
            self._excess_computed = True

    def compute_expected_returns(self):
        """
        Compute expected returns.
        """
        # excess returns (idempotent)
        self.compute_excess_returns()

        # expected returns
        getattr(self, self.method)()

        # annualize returns
        self.annualize_returns()

        return self.exp_returns
