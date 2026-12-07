import pytest
import pandas as pd
import numpy as np

from factorlab.targets.expected_returns import ReturnEstimators
from tests.conftest import DATA_DIR, load_binance_spot_csv, load_us_real_rates_csv


@pytest.fixture
def btc_spot_ret():
    """
    Fixture for BTC OHLCV prices.
    """
    csv_path = DATA_DIR / "binance_spot_prices.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=['date', 'ticker'], parse_dates=['date'])
        return df.loc[:, 'BTC', :]['close'].pct_change()
    df = load_binance_spot_csv(include_volume=False)
    return df.loc[:, 'BTC', :]['close'].pct_change()


@pytest.fixture
def risk_free_rates():
    """
    Fixture for US real rates data.
    """
    return load_us_real_rates_csv()


class TestReturnEstimators:
    """
    Test class for ReturnEstimators.
    """

    @pytest.fixture(autouse=True)
    def re_default_instance(self, btc_spot_ret, risk_free_rates):
        self.default_ret_est_instance = ReturnEstimators(btc_spot_ret,
                                                         risk_free_rate=risk_free_rates,
                                                         as_excess_returns=True)

    def test_initialization(self) -> None:
        """
        Test initialization.
        """
        # types
        assert isinstance(self.default_ret_est_instance, ReturnEstimators)
        assert isinstance(self.default_ret_est_instance.returns, pd.DataFrame)
        assert isinstance(self.default_ret_est_instance.method, str)
        assert isinstance(self.default_ret_est_instance.as_excess_returns, bool)
        assert isinstance(self.default_ret_est_instance.risk_free_rate, pd.Series)
        assert isinstance(self.default_ret_est_instance.as_ann_returns, bool)
        assert isinstance(self.default_ret_est_instance.freq, str)
        assert isinstance(self.default_ret_est_instance.ann_factor, np.integer)
        assert isinstance(self.default_ret_est_instance.window_size, np.integer)
        assert (self.default_ret_est_instance.returns.dtypes == np.float64).all()

    def test_deannualize_rf_rate(self) -> None:
        """
        Test deannualize risk-free rate.
        """
        rf_rate = self.default_ret_est_instance.risk_free_rate.copy()

        # de-annualize
        self.default_ret_est_instance.deannualize_rf_rate()

        # values
        assert rf_rate.dropna().abs().ge(self.default_ret_est_instance.risk_free_rate.dropna().abs()).all()

        # dtypes
        assert self.default_ret_est_instance.risk_free_rate.dtypes == np.float64

    def test_compute_excess_returns(self) -> None:
        """
        Test compute expected returns.
        """
        rets = self.default_ret_est_instance.returns.copy()

        # excess returns
        self.default_ret_est_instance.compute_excess_returns()

        # values
        assert ((rets > self.default_ret_est_instance.returns).sum() /
                self.default_ret_est_instance.returns.shape[0] > 0.9).all()

        # dtypes
        assert (rets.dtypes == np.float64).all()

    def test_historical_mean(self) -> None:
        """
        Test compute historical mean returns.
        """
        self.default_ret_est_instance.historical_mean()

        # values
        assert (self.default_ret_est_instance.exp_returns == self.default_ret_est_instance.returns.mean()).all()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    def test_historical_median(self) -> None:
        """
        Test compute historical median returns.
        """
        self.default_ret_est_instance.historical_median()

        # values
        assert (self.default_ret_est_instance.exp_returns == self.default_ret_est_instance.returns.median()).all()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    def test_rolling_means(self) -> None:
        """
        Test compute rolling mean returns.
        """
        self.default_ret_est_instance.rolling_mean()

        # values
        assert (self.default_ret_est_instance.exp_returns == self.default_ret_est_instance.returns.rolling(
            window=self.default_ret_est_instance.window_size).mean().iloc[-1]).all()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    def test_rolling_median(self) -> None:
        """
        Test compute rolling median returns.
        """
        self.default_ret_est_instance.rolling_median()

        # values
        assert (self.default_ret_est_instance.exp_returns == self.default_ret_est_instance.returns.rolling(
            window=self.default_ret_est_instance.window_size).median().iloc[-1]).all()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    def test_ewma(self) -> None:
        """
        Test compute EWMA returns.
        """
        self.default_ret_est_instance.ewma()

        # values
        assert (self.default_ret_est_instance.exp_returns == self.default_ret_est_instance.returns.ewm(
            span=self.default_ret_est_instance.window_size).mean().iloc[-1]).all()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    def test_rolling_sharpe(self) -> None:
        """
        Test compute rolling Sharpe ratio.
        """
        self.default_ret_est_instance.rolling_sharpe()

        # values
        assert (self.default_ret_est_instance.exp_returns == (self.default_ret_est_instance.returns.rolling(
            window=self.default_ret_est_instance.window_size).mean() / self.default_ret_est_instance.returns.rolling(
            window=self.default_ret_est_instance.window_size).std()).iloc[-1]).all()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    def test_rolling_sortino(self) -> None:
        """
        Test compute rolling Sortino ratio.
        """
        self.default_ret_est_instance.window_size = 10
        self.default_ret_est_instance.rolling_sortino()

        # values (true LPM2 Sortino: rolling mean / sqrt(rolling mean of min(r, 0)^2))
        r = self.default_ret_est_instance.returns
        w = self.default_ret_est_instance.window_size
        downside_rms = np.sqrt((np.minimum(r, 0.0) ** 2).rolling(window=w).mean()).replace(0.0, np.nan)
        expected = (r.rolling(window=w).mean() / downside_rms).iloc[-1]
        assert np.allclose(self.default_ret_est_instance.exp_returns, expected, equal_nan=True)

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'

    @pytest.mark.parametrize("method", ['historical_mean', 'historical_median', 'rolling_mean', 'rolling_median',
                                        'ewma', 'rolling_sharpe', 'rolling_sortino'])
    def test_compute_expected_returns(self, method) -> None:
        """
        Test compute expected returns.
        """
        self.default_ret_est_instance.method = method
        self.default_ret_est_instance.compute_expected_returns()

        # dtypes
        assert isinstance(self.default_ret_est_instance.exp_returns.iloc[0],  np.float64)
        assert self.default_ret_est_instance.exp_returns.dtypes == 'float64'
