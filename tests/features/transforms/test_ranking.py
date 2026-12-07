import pytest
import pandas as pd
import numpy as np

from factorlab.features.transforms.ranking import Rank
from tests.conftest import load_binance_spot_csv


@pytest.fixture
def binance_spot():
    """
    Fixture for crypto OHLCV prices.
    """
    return load_binance_spot_csv(include_volume=False)


@pytest.fixture
def binance_spot_returns(binance_spot):
    """
    Fixture for crypto OHLCV returns.
    """
    # compute returns
    return binance_spot.groupby(level=1).pct_change().dropna().sort_index()


@pytest.fixture
def btc_spot_prices(binance_spot):
    """
    Fixture for BTC OHLCV prices.
    """
    # read csv from datasets/data
    return binance_spot.loc[:, 'BTC', :]


@pytest.fixture
def btc_spot_returns(btc_spot_prices):
    """
    Fixture for BTC OHLCV returns.
    """
    # compute returns
    return btc_spot_prices.pct_change().dropna()


@pytest.mark.parametrize("axis, window_type",
                         [('ts', 'fixed'), ('ts', 'expanding'), ('ts', 'rolling'), ('cs', 'fixed')])
def test_rank(binance_spot, btc_spot_prices, axis, window_type) -> None:
    """
    Test Rank transformation.
    """
    # get actual and expected
    actual = Rank(target_col='close', axis=axis, window_type=window_type).compute(binance_spot)
    actual_btc = Rank(target_col='close', axis=axis, window_type=window_type).compute(btc_spot_prices)

    # window type
    if axis == 'ts' and window_type == 'fixed':
        assert actual.shape[0] == binance_spot.shape[0]  # shape
        assert actual_btc.shape[1] == btc_spot_prices.shape[1] + 1
        assert actual['rank'].equals(binance_spot.close.groupby(level=1).transform('rank'))  # values
        assert np.allclose(actual_btc['rank'], btc_spot_prices.rank().close)
        assert np.allclose(actual.loc[:, 'BTC', :]['rank'], actual_btc['rank'], equal_nan=True)
        assert isinstance(actual, pd.DataFrame)  # dtypes
        assert isinstance(actual_btc, pd.DataFrame)
        assert all(actual.dtypes == np.float64)
        assert all(actual_btc.dtypes == np.float64)
        assert actual.index.equals(binance_spot.index)  # index
        assert all(actual_btc.index == btc_spot_prices.index)

    elif axis == 'ts' and window_type == 'expanding':
        assert actual.shape[0] == binance_spot.shape[0]  # shape
        assert actual.shape[1] == binance_spot.shape[1] + 1  # shape
        assert actual_btc.shape[0] == btc_spot_prices.shape[0]
        assert np.allclose(actual.loc[:, 'BTC', :]['rank'], actual_btc['rank'], equal_nan=True)  # values
        assert isinstance(actual, pd.DataFrame)  # dtypes
        assert isinstance(actual_btc, pd.DataFrame)
        assert all(actual.dtypes == np.float64)
        assert all(actual_btc.dtypes == np.float64)
        assert all(actual.index == binance_spot.index)  # index
        assert all(actual_btc.index == btc_spot_prices.index)
        assert all(actual.columns[:-1] == binance_spot.columns)  # cols
        assert all(actual_btc.columns[:-1] == btc_spot_prices.columns)

    elif axis == 'ts' and window_type == 'rolling':
        assert actual.shape[0] == binance_spot.shape[0]  # shape
        assert actual.shape[1] == binance_spot.shape[1] + 1  # shape
        assert actual_btc.shape[0] == btc_spot_prices.shape[0]
        assert np.allclose(actual.loc[:, 'BTC', :]['rank'], actual_btc['rank'], equal_nan=True)  # values
        assert isinstance(actual, pd.DataFrame)  # dtypes
        assert isinstance(actual_btc, pd.DataFrame)
        assert all(actual.dtypes == np.float64)
        assert all(actual_btc.dtypes == np.float64)
        assert all(actual.index == binance_spot.index)  # index
        assert all(actual_btc.index == btc_spot_prices.index)
        assert all(actual.columns[:-1] == binance_spot.columns)  # cols
        assert all(actual_btc.columns[:-1] == btc_spot_prices.columns)

    if axis == 'cs':
        assert actual.shape[0] == binance_spot.shape[0]  # shape
        assert actual.shape[1] == binance_spot.shape[1] + 1  # shape
        assert isinstance(actual, pd.DataFrame)  # dtypes
        assert all(actual.dtypes == np.float64)
        assert all(actual.index == binance_spot.index)  # index
        assert all(actual.columns[:-1] == binance_spot.columns)  # cols
