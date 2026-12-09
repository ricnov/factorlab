import pandas as pd
from typing import Optional, Union, Dict, Type, ClassVar
from factorlab.core.base_transform import BaseTransform

from factorlab.factors.base import Factor
from factorlab.factors.library.trend.breakout import Breakout
from factorlab.factors.library.trend.price_acceleration import PriceAcceleration
from factorlab.factors.library.trend.price_momentum import PriceMomentum
from factorlab.factors.library.trend.ewma import EWMA
from factorlab.factors.library.trend.divergence import Divergence
from factorlab.factors.library.trend.time_trend import TimeTrend
from factorlab.factors.library.trend.alpha_momentum import AlphaMomentum
from factorlab.factors.library.trend.idio_ewma import IdiosyncraticEWMA
from factorlab.factors.library.trend.rsi import RSI
from factorlab.factors.library.trend.stochastic import Stochastic
from factorlab.factors.library.trend.intensity import Intensity
from factorlab.factors.library.trend.mw_difference import MWDifference
from factorlab.factors.library.trend.triple_ewma_diff import TripleEWMADifference
from factorlab.factors.library.trend.energy import Energy
from factorlab.factors.library.trend.snr import SNR
from factorlab.factors.library.trend.adx import ADX
from factorlab.factors.library.trend.overnight_momentum import OvernightMomentum
from factorlab.factors.library.trend.fip import InformationDiscreteness
from factorlab.factors.library.trend.high_52w import High52Week


class Trend(Factor):
    """
    A factory class for creating and computing trend factors.

    This class acts as a facade, providing a simple and consistent interface
    for all trend factor calculations.

    Parameters
    ----------
    method: str, default 'price_momentum'
        The trend factor method to compute (e.g., `'price_momentum'`, `'breakout'`, `'ewma'`,
        `'divergence'`, `'time_trend'`, `'price_acceleration'`, `'alpha_momentum'`, `'idio_ewma'`,
        `'rsi'`, `'stochastic'`, `'intensity'`, `'mw_difference'`, `'triple_ewma_diff'`,
        `'energy'`, `'snr'`, `'adx'`, `'overnight_momentum'`, `'fip'`, `'high_52w'`).
    **kwargs:
        Additional keyword arguments to pass to the specific trend factor class.

    """
    # Map method names to their corresponding factor classes
    _METHOD_MAP: ClassVar[Dict[str, Type[BaseTransform]]] = {
        'breakout': Breakout,
        'price_momentum': PriceMomentum,
        'price_mom': PriceMomentum,
        'ewma': EWMA,
        'divergence': Divergence,
        'time_trend': TimeTrend,
        'price_acceleration': PriceAcceleration,
        'alpha_momentum': AlphaMomentum,
        'idio_ewma': IdiosyncraticEWMA,
        'rsi': RSI,
        'stochastic': Stochastic,
        'intensity': Intensity,
        'mw_difference': MWDifference,
        'triple_ewma_diff': TripleEWMADifference,
        'energy': Energy,
        'snr': SNR,
        'adx': ADX,
        'overnight_momentum': OvernightMomentum,
        'fip': InformationDiscreteness,
        'information_discreteness': InformationDiscreteness,
        'high_52w': High52Week,
    }

    @classmethod
    def get_factor_metadata(cls) -> pd.DataFrame:
        data = []
        seen = set()
        for alias, factor_class in cls._METHOD_MAP.items():
            if factor_class in seen:
                continue
            seen.add(factor_class)
            try:
                factor_instance = factor_class()
                data.append({
                    'Alias': alias,
                    'Class': factor_class.__name__,
                    'Description': factor_instance.description,
                })
            except Exception as e:
                print(f"Warning: Could not instantiate {factor_class.__name__} for metadata retrieval. Error: {e}")
                data.append({
                    'Alias': alias,
                    'Class': factor_class.__name__,
                    'Description': f'Instantiation Failed: {e}',
                })

        df = pd.DataFrame(data).set_index('Alias')
        return df

    def __init__(self,
                 method: str = 'price_momentum',
                 **kwargs):

        super().__init__(name='Trend', description='A factory for various trend factors.', category='Trend')
        self.method = method
        self.kwargs = kwargs

        if self.method not in self._METHOD_MAP:
            raise ValueError(f"Invalid trend factor method. "
                             f"Method must be one of: {list(self._METHOD_MAP.keys())}")

        trend_class = self._METHOD_MAP[self.method]
        self._factor: Factor = trend_class(**self.kwargs)

    @property
    def inputs(self):
        return self._factor.inputs

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'Trend':
        from factorlab.core.utils.utils import to_dataframe
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._factor.fit(df_input)
        self._is_fitted = True
        return self

    def transform(self, data: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Trend transform must be fitted before calling transform().")

        return self._factor.transform(data)

