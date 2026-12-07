import pandas as pd
from typing import List, Union

from factorlab.factors.library.volatility.base import VolFactor
from factorlab.features.residuals import IdiosyncraticReturns
from factorlab.features.transforms.dispersion import StandardDeviation


class IVol(VolFactor):
    """
    Computes the idiosyncratic vol of an asset's returns.

    Idiosyncratic volatility is the portion of an asset's total volatility that is attributable to
    factors specific to that asset, rather than to market-wide factors. It represents the risk that
    cannot be diversified away through holding a broad portfolio of assets.

    Parameters
    ----------
    window_type : str, {'rolling', 'expanding'}, default 'rolling'
        Type of rolling window to use.
    window_size : int, default 30
        Rolling window size for calculations.

    Notes
    -----
    Instance variables match the parameters. Use the class constructor
    to set them, and access them directly via attributes if needed.
    """

    def __init__(self,
                 factor_cols: Union[str, List[str]] = 'market',
                 **kwargs):
        super().__init__(**kwargs)
        self.name = 'IVol'
        self.description = 'Idiosyncratic vol factor calculated using the asset idiosyncratic returns.'
        self.factor_cols = factor_cols if isinstance(factor_cols, list) else [factor_cols]

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return [self.input_col] + self.factor_cols

    def validate_inputs(self, df: pd.DataFrame) -> None:
        if self.input_col == 'ret' and 'ret' not in df.columns and 'close' in df.columns:
            missing = set(['close'] + self.factor_cols) - set(df.columns)
            if missing:
                raise ValueError(f"Missing required columns for feature '{self.name}': {missing}")
            return
        super().validate_inputs(df)

    def _compute_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        work_df = df
        if self.input_col == 'ret' and 'ret' not in df.columns and 'close' in df.columns:
            work_df = df.copy()
            s_close = work_df['close'].sort_index()
            if isinstance(s_close.index, pd.MultiIndex):
                work_df['ret'] = s_close.groupby(level=1).pct_change().reindex(work_df.index)
            else:
                work_df['ret'] = s_close.pct_change().reindex(work_df.index)

        ols_win_type = 'expanding' if self.window_type == 'expanding' else 'rolling'
        idio_ret = IdiosyncraticReturns(return_col=self.input_col,
                                        factor_cols=self.factor_cols,
                                        output_col='idio_ret',
                                        model='linear',
                                        incl_alpha=True,
                                        window_type=ols_win_type,
                                        window_size=self.window_size).compute(work_df)

        vol_df = StandardDeviation(input_col='idio_ret',
                                   output_col=self.output_col,
                                   window_type=self.window_type,
                                   window_size=self.window_size).compute(idio_ret)

        return vol_df
