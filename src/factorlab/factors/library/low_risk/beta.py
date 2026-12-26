import pandas as pd
from typing import List

from factorlab.factors.library.low_risk.base import LowRiskFactor
from factorlab.features.betas import Betas


class Beta(LowRiskFactor):
    """
    Computes the beta of an asset relative to market returns.

    Beta is a measure of an asset's sensitivity to movements in the overall market or
    a specific benchmark. A beta greater than 1 indicates that the asset tends to
    amplify market movements, while a beta less than 1 suggests that the asset is
    less volatile than the market.

    Parameters
    ----------
    window_type : str, {'rolling', 'expanding', 'ewm'}, default 'rolling'
        Type of window to use. ``'ewm'`` weights the past exponentially with a span of ``window_size``.
    window_size : int, default 30
        Window size for calculations.

    Notes
    -----
    Instance variables match the parameters. Use the class constructor
    to set them, and access them directly via attributes if needed.
    """

    def __init__(self,
                 return_col: str = 'ret',
                 factor_col: str = 'market',
                 mkt_ret_col: str | None = None,
                 **kwargs):
        kwargs.setdefault('window_type', 'rolling')
        super().__init__(**kwargs)
        if self.window_type not in {'rolling', 'expanding', 'ewm'}:
            raise ValueError(f"window_type must be 'rolling', 'expanding' or 'ewm', got {self.window_type!r}.")
        self.name = 'Beta'
        self.description = 'Beta factor calculated using factor returns.'
        self.return_col = return_col
        self.factor_col = mkt_ret_col if mkt_ret_col is not None else factor_col

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return [self.return_col, self.factor_col]

    def _compute_low_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the beta factor based on the initialized method.

        Parameters
        ----------
        df : pd.DataFrame
            The input DataFrame containing the required returns and factor columns.

        Returns
        -------
        pd.DataFrame
            A new DataFrame with the computed beta values in the specified output column.

        Raises
        ------
        ValueError
            If the input DataFrame is missing the required columns for computation.
        """
        if self.window_type == 'ewm':
            return self._ewm_beta(df[[self.return_col, self.factor_col]])
        beta_df = Betas(target_col=self.return_col,
                        feature_col=self.factor_col,
                        output_col='beta',
                        model='linear',
                        window_type=self.window_type,
                        window_size=self.window_size).compute(df[[self.return_col, self.factor_col]])

        return beta_df[['beta']]

    def _ewm_beta(self, df: pd.DataFrame) -> pd.DataFrame:
        """Exponentially weighted covariance with the market over its variance, on the bars where both are known."""
        def one(x: pd.DataFrame) -> pd.Series:
            known = x.dropna()
            window = known[self.factor_col].ewm(span=self.window_size, min_periods=self.window_size)
            variance = window.var()
            return (window.cov(known[self.return_col]) / variance.where(variance > 0.0)).reindex(x.index)

        ordered = df.sort_index()
        if isinstance(ordered.index, pd.MultiIndex):
            parts = [one(x) for _, x in ordered.groupby(level=1)]
            beta = pd.concat(parts) if parts else pd.Series(dtype=float)
        else:
            beta = one(ordered)
        return beta.reindex(df.index).to_frame('beta')
