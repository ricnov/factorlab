from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional, List, Union
from factorlab.factors.base import Factor
from factorlab.core.utils.utils import to_dataframe


class LowRiskFactor(Factor, ABC):
    """
    Abstract base class for low risk factors in FactorLab.

    Parameters
    ----------
    return_col : str, default 'ret'
        Column name for return data.
    window_type : {'rolling', 'ewm', 'expanding'}, default 'ewm'
        Type of time-series window to use.
    window_size : int, default 30
        Window size for calculations.
    sign_flip : bool, default True
        Whether to flip the sign of the computed risk metric so higher values correspond to lower risk.
    **kwargs :
        Additional keyword arguments for specific low risk factor implementations.
    """

    def __init__(self,
                 return_col: str = 'ret',
                 window_type: str = "ewm",
                 window_size: int = 30,
                 sign_flip: bool = True,
                 **kwargs):
        super().__init__(name=self.__class__.__name__,
                         description='Base class for low risk factors.',
                         category='LowRisk')

        self.return_col = return_col
        self.window_type = window_type
        self.window_size = window_size
        self.sign_flip = sign_flip
        self.kwargs = kwargs

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return [self.return_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None):
        """
        Initializes and fits any internal transformers.

        Parameters
        ----------
        X : Union[pd.Series, pd.DataFrame]
            Input data (e.g., OHLCV data).

        Returns
        -------
        self
            The fitted transformer instance.
        """
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._is_fitted = True
        return self

    @abstractmethod
    def _compute_low_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Abstract method to be implemented by subclasses.

        This method should contain the unique logic for computing the low risk factor,
        without any normalization or winsorization.
        """
        raise NotImplementedError

    def _generate_name(self) -> str:
        """
        Generates a standardized name for the low risk factor based on its parameters.
        """
        name_parts = [self.name]

        # Add window size
        if hasattr(self, 'window_size') and self.window_size:
            name_parts.append(str(self.window_size))

        return "_".join(name_parts)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Public interface for applying the skew factor.
        Performs checks and prepares data before calling the internal _transform method.
        """
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        # validate and create copy
        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)

        # transform and return
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Applies the full LowRiskFactor computation pipeline.

        Parameters
        ----------
        X : Union[pd.Series, pd.DataFrame]
            Input data containing the required columns.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the computed low risk factor.
        """
        df = X.copy()

        # compute trend
        lr_df = self._compute_low_risk(df)
        lr_s = lr_df.iloc[:, -1] if isinstance(lr_df, pd.DataFrame) else lr_df
        lr_s = lr_s.astype("float64")

        if self.sign_flip:
            lr_s = lr_s * -1.0

        X[self._generate_name()] = lr_s

        return X
