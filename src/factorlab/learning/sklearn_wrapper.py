import pandas as pd
from typing import Union, List
from sklearn.base import BaseEstimator

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class SKLearnWrapper(BaseTransform):
    """
    Wraps a scikit-learn compatible model (estimator) to integrate it
    as a prediction step within the FactorLab Pipeline.
    """

    def __init__(self,
                 model: BaseEstimator,
                 feature_cols: List[str],
                 target_col: str,
                 output_col: str = 'forecast_score',
                 prediction_method: str = 'predict',
                 proba_mode: str = 'auto',
                 horizon: int = 1):
        if proba_mode not in {'auto', 'positive', 'expected_sign', 'max'}:
            raise ValueError("proba_mode must be 'auto', 'positive', 'expected_sign', or 'max'.")
        if int(horizon) < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        super().__init__(
            name=f"SKLearnWrapper({model.__class__.__name__})",
            description=f"Trains and applies {model.__class__.__name__} to generate a forecast score."
        )

        self.model = model
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        self.output_col = output_col
        self.prediction_method = prediction_method
        self.proba_mode = proba_mode
        self.horizon = int(horizon)

        if not hasattr(self.model, 'fit') or not hasattr(self.model, prediction_method):
            raise ValueError(f"Model must have 'fit' and '{prediction_method}' methods.")

    @property
    def inputs(self) -> List[str]:
        return list(self.feature_cols)

    @staticmethod
    def _finite_feature_rows(X_df: pd.DataFrame) -> "pd.np.ndarray":
        import numpy as np

        mask = np.ones(len(X_df), dtype=bool)
        for col in X_df.columns:
            s = X_df[col]
            if pd.api.types.is_numeric_dtype(s):
                mask &= np.isfinite(s.to_numpy(dtype=float))
            else:
                mask &= s.notna().to_numpy(dtype=bool)
        return mask

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'SKLearnWrapper':
        """Fits the underlying ML model using the provided training data."""
        import numpy as np

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)

        if y is None:
            if self.target_col not in df_input.columns:
                raise ValueError(
                    f"Transform '{self.name}' validation failed. "
                    f"Input data is missing required target column: ['{self.target_col}']"
                )
            y_raw = df_input[self.target_col]
        elif isinstance(y, pd.Series):
            y_raw = y.reindex(df_input.index)
        else:
            y_raw = pd.Series(y, index=df_input.index)

        X_feat = df_input[self.feature_cols]
        feat_finite = self._finite_feature_rows(X_feat)
        if pd.api.types.is_numeric_dtype(y_raw) and not pd.api.types.is_bool_dtype(y_raw):
            y_valid = np.isfinite(y_raw.to_numpy(dtype=float))
        else:
            y_valid = y_raw.notna().to_numpy(dtype=bool)

        valid_mask = feat_finite & y_valid
        if not np.any(valid_mask):
            raise ValueError(f"Transform '{self.name}' received 0 valid (finite) rows during fit().")

        X_train = X_feat.loc[valid_mask]
        y_train = y_raw.loc[valid_mask]

        self.model.fit(X_train, y_train)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Applies the underlying ML model to generate a forecast score column."""
        import numpy as np

        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)

        X_test = df[self.feature_cols]
        valid_mask = self._finite_feature_rows(X_test)
        scores = pd.Series(np.nan, index=df.index, dtype=float)

        if np.any(valid_mask):
            X_valid = X_test.loc[valid_mask]
            if self.prediction_method == 'predict_proba' and hasattr(self.model, 'predict_proba'):
                probs = np.asarray(self.model.predict_proba(X_valid), dtype=float)
                classes = list(getattr(self.model, 'classes_', []))
                if self.proba_mode == 'max':
                    pred_vals = np.max(probs, axis=1)
                elif self.proba_mode == 'expected_sign' or (self.proba_mode == 'auto' and any(c == -1 for c in classes)):
                    p_pos = probs[:, next(i for i, c in enumerate(classes) if c == 1)] if any(c == 1 for c in classes) else 0.0
                    p_neg = probs[:, next(i for i, c in enumerate(classes) if c == -1)] if any(c == -1 for c in classes) else 0.0
                    pred_vals = p_pos - p_neg
                elif probs.shape[1] >= 2:
                    pred_vals = probs[:, 1] if probs.shape[1] == 2 else probs[:, -1]
                else:
                    pred_vals = probs[:, 0]
                scores.loc[valid_mask] = pred_vals
            elif hasattr(self.model, self.prediction_method):
                pred_vals = getattr(self.model, self.prediction_method)(X_valid)
                try:
                    scores.loc[valid_mask] = np.asarray(pred_vals, dtype=float)
                except (ValueError, TypeError):
                    scores = pd.Series(np.nan, index=df.index, dtype=object)
                    scores.loc[valid_mask] = pred_vals
            else:
                raise AttributeError(
                    f"Model {self.model.__class__.__name__} does not have method '{self.prediction_method}'"
                )

        df[self.output_col] = scores
        return df
