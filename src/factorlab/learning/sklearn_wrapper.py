import pandas as pd
from typing import Union, List
from sklearn.base import BaseEstimator

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class SKLearnWrapper(BaseTransform):
    """
    Wraps a scikit-learn compatible model (estimator) to integrate it
    as a prediction step within the FactorLab Pipeline.

    This class provides the necessary 'fit' and 'transform' methods to delegate
    work to the internal ML model, ensuring compatibility with the Pipeline
    and BaseTransform interface.
    """

    def __init__(self,
                 model: BaseEstimator,
                 feature_cols: List[str],
                 target_col: str,
                 output_col: str = 'forecast_score',
                 prediction_method: str = 'predict'):
        """
        Args:
            model: An instantiated scikit-learn estimator (e.g., RandomForestClassifier()).
            feature_cols: List of column names to use as features (X). These must be present
                          in the input DataFrame passed to transform().
            target_col: Name of the column to use as the target (y).
            output_col: Name of the new column that will hold the prediction score/signal.
            prediction_method: 'predict' (for classification/regression output) or
                               'predict_proba' (for probability scores).
        """
        # Assign a descriptive name incorporating the specific model being used
        super().__init__(
            name=f"SKLearnWrapper({model.__class__.__name__})",
            description=f"Trains and applies {model.__class__.__name__} to generate a forecast score."
        )

        self.model = model
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.output_col = output_col
        self.prediction_method = prediction_method

        # Input validation for the underlying model's capability
        if not hasattr(self.model, 'fit') or not hasattr(self.model, prediction_method):
            raise ValueError(f"Model must have 'fit' and '{prediction_method}' methods.")

    @property
    def inputs(self) -> List[str]:
        # transform() only requires feature_cols (live unlabeled data may omit target_col);
        # fit() explicitly validates target_col when y is not passed separately.
        return list(self.feature_cols)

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
        feat_finite = np.isfinite(X_feat.to_numpy(dtype=float)).all(axis=1)
        if pd.api.types.is_numeric_dtype(y_raw):
            y_valid = np.isfinite(y_raw.to_numpy(dtype=float))
        else:
            y_valid = y_raw.notna().to_numpy()

        valid_mask = feat_finite & y_valid
        if not np.any(valid_mask):
            raise ValueError(f"Transform '{self.name}' received 0 valid (finite) rows during fit().")

        X_train = X_feat.loc[valid_mask]
        y_train = y_raw.loc[valid_mask]

        # Fit the model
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
        valid_mask = np.isfinite(X_test.to_numpy(dtype=float)).all(axis=1)
        scores = pd.Series(np.nan, index=df.index, dtype=float)

        if np.any(valid_mask):
            X_valid = X_test.loc[valid_mask]
            if self.prediction_method == 'predict_proba' and hasattr(self.model, 'predict_proba'):
                probs = np.asarray(self.model.predict_proba(X_valid), dtype=float)
                classes = list(getattr(self.model, 'classes_', []))
                if any(c == -1 for c in classes):
                    p_pos = probs[:, next(i for i, c in enumerate(classes) if c == 1)] if any(c == 1 for c in classes) else 0.0
                    p_neg = probs[:, next(i for i, c in enumerate(classes) if c == -1)]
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
