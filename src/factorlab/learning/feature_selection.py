import pandas as pd
import numpy as np
from typing import Optional, Union, Any
from scipy.stats import chi2_contingency, spearmanr, kendalltau, contingency
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LassoLarsIC, Lasso, Ridge, ElasticNet, Lars
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
    _HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None
    _HAS_XGBOOST = False

from factorlab.features.transforms.discretization import Quantize
from factorlab.features.transforms.normalization import ZScore
from factorlab.learning.time_series_analysis import TimeSeriesAnalysis as TSA, add_lags


class FeatureSelection:
    """
    Filter and wrapper methods for feature selection.
    """
    def __init__(self,
                 target: Union[pd.Series, pd.DataFrame],
                 features: Union[pd.Series, pd.DataFrame],
                 n_feat: Optional[int] = None,
                 n_lookahead: Optional[int] = None,
                 n_lags: Optional[int] = None,
                 strategy: str = 'ts',
                 normalize: bool = False,
                 quantize: bool = False,
                 feature_bins: int = 5,
                 target_bins: int = 3,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 ):
        """
        Initialize Filter object.

        Parameters
        ----------
        target: pd.Series or pd.DataFrame - Single or MultiIndex
            Dataframe or series with DatetimeIndex (level 0), tickers (level 1) and target (cols).
        features: pd.Series or pd.DataFrame - Single or MultiIndex
            Dataframe with DatetimeIndex (level 0), tickers (level 1) and features (cols).
        n_feat: int, default None
            Number of features to select.
        n_lookahead: int, default 1
            Number of periods to lookahead for the target variable.
        n_lags: int, default 4
            Number of lags to add to the features and lagged target.
        strategy: str, {'ts', 'cs}, default 'ts'
            Time series or cross-sectional strategy.
        normalize: bool, default False
            Normalize features and target.
        quantize: bool, default False
            Quantize features and target.
        feature_bins: int, default 5
            Number of bins for feature quantiles.
        target_bins: int, default 3
            Number of bins for target quantiles.
        window_type: str, {'fixed', 'expanding', 'rolling'}, default 'expanding'
            Window type for normalization.
        window_size: int, default 90
            Minimal number of observations to include in moving window (rolling or expanding).
        """
        self.target = target.to_frame() if isinstance(target, pd.Series) else target.copy()
        self.features = features.to_frame() if isinstance(features, pd.Series) else features.copy()
        self.n_feat = n_feat
        self.n_lookahead = n_lookahead
        self.n_lags = n_lags
        self.strategy = strategy
        self.normalize = normalize
        self.quantize = quantize
        self.feature_bins = feature_bins
        self.target_bins = target_bins
        self.window_type = window_type
        self.window_size = window_size

        self.lagged_target = None
        self.data = None
        self.index = None
        self.freq = None
        self.ranked_features = None
        self.ranked_features_list = None
        self.selected_features = None
        self.feature_importance = None
        self._is_normalized = False
        self._is_quantized = False
        self.check_n_feat()
        self.preprocess_data()
        self.normalize_data()
        self.quantize_data()

    def check_n_feat(self) -> None:
        """
        Check if number of features to select is specified.

        Returns
        -------
        None
        """
        n_base_cols = self.features.shape[1] + (int(self.n_lags) if (self.n_lags is not None and self.n_lags > 0) else 0)
        if self.n_feat is None:
            self.n_feat = n_base_cols
        elif self.n_feat > n_base_cols:
            raise ValueError("Number of features to select must be less than or equal to the number of features.")

    def preprocess_data(self) -> Union[pd.DataFrame, np.array]:
        """
        Pre-process data, target and features attributes.

        Returns
        -------
        data: pd.DataFrame or np.array
            Data matrix.
        """
        self.features = self.features.sort_index()
        self.target = self.target.sort_index()
        if self.target.columns[0] is None:
            self.target.columns = ['target']

        # add target lags
        if self.n_lags is not None and self.n_lags > 0:
            t_lagged = add_lags(self.target.iloc[:, [0]], self.n_lags)
            self.lagged_target = t_lagged.iloc[:, 1:]

        # target look ahead (group by level=1 on MultiIndex rather than hardcoded 'ticker')
        if self.n_lookahead is not None and self.n_lookahead > 0:
            if isinstance(self.target.index, pd.MultiIndex):
                self.target = self.target.groupby(level=1).shift(-self.n_lookahead)
            else:
                self.target = self.target.shift(-self.n_lookahead)
            self.target.columns = [f"{self.target.columns[0]}_F{self.n_lookahead}"]

        # concat features, lags and target
        parts = [self.features]
        if self.lagged_target is not None:
            parts.append(self.lagged_target)
        parts.append(self.target.iloc[:, [0]])
        self.data = pd.concat(parts, join='inner', axis=1).dropna()
        self.target = self.data.iloc[:, [-1]]
        self.features = self.data.iloc[:, :-1]

        # index
        self.index = self.data.index
        if isinstance(self.index, pd.MultiIndex):
            if not isinstance(self.index.levels[0], pd.DatetimeIndex):
                self.index = self.index.set_levels(pd.to_datetime(self.index.levels[0]), level=0)
                self.data.index = self.index
                self.target.index = self.index
                self.features.index = self.index
        else:
            if not isinstance(self.index, pd.DatetimeIndex):
                self.index = pd.to_datetime(self.index)
                self.data.index = self.index
                self.target.index = self.index
                self.features.index = self.index

        # freq
        try:
            if isinstance(self.index, pd.MultiIndex):
                lvl0_u = self.index.get_level_values(0).unique().sort_values()
                self.freq = pd.infer_freq(lvl0_u) if len(lvl0_u) >= 3 else None
            else:
                self.freq = pd.infer_freq(self.index) if len(self.index) >= 3 else None
        except ValueError:
            self.freq = None

        return self.data

    def normalize_data(self) -> pd.DataFrame:
        """
        Normalize factors and/or targets using FactorLab V2 ZScore.
        """
        if self.normalize and not self._is_normalized:
            wt = self.window_type if self.strategy == 'ts' else 'fixed'
            norm_f = pd.DataFrame(index=self.features.index)
            for col in self.features.columns:
                zs = ZScore(input_col=col, output_col=col, axis=self.strategy, window_type=wt, window_size=self.window_size)
                norm_f[col] = zs.fit_transform(self.features[[col]])[col]

            t_col = self.target.columns[0]
            zs_t = ZScore(input_col=t_col, output_col=t_col, axis=self.strategy, window_type=wt, window_size=self.window_size)
            norm_t = zs_t.fit_transform(self.target[[t_col]])[[t_col]]

            combined = pd.concat([norm_f, norm_t], axis=1).dropna()
            self.features = combined.iloc[:, :-1]
            self.target = combined.iloc[:, [-1]]
            self.data = combined
            self.index = combined.index
            self._is_normalized = True
        return self.data

    def _get_quantized_pair(self):
        """Return quantized (features, target) without mutating continuous attributes when quantize=False."""
        if self._is_quantized:
            return self.features, self.target
        if getattr(self, '_quant_features', None) is None or getattr(self, '_quant_target', None) is None:
            wt = self.window_type if self.strategy == 'ts' else 'fixed'
            quant_f = pd.DataFrame(index=self.features.index)
            for col in self.features.columns:
                qt = Quantize(input_col=col, output_col=col, bins=self.feature_bins, axis=self.strategy,
                              window_type=wt, window_size=self.window_size)
                quant_f[col] = qt.fit_transform(self.features[[col]])[col]

            t_col = self.target.columns[0]
            qt_t = Quantize(input_col=t_col, output_col=t_col, bins=self.target_bins, axis=self.strategy,
                            window_type=wt, window_size=self.window_size)
            quant_t = qt_t.fit_transform(self.target[[t_col]])[[t_col]]

            combined = pd.concat([quant_f, quant_t], axis=1).dropna()
            self._quant_features = combined.iloc[:, :-1]
            self._quant_target = combined.iloc[:, [-1]]
        return self._quant_features, self._quant_target

    def quantize_data(self) -> pd.DataFrame:
        """
        Quantize factors and/or targets using FactorLab V2 Quantize.
        """
        if self.quantize and not self._is_quantized:
            qf, qt = self._get_quantized_pair()
            combined = pd.concat([qf, qt], axis=1)
            self.features = qf
            self.target = qt
            self.data = combined
            self.index = combined.index
            self._is_quantized = True
        return self.data

    def spearman_rank(self) -> pd.DataFrame:
        """
        Computes the Spearman Rank correlation coefficient with associated p-values.
        """
        self.ranked_features = pd.DataFrame(index=self.features.columns)
        y_s = self.target.iloc[:, 0]

        for feat in self.features.columns:
            res = spearmanr(self.features[feat], y_s, nan_policy='omit')
            self.ranked_features.loc[feat, 'spearman_rank'] = float(res[0])
            self.ranked_features.loc[feat, 'p-val'] = float(res[1])

        self.ranked_features = self.ranked_features.sort_values(by='spearman_rank', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def kendall_tau(self) -> pd.DataFrame:
        """
        Computes the Kendall Tau correlation with associated p-values.
        """
        self.ranked_features = pd.DataFrame(index=self.features.columns)
        y_s = self.target.iloc[:, 0]

        for feat in self.features.columns:
            res = kendalltau(self.features[feat], y_s, nan_policy='omit')
            self.ranked_features.loc[feat, 'kendall_tau'] = float(res[0])
            self.ranked_features.loc[feat, 'p-val'] = float(res[1])

        self.ranked_features = self.ranked_features.sort_values(by='kendall_tau', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def cramer_v(self) -> pd.DataFrame:
        """
        Computes the Cramer's V correlation.
        """
        q_feat, q_targ = self._get_quantized_pair()

        self.ranked_features = pd.DataFrame(index=q_feat.columns)

        for feat in q_feat.columns:
            cont_table = pd.crosstab(q_feat[feat], q_targ.iloc[:, 0])
            self.ranked_features.loc[feat, 'cramer_v'] = float(contingency.association(cont_table, method='cramer'))

        self.ranked_features = self.ranked_features.sort_values(by='cramer_v', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def tschuprow(self) -> pd.DataFrame:
        """
        Computes the Tschuprow's T correlation.
        """
        q_feat, q_targ = self._get_quantized_pair()

        self.ranked_features = pd.DataFrame(index=q_feat.columns)

        for feat in q_feat.columns:
            cont_table = pd.crosstab(q_feat[feat], q_targ.iloc[:, 0])
            self.ranked_features.loc[feat, 'tschuprow'] = float(contingency.association(cont_table, method='tschuprow'))

        self.ranked_features = self.ranked_features.sort_values(by='tschuprow', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def pearson_cc(self) -> pd.DataFrame:
        """
        Computes the Pearson's Contingency Coefficient.
        """
        q_feat, q_targ = self._get_quantized_pair()

        self.ranked_features = pd.DataFrame(index=q_feat.columns)

        for feat in q_feat.columns:
            cont_table = pd.crosstab(q_feat[feat], q_targ.iloc[:, 0])
            self.ranked_features.loc[feat, 'pearson_cc'] = float(contingency.association(cont_table, method='pearson'))

        self.ranked_features = self.ranked_features.sort_values(by='pearson_cc', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def chi2(self) -> pd.DataFrame:
        """
        Computes the Chi-squared correlation between factors and forward returns.
        """
        q_feat, q_targ = self._get_quantized_pair()

        self.ranked_features = pd.DataFrame(index=q_feat.columns)

        for feat in q_feat.columns:
            cont_table = pd.crosstab(q_feat[feat], q_targ.iloc[:, 0])
            self.ranked_features.loc[feat, 'chi2'] = float(chi2_contingency(cont_table)[0])

        self.ranked_features = self.ranked_features.sort_values(by='chi2', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def mutual_info(self) -> pd.DataFrame:
        """
        Computes the Mutual Information correlation between factors and forward returns.
        """
        q_feat, q_targ = self._get_quantized_pair()

        self.ranked_features = pd.DataFrame(index=q_feat.columns)
        y_int = q_targ.iloc[:, 0].round().astype(int)

        for feat in q_feat.columns:
            mi_val = mutual_info_classif(q_feat[[feat]], y_int, random_state=42)[0]
            self.ranked_features.loc[feat, 'mutual_info'] = float(mi_val)

        self.ranked_features = self.ranked_features.sort_values(by='mutual_info', ascending=False).round(decimals=2)
        self.ranked_features_list = self.ranked_features.index.tolist()
        self.feature_importance = self.ranked_features.iloc[: self.n_feat]

        return self.feature_importance

    def filter(self,
               method: str = 'spearman_rank',
               ) -> pd.DataFrame:
        """
        Computes measures of correlation and dependence for factor/target pairs.
        """
        if method not in ['spearman_rank', 'kendall_tau', 'cramer_v', 'tschuprow', 'pearson_cc', 'chi2', 'mutual_info']:
            raise ValueError("Method must be one of 'spearman_rank', 'kendall_tau', 'cramer_v', 'tschuprow', "
                             "'pearson_cc', 'chi2', 'mutual_info'.")

        self.feature_importance = getattr(self, method)()

        return self.feature_importance

    def ic(self, feature: str) -> pd.DataFrame:
        """
        Computes the Information Coefficient (IC) for factor and forward returns over a moving window.
        """
        df = pd.concat([self.features[feature], self.target], join='inner', axis=1).dropna().sort_index()

        if df.empty:
            raise ValueError("Dataframe is empty. Check if feature and target are aligned.")
        if self.strategy == 'cs' and not isinstance(df.index, pd.MultiIndex):
            raise ValueError("Cross-sectional strategy requires MultiIndex dataframe.")

        if self.strategy == 'cs':
            cs_ic = df.groupby(level=0).apply(
                lambda g: float(spearmanr(g.iloc[:, 0], g.iloc[:, 1], nan_policy='omit')[0]) if len(g) >= 2 else np.nan
            )
            ic_df = cs_ic.rolling(self.window_size).mean().to_frame(name=feature)
            ic_df.index.name = 'date'
        else:
            if isinstance(df.index, pd.MultiIndex):
                dates = df.index.get_level_values(0).unique().sort_values().to_list()
                lvl0 = df.index.get_level_values(0)
            else:
                dates = df.index.unique().sort_values().to_list()
                lvl0 = None
            corr_arr = np.full(len(dates), np.nan, dtype=float)

            for i in range(len(dates) - self.window_size + 1):
                if lvl0 is not None:
                    mask = (lvl0 >= dates[i]) & (lvl0 <= dates[i + self.window_size - 1])
                    sub = df.loc[mask]
                else:
                    sub = df.loc[dates[i]: dates[i + self.window_size - 1]]
                corr = spearmanr(sub.iloc[:, 0], sub.iloc[:, 1], nan_policy='omit')
                corr_arr[i + self.window_size - 1] = float(corr[0])

            ic_df = pd.DataFrame({feature: corr_arr}, index=dates)
            ic_df.index.name = 'date'

        return ic_df

    def get_feature_importance(self, model: Any, attr: str) -> Union[np.array, pd.DataFrame]:
        """
        Get selected features from a model.
        """
        if not hasattr(model, attr):
            raise AttributeError(f"Model must have attribute {attr}.")
        if not isinstance(getattr(model, attr), np.ndarray):
            raise TypeError(f"Attribute {attr} must be a numpy array.")
        coef = np.asarray(getattr(model, attr), dtype=float).ravel()

        sorted_coef_idxs = np.argsort(np.abs(coef))[::-1]
        sorted_coefs = coef[sorted_coef_idxs]
        nz_coefs = sorted_coefs[sorted_coefs != 0]

        self.ranked_features = self.features.iloc[:, sorted_coef_idxs].copy()
        self.ranked_features_list = self.ranked_features.columns.tolist()
        self.selected_features = self.ranked_features.iloc[:, : min(len(nz_coefs), self.n_feat)].copy()

        self.feature_importance = pd.DataFrame(
            nz_coefs.astype(float),
            index=self.ranked_features_list[: len(nz_coefs)],
            columns=['feature_importance'],
        ).iloc[: self.n_feat]

        return self.feature_importance

    def lars(self, **kwargs) -> pd.DataFrame:
        """
        Least Angle Regression (LARS) supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lars.html

        Parameters
        ----------
        kwargs: dict

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the LARS regression.
        """
        # fit lars model
        lars = Lars(n_nonzero_coefs=self.n_feat, **kwargs)
        lars.fit(self.features, self.target.iloc[:, 0])

        # selected features
        self.get_feature_importance(lars, 'coef_')

        return self.feature_importance

    def lasso(self, alpha: float = 0.05, auto_selection: bool = True, criterion: str = 'aic',
              **kwargs) -> pd.DataFrame:
        """
        LASSO supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html

        Parameters
        ----------
        alpha: float, default 0.05
            Constant that multiplies the L1 regularization term. Alpha = 0 is equivalent to an OLS regression.
        auto_selection: bool, default True
            Lasso model fit with Lars using BIC or AIC for model selection.
        criterion: str, {'aic', 'bic'}, default 'aic'
            AIC is the Akaike information criterion and BIC is the Bayes Information criterion. Such criteria are useful
            to select the value of the regularization parameter by making a trade-off between the goodness of fit and
            the complexity of the model. A good model should explain the data well while being simple.\
        **kwargs: dict
            Additional keyword arguments to pass to the Lasso or LassoLarsIC model.

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the LASSO regression.
        """
        # fit lasso model
        if auto_selection and self.features.shape[0] > self.features.shape[1]:
            lasso = LassoLarsIC(criterion=criterion, **kwargs)  # auto selection
        else:
            lasso = Lasso(alpha=alpha, **kwargs)
        lasso.fit(self.features, self.target.iloc[:, 0])

        # selected features
        self.get_feature_importance(lasso, 'coef_')

        return self.feature_importance

    def ridge(self, alpha: float = 1.0, **kwargs) -> pd.DataFrame:
        """
        Ridge supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html

        Parameters
        ----------
        alpha: float, default 1
            Constant that multiplies the L2 regularization term. Alpha = 0 is equivalent to an OLS regression.
        **kwargs: dict
            Additional keyword arguments to pass to the Ridge model.

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the Ridge regression.
        """
        # fit ridge model
        ridge = Ridge(alpha=alpha, **kwargs)
        ridge.fit(self.features, self.target.iloc[:, 0])

        # selected features
        self.get_feature_importance(ridge, 'coef_')

        return self.feature_importance

    def elastic_net(self, alpha: float = 0.05, l1_ratio: float = 0.5, **kwargs) -> pd.DataFrame:
        """
        Elastic Net supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html

        Parameters
        ----------
        alpha: float, default 1
            Constant that multiplies the L1 regularization term. Alpha = 0 is equivalent to an OLS regression.
        l1_ratio: float, default 0.5
            The ElasticNet mixing parameter, with 0 <= l1_ratio <= 1. For l1_ratio = 0 the penalty is an L2 penalty.
            For l1_ratio = 1 it is an L1 penalty. For 0 < l1_ratio < 1, the penalty is a combination of L1 and L2.
        **kwargs: dict
            Additional keyword arguments to pass to the ElasticNet model.

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the Elastic Net regression.
        """
        # fit elastic net model
        elastic_net = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, **kwargs)
        elastic_net.fit(self.features, self.target.iloc[:, 0])

        # selected features
        self.get_feature_importance(elastic_net, 'coef_')

        return self.feature_importance

    def random_forest(self, n_estimators: int = 100, criterion: str = 'squared_error', max_depth: int = 5,
                      **kwargs) -> pd.DataFrame:
        """
        Random Forest supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html

        Parameters
        ----------
        n_estimators: int, default 100
            The number of trees in the forest.
        criterion: str, {“squared_error”, “absolute_error”, “friedman_mse”, “poisson”}, default ”squared_error”
            The function to measure the quality of a split. Supported criteria are “squared_error” for regression,
            which devolves to mean squared error (mse), and “poisson” which uses reduction in Poisson deviance
            to find splits.
        max_depth: int, default 5
            The maximum depth of the tree.
        **kwargs: dict
            Additional keyword arguments to pass to the Random Forest model.

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the Random Forest regression.
        """
        # fit random forest model
        rf = RandomForestRegressor(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, **kwargs)
        rf.fit(self.features, self.target.iloc[:, 0])

        # selected features
        self.get_feature_importance(rf, 'feature_importances_')

        return self.feature_importance

    def xgboost(self, n_estimators: int = 100, max_depth: int = 5, **kwargs) -> pd.DataFrame:
        """
        XGBoost supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://xgboost.readthedocs.io/en/latest/python/python_api.html#module-xgboost.sklearn

        Parameters
        ----------
        n_estimators: int, default 100
            The number of trees in the forest.
        max_depth: int, default 5
            The maximum depth of the tree.
        **kwargs: dict
            Additional keyword arguments to pass to the XGBoost model.

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the XGBoost regression.
        """
        # fit xgboost model
        if not _HAS_XGBOOST:
            raise ImportError("xgboost is not installed.")
        xgb = XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, **kwargs)
        xgb.fit(self.features, self.target.iloc[:, 0])

        # selected features
        self.get_feature_importance(xgb, 'feature_importances_')

        return self.feature_importance

    def catboost(self, loss_function='RMSE', iterations=2, depth=2, learning_rate=1, **kwargs) -> pd.DataFrame:
        """
        CatBoost supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        See scitkit-learn documentation for more details:
        https://catboost.ai/docs/concepts/python-reference_catboostregressor.html

        Parameters
        ----------
        loss_function: str, default 'RMSE'
            The loss function to be optimized.
        iterations: int, default 2
            The number of trees in the forest.
        depth: int, default 2
            Depth of the trees.
        learning_rate: float, default 1
            The learning rate.

        **kwargs: dict
            Additional keyword arguments to pass to the CatBoost model.

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the CatBoost regression.
        """
        pass

    def mrmr(self, n_features: int = 10) -> pd.DataFrame:
        """
        Minimum Redundancy Maximum Relevance (mRMR) unsupervised feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.
        The mRMR method is an unsupervised feature selection method that selects features with maximum relevance
        to the target and minimum redundancy to the features already selected.

        Parameters
        ----------
        n_features: int, default 10
            Number of features to select.

        Returns
        -------
        selected_features: list
            List of the subset of selected features from the mRMR feature selection.
        """
        pass

    def mifs(self, n_features: int = 10) -> pd.DataFrame:
        """
        Mutual Information Feature Selection (MIFS) unsupervised feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.
        The MIFS method is an unsupervised feature selection method that selects features with maximum relevance
        to the target and minimum redundancy to the features already selected.

        Parameters
        ----------
        n_features: int, default 10
            Number of features to select.

        Returns
        -------
        selected_features: list
            List of the subset of selected features from the MIFS feature selection.
        """
        pass

    def mrmr_mifs(self, n_features: int = 10) -> pd.DataFrame:
        """
        Minimum Redundancy Maximum Relevance (mRMR) and Mutual Information Feature Selection (MIFS)
        unsupervised feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.
        The mRMR and MIFS method is an unsupervised feature selection method that selects features with
        maximum relevance to the target and minimum redundancy to the features already selected.

        Parameters
        ----------
        n_features: int, default 10
            Number of features to select.

        Returns
        -------
        selected_features: list
            List of the subset of selected features from the mRMR and MIFS feature selection.
        """
        pass

    def spearman_mrmr(self, n_features: int = 10) -> pd.DataFrame:
        """
        Spearman Minimum Redundancy Maximum Relevance (mRMR) unsupervised feature selection.

        Parameters
        ----------
        n_features

        Returns
        -------

        """
        pass

    def stepwise(self) -> np.array:
        """
        Stepwise supervised learning feature selection.

        Returns
        -------

        """
        pass

    def backward(self) -> np.array:
        """
        Backward supervised learning feature selection.

        Returns
        -------

        """
        pass

    def forward(self) -> np.array:
        """
        Forward supervised learning feature selection.

        Returns
        -------

        """
        pass

    def exhaustive(self) -> np.array:
        """
        Exhaustive supervised learning feature selection.

        Returns
        -------

        """
        pass

    def rfe(self) -> np.array:
        """
        Recursive Feature Elimination (RFE) supervised learning feature selection.

        Selects a subset of relevant features from a broader set of features by removing the redundant
        or irrelevant features, or features which are strongly correlated in the data without much loss of information.

        Parameters
        ----------

        Returns
        -------
        selected_features: pd.DataFrame
            Selected features from the RFE regression.
        """
        pass
