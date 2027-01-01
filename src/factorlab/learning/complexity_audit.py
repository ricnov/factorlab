"""
What did a complex return model learn? An audit for ridge models with many features.

A ridge regression forecast, however many features it has, is a weighted sum of the training
targets: ``f(x) = w(x)' y`` with ``w(x)' = phi(x)' (Phi'Phi + lambda I)^-1 Phi'``, which for more
features than observations and no penalty is ``phi(x)' Phi' (Phi Phi')^-1`` (Nagel 2025, equations 2
and 3). The weights say what the model does with the past, without any reference to performance:
how far back it looks, how much of a stock's forecast is that stock's own history, how many
observations effectively carry the forecast.

Nagel (2025) uses this to take apart the result of Kelly, Malamud & Zhou (2024) that a market-timing
model with 12,000 random Fourier features fitted on 12 months of data beats simple models. With so
short a window the weights are positive, largest on the most recent months and smaller when the
predictors were volatile, for reasons that have nothing to do with returns: random Fourier features
approximate a Gaussian kernel of the distance between predictor vectors, and persistent predictors
are closest to their own recent past. The strategy is then a volatility-timed momentum rule, which
the paper writes down in one line (equation 14) and which earns the complex model's abnormal return
with a higher t-statistic. On artificial returns with reversal instead of momentum the model builds
the same weights and loses money: it did not learn the momentum, it assumed it.

This module makes the three checks available for any ridge-type model of the library:

* ``ridge_forecast_weights`` and ``rff_forecast_weights``: the weights themselves, exact to rounding;
  ``forecast_weight_profile`` summarises them by lag, by own and other assets, and by how many
  observations carry the forecast. ``ridge_effective_parameters`` and ``rff_effective_parameters``
  say how many parameters the penalty leaves free.
* ``volatility_timed_momentum``: the paper's one-line benchmark, and ``complexity_audit``, which
  runs a random-feature ridge model walk-forward on one return series, regresses its timing strategy
  on the benchmark's (does anything remain?), and repeats the exercise on returns to which a
  reversal component was added (``add_reversal``; does the model change its mind?).

A model that passes is not thereby right, and the paper's argument concerns short windows: with a
long history the weights can reach distant periods that resemble the present, which is learning.
The audit tells which of the two a given configuration does.

References (each read at the source):
    - Nagel, S. (2025), "Seemingly Virtuous Complexity in Return Prediction", Becker Friedman
      Institute Working Paper 2025-104 (August 2025). Sections I to III and the tables were read in
      the text of the paper; the appendices were not. In equation 14 as printed the sum starts at the
      return being forecast; this module starts it one period earlier, at the last return known.
    - Kelly, B., Malamud, S. & Zhou, K. (2024), "The Virtue of Complexity in Return Prediction",
      Journal of Finance 79(1), 459-503 (the model under audit; the library's implementation is
      ``factorlab.learning.RandomFourierFeaturesRidge``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "add_reversal",
    "complexity_audit",
    "forecast_weight_profile",
    "rff_effective_parameters",
    "rff_forecast_weights",
    "ridge_effective_parameters",
    "ridge_forecast_weights",
    "volatility_timed_momentum",
]


def ridge_forecast_weights(
    train_features: np.ndarray,
    query_features: np.ndarray,
    penalty: float = 0.0,
    fit_intercept: bool = False,
) -> np.ndarray:
    """
    Weights ``W`` such that the ridge forecasts of the query rows are ``W @ y`` for any targets ``y``.

    ``train_features`` is ``n x p``, ``query_features`` ``m x p``; the result is ``m x n``. With
    ``penalty = 0`` the minimum-norm ("ridgeless") solution is used, which interpolates the training
    targets when ``p > n``. With ``fit_intercept`` the intercept is the mean of the targets and the
    slope is fitted to their deviations from it, features not centred, as
    ``RandomFourierFeaturesRidge`` does.
    """
    phi = np.asarray(train_features, dtype=float)
    query = np.asarray(query_features, dtype=float)
    if phi.ndim != 2 or query.ndim != 2 or phi.shape[1] != query.shape[1]:
        raise ValueError("train_features and query_features must be two-dimensional with the same number of columns.")
    if not np.isfinite(float(penalty)) or float(penalty) < 0.0:
        raise ValueError("penalty must be finite and not negative.")
    n, p = phi.shape
    if n == 0:
        raise ValueError("train_features has no rows.")
    if float(penalty) == 0.0:
        weights = query @ np.linalg.pinv(phi)
    elif p <= n:
        weights = np.linalg.solve(phi.T @ phi + float(penalty) * np.eye(p), query.T).T @ phi.T
    else:
        weights = np.linalg.solve(phi @ phi.T + float(penalty) * np.eye(n), phi @ query.T).T
    if fit_intercept:
        weights = weights + (1.0 - weights.sum(axis=1, keepdims=True)) / n
    return weights


def rff_forecast_weights(model: Any, train: pd.DataFrame, query: pd.DataFrame) -> pd.DataFrame:
    """
    Weights of a fitted ``RandomFourierFeaturesRidge`` on the targets it was trained on.

    ``train`` is the frame the model was fitted on; ``query`` holds the rows to explain. The result
    has one row per query row with complete features and one column per training row the model used,
    and ``weights @ y_train`` reproduces ``model.predict(query)`` to rounding.
    """
    if getattr(model, "coef_", None) is None or getattr(model, "weights_omega_", None) is None:
        raise ValueError("the model must be fitted.")
    cols = list(model.feature_cols)
    x_train = train[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    y_train = train[model.target_col].astype(float).replace([np.inf, -np.inf], np.nan)
    used = y_train.notna() & x_train.notna().all(axis=1)
    x_query = query[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    complete = x_query.notna().all(axis=1)
    phi_train = model._rff_map((x_train.loc[used].to_numpy() - model.x_mean_[None, :]) / model.x_std_[None, :])
    phi_query = model._rff_map((x_query.loc[complete].to_numpy() - model.x_mean_[None, :]) / model.x_std_[None, :])
    penalty = float(model.shrinkage) * float(used.sum())
    weights = ridge_forecast_weights(phi_train, phi_query, penalty=penalty, fit_intercept=bool(model.fit_intercept))
    return pd.DataFrame(weights, index=query.index[complete.to_numpy()], columns=train.index[used.to_numpy()])


def ridge_effective_parameters(train_features: np.ndarray, penalty: float = 0.0) -> float:
    """
    Number of parameters a ridge fit is free to use: the trace of its hat matrix,
    ``sum_j s_j^2 / (s_j^2 + penalty)`` over the singular values ``s_j`` of the features.

    It is the number of features (or of observations, if fewer) without a penalty and falls towards
    zero as the penalty grows; a model with 128 features and one effective parameter is a smoother,
    not a complex model.
    """
    phi = np.asarray(train_features, dtype=float)
    if phi.ndim != 2 or phi.shape[0] == 0:
        raise ValueError("train_features must be two-dimensional with at least one row.")
    if not np.isfinite(float(penalty)) or float(penalty) < 0.0:
        raise ValueError("penalty must be finite and not negative.")
    gram = phi.T @ phi if phi.shape[1] <= phi.shape[0] else phi @ phi.T
    values = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    values = values[values > 1e-12 * max(float(values.max()), 1e-300)]
    return float(np.sum(values / (values + float(penalty))))


def rff_effective_parameters(model: Any, train: pd.DataFrame) -> float:
    """Effective number of parameters of a fitted ``RandomFourierFeaturesRidge`` on the frame it was fitted on."""
    if getattr(model, "coef_", None) is None or getattr(model, "weights_omega_", None) is None:
        raise ValueError("the model must be fitted.")
    cols = list(model.feature_cols)
    x_train = train[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    y_train = train[model.target_col].astype(float).replace([np.inf, -np.inf], np.nan)
    used = (y_train.notna() & x_train.notna().all(axis=1)).to_numpy()
    phi = model._rff_map((x_train.to_numpy()[used] - model.x_mean_[None, :]) / model.x_std_[None, :])
    return ridge_effective_parameters(phi, float(model.shrinkage) * float(used.sum()))


def _dates_and_assets(index: pd.Index) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if isinstance(index, pd.MultiIndex):
        return index.get_level_values(0).to_numpy(), index.get_level_values(1).to_numpy()
    return index.to_numpy(), None


def forecast_weight_profile(weights: pd.DataFrame, recent: int = 3) -> Dict[str, Any]:
    """
    What the forecasts rest on, read from their weights on the training targets.

    ``weights`` has one row per forecast and one column per training observation, both indexed by
    date or by (date, asset), as returned by ``rff_forecast_weights``. Lags are counted in training
    dates before the forecast's date: lag 1 is the latest training date before it.

    Returns a dict with

    - ``by_lag``: per lag, the mean over forecasts of the sum of the weights (``weight``) and of
      their absolute values (``abs_weight``), and the cumulative share of the absolute weight;
    - ``recent_share``: share of the absolute weight on the latest ``recent`` lags;
    - ``mean_lag``: the average lag, weighted by absolute weight;
    - ``total_weight``: per forecast, the sum of its weights (a forecast is this multiple of a
      weighted average of past targets);
    - ``effective_observations``: per forecast, ``(sum |w|)^2 / sum w^2``, the number of training
      observations that carry it;
    - ``own_share`` (panels only): share of the absolute weight on the same asset's own past;
      ``own_share_if_uniform`` is what equal weights on all training rows would give.
    """
    if weights.shape[0] == 0 or weights.shape[1] == 0:
        raise ValueError("weights is empty.")
    q_dates, q_assets = _dates_and_assets(weights.index)
    t_dates, t_assets = _dates_and_assets(weights.columns)
    w = weights.to_numpy(dtype=float)
    absw = np.abs(w)
    calendar = np.unique(t_dates)
    position = np.searchsorted(calendar, t_dates)                       # training date -> its rank
    before = np.searchsorted(calendar, q_dates, side="left")            # number of training dates before each forecast
    lag = before[:, None] - position[None, :]                           # 1 = the latest training date before the forecast
    usable = lag >= 1
    max_lag = int(lag[usable].max()) if usable.any() else 0
    signed = np.zeros(max_lag + 1)
    absolute = np.zeros(max_lag + 1)
    if max_lag:
        flat = np.where(usable, lag, 0).ravel()
        signed = np.bincount(flat, weights=np.where(usable, w, 0.0).ravel(), minlength=max_lag + 1)
        absolute = np.bincount(flat, weights=np.where(usable, absw, 0.0).ravel(), minlength=max_lag + 1)
    n_forecasts = w.shape[0]
    total_abs = float(absolute[1:].sum())
    by_lag = pd.DataFrame({"weight": signed[1:] / n_forecasts, "abs_weight": absolute[1:] / n_forecasts},
                          index=pd.RangeIndex(1, max_lag + 1, name="lag"))
    by_lag["cumulative_share"] = by_lag["abs_weight"].cumsum() / by_lag["abs_weight"].sum() if total_abs > 0 else np.nan
    out: Dict[str, Any] = {
        "by_lag": by_lag,
        "recent_share": float(absolute[1:recent + 1].sum() / total_abs) if total_abs > 0 else np.nan,
        "mean_lag": float((absolute[1:] * np.arange(1, max_lag + 1)).sum() / total_abs) if total_abs > 0 else np.nan,
        "total_weight": pd.Series(w.sum(axis=1), index=weights.index, name="total_weight"),
        "effective_observations": pd.Series(absw.sum(axis=1) ** 2 / np.maximum((w ** 2).sum(axis=1), 1e-300), index=weights.index,
                                            name="effective_observations"),
        "weight_outside_the_past": float(absw[~usable].sum() / absw.sum()) if absw.sum() > 0 else 0.0,
    }
    if q_assets is not None and t_assets is not None:
        same = q_assets[:, None] == t_assets[None, :]
        out["own_share"] = float(absw[same].sum() / absw.sum()) if absw.sum() > 0 else np.nan
        out["own_share_if_uniform"] = float(same.mean())
    return out


def volatility_timed_momentum(
    returns: pd.Series,
    predictors: pd.DataFrame,
    window: int = 12,
    scale: float = 0.05,
) -> pd.Series:
    """
    Nagel's (2025, equation 14) stand-in for a high-complexity timing model.

    The forecast made at ``t`` for the next period is

        scale / mean_var_x * sum_{k=0}^{window-1} (window - k) / (window (window + 1) / 2) * r_{t-k},

    a momentum signal with linearly declining weights on the last ``window`` returns, divided by the
    average variance of the predictors over the dates on which those returns were forecast (the
    predictor rows ``t - window`` to ``t - 1``). The result is indexed like ``returns`` and dated at
    the time it is made, ``t``: trade it against the return of ``t + 1``. ``scale`` only sets the
    size of the position (0.05 in the paper) and changes no t-statistic.
    """
    window = int(window)
    if window < 2:
        raise ValueError("window must be at least 2.")
    r = pd.Series(returns, dtype=float)
    x = predictors.reindex(r.index).astype(float)
    decline = np.arange(1, window + 1, dtype=float) / (window * (window + 1) / 2.0)        # oldest first, newest heaviest
    momentum = r.rolling(window).apply(lambda v: float(v @ decline), raw=True)
    variance = x.shift(1).rolling(window).var(ddof=1).mean(axis=1)
    out = float(scale) * momentum / variance.where(variance > 0.0)
    return out.rename("volatility_timed_momentum")


def add_reversal(
    returns: pd.Series,
    theta: Sequence[float] = (0.2, 0.2),
    innovation_std: Optional[float] = None,
    random_state: int = 0,
) -> pd.Series:
    """
    Returns with a reversal component added: ``r_t + xi_t - theta_1 xi_{t-1} - theta_2 xi_{t-2}``.

    Nagel's (2025, equation 15) placebo, with his ``theta = (0.2, 0.2)``. He draws ``xi`` with
    variance 0.01 for monthly index returns, about twice their standard deviation;
    ``innovation_std=None`` keeps that proportion for any series (twice the standard deviation of
    ``returns``). A model that learns from the data must treat this series differently from the
    original, whose short-run autocorrelation has the opposite sign.
    """
    r = pd.Series(returns, dtype=float)
    theta = tuple(float(v) for v in theta)
    std = 2.0 * float(r.std(ddof=1)) if innovation_std is None else float(innovation_std)
    if not np.isfinite(std) or std <= 0.0:
        raise ValueError("innovation_std must be positive.")
    xi = np.random.default_rng(int(random_state)).standard_normal(len(r) + len(theta)) * std
    extra = xi[len(theta):].copy()
    for j, coefficient in enumerate(theta, start=1):
        extra -= coefficient * xi[len(theta) - j:len(xi) - j]
    return (r + extra).rename(r.name)


def _rff_features(x: np.ndarray, omega: np.ndarray) -> np.ndarray:
    projection = x @ omega
    return np.hstack([np.cos(projection), np.sin(projection)]) / np.sqrt(omega.shape[1])


def _timing_weights(x: np.ndarray, window: int, n_features: int, gamma: float, penalty: float, seeds: Sequence[int],
                    standardize: bool) -> np.ndarray:
    """Row t: weights of the forecast made at t on the returns of t, t-1, ..., t-window+1 (newest first), averaged over seeds."""
    n, k = x.shape
    out = np.full((n, window), np.nan)
    draws = [np.random.default_rng(int(s)).standard_normal((k, max(int(n_features) // 2, 1))) * float(gamma) for s in seeds]
    for t in range(window, n):
        block = x[t - window:t + 1]                                     # rows t-window .. t; the last one is the query
        if not np.isfinite(block).all():
            continue
        if standardize:
            mean, std = block[:-1].mean(axis=0), block[:-1].std(axis=0, ddof=1)
            block = (block - mean) / np.where(std > 1e-12, std, 1.0)
        total = np.zeros(window)
        for omega in draws:
            z = _rff_features(block, omega)
            total += ridge_forecast_weights(z[:-1], z[-1:], penalty=penalty)[0]
        out[t] = (total / len(draws))[::-1]                             # predictor row t-1 forecast the return of t: newest first
    return out


def complexity_audit(
    returns: pd.Series,
    predictors: pd.DataFrame,
    window: int = 12,
    n_features: int = 2000,
    gamma: float = 2.0,
    penalty: float = 0.0,
    seeds: Union[int, Sequence[int]] = 10,
    standardize: bool = False,
    market: Optional[pd.Series] = None,
    own_return_predictor: Optional[str] = None,
    ann_factor: int = 12,
    placebo_draws: int = 20,
    random_state: int = 0,
) -> Dict[str, Any]:
    """
    Audit of a random-feature ridge timing model on one return series, after Nagel (2025).

    At each date the model is fitted on the last ``window`` pairs (predictors at ``s - 1``, return at
    ``s``) and forecasts the next return; the position is the forecast. Three questions are answered:

    1. **What are the weights?** The forecast is a weighted sum of the last ``window`` returns;
       ``weights_by_lag`` gives the average weight on each, ``weight_vs_predictor_variance`` the
       correlation over time of the sum of the weights with the inverse of the predictors' average
       variance in the window (the "volatility timing").
    2. **Does anything remain after the one-line benchmark?** ``spanning`` holds the alpha of the
       model's strategy on the market alone and on the market plus the volatility-timed momentum
       strategy, with Newey-West t-statistics, and the same for the benchmark on the market.
    3. **Does the model change its mind when the data change sign?** ``placebo`` repeats 1 and 2 on
       returns with an added reversal (``add_reversal``), ``placebo_draws`` times, and reports the
       alpha the model then earns and the correlation of its weights by lag with those on the real
       returns. The weights of a ridge forecast depend on the predictors alone, so they can change
       only through a predictor built from the returns themselves (``own_return_predictor``); with
       none, they are the same by construction and the placebo shows what that costs.

    Parameters
    ----------
    returns : pd.Series
        Excess returns of the asset to time, one per period.
    predictors : pd.DataFrame
        Predictors known at each date (the row of ``t`` forecasts the return of ``t + 1``).
    window : int
        Training window in periods (12 in the paper's main case).
    n_features : int
        Number of random Fourier features (cosine and sine pairs of ``n_features / 2`` projections).
    gamma : float
        Scale of the random projections; the features approximate the kernel
        ``exp(-gamma^2 |x - x'|^2 / 2)``.
    penalty : float
        Ridge penalty; ``0`` is the ridgeless case the paper studies.
    seeds : int or sequence of int
        Random feature draws; weights and forecasts are averaged over them before any statistic.
    standardize : bool
        Standardize the predictors within each training window before the feature map.
    market : pd.Series, optional
        Market excess return for the spanning regressions. Default: ``returns`` itself.
    own_return_predictor : str, optional
        Column of ``predictors`` that holds the return of the same date (the "lagged return" predictor
        of the next period's forecast). It is rebuilt from the artificial returns in the placebo.
    ann_factor : int
        Periods per year, for annualised alphas.

    Returns
    -------
    dict
        ``forecasts`` (model and benchmark, dated when made), ``strategy_returns``, ``weights``
        (dates x lags), ``weights_by_lag``, ``weight_vs_predictor_variance``,
        ``forecast_correlation``, ``spanning`` (table with ``alpha_ann``, ``alpha_t``, ``r2``),
        ``placebo`` (``alpha_ann``, ``alpha_t``, ``share_negative_alpha``, ``benchmark_alpha_t``,
        ``weights_by_lag_correlation``, ``draws``) and ``verdict`` (four yes/no readings).
    """
    from factorlab.research.factor_zoo import spanning_alpha

    window = int(window)
    if window < 3:
        raise ValueError("window must be at least 3.")
    r = pd.Series(returns, dtype=float)
    x_frame = predictors.reindex(r.index).astype(float)
    seed_list = list(range(int(seeds))) if np.isscalar(seeds) else [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("at least one seed is needed.")
    market_series = r if market is None else pd.Series(market, dtype=float).reindex(r.index)
    if own_return_predictor is not None and own_return_predictor not in x_frame.columns:
        raise ValueError(f"own_return_predictor {own_return_predictor!r} is not a column of predictors.")
    lag_names = [f"lag_{k}" for k in range(1, window + 1)]              # lag 1 = the return of the date the forecast is made

    def run(series: pd.Series, frame: pd.DataFrame, weights: np.ndarray, mkt: pd.Series) -> Dict[str, Any]:
        values = series.to_numpy()
        stacked = np.column_stack([np.roll(values, k) for k in range(window)])      # column k: the return k periods before t
        stacked[:window - 1] = np.nan
        forecast = pd.Series(np.einsum("ij,ij->i", weights, stacked), index=series.index, name="model")
        benchmark = volatility_timed_momentum(series, frame, window=window)
        made = pd.DataFrame({"model": forecast, "benchmark": benchmark})
        strategies = made.shift(1).mul(series, axis=0).dropna(how="any")           # position decided the period before
        mkt = mkt.reindex(strategies.index).rename("market")
        rows = {
            "model on market": spanning_alpha(strategies["model"], mkt.to_frame(), ann_factor=ann_factor),
            "benchmark on market": spanning_alpha(strategies["benchmark"], mkt.to_frame(), ann_factor=ann_factor),
            "model on market and benchmark": spanning_alpha(strategies["model"], pd.concat([mkt, strategies["benchmark"]], axis=1), ann_factor=ann_factor),
            "benchmark on market and model": spanning_alpha(strategies["benchmark"], pd.concat([mkt, strategies["model"]], axis=1), ann_factor=ann_factor),
        }
        return {"forecasts": made, "strategy_returns": strategies, "spanning": pd.DataFrame(rows).T,
                "forecast_correlation": float(made["model"].corr(made["benchmark"]))}

    weights = _timing_weights(x_frame.to_numpy(), window, n_features, gamma, float(penalty), seed_list, bool(standardize))
    real = run(r, x_frame, weights, market_series)
    weight_table = pd.DataFrame(weights, index=r.index, columns=lag_names)
    by_lag = weight_table.mean()
    variance = x_frame.shift(1).rolling(window).var(ddof=1).mean(axis=1)
    total = weight_table.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        inverse = 1.0 / variance.where(variance > 0.0)
    link = float(total.corr(inverse))

    # The weights of a ridge forecast depend on the predictors alone. On the placebo returns they can only change
    # through a predictor that is itself built from the returns (the lagged return, in the paper), which is rebuilt.
    placebo_alpha, placebo_t, placebo_bench_t, weight_corr = [], [], [], []
    for draw in range(int(placebo_draws)):
        artificial = add_reversal(r, random_state=int(random_state) + draw)
        frame, placebo_weights = x_frame, weights
        if own_return_predictor is not None:
            frame = x_frame.copy()
            frame[own_return_predictor] = artificial
            placebo_weights = _timing_weights(frame.to_numpy(), window, n_features, gamma, float(penalty), seed_list, bool(standardize))
            weight_corr.append(float(np.corrcoef(by_lag.to_numpy(), np.nanmean(placebo_weights, axis=0))[0, 1]))
        outcome = run(artificial, frame, placebo_weights, artificial)
        placebo_alpha.append(outcome["spanning"].loc["model on market", "alpha_ann"])
        placebo_t.append(outcome["spanning"].loc["model on market", "alpha_t"])
        placebo_bench_t.append(outcome["spanning"].loc["benchmark on market", "alpha_t"])
    placebo = {
        "alpha_ann": float(np.nanmean(placebo_alpha)) if placebo_alpha else np.nan,
        "alpha_t": float(np.nanmean(placebo_t)) if placebo_t else np.nan,
        "share_negative_alpha": float(np.mean(np.asarray(placebo_alpha) < 0.0)) if placebo_alpha else np.nan,
        "benchmark_alpha_t": float(np.nanmean(placebo_bench_t)) if placebo_bench_t else np.nan,
        "weights_by_lag_correlation": float(np.mean(weight_corr)) if weight_corr else 1.0,
        "draws": int(placebo_draws),
    }
    spanning = real["spanning"]
    after = spanning.loc["model on market and benchmark"]
    verdict = {
        "weights_sit_on_the_latest_returns": bool(by_lag.iloc[0] == by_lag.max() and by_lag.iloc[0] > 0.0
                                                  and by_lag.abs().iloc[:3].sum() > 0.5 * by_lag.abs().sum()),
        "weight_follows_inverse_predictor_variance": bool(link > 0.5),
        "alpha_survives_the_benchmark": bool(np.isfinite(after["alpha_t"]) and after["alpha_t"] > 1.96),
        "loses_on_reversal_data": bool(placebo["share_negative_alpha"] > 0.5) if placebo_alpha else None,
    }
    return {
        "forecasts": real["forecasts"], "strategy_returns": real["strategy_returns"], "weights": weight_table, "weights_by_lag": by_lag,
        "weight_vs_predictor_variance": link, "forecast_correlation": real["forecast_correlation"], "spanning": spanning,
        "placebo": placebo, "verdict": verdict,
    }
