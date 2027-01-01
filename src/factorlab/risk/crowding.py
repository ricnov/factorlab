"""
How crowded a stock is among hedge-fund-like managers, as a style exposure for the factor risk model.

Managers who follow similar ideas own the same stocks, and when some of them have to sell, those stocks fall together
whatever their size, value or momentum. Brown, Howard and Lundblad (2022) measure the crowding of a stock by the days of
trading its hedge fund holders would need to sell everything. They find that the return of crowded over uncrowded stocks is
distinct from the usual risk factors, and that the funds most exposed to it lose more when the industry is in distress.
:func:`fund_crowding` computes this measure from Form 13F, with the managers that behave like hedge funds in place of a
commercial list (:mod:`factorlab.data.sources.sec_13f`).

It is not one of the default styles. Join it to the panel and name it::

    panel = panel.join(fund_ownership_panel(panel.index, fund_ownership_table(books)))      # from the SEC, see the module above
    panel = panel.join(fund_crowding(panel))
    model = FactorRiskModel(style_factors=styles + ["fund_crowding"], **settings).fit(panel)

References
----------
* Brown, G., Howard, P. and Lundblad, C. (2022), "Crowded Trades and Tail Risk", Review of Financial Studies 35(7),
  3231-3271.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.risk.characteristics import _Grid, _window_sum

CROWDING_FACTOR = "crowding_comomentum"

__all__ = [
    "fund_crowding",
    "CROWDING_FACTOR",
    "factor_comomentum",
    "CrowdingConditionedRiskModel",
]


def fund_crowding(
    panel: pd.DataFrame,
    ownership_col: str = "fund_ownership",
    cap_col: str = "mkt_cap",
    dollar_volume_col: str = "dollar_volume",
    window: int = 63,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """
    Log of the days of trading that the focused managers' holdings amount to.

    ``log(ownership * capitalization / mean dollar volume of the last window bars)``: 0 is one day of the stock's whole volume.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)``.
    ownership_col : str
        Share of the company the managers hold, as known on the day
        (:func:`~factorlab.data.sources.sec_13f.fund_ownership_panel`).
    cap_col, dollar_volume_col : str
        Market capitalization, and value traded on the day in the same currency.
    window, min_periods : int
        Bars of the mean volume, and fewest of them with a volume (default: two thirds).

    Returns
    -------
    pd.Series
        ``"fund_crowding"`` on the panel's index. Missing where nobody holds the stock, where one of the inputs is missing, and
        before ``min_periods`` bars. Each value uses data up to its own day only.

    Notes
    -----
    On the S&P 500 from 2016 to 2026, against a model with twelve industries and eighteen styles, this was the only one of four
    candidates (with short interest, and exposures to artificial intelligence and to China read from annual reports) that did
    better than every one of its placebos: see ``docs/ownership_factors.md``, section 5.
    """
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
        raise TypeError("panel must be a DataFrame indexed by (date, asset).")
    if panel.index.has_duplicates:
        raise ValueError("panel has duplicate (date, asset) rows.")
    for column in (ownership_col, cap_col, dollar_volume_col):
        if column not in panel.columns:
            raise ValueError(f"panel has no '{column}' column.")
    window = int(window)
    need = -(-2 * window // 3) if min_periods is None else int(min_periods)
    if window < 1 or not 1 <= need <= window:
        raise ValueError("window must be >= 1 and min_periods between 1 and window.")

    grid = _Grid(panel.index)
    held, cap, traded = (grid.wide(panel[c]) for c in (ownership_col, cap_col, dollar_volume_col))
    seen = np.isfinite(traded) & (traded >= 0.0)
    count = _window_sum(seen.astype(float), window)
    with np.errstate(divide="ignore", invalid="ignore"):
        usual = np.where(count >= need, _window_sum(np.where(seen, traded, 0.0), window) / count, np.nan)
        days = held * cap / usual
        out = np.where(np.isfinite(days) & (days > 0.0), np.log(np.where(days > 0.0, days, 1.0)), np.nan)
    return pd.Series(out[grid.di, grid.ai], index=panel.index, name="fund_crowding")


def _to_wide_table(data: Union[pd.DataFrame, pd.Series], label: str) -> pd.DataFrame:
    """Coerce a wide (dates x assets) DataFrame or (date, asset) MultiIndex Series into sorted wide form."""
    if isinstance(data, pd.Series) and isinstance(data.index, pd.MultiIndex) and data.index.nlevels == 2:
        wide = data.unstack()
    elif isinstance(data, pd.DataFrame) and not isinstance(data.index, pd.MultiIndex):
        wide = data.copy()
    else:
        raise TypeError(f"{label} must be a wide DataFrame (dates x assets) or a Series indexed by (date, asset).")
    if wide.index.has_duplicates or wide.columns.has_duplicates:
        raise ValueError(f"{label} contains duplicate dates or asset columns.")
    return wide.sort_index()


def _mean_offdiag_corr(block: np.ndarray, min_periods: int) -> float:
    """
    Mean pairwise Pearson correlation across columns of ``block`` (W x m) with at least ``min_periods`` observations.
    """
    if block.ndim != 2 or block.shape[1] < 2:
        return np.nan
    finite = np.isfinite(block)
    counts = finite.sum(axis=0)
    keep = counts >= int(min_periods)
    if int(keep.sum()) < 2:
        return np.nan
    sub = block[:, keep]
    fin = finite[:, keep]
    cnt = counts[keep].astype(float)
    means = np.where(fin, sub, 0.0).sum(axis=0) / cnt
    centered = np.where(fin, sub - means[None, :], 0.0)
    norms = np.sqrt((centered ** 2).sum(axis=0))
    live = norms > 1e-12
    m = int(live.sum())
    if m < 2:
        return np.nan
    unit = centered[:, live] / norms[live][None, :]
    # Exact sum_{i != j} u_i' u_j / (m * (m - 1)) on shared zero-imputed standardized residuals
    sum_vec = unit.sum(axis=1)
    mean_corr = float((float(sum_vec @ sum_vec) - float(m)) / float(m * (m - 1)))
    return float(np.clip(mean_corr, -1.0, 1.0))


def factor_comomentum(
    returns: Union[pd.DataFrame, pd.Series],
    signal: Union[pd.DataFrame, pd.Series],
    window: int = 63,
    min_periods: Optional[int] = 42,
    quantile: float = 0.20,
    market_neutral_residuals: bool = True,
    z_window: int = 252,
) -> pd.DataFrame:
    """
    Lou & Polk (2022, *Review of Financial Studies* 35(7)) causal arbitrage crowding comomentum.

    Measures the average abnormal return correlation within the top-``quantile`` (long) and
    bottom-``quantile`` (short) signal cohorts formed strictly prior to the trailing correlation
    window (using the latest signal known at or before ``t - window``), preventing any lookahead
    between cohort selection and in-window realized correlation.

    Parameters
    ----------
    returns : pd.DataFrame or pd.Series
        Asset returns as wide ``dates x assets`` DataFrame or ``(date, asset)`` Series.
    signal : pd.DataFrame or pd.Series
        Cross-sectional factor or composite alpha signal as wide ``dates x assets`` or ``(date, asset)`` Series.
    window : int, default 63
        Trailing return correlation window in bars.
    min_periods : int, optional, default 42
        Minimum finite return observations required within ``window`` for an asset to enter the cohort.
    quantile : float, default 0.20
        Tail fraction in ``(0, 0.5]`` defining the long and short arbitrage cohorts.
    market_neutral_residuals : bool, default True
        When True, removes each asset's in-window beta to the equal-weighted cross-sectional market return
        before computing pairwise cohort correlations so market-wide volatility spikes are not conflated
        with factor-specific crowding.
    z_window : int, default 252
        Causal trailing window used to standardize ``comomentum`` into ``comomentum_z``.

    Returns
    -------
    pd.DataFrame
        Indexed by ``returns.index`` with columns ``["comomentum_long", "comomentum_short",
        "comomentum", "comomentum_z"]``.
    """
    win = int(window)
    need = -(-2 * win // 3) if min_periods is None else int(min_periods)
    if win < 3 or not (2 <= need <= win):
        raise ValueError("window must be >= 3 and min_periods in [2, window].")
    q = float(quantile)
    if not (0.0 < q <= 0.5):
        raise ValueError("quantile must lie in (0.0, 0.5].")
    z_win = max(int(z_window), 10)

    ret_wide = _to_wide_table(returns, "returns")
    sig_wide = _to_wide_table(signal, "signal")
    common_assets = ret_wide.columns.intersection(sig_wide.columns)
    if len(common_assets) < 4:
        raise ValueError("returns and signal must share at least 4 assets to compute cohort comomentum.")

    r_df = ret_wide.reindex(columns=common_assets)
    s_df = sig_wide.reindex(columns=common_assets)
    r_mat = r_df.to_numpy(dtype=float)
    s_mat = s_df.to_numpy(dtype=float)
    r_dates = pd.Index(r_df.index)
    s_dates = pd.Index(s_df.index)

    n_t = len(r_dates)
    comom_long = np.full(n_t, np.nan, dtype=float)
    comom_short = np.full(n_t, np.nan, dtype=float)
    comom = np.full(n_t, np.nan, dtype=float)

    for t in range(win - 1, n_t):
        pre_idx = max(0, t - win)
        pre_date = r_dates[pre_idx]
        s_pos = int(s_dates.searchsorted(pre_date, side="right")) - 1
        if s_pos < 0:
            continue
        sig_row = s_mat[s_pos]
        block = r_mat[t - win + 1 : t + 1]  # W x N
        fin_r = np.isfinite(block)
        valid_assets = np.isfinite(sig_row) & (fin_r.sum(axis=0) >= need)
        n_valid = int(valid_assets.sum())
        n_tail = max(2, int(np.floor(q * n_valid)))
        if n_valid < 2 * n_tail:
            continue

        sub_r = block[:, valid_assets].copy()
        sub_fin = fin_r[:, valid_assets]
        sub_sig = sig_row[valid_assets]

        if market_neutral_residuals:
            with np.errstate(divide="ignore", invalid="ignore"):
                row_cnt = sub_fin.sum(axis=1)
                mkt = np.where(row_cnt > 0, np.where(sub_fin, sub_r, 0.0).sum(axis=1) / np.maximum(row_cnt, 1), 0.0)
            mkt_c = mkt - float(np.mean(mkt))
            m_var = float(np.dot(mkt_c, mkt_c))
            if m_var > 1e-16:
                # Per-asset causal window OLS residual against market return
                r_zero = np.where(sub_fin, sub_r, 0.0)
                cnt_a = sub_fin.sum(axis=0).astype(float)
                r_mean = r_zero.sum(axis=0) / cnt_a
                m_on_fin = np.where(sub_fin, mkt[:, None], 0.0)
                m_mean_a = m_on_fin.sum(axis=0) / cnt_a
                mc_a = np.where(sub_fin, mkt[:, None] - m_mean_a[None, :], 0.0)
                rc_a = np.where(sub_fin, sub_r - r_mean[None, :], 0.0)
                denom_a = (mc_a ** 2).sum(axis=0)
                beta_a = np.where(denom_a > 1e-16, (mc_a * rc_a).sum(axis=0) / np.maximum(denom_a, 1e-16), 0.0)
                sub_r = np.where(sub_fin, rc_a - beta_a[None, :] * mc_a, np.nan)

        order = np.argsort(sub_sig, kind="mergesort")
        short_idx = order[:n_tail]
        long_idx = order[-n_tail:]

        c_short = _mean_offdiag_corr(sub_r[:, short_idx], need)
        c_long = _mean_offdiag_corr(sub_r[:, long_idx], need)
        comom_short[t] = c_short
        comom_long[t] = c_long
        if np.isfinite(c_long) and np.isfinite(c_short):
            comom[t] = 0.5 * (c_long + c_short)
        elif np.isfinite(c_long):
            comom[t] = c_long
        elif np.isfinite(c_short):
            comom[t] = c_short

    # Causal rolling z-score of comomentum
    comom_s = pd.Series(comom, index=r_dates)
    min_z = min(max(10, need // 2), z_win)
    roll_mean = comom_s.rolling(z_win, min_periods=min_z).mean()
    roll_std = comom_s.rolling(z_win, min_periods=min_z).std(ddof=1)
    z_vals = ((comom_s - roll_mean) / roll_std.where(roll_std > 1e-12)).clip(-6.0, 6.0)

    return pd.DataFrame(
        {
            "comomentum_long": comom_long,
            "comomentum_short": comom_short,
            "comomentum": comom,
            "comomentum_z": z_vals.to_numpy(dtype=float),
        },
        index=r_dates,
    )


class CrowdingConditionedRiskModel:
    """
    Causal Lou & Polk (2022) crowding-conditioned risk model wrapper.

    Wraps any fitted :class:`~factorlab.risk.FactorRiskModel` (or wrapper such as
    :class:`~factorlab.risk.AlphaAlignedRiskModel`) and dynamically injects a causal crowding
    factor (``"crowding_comomentum"``) oriented along the active cross-sectional signal whenever
    trailing cohort comomentum exceeds ``z_threshold``:

    .. math::
        \\Sigma_t^{\\text{crowd}} = B_t F_t B_t^\\top + D_t + \\kappa_t^{\\text{crowd}}\\, b_{t,\\text{crowd}}\\, b_{t,\\text{crowd}}^\\top,

    where :math:`b_{t,\\text{crowd}}` is normalized so :math:`b_{t,\\text{crowd}}^\\top D_t^{-1} b_{t,\\text{crowd}} = 1`
    and :math:`\\kappa_t^{\\text{crowd}} = \\text{crowding\\_scale} \\cdot \\max(0, z_{t,\\text{comom}} - z_{\\text{threshold}})`.

    Drop-in compatible with :class:`~factorlab.portfolio.optimization.ConstrainedMeanVarianceOptimizer`,
    :class:`~factorlab.portfolio.optimization.GarleanuPedersenOptimizer`, and
    :class:`~factorlab.portfolio.optimization.AgnosticRiskParityOptimizer`.
    """

    def __init__(
        self,
        model: Any,
        signals: Union[pd.DataFrame, pd.Series],
        returns: Optional[Union[pd.DataFrame, pd.Series]] = None,
        scores: bool = True,
        window: int = 63,
        min_periods: int = 42,
        quantile: float = 0.20,
        z_threshold: float = 0.5,
        crowding_scale: float = 0.5,
        market_neutral_residuals: bool = True,
        z_window: int = 252,
    ):
        for attr in ("factor_structure", "dates_", "first_date"):
            if not hasattr(model, attr):
                raise TypeError(f"model must be a fitted FactorRiskModel or wrapper (missing '{attr}').")
        if float(crowding_scale) < 0.0 or not np.isfinite(float(crowding_scale)):
            raise ValueError("crowding_scale must be finite and >= 0.0.")
        if not np.isfinite(float(z_threshold)):
            raise ValueError("z_threshold must be finite.")

        self.model = model
        self.scores = bool(scores)
        self.window = int(window)
        self.min_periods = int(min_periods)
        self.quantile = float(quantile)
        self.z_threshold = float(z_threshold)
        self.crowding_scale = float(crowding_scale)
        self.market_neutral_residuals = bool(market_neutral_residuals)
        self.z_window = int(z_window)

        self._signals = _to_wide_table(signals, "signals")
        if returns is None:
            inner = model
            while not hasattr(inner, "specific_returns_") and hasattr(inner, "model"):
                inner = inner.model
            own_ret = getattr(inner, "specific_returns_", None)
            if own_ret is None:
                raise ValueError("returns was not provided and wrapped model has no specific_returns_.")
            ret_wide = _to_wide_table(own_ret, "returns")
        else:
            ret_wide = _to_wide_table(returns, "returns")

        if not self._signals.columns.isin(pd.Index(getattr(model, "assets_", ret_wide.columns))).any():
            raise ValueError("signals shares no asset columns with the wrapped risk model.")

        self.comomentum_: pd.DataFrame = factor_comomentum(
            ret_wide,
            self._signals,
            window=self.window,
            min_periods=self.min_periods,
            quantile=self.quantile,
            market_neutral_residuals=self.market_neutral_residuals,
            z_window=self.z_window,
        )
        z_s = self.comomentum_["comomentum_z"].fillna(-np.inf)
        raw_comom = self.comomentum_["comomentum"].fillna(0.0)
        # Positive excess comomentum z-score above threshold (also responds directly when raw comomentum > 0 and z is warming up)
        excess_z = np.maximum(0.0, np.where(np.isfinite(z_s), z_s - self.z_threshold, 0.0))
        raw_boost = np.where(~np.isfinite(self.comomentum_["comomentum_z"]) & (raw_comom > 0.25), 2.0 * (raw_comom - 0.25), 0.0)
        self.crowding_variance_: pd.Series = pd.Series(
            self.crowding_scale * (excess_z + raw_boost),
            index=self.comomentum_.index,
            name="crowding_variance",
        )

    @property
    def ann_factor(self) -> Any:
        return self.model.ann_factor

    @property
    def dates_(self) -> pd.Index:
        return self.model.dates_

    @property
    def assets_(self) -> pd.Index:
        return self.model.assets_

    def _crowding_factor_name(self, base_cols: Sequence[Any]) -> str:
        name, k = CROWDING_FACTOR, 2
        col_set = {str(c) for c in base_cols}
        while name in col_set:
            name, k = f"{CROWDING_FACTOR}_{k}", k + 1
        return name

    @property
    def factors_(self) -> list[str]:
        base = list(getattr(self.model, "factors_", []))
        return base + [self._crowding_factor_name(base)]

    @property
    def factor_groups_(self) -> Dict[str, list[str]]:
        base_groups = {k: list(v) for k, v in getattr(self.model, "factor_groups_", {}).items()}
        base_cols = list(getattr(self.model, "factors_", []))
        cname = self._crowding_factor_name(base_cols)
        base_groups["crowding"] = base_groups.get("crowding", []) + [cname]
        return base_groups

    def first_date(self) -> Any:
        return self.model.first_date()

    def score_volatility(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Per-bar ``('total', 'specific')`` volatility from the wrapped base model."""
        if hasattr(self.model, "score_volatility"):
            return self.model.score_volatility(date, assets, on_missing=on_missing)
        B, F, dvar = self.model.factor_structure(date, assets, on_missing)
        b, d = B.to_numpy(dtype=float), dvar.to_numpy(dtype=float)
        tot = np.einsum("ij,jk,ik->i", b, F.to_numpy(dtype=float), b) + d
        return pd.DataFrame(np.sqrt(np.column_stack([np.maximum(tot, 0.0), np.maximum(d, 0.0)])), index=B.index, columns=["total", "specific"])

    def _signal_exposure(self, date: Any, assets: pd.Index, dvar: np.ndarray) -> np.ndarray:
        idx = self._signals.index
        key = pd.Timestamp(date) if isinstance(idx, pd.DatetimeIndex) else date
        pos = int(idx.searchsorted(key, side="right")) - 1
        if pos < 0 or len(assets) == 0:
            return np.zeros(len(assets), dtype=float)
        raw = self._signals.iloc[pos].reindex(assets).to_numpy(dtype=float)
        fin = np.isfinite(raw)
        if int(fin.sum()) < 2:
            return np.zeros(len(assets), dtype=float)
        centered = np.where(fin, raw - float(np.mean(raw[fin])), 0.0)
        norm = float(np.linalg.norm(centered))
        if norm <= 1e-12:
            return np.zeros(len(assets), dtype=float)
        # Scale by sqrt(dvar) / norm so b_crowd' D^-1 b_crowd == 1.0 (consistent per-bar variance units)
        return (centered / norm) * np.sqrt(np.maximum(dvar, 1e-16))

    def _kappa_at(self, date: Any) -> float:
        idx = self.crowding_variance_.index
        key = pd.Timestamp(date) if isinstance(idx, pd.DatetimeIndex) else date
        pos = int(idx.searchsorted(key, side="right")) - 1
        if pos < 0:
            return 0.0
        val = float(self.crowding_variance_.iloc[pos])
        return val if np.isfinite(val) and val > 0.0 else 0.0

    def factor_structure(
        self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Return ``(B_aug, F_aug, dvar)`` as of ``date`` including the causal ``'crowding_comomentum'`` factor."""
        B, F, dvar = self.model.factor_structure(date, assets, on_missing)
        kappa = self._kappa_at(date)
        d = dvar.to_numpy(dtype=float)
        y = self._signal_exposure(date, B.index, d) if len(B) else np.zeros(0, dtype=float)
        cname = self._crowding_factor_name(B.columns)
        B_aug = B.assign(**{cname: y})
        f_np = F.to_numpy(dtype=float)
        wide_f = np.zeros((f_np.shape[0] + 1, f_np.shape[0] + 1), dtype=float)
        wide_f[:-1, :-1] = f_np
        wide_f[-1, -1] = kappa
        F_aug = pd.DataFrame(wide_f, index=B_aug.columns, columns=B_aug.columns)
        return B_aug, F_aug, dvar

    def exposures(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        return self.factor_structure(date, assets, on_missing)[0]

    def covariance(self, date: Any, assets: Optional[Sequence[Any]] = None, on_missing: str = "raise") -> pd.DataFrame:
        """Per-bar asset covariance matrix as of ``date`` including crowding-conditioned factor risk."""
        B, F, dvar = self.factor_structure(date, assets, on_missing)
        b = B.to_numpy(dtype=float)
        cov = b @ F.to_numpy(dtype=float) @ b.T
        cov[np.diag_indices_from(cov)] += dvar.to_numpy(dtype=float)
        return pd.DataFrame(0.5 * (cov + cov.T), index=B.index, columns=B.index)

    def decompose(self, weights: pd.Series, date: Any, benchmark: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Decompose portfolio or active risk into base factors, crowding comomentum, and specific variance."""
        h = weights.astype(float)
        if benchmark is not None:
            h = h.sub(benchmark.astype(float), fill_value=0.0)
        h = h[h != 0.0]
        if h.empty:
            raise ValueError("The portfolio has no non-zero weight.")
        B, F, dvar = self.factor_structure(date, list(h.index), "drop")
        uncovered = [a for a in h.index if a not in B.index]
        hv = h.reindex(B.index).to_numpy(dtype=float)
        b, f, dv = B.to_numpy(dtype=float), F.to_numpy(dtype=float), dvar.to_numpy(dtype=float)
        expo = b.T @ hv
        fb = f @ expo
        factor_var = float(expo @ fb)
        spec_var = float(np.sum((hv ** 2) * dv))
        total = factor_var + spec_var
        if total <= 0.0:
            raise ValueError("Predicted variance is zero.")
        factor_contrib = pd.Series(expo * fb / total, index=B.columns, name="factor_contribution")
        asset_contrib = pd.Series(hv * (b @ fb + dv * hv) / total, index=B.index, name="asset_contribution")
        groups = {
            g: float(factor_contrib.reindex([n for n in names if n in factor_contrib.index]).sum())
            for g, names in self.factor_groups_.items()
            if names
        }
        groups["specific"] = spec_var / total
        ann = float(self.ann_factor)
        return {
            "date": pd.Timestamp(date),
            "total_vol": float(np.sqrt(total * ann)),
            "factor_vol": float(np.sqrt(max(factor_var, 0.0) * ann)),
            "specific_vol": float(np.sqrt(spec_var * ann)),
            "specific_share": spec_var / total,
            "exposures": pd.Series(expo, index=B.columns, name="exposure"),
            "factor_contribution": factor_contrib,
            "asset_contribution": asset_contrib,
            "group_contribution": pd.Series(groups, name="group_contribution"),
            "uncovered": uncovered,
        }

