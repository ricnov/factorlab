"""
Dense ``dates x assets`` view of a ``(date, asset)`` panel, and the array helpers the equity factors share.

Every equity factor is a function of a :class:`PanelView` that returns a ``dates x assets`` array. Row ``t`` of
the result may use rows ``<= t`` of the inputs only. Cross-sectional steps (ranks, industry averages, peer
groups) use the assets that are in the universe on that row.
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.data.share_basis import spin_offs_so_far

__all__ = ["PanelView", "window_sum", "rolling_mean", "rolling_std", "lagged", "ratio", "cs_rank", "cs_zscore"]


def window_sum(a: np.ndarray, window: int, skip: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sum of ``a`` over rows ``t - window + 1 .. t - skip`` for every row ``t``, and the number of finite values in it.

    Missing values count as zero in the sum. With ``window=252, skip=21`` on log returns the sum is the log
    return from 252 to 21 bars ago.
    """
    if window <= skip:
        raise ValueError("window must be larger than skip.")
    n_rows = a.shape[0]
    finite = np.isfinite(a)
    zero = np.zeros((1,) + a.shape[1:])
    total = np.concatenate([zero, np.cumsum(np.where(finite, a, 0.0), axis=0)])
    count = np.concatenate([zero, np.cumsum(finite, axis=0, dtype=float)])
    rows = np.arange(n_rows)
    hi = np.clip(rows - skip + 1, 0, n_rows)
    lo = np.clip(rows - window + 1, 0, n_rows)
    return total[hi] - total[lo], count[hi] - count[lo]


def _masked(total: np.ndarray, count: np.ndarray, need: float) -> np.ndarray:
    return np.where(count >= need, total, np.nan)


def rolling_mean(a: np.ndarray, window: int, min_periods: Optional[int] = None, skip: int = 0) -> np.ndarray:
    """Mean over rows ``t - skip - window + 1 .. t - skip``; NaN with fewer than ``min_periods`` finite values."""
    total, count = window_sum(a, window + skip, skip)
    need = window if min_periods is None else min_periods
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count >= max(need, 1), total / count, np.nan)


def rolling_std(a: np.ndarray, window: int, min_periods: Optional[int] = None, skip: int = 0) -> np.ndarray:
    """Sample standard deviation over the same rows as :func:`rolling_mean`."""
    total, count = window_sum(a, window + skip, skip)
    squares, _ = window_sum(a * a, window + skip, skip)
    need = max(window if min_periods is None else min_periods, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (squares - total * total / count) / (count - 1.0)
        return np.where(count >= need, np.sqrt(np.clip(var, 0.0, None)), np.nan)


def lagged(a: np.ndarray, lag: int) -> np.ndarray:
    """``a`` as it was ``lag`` rows earlier (NaN for the first ``lag`` rows)."""
    out = np.full(a.shape, np.nan)
    if 0 < lag < a.shape[0]:
        out[lag:] = a[:-lag]
    elif lag == 0:
        out[:] = a
    return out


def ratio(num: np.ndarray, den: np.ndarray, positive_den: bool = True) -> np.ndarray:
    """``num / den``; NaN where the denominator is missing, zero or (by default) negative."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.isfinite(den) & ((den > 0.0) if positive_den else (den != 0.0))
        return np.where(ok, num / np.where(ok, den, 1.0), np.nan)


def cs_rank(a: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Cross-sectional rank of each row, centred and scaled to ``[-0.5, 0.5]`` (ties get the average rank)."""
    frame = pd.DataFrame(a if mask is None else np.where(mask, a, np.nan))
    rank = frame.rank(axis=1, method="average").to_numpy()
    n = np.isfinite(rank).sum(axis=1, keepdims=True).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1, (rank - (n + 1.0) / 2.0) / n, np.nan)


def cs_zscore(a: np.ndarray, mask: Optional[np.ndarray] = None, clip: Optional[float] = 3.0) -> np.ndarray:
    """Cross-sectional z-score of each row (pre-winsorized at median +/- 5 * 1.4826 * MAD), clipped at ``clip``."""
    x = a if mask is None else np.where(mask, a, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(x - med), axis=1, keepdims=True)
        robust_scale = 1.4826 * mad
        has_mad = np.isfinite(robust_scale) & (robust_scale > 0.0)
        xw = np.where(
            has_mad,
            np.clip(x, med - 5.0 * robust_scale, med + 5.0 * robust_scale),
            x,
        )
        mean = np.nanmean(xw, axis=1, keepdims=True)
        std = np.nanstd(xw, axis=1, ddof=1, keepdims=True)
        z = (xw - mean) / np.where(std > 0.0, std, np.nan)
    return z if clip is None else np.clip(z, -clip, clip)


#: Industry labels read as financial companies when a panel has no SIC code (or missing SIC).
FINANCIAL_LABELS = frozenset(
    {
        "money",
        "finance",
        "financial",
        "financials",
        "financial services",
        "diversified financials",
        "capital markets",
        "consumer finance",
        "banks",
        "banking",
        "insurance",
        "real estate",
        "realestate",
        "fin",
        "insur",
        "rlest",
    }
)


class PanelView:
    """
    Cached ``dates x assets`` arrays of a ``(date, asset)`` panel.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)``. Rows need not be sorted, and an asset may lack rows on some dates.
    price_col : str
        Total-return price (adjusted for splits and dividends).
    return_col : str, optional
        Simple daily returns; default ``price[t] / price[t - 1] - 1`` between consecutive dates of the panel.
    universe_col : str, optional
        Boolean column of the assets that count on each date (for example ``in_universe``). Default: every
        row with a price.
    cap_col, industry_col : str
        Market capitalization (weights of the market and industry returns) and industry label. Both are
        optional: without capitalizations the averages are equal-weighted, without industries the
        industry factors raise.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        price_col: str = "close",
        return_col: Optional[str] = None,
        universe_col: Optional[str] = None,
        cap_col: str = "mkt_cap",
        industry_col: str = "industry",
    ):
        if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels != 2:
            raise ValueError("panel must be indexed by a two-level (date, asset) MultiIndex.")
        if panel.index.has_duplicates:
            raise ValueError("panel has duplicate (date, asset) rows.")
        self.panel = panel
        self.price_col, self.return_col = price_col, return_col
        self.universe_col, self.cap_col, self.industry_col = universe_col, cap_col, industry_col
        date_codes, dates = pd.factorize(panel.index.get_level_values(0), sort=True)
        asset_codes, assets = pd.factorize(panel.index.get_level_values(1), sort=True)
        self.dates, self.assets = pd.Index(dates, name=panel.index.names[0]), pd.Index(assets, name=panel.index.names[1])
        self._rows, self._cols = date_codes, asset_codes
        self.shape = (len(self.dates), len(self.assets))
        self._cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ raw columns
    def has(self, *columns: str) -> bool:
        return all(c in self.panel.columns for c in columns)

    def wide(self, column: str) -> np.ndarray:
        """The column as a float ``dates x assets`` array (NaN where the panel has no row)."""
        if column not in self._cache:
            if column not in self.panel.columns:
                raise KeyError(f"The panel has no column '{column}'.")
            values = self.panel[column]
            if pd.api.types.is_datetime64_any_dtype(values):
                numbers = values.to_numpy().astype("datetime64[D]").astype("float64")
                numbers[pd.isna(values).to_numpy()] = np.nan
            else:
                numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
            out = np.full(self.shape, np.nan)
            out[self._rows, self._cols] = np.where(np.isfinite(numbers), numbers, np.nan)
            self._cache[column] = out
        return self._cache[column]

    def optional(self, column: str) -> np.ndarray:
        """Like :meth:`wide`, all NaN when the panel lacks the column."""
        return self.wide(column) if column in self.panel.columns else np.full(self.shape, np.nan)

    def long(self, values: np.ndarray, name: Optional[str] = None) -> pd.Series:
        """A ``dates x assets`` array back on the index of the panel."""
        return pd.Series(np.asarray(values, dtype="float64")[self._rows, self._cols], index=self.panel.index, name=name)

    def frame(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=self.dates, columns=self.assets)

    def _memo(self, key: str, build) -> np.ndarray:
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    # ------------------------------------------------------------------ derived arrays
    @property
    def price(self) -> np.ndarray:
        return self._memo("__price", lambda: np.where(self.wide(self.price_col) > 0.0, self.wide(self.price_col), np.nan))

    @property
    def present(self) -> np.ndarray:
        """True where the panel has a row with a price."""
        return self._memo("__present", lambda: np.isfinite(self.price))

    @property
    def ret(self) -> np.ndarray:
        def build() -> np.ndarray:
            if self.return_col is not None:
                return self.wide(self.return_col)
            with np.errstate(invalid="ignore", divide="ignore"):
                return self.price / lagged(self.price, 1) - 1.0
        return self._memo("__ret", build)

    @property
    def logret(self) -> np.ndarray:
        def build() -> np.ndarray:
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.log1p(np.where(self.ret > -1.0, self.ret, np.nan))
        return self._memo("__logret", build)

    @property
    def member(self) -> np.ndarray:
        """True for the assets in the universe on each date (and with a price)."""
        def build() -> np.ndarray:
            if self.universe_col is None or self.universe_col not in self.panel.columns:
                return self.present.copy()
            flag = np.zeros(self.shape, dtype=bool)
            u_s = self.panel[self.universe_col]
            flag[self._rows, self._cols] = u_s.where(u_s.notna(), False).astype(bool).to_numpy()
            return flag & self.present
        return self._memo("__member", build)

    @property
    def cap(self) -> np.ndarray:
        """Capitalization, or ones where the panel has none (equal weights)."""
        def build() -> np.ndarray:
            if self.cap_col in self.panel.columns:
                cap = self.wide(self.cap_col)
                return np.where(cap > 0.0, cap, np.nan)
            return np.where(self.present, 1.0, np.nan)
        return self._memo("__cap", build)

    # ------------------------------------------------------------------ share counts across splits and spin-offs
    @property
    def split_basis(self) -> np.ndarray:
        """
        The panel's ``split_factor`` (what the split-adjusted price of a date times this number traded at),
        carried over the dates on which a stock has no row. Ones when the panel has no such column.
        """
        return self._memo("__split_basis", lambda: self._carried_factor("split_factor"))

    @property
    def spin_offs(self) -> np.ndarray:
        """
        What the panel's volume, restated with ``split_factor``, is multiplied with to count shares of one basis:
        the product of the spin-off ratios among the split factors up to each date, up to a constant per stock.

        A price source lists a spin-off as if it were a split, though no share count changes (see
        :mod:`factorlab.data.share_basis`). Read from the panel's ``share_factor`` for the stocks that have one,
        else from the ratios of ``split_factor`` alone. Ones without spin-offs.
        """
        def build() -> np.ndarray:
            if not self.has("split_factor"):
                return np.ones(self.shape)
            said = self._carried_factor("share_factor") if self.has("share_factor") else None
            return spin_offs_so_far(self.split_basis, self.assets, self.dates, share_factor=said)
        return self._memo("__spin_offs", build)

    @property
    def share_basis(self) -> np.ndarray:
        """
        Factor that turns shares as traded on a date into shares of one common basis: ``split_factor`` without
        its spin-offs. Only the ratio of two dates of one stock has a meaning.
        """
        def build() -> np.ndarray:
            if self.has("share_factor") and not self.has("split_factor"):
                return self._carried_factor("share_factor")
            return self.split_basis * self.spin_offs
        return self._memo("__share_basis", build)

    def _carried_factor(self, column: str) -> np.ndarray:
        """A cumulative factor column, each stock's last value carried forward; ones without the column."""
        if not self.has(column):
            return np.ones(self.shape)
        values = self.wide(column)
        values = np.where(values > 0.0, values, np.nan)
        rows = np.arange(self.shape[0])[:, None]
        last = np.maximum.accumulate(np.where(np.isfinite(values), rows, -1), axis=0)
        return np.where(last >= 0, np.take_along_axis(values, np.clip(last, 0, None), axis=0), np.nan)

    def _weights(self) -> np.ndarray:
        """Yesterday's capitalization of yesterday's members: the weights of today's averages (carried across <=3 missing bars)."""
        def build() -> np.ndarray:
            raw = np.where(self.member, self.cap, np.nan)
            for _ in range(3):
                missing = ~np.isfinite(raw)
                if not missing.any():
                    break
                raw = np.where(missing, lagged(raw, 1), raw)
            w = lagged(raw, 1)
            return np.where(np.isfinite(w), w, 0.0)
        return self._memo("__weights", build)

    def weighted_mean(self, values: np.ndarray) -> np.ndarray:
        """Capitalization-weighted average across the universe of each row of ``values`` (length ``dates``)."""
        w = np.where(np.isfinite(values), self._weights(), 0.0)
        total = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0.0, (np.where(np.isfinite(values), values, 0.0) * w).sum(axis=1) / total, np.nan)

    @property
    def market(self) -> np.ndarray:
        """Capitalization-weighted return of the universe, by date."""
        return self._memo("__market", lambda: self.weighted_mean(self.ret))

    @property
    def industry(self) -> np.ndarray:
        """Integer industry code per ``(date, asset)``; -1 where unknown."""
        def build() -> np.ndarray:
            if self.industry_col not in self.panel.columns:
                raise KeyError(f"The panel has no industry column '{self.industry_col}'.")
            raw_ind = self.panel[self.industry_col]
            is_sentinel = raw_ind.isna() | raw_ind.astype(str).str.strip().str.lower().isin(
                {"", "unknown", "nan", "none", "n/a", "na"}
            )
            codes, _ = pd.factorize(raw_ind.where(~is_sentinel, np.nan), sort=True)
            out = np.full(self.shape, -1.0)
            out[self._rows, self._cols] = codes
            return out
        return self._memo("__industry", build).astype(int)

    @property
    def financial(self) -> np.ndarray:
        """
        True for banks, insurers, brokers and real-estate trusts: SIC code 6000 to 6999 when the panel has a
        ``sic`` column, otherwise an industry called ``Money`` (Fama-French) or ``Financials``. All False when
        the panel has neither. Accounting ratios built on sales and costs mean something else for these
        companies, and the papers that proposed such ratios leave them out.
        """
        def build() -> np.ndarray:
            flag = np.zeros(self.shape)
            has_sic = "sic" in self.panel.columns
            has_ind = self.industry_col in self.panel.columns
            if has_sic:
                code = pd.to_numeric(self.panel["sic"], errors="coerce").to_numpy(dtype=float)
                is_fin = (code >= 6000.0) & (code <= 6999.0)
                if has_ind:
                    label = self.panel[self.industry_col].astype(str).str.strip().str.lower()
                    is_fin = np.where(np.isfinite(code), is_fin, label.isin(FINANCIAL_LABELS).to_numpy())
                flag[self._rows, self._cols] = is_fin
            elif has_ind:
                label = self.panel[self.industry_col].astype(str).str.strip().str.lower()
                flag[self._rows, self._cols] = label.isin(FINANCIAL_LABELS).to_numpy()
            return flag
        return self._memo("__financial", build).astype(bool)

    def industry_mean(self, values: np.ndarray, weighted: bool = True) -> np.ndarray:
        """
        Average of ``values`` over the universe members of each asset's industry, by date (``dates x assets``).

        ``weighted=True`` uses yesterday's capitalizations (an industry return). ``weighted=False`` gives the
        plain average over today's members.
        """
        codes = self.industry
        out = np.full(self.shape, np.nan)
        finite = np.isfinite(values)
        w = np.where(finite, self._weights(), 0.0) if weighted else (finite & self.member).astype(float)
        x = np.where(finite, values, 0.0) * w
        for k in range(int(codes.max()) + 1):
            inside = codes == k
            if not inside.any():
                continue
            den = np.where(inside, w, 0.0).sum(axis=1)
            num = np.where(inside, x, 0.0).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(den > 0.0, num / den, np.nan)
            out = np.where(inside, mean[:, None], out)
        return out

    @property
    def dollar_volume(self) -> np.ndarray:
        def build() -> np.ndarray:
            if "dollar_volume" in self.panel.columns:
                return self.wide("dollar_volume")
            return self.wide("volume") * self.price
        return self._memo("__dollar_volume", build)
