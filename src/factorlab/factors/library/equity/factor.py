"""
The equity factors as a `Factor` of the library, and a function that computes many of them in one pass.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.factors.base import Factor
from factorlab.factors.library.equity._wide import PanelView
from factorlab.factors.library.equity.catalog import EQUITY_FACTORS, EquityFactorSpec

__all__ = ["EquityCharacteristic", "available_equity_factors", "compute_equity_factors"]


def _missing_inputs(spec: EquityFactorSpec, columns: Iterable[str], cap_col: str, industry_col: str) -> List[str]:
    have = set(columns)
    renamed = {"mkt_cap": cap_col, "industry": industry_col}
    missing = []
    for need in spec.inputs:
        if need == "dollar_volume":
            if not ({"dollar_volume"} <= have or {"volume"} <= have):
                missing.append("dollar_volume (or volume)")
        elif renamed.get(need, need) not in have:
            missing.append(renamed.get(need, need))
    return missing


def available_equity_factors(panel: pd.DataFrame, cap_col: str = "mkt_cap", industry_col: str = "industry") -> List[str]:
    """Names of the catalogue factors whose input columns are all in ``panel``."""
    return [name for name, spec in EQUITY_FACTORS.items() if not _missing_inputs(spec, panel.columns, cap_col, industry_col)]


def compute_equity_factors(
    panel: pd.DataFrame,
    names: Optional[Iterable[str]] = None,
    oriented: bool = False,
    in_universe_only: bool = True,
    price_col: str = "close",
    return_col: Optional[str] = None,
    universe_col: Optional[str] = None,
    cap_col: str = "mkt_cap",
    industry_col: str = "industry",
    params: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """
    Compute catalogue factors on a ``(date, asset)`` panel.

    Parameters
    ----------
    panel : pd.DataFrame
        Indexed by ``(date, asset)`` with a total-return ``price_col`` and whatever columns the chosen
        factors need (:func:`~factorlab.factors.library.equity.catalog.equity_factor_table` lists them).
    names : iterable of str, optional
        Factors to compute. Default: every factor whose inputs are in the panel. Asking by name for one
        whose inputs are missing raises.
    oriented : bool
        Multiply each factor by its catalogue sign, so that a high value always means a high expected return.
    in_universe_only : bool
        Blank the values of rows outside ``universe_col``. The history used to compute a value is never
        restricted, only where the value is reported.
    params : dict, optional
        Keyword arguments per factor name, overriding the defaults of its function.

    Returns
    -------
    pd.DataFrame
        One column per factor on the index of ``panel``. The value on a row uses data up to that row's date.
    """
    chosen = available_equity_factors(panel, cap_col, industry_col) if names is None else list(names)
    unknown = [n for n in chosen if n not in EQUITY_FACTORS]
    if unknown:
        raise ValueError(f"Unknown equity factor(s) {unknown}. Known: {sorted(EQUITY_FACTORS)}")
    view = PanelView(panel, price_col=price_col, return_col=return_col, universe_col=universe_col, cap_col=cap_col,
                     industry_col=industry_col)
    out: Dict[str, pd.Series] = {}
    for name in chosen:
        spec = EQUITY_FACTORS[name]
        missing = _missing_inputs(spec, panel.columns, cap_col, industry_col)
        if missing:
            raise ValueError(f"Equity factor '{name}' needs column(s) {missing} that the panel lacks.")
        with np.errstate(invalid="ignore", divide="ignore"):
            values = np.asarray(spec.function(view, **((params or {}).get(name, {}))), dtype="float64")
        values = np.where(np.isfinite(values), values, np.nan)
        if in_universe_only:
            values = np.where(view.member, values, np.nan)
        out[name] = view.long(values * spec.sign if oriented else values, name)
    return pd.DataFrame(out, index=panel.index)


class EquityCharacteristic(Factor):
    """
    One factor of the equity catalogue as a pipeline step.

    Parameters
    ----------
    method : str
        Name in :data:`~factorlab.factors.library.equity.catalog.EQUITY_FACTORS`, for example
        ``"cash_operating_profitability"`` or ``"residual_momentum"``.
    output_col : str, optional
        Name of the column added. Default: ``method``.
    oriented : bool
        Multiply by the catalogue sign, so that a high value means a high expected return.
    price_col, return_col, universe_col, cap_col, industry_col : str
        Columns of the panel (see :class:`~factorlab.factors.library.equity._wide.PanelView`).
    **kwargs
        Arguments of the factor's function, for example ``window=126``.

    Examples
    --------
    >>> panel = EquityCharacteristic("gross_profitability").fit_transform(panel)
    >>> EquityCharacteristic.get_factor_metadata().loc["gross_profitability", "reference"]
    'Novy-Marx (2013)'
    """

    is_stateful = False

    def __init__(
        self,
        method: str = "momentum",
        output_col: Optional[str] = None,
        oriented: bool = False,
        price_col: str = "close",
        return_col: Optional[str] = None,
        universe_col: Optional[str] = None,
        cap_col: str = "mkt_cap",
        industry_col: str = "industry",
        **kwargs: Any,
    ):
        if method not in EQUITY_FACTORS:
            raise ValueError(f"Unknown equity factor '{method}'. Known: {sorted(EQUITY_FACTORS)}")
        spec = EQUITY_FACTORS[method]
        super().__init__(name=method, description=spec.description, category=spec.theme, tags=[spec.origin, spec.speed])
        self.method = method
        self.spec = spec
        self.output_col = output_col or method
        self.oriented = bool(oriented)
        self.price_col, self.return_col, self.universe_col = price_col, return_col, universe_col
        self.cap_col, self.industry_col = cap_col, industry_col
        self.kwargs = kwargs

    @staticmethod
    def get_factor_metadata() -> pd.DataFrame:
        from factorlab.factors.library.equity.catalog import equity_factor_table

        return equity_factor_table()

    @property
    def inputs(self) -> List[str]:
        renamed = {"mkt_cap": self.cap_col, "industry": self.industry_col}
        cols = [] if self.return_col else [self.price_col]
        cols += [self.return_col] if self.return_col else []
        cols += [renamed.get(c, c) for c in self.spec.inputs if c != "dollar_volume"]
        return list(dict.fromkeys(cols))

    def validate_inputs(self, df: pd.DataFrame) -> None:
        super().validate_inputs(df)
        missing = _missing_inputs(self.spec, df.columns, self.cap_col, self.industry_col)
        if missing:
            raise ValueError(f"Missing required columns for feature '{self.name}': {missing}")

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> "EquityCharacteristic":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")
        df = to_dataframe(X).copy()
        self.validate_inputs(df)
        values = compute_equity_factors(
            df, [self.method], oriented=self.oriented, in_universe_only=self.universe_col is not None,
            price_col=self.price_col, return_col=self.return_col, universe_col=self.universe_col, cap_col=self.cap_col,
            industry_col=self.industry_col, params={self.method: self.kwargs},
        )
        df[self.output_col] = values[self.method]
        return df
