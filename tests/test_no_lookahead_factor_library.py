"""
Generic look-ahead test: every factor in `factorlab.factors.library` must return identical values on
dates <= cutoff after all data strictly after the cutoff is altered.
"""

import importlib
import inspect
import pkgutil
import warnings

import numpy as np
import pandas as pd
import pytest

import factorlab.factors.library as lib
from factorlab.core.base_transform import BaseTransform

N_DATES, CUTOFF_POS = 420, 330

# Constructor arguments for factors that cannot be built with defaults on a plain OHLCV panel
CTOR_KWARGS = {
    "Beta": dict(return_col="ret", factor_col="mkt_ret"),
    "DownsideBeta": dict(return_col="ret", factor_col="mkt_ret"),
    "LowRisk": dict(return_col="ret", factor_col="mkt_ret"),
    "IdiosyncraticDeviation": dict(return_col="ret", factor_col="mkt_ret"),
    "ISkew": dict(return_col="ret", factor_cols=["mkt_ret"]),
    "IVol": dict(return_col="ret", factor_cols=["mkt_ret"]),
    "AlphaMomentum": dict(return_col="ret", factor_cols="mkt_ret"),
    "IdiosyncraticEWMA": dict(return_col="ret", factor_cols=["mkt_ret"]),
    "Carry": dict(rate_col="funding_rate"),
    "Yield": dict(rate_col="funding_rate"),
    "Size": dict(size_col="mkt_cap"),
}


def _raw_panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", periods=N_DATES)
    frames = []
    for t in "ABCDEFGH":
        r = rng.normal(0.0003, 0.02, N_DATES)
        c = 100.0 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.004, N_DATES))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, N_DATES)))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, N_DATES)))
        frames.append(
            pd.DataFrame({"date": dates, "ticker": t, "open": o, "high": h, "low": l, "close": c,
                          "volume": rng.lognormal(13, 0.4, N_DATES), "funding_rate": rng.normal(1e-4, 1e-4, N_DATES),
                          "shares": rng.uniform(1e6, 5e6)})
        )
    return pd.concat(frames).set_index(["date", "ticker"]).sort_index()


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret"] = df["close"].groupby(level=1).pct_change()
    df["mkt_ret"] = df["ret"].groupby(level=0).transform("mean")
    df["market"] = df["mkt_ret"]
    df["mkt_cap"] = df["close"] * df["shares"]
    return df


def _panels():
    raw = _raw_panel()
    cutoff = raw.index.get_level_values(0).unique()[CUTOFF_POS]
    mut = raw.copy()
    after = mut.index.get_level_values(0) > cutoff
    mut.loc[after, ["open", "high", "low", "close"]] *= 1.5
    mut.loc[after, "volume"] *= 3.0
    mut.loc[after, "funding_rate"] *= -2.0
    return _enrich(raw), _enrich(mut), cutoff


def _factor_classes():
    seen, out = set(), []
    for mi in pkgutil.walk_packages(lib.__path__, lib.__name__ + "."):
        mod = importlib.import_module(mi.name)
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if (cls in seen or not issubclass(cls, BaseTransform) or inspect.isabstract(cls)
                    or not cls.__module__.startswith(lib.__name__)):
                continue
            seen.add(cls)
            out.append(cls)
    return sorted(out, key=lambda c: c.__name__)


BASE, MUTATED, CUTOFF = _panels()
# Factors needing inputs this synthetic panel cannot supply (fundamentals, spot/forward pairs)
NEEDS_OTHER_DATA = {"Value", "ValueRatio", "ValueResidual", "CarryVol"}


@pytest.mark.parametrize("cls", _factor_classes(), ids=lambda c: c.__name__)
def test_factor_values_before_cutoff_ignore_future_data(cls):
    if cls.__name__ in NEEDS_OTHER_DATA:
        pytest.skip("needs fundamental or spot/forward inputs not present in the synthetic panel")
    kwargs = CTOR_KWARGS.get(cls.__name__, {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out_a = cls(**kwargs).fit_transform(BASE)
        out_b = cls(**kwargs).fit_transform(MUTATED)
    new_cols = [c for c in out_a.columns if c not in BASE.columns]
    assert new_cols, f"{cls.__name__} produced no new column"
    past = out_a.index.get_level_values(0) <= CUTOFF
    a = out_a.loc[past, new_cols].astype(float).to_numpy()
    b = out_b.loc[past, new_cols].astype(float).to_numpy()
    assert np.isfinite(a).any(), f"{cls.__name__} produced only NaN before the cutoff"
    assert np.allclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12), f"{cls.__name__} uses data after the cutoff"
