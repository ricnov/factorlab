"""The beta factor honours its window type."""
import numpy as np
import pandas as pd
import pytest

from factorlab.factors.library.low_risk.beta import Beta


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2024-01-01", periods=300)
    market = pd.Series(rng.normal(0.0, 0.01, 300), index=days)
    rows = {}
    for name, (before, after) in {"A": (0.5, 1.5), "B": (1.0, 1.0)}.items():
        slope = np.where(np.arange(300) < 200, before, after)
        rows[name] = pd.DataFrame({"ret": slope * market + rng.normal(0.0, 0.002, 300), "market": market})
    return pd.concat(rows, names=["ticker", "date"]).swaplevel().sort_index()


def _raw(factor, panel):
    return factor.fit(panel)._compute_low_risk(panel)["beta"]


def test_exponential_beta_is_a_weighted_regression(panel):
    span = 40
    got = _raw(Beta(window_type="ewm", window_size=span), panel).xs("A", level=1)
    x = panel.xs("A", level=1)
    for t in (60, 210, 299):
        w = (1.0 - 2.0 / (span + 1.0)) ** np.arange(t, -1, -1)
        m, r = x["market"].to_numpy()[: t + 1], x["ret"].to_numpy()[: t + 1]
        mm, rm = np.average(m, weights=w), np.average(r, weights=w)
        assert got.iloc[t] == pytest.approx(np.sum(w * (m - mm) * (r - rm)) / np.sum(w * (m - mm) ** 2), rel=1e-9)
    assert got.iloc[: span - 1].isna().all()


def test_window_types_differ_and_the_default_is_rolling(panel):
    default, rolling = _raw(Beta(window_size=60), panel), _raw(Beta(window_size=60, window_type="rolling"), panel)
    pd.testing.assert_series_equal(default, rolling)
    last = {k: _raw(Beta(window_size=60, window_type=k), panel).xs("A", level=1).iloc[-1] for k in ("rolling", "ewm", "expanding")}
    assert last["rolling"] == pytest.approx(1.5, abs=0.1) and last["ewm"] == pytest.approx(1.5, abs=0.1)
    assert last["ewm"] != last["rolling"] and last["expanding"] < 1.2
    with pytest.raises(ValueError):
        Beta(window_type="weekly")


def test_missing_returns_do_not_break_the_exponential_beta(panel):
    holes = panel.copy()
    holes.iloc[::17, 0] = np.nan
    beta = _raw(Beta(window_type="ewm", window_size=40), holes)
    assert beta[holes["ret"].isna()].isna().all()
    assert beta.xs("B", level=1).iloc[-1] == pytest.approx(1.0, abs=0.1)
