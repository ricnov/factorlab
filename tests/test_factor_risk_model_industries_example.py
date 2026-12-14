"""
Smoke test of ``examples/factor_risk_model_industries_countries.py`` on two small simulated markets.

The example runs the simulator with finer industries and countries, the folding of thin industries, the
factor risk model with one and with two groups of 0/1 factors and the scorecard with custom portfolios.
The thresholds were checked on seeds 1 to 20 of this configuration; the ranges in the comments are from
those runs.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "factor_risk_model_industries_countries.py"
N_DATES, N_ASSETS, SEED, N_FINE, N_COUNTRIES = 300, 240, 3, 18, 4


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("factor_risk_model_industries_countries", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["factor_risk_model_industries_countries"] = module
    spec.loader.exec_module(module)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = module.main(N_DATES, N_ASSETS, SEED, N_FINE, N_COUNTRIES)
    out["printed"] = printed.getvalue()
    return out


def test_industries_part(run):
    out = run["industries"]
    card = out["card"]
    assert list(card.index) == ["6 sectors", f"{N_FINE} finer industries", "finer industries, thin ones folded"]
    assert np.isfinite(card.to_numpy(dtype=float)).all()
    assert card["factors"].tolist()[:2] == [1 + 6 + 3, 1 + N_FINE + 3]
    assert 10 < card["factors"].iloc[2] < 1 + N_FINE + 3
    assert out["kept"] + out["pooled"] == N_FINE and out["kept"] >= 6 and out["pooled"] >= 3
    assert out["sizes"].sum() == N_ASSETS
    # the risk of a large industry against its sector: missed by the sector model, seen by the other two
    large = card["large"]
    assert large["6 sectors"] > 1.02                                              # 20 seeds: 1.05 to 1.14
    assert large["6 sectors"] > large["finer industries, thin ones folded"] + 0.04
    assert 0.85 < large["finer industries, thin ones folded"] < 1.10              # 0.95 to 1.01
    assert 0.85 < large[f"{N_FINE} finer industries"] < 1.10                      # 0.94 to 0.99
    assert card["random long-short"].between(0.9, 1.1).all()                      # 0.98 to 1.02
    assert card["min-var bias"].between(0.8, 1.25).all()                          # 0.93 to 1.09


def test_countries_part(run):
    card = run["countries"]["card"]
    assert list(card.index) == ["industries only", "industries and countries"]
    assert card["factors"].tolist() == [10, 10 + N_COUNTRIES]
    assert np.isfinite(card.to_numpy(dtype=float)).all()
    assert card.loc["industries only", "country"] > 1.10                          # 20 seeds: 1.17 to 1.40
    assert 0.88 < card.loc["industries and countries", "country"] < 1.12          # 0.96 to 1.03
    assert card["random long-short"].between(0.9, 1.1).all()
    assert run["countries"]["sizes"].sum() == max(3 * N_ASSETS // 4, 4 * N_COUNTRIES)


def test_printed_tables(run):
    text = run["printed"]
    assert "1. Industries" in text and "2. Countries" in text
    for row in ("6 sectors", "finer industries, thin ones folded", "industries only", "industries and countries"):
        assert row in text
