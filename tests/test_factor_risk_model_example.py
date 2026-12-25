"""
Smoke test of ``examples/factor_risk_model_calibration.py`` on a small simulated market.

The example is the one place where the simulator, the factor risk model, the scorecard, the constrained
optimizer and the backtest engine run together, so this guards the whole chain. The thresholds were
checked on seeds 1 to 20 of this configuration with the model's defaults (21-day regime half-life,
eigenfactor adjustment on); the ranges in the comments are from those runs.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "factor_risk_model_calibration.py"
N_DATES, N_ASSETS, SEED, WINDOW = 180, 40, 3, 100
TEST_DAYS = N_DATES - WINDOW - 1          # the first bar after the window only builds the portfolio


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("factor_risk_model_calibration", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["factor_risk_model_calibration"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(example):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(N_DATES, N_ASSETS, SEED, WINDOW)
    out["printed"] = printed.getvalue()
    return out


def test_scorecard_covers_every_model_and_period(example, run):
    card = run["scorecard"]
    assert list(card.index) == ["factor model", f"factor model, {example.FAST}", example.OWN_MARKET,
                                "sample", "Ledoit-Wolf", "QIS shrinkage"]
    assert list(card.columns.get_level_values(1).unique()) == list(example.PERIODS)
    assert np.isfinite(card.to_numpy(dtype=float)).all()
    assert np.isfinite(card.attrs["precision"].to_numpy(dtype=float)).all()

    n = card.attrs["n_dates"]
    assert n["all"] == TEST_DAYS == n["calm"] + n["shock"] + n["after"]
    assert n["shock"] == (N_DATES - WINDOW) // 4


def test_factor_model_wins_the_tests_an_optimizer_depends_on(run):
    card, precision = run["scorecard"], run["scorecard"].attrs["precision"]
    min_var = card[("min-var", "all")]
    assert 0.7 < min_var["factor model"] < 1.6                          # 20 seeds: 0.89 to 1.28
    assert min_var["factor model"] < min_var["sample"] - 0.3            # sample covariance: 1.82 to 2.53
    assert precision.loc["factor model", "Mahalanobis mean"] < 1.4      # 0.95 to 1.09, the ideal is 1
    assert precision.loc["sample", "Mahalanobis mean"] > 2.0            # 2.49 to 2.81

    # every forecast lags the shock: the bias statistic is highest while volatility is doubled
    long_short = card["random L/S"]
    assert (long_short["shock"] > long_short["calm"]).all()
    assert (long_short["shock"] > long_short["after"]).all()


def test_market_forecast_waits_for_a_year_of_returns(example, run):
    # 180 days hold no GARCH estimate of the market factor (252 returns are needed), so the default model is
    # the one with its own market variance here; the full-size run of the example is where the two differ
    card, precision = run["scorecard"], run["scorecard"].attrs["precision"]
    assert np.array_equal(card.loc["factor model"].to_numpy(dtype=float), card.loc[example.OWN_MARKET].to_numpy(dtype=float))
    assert np.array_equal(precision.loc["factor model"].to_numpy(dtype=float),
                          precision.loc[example.OWN_MARKET].to_numpy(dtype=float))


def test_faster_regime_adjustment_reacts_sooner_to_the_shock(example, run):
    shock = run["scorecard"][("random L/S", "shock")]
    assert 1.0 < shock[f"factor model, {example.FAST}"] < shock["factor model"]     # 20 seeds: 1.16 to 1.31 against 1.27 to 1.41

    true_te = run["backtests"]["true TE shock"]
    assert true_te[f"factor risk model, {example.FAST}"] < true_te["factor risk model"]


def test_backtest_keeps_the_risk_budget_with_the_factor_model(example, run):
    table = run["backtests"]
    assert list(table.index) == ["factor risk model", f"factor risk model, {example.FAST}", "Ledoit-Wolf covariance"]
    assert (table["failed"] == 0).all()
    assert (table["days"] == TEST_DAYS).all()
    assert np.isfinite(table.to_numpy(dtype=float)).all()

    model, rolling = table.loc["factor risk model"], table.loc["Ledoit-Wolf covariance"]
    limit = example.TRACKING_ERROR
    assert 0.85 * limit < model["true TE all"] < 1.25 * limit           # 20 seeds: 3.9% to 4.4% for a 4% limit
    assert model["true TE all"] < rolling["true TE all"]                # lower by 0.41 to 0.78 points
    assert model["true TE shock"] > model["true TE calm"]
    assert (table["turnover per day"] <= example.TURNOVER_CAP + 1e-3).all()
    assert (table["expected active return"] > 0).all()


def test_report_is_printed(run):
    text = run["printed"]
    assert "1. Scorecard" in text and "2. Backtest" in text
    assert "factor risk model: realised active return" in text
    assert "nan" not in text.lower()


def test_sample_shorter_than_the_window_is_rejected(example):
    with pytest.raises(ValueError, match="n_dates"):
        example.main(110, N_ASSETS, SEED, WINDOW)
