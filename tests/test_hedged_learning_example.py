"""Tests of ``examples/hedged_learning_real_prices.py`` without network: the whole chain on a small simulated market."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.research.hedged_learning import LADDER_RUNGS

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "hedged_learning_real_prices.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("hedged_learning_real_prices", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["hedged_learning_real_prices"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(example, tmp_path_factory):
    folder = tmp_path_factory.mktemp("hedged")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(["--offline", "--n-dates", "640", "--n-assets", "60", "--seed", "2", "--models", "ridge",
                            "--registry", str(folder / "trials"), "--save", str(folder / "out.pkl")])
    out.update(printed=printed.getvalue(), saved=folder / "out.pkl")
    return out


def test_every_portfolio_is_traded_tested_and_logged(example, run):
    ladder = run["ladders"]["ridge"]
    assert set(run["ladders"]) == {"ridge"} and len(run["registry"]) == 14
    assert list(ladder.table.index) == [(label, rung) for label in example.LABELS for rung in LADDER_RUNGS]
    assert ladder.table.notna().all().all()
    # one effect is planted, and it is strong: every portfolio finds it, and costs are paid by all of them
    assert (ladder.table["net_sharpe"] > 0.5).all() and (ladder.table["net_sharpe"] < ladder.table["gross_sharpe"]).all()
    resized = ladder.table.drop(index="rank weights", level=1)["ann_vol"]
    assert resized.between(0.07, 0.13).all()                                  # the forecast risk was 10% a year
    first = next(iter(ladder.returns.values())).index[0]
    assert first >= run["start"]


def test_the_report_and_the_file_hold_the_same_numbers(example, run):
    saved = pickle.loads(run["saved"].read_bytes())
    pd.testing.assert_frame_equal(saved["tables"]["ridge"], run["ladders"]["ridge"].table)
    assert "WITHOUT SHORT SALES" in run["printed"] and "Trials logged: 14" in run["printed"]
    for rung in LADDER_RUNGS:
        assert f"{run['ladders']['ridge'].table.loc[('hedged label', rung), 'net_sharpe']:.2f}" in run["printed"]


def test_top_fifth_against_the_members_by_hand(example):
    dates = pd.bdate_range("2024-01-01", periods=40)
    names = [f"s{i}" for i in range(10)]
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    returns = pd.Series(np.tile([0.01, 0.01] + [0.0] * 8, 40), index=index)
    score = pd.Series(np.tile(np.arange(10, 0, -1.0), 40), index=index)
    members = pd.Series(True, index=index)
    table, active = example.top_fifth({"best two": score}, returns, members, 0.0, dates[25])
    assert np.allclose(active["best two"], 0.01 - 0.002, atol=2e-5)          # 1% on two names, 0.2% on all ten
    assert table.loc["best two", "active_return"] == pytest.approx(0.008 * 252, rel=0.01)
