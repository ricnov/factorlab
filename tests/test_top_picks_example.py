"""Tests of ``examples/top_picks_real_prices.py`` without network: the whole chain on a small simulated market."""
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

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "top_picks_real_prices.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("top_picks_real_prices", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["top_picks_real_prices"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run(example, tmp_path_factory):
    saved, printed = tmp_path_factory.mktemp("picks") / "out.pkl", io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(["--offline", "--n-dates", "560", "--n-assets", "70", "--seed", "2", "--save", str(saved)])
    out.update(printed=printed.getvalue(), saved=saved)
    return out


def test_the_planted_effect_is_found_and_everything_is_reported(example, run):
    table = run["comparison"].table
    labels = [k for k in table.index.get_level_values(0).unique() if not k.startswith("control")]
    assert labels == ["return rank, 1 month", "hedged, 1 month", "hedged, 1 to 6 months", "top fifth, 1 month"]
    assert len(run["registry"]) == 8 and "Trials logged: 8" in run["printed"]
    assert (table.loc[labels, "active_net"] > 0.03).all() and (table.loc[labels, "selection_net"] > 0.03).all()      # one strong effect
    for value in table["active_net"]:
        assert f"{value:+.1%}" in run["printed"]
    saved = pickle.loads(run["saved"].read_bytes())
    pd.testing.assert_frame_equal(saved["table"], table)
    held = run["list"].weights.iloc[-1]
    assert (held > 0.0).sum() == 10 and held.sum() == pytest.approx(1.0)
    assert next(iter(run["comparison"].returns.values())).index[0] >= run["start"]


def test_the_top_label_and_the_index_by_hand(example):
    dates, names = pd.bdate_range("2024-01-01", periods=3), list("abcde")
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    labels = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, np.nan] + [np.nan] * 5, index=index)
    labels.attrs["horizon"] = 21
    top = example.top_label(labels, 0.2)
    assert top.attrs["horizon"] == 21 and np.allclose(top.iloc[:5], [-0.2, -0.2, -0.2, -0.2, 0.8])
    assert np.allclose(top.iloc[5:9], [0.75, -0.25, -0.25, -0.25]) and top.iloc[9:].isna().all()
    panel = pd.DataFrame({"mkt_cap": [1.0, 3.0, 5.0, 0.0, 9.0] * 3, "ret": np.repeat([0.5, 0.1, 0.2], 5)}, index=index)
    panel.loc[(dates[1], "a"), "ret"], panel.loc[(dates[1], "b"), "ret"] = 0.3, np.nan
    members = pd.Series([True, True, True, True, False] * 3, index=index)
    assert np.allclose(example.index_return(panel, members).iloc[1:], [(0.3 + 0.5) / 6.0, 0.2])
