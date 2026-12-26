"""
Tests of ``examples/ownership_factors_real_prices.py`` without network: the study on a simulated market, the rule of the verdict,
and the way the SEC columns are put on a panel.
"""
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

from factorlab.factors.library.equity import EQUITY_FACTORS, simulate_equity_panel

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "ownership_factors_real_prices.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("ownership_factors_real_prices", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ownership_factors_real_prices"] = module
    spec.loader.exec_module(module)
    return module


def test_the_offline_study_runs_and_finds_nothing_in_noise(example, tmp_path):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        out = example.main(["--offline", "--n-boot", "500", "--save", str(tmp_path / "study.pkl")])
    assert out["A"]["judged"] == example.WINDOW_A and out["B"]["judged"] == example.WINDOW_B
    assert len(out["A"]["table"]) == 6 and len(out["B"]["table"]) == 8                     # window B corrects for all of them
    for window in "AB":
        judged = out[window]["table"].loc[[n for n in out[window]["judged"] if EQUITY_FACTORS[n].theme == "ownership"]]
        assert (judged["verdict_of_window"] == "not shown").all()
    assert set(out["long_only"].index) == set(example.WINDOW_A + example.WINDOW_B)
    assert "Window A" in printed.getvalue() and "only buys" in printed.getvalue()
    with open(tmp_path / "study.pkl", "rb") as handle:
        assert set(pickle.load(handle)) == set(out)


def test_the_verdict_needs_all_three(example):
    table = pd.DataFrame({"ann_net": [0.02, -0.02, 0.02, 0.02], "p_family": [0.03, 0.01, 0.05, 0.01], "alpha_t": [2.5, 2.5, 2.5, 1.9]})
    assert example.verdict(table, 0.04).tolist() == ["holds", "not shown", "not shown", "not shown"]


def test_without_short_interest_the_second_window_is_skipped_and_an_extra_factor_is_judged(example):
    panel = simulate_equity_panel(n_dates=700, n_assets=60, seed=5).drop(columns=["short_interest"])
    ahead = panel["ret"].groupby(level=1).transform(lambda x: x.rolling(21).sum().shift(-22))
    noise = pd.Series(np.random.default_rng(1).normal(0.0, 1.0, len(panel)), index=panel.index)
    extra = pd.DataFrame({"planted": ahead.groupby(level=0).rank(pct=True) + 0.5 * noise})
    start = panel.index.get_level_values(0).unique()[300]
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        out = example.run_study(panel, starts={"A": start, "B": start}, n_boot=500, extra=extra)
        example.print_report(out)
    assert "B" not in out and "Window B: skipped" in printed.getvalue()
    assert out["A"]["table"].loc["planted", "verdict_of_window"] == "holds" and out["A"]["judged"][-1] == "planted"


def test_former_numbers_are_those_of_companies_in_the_panel(example):
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-01-01", periods=2), ["AAPL", "DIS", "DD"]], names=["date", "ticker"])
    panel = pd.DataFrame({"cik": ["0000320193", "0001744489", "0000030554"] * 2}, index=index)     # DD under its former number already
    assert example.former_numbers(panel) == {"0001744489": ["0001001039"]}


def test_the_sec_columns_replace_older_ones(example):
    days = pd.bdate_range("2019-01-01", periods=30)
    index = pd.MultiIndex.from_product([days, ["AAA"]], names=["date", "ticker"])
    panel = pd.DataFrame({"cik": "0000000111", "mkt_cap": 1e6, "close_unadj": 10.0, "insider_buys": 9.0}, index=index)

    class Client:
        def trades(self, start, ciks=None):
            assert start == pd.Timestamp("2015-01-01") and "0000000111" in ciks
            day = pd.Timestamp("2019-01-10")
            old = pd.Timestamp("2015-06-01")
            table = pd.DataFrame({"accession": ["x", "y"], "cik": "0000000111", "symbol": "AAA", "owner": ["1", "2"], "filed": [old, day],
                                  "traded": [old, day], "code": "P", "shares": 100.0, "price": 10.0, "held_after": 100.0, "title": "Common", "planned": False,
                                  "officer": True, "director": False, "ten_percent_owner": False})
            return table
    out, info = example.add_insiders(panel, Client())
    assert out["insider_buys"].sum() == pytest.approx(1e-3) and out["insider_buys"].unstack().loc["2019-01-11", "AAA"] == pytest.approx(1e-3)
    assert info["neither"] == 2
