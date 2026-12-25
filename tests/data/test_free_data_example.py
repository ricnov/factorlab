"""Runs ``examples/free_equity_data_layer.py`` end to end on the offline fixtures."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from factorlab.data.sources import EdgarClient, FredClient, KenFrenchLibrary
from factorlab.data.universe import PointInTimeUniverse
from tests.data.free_data_fixtures import (
    FF3_DAILY_CSV,
    FakeYFinance,
    edgar_routes,
    french_routes,
    make_http,
    yfinance_frame,
    zipped,
)

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "free_equity_data_layer.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("free_equity_data_layer", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_builds_an_audited_panel(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "yfinance", FakeYFinance(yfinance_frame()))
    days = pd.bdate_range("2020-01-02", periods=160)
    rows = "\n".join(f"{d:%Y%m%d},    0.10,    0.00,    0.00,    0.005" for d in days)
    daily = FF3_DAILY_CSV.split(",Mkt-RF")[0] + ",Mkt-RF,SMB,HML,RF\n" + rows + "\n\nCopyright 2024 Kenneth R. French\n"
    routes = french_routes()
    routes[next(k for k in routes if "Factors_daily" in k)] = zipped("F-F_Research_Data_Factors_daily.csv", daily)
    fred_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO&cosd=2020-01-02&coed=2020-08-12"
    fred_csv = "observation_date,DGS3MO\n" + "\n".join(f"{d:%Y-%m-%d},1.50" for d in days) + "\n"

    intervals = pd.DataFrame(
        {"id": ["ACME", "BETA", "OLDCO", "GHOST"], "start": ["2019-01-01"] * 4, "end": [None, None, "2020-04-22", "2020-04-22"]}
    )
    universe = PointInTimeUniverse(intervals, name="toy index", known_through="2020-08-12")

    result = _load_example().build_panel(
        "2020-01-02",
        "2020-08-12",
        universe=universe,
        edgar=EdgarClient(http=make_http(edgar_routes())),
        fred=FredClient(http=make_http({fred_url: fred_csv.encode()}), api_key=""),
        french=KenFrenchLibrary(http=make_http(routes)),
    )
    panel, report = result["panel"], result["report"]
    printed = capsys.readouterr().out

    assert "PARTIAL SURVIVORSHIP BIAS: 1 of 2" in printed and "GHOST" in printed    # the audit is shown to the user
    assert report.departed_missing_ids == ["GHOST"]
    acme = panel.xs("ACME", level=1)
    assert acme.loc[:"2020-02-20", "book_to_market"].isna().all()                   # nothing before the first filing
    expected = 2000.0 / acme.loc["2020-03-02", "mkt_cap"]
    assert acme.loc["2020-03-02", "book_to_market"] == pytest.approx(expected)
    assert panel.xs("OLDCO", level=1)["book_to_market"].isna().all()
    assert acme["rf"].notna().all()
    assert result["benchmark"]["days"] > 100 and result["benchmark"]["crsp_market"] > 0.2

    subset = _load_example().build_panel(
        "2020-01-02", "2020-08-12", universe=universe, max_names=3,
        edgar=EdgarClient(http=make_http(edgar_routes())),
        fred=FredClient(http=make_http({fred_url: fred_csv.encode()}), api_key=""),
        french=KenFrenchLibrary(http=make_http(routes)),
    )
    assert set(subset["universe"].ids) == {"OLDCO", "GHOST", "ACME"}                # departed names are kept first
