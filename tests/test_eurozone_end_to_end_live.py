"""
Live checks of the Eurozone run against the real services: Yahoo Finance for the stocks, the funds and
the exchange rate, the ECB Data Portal for the euro short-term rate.

A test is skipped, not failed, when its host cannot be reached, so the suite stays green offline.
Set ``FACTORLAB_SKIP_LIVE_DATA=1`` to skip the whole module.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.data import EUROZONE_LARGE_CAP
from factorlab.data.sources import DataSourceError, EcbClient, HttpClient

pytestmark = pytest.mark.skipif(
    os.environ.get("FACTORLAB_SKIP_LIVE_DATA") == "1", reason="live data tests disabled by FACTORLAB_SKIP_LIVE_DATA"
)

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "equities_etf_end_to_end_yfinance.py"
# Seven exchanges; TTE.PA and ABI.BR state their accounts in dollars
EQUITIES = (
    "ASML.AS", "SAP.DE", "SIE.DE", "ALV.DE", "MC.PA", "TTE.PA", "SAN.PA", "AIR.PA", "ENEL.MI", "ISP.MI",
    "ITX.MC", "IBE.MC", "NOKIA.HE", "ABI.BR",
)
_UNREACHABLE = ("could not reach", "http 403", "http 429", "http 500", "http 502", "http 503", "http 504")


def _ecb(tmp_path) -> EcbClient:
    # The portal sometimes stalls for minutes: two short attempts, then the run falls back or the test skips
    return EcbClient(http=HttpClient(user_agent="python-factorlab", cache_dir=str(tmp_path / "ecb"), timeout=45.0, max_retries=2))


def test_the_ecb_serves_the_euro_short_term_rate(tmp_path):
    client = _ecb(tmp_path)
    try:
        rate = client.euro_short_term_rate("2019-09-23", "2019-10-08")
        summer_2022 = client.risk_free_rate(start="2022-06-01", end="2022-06-30", annual=True)
    except DataSourceError as exc:
        if any(token in str(exc).lower() for token in _UNREACHABLE):
            pytest.skip(f"ECB Data Portal unreachable: {exc}")
        raise
    assert rate.index.min() == pd.Timestamp("2019-09-23") and rate.index.max() == pd.Timestamp("2019-10-08")
    assert rate.loc["2019-10-01"] == -0.549                                # the first rate ever published
    assert rate.loc["2019-09-30"] == pytest.approx(-0.451 - 0.085)         # EONIA of that day less the fixed spread
    assert rate.index.is_unique and len(rate) == 12
    assert summer_2022.between(-0.0062, -0.0055).all() and len(summer_2022) >= 20       # negative, and kept negative


def test_the_eurozone_daily_run_on_live_data(tmp_path):
    spec = importlib.util.spec_from_file_location("equities_etf_end_to_end_yfinance", EXAMPLE_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["equities_etf_end_to_end_yfinance"] = mod
    spec.loader.exec_module(mod)
    cache_dir, report_dir, client = tmp_path / "cache", tmp_path / "report", _ecb(tmp_path)

    # Download first, so that a sandbox without network skips while a defect in the pipeline fails
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            panel, factor_bench, bench_ret, rf_annual = mod.fetch_yfinance_equities_and_macro_factors(
                equities=EQUITIES, start="2023-01-01", end="2026-12-01", cache_dir=str(cache_dir), market="eurozone",
                on_bias="ignore", ecb=client,
            )
    except Exception as exc:
        if any(tok in str(exc).lower() for tok in ("yfinance", "yahoo", "connection", "network", "dns", "timeout")):
            pytest.skip(f"Yahoo Finance unreachable in the current environment: {exc}")
        raise

    assert set(panel.index.get_level_values(1)) == set(EQUITIES)
    assert (panel[["open", "high", "low", "close", "raw_close"]] > 0.0).all().all()
    assert (panel["high"] + 1e-8 >= panel["low"]).all()
    assert list(factor_bench.columns) == ["MKT_RF", "SMB", "HML", "MOM", "BAB", "QUAL", "TERM"]
    assert factor_bench.dropna().shape[0] > 400 and bench_ret.name == "EXW1.DE" and bench_ret.dropna().shape[0] > 400
    assert bench_ret.abs().max() < 0.15 and factor_bench.abs().max().max() < 0.15

    # The risk-free rate: the ECB's, or the cash fund's return when the portal did not answer
    source = panel.attrs["risk_free_source"]
    assert source == "euro short-term rate (ECB)" or source.startswith("return of XEON.DE"), source
    if source == "euro short-term rate (ECB)":
        assert rf_annual.between(0.0, 0.045).all()                         # 1.9% in January 2023, 3.9% at the peak, 2.4% at the end
    else:
        # the return of a cash fund is noisier day by day than the policy rate (4.7% on 4 January 2023)
        assert rf_annual.between(0.0, 0.06).all() and 0.015 < float(rf_annual.median()) < 0.04
    if source == "euro short-term rate (ECB)":
        assert rf_annual.loc["2023-01-10"] == pytest.approx(0.019, abs=0.001)
        assert rf_annual.loc["2023-10-16"] == pytest.approx(0.039, abs=0.001)

    # Trading days: 15 August stays although Milan is closed, 24 December goes
    days = panel.index.get_level_values(0).unique()
    assert pd.Timestamp("2024-08-15") in days and pd.Timestamp("2024-12-24") not in days
    assert not {"ENEL.MI", "ISP.MI"} & set(panel.xs(pd.Timestamp("2024-08-15"), level=0).index)
    assert panel.attrs["calendar"]["missing_bars"] == len(days) * len(EQUITIES) - len(panel) > 0

    # Accounts stated in dollars are converted to euro; the size of the numbers shows it was done once
    assert panel.attrs["accounts_converted"] == {"ABI.BR": "USD", "TTE.PA": "USD"}
    latest = panel.xs(panel.index.get_level_values(0).max(), level=0)
    assert 60e9 < latest.loc["TTE.PA", "pit_book_equity"] < 160e9
    assert 150e9 < latest.loc["TTE.PA", "pit_total_assets"] < 400e9          # about 285 billion dollars, in euro
    known = latest[["pit_total_assets", "pit_book_equity"]].dropna()
    assert len(known) >= 10 and (known["pit_total_assets"] > known["pit_book_equity"]).all()
    # cash dividends per share, on their ex-dates: most of these companies pay at least once a year
    assert panel["dividends"].notna().all() and (panel["dividends"] >= 0.0).all()
    assert ((panel["dividends"] > 0.0).groupby(level=1).sum() >= 3).sum() >= 10
    assert 100e9 < latest.loc["ASML.AS", "mkt_cap"] < 900e9 and 20e9 < latest.loc["ENEL.MI", "mkt_cap"] < 200e9
    assert set(panel["country"].unique()) == {"Netherlands", "Germany", "France", "Italy", "Spain", "Finland", "Belgium"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = mod.run_end_to_end_yfinance_showcase(
            equities=EQUITIES, start="2023-01-01", eval_start="2025-01-02", end="2026-12-01", cache_dir=str(cache_dir),
            report_dir=str(report_dir), daily=True, verbose=False, market="eurozone", ecb=client,
        )
    report = out["stage11_signal_monitor"]["report"]
    assert report.as_of == "2026-11-30" and set(report.snapshot.index) == set(EQUITIES)
    assert np.isfinite(report.snapshot["score"]).all()
    warned = [item["text"] for item in report.news if item["level"] == "warning"]
    assert warned[0].startswith("Survivor-only universe") and not any("SIMULATED" in text for text in warned)
    page = (report_dir / "latest.html").read_text(encoding="utf-8")
    assert "FactorLab daily signal report: Eurozone" in page and "simulated" not in page.split("<body", 1)[0]
    # The factor risk model of fourteen stocks in seven countries, and the risk of the report's long-short portfolio
    risk = out["stage7_risk"]["factor_risk_model"]
    assert "skipped" not in risk, risk.get("skipped")
    assert 8 <= risk["structure"]["n_names"] <= 14 and risk["structure"]["n_free_factors"] <= risk["structure"]["max_free_factors"] <= 4
    assert risk["scorecard"] is None                                          # the daily run does not score the forecasts
    assert risk["model"].max_stale_bars == 3                                  # a stock keeps its place while its exchange is closed
    assert report.risk is not None and 0.03 < report.risk["volatility"] < 1.5 and report.risk["date"] <= report.as_of
    assert abs(sum(report.risk["sources"].values()) - 1.0) < 1e-4
    assert any(item["kind"] == "risk" for item in report.news) and "Risk of the long-short portfolio" in page
    assert out["data_notes"]["market"] == EUROZONE_LARGE_CAP.key
