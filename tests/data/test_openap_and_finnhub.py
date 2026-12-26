"""
Offline and live tests for Chen-Zimmermann Open Source Asset Pricing (:mod:`factorlab.data.sources.openap`)
and Finnhub free-tier point-in-time consensus/insider/quote data (:mod:`factorlab.data.sources.finnhub`).
"""
from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.parse

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources._http import HttpClient
from factorlab.data.sources import (
    FACTORLAB_THEME_TO_OPENAP,
    FINNHUB_API_KEY_ENV,
    FINNHUB_API_URL,
    FINNHUB_PANEL_COLUMNS,
    OPENAP_BASE_URL,
    DataQuotaError,
    DataSourceError,
    FinnhubClient,
    HttpClient,
    OpenAssetPricingClient,
    finnhub_pit_panel,
    openap_available_from,
    openap_factor_momentum_prior,
    openap_file_url,
    openap_long_run_premia,
    parse_finnhub_earnings,
    parse_finnhub_insider_sentiment,
    parse_finnhub_recommendations,
    parse_openap_ls_wide,
    parse_openap_signal_doc,
)
from tests.data.free_data_fixtures import FakeTransport, make_http

# ---------------------------------------------------------------------------
# 1. Open Source Asset Pricing (OpenAP) Offline Fixtures & Tests
# ---------------------------------------------------------------------------

SIGNAL_DOC_CSV = (
    "Acronym,Authors,Year,Cat.Signal,Cat.Economic,Sign,Return,T-Stat,SampleStartYear,SampleEndYear\n"
    "BM,Stattman,1980,Predictor,valuation,1,0.58,3.10,1926,1979\n"
    "Mom12m,Jegadeesh and Titman,1993,Predictor,momentum,1,0.95,4.28,1965,1989\n"
    "Accruals,Sloan,1996,Predictor,accruals,-1,0.42,4.71,1962,1991\n"
    "GP,Novy-Marx,2013,Predictor,profitability,1,0.64,3.85,1963,2010\n"
    "PlaceboX,Chen and Zimmermann,2022,Placebo,valuation,1,0.03,0.40,1963,2020\n"
)


def _make_openap_parquet_bytes(n_months: int = 48) -> bytes:
    dates = pd.date_range("2022-01-31", periods=n_months, freq="ME")
    idx = np.arange(n_months, dtype=float)
    # Stored in percentage points (e.g. 0.80 = +0.80%/month), already OP-signed
    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "BM": 0.50 + 0.15 * np.sin(idx / 3.0),
            "Mom12m": 0.90 + 0.20 * np.cos(idx / 4.0),
            "Accruals": 0.40 + 0.10 * np.sin(idx / 5.0),
            "GP": 0.65 + 0.12 * np.cos(idx / 3.5),
        }
    )
    pytest.importorskip("pyarrow", reason='the OpenAP files are Parquet: pip install "factorlab[openap]"')
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


@pytest.fixture
def openap_client() -> OpenAssetPricingClient:
    routes = {
        openap_file_url("SignalDoc.csv", "main"): SIGNAL_DOC_CSV.encode("utf-8"),
        openap_file_url("Portfolios/Full Sets OP/PredictorLSretWide.parquet", "main"): _make_openap_parquet_bytes(48),
    }
    return OpenAssetPricingClient(revision="main", http=make_http(routes))


def test_openap_url_and_signal_doc_parsing(openap_client: OpenAssetPricingClient):
    url = openap_file_url("Portfolios/Full Sets OP/PredictorLSretWide.parquet", "Data-Release-2026.10")
    assert url == (
        f"{OPENAP_BASE_URL}/Data-Release-2026.10/Portfolios/Full%20Sets%20OP/PredictorLSretWide.parquet"
    )
    with pytest.raises(ValueError):
        openap_file_url("   ")

    all_doc = openap_client.signal_doc(predictors_only=False)
    pred_doc = openap_client.signal_doc(predictors_only=True)
    assert len(all_doc) == 5 and "PlaceboX" in all_doc.index
    assert len(pred_doc) == 4 and "PlaceboX" not in pred_doc.index
    assert int(pred_doc.loc["Accruals", "Sign"]) == -1
    with pytest.raises(DataSourceError):
        parse_openap_signal_doc("col1,col2\n1,2\n")


def test_openap_long_short_returns_decimal_conversion_and_pit_cutoff(openap_client: OpenAssetPricingClient):
    with pytest.raises(ValueError, match="publication_lag_bdays"):
        openap_available_from(["2025-12-31"], publication_lag_bdays=-1)

    full = openap_client.long_short_returns(publication_lag_bdays=0)
    assert len(full) == 48
    assert full.index.is_month_end.all()
    # Percentage points (~0.5..1.1) converted to decimal monthly returns (~0.005..0.011)
    assert 0.003 < float(full["Mom12m"].mean()) < 0.015

    # Strict point-in-time cutoff: 2025-12-31 + 5 business days = 2026-01-07
    as_of_early = openap_client.long_short_returns(as_of="2026-01-05", publication_lag_bdays=5)
    as_of_after = openap_client.long_short_returns(as_of="2026-01-08", publication_lag_bdays=5)
    assert as_of_early.index[-1] == pd.Timestamp("2025-11-30")
    assert as_of_after.index[-1] == pd.Timestamp("2025-12-31")

    sub = openap_client.long_short_returns(predictors=["BM", "GP"], start="2024-01-01", end="2024-06-30")
    assert list(sub.columns) == ["BM", "GP"] and len(sub) == 6
    with pytest.raises(DataSourceError, match="Unknown OpenAP predictor"):
        openap_client.long_short_returns(predictors=["NOT_A_SIGNAL"])
    with pytest.raises(DataSourceError):
        parse_openap_ls_wide(pd.DataFrame())


def test_openap_theme_returns_and_empirical_bayes_priors(openap_client: OpenAssetPricingClient):
    themes = openap_client.theme_returns(as_of="2026-04-01", publication_lag_bdays=5)
    assert set(themes.columns) == {"value", "momentum", "accruals", "profitability"}
    assert len(themes) == 48
    assert set(FACTORLAB_THEME_TO_OPENAP).issuperset(themes.columns)

    premia = openap_long_run_premia(themes, min_months=36, prior_sharpe=0.25, prior_years=10.0, publication_lag_bdays=0)
    assert (premia["shrunk_sharpe"] > 0.25).all()
    assert float(premia.loc["momentum", "shrunk_sharpe"]) > float(premia.loc["accruals", "shrunk_sharpe"])

    mom = openap_factor_momentum_prior(themes, lookback_months=12, min_months=6, publication_lag_bdays=0)
    assert (mom.abs() <= 1.0 + 1e-12).all() and (mom > 0.0).all()

    # Truncating via as_of inside openap_long_run_premia respects publication_lag_bdays; < min_months -> NaN
    premia_early = openap_long_run_premia(themes, as_of="2023-06-01", min_months=36, publication_lag_bdays=10)
    assert (premia_early["n_months"] < 36).all()
    assert premia_early["shrunk_sharpe"].isna().all()

    # Stale OpenAP release (> max_stale_months before as_of) returns NaN momentum tilt; DatetimeIndex wide input works
    stale_mom = openap_factor_momentum_prior(themes, as_of="2029-01-15", max_stale_months=12)
    assert stale_mom.isna().all()
    dt_indexed = pd.DataFrame({"BM": [0.5, -0.2]}, index=pd.to_datetime(["2025-01-31", "2025-02-28"]))
    parsed_idx = parse_openap_ls_wide(dt_indexed, in_percent=True)
    assert list(parsed_idx["BM"]) == pytest.approx([0.005, -0.002])


def test_openap_months_become_public_with_their_release_not_at_month_end(openap_client: OpenAssetPricingClient):
    # The data comes out once a year. A month counted as known one business day after it ended, so a prior
    # "as of" a date read up to 20 months that nobody had.
    months = pd.to_datetime(["2020-12-31", "2021-01-31", "2021-12-31", "2022-01-31", "2025-12-31", "2026-01-31"])
    expected = ["2021-04-30", "2022-03-31", "2022-03-31", "2023-08-31", "2026-10-31", "2027-10-31"]
    assert list(openap_available_from(months)) == [pd.Timestamp(d) for d in expected]
    # a number of business days is still the caller's own assumption
    assert list(openap_available_from(months[:2], publication_lag_bdays=1)) == [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-02-01")]

    # the readers use the releases by default: in July 2025 the newest public month was December 2023
    assert openap_client.long_short_returns(as_of="2025-07-15").index[-1] == pd.Timestamp("2023-12-31")
    assert openap_client.long_short_returns(as_of="2025-10-31").index[-1] == pd.Timestamp("2024-12-31")
    assert openap_client.long_short_returns(as_of="2026-12-22").index[-1] == pd.Timestamp("2025-12-31")

    # a prior as of September 2026 does not move when the months of 2025, not yet released then, are changed
    themes = openap_client.theme_returns()
    changed = themes.copy()
    changed.loc[changed.index >= "2025-01-01"] *= -5.0
    pd.testing.assert_frame_equal(openap_long_run_premia(themes, as_of="2026-09-15", min_months=24),
                                  openap_long_run_premia(changed, as_of="2026-09-15", min_months=24))
    pd.testing.assert_series_equal(openap_factor_momentum_prior(themes, as_of="2026-09-15", max_stale_months=None),
                                   openap_factor_momentum_prior(changed, as_of="2026-09-15", max_stale_months=None))

    # momentum older than six months is switched off by default: after the release of October 2026 the
    # newest month is eleven months old
    assert openap_factor_momentum_prior(themes, as_of="2026-11-16").isna().all()
    assert openap_factor_momentum_prior(themes, as_of="2026-11-16", max_stale_months=12).notna().all()


# ---------------------------------------------------------------------------
# 2. Finnhub Client & Point-in-Time Panel Offline Fixtures & Tests
# ---------------------------------------------------------------------------


class _ErrorTransport(FakeTransport):
    def __init__(self, status_code: int = 429):
        super().__init__({})
        self.status_code = status_code

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        self.headers.append(dict(headers))
        raise urllib.error.HTTPError(url, self.status_code, "Too Many Requests", hdrs=None, fp=None)


def test_finnhub_header_auth_never_leaks_key_and_maps_429_to_quota_error(tmp_path, monkeypatch):
    secret = "fh_test_super_secret_key_98765"
    monkeypatch.delenv(FINNHUB_API_KEY_ENV, raising=False)
    with pytest.raises(DataSourceError, match=FINNHUB_API_KEY_ENV):
        FinnhubClient(cache_dir=tmp_path)

    earn_url = f"{FINNHUB_API_URL}/stock/earnings?symbol=AAPL"
    quote_url = f"{FINNHUB_API_URL}/quote?symbol=AAPL"
    # 2025-12-11 20:30:00 America/New_York = 2025-12-12 01:30:00 UTC (1765503000) -> must stay 2025-12-11 NY session!
    ts_after_hours_et = int(pd.Timestamp("2025-12-11 20:30:00", tz="America/New_York").timestamp())
    routes = {
        earn_url: json.dumps(
            [
                {
                    "actual": 1.64,
                    "estimate": 1.60,
                    "period": "2025-03-31",
                    "quarter": 2,
                    "surprise": 0.04,
                    "surprisePercent": 2.5,
                    "symbol": "AAPL",
                    "year": 2025,
                }
            ]
        ).encode("utf-8"),
        quote_url: json.dumps(
            {"c": 228.5, "pc": 226.0, "o": 227.0, "h": 229.0, "l": 226.5, "t": ts_after_hours_et}
        ).encode("utf-8"),
    }
    transport = FakeTransport(routes)
    http = HttpClient(user_agent="factorlab-tests", cache_dir=tmp_path / "http", backoff=0.0, transport=transport)
    client = FinnhubClient(api_key=secret, cache_dir=tmp_path / "fh", http=http)

    earn = client.earnings_surprises("aapl")
    q = client.quote("AAPL")
    assert len(earn) == 1 and float(earn.loc[0, "surprise_pct"]) == pytest.approx(2.5)
    assert q["close"] == pytest.approx(228.5) and q["symbol"] == "AAPL"
    assert q["date"] == pd.Timestamp("2025-12-11")

    # API key must be sent strictly in X-Finnhub-Token header and NEVER appear in URLs or cache filenames
    assert len(transport.calls) == 2
    for called_url, sent_headers in zip(transport.calls, transport.headers):
        assert secret not in called_url
        assert "token=" not in called_url.lower()
        assert sent_headers.get("X-Finnhub-Token") == secret
    for p in tmp_path.rglob("*"):
        assert secret not in p.name

    # HTTP 429 and JSON {"error": "API limit reached"} both raise DataQuotaError without leaking secret
    http_429 = HttpClient(user_agent="factorlab-tests", cache_dir=False, backoff=0.0, transport=_ErrorTransport(429))
    c_429 = FinnhubClient(api_key=secret, cache_dir=False, http=http_429)
    with pytest.raises(DataQuotaError) as exc_info:
        c_429.quote("AAPL")
    assert secret not in str(exc_info.value)

    err_routes = {quote_url: json.dumps({"error": "API limit reached. Please try again later."}).encode("utf-8")}
    c_json_limit = FinnhubClient(api_key=secret, cache_dir=False, http=make_http(err_routes))
    with pytest.raises(DataQuotaError):
        c_json_limit.quote("AAPL")


def test_finnhub_pit_archive_preserves_older_quarters_and_first_observed_values(tmp_path):
    url = f"{FINNHUB_API_URL}/stock/earnings?symbol=MSFT"
    old_payload = [
        {"period": "2024-03-31", "actual": 2.94, "estimate": 2.82, "surprise": 0.12, "surprisePercent": 4.2553, "quarter": 3, "year": 2024},
        {"period": "2024-06-30", "actual": 2.95, "estimate": 2.93, "surprise": 0.02, "surprisePercent": 0.6826, "quarter": 4, "year": 2024},
    ]
    # Simulate Finnhub free tier rolling window later dropping 2024-03-31 AND retroactively revising 2024-06-30
    newer_payload = [
        {"period": "2024-06-30", "actual": 3.50, "estimate": 2.93, "surprise": 0.57, "surprisePercent": 19.45, "quarter": 4, "year": 2024},
        {"period": "2024-09-30", "actual": 3.30, "estimate": 3.10, "surprise": 0.20, "surprisePercent": 6.4516, "quarter": 1, "year": 2025},
    ]
    c1 = FinnhubClient(api_key="k", cache_dir=tmp_path, http=make_http({url: json.dumps(old_payload).encode()}))
    df1 = c1.earnings_surprises("MSFT")
    assert len(df1) == 2

    c2 = FinnhubClient(api_key="k", cache_dir=tmp_path, http=make_http({url: json.dumps(newer_payload).encode()}))
    df2 = c2.earnings_surprises("MSFT")
    assert list(df2["period"].dt.strftime("%Y-%m-%d")) == ["2024-03-31", "2024-06-30", "2024-09-30"]
    # First-observed finite snapshot for 2024-06-30 is preserved against retroactive vendor revision
    assert float(df2.loc[df2["period"] == "2024-06-30", "surprise_pct"].iloc[0]) == pytest.approx(0.6826)


def test_finnhub_pit_panel_enforces_strict_publication_lags_and_calendar_month_windows(tmp_path):
    sessions = pd.bdate_range("2025-01-02", "2025-07-15")
    ins_url = f"{FINNHUB_API_URL}/stock/insider-sentiment?symbol=AAPL&from=2023-11-29&to=2025-07-15"
    rec_url = f"{FINNHUB_API_URL}/stock/recommendation?symbol=AAPL"
    earn_url = f"{FINNHUB_API_URL}/stock/earnings?symbol=AAPL"

    routes = {
        ins_url: json.dumps(
            {
                "symbol": "AAPL",
                "data": [
                    {"symbol": "AAPL", "year": 2025, "month": 1, "change": 5000, "mspr": 24.0},
                    {"symbol": "AAPL", "year": 2025, "month": 2, "change": 8000, "mspr": 36.0},
                    # Inactive March/April omitted by Finnhub; May 2025 (4 calendar months after Jan) must NOT average Jan/Feb!
                    {"symbol": "AAPL", "year": 2025, "month": 5, "change": -2000, "mspr": -12.0},
                ],
            }
        ).encode("utf-8"),
        rec_url: json.dumps(
            [
                {"period": "2025-01-01", "strongBuy": 10, "buy": 10, "hold": 5, "sell": 0, "strongSell": 0},
                {"period": "2025-02-01", "strongBuy": 15, "buy": 10, "hold": 0, "sell": 0, "strongSell": 0},
                # 4-month calendar gap to June -> revision must be NaN (stale > 3 calendar months), not June minus Feb!
                {"period": "2025-06-01", "strongBuy": 5, "buy": 5, "hold": 15, "sell": 0, "strongSell": 0},
            ]
        ).encode("utf-8"),
        earn_url: json.dumps(
            [
                # Fiscal quarter ended 2025-03-31: announced on 2025-05-01 -> must NOT be visible in April!
                {"period": "2025-03-31", "actual": 1.65, "estimate": 1.50, "surprise": 0.15, "surprisePercent": 10.0, "quarter": 2, "year": 2025},
            ]
        ).encode("utf-8"),
    }
    client = FinnhubClient(api_key="k", cache_dir=tmp_path, http=make_http(routes))

    # Include an unrelated early 8-K 3 days after period-end (2025-04-03 < period + 12d) + real earnings 8-K on 2025-05-01
    idx = pd.MultiIndex.from_product([sessions, ["AAPL"]], names=["date", "ticker"])
    ann = pd.Series(0.0, index=idx)
    ann.loc[(pd.Timestamp("2025-04-03"), "AAPL")] = 1.0
    ann.loc[(pd.Timestamp("2025-05-01"), "AAPL")] = 1.0

    panel_df, info = finnhub_pit_panel(
        client,
        ["AAPL"],
        sessions,
        earnings_announcements=ann,
        insider_lag_bdays=10,
        recommendation_lag_bdays=3,
        earnings_lag_bdays=1,
    )
    assert list(panel_df.columns) == list(FINNHUB_PANEL_COLUMNS)
    assert info["tickers_with_insider"] == 1
    assert info["tickers_with_recommendations"] == 1
    assert info["tickers_with_earnings"] == 1

    aapl = panel_df.xs("AAPL", level="ticker")
    # 1. Insider January 2025 (month_end 2025-01-31) + 10 BDays -> 2025-02-14; May 2025 + 10 BDays -> 2025-06-13 (-12.0 alone)
    assert aapl.loc[:"2025-02-13", "finnhub_insider_mspr"].isna().all()
    assert aapl.loc["2025-02-14", "finnhub_insider_mspr"] == pytest.approx(24.0)
    assert aapl.loc["2025-06-16", "finnhub_insider_mspr"] == pytest.approx(-12.0)

    # 2. Recommendation bucket "2025-01-01" covers Jan 2025 -> MonthEnd(2025-01-31) + 3 BDays = 2025-02-05
    assert aapl.loc[:"2025-02-04", "finnhub_analyst_consensus"].isna().all()
    expected_jan = (2.0 * 10 + 1.0 * 10) / 25.0
    assert aapl.loc["2025-02-05", "finnhub_analyst_consensus"] == pytest.approx(expected_jan)
    # February revision becomes active after MonthEnd(2025-02-28) + 3 BDays = 2025-03-05
    expected_feb = (2.0 * 15 + 1.0 * 10) / 25.0
    assert aapl.loc["2025-03-05", "finnhub_analyst_revision"] == pytest.approx(expected_feb - expected_jan)
    # June revision (>3 calendar months after Feb) is NaN on 2025-07-07 (after prior 90-bday Feb revision expires on ~2025-07-09)
    assert aapl.loc["2025-07-11", "finnhub_analyst_revision"] != pytest.approx(
        (2.0 * 5 + 1.0 * 5) / 25.0 - expected_feb
    )
    assert np.isnan(aapl.loc["2025-07-11", "finnhub_analyst_revision"])

    # 3. Early 2025-04-03 8-K (< period + 12d) is ignored; real 2025-05-01 announcement + 1 BDay = 2025-05-02
    assert aapl.loc[:"2025-05-01", "finnhub_eps_surprise_pct"].isna().all()
    assert aapl.loc["2025-05-02", "finnhub_eps_surprise_pct"] == pytest.approx(10.0)

    # Without announcement dates, conservative default fallback lag is 90 calendar days after 2025-03-31 -> 2025-06-29 (Mon 2025-06-30)
    panel_fb, _ = finnhub_pit_panel(client, ["AAPL"], sessions, earnings_announcements=None)
    aapl_fb = panel_fb.xs("AAPL", level="ticker")
    assert aapl_fb.loc[:"2025-06-27", "finnhub_eps_surprise_pct"].isna().all()
    assert aapl_fb.loc["2025-06-30", "finnhub_eps_surprise_pct"] == pytest.approx(10.0)

    # Parser unit checks on empty inputs
    assert parse_finnhub_earnings([]).empty
    assert parse_finnhub_recommendations([]).empty
    assert parse_finnhub_insider_sentiment({"data": []}).empty


def _rec(period, strong_buy, buy, hold):
    return {"period": period, "strongBuy": strong_buy, "buy": buy, "hold": hold, "sell": 0, "strongSell": 0}


def _finnhub_on(day, tmp_path, routes):
    client = FinnhubClient(api_key="k", cache_dir=tmp_path, http=make_http({u: json.dumps(v).encode() for u, v in routes.items()}))
    client._today = lambda: pd.Timestamp(day)
    return client


def test_finnhub_archive_does_not_freeze_a_month_that_is_still_open(tmp_path):
    # On 22 December the bucket of December holds three weeks of the month. The archive kept that first
    # value for ever; a month that has closed must keep its first value, an open one must not.
    url = f"{FINNHUB_API_URL}/stock/recommendation?symbol=AAPL"
    first = _finnhub_on("2026-12-22", tmp_path, {url: [_rec("2026-11-01", 10, 10, 5), _rec("2026-12-01", 5, 5, 15)]})
    seen_first = first.recommendation_trends("AAPL")
    assert list(seen_first["strong_buy"]) == [10.0, 5.0]

    # the panel does not use the open month, also when nothing replaces it later
    sessions = pd.bdate_range("2026-11-02", "2027-01-29")
    stale = _finnhub_on("2027-01-29", tmp_path / "copy", {url: [_rec("2026-11-01", 10, 10, 5), _rec("2026-12-01", 5, 5, 15)]})
    stale._today = lambda: pd.Timestamp("2026-12-22")
    stale.recommendation_trends("AAPL")
    stale.http = make_http({url: b"[]"})
    stale._today = lambda: pd.Timestamp("2027-01-29")
    panel, _ = finnhub_pit_panel(stale, ["AAPL"], sessions)
    consensus = panel.xs("AAPL", level="ticker")["finnhub_analyst_consensus"]
    november = (2.0 * 10 + 10) / 25.0
    assert consensus.loc["2026-12-03":].dropna().eq(november).all() and consensus.loc["2027-01-06"] == pytest.approx(november)

    # the next run after the month end: December is replaced, November (closed when first seen) is not
    second = _finnhub_on("2027-01-05", tmp_path, {url: [_rec("2026-11-01", 1, 1, 1), _rec("2026-12-01", 12, 8, 5)]})
    seen_second = second.recommendation_trends("AAPL")
    assert list(seen_second["strong_buy"]) == [10.0, 12.0]
    assert seen_second.attrs["observed_dates"][pd.Timestamp("2026-12-01")] == "2027-01-05"
    assert seen_second.attrs["observed_dates"][pd.Timestamp("2026-11-01")] == "2026-12-22"
    # and from then on December keeps that value
    third = _finnhub_on("2027-02-10", tmp_path, {url: [_rec("2026-12-01", 20, 0, 0)]})
    assert list(third.recommendation_trends("AAPL")["strong_buy"]) == [10.0, 12.0]
    panel, info = finnhub_pit_panel(third, ["AAPL"], sessions)
    december = (2.0 * 12 + 8) / 25.0
    assert panel.xs("AAPL", level="ticker")["finnhub_analyst_consensus"].loc["2027-01-06"] == pytest.approx(december)
    # November was first seen three weeks after it could be used: today's version standing in for history
    assert info["records_backfilled"]["recommendations"] == 1


def test_a_large_universe_is_gone_through_in_turn_when_the_requests_are_limited(tmp_path):
    # With a cap on requests the same first stocks of the alphabet were asked for every day and the rest never.
    names = ["AAA", "BBB", "CCC"]
    asked = []

    def answer(url, headers, timeout):
        asked.append(urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["symbol"][0])
        if "recommendation" in url:
            return json.dumps([_rec("2026-10-01", 10, 10, 5)]).encode()
        return b'{"data": []}' if "insider" in url else b"[]"

    client = FinnhubClient(api_key="k", cache_dir=tmp_path, http=HttpClient(cache_dir=tmp_path, transport=answer))
    client._today = lambda: pd.Timestamp("2026-12-10")
    sessions = pd.bdate_range("2026-11-02", "2026-12-10")
    covered = []
    for run in range(4):
        asked.clear()
        panel, info = finnhub_pit_panel(client, names, sessions, max_requests=3)
        assert asked == [names[run % 3]] * 3 and info["requests_spent"] == 3
        assert info["tickers_queried"] == 1 and info["tickers_from_archive"] == 2 and not info["quota_stopped"]
        assert client.archive_only is False
        have = panel["finnhub_analyst_consensus"].groupby(level="ticker").count()
        covered.append(int((have > 0).sum()))
        for path in tmp_path.rglob("*"):              # the next day: every stored answer is a day older
            if path.is_file():
                os.utime(path, (path.stat().st_mtime - 90_000.0,) * 2)
    assert covered == [1, 2, 3, 3]                    # what was collected before stays in use


def test_finnhub_archive_is_replaced_in_one_step_and_an_unreadable_file_is_kept(tmp_path, monkeypatch):
    import factorlab.data.sources.finnhub as finnhub_module

    url = f"{FINNHUB_API_URL}/stock/earnings?symbol=MSFT"
    row = {"period": "2024-06-30", "actual": 2.95, "estimate": 2.93, "surprise": 0.02, "surprisePercent": 0.6826, "quarter": 4, "year": 2024}
    archive = tmp_path / "pit_archive" / "earnings" / "MSFT.csv"
    client = _finnhub_on("2024-08-01", tmp_path, {url: [row]})
    client.earnings_surprises("MSFT")
    good = archive.read_bytes()
    assert [p.name for p in archive.parent.iterdir()] == ["MSFT.csv"] and client.archive_issues == []

    # a write that fails half way leaves the file as it was, and says so
    def no_replace(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(finnhub_module.os, "replace", no_replace)
    later = dict(row, period="2024-09-30", quarter=1, year=2025)
    failing = _finnhub_on("2024-11-01", tmp_path, {url: [row, later]})
    assert len(failing.earnings_surprises("MSFT")) == 2
    assert archive.read_bytes() == good and [p.name for p in archive.parent.iterdir()] == ["MSFT.csv"]
    assert failing.archive_issues and "could not be written" in failing.archive_issues[0]
    monkeypatch.undo()

    # a quarter first seen with its estimate only takes its reported figure when that arrives
    ahead = dict(row, period="2024-12-31", actual=None, surprise=None, surprisePercent=None, quarter=2, year=2025)
    _finnhub_on("2024-11-01", tmp_path, {url: [row, ahead]}).earnings_surprises("MSFT")
    reported = dict(ahead, actual=3.23, surprise=0.30, surprisePercent=10.24)
    filled = _finnhub_on("2025-01-30", tmp_path, {url: [dict(row, actual=9.99), reported]}).earnings_surprises("MSFT")
    assert list(filled["actual"]) == [2.95, 3.23]          # and the quarter already reported keeps its first figure

    # a file that cannot be read is set aside, not written over
    archive.write_bytes(b"\x00\xff not a csv \x00")
    recovering = _finnhub_on("2024-11-02", tmp_path, {url: [later]})
    assert list(recovering.earnings_surprises("MSFT")["period"]) == [pd.Timestamp("2024-09-30")]
    kept = archive.with_name("MSFT.csv.unreadable-20241102")
    assert kept.read_bytes() == b"\x00\xff not a csv \x00"
    assert "could not be read" in recovering.archive_issues[0]
    assert pd.read_csv(archive)["period"].tolist() == ["2024-09-30"]


def test_finnhub_quarters_off_the_calendar_meet_their_own_announcement(tmp_path):
    # Finnhub labels a quarter with the end of the calendar quarter it ends in. The quarter this company
    # closed on 25 October and reported on 18 November is labelled 31 December (figures of December 2026).
    def quarter(period, actual, estimate):
        return {"period": period, "actual": actual, "estimate": estimate, "surprise": actual - estimate,
                "surprisePercent": (actual - estimate) / estimate * 100.0, "quarter": 1, "year": 2027}

    rows = [quarter("2026-03-31", 1.62, 1.5634), quarter("2026-06-30", 1.87, 1.7922),
            quarter("2026-09-30", 2.22, 2.1384), quarter("2026-12-31", 2.68, 2.5252)]
    surprise = [(r["actual"] - r["estimate"]) / r["estimate"] * 100.0 for r in rows]
    sessions = pd.bdate_range("2026-01-02", "2026-12-22")
    routes = {
        f"{FINNHUB_API_URL}/stock/earnings?symbol=NVDA": rows,
        f"{FINNHUB_API_URL}/stock/earnings?symbol=CALQ": rows[:3],
        f"{FINNHUB_API_URL}/stock/recommendation?symbol=NVDA": [], f"{FINNHUB_API_URL}/stock/recommendation?symbol=CALQ": [],
        f"{FINNHUB_API_URL}/stock/insider-sentiment?symbol=NVDA&from=2024-11-28&to=2026-12-22": {"data": []},
        f"{FINNHUB_API_URL}/stock/insider-sentiment?symbol=CALQ&from=2024-11-28&to=2026-12-22": {"data": []},
    }
    idx = pd.MultiIndex.from_product([sessions, ["NVDA", "CALQ"]], names=["date", "ticker"])
    flags = pd.Series(0.0, index=idx)
    for day in ("2026-02-25", "2026-05-27", "2026-08-26", "2026-11-18"):
        flags.loc[(pd.Timestamp(day), "NVDA")] = 1.0
    for day in ("2026-04-28", "2026-07-28", "2026-10-27"):       # a company on the calendar, four weeks after the quarter
        flags.loc[(pd.Timestamp(day), "CALQ")] = 1.0

    client = _finnhub_on("2026-12-22", tmp_path, routes)
    panel, info = finnhub_pit_panel(client, ["NVDA", "CALQ"], sessions, earnings_announcements=flags)
    assert info["earnings_period_shift"] == {"NVDA": 2}
    nvda = panel.xs("NVDA", level="ticker")["finnhub_eps_surprise_pct"]
    assert nvda.loc[:"2026-02-25"].isna().all()
    for announced, value in zip(("2026-02-26", "2026-05-28", "2026-08-27", "2026-11-19"), surprise):
        assert nvda.loc[announced] == pytest.approx(value)
    # the figure of the quarter reported in November is not shown as the news of August
    assert nvda.loc["2026-11-18"] == pytest.approx(surprise[2])
    calq = panel.xs("CALQ", level="ticker")["finnhub_eps_surprise_pct"]
    assert calq.loc["2026-04-28":"2026-04-28"].isna().all() and calq.loc["2026-04-29"] == pytest.approx(surprise[0])
    assert calq.loc["2026-10-28"] == pytest.approx(surprise[2])

    # with the quarter ends of the filings the same dates, also when the flags are missing: 90 days after the true end
    ends = {"NVDA": ["2026-01-25", "2026-04-26", "2026-07-26", "2026-10-25"]}
    by_filings, info2 = finnhub_pit_panel(client, ["NVDA"], sessions, earnings_announcements=flags, fiscal_period_ends=ends)
    pd.testing.assert_series_equal(by_filings.xs("NVDA", level="ticker")["finnhub_eps_surprise_pct"], nvda)
    assert info2["earnings_period_shift"] == {"NVDA": 2}
    no_flags, _ = finnhub_pit_panel(client, ["NVDA"], sessions, fiscal_period_ends=ends)
    late = no_flags.xs("NVDA", level="ticker")["finnhub_eps_surprise_pct"]
    assert late.loc[:"2026-04-24"].isna().all() and late.loc["2026-04-27"] == pytest.approx(surprise[0])   # 25 Jan + 90 days

    # a pre-announcement and the release within 30 days: the surprise waits for the release
    flags.loc[(pd.Timestamp("2026-11-05"), "NVDA")] = 1.0
    with_early, _ = finnhub_pit_panel(client, ["NVDA"], sessions, earnings_announcements=flags)
    early = with_early.xs("NVDA", level="ticker")["finnhub_eps_surprise_pct"]
    assert early.loc["2026-11-06":"2026-11-18"].eq(surprise[2]).all() and early.loc["2026-11-19"] == pytest.approx(surprise[3])


def test_finnhub_first_seen_only_and_a_refused_key(tmp_path):
    sessions = pd.bdate_range("2026-06-01", "2026-12-18")
    ins_url = f"{FINNHUB_API_URL}/stock/insider-sentiment?symbol=AAPL&from=2025-04-27&to=2026-12-18"
    routes = {
        ins_url: {"data": [{"symbol": "AAPL", "year": 2026, "month": 6, "change": 100, "mspr": 20.0},
                           {"symbol": "AAPL", "year": 2026, "month": 11, "change": -50, "mspr": -40.0}]},
        f"{FINNHUB_API_URL}/stock/recommendation?symbol=AAPL": [],
        f"{FINNHUB_API_URL}/stock/earnings?symbol=AAPL": [],
    }
    client = _finnhub_on("2026-12-18", tmp_path, routes)
    panel, info = finnhub_pit_panel(client, ["AAPL"], sessions)
    mspr = panel.xs("AAPL", level="ticker")["finnhub_insider_mspr"]
    assert mspr.loc["2026-07-15"] == pytest.approx(20.0) and mspr.loc["2026-12-18"] == pytest.approx(-40.0)
    assert info["records_backfilled"]["insider"] == 1        # June was first seen five months late, November within the week
    strict, _ = finnhub_pit_panel(client, ["AAPL"], sessions, first_seen_only=True)
    seen = strict.xs("AAPL", level="ticker")["finnhub_insider_mspr"]
    assert seen.loc[:"2026-12-17"].isna().all() and seen.loc["2026-12-18"] == pytest.approx(-40.0)

    # an invalid key is refused on the first call: one request, not three per stock
    class Refusing:
        def __init__(self):
            self.n_requests = 0

        def get_json(self, url, **kwargs):
            self.n_requests += 1
            error = DataSourceError("answered HTTP 401.")
            error.status = 401
            raise error

    refused = FinnhubClient(api_key="wrong", cache_dir=False, http=Refusing())
    _, info = finnhub_pit_panel(refused, ["AAPL", "MSFT", "NVDA"], sessions)
    assert info["auth_failed"] and info["requests_spent"] == 1 and info["tickers_queried"] == 1


# ---------------------------------------------------------------------------
# 3. Live Integration Checks (Skipped Offline or Without Optional Keys)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("FACTORLAB_SKIP_LIVE_DATA") == "1",
    reason="live data tests disabled by FACTORLAB_SKIP_LIVE_DATA",
)
def test_openap_live_huggingface_signal_doc_and_ls_returns(tmp_path):
    client = OpenAssetPricingClient(cache_dir=tmp_path)
    try:
        doc = client.signal_doc(predictors_only=True)
        ls = client.long_short_returns(predictors=["BM", "Mom12m", "GP"], start="2020-01-01", as_of="2026-12-01")
    except DataSourceError as exc:
        if any(tok in str(exc).lower() for tok in ("could not reach", "http 403", "http 429", "http 503", "timed out")):
            pytest.skip(f"OpenAP Hugging Face host unreachable: {exc}")
        raise
    assert len(doc) >= 200
    assert list(ls.columns) == ["BM", "Mom12m", "GP"] and len(ls) >= 48
    assert ls["Mom12m"].abs().max() < 1.0  # decimal monthly returns, not raw %


@pytest.mark.skipif(
    os.environ.get("FACTORLAB_SKIP_LIVE_DATA") == "1" or not os.environ.get(FINNHUB_API_KEY_ENV, "").strip(),
    reason=f"requires live network and {FINNHUB_API_KEY_ENV}",
)
def test_finnhub_live_quote_and_recommendations(tmp_path):
    client = FinnhubClient(cache_dir=tmp_path)
    try:
        q = client.quote("AAPL")
        rec = client.recommendation_trends("AAPL")
    except DataQuotaError as exc:
        pytest.skip(f"Finnhub free rate limit reached: {exc}")
    except DataSourceError as exc:
        if any(tok in str(exc).lower() for tok in ("could not reach", "http 403", "http 429", "http 503")):
            pytest.skip(f"Finnhub unreachable: {exc}")
        raise
    assert np.isfinite(q["close"]) and q["close"] > 0.0
    assert not rec.empty and "consensus_score" in rec.columns


def test_parse_finnhub_earnings_preserves_sign_on_negative_and_zero_estimates():
    from factorlab.data.sources.finnhub import parse_finnhub_earnings

    df = parse_finnhub_earnings(
        [
            # Negative estimate beat: actual -0.05 vs estimate -0.20 (+0.15 beat); vendor surprisePercent divides by -0.20 -> -75.0
            {"period": "2025-03-31", "actual": -0.05, "estimate": -0.20, "surprise": 0.15, "surprisePercent": -75.0, "quarter": 1, "year": 2025},
            # Negative estimate miss: actual -0.35 vs estimate -0.20 (-0.15 miss); vendor surprisePercent divides by -0.20 -> +75.0
            {"period": "2025-06-30", "actual": -0.35, "estimate": -0.20, "surprise": -0.15, "surprisePercent": 75.0, "quarter": 2, "year": 2025},
            # Zero estimate beat: actual +0.10 vs estimate 0.00 (+0.10 beat -> floored at $0.05 denom -> +200%)
            {"period": "2025-09-30", "actual": 0.10, "estimate": 0.00, "surprise": 0.10, "surprisePercent": None, "quarter": 3, "year": 2025},
        ]
    )
    assert float(df.loc[0, "surprise"]) == pytest.approx(0.15)
    assert float(df.loc[0, "surprise_pct"]) == pytest.approx(75.0)
    assert float(df.loc[1, "surprise"]) == pytest.approx(-0.15)
    assert float(df.loc[1, "surprise_pct"]) == pytest.approx(-75.0)
    assert float(df.loc[2, "surprise"]) == pytest.approx(0.10)
    assert float(df.loc[2, "surprise_pct"]) == pytest.approx(200.0)


def test_finnhub_analyst_dispersion_and_breadth_formulas_and_legacy_archive_backcompat(tmp_path):
    sessions = pd.bdate_range("2025-01-02", "2025-07-15")
    ins_url = "https://finnhub.io/api/v1/stock/insider-sentiment?symbol=MSFT&from=2024-01-01&to=2025-07-15"
    rec_url = "https://finnhub.io/api/v1/stock/recommendation?symbol=MSFT"
    earn_url = "https://finnhub.io/api/v1/stock/earnings?symbol=MSFT&limit=20"

    routes = {
        ins_url: json.dumps({"data": []}).encode("utf-8"),
        rec_url: json.dumps(
            [
                # Jan: 2 analysts only (<3) -> dispersion must be NaN, bull_breadth = (1 + 1 - 0 - 0)/2 = 1.0
                {"period": "2025-01-01", "strongBuy": 1, "buy": 1, "hold": 0, "sell": 0, "strongSell": 0},
                # Feb: 4 analysts polarized (2 strongBuy=+2, 2 strongSell=-2) -> mean=0.0, var=4.0, dispersion=2.0, breadth=0.0
                {"period": "2025-02-01", "strongBuy": 2, "buy": 0, "hold": 0, "sell": 0, "strongSell": 2},
                # Mar: 4 analysts unanimous buy (+1) -> mean=1.0, var=0.0, dispersion=0.0, breadth=1.0
                {"period": "2025-03-01", "strongBuy": 0, "buy": 4, "hold": 0, "sell": 0, "strongSell": 0},
            ]
        ).encode("utf-8"),
        earn_url: json.dumps([]).encode("utf-8"),
    }
    client = FinnhubClient(api_key="k", cache_dir=tmp_path, http=make_http(routes))

    # Pre-seed a legacy 4-column recommendation pit_archive CSV lacking rating_dispersion / bull_breadth
    legacy_dir = tmp_path / "pit_archive" / "recommendations"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "period": "2024-12-01",
                "strong_buy": 3,
                "buy": 0,
                "hold": 0,
                "sell": 0,
                "strong_sell": 1,
                "total_analysts": 4,
                "consensus_score": 1.0,
                "observed_date": "2025-01-05",
            }
        ]
    ).to_csv(legacy_dir / "MSFT.csv", index=False)

    panel_df, _ = finnhub_pit_panel(client, ["MSFT"], sessions, recommendation_lag_bdays=3)
    assert len(FINNHUB_PANEL_COLUMNS) == 6
    msft = panel_df.xs("MSFT", level="ticker")

    # Legacy Dec 2024 row (3 strongBuy=+2, 1 strongSell=-2 -> mean=1.0, E[r^2]=(12+4)/4=4.0 -> sd=sqrt(3)) derived on the fly!
    assert msft.loc["2025-01-07", "finnhub_analyst_dispersion"] == pytest.approx(np.sqrt(3.0))
    # Jan 2025 row has only 2 analysts -> dispersion becomes NaN once Jan publishes (2025-02-05) if not ffilled?
    # Note: raw Jan row has NaN dispersion; ffill(limit=90) carries last known valid dispersion unless absent.
    parsed = parse_finnhub_recommendations(json.loads(routes[rec_url].decode("utf-8")))
    assert np.isnan(parsed.loc[0, "rating_dispersion"])
    assert float(parsed.loc[1, "rating_dispersion"]) == pytest.approx(2.0)
    assert float(parsed.loc[2, "rating_dispersion"]) == pytest.approx(0.0)

    # Feb 2025 publishes MonthEnd(2025-02-28) + 3 BDays = 2025-03-05 -> dispersion = 2.0,
    # breadth = 0.5*0.0 + 0.5*(Feb 0.0 - Dec 0.5) = -0.25
    assert msft.loc["2025-03-05", "finnhub_analyst_dispersion"] == pytest.approx(2.0)
    assert msft.loc["2025-03-05", "finnhub_analyst_breadth"] == pytest.approx(-0.25)
    # Mar 2025 publishes MonthEnd(2025-03-31) + 3 BDays = 2025-04-03 -> dispersion = 0.0,
    # breadth = 0.5*1.0 + 0.5*(Mar 1.0 - Dec 0.5) = 0.75
    assert msft.loc["2025-04-03", "finnhub_analyst_dispersion"] == pytest.approx(0.0)
    assert msft.loc["2025-04-03", "finnhub_analyst_breadth"] == pytest.approx(0.75)


