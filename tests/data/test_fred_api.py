"""FRED through its API (with a key) and the macro series of the risk model, on answers in the real layout (no network)."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
from typing import Dict, List, Mapping

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import US_MACRO_SERIES, DataSourceError, FredClient
from factorlab.data.sources._http import DataNotFoundError, HttpClient
from factorlab.data.sources.fred import FRED_API_KEY_ENV, FRED_API_URL, FRED_CSV_URL, _parse_fred_json
from factorlab.risk.characteristics import macro_shocks
from tests.data.free_data_fixtures import FRED_CSV_NEW, make_http

KEY = "0123456789abcdef0123456789abcdef"
OBSERVATIONS = {
    "DGS10": [("2024-01-02", "3.95"), ("2024-01-03", "3.91"), ("2024-01-04", "3.99"), ("2024-01-05", "4.05"), ("2024-01-08", "4.01")],
    # no oil price on the 5th yet, and FRED writes a missing value as a dot
    "DCOILWTICO": [("2024-01-02", "70.62"), ("2024-01-03", "72.97"), ("2024-01-04", "."), ("2024-01-08", "71.13")],
    "DTWEXBGS": [("2024-01-02", "119.6"), ("2024-01-03", "120.2"), ("2024-01-04", "120.1"), ("2024-01-05", "119.9"), ("2024-01-08", "119.8")],
}


class FakeFred:
    """Answers like the API: JSON observations of the window asked for, HTTP 400 for a wrong key or an unknown series."""

    def __init__(self, key: str = KEY, fail_with: int = 0):
        self.key, self.fail_with = key, fail_with
        self.calls: List[Dict[str, str]] = []
        self.urls: List[str] = []

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        parsed = urllib.parse.urlsplit(url)
        assert url.startswith(FRED_API_URL + "?")
        query = dict(urllib.parse.parse_qsl(parsed.query))
        self.calls.append(query)
        self.urls.append(url)
        if self.fail_with:
            raise urllib.error.HTTPError(url, self.fail_with, "error", hdrs=None, fp=None)
        if query.get("api_key") != self.key or query.get("series_id") not in OBSERVATIONS:
            raise urllib.error.HTTPError(url, 400, "Bad Request", hdrs=None, fp=None)
        lo, hi = query.get("observation_start", "0000"), query.get("observation_end", "9999")
        rows = [{"realtime_start": "2024-02-01", "realtime_end": "2024-02-01", "date": day, "value": value}
                for day, value in OBSERVATIONS[query["series_id"]] if lo <= day <= hi]
        return json.dumps({"observation_start": lo, "count": len(rows), "observations": rows}).encode()


def _client(tmp_path=None, fred=None, api_key=KEY):
    fred = fred or FakeFred()
    http = HttpClient(user_agent="factorlab-tests", cache_dir=tmp_path if tmp_path is not None else False, backoff=0.0,
                      max_retries=2, transport=fred)
    return FredClient(http=http, api_key=api_key), fred


def test_a_series_is_read_from_the_api_when_there_is_a_key():
    client, fred = _client()
    assert client.uses_api
    series = client.series("DCOILWTICO", "2024-01-02", "2024-01-08")
    assert series.name == "DCOILWTICO" and series.index.name == "date" and series.dtype == float
    assert series.index.tolist() == [pd.Timestamp(d) for d in ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-08")]
    assert series.loc["2024-01-03"] == 72.97 and np.isnan(series.loc["2024-01-04"])
    assert fred.calls[-1] == {"series_id": "DCOILWTICO", "file_type": "json", "observation_start": "2024-01-02",
                              "observation_end": "2024-01-08", "api_key": KEY}
    assert set(client.series("DGS10").index) == {pd.Timestamp(d) for d, _ in OBSERVATIONS["DGS10"]}
    assert "observation_start" not in fred.calls[-1] and "observation_end" not in fred.calls[-1]
    lagged = client.series("DGS10", "2024-01-03", "2024-01-04", publication_lag=1)
    assert lagged.index.tolist() == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")] and lagged.tolist() == [3.91, 3.99]
    assert client.series("DGS10", "2030-01-01").empty
    with pytest.raises(ValueError, match="look into the future"):
        client.series("DGS10", publication_lag=-1)
    # the other readers of the client go through the same door
    frame = client.frame(["DGS10", "DTWEXBGS"], "2024-01-02", "2024-01-03")
    assert list(frame.columns) == ["DGS10", "DTWEXBGS"] and len(frame) == 2
    rf = client.risk_free_rate("2024-01-02", "2024-01-08", series_id="DGS10", calendar=pd.bdate_range("2024-01-02", "2024-01-08"))
    assert rf.loc["2024-01-08"] == pytest.approx(1.0401 ** (1 / 252) - 1)


def test_the_key_comes_from_the_environment_and_can_be_switched_off(monkeypatch):
    monkeypatch.delenv(FRED_API_KEY_ENV, raising=False)
    csv_url = f"{FRED_CSV_URL}?id=DGS3MO"
    assert not FredClient(http=make_http({csv_url: FRED_CSV_NEW.encode()})).uses_api
    monkeypatch.setenv(FRED_API_KEY_ENV, f"  {KEY}\n")
    client, fred = _client(api_key=None)
    assert client.uses_api and len(client.series("DGS10")) == 5 and fred.calls[-1]["api_key"] == KEY
    # an empty key asks for the CSV download, whatever the environment says
    plain = FredClient(http=make_http({csv_url: FRED_CSV_NEW.encode()}), api_key="")
    assert not plain.uses_api and len(plain.series("DGS3MO")) == 4
    monkeypatch.setenv(FRED_API_KEY_ENV, "   ")
    assert not FredClient(http=make_http({})).uses_api


def test_the_key_is_kept_out_of_the_cache_and_of_the_errors(tmp_path):
    client, fred = _client(tmp_path)
    first = client.series("DGS10", "2024-01-02", "2024-01-08")
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert len(files) == 1 and files[0].parent.name == "api.stlouisfed.org"
    assert KEY not in str(files[0]) and KEY not in files[0].read_text() and "3.95" in files[0].read_text()
    # the file is named after the address without the key: the next reader finds it whatever its key, and asks nothing
    other, other_fred = _client(tmp_path, api_key="another-key")
    pd.testing.assert_series_equal(other.series("DGS10", "2024-01-02", "2024-01-08"), first)
    assert other_fred.calls == [] and len(fred.calls) == 1
    client.series("DGS10", "2024-01-02", "2024-01-08")
    assert len(fred.calls) == 1
    # a stale copy is fetched again
    stale = FredClient(http=client.http, api_key=KEY, max_age_days=0.0)
    stale.max_age = -1.0
    stale.series("DGS10", "2024-01-02", "2024-01-08")
    assert len(fred.calls) == 2 and len([path for path in tmp_path.rglob("*") if path.is_file()]) == 1

    wrong, wrong_fred = _client(api_key="not-the-key")
    with pytest.raises(DataSourceError) as caught:
        wrong.series("DGS10")
    message = str(caught.value)
    assert "not-the-key" not in message and "api_key" not in message
    assert "series_id=DGS10" in message and "HTTP 400" in message and FRED_API_KEY_ENV in message
    assert caught.value.status == 400
    # the transport's own error names the address with the key: it must not travel with the one that is raised
    assert "not-the-key" in wrong_fred.urls[0]
    assert caught.value.__cause__ is None and caught.value.__context__ is None

    missing, _ = _client(fred=FakeFred(fail_with=404))
    with pytest.raises(DataNotFoundError) as caught:
        missing.series("DGS10")
    assert KEY not in str(caught.value) and caught.value.__context__ is None and FRED_API_KEY_ENV not in str(caught.value)
    down, down_fred = _client(fred=FakeFred(fail_with=503))
    with pytest.raises(DataSourceError) as caught:
        down.series("DGS10")
    assert KEY not in str(caught.value) and "HTTP 503" in str(caught.value) and len(down_fred.calls) == 2      # retried once


def test_an_answer_without_observations_is_refused():
    with pytest.raises(DataSourceError, match="did not return observations"):
        _parse_fred_json('{"error_code": 400, "error_message": "Bad Request. The series does not exist."}', "NOPE")
    with pytest.raises(DataSourceError, match="did not return observations"):
        _parse_fred_json("<html>Service unavailable</html>", "DGS10")
    # rows without a date are dropped, text that is not a number is missing, rows come back sorted
    odd = json.dumps({"observations": [{"date": "2024-01-03", "value": "n/a"}, {"date": "2024-01-02", "value": "1.5"},
                                       {"value": "9.9"}]})
    parsed = _parse_fred_json(odd, "X")
    assert parsed.index.tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert parsed.iloc[0] == 1.5 and np.isnan(parsed.iloc[1])
    empty = _parse_fred_json('{"observations": []}', "X")
    assert empty.empty and empty.dtype == float and isinstance(empty.index, pd.DatetimeIndex)


def test_macro_levels_are_the_three_series_of_the_risk_model():
    assert US_MACRO_SERIES == {"rate": "DGS10", "oil": "DCOILWTICO", "dollar": "DTWEXBGS"}
    client, fred = _client()
    levels = client.macro_levels("2024-01-02", "2024-01-08")
    assert list(levels.columns) == ["rate", "oil", "dollar"] and levels.index.name == "date"
    assert [call["series_id"] for call in fred.calls] == ["DGS10", "DCOILWTICO", "DTWEXBGS"]
    assert all(call["observation_start"] == "2024-01-02" and call["observation_end"] == "2024-01-08" for call in fred.calls)
    assert levels.index.tolist() == [pd.Timestamp(d) for d, _ in OBSERVATIONS["DGS10"]]
    # as published: nothing is carried over a day a series does not have
    assert levels["oil"].isna().tolist() == [False, False, True, True, False] and levels["rate"].notna().all()
    chosen = client.macro_levels(series={"ten_year": "DGS10"})
    assert list(chosen.columns) == ["ten_year"] and len(chosen) == 5
    with pytest.raises(ValueError, match="empty"):
        client.macro_levels(series={})
    # on the bars of a panel: the yield changes, oil and the dollar return, and oil's move over its gap falls on the 8th
    calendar = pd.bdate_range("2024-01-02", "2024-01-09")
    shocks = macro_shocks(levels, calendar)
    assert shocks["rate"].iloc[1:5].tolist() == pytest.approx([-0.04, 0.08, 0.06, -0.04])
    assert shocks["dollar"].iloc[1] == pytest.approx(np.log(120.2 / 119.6))
    assert shocks["oil"].iloc[1:5].tolist() == pytest.approx([np.log(72.97 / 70.62), 0.0, 0.0, np.log(71.13 / 72.97)])
    assert shocks.loc["2024-01-09"].isna().all()                      # nothing is published for the 9th yet
