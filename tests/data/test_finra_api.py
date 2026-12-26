"""
FINRA's query API and the symbol history, against a simulated server (no network).

The server answers in the form FINRA's gave on 26 December 2026 for the list of dates and for a three-row query (one
row per reporting facility, `null` for an empty flag, the record count in the `record-total` header). The symbols and
the numbers are invented.
"""
from __future__ import annotations

import base64
import gzip
import http.client
import io
import json
import os
import ssl
import time
import traceback
import urllib.error
import warnings
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.finra import (
    FinraClient,
    check_finra_symbols,
    finra_settlement_dates,
    finra_short_panel,
    trace_finra_symbols,
)
from factorlab.data.sources.finra_api import FINRA_TOKEN_URL, FinraApiClient

ID, SECRET = "client-0001", "a secret with : and é"
FACILITIES = (("NQTRF", "Q", 0.7), ("NYTRF", "N", 0.2), ("NCTRF", "B", 0.1))


def edit_store(path: Any, **changes: Any) -> None:
    """Change entries of a stored answer; `None` removes one (a file of the first version had no time)."""
    content = json.loads(gzip.decompress(path.read_bytes()))
    content.update(changes)
    path.write_bytes(gzip.compress(json.dumps({k: v for k, v in content.items() if v is not None or k == "asked"}).encode()))


def refuse(url: str, code: int, reason: str = "") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, reason, {}, io.BytesIO(b"{}"))


class FakeApi:
    """api.finra.org and its token service, as the two transports of an `HttpClient`."""

    def __init__(self) -> None:
        self.volume: Dict[str, List[Dict[str, Any]]] = {}
        self.interest: Dict[str, List[Dict[str, Any]]] = {}
        self.tokens = 0
        self.valid: Optional[str] = None
        self.expires_in = 43170
        self.queries: List[Tuple[str, Dict[str, Any]]] = []
        self.dates_asked = 0
        self.fail = 0                      # HTTP status every data query answers with
        self.lose_rows = 0                 # rows cut from the end of each answer, not from the count
        self.max_rows = 5000

    # ---- content
    def add_volume(self, day: str, rows: Mapping[str, Tuple[float, float]]) -> None:
        self.volume[day] = [
            {"reportingFacilityCode": code, "marketCode": market, "tradeReportDate": day,
             "securitiesInformationProcessorSymbolIdentifier": symbol, "shortParQuantity": short * share,
             "totalParQuantity": total * share, "shortExemptParQuantity": 0}
            for symbol, (short, total) in rows.items() for code, market, share in FACILITIES]

    def add_interest(self, day: str, rows: Sequence[Tuple[str, str, float, float]], revised: Sequence[str] = ()) -> None:
        """`(symbol, name, position, previous position)` per security."""
        self.interest[day] = [
            {"settlementDate": day, "symbolCode": symbol, "issueName": name, "marketClassCode": "NYSE",
             "currentShortPositionQuantity": now, "previousShortPositionQuantity": before, "averageDailyVolumeQuantity": 1000,
             "daysToCoverQuantity": round(max(now / 1000, 1.0), 2), "stockSplitFlag": None,
             "revisionFlag": "R" if symbol in revised else None, "changePercent": 0.0, "changePreviousNumber": now - before}
            for symbol, name, now, before in rows]

    def _table(self, url: str) -> Tuple[Dict[str, List[Dict[str, Any]]], str]:
        return (self.volume, "tradeReportDate") if url.endswith("/regShoDaily") else (self.interest, "settlementDate")

    def _check(self, url: str, headers: Mapping[str, str]) -> None:
        if headers.get("Authorization") != f"Bearer {self.valid}":
            raise refuse(url, 401)

    # ---- transports
    def get(self, url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        assert "/partitions/group/otcMarket/name/" in url
        self._check(url, headers)
        self.dates_asked += 1
        table, field = self._table(url)
        return json.dumps({"datasetGroup": "otcmarket", "partitionFields": [field],
                           "availablePartitions": [{"partitions": [day]} for day in sorted(table, reverse=True)]}).encode()

    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> Tuple[bytes, Mapping[str, str]]:
        if url == FINRA_TOKEN_URL:
            kind, _, value = headers["Authorization"].partition(" ")
            if kind != "Basic" or base64.b64decode(value).decode("utf-8") != f"{ID}:{SECRET}":
                raise refuse(url, 400)
            self.tokens += 1
            self.valid = f"token-{self.tokens}"
            return json.dumps({"access_token": self.valid, "token_type": "Bearer", "expires_in": str(self.expires_in)}).encode(), {}
        self._check(url, headers)
        query = json.loads(body)
        self.queries.append((url.rsplit("/", 1)[1], query))
        if self.fail:
            raise refuse(url, self.fail)
        table, field = self._table(url)
        equal = {item["fieldName"]: item["fieldValue"] for item in query["compareFilters"]}
        assert field in equal and all(item["compareType"] == "EQUAL" for item in query["compareFilters"])
        rows = [row for row in table.get(equal[field], []) if all(row[name] == value for name, value in equal.items())]
        for item in query.get("domainFilters", []):
            rows = [row for row in rows if row[item["fieldName"]] in item["values"]]
        for name in reversed(query.get("sortFields", [])):
            rows = sorted(rows, key=lambda row: row[name.lstrip("+-")])
        page = rows[query["offset"]:query["offset"] + min(query["limit"], self.max_rows)]
        page = page[:len(page) - self.lose_rows] if self.lose_rows else page
        return (json.dumps([{name: row[name] for name in query["fields"]} for row in page]).encode(),
                {"Record-Total": str(len(rows)), "Record-Max-Limit": "5000"})

    def client(self, cache_dir: Any = False, **kwargs: Any) -> FinraApiClient:
        http = HttpClient(cache_dir=False, backoff=0.0, max_retries=2, transport=self.get, post_transport=self.post)
        settings = {"client_id": ID, "client_secret": SECRET, "today": "2026-12-26", "http": http, "cache_dir": cache_dir, **kwargs}
        return FinraApiClient(**settings)


def december() -> FakeApi:
    api = FakeApi()
    api.add_volume("2026-12-21", {"AAA": (400.0, 1000.0), "BBB/B": (100.0, 500.0), "CCC": (7.0, 10.0)})
    api.add_volume("2026-12-22", {"AAA": (500.5, 1000.25), "BBB/B": (200.0, 500.0)})
    api.add_interest("2026-11-13", [("AAA", "Alpha", 1100, 1000), ("BBBB", "Beta Class B", 2100, 2000)])
    api.add_interest("2026-11-30", [("AAA", "Alpha", 1200, 1100), ("BBBB", "Beta Class B", 2200, 2100), ("CCC", "Gamma", 30, 20)])
    return api


# ------------------------------------------------------------------------------------------------ the credential
def test_one_token_serves_many_requests_and_is_renewed_when_it_expires_or_is_refused():
    api = december()
    client = api.client()
    client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    client.short_interest_panel("2026-11-01", "2026-12-01", symbols=["AAA"])
    assert api.tokens == 1 and len(api.queries) == 4
    api.valid = "revoked"                                   # the server forgets the token: HTTP 401, once
    client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])
    assert api.tokens == 2
    api.expires_in = 30                                     # shorter than the safety margin: never reused
    client = api.client()
    client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    assert api.tokens == 5


def test_a_refused_or_missing_credential_is_explained_and_never_shown(monkeypatch):
    client = december().client(client_secret="wrong-secret")
    with pytest.raises(DataSourceError, match="did not accept the API credential") as caught:
        client.available_dates("short_volume")
    shown = "".join(traceback.format_exception(caught.type, caught.value, caught.tb)) + repr(client)
    assert "wrong-secret" not in shown and base64.b64encode(f"{ID}:wrong-secret".encode()).decode() not in shown
    monkeypatch.delenv("FINRA_API_CLIENT_ID", raising=False)
    monkeypatch.delenv("FINRA_API_CLIENT_SECRET", raising=False)
    assert not FinraApiClient(cache_dir=False).has_credential
    with pytest.raises(DataSourceError, match="FINRA_API_CLIENT_ID"):
        FinraApiClient(cache_dir=False).available_dates("short_interest")


def test_a_token_that_stays_refused_and_a_dataset_without_permission_are_errors():
    api = december()
    client = api.client()
    client.available_dates("short_volume")
    api.fail = 403
    with pytest.raises(DataSourceError, match="no permission"):
        client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])
    api.fail = 401
    before = api.tokens
    with pytest.raises(DataSourceError, match="token was refused"):
        client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])
    assert api.tokens == before + 1                         # one renewal, no endless loop


# ------------------------------------------------------------------------------------------------ the tables
def test_the_api_gives_the_tables_that_the_files_give():
    api = december()
    files = {}
    for day, rows in api.volume.items():
        total = pd.DataFrame(rows).groupby("securitiesInformationProcessorSymbolIdentifier")[["shortParQuantity", "totalParQuantity"]].sum()
        lines = ["Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market"]
        lines += [f"{day.replace('-', '')}|{s}|{r.shortParQuantity:.6f}|0|{r.totalParQuantity:.6f}|B,N,Q" for s, r in total.iterrows()]
        files[FinraClient.file_url("short_volume", day)] = "\r\n".join(lines + [str(len(total))]) + "\r\n"
    for day, rows in api.interest.items():
        names = list(rows[0])
        lines = ["|".join(names)] + ["|".join("" if row[n] is None else str(row[n]) for n in names) for row in rows]
        files[FinraClient.file_url("short_interest", day)] = "\n".join(lines) + "\n"
    by_file, by_api = FinraClient(cache_dir=False, fetch=files.get, today="2026-12-26"), api.client()
    for symbols in (["AAA", "BBB-B"], None):
        pd.testing.assert_frame_equal(by_api.short_volume_panel("2026-12-21", "2026-12-22", symbols=symbols),
                                      by_file.short_volume_panel("2026-12-21", "2026-12-22", symbols=symbols), check_exact=False, rtol=1e-6)
        pd.testing.assert_frame_equal(by_api.short_interest_panel("2026-11-10", "2026-11-30", symbols=symbols),
                                      by_file.short_interest_panel("2026-11-10", "2026-11-30", symbols=symbols))
    index = pd.MultiIndex.from_product([pd.bdate_range("2026-12-21", "2026-12-22"), ["AAA", "BBB-B", "ZZZ"]], names=["date", "ticker"])
    pd.testing.assert_frame_equal(by_api.short_panel(index), by_file.short_panel(index), check_exact=False, rtol=1e-6)


def test_long_answers_are_read_in_pages_and_every_record_is_accounted_for():
    api = FakeApi()
    names = [f"S{i:04d}" for i in range(2600)]
    api.add_volume("2026-12-22", {name: (float(i), 2.0 * i + 1.0) for i, name in enumerate(names)})
    everything = api.client().short_volume_panel("2026-12-22", "2026-12-22")
    assert len(everything) == 2600 and [q["offset"] for _, q in api.queries] == [0, 5000]
    assert everything.loc[(pd.Timestamp("2026-12-22"), "S0999"), "short_total_volume"] == pytest.approx(1999.0)
    api.queries.clear()
    api.max_rows = 700                                      # the size limit of an answer can cut a page short
    some = api.client().short_volume_panel("2026-12-22", "2026-12-22", symbols=names[:600])
    assert len(some) == 600
    sent = Counter(len(q["domainFilters"][0]["values"]) for _, q in api.queries)
    assert sent == {500: 3, 100: 1}                         # 500 symbols, 1,500 rows, in three answers of 700
    pd.testing.assert_frame_equal(some, everything.loc[some.index].rename_axis(some.index.names), check_like=True)


def test_an_incomplete_or_repeated_answer_is_refused_and_not_stored(tmp_path):
    api = december()
    client = api.client(tmp_path)
    api.lose_rows = 3
    with pytest.raises(DataSourceError, match="announced 6 records .* incomplete"):
        client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA", "BBB-B"])
    assert not client.cache_path("short_volume", "2026-12-21").exists()
    api.lose_rows = 0
    api.volume["2026-12-21"].append(dict(api.volume["2026-12-21"][0]))
    with pytest.raises(DataSourceError, match="'AAA' twice"):
        client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])


def test_a_facility_without_a_number_makes_the_day_unknown_and_not_smaller():
    api = december()
    api.volume["2026-12-21"][1]["shortParQuantity"] = None
    out = api.client().short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"]).iloc[0]
    assert np.isnan(out["short_volume"]) and out["short_total_volume"] == pytest.approx(1000.0)


# ------------------------------------------------------------------------------------------------ the store
def test_a_date_is_asked_once_and_later_only_for_new_symbols(tmp_path):
    api = december()
    client = api.client(tmp_path, today="2027-03-01")       # every date is final
    first = client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    api.queries.clear()
    again = api.client(tmp_path, today="2027-03-01").short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    assert api.queries == []
    pd.testing.assert_frame_equal(first, again)
    both = client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA", "CCC"])
    assert [q["domainFilters"][0]["values"] for _, q in api.queries] == [["CCC"], ["CCC"]]
    assert len(both) == 3
    api.queries.clear()
    client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["CCC"])     # known to be absent on that day
    assert api.queries == []


def test_days_that_the_api_dropped_come_from_the_store_and_the_gap_before_it_is_announced(tmp_path):
    api = december()
    api.client(tmp_path).short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    del api.volume["2026-12-21"]                            # the rolling year moves on
    client = api.client(tmp_path)
    kept = client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    assert len(kept) == 2 and kept.attrs["missing_days"] == []
    with pytest.warns(RuntimeWarning, match="downloaded for other symbols"):
        partly = client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA", "BBB-B"])
    assert (pd.Timestamp("2026-12-21"), "BBB-B") not in partly.index
    with pytest.warns(RuntimeWarning, match="^2 business day.s. between 2026-12-17 and 2026-12-18 .* one rolling year only .now 2026-12-22 to"):
        early = client.short_volume_panel("2026-12-17", "2026-12-22", symbols=["AAA"])
    assert early.attrs["missing_days"] == [pd.Timestamp("2026-12-17"), pd.Timestamp("2026-12-18")]


def test_a_copied_store_answers_offline_and_symbol_changes_with_it(tmp_path):
    api = renaming_world()
    client = api.client(tmp_path)
    history = trace_finra_symbols(client, ["NEW", "LOST"], REPORTS[0], REPORTS[-1])
    table = client.short_interest_panel(REPORTS[0], REPORTS[-1], symbol_history=history)
    offline = FinraApiClient(client_id="", client_secret="", cache_dir=tmp_path, offline=True, today="2027-06-01",
                             http=HttpClient(cache_dir=False, transport=None, post_transport=None))
    again = trace_finra_symbols(offline, ["NEW", "LOST"], REPORTS[0], REPORTS[-1])
    pd.testing.assert_frame_equal(history, again)
    pd.testing.assert_frame_equal(table, offline.short_interest_panel(REPORTS[0], REPORTS[-1], symbol_history=again))
    assert offline.n_requests == 0
    positions = tmp_path / "finra" / "api" / "consolidatedShortInterest" / "positions.json"
    positions.unlink()                                      # the rows themselves answer who held the position ...
    assert spans_of(trace_finra_symbols(offline, ["NEW"], REPORTS[0], REPORTS[-1]), "NEW")[0] == ("OLD", 0, 3, "window")
    with pytest.warns(RuntimeWarning, match="cannot say who held 1 short position"):       # ... or cannot
        trace_finra_symbols(offline, ["LOST"], REPORTS[0], REPORTS[-1])
    with pytest.warns(RuntimeWarning, match="the client is offline"):
        assert offline.short_interest_panel(REPORTS[0], REPORTS[-1], symbols=["ECHO", "IPO"]).index.get_level_values(1).unique().tolist() == ["ECHO"]
    with pytest.raises(DataSourceError, match="no short_volume data"):
        offline.short_volume_panel(REPORTS[0], REPORTS[-1], symbols=["NEW"])
    with pytest.raises(ValueError, match="offline"):
        FinraApiClient(cache_dir=False, offline=True)


def test_a_recent_date_is_refreshed_and_the_stored_copy_is_used_when_that_fails(tmp_path):
    api = december()
    today = "2026-12-23"
    api.client(tmp_path, today=today).short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    path = api.client(tmp_path).cache_path("short_volume", "2026-12-22")
    edit_store(path, time=time.time() - 86400.0)
    api.add_volume("2026-12-22", {"AAA": (600.0, 1200.0)})                     # FINRA posted a corrected day
    fixed = api.client(tmp_path, today=today).short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    assert fixed["short_volume"].iloc[0] == pytest.approx(600.0)
    edit_store(path, time=time.time() - 86400.0)
    api.fail = 500
    client = api.client(tmp_path, today=today)
    with pytest.warns(RuntimeWarning, match="stored copies are used"):
        kept = client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    assert kept["short_volume"].iloc[0] == pytest.approx(600.0) and client.stale_ == [("short_volume", pd.Timestamp("2026-12-22"))]
    with pytest.raises(DataSourceError):                                       # a symbol the store does not have
        client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["BBB-B"])
    api.fail = 0
    with warnings.catch_warnings():                                            # the refresh works again: nothing is stale
        warnings.simplefilter("error")
        client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    assert client.stale_ == []
    path.write_bytes(b"damaged")
    assert len(api.client(tmp_path).short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])) == 1


@pytest.mark.parametrize("timed", [True, False])
def test_an_answer_taken_before_the_day_was_final_is_asked_again_however_old_it_is(tmp_path, timed):
    api = december()
    complete = api.volume["2026-12-22"]
    api.volume["2026-12-22"] = [row for row in complete if row["reportingFacilityCode"] == "NYTRF"][:1]      # one facility so far
    early = api.client(tmp_path, today="2026-12-22").short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA", "BBB-B"])
    assert len(early) == 1
    path = api.client(tmp_path).cache_path("short_volume", "2026-12-22")
    old = pd.Timestamp("2026-12-22 18:00", tz="America/New_York").timestamp()
    edit_store(path, **({"time": old} if timed else {"time": None, "taken": None}))
    if not timed:
        os.utime(path, (old, old))                                             # a file of the first version: its own date counts
    api.volume["2026-12-22"] = complete
    late = api.client(tmp_path, today="2027-02-01").short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA", "BBB-B"])
    assert late["short_volume"].tolist() == pytest.approx([500.5, 200.0])
    api.queries.clear()
    api.client(tmp_path, today="2027-02-01").short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA", "BBB-B"])
    assert api.queries == []                                                   # taken after the day was final


def test_symbols_added_later_do_not_make_the_rest_of_the_day_look_newer(tmp_path):
    api = december()
    api.client(tmp_path, today="2026-12-21").short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])
    client = api.client(tmp_path, today="2027-02-01")
    client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["CCC"])     # AAA's copy is some seconds old: not asked again yet
    path = client.cache_path("short_volume", "2026-12-21")
    assert json.loads(gzip.decompress(path.read_bytes()))["taken"] == "2026-12-21"
    edit_store(path, time=time.time() - 86400.0)
    api.queries.clear()
    client.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])
    assert [q["domainFilters"][0]["values"] for _, q in api.queries] == [["AAA", "CCC"]]


def test_a_refresh_without_rows_does_not_take_away_what_is_stored(tmp_path):
    api = december()
    api.client(tmp_path, today="2026-12-22").short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    api.volume["2026-12-22"] = []
    for _ in range(2):
        client = api.client(tmp_path, today="2027-02-01", recent_max_age_hours=0.0)
        with pytest.warns(RuntimeWarning, match="stored copies are used"):
            assert len(client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])) == 1


def test_an_answer_that_cannot_be_used_is_not_stored_and_a_stored_one_is_asked_again(tmp_path):
    api = december()
    good = list(api.volume["2026-12-22"])
    api.volume["2026-12-22"] = good + good[:1]
    client = api.client(tmp_path)
    with pytest.raises(DataSourceError, match="Nothing was stored"):
        client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    path = client.cache_path("short_volume", "2026-12-22")
    assert not path.exists()
    api.volume["2026-12-22"] = good
    client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    rows = json.loads(gzip.decompress(path.read_bytes()))["rows"]
    edit_store(path, rows=rows + rows[:1])                                     # what an earlier version could leave behind
    assert len(api.client(tmp_path).short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])) == 1


def test_two_programs_that_fill_the_same_day_keep_each_others_symbols(tmp_path):
    api = december()
    other = api.client(tmp_path, today="2027-03-01")
    slow = api.client(tmp_path, today="2027-03-01")
    send = slow._download

    def meanwhile(*args: Any, **kwargs: Any) -> Any:                           # the other program finishes during this download
        other.short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA"])
        return send(*args, **kwargs)

    slow._download = meanwhile
    slow.short_volume_panel("2026-12-21", "2026-12-21", symbols=["CCC"])
    api.queries.clear()
    both = api.client(tmp_path, today="2027-03-01").short_volume_panel("2026-12-21", "2026-12-21", symbols=["AAA", "CCC"])
    assert len(both) == 2 and api.queries == []


def test_missing_dates_are_named_whether_the_list_stops_the_store_has_a_hole_or_a_file_is_damaged(tmp_path):
    api = december()
    api.client(tmp_path).short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    with pytest.warns(RuntimeWarning, match="business day"):                   # the API's list ends on 22 December
        late = api.client(tmp_path, today="2027-01-15").short_volume_panel("2026-12-21", "2027-01-08", symbols=["AAA"])
    assert late.attrs["missing_days"][0] == pd.Timestamp("2026-12-23") and late.attrs["missing_days"][-1] == pd.Timestamp("2027-01-08")
    offline = {"client_id": "", "client_secret": "", "offline": True}
    api.client(tmp_path).cache_path("short_volume", "2026-12-21").write_bytes(b"damaged")
    with pytest.warns(RuntimeWarning, match="offline and its store does not have them"):
        part = api.client(tmp_path, **offline).short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    assert part.attrs["missing_days"] == [pd.Timestamp("2026-12-21")]
    with pytest.warns(RuntimeWarning, match="1 short interest report"):        # 15 October is not in the invented data
        interest = api.client(tmp_path).short_interest_panel("2026-10-31", "2026-12-01", symbols=["AAA"])
        assert interest.attrs["missing_dates"] == []
        interest = api.client(tmp_path).short_interest_panel("2026-10-20", "2026-12-01", symbols=["AAA"])
    assert interest.attrs["missing_dates"] == [pd.Timestamp("2026-10-30")]
    assert api.client(tmp_path).short_interest_panel("2026-11-20", "2026-12-20", symbols=["AAA"]).attrs["missing_dates"] == []    # not due yet


def test_what_is_stored_can_be_read_when_the_api_cannot_be_reached(tmp_path):
    api = december()
    first = api.client(tmp_path, today="2027-03-01").short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])

    def down(*args: Any) -> Any:
        raise urllib.error.URLError("no route")

    http_down = HttpClient(cache_dir=False, backoff=0.0, max_retries=1, transport=down, post_transport=down)
    client = api.client(tmp_path, today="2026-12-26", http=http_down)
    with pytest.warns(RuntimeWarning, match="offline=True"):
        again = client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"])
    pd.testing.assert_frame_equal(first, again)
    with pytest.raises(DataSourceError):
        client.available_dates("short_volume")
    with pytest.raises(DataSourceError):                                       # nothing stored in that window
        client.short_volume_panel("2026-11-02", "2026-11-03", symbols=["AAA"])


def test_the_panel_function_uses_the_api_when_the_credential_is_set_and_the_files_otherwise(monkeypatch):
    import factorlab.data.sources.finra as finra
    monkeypatch.setenv("FINRA_API_CLIENT_ID", ID)
    monkeypatch.setenv("FINRA_API_CLIENT_SECRET", SECRET)
    assert isinstance(finra._default_client(), FinraApiClient)
    monkeypatch.delenv("FINRA_API_CLIENT_SECRET")
    assert isinstance(finra._default_client(), FinraClient)


def test_bad_arguments_are_named():
    client = december().client()
    with pytest.raises(ValueError, match="kind"):
        client.available_dates("volume")
    with pytest.raises(ValueError, match="before start"):
        client.short_volume_panel("2026-12-22", "2026-12-21")
    with pytest.raises(ValueError, match="not both"):
        client.short_volume_panel("2026-12-21", "2026-12-22", symbols=["AAA"], symbol_history=trace_finra_symbols(client, ["AAA"], "2026-11-01", "2026-12-01"))
    with pytest.raises(TypeError, match="symbol_history"):
        client.short_interest_panel("2026-11-01", "2026-12-01", symbol_history=pd.DataFrame({"ticker": ["AAA"]}))
    with pytest.raises(ValueError, match="min_interval"):
        FinraApiClient(client_id="a", client_secret="b", min_interval=-1.0)


# ------------------------------------------------------------------------------------------------ symbol history
REPORTS = [str(day.date()) for day in finra_settlement_dates("2026-08-01", "2026-12-01")]       # eight reports


def renaming_world() -> FakeApi:
    """
    Eight reports. The company `NEW` was called `OLD` in the first four, while `NEW` was a fund that then left. `REV`
    was revised once, `GAP` misses one report, `IPO` starts at the fifth, `LOST` changed its symbol and its position,
    `GONE` leaves after the third and its symbol passes to another company at the sixth. `ECHO` has by accident the
    position that `OLD` had in the last report before the change, and goes on.
    """
    api = FakeApi()
    for k, day in enumerate(REPORTS):
        rows: List[Tuple[str, str, float, float]] = []
        position = {name: 1_000_000 * (i + 1) + 1000 * k for i, name in enumerate(["co", "fund", "rev", "gap", "ipo", "lost", "gone", "other"])}
        before = {name: value - 1000 for name, value in position.items()}
        if k < 4:
            rows += [("OLD", "Old Name Inc.", position["co"], before["co"]), ("NEW", "Some Fund ETF", position["fund"], before["fund"])]
            rows += [("LOSTOLD", "Lost Brothers", position["lost"], before["lost"])]
        else:
            rows += [("NEW", "New Name Corp", position["co"], before["co"])]
            rows += [("LOST", "Found Sisters", position["lost"], before["lost"] + (7 if k == 4 else 0))]
            rows += [("IPO", "Fresh Co", position["ipo"], 0 if k == 4 else before["ipo"])]
        rows += [("REV", "Revised Co", position["rev"], before["rev"] + (55 if k == 2 else 0))]
        if k != 5:
            rows += [("GAP", "Gap Holdings", position["gap"], 0 if k == 6 else before["gap"])]
        if k < 3:
            rows += [("GONE", "Gone Industries", position["gone"], before["gone"])]
        if k >= 5:
            rows += [("GONE", "Young Startup", position["other"], 0 if k == 5 else before["other"])]
        echo = position["co"] if k == 3 else 55_000 + k
        rows += [("ECHO", "Echo Ltd", echo, 1_000_000 + 3000 if k == 4 else 55_000 + k - 1)]
        api.add_interest(day, rows, revised=["REV"] if k == 2 else [])
        api.add_volume(day, {symbol: (10.0 * (k + 1), 100.0) for symbol, *_ in rows})
    return api


def spans_of(table: pd.DataFrame, ticker: str) -> List[Tuple[str, int, int, str]]:
    rows = table[table["ticker"] == ticker]
    where = {pd.Timestamp(day): k for k, day in enumerate(REPORTS)}
    return [(r.symbol, where.get(r.first_settlement), where.get(r.last_settlement), r.begins) for r in rows.itertuples()]


@pytest.fixture(params=["api", "files"])
def world_client(request, tmp_path):
    api = renaming_world()
    if request.param == "api":
        return api.client(tmp_path)
    files = {}
    for day, rows in api.interest.items():
        names = list(rows[0])
        lines = ["|".join(names)] + ["|".join("" if row[n] is None else str(row[n]) for n in names) for row in rows]
        files[FinraClient.file_url("short_interest", day)] = "\n".join(lines) + "\n"
    for day, rows in api.volume.items():
        symbols = list(dict.fromkeys(row["securitiesInformationProcessorSymbolIdentifier"] for row in rows))
        k = REPORTS.index(day)
        lines = ["Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market"]
        lines += [f"{day.replace('-', '')}|{s}|{10.0 * (k + 1)}|0|100|Q" for s in symbols] + [str(len(symbols))]
        files[FinraClient.file_url("short_volume", day)] = "\r\n".join(lines) + "\r\n"
    return FinraClient(cache_dir=tmp_path, fetch=files.get, today="2026-12-26")


def test_a_renamed_company_is_followed_through_its_position_and_not_through_the_letters(world_client):
    table = trace_finra_symbols(world_client, ["NEW", "REV", "GAP", "IPO", "LOST", "GONE", "NOPE"], REPORTS[0], REPORTS[-1],
                                last_dates={"GONE": REPORTS[2]})
    assert spans_of(table, "NEW") == [("OLD", 0, 3, "window"), ("NEW", 4, 7, "renamed")]
    assert spans_of(table, "REV") == [("REV", 0, 7, "window")]
    assert spans_of(table, "GAP") == [("GAP", 0, 7, "window")]
    assert spans_of(table, "IPO") == [("IPO", 4, 7, "listing")]
    assert spans_of(table, "LOST") == [("LOST", 4, 7, "unlinked")]
    assert spans_of(table, "GONE") == [("GONE", 0, 2, "window")]
    assert spans_of(table, "NOPE") == [("NOPE", None, None, "no report")]
    # without the last date the ticker means its present owner
    assert spans_of(trace_finra_symbols(world_client, ["GONE"], REPORTS[0], REPORTS[-1]), "GONE") == [("GONE", 5, 7, "listing")]


def test_the_tables_follow_the_history(world_client):
    history = trace_finra_symbols(world_client, ["NEW", "IPO"], REPORTS[0], REPORTS[-1])
    interest = world_client.short_interest_panel(REPORTS[0], REPORTS[-1], symbol_history=history)
    company = interest.xs("NEW", level=1)["short_interest"]
    assert company.tolist() == [1_000_000 + 1000 * k for k in range(8)]
    assert len(interest.xs("IPO", level=1)) == 4
    by_letters = world_client.short_interest_panel(REPORTS[0], REPORTS[-1], symbols=["NEW"]).xs("NEW", level=1)["short_interest"]
    assert by_letters.tolist()[:4] == [2_000_000 + 1000 * k for k in range(4)]                  # the fund's
    with pytest.warns(RuntimeWarning):                                                          # days without a file
        volume = world_client.short_volume_panel(REPORTS[0], REPORTS[-1], symbol_history=history)
    assert volume.xs("NEW", level=1)["short_volume"].tolist() == [10.0 * (k + 1) for k in range(8)]
    assert volume.xs("IPO", level=1)["short_volume"].tolist() == [50.0, 60.0, 70.0, 80.0]


def test_the_panel_follows_symbols_on_request_and_starts_from_each_tickers_last_row(world_client):
    days = pd.bdate_range(REPORTS[2], REPORTS[-1]).as_unit("ns")
    index = pd.MultiIndex.from_arrays([list(days) + [d for d in days if d <= pd.Timestamp(REPORTS[3])],
                                       ["NEW"] * len(days) + ["GONE"] * int((days <= pd.Timestamp(REPORTS[3])).sum())],
                                      names=["date", "ticker"])
    with pytest.warns(RuntimeWarning):
        followed = finra_short_panel(index, client=world_client, follow_symbols=True)
        plain = finra_short_panel(index, client=world_client)
    assert followed.attrs["finra"]["follow_symbols"] and not plain.attrs["finra"]["follow_symbols"]
    assert "OLD" in followed.attrs["symbol_history"]["symbol"]
    company = followed.xs("NEW", level=1)["short_interest"].dropna()
    assert (company < 1_100_000).all() and (plain.xs("NEW", level=1)["short_interest"].dropna() > 1_100_000).any()
    assert (followed.xs("GONE", level=1)["short_interest"].dropna() < 7_100_000).all()
    pd.concat([followed, followed])                         # the attributes do not break a concat


def test_the_change_day_between_two_reports_goes_to_the_symbol_that_traded():
    api = renaming_world()
    between = str((pd.Timestamp(REPORTS[3]) + pd.offsets.BDay(2)).date())
    after = str((pd.Timestamp(REPORTS[3]) + pd.offsets.BDay(3)).date())
    api.add_volume(between, {"OLD": (1.0, 9.0)})
    api.add_volume(after, {"NEW": (2.0, 9.0)})
    client = api.client()
    history = trace_finra_symbols(client, ["NEW"], REPORTS[0], REPORTS[-1])
    with pytest.warns(RuntimeWarning):
        volume = client.short_volume_panel(REPORTS[0], REPORTS[-1], symbol_history=history).xs("NEW", level=1)["short_volume"]
    assert volume[pd.Timestamp(between)] == pytest.approx(1.0) and volume[pd.Timestamp(after)] == pytest.approx(2.0)


def small_world(book: Mapping[str, Sequence[Optional[Tuple[str, str, float, float]]]]) -> FakeApi:
    """Reports in which each company has, per report, `(symbol, name, position, previous position)` or nothing."""
    api = FakeApi()
    for k, day in enumerate(REPORTS):
        api.add_interest(day, [rows[k] for rows in book.values() if rows[k] is not None])
    return api


def company(symbols: Sequence[Optional[str]], names: Mapping[str, str], base: float) -> List[Optional[Tuple[str, str, float, float]]]:
    """A company with the symbols given per report (`None`: not in that report) and one position that grows by 1,000."""
    out: List[Optional[Tuple[str, str, float, float]]] = []
    for k, symbol in enumerate(symbols):
        seen = k > 0 and symbols[k - 1] is not None
        out.append(None if symbol is None else (symbol, names[symbol], base + 1000 * k, base + 1000 * (k - 1) if seen or k == 0 else 0))
    return out


def between(k: int, days: int) -> str:
    """A trading day after report k."""
    return str((pd.Timestamp(REPORTS[k]) + pd.offsets.BDay(days)).date())


def volumes(client: FinraApiClient, history: pd.DataFrame, ticker: str) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # most days of these worlds have no data
        panel = client.short_volume_panel(REPORTS[0], REPORTS[-1], symbol_history=history)
    return panel.xs(ticker, level=1)["short_volume"] if ticker in panel.index.get_level_values(1) else pd.Series(dtype=float)


def test_letters_passed_to_a_company_with_almost_the_same_name():
    # March 2020: Ingersoll-Rand plc (IR) became Trane Technologies (TT), and Gardner Denver (GDI) became Ingersoll Rand Inc. (IR).
    api = small_world({
        "trane": company(["IR"] * 4 + ["TT"] * 4, {"IR": "Ingersoll-Rand plc", "TT": "Trane Technologies plc"}, 3_000_000),
        "gardner": company(["GDI"] * 4 + ["IR"] * 4, {"GDI": "Gardner Denver Holdings, Inc.", "IR": "Ingersoll Rand Inc."}, 9_000_000)})
    api.add_volume(between(3, 1), {"IR": (1.0, 9.0), "GDI": (2.0, 9.0)})                         # before the change
    api.add_volume(between(3, 2), {"IR": (3.0, 9.0), "TT": (4.0, 9.0)})                          # after it
    client = api.client()
    history = trace_finra_symbols(client, ["IR", "TT"], REPORTS[0], REPORTS[-1])
    assert spans_of(history, "IR") == [("GDI", 0, 3, "window"), ("IR", 4, 7, "renamed")]
    assert spans_of(history, "TT") == [("IR", 0, 3, "window"), ("TT", 4, 7, "renamed")]
    assert volumes(client, history, "IR").tolist() == [2.0, 3.0]
    assert volumes(client, history, "TT").tolist() == [1.0, 4.0]


def test_two_companies_that_exchange_their_letters_leave_the_days_of_the_change_open():
    names = {"AB": "Alpha Beta Corp", "BA": "Beta Alpha Corp"}
    api = small_world({"one": company(["AB"] * 4 + ["BA"] * 4, names, 3_000_000), "two": company(["BA"] * 4 + ["AB"] * 4, names, 9_000_000)})
    for k, day in enumerate((REPORTS[3], between(3, 1), REPORTS[4])):
        api.add_volume(day, {"AB": (10.0 + k, 99.0), "BA": (20.0 + k, 99.0)})
    client = api.client()
    history = trace_finra_symbols(client, ["AB"], REPORTS[0], REPORTS[-1])
    assert spans_of(history, "AB") == [("BA", 0, 3, "window"), ("AB", 4, 7, "renamed")]
    assert volumes(client, history, "AB").tolist() == [20.0, 12.0]


def test_a_symbol_of_two_reports_and_a_company_missing_from_three():
    names = {"XY": "Xylo Corp", "XYV": "Xylo Corp When Issued"}
    api = small_world({
        "xylo": company(["XY"] * 4 + ["XYV"] * 2 + ["XY"] * 2, names, 3_000_000),
        "gap": company(["GP"] * 2 + [None] * 3 + ["GP"] * 3, {"GP": "Gap Holdings"}, 5_000_000),
        "hole": company(["HL"] * 2 + [None] * 4 + ["HL"] * 2, {"HL": "Hole Holdings"}, 7_000_000)})
    history = trace_finra_symbols(api.client(), ["XY", "GP", "HL"], REPORTS[0], REPORTS[-1])
    assert spans_of(history, "XY") == [("XY", 0, 3, "window"), ("XYV", 4, 5, "renamed"), ("XY", 6, 7, "renamed")]
    assert spans_of(history, "GP") == [("GP", 0, 7, "window")]
    assert spans_of(history, "HL") == [("HL", 6, 7, "listing")]             # four missing: not taken for the same


def test_a_former_symbol_that_starts_with_its_first_report_ends_the_trace():
    names = {"CC": "Third Name", "DD": "Fourth Name"}
    api = small_world({"moved": company([None] * 2 + ["CC"] * 2 + ["DD"] * 4, names, 3_000_000)})
    api.interest[REPORTS[2]][0]["previousShortPositionQuantity"] = None
    assert spans_of(trace_finra_symbols(api.client(), ["DD"], REPORTS[0], REPORTS[-1]), "DD") == [("CC", 2, 3, "listing"), ("DD", 4, 7, "renamed")]
    api = small_world({"moved": company([None] * 3 + ["CC"] + ["DD"] * 4, names, 3_000_000)})
    api.interest[REPORTS[3]][0]["previousShortPositionQuantity"] = None
    assert spans_of(trace_finra_symbols(api.client(), ["DD"], REPORTS[0], REPORTS[-1]), "DD") == [("CC", 3, 3, "listing"), ("DD", 4, 7, "renamed")]


def test_the_last_date_decides_whose_letters_they_are():
    names = {"AA": "Old Owner Inc", "BB": "Second Name Inc"}
    api = small_world({
        "first": company(["AA"] * 3 + [None] * 5, names, 3_000_000),
        "second": company([None] * 6 + ["AA"] * 2, {"AA": "Young Owner Inc"}, 9_000_000),
        "moved": company(["BA"] * 4 + ["BB"] * 4, {"BA": "First Name Inc", "BB": "Second Name Inc"}, 5_000_000)})
    api.add_volume(between(3, 1), {"AA": (5.0, 9.0), "BA": (6.0, 9.0)})
    api.add_volume(REPORTS[6], {"AA": (7.0, 9.0), "BB": (8.0, 9.0)})
    client = api.client()

    def trace(ticker: str, last: Any) -> pd.DataFrame:
        return trace_finra_symbols(client, [ticker], REPORTS[0], REPORTS[-1], last_dates={ticker: last})

    departed = trace("AA", between(2, 3))
    assert spans_of(departed, "AA") == [("AA", 0, 2, "window")]
    assert volumes(client, departed, "AA").tolist() == []                    # what traded later is another company's
    for unlimited in (None, pd.NaT, REPORTS[-1]):
        assert spans_of(trace("AA", unlimited), "AA") == [("AA", 6, 7, "listing")]
    # the change came after the last report before the ticker's last date: the next report tells who it was
    assert spans_of(trace("BB", between(3, 2)), "BB") == [("BA", 0, 3, "window"), ("BB", 4, 4, "renamed")]
    with pytest.warns(RuntimeWarning, match="1 ticker.*not around their last date.*: BB"):
        assert len(trace("BB", REPORTS[1])) == 0
    # the company goes on under other letters after its delisting: the second date is the last one on which it had these
    assert spans_of(trace("AA", [between(3, 3), between(2, 3)]), "AA") == [("AA", 0, 2, "window")]
    with pytest.warns(RuntimeWarning, match="not around their last date"):       # an empty place in a list is not "no limit"
        assert spans_of(trace("AA", [between(3, 3), None]), "AA") == []
    days = pd.bdate_range(REPORTS[2], between(3, 3)).as_unit("ns")
    rows = pd.MultiIndex.from_product([days, ["AA"]], names=["date", "ticker"])
    with pytest.warns(RuntimeWarning):
        assert finra_short_panel(rows, client=client, follow_symbols=True)["short_interest"].isna().all()
        panel = finra_short_panel(rows, client=client, follow_symbols={"AA": between(2, 3), "BB": None})
    assert panel["short_interest"].max() == 3_002_000
    with pytest.raises(TypeError, match="follow_symbols"):
        finra_short_panel(rows, client=client, follow_symbols=["AA"])


def reused_letters() -> FakeApi:
    """
    `DOC` passes from one company to another after the fourth report, and FINRA carries the position of the letters on
    (March 2024). The company of the ticker was `PEAK` before, and `HCP` until the second report.
    """
    names = {"DOC": "Healthpeak Properties", "PEAK": "Healthpeak Properties", "HCP": "HCP Inc"}
    api = small_world({"health": company(["HCP"] * 2 + ["PEAK"] * 2 + ["DOC"] * 4, names, 6_000_000),
                       "doctors": company(["DOC"] * 4 + [None] * 4, {"DOC": "Physicians Realty"}, 9_000_000)})
    for row in api.interest[REPORTS[4]]:
        if row["symbolCode"] == "DOC":
            row["previousShortPositionQuantity"] = 9_003_000
    return api


def test_a_change_you_know_goes_before_what_the_reports_say():
    api = reused_letters()
    change = str((pd.Timestamp(REPORTS[3]) + pd.offsets.BDay(2)).date())
    for day in (between(3, 1), between(3, 2), between(3, 3)):
        api.add_volume(day, {"PEAK": (1.0, 9.0), "DOC": (2.0, 9.0)})
    client = api.client()
    assert spans_of(trace_finra_symbols(client, ["DOC"], REPORTS[0], REPORTS[-1]), "DOC") == [("DOC", 0, 7, "window")]       # wrong
    history = trace_finra_symbols(client, ["DOC"], REPORTS[0], REPORTS[-1], former_symbols={"DOC": [("PEAK", change)]})
    assert spans_of(history, "DOC") == [("HCP", 0, 1, "window"), ("PEAK", 2, 3, "renamed"), ("DOC", 4, 7, "given")]
    assert volumes(client, history, "DOC").tolist() == [1.0, 1.0, 2.0]                       # to the day
    rows = pd.MultiIndex.from_product([pd.bdate_range(REPORTS[3], REPORTS[-1]).as_unit("ns"), ["DOC"]], names=["date", "ticker"])
    with pytest.warns(RuntimeWarning, match="business day"):
        panel = finra_short_panel(rows, client=client, follow_symbols=True, former_symbols={"DOC": [("PEAK", change)]})
    assert panel["short_interest"].max() < 7_000_000


def test_a_known_change_where_finra_has_no_row_under_the_ticker_or_none_under_the_former_symbol():
    api = small_world({"fox": company(["FOXA"] * 4 + [None] * 4, {"FOXA": "Twenty-First Century Fox"}, 6_000_000),
                       "new": company([None] * 4 + ["FOXA"] * 4, {"FOXA": "Fox Corporation"}, 9_000_000),
                       "same": company(["CRH"] * 8, {"CRH": "CRH plc"}, 3_000_000)})
    client = api.client()

    def trace(ticker: str, change: Tuple[str, Any], last: Any = None) -> List[Tuple[str, int, int, str]]:
        table = trace_finra_symbols(client, [ticker], REPORTS[0], REPORTS[-1], last_dates={ticker: last}, former_symbols={ticker: [change]})
        assert (table["days_to"] <= (pd.Timestamp("2200-01-01") if last is None else pd.Timestamp(last))).all()
        return spans_of(table, ticker)

    assert trace("TFCFA", ("FOXA", between(3, 1)), last=between(3, 3)) == [("FOXA", 0, 3, "window")]
    assert trace("CRH", ("CRH", between(3, 1))) == [("CRH", 0, 3, "window"), ("CRH", 4, 7, "given")]
    assert trace("CRH", ("NONE", between(3, 1))) == [("CRH", 4, 7, "unlinked")]
    # a later change that the reports show comes first: PARA until August 2025, then PSKY, then SKYD
    names = {"PARA": "Paramount Global", "PSKY": "Paramount Skydance", "SKYD": "Skydance"}
    api = small_world({"sky": company(["PARA"] + ["PSKY"] * 6 + ["SKYD"], names, 3_000_000)})
    table = trace_finra_symbols(api.client(), ["SKYD"], REPORTS[0], REPORTS[-1], former_symbols={"SKYD": [("PARA", between(0, 1))]})
    assert spans_of(table, "SKYD") == [("PARA", 0, 0, "window"), ("PSKY", 1, 6, "given"), ("SKYD", 7, 7, "renamed")]
    with pytest.raises(ValueError, match="last date"):
        trace("CRH", ("OLD", None))


def test_a_new_company_under_old_letters_does_not_get_the_old_position_from_a_revision_flag():
    # March 2019: the new Fox Corporation took over FOXA, with a previous position of zero and the revision flag set
    api = small_world({"old": company(["FOXA"] * 4 + [None] * 4, {"FOXA": "Twenty-First Century Fox"}, 6_000_000),
                       "new": company([None] * 4 + ["FOXA"] * 4, {"FOXA": "Fox Corporation"}, 9_000_000)})
    for row in api.interest[REPORTS[4]]:
        row["revisionFlag"] = "R"
    client = api.client()
    assert spans_of(trace_finra_symbols(client, ["FOXA"], REPORTS[0], REPORTS[-1]), "FOXA") == [("FOXA", 4, 7, "listing")]
    for row in api.interest[REPORTS[4]]:                                 # the correction of a number is still followed
        row["previousShortPositionQuantity"] = 6_000_123
    assert spans_of(trace_finra_symbols(api.client(), ["FOXA"], REPORTS[0], REPORTS[-1]), "FOXA") == [("FOXA", 0, 7, "window")]


def test_a_known_change_is_used_across_a_long_gap_and_from_a_last_date_before_it():
    # Chesapeake: delisted, and listed again more than three reports later
    api = small_world({"chk": company(["CHK"] * 2 + [None] * 4 + ["CHK"] * 2, {"CHK": "Chesapeake"}, 6_000_000)})
    known = {"CHK": [("CHK", between(1, 2))]}
    assert spans_of(trace_finra_symbols(api.client(), ["CHK"], REPORTS[0], REPORTS[-1]), "CHK") == [("CHK", 6, 7, "listing")]
    table = trace_finra_symbols(api.client(), ["CHK"], REPORTS[0], REPORTS[-1], former_symbols=known)
    assert spans_of(table, "CHK") == [("CHK", 0, 1, "window"), ("CHK", 6, 7, "given")]
    # a last date before a known change starts with the symbol of that time, however many changes came after it
    client = reused_letters().client()
    known = {"DOC": [("PEAK", between(3, 1)), ("HCP", between(1, 1))]}
    for last, expected in ((REPORTS[7], [("HCP", 0, 1, "window"), ("PEAK", 2, 3, "given"), ("DOC", 4, 7, "given")]),
                           (REPORTS[3], [("HCP", 0, 1, "window"), ("PEAK", 2, 3, "given")]), (REPORTS[1], [("HCP", 0, 1, "window")])):
        table = trace_finra_symbols(client, ["DOC"], REPORTS[0], REPORTS[-1], last_dates={"DOC": last}, former_symbols=known)
        assert spans_of(table, "DOC") == expected and table["days_to"].max() == pd.Timestamp(last)


def test_the_volume_tells_whether_a_symbol_is_the_company_of_the_panel():
    api = reused_letters()
    for day, rows in api.interest.items():
        for row in rows:
            row["averageDailyVolumeQuantity"] = 400 if row["issueName"].startswith("Physicians") else 1000
    client = api.client()
    days = pd.bdate_range(pd.Timestamp(REPORTS[0]) - pd.Timedelta(days=30), REPORTS[-1])
    volume = pd.Series(1000.0, index=pd.MultiIndex.from_product([days, ["DOC", "LEFT"]], names=["date", "ticker"]))
    volume.iloc[::17] = np.nan
    for known, fits in ((None, [False]), ({"DOC": [("PEAK", between(3, 1))]}, [True] * 3), ({"DOC": [("DOC", between(3, 1))]}, [False, True])):
        history = trace_finra_symbols(client, ["DOC"], REPORTS[0], REPORTS[-1], former_symbols=known)
        table = client.short_interest_panel(REPORTS[0], REPORTS[-1], symbol_history=history)
        checked = check_finra_symbols(history, table, volume)
        assert checked["fits"].tolist() == fits and checked["compared"].sum() == 8
    assert checked["volume_ratio"].tolist() == pytest.approx([0.4, 1.0]) and checked["agree"].tolist() == [0.0, 1.0]
    assert check_finra_symbols(history, table, volume.loc[days[-3:]])["compared"].tolist() == [0, 0]      # three days of a half month
    one_off = table.copy()                                               # one odd report is no proof, two are
    one_off.iloc[4, one_off.columns.get_loc("average_daily_volume")] = 9000.0
    first_two = [one_off[one_off.index.get_level_values(0) <= pd.Timestamp(REPORTS[k])] for k in (4, 5)]
    assert [check_finra_symbols(history, part, volume)["fits"].tolist() for part in first_two] == [[False, True]] * 2
    one_off.iloc[5, one_off.columns.get_loc("average_daily_volume")] = 9000.0
    assert check_finra_symbols(history, one_off, volume)["fits"].tolist() == [False, False]
    absent = history.assign(ticker="LATE")                                # its first report comes after the table ends
    assert check_finra_symbols(absent, table, volume)["compared"].tolist() == [0, 0]
    none = trace_finra_symbols(client, ["NOPE"], REPORTS[0], REPORTS[-1])
    assert check_finra_symbols(none, table, volume)["fits"].tolist() == [True]
    with pytest.raises(ValueError, match="tolerance"):
        check_finra_symbols(history, table, volume, tolerance=0.0)


def test_a_new_listing_keeps_its_days_before_the_first_report_and_reused_letters_do_not():
    api = small_world({"new": company([None] * 4 + ["NN"] * 4, {"NN": "New Listing"}, 3_000_000),
                       "etf": company(["UU"] * 4 + [None] * 4, {"UU": "Some ETF"}, 5_000_000),
                       "user": company([None] * 4 + ["UU"] * 4, {"UU": "Another Company"}, 7_000_000)})
    for day in (between(2, 1), between(3, 1), REPORTS[4]):
        api.add_volume(day, {"NN": (1.0, 9.0), "UU": (2.0, 9.0)})
    client = api.client()
    history = trace_finra_symbols(client, ["NN", "UU", "ZZ"], REPORTS[0], REPORTS[-1])
    assert volumes(client, history, "NN").index.tolist() == [pd.Timestamp(between(3, 1)), pd.Timestamp(REPORTS[4])]
    assert volumes(client, history, "UU").index.tolist() == [pd.Timestamp(REPORTS[4])]


def test_a_former_share_class_is_found_under_its_spelling_in_the_daily_data_and_a_ticker_without_a_report_by_its_letters():
    api = small_world({"shell": company(["RDSA"] * 4 + ["SHEL"] * 4, {"RDSA": "Royal Dutch Shell Class A", "SHEL": "Shell plc"}, 3_000_000)})
    api.add_volume(REPORTS[2], {"RDS/A": (1.0, 9.0), "NORE": (3.0, 9.0)})
    api.add_volume(REPORTS[5], {"SHEL": (2.0, 9.0)})
    client = api.client()
    history = trace_finra_symbols(client, ["SHEL", "NORE"], REPORTS[0], REPORTS[-1])
    assert volumes(client, history, "SHEL").tolist() == [1.0, 2.0]
    assert spans_of(history, "NORE") == [("NORE", None, None, "no report")] and volumes(client, history, "NORE").tolist() == [3.0]


def test_who_held_a_position_is_asked_again_while_the_report_can_still_change(tmp_path):
    api = small_world({"moved": company(["BA"] * 4 + ["BB"] * 4, {"BA": "First Name Inc", "BB": "Second Name Inc"}, 5_000_000)})
    right = api.interest[REPORTS[3]]
    api.interest[REPORTS[3]] = [{**right[0], "currentShortPositionQuantity": 1}]                 # corrected later
    soon, later = str(pd.Timestamp(REPORTS[4]).date()), "2027-06-01"
    assert spans_of(trace_finra_symbols(api.client(tmp_path, today=soon), ["BB"], REPORTS[0], REPORTS[-1]), "BB")[0][3] == "unlinked"
    api.interest[REPORTS[3]] = right
    long_ago = time.time() - 86400.0
    folder = tmp_path / "finra" / "api" / "consolidatedShortInterest"
    for path in folder.glob("*.json.gz"):
        edit_store(path, time=long_ago)
    known = json.loads((folder / "positions.json").read_text())
    (folder / "positions.json").write_text(json.dumps({key: {**entry, "time": long_ago} for key, entry in known.items()}))
    assert spans_of(trace_finra_symbols(api.client(tmp_path, today=later), ["BB"], REPORTS[0], REPORTS[-1]), "BB")[0] == ("BA", 0, 3, "window")


# ------------------------------------------------------------------------------------------------ POST
def test_post_retries_a_busy_server_refuses_plain_http_and_returns_the_headers_in_lower_case():
    calls: List[bytes] = []

    def busy_once(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> Tuple[bytes, Mapping[str, str]]:
        calls.append(body)
        if len(calls) == 1:
            raise refuse(url, 503)
        return b"ok", {"Record-Total": "1"}

    http = HttpClient(cache_dir=False, backoff=0.0, post_transport=busy_once)
    assert http.post("https://example.org/q", b"{}", headers={"X": "1"}) == (b"ok", {"record-total": "1"})
    assert calls == [b"{}", b"{}"] and http.n_requests == 2
    with pytest.raises(ValueError, match="https"):
        http.post("http://example.org/q", b"{}")


def test_a_redirect_of_a_post_is_refused():
    from factorlab.data.sources._http import _NoRedirects
    assert _NoRedirects().redirect_request(None, None, 302, "Found", {}, "https://elsewhere.example") is None


def test_a_body_that_was_cut_is_asked_again():
    answers: List[Any] = [http.client.IncompleteRead(b"half", 100), EOFError("compressed file ended"), b"whole"]

    def send(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert HttpClient(cache_dir=False, backoff=0.0, transport=send).get("https://example.org/f") == b"whole"
    answers[:] = [http.client.IncompleteRead(b"", 1)] * 2
    with pytest.raises(DataSourceError, match="after 2 attempts"):
        HttpClient(cache_dir=False, backoff=0.0, max_retries=2, transport=send).get("https://example.org/f")


def test_a_redirect_of_a_get_takes_no_token_to_another_host_and_stays_on_https():
    import urllib.request

    from factorlab.data.sources._http import _CarefulRedirects
    request = urllib.request.Request("https://api.example.org/a", headers={"Authorization": "Bearer t", "X-Api-Key": "k", "User-Agent": "u"})
    follow = _CarefulRedirects().redirect_request
    same = follow(request, None, 302, "Found", {}, "https://api.example.org/b")
    other = follow(request, None, 302, "Found", {}, "https://login.example.com/")
    assert same.get_header("Authorization") == "Bearer t"
    assert dict(other.header_items()) == {"User-agent": "u"}
    with pytest.raises(urllib.error.HTTPError, match="https"):
        follow(request, None, 302, "Found", {}, "http://api.example.org/b")


def test_the_last_fallback_of_a_download_has_the_same_rule_for_redirects(monkeypatch):
    requests = pytest.importorskip("requests")
    from factorlab.data.sources import _http

    seen: List[Tuple[str, Dict[str, str]]] = []
    targets = {"https://api.example.org/a": "/b", "https://api.example.org/b": "https://files.example.com/c",
               "https://api.example.org/plain": "http://api.example.org/b", "https://api.example.org/loop": "https://api.example.org/loop"}

    def get(url, headers, timeout, verify, allow_redirects):
        assert verify is True and allow_redirects is False
        seen.append((url, dict(headers)))
        answer = requests.Response()
        answer.status_code, answer._content = (302, b"") if url in targets else (200, b"body")
        if url in targets:
            answer.headers["Location"] = targets[url]
        return answer

    def broken(*args, **kwargs):
        raise urllib.error.URLError(ssl.SSLCertVerificationError("unknown issuer"))

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(_http, "_read_urlopen", broken)
    key = {"X-Token": "secret", "User-Agent": "u"}
    assert _http._urllib_transport("https://api.example.org/a", key, 5.0) == b"body"
    assert seen == [("https://api.example.org/a", key), ("https://api.example.org/b", key), ("https://files.example.com/c", {"User-Agent": "u"})]
    with pytest.raises(urllib.error.HTTPError, match="without https"):
        _http._urllib_transport("https://api.example.org/plain", key, 5.0)
    with pytest.raises(urllib.error.HTTPError, match="too many redirects"):
        _http._urllib_transport("https://api.example.org/loop", key, 5.0)
