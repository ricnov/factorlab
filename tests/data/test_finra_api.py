"""
FINRA's query API and the symbol history, against a simulated server (no network).

The server answers in the form FINRA's gave on 26 December 2026 for the list of dates and for a three-row query (one
row per reporting facility, `null` for an empty flag, the record count in the `record-total` header). The symbols and
the numbers are invented.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import traceback
import urllib.error
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.finra import (
    FinraClient,
    finra_settlement_dates,
    finra_short_panel,
    trace_finra_symbols,
)
from factorlab.data.sources.finra_api import FINRA_TOKEN_URL, FinraApiClient

ID, SECRET = "client-0001", "a secret with : and é"
FACILITIES = (("NQTRF", "Q", 0.7), ("NYTRF", "N", 0.2), ("NCTRF", "B", 0.1))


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
    with pytest.warns(RuntimeWarning, match="one rolling year only .now from 2026-12-22.: 2 business"):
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
    long_ago = time.time() - 86400.0
    os.utime(path, (long_ago, long_ago))
    api.add_volume("2026-12-22", {"AAA": (600.0, 1200.0)})                     # FINRA posted a corrected day
    fixed = api.client(tmp_path, today=today).short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    assert fixed["short_volume"].iloc[0] == pytest.approx(600.0)
    os.utime(path, (long_ago, long_ago))
    api.fail = 500
    client = api.client(tmp_path, today=today)
    with pytest.warns(RuntimeWarning, match="stored copies are used"):
        kept = client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])
    assert kept["short_volume"].iloc[0] == pytest.approx(600.0) and client.stale_ == [("short_volume", pd.Timestamp("2026-12-22"))]
    with pytest.raises(DataSourceError):                                       # a symbol the store does not have
        client.short_volume_panel("2026-12-22", "2026-12-22", symbols=["BBB-B"])
    os.utime(path, (long_ago, long_ago))
    path.write_bytes(b"damaged")
    api.fail = 0
    assert len(api.client(tmp_path).short_volume_panel("2026-12-22", "2026-12-22", symbols=["AAA"])) == 1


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
    return [(r.symbol, where[r.first_settlement], where[r.last_settlement], r.begins) for r in rows.itertuples()]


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
    assert spans_of(table, "NOPE") == []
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
