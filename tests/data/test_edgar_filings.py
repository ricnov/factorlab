"""
`EdgarClient.filings` (what a company filed and when the public could read it) and the extended catalogue of
fundamental concepts.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from factorlab.data.sources import DEFAULT_CONCEPTS, EXTENDED_CONCEPTS, EdgarClient
from factorlab.data.sources.edgar import _resolve_concepts
from tests.data.free_data_fixtures import ACME_CIK, make_http

OLD_PAGE = f"CIK{ACME_CIK}-submissions-001.json"


def submissions() -> dict:
    return {
        "cik": "111111", "name": "ACME CORP", "sic": "7372",
        "filings": {
            "recent": {
                "accessionNumber": ["a-5", "a-4", "a-3", "a-2"],
                "filingDate": ["2024-05-02", "2024-05-02", "2024-02-20", "2023-11-01"],
                "reportDate": ["2024-03-31", "2024-05-02", "2023-12-31", ""],
                # EDGAR gives the acceptance time in UTC: 20:35Z in May is 16:35 in New York (after the close),
                # 11:05Z is 07:05 (before the open), and 22:10Z in February (winter time) is 17:10
                "acceptanceDateTime": ["2024-05-02T20:35:10.000Z", "2024-05-02T11:05:00.000Z", "2024-02-20T22:10:00.000Z",
                                       "2023-11-01T12:00:00.000Z"],
                "form": ["10-Q", "8-K", "10-K", "8-K"],
                "items": ["", "2.02,9.01", "", "5.02"],
                "primaryDocument": ["q1.htm", "pr.htm", "k.htm", "ceo.htm"],
            },
            "files": [{"name": OLD_PAGE, "filingCount": 2, "filingFrom": "2015-01-10", "filingTo": "2016-03-01"}],
        },
    }


def old_page() -> dict:
    return {
        "accessionNumber": ["a-1", "a-0"], "filingDate": ["2016-03-01", "2015-01-10"], "reportDate": ["2015-12-31", ""],
        "acceptanceDateTime": ["2016-03-01T21:30:00.000Z", "2015-01-10T15:00:00.000Z"], "form": ["10-K", "NT 10-K"],
        "items": ["", ""], "primaryDocument": ["k15.htm", "nt.htm"],
    }


@pytest.fixture
def client() -> EdgarClient:
    routes = {
        f"https://data.sec.gov/submissions/CIK{ACME_CIK}.json": json.dumps(submissions()).encode(),
        f"https://data.sec.gov/submissions/{OLD_PAGE}": json.dumps(old_page()).encode(),
    }
    return EdgarClient(http=make_http(routes))


def test_filings_lists_every_page_newest_first_with_eastern_times(client):
    table = client.filings(ACME_CIK)
    assert list(table.columns) == ["accession", "form", "filed", "accepted", "report_date", "items", "primary_document"]
    assert list(table["accession"]) == ["a-5", "a-4", "a-3", "a-2", "a-1", "a-0"]
    assert table["filed"].is_monotonic_decreasing and table["filed"].dtype.kind == "M"
    accepted = table.set_index("accession")["accepted"]
    assert accepted["a-5"] == pd.Timestamp("2024-05-02 16:35:10")          # summer time: UTC-4
    assert accepted["a-4"] == pd.Timestamp("2024-05-02 07:05:00")
    assert accepted["a-3"] == pd.Timestamp("2024-02-20 17:10:00")          # winter time: UTC-5
    assert accepted.dt.tz is None
    assert pd.isna(table.set_index("accession").loc["a-2", "report_date"])
    assert table.set_index("accession").loc["a-4", "items"] == "2.02,9.01"


def test_filings_filters_and_skips_pages_it_does_not_need(client):
    assert list(client.filings(ACME_CIK, forms=["8-K"])["accession"]) == ["a-4", "a-2"]
    assert list(client.filings(ACME_CIK, forms=["10-K", "NT 10-K"])["accession"]) == ["a-3", "a-1", "a-0"]
    assert list(client.filings(ACME_CIK, end="2015-12-31")["accession"]) == ["a-0"]
    transport = client.http._transport
    transport.calls.clear()
    recent = client.filings(ACME_CIK, start="2024-01-01", end="2024-03-31")
    assert list(recent["accession"]) == ["a-3"]
    assert not any(OLD_PAGE in url for url in transport.calls)             # the old page ends in 2016
    client.filings(ACME_CIK, start="2016-01-01")
    assert any(OLD_PAGE in url for url in transport.calls)


def test_filings_of_a_company_without_any_is_an_empty_table():
    empty = {"cik": "111111", "filings": {"recent": {}, "files": []}}
    client = EdgarClient(http=make_http({f"https://data.sec.gov/submissions/CIK{ACME_CIK}.json": json.dumps(empty).encode()}))
    table = client.filings(ACME_CIK)
    assert table.empty and "accepted" in table.columns


def test_extended_concepts_are_available_by_name_only():
    assert not set(EXTENDED_CONCEPTS) & set(DEFAULT_CONCEPTS)
    for name in ("inventory", "receivables", "depreciation", "buybacks", "short_term_debt", "stock_compensation"):
        assert name in EXTENDED_CONCEPTS and EXTENDED_CONCEPTS[name].tags
    default = [concept.name for concept in _resolve_concepts(None, None)]
    assert default == list(DEFAULT_CONCEPTS)                               # the default panel does not grow
    chosen = _resolve_concepts(["inventory", "revenue"], None)
    assert [concept.name for concept in chosen] == ["inventory", "revenue"]
    with pytest.raises(Exception, match="nonsense"):
        _resolve_concepts(["nonsense"], None)
