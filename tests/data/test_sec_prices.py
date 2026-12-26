"""Prices of all US stocks from the SEC's fails-to-deliver files: companies behind the security numbers, one series each, splits and dividends."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import SecInsiderClient, sec_insiders
from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.sec_prices import _names_agree, companies_of_cusips, company_prices, issuer_symbols

SESSIONS = pd.bdate_range("2020-01-01", periods=300)
A, B, C = "00000010", "00000020", "00000030"


def _fails(series: dict) -> pd.DataFrame:
    """``{(cusip, symbol, name): prices by session}`` as the files give it: the settlement date is the session after."""
    rows = []
    for (cusip, symbol, name), prices in series.items():
        for day, price in prices.dropna().items():
            rows.append((SESSIONS[SESSIONS.get_loc(day) + 1], cusip, symbol, 100.0, name, price))
    return pd.DataFrame(rows, columns=["date", "cusip", "symbol", "fails", "name", "price"])


def _walk(seed: int, start: int = 0, stop: int = 299, level: float = 50.0) -> pd.Series:
    steps = np.random.default_rng(seed).normal(0.0, 0.01, stop - start)
    return pd.Series(level * np.exp(np.cumsum(steps)), index=SESSIONS[start:stop])


def _companies(**pairs) -> pd.DataFrame:
    return pd.DataFrame({"cusip": list(pairs), "cik": list(pairs.values())}).assign(cusip=lambda t: t["cusip"].str[1:])


def test_a_dead_company_keeps_its_prices_and_dates_are_those_of_the_close():
    alive, dead = _walk(1), _walk(2, 0, 120)
    panel = company_prices(_fails({(A + "1", "LIVE", "LIVE CO"): alive, (B + "1", "DEAD", "DEAD CO"): dead}),
                           _companies(**{"_" + A + "1": "live", "_" + B + "1": "dead"}), SESSIONS)
    assert panel.index.names == ["date", "asset"]
    got = panel["close_unadj"].unstack()
    assert got["dead"].last_valid_index() == SESSIONS[119]
    np.testing.assert_allclose(got["dead"].dropna(), dead)
    np.testing.assert_allclose(got["live"].dropna(), alive)
    assert (panel["split_factor"] == 1.0).all() and np.allclose(panel["close"], panel["adj_close"])
    assert panel.attrs["prices"]["companies"] == 2


@pytest.mark.parametrize("late", [0, 3])
def test_a_split_is_put_where_the_price_steps_even_when_the_files_are_late(late):
    true = _walk(3)
    traded = true.copy()
    traded.iloc[100 + late:] /= 4.0                                              # the files show the old price for ``late`` more sessions
    splits = pd.DataFrame({"date": [SESSIONS[100], SESSIONS[200]], "ticker": ["SPL", "SPL"], "ratio": [4.0, 2.0]})
    panel = company_prices(_fails({(A + "1", "SPL", "SPLIT CO"): traded}), _companies(**{"_" + A + "1": "x"}), SESSIONS, splits=splits)
    np.testing.assert_allclose(panel["close"].to_numpy(), true.to_numpy() / 4.0)
    assert panel["split_factor"].iloc[99 + late] == 1.0 and panel["split_factor"].iloc[100 + late] == 4.0
    assert panel.attrs["prices"]["splits"] == 2 and panel.attrs["prices"]["splits confirmed by a step"] == 1   # the second never happened


def test_dividends_go_back_into_the_adjusted_price():
    price = pd.Series(100.0, index=SESSIONS[:299])
    price.iloc[50:] = 98.0
    panel = company_prices(_fails({(A + "1", "DIV", "DIV CO"): price}), _companies(**{"_" + A + "1": "x"}), SESSIONS,
                           dividends=pd.DataFrame({"date": [SESSIONS[50]], "ticker": ["DIV"], "amount": [2.0]}))
    assert np.allclose(panel["adj_close"], 98.0) and panel["close"].iloc[0] == 100.0
    assert panel.attrs["prices"]["dividends"] == 1


def test_a_preferred_share_s_dividend_is_not_the_common_one_s():
    price = pd.Series(100.0, index=SESSIONS[:299])
    panel = company_prices(_fails({(A + "1", "DIVP", "DIVP CO"): price}), _companies(**{"_" + A + "1": "x"}), SESSIONS,
                           dividends=pd.DataFrame({"date": [SESSIONS[50]], "ticker": ["DIVp"], "amount": [2.0]}))
    assert np.allclose(panel["adj_close"], 100.0)


def test_two_share_classes_never_mix_and_a_new_number_continues_the_old_one():
    first, second = _walk(4, 0, 150), _walk(4, 150, 299, level=float(_walk(4, 0, 150).iloc[-1]) * 10.0)
    other = _walk(5, level=9.0)
    other.iloc[np.random.default_rng(0).random(len(other)) < 0.4] = np.nan       # the second class has fewer prices
    fails = _fails({(A + "1", "ONE", "ONE CO CL A"): first, (A + "2", "ONE", "ONE CO CL A NEW"): second, (B + "1", "ONEB", "ONE CO CL B"): other})
    pairs = _companies(**{"_" + A + "1": "one", "_" + A + "2": "one", "_" + B + "1": "one"})
    splits = pd.DataFrame({"date": [SESSIONS[150]], "ticker": ["ONE"], "ratio": [0.1]})
    panel = company_prices(fails, pairs, SESSIONS, splits=splits)
    assert set(panel["cusip"]) == {A + "1", A + "2"} and len(panel) == 299
    assert np.abs(np.diff(np.log(panel["close"].to_numpy()))).max() < 0.06
    # with the money held in each class, the other one is chosen
    size = pd.Series({A + "1": 1.0, A + "2": 1.0, B + "1": 5.0})
    assert set(company_prices(fails, pairs, SESSIONS, splits=splits, size=size)["cusip"]) == {B + "1"}


def test_a_split_goes_to_the_company_that_had_the_ticker_then():
    old, new = _walk(6, 0, 100), _walk(7, 150, 299)
    new.iloc[50:] /= 2.0
    fails = _fails({(A + "1", "TKR", "OLD CO"): old, (B + "1", "TKR", "NEW CO"): new})
    panel = company_prices(fails, _companies(**{"_" + A + "1": "old", "_" + B + "1": "new"}), SESSIONS,
                           splits=pd.DataFrame({"date": [SESSIONS[200]], "ticker": ["TKR"], "ratio": [2.0]}))
    factor = panel["split_factor"].unstack()
    assert factor["old"].max() == 1.0 and factor["new"].max() == 2.0


# ------------------------------------------------------------------------------------------------- who is who
def _insider_zip(rows) -> bytes:
    head = "ACCESSION_NUMBER\tFILING_DATE\tISSUERCIK\tISSUERNAME\tISSUERTRADINGSYMBOL\n"
    body = "".join(f"{i}\t{day}\t{cik}\t{name}\t{symbol}\n" for i, (day, cik, name, symbol) in enumerate(rows))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("2020q1/SUBMISSION.tsv", head + body)
    return out.getvalue()


def test_companies_are_found_by_ticker_and_name():
    issuers = issuer_symbols(_insider_zip([
        ("15-JAN-2020", 111, "ACME INTERNATIONAL INC", "NYSE: ACM"), ("20-FEB-2020", 111, "ACME INTERNATIONAL INC", "ACM"),
        ("20-FEB-2020", 222, "BERKSHIRE HATHAWAY INC", "BRK.B"), ("21-FEB-2020", 333, "ZEBRA FOODS CORP", "ZZF"), ("21-FEB-2020", 444, "NOBODY", "NONE"),
    ]))
    assert issuers["cik"].tolist() == ["0000000111", "0000000222", "0000000333"]
    assert issuers.loc[0, "symbol"] == "ACM" and issuers.loc[0, "forms"] == 2
    price = pd.Series(10.0, index=SESSIONS[10:40])
    fails = _fails({("000361105", "ACM", "ACME INTL INC"): price, ("084670702", "BRKB", "BERKSHIRE HATHWY INC(HLDG CO)B"): price,
                    ("99999A105", "ZZF", "SOMETHING ELSE LTD"): price, ("0003611AB", "ACM", "ACME INTL INC"): price,
                    ("000361113", "ACM", "ACME INTL INC WTS"): price})
    table = companies_of_cusips(fails, issuers).set_index("cusip")["cik"].to_dict()
    assert table == {"000361105": "0000000111", "084670702": "0000000222"}      # another company's ticker, a bond and a warrant are left out
    assert "000361113" in set(companies_of_cusips(fails, issuers, common_only=False)["cusip"])


@pytest.mark.parametrize("one, other, same", [
    ("INTL BUSINESS MACHS CORP", "INTERNATIONAL BUSINESS MACHINES CORP", True), ("AT&T INC", "AT&T INC.", True),
    ("GENERAL MTRS CO", "GENERAL MOTORS CO", True), ("APPLE INC", "BANK OF AMERICA CORP", False), ("THE GAP INC", "GAP INC", True),
])
def test_names(one, other, same):
    assert _names_agree(one, other) is same


def test_the_client_joins_the_quarters_it_is_asked_for():
    base = "https://www.sec.gov/files/"
    pages = {sec_insiders.INSIDER_DATA_PAGE: "".join(f'<a href="{base}{q}_form345.zip">x</a>' for q in ("2019q4", "2020q1", "2020q2")).encode(),
             f"{base}2020q1_form345.zip": _insider_zip([("15-JAN-2020", 111, "ACME INC", "ACM")]),
             f"{base}2020q2_form345.zip": _insider_zip([("15-APR-2020", 111, "ACME INC", "NEW")])}
    client = SecInsiderClient(http=HttpClient(user_agent="test", cache_dir=False, transport=lambda url, headers, timeout: pages[url]))
    table = client.issuers("2020-01-01")
    assert table["symbol"].tolist() == ["ACM", "NEW"] and set(table["cik"]) == {"0000000111"}
    with pytest.raises(DataSourceError, match="2021Q1"):
        client.issuers("2021-01-01")


def test_wrong_input():
    fails = _fails({(A + "1", "X", "X CO"): _walk(1)})
    with pytest.raises(ValueError, match="sessions"):
        company_prices(fails, _companies(**{"_" + A + "1": "x"}), [])
