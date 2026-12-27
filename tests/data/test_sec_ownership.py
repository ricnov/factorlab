"""
Tests of the readers of the SEC's ownership data: insiders' trades (Forms 4 and 5), managers' holdings (Form 13F), and the match of
CUSIPs to tickers by price. Everything runs on small archives written here; nothing touches the network.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import sec_13f, sec_fails, sec_insiders
from factorlab.data.sources._http import DataSourceError, HttpClient
from factorlab.data.sources.sec_13f import (
    FundBooks, Sec13FClient, filing_deadline_13f, focused_managers, fund_books, fund_ownership_panel, fund_ownership_table, parse_13f_set,
)
from factorlab.data.sources.sec_fails import SecFailsClient, match_cusips, parse_fails_file
from factorlab.data.sources.sec_insiders import (
    INSIDER_TRADE_COLUMNS, SecInsiderClient, classify_insider_trades, insider_panel, insider_silence_events, join_insider_quarters,
    parse_insider_quarter,
)

ACME, OTHER = "0000000111", "0000000222"


def archive(tables: dict, folder: str = "") -> bytes:
    """A zip of tab-separated tables: ``{name: (columns, rows)}``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        for name, (columns, rows) in tables.items():
            handle.writestr(f"{folder}{name}.tsv", "\n".join("\t".join(str(c) for c in row) for row in [columns, *rows]))
    return buffer.getvalue()


# ----------------------------------------------------------------------------------------------------- insiders' forms
def insider_zip(**changes) -> bytes:
    tables = {
        "SUBMISSION": (["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL", "AFF10B5ONE", "REMARKS"], [
            ["a0", "02-JAN-2024", "3", "333", "NEW", "", ""],                          # a first form, without trades
            ["a1", "05-MAR-2024", "4", "111", "acme", "0", "Signed by a lawyer."],
            ["a2", "06-MAR-2024", "4", "111", "ACME", "true", ""],
            ["a3", "07-MAR-2024", "4/A", "111", "ACME", "0", ""],
            ["a4", "08-MAR-2024", "4", "222", "OTH", "", ""],
            ["a5", "11-MAR-2024", "4", "111", "ACME", "0", "All sales were made under a Rule 10b5-1 trading plan."],
        ]),
        "REPORTINGOWNER": (["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"], [
            ["a1", "9", "Director"], ["a1", "10", "TenPercentOwner"], ["a2", "11", "Officer,Director"], ["a3", "11", "Officer"],
            ["a4", "12", "Officer"], ["a5", "13", "TenPercentOwner"],
        ]),
        "NONDERIV_TRANS": (["ACCESSION_NUMBER", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                            "SHRS_OWND_FOLWNG_TRANS"], [
            ["a1", 'Common "A" Stock', "04-MAR-2024", "P", "100", "10.5", "1100"],
            ["a1", "Common Stock", "04-MAR-2024", "M", "500", "1", "1600"],                    # an option exercise
            ["a2", "Common Stock", "04-MAR-2024", "S", "200", "11", ""],
            ["a3", "Common Stock", "04-MAR-2024", "S", "999", "11", ""],                   # an amendment
            ["a4", "Common Stock", "05-MAR-2024", "S", "300", "20", ""],
            ["a5", "Series B Preferred Stock", "05-MAR-2024", "P", "50", "25", ""],
            ["a5", "Common Stock", "05-MAR-0024", "P", "50", "10", ""],                    # a mistyped year
            ["a5", "Common Stock", "06-MAR-2024", "S", "70", "10", ""],
        ]),
        "FOOTNOTES": (["ACCESSION_NUMBER", "FOOTNOTE_TXT"], [
            ["a4", "Sold under a trading plan pursuant to Rule 10b5-1."], ["a1", "Held by a trust."],
        ]),
    }
    tables.update(changes)
    return archive(tables)


def test_an_insider_file_is_read_line_by_line():
    table = parse_insider_quarter(insider_zip())
    assert list(table.columns) == list(INSIDER_TRADE_COLUMNS)
    assert table["accession"].tolist() == ["a1", "a2", "a4", "a5"]                    # no exercise, amendment, preferred share or year 24
    first = table.iloc[0]
    assert (first["cik"], first["owner"], first["code"], first["shares"], first["price"], first["symbol"]) == (ACME, "0000000009", "P", 100.0, 10.5, "ACME")
    assert first["director"] and first["ten_percent_owner"] and not first["officer"]
    assert first["filed"] == pd.Timestamp("2024-03-05") and first["traded"] == pd.Timestamp("2024-03-04")
    assert first["held_after"] == 1100.0 and table["held_after"].isna().tolist() == [False, True, True, True]
    assert table["planned"].tolist() == [False, True, True, True]                     # the box, the footnote and the remark
    assert table.attrs["first_form"] == {ACME: pd.Timestamp("2024-03-05"), OTHER: pd.Timestamp("2024-03-08"), "0000000333": pd.Timestamp("2024-01-02")}
    only = parse_insider_quarter(insider_zip(), ciks=["222"])
    assert only["accession"].tolist() == ["a4"] and list(only.attrs["first_form"]) == [OTHER]
    later = only.assign(filed=pd.Timestamp("2024-05-02"))
    later.attrs["first_form"] = {OTHER: pd.Timestamp("2024-04-02"), "0000000444": pd.Timestamp("2024-04-05")}
    both = join_insider_quarters([later, only])
    assert len(both) == 2 and both.attrs["first_form"] == {OTHER: pd.Timestamp("2024-03-08"), "0000000444": pd.Timestamp("2024-04-05")}


def test_an_insider_file_with_another_layout_is_refused():
    with pytest.raises(DataSourceError, match="TRANS_CODE"):
        parse_insider_quarter(insider_zip(NONDERIV_TRANS=(["ACCESSION_NUMBER", "TRANS_DATE"], [["a1", "04-MAR-2024"]])))
    with pytest.raises(DataSourceError, match="no table FOOTNOTES"):
        parse_insider_quarter(archive({k: (["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERTRADINGSYMBOL", "AFF10B5ONE",
                                             "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE", "RPTOWNERCIK",
                                             "RPTOWNER_RELATIONSHIP"], []) for k in ("SUBMISSION", "NONDERIV_TRANS", "REPORTINGOWNER")}))


def trades_of(rows, cik: str = ACME) -> pd.DataFrame:
    """Trades from ``(owner, traded, filed, code)``, each of 100 shares at 10 by an officer."""
    table = pd.DataFrame([{"owner": o, "traded": pd.Timestamp(t), "filed": pd.Timestamp(f), "code": c} for o, t, f, c in rows])
    return table.assign(accession=[f"x{i}" for i in range(len(table))], cik=cik, symbol="ACME", officer=True, director=False, ten_percent_owner=False,
                        shares=100.0, price=10.0, held_after=np.arange(len(table), dtype=float), title="Common Stock", planned=False)[list(INSIDER_TRADE_COLUMNS)]


def test_an_insider_is_routine_after_three_years_of_the_same_month():
    rows = [("ann", f"{y}-03-10", f"{y}-03-12", "S") for y in (2015, 2016, 2017)] + [
        ("ann", "2017-08-01", "2017-08-03", "S"), ("ann", "2018-08-01", "2018-08-03", "P"),                    # any trade of the year counts as routine
        ("bob", "2015-03-10", "2015-03-12", "S"), ("bob", "2016-04-10", "2016-04-12", "S"), ("bob", "2017-03-10", "2017-03-12", "S"),
        ("bob", "2018-03-10", "2018-03-12", "S"),                                                                # no month three times in a row
        ("ann", "2019-03-10", "2019-03-12", "S")]                                                               # 2018 had no March trade: not routine any more
    routine = classify_insider_trades(trades_of(rows))
    assert [r[:2] for r, flag in zip(rows, routine) if flag] == [("ann", "2018-08-01")]
    # another company's shares do not make a habit
    both = pd.concat([trades_of(rows[:2]), trades_of(rows[2:3], OTHER), trades_of([("ann", "2018-03-10", "2018-03-12", "S")])], ignore_index=True)
    assert not classify_insider_trades(both).any()


def test_the_classification_uses_only_what_was_public():
    late = [("ann", "2015-03-10", "2015-03-12", "S"), ("ann", "2016-03-10", "2016-03-12", "S"), ("ann", "2017-03-10", "2018-06-01", "S"),
            ("ann", "2018-05-10", "2018-05-12", "S"), ("ann", "2018-09-10", "2018-09-12", "S")]
    assert classify_insider_trades(trades_of(late)).tolist() == [False, False, False, False, True]             # the 2017 trade was filed in June 2018


def test_silence_is_a_missing_third_trade():
    sessions = pd.bdate_range("2017-01-02", "2018-12-31")
    rows = [("ann", "2015-05-10", "2015-05-12", "S"), ("ann", "2016-05-20", "2016-05-23", "S"),                 # silent in May 2017
            ("bob", "2015-06-10", "2015-06-12", "P"), ("bob", "2016-06-20", "2016-06-23", "P"),                 # a buyer, silent in June 2017
            ("cat", "2015-05-10", "2015-05-12", "S"), ("cat", "2016-05-20", "2016-05-23", "S"), ("cat", "2017-05-02", "2017-05-04", "S"),
            ("dan", "2015-05-10", "2015-05-12", "S"), ("dan", "2016-05-20", "2016-05-23", "P"),                 # not the same trade twice
            ("eve", "2018-12-01", "2018-12-03", "P")]                                                           # the table lasts to the end of 2018
    events = insider_silence_events(trades_of(rows), sessions)
    got = {(e.owner, e.code, e.month.strftime("%Y-%m")): e.known for e in events.itertuples()}
    assert set(got) == {("ann", "S", "2017-05"), ("bob", "P", "2017-06"), ("cat", "S", "2018-05")}
    assert got[("ann", "S", "2017-05")] == pd.Timestamp("2017-06-07")                                           # the fifth session of June
    # a table that ends in May cannot know who sold in May, nor what happened later
    assert len(insider_silence_events(trades_of(rows), sessions, through="2017-05-31")) == 0
    assert set(insider_silence_events(trades_of(rows), sessions, through="2017-06-30")["owner"]) == {"ann"}
    # a sale filed after the month was judged does not undo the silence
    slow = trades_of(rows[:2] + [("ann", "2017-05-30", "2017-07-20", "S")])
    assert ("ann", pd.Timestamp("2017-06-07")) in set(zip(insider_silence_events(slow, sessions)["owner"], insider_silence_events(slow, sessions)["known"]))
    with pytest.raises(ValueError, match="wait"):
        insider_silence_events(slow, sessions, wait=0)


def company_panel(tickers=("ACME", "ACMB", "OTH"), ciks=("111", "111", "222"), start="2018-01-01", days=130, cap=(6e6, 4e6, 5e6)) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=days)
    index = pd.MultiIndex.from_product([dates, list(tickers)], names=["date", "ticker"])
    return pd.DataFrame({"cik": list(ciks) * days, "mkt_cap": list(cap) * days, "close_unadj": [10.0, 11.0, 20.0] * days}, index=index)


def test_insider_columns_show_a_trade_on_the_session_after_its_filing():
    panel = company_panel()
    history = [("old", "2014-02-03", "2014-02-04", "S")]                                                         # the table starts early enough
    trades = trades_of(history + [("ann", "2018-02-01", "2018-02-02", "P"),                                      # filed on a Friday
                                  ("bob", "2018-02-01", "2018-02-02", "S"), ("bob", "2018-02-05", "2018-02-05", "S")])
    out = insider_panel(panel, trades)
    buys, sales = out["insider_buys"].unstack(), out["insider_sales"].unstack()
    assert buys.loc["2018-02-05", "ACME"] == pytest.approx(1000 / 1e7) and buys.loc["2018-02-05", "ACMB"] == pytest.approx(1000 / 1e7)     # both classes
    assert (buys.loc[:"2018-02-02"] == 0).all().all() and np.nansum(buys) == pytest.approx(2e-4)
    assert sales.loc["2018-02-05", "ACME"] == pytest.approx(1e-4) and sales.loc["2018-02-06", "ACME"] == pytest.approx(1e-4)
    # the table ends in the first quarter: what follows is unknown, not quiet
    assert (buys["OTH"].loc[:"2018-04-02"] == 0).all() and out.loc["2018-04-03":].isna().all().all()
    longer = insider_panel(panel, trades, through="2018-05-31")
    assert (longer["insider_buys"].unstack()["OTH"].loc[:"2018-06-01"] == 0).all() and longer.loc["2018-06-04":].isna().all().all()
    assert out.attrs["insiders"]["neither"] == 4


def test_insider_columns_leave_out_plans_owners_habits_and_wrong_prices():
    panel = company_panel()
    base = trades_of([("old", "2014-02-03", "2014-02-04", "S")] + [("eve", f"{y}-02-01", f"{y}-02-02", "S") for y in (2015, 2016, 2017)] + [
        ("eve", "2018-03-01", "2018-03-02", "S"), ("ann", "2018-03-01", "2018-03-02", "S"), ("bob", "2018-03-01", "2018-03-02", "S"),
        ("cat", "2018-03-01", "2018-03-02", "S"), ("dan", "2018-03-01", "2018-03-02", "S")])
    base.loc[base["owner"] == "ann", "planned"] = True
    base.loc[base["owner"] == "bob", "officer"] = False                                                          # only a large holder
    base.loc[base["owner"] == "cat", "price"] = 1000.0                                                           # the total in place of the price
    out = insider_panel(panel, base)
    sales = out["insider_sales"].unstack()["ACME"]
    assert sales[sales > 0].to_dict() == {pd.Timestamp("2018-03-05"): pytest.approx(1e-4)}                       # dan alone
    counts = out.attrs["insiders"]
    assert (counts["routine"], counts["planned"], counts["price not that of the day"]) == (1, 1, 1)
    # eve sold every February for three years and not in 2018, which is known in March
    silent = out["insider_silent_sellers"].unstack()["ACME"]
    assert silent[silent > 0].to_dict() == {pd.Timestamp("2018-03-07"): 1.0}


def test_former_numbers_belong_to_the_company_and_missing_numbers_stay_missing():
    panel = company_panel(ciks=("111", "111", None))
    trades = pd.concat([trades_of([("old", "2014-02-03", "2014-02-04", "S")]), trades_of([("ann", "2018-02-01", "2018-02-02", "P")], "0000000999")], ignore_index=True)
    assert insider_panel(panel, trades)["insider_buys"].sum() == 0.0
    out = insider_panel(panel, trades, former_ciks={"111": ["999"]})
    assert out["insider_buys"].unstack().loc["2018-02-05", "ACME"] == pytest.approx(1e-4)
    assert out.xs("OTH", level=1).isna().all().all()
    with pytest.raises(ValueError, match="company of the panel"):
        insider_panel(company_panel(), trades, former_ciks={"111": ["222"]})
    with pytest.warns(UserWarning, match="less than three years"):
        insider_panel(panel, trades[trades["filed"] > "2017-01-01"], former_ciks={"111": ["999"]})


def test_a_company_whose_insiders_never_filed_is_missing_not_quiet():
    panel = company_panel(tickers=("ACME", "OTH", "NEW"), ciks=("111", "222", "333"))
    trades = trades_of([("old", "2014-02-03", "2014-02-04", "S"), ("ann", "2018-02-01", "2018-02-02", "P")])
    assert insider_panel(panel, trades)["insider_buys"].unstack().loc[:"2018-04-02"].notna().all().all()          # nothing said about it
    first = {ACME: "2010-01-01", "333": pd.Timestamp("2018-03-05")}
    trades.attrs["first_form"] = first
    out = insider_panel(panel, trades)
    seen = out["insider_buys"].unstack().loc[:"2018-04-02"].notna()
    assert seen["ACME"].all() and not seen["OTH"].any() and seen.index[seen["NEW"]].min() == pd.Timestamp("2018-03-06")
    assert out.attrs["insiders"]["companies without a form"] == 1
    trades.attrs = {}
    pd.testing.assert_frame_equal(insider_panel(panel, trades, first_form=first), out)
    moved = insider_panel(panel, trades, first_form={"999": "2010-01-01"}, former_ciks={"222": ["999"]})          # the forms of a predecessor count
    assert moved["insider_buys"].unstack().loc[:"2018-04-02"].notna().all().tolist() == [False, False, True]


def test_a_trade_on_several_forms_counts_once():
    history = ("old", "2014-02-03", "2014-02-04", "S")
    trades = trades_of([history, ("fund", "2018-02-01", "2018-02-02", "S"), ("manager", "2018-02-01", "2018-02-05", "S"), ("ann", "2018-02-01", "2018-02-02", "S")])
    trades["held_after"] = [0.0, 500.0, 500.0, 900.0]                                                            # ann's own trade of the same size
    out = insider_panel(company_panel(), trades)
    sales = out["insider_sales"].unstack()["ACME"]
    assert sales[sales > 0].to_dict() == {pd.Timestamp("2018-02-05"): pytest.approx(2e-4)} and out.attrs["insiders"]["reported on several forms"] == 1
    twins = trades.assign(accession=["x0", "x1", "x1", "x3"], filed=trades["filed"].where(trades["owner"] != "manager", pd.Timestamp("2018-02-02")))
    assert insider_panel(company_panel(), twins)["insider_sales"].unstack()["ACME"].sum() == pytest.approx(3e-4)       # two lines of one form
    unknown = trades.assign(held_after=np.nan)                                                                    # nothing to tell them apart: kept
    assert insider_panel(company_panel(), unknown)["insider_sales"].unstack()["ACME"].sum() == pytest.approx(3e-4)


def test_insider_columns_do_not_change_when_later_filings_are_added():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2013-01-01", "2018-06-15")
    rows = [(f"p{rng.integers(150)}", day, day + pd.Timedelta(days=int(rng.integers(0, 6))), "SP"[int(rng.random() < 0.2)])
            for day in rng.choice(days, 3000)]
    trades = trades_of(rows)
    panel = company_panel(days=110)
    whole = insider_panel(panel, trades)
    cut = pd.Timestamp("2018-04-10")
    early = insider_panel(panel[panel.index.get_level_values(0) <= cut], trades[trades["filed"] < cut])
    pd.testing.assert_frame_equal(whole.loc[early.index], early)
    assert (early > 0).any().all()


# ------------------------------------------------------------------------------------------------------ clients
def client_with(pages: dict) -> tuple:
    asked = []

    def transport(url, headers, timeout):
        asked.append(url)
        return pages[url]
    return HttpClient(user_agent="test", cache_dir=False, transport=transport), asked


def test_the_insider_client_reads_the_page_and_asks_for_the_quarters_it_needs():
    base = "https://www.sec.gov"
    page = (f'<a href="/files/x/2023q4_form345.zip">Q4</a> <a href="{base}/files/y/2024q1_form345.zip">Q1</a>').encode()
    http, asked = client_with({sec_insiders.INSIDER_DATA_PAGE: page, f"{base}/files/y/2024q1_form345.zip": insider_zip(),
                               f"{base}/files/x/2023q4_form345.zip": insider_zip()})
    client = SecInsiderClient(http=http)
    assert [str(q) for q in client.quarters()] == ["2023Q4", "2024Q1"]
    assert len(client.trades("2024-02-01", ciks=[111])) == 3 and len(asked) == 2
    assert len(client.trades("2020-01-01")) == 8 and set(client.trades("2020-01-01").attrs["first_form"]) == {ACME, OTHER, "0000000333"}
    with pytest.raises(DataSourceError, match="2022Q1"):
        client.quarter("2022Q1")
    with pytest.raises(DataSourceError, match="No quarterly file"):
        SecInsiderClient(http=client_with({sec_insiders.INSIDER_DATA_PAGE: b"<html></html>"})[0]).quarters()


def test_the_13f_client_understands_both_kinds_of_file_name():
    page = b'<a href="/f/2023q4_form13f.zip"></a><a href="/f/01jan2024-29feb2024_form13f.zip"></a><a href="/f/01mar2024-31may2024_form13f.zip"></a>'
    http, asked = client_with({sec_13f.FORM_13F_DATA_PAGE: page, **{f"https://www.sec.gov/f/{n}_form13f.zip": fund_zip() for n in
                               ("2023q4", "01jan2024-29feb2024", "01mar2024-31may2024")}})
    client = Sec13FClient(http=http)
    sets = client.sets()
    assert sets["start"].dt.strftime("%Y-%m-%d").tolist() == ["2023-10-01", "2024-01-01", "2024-03-01"]
    assert sets["end"].dt.strftime("%Y-%m-%d").tolist() == ["2023-12-31", "2024-02-29", "2024-05-31"]
    filings, holdings = client.reports("2024-02-01", "2024-02-20")
    assert len(asked) == 2 and len(filings) == 3 and len(holdings) == 4


def test_the_fails_client_picks_half_months():
    page = b'<a href="/d/cnsfails202402b.zip"></a><a href="/d/cnsfails202402a.zip"></a><a href="/d/cnsfails202401b.zip"></a>'
    http, asked = client_with({sec_fails.FAILS_DATA_PAGE: page, **{f"https://www.sec.gov/d/cnsfails{h}.zip": fails_zip() for h in
                               ("202402a", "202402b", "202401b")}})
    client = SecFailsClient(http=http)
    assert list(client.files()) == ["202401b", "202402a", "202402b"]
    assert len(client.fails("2024-02-10")) == 2 * 2 and len(asked) == 3


# ------------------------------------------------------------------------------------------------------ CUSIPs
def fails_zip() -> bytes:
    text = "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE\n20240205|00011122|ACME|500|ACME \"A\" INC|10.55\n20240205|222333444|OTH|7|OTHER|.\nTrailer record count 2\n"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as handle:
        handle.writestr("cnsfails202402a.txt", text)
    return buffer.getvalue()


def test_a_fails_file_is_read_without_its_last_lines():
    table = parse_fails_file(fails_zip())
    assert table["cusip"].tolist() == ["000011122", "222333444"] and table["price"].isna().tolist() == [False, True]
    assert table["date"].tolist() == [pd.Timestamp("2024-02-05")] * 2


def test_cusips_are_matched_by_the_close_of_the_day_before():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2020-01-01", periods=200)
    prices = pd.DataFrame(np.round(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (200, 3)), axis=0)), 2), index=days, columns=["AAA", "BBB", "CCC"])
    rows = []
    for k in range(1, 200):
        rows.append((days[k], "111111111" if k < 100 else "111111112", "OLD" if k < 100 else "AAA", prices["AAA"].iloc[k - 1]))      # a new number half-way
        rows.append((days[k], "222222222", "AAA", prices["BBB"].iloc[k - 1]))                                       # the symbol is wrong, the price is right
        rows.append((days[k], "333333333", "CCC", prices["CCC"].iloc[k]))                                           # the price of the day itself
        rows.append((days[k], "444444444", "OTC", 0.05))
        rows.append((days[k], "555555555", "STALE", prices["CCC"].iloc[30]))                                        # one price for ever
    fails = pd.DataFrame(rows, columns=["date", "cusip", "symbol", "price"])
    close = prices.stack()
    out = match_cusips(fails, close).set_index("cusip")
    assert out["asset"].to_dict() == {"111111111": "AAA", "111111112": "AAA", "222222222": "BBB"}
    assert out.loc["111111111", "symbols"] == "OLD" and out.loc["111111111", "last"] < out.loc["111111112", "first"]
    assert (out["share"] == 1.0).all()


# ------------------------------------------------------------------------------------------------------ managers' holdings
def fund_zip() -> bytes:
    return archive({
        "SUBMISSION": (["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "CIK", "PERIODOFREPORT"], [
            ["f1", "14-FEB-2024", "13F-HR", "71", "31-DEC-2023"], ["f2", "20-FEB-2024", "13F-HR/A", "71", "31-DEC-2023"],
            ["f3", "10-FEB-2024", "13F-NT", "72", "31-DEC-2023"]]),
        "COVERPAGE": (["ACCESSION_NUMBER", "AMENDMENTTYPE", "FILINGMANAGER_NAME"], [["f1", "", "FUND ONE"], ["f2", "Restatement", "FUND ONE"],
                                                                                  ["f3", "", "FUND TWO"]]),
        "INFOTABLE": (["ACCESSION_NUMBER", "CUSIP", "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"], [
            ["f1", "00011122", "600", "60", "SH", ""], ["f1", "000011122", "400", "40", "SH", ""],               # two lines of one stock (two funds)
            ["f1", "222333444", "1000", "10", "SH", ""], ["f1", "222333444", "5000", "50", "SH", "Put"],         # a put
            ["f1", "777777777", "2000", "9", "SH", ""], ["f1", "888888888", "300", "300", "PRN", ""],            # a bond
            ["f2", "000011122", "1", "1", "SH", ""]]),
    }, folder="set/")


def test_a_13f_file_is_read_and_the_whole_book_is_measured():
    filings, holdings = parse_13f_set(fund_zip(), cusips=["000011122", "222333444"])
    first = filings.set_index("accession").loc["f1"]
    assert (first["cik"], first["period"], first["form"], first["manager"]) == ("0000000071", pd.Timestamp("2023-12-31"), "13F-HR", "FUND ONE")
    assert first["book_value"] == 4000 and first["positions"] == 3                                            # with the stock that is not asked for
    lines = holdings[holdings["accession"] == "f1"].set_index("cusip")
    assert lines["shares"].to_dict() == {"000011122": 100.0, "222333444": 10.0} and lines.loc["000011122", "value"] == 1000
    assert np.isnan(filings.set_index("accession").loc["f3", "positions"])
    assert filings["amendment"].tolist() == ["", "RESTATEMENT", ""]


def test_the_deadline_moves_past_weekends_and_holidays():
    assert filing_deadline_13f("2024-03-31") == pd.Timestamp("2024-05-15")
    assert filing_deadline_13f("2025-12-31") == pd.Timestamp("2026-02-17")                                     # Saturday, then Presidents' Day
    assert filing_deadline_13f("2026-09-30") == pd.Timestamp("2026-11-16")


CUSIPS = {"AAA": "111111111", "BBB": "222222222", "CCC": "333333333"}


def fund_market(positions: dict, quarters: int = 7, late=(), extra_positions: int = 20):
    """
    Reports, positions, map and panel from ``{manager: function(quarter number, asset number) -> shares}``. Each company has 1000 shares at a
    price of 10, so that 10 shares are 1% of it.
    """
    ends = pd.date_range("2020-03-31", periods=quarters, freq="QE")
    filings, holdings = [], []
    for manager, shares in positions.items():
        for q, end in enumerate(ends):
            name = f"{manager}-{q}"
            held = {c: float(shares(q, k)) for k, c in enumerate(CUSIPS.values())}
            held = {c: s for c, s in held.items() if s > 0}
            filed = filing_deadline_13f(end) + pd.Timedelta(days=3 if (manager, q) in late else 0)
            filings.append((name, filed, manager, end, "13F-HR", "", manager.upper(), 10.0 * sum(held.values()), float(extra_positions + len(held))))
            holdings += [(name, c, s, 10.0 * s) for c, s in held.items()]
    filings = pd.DataFrame(filings, columns=["accession", "filed", "cik", "period", "form", "amendment", "manager", "book_value", "positions"])
    holdings = pd.DataFrame(holdings, columns=["accession", "cusip", "shares", "value"])
    days = pd.bdate_range("2020-01-02", ends[-1] + pd.Timedelta(days=80))
    panel = pd.DataFrame({"mkt_cap": 10_000.0, "close_unadj": 10.0}, index=pd.MultiIndex.from_product([days, list(CUSIPS)], names=["date", "ticker"]))
    cusip_map = pd.DataFrame({"cusip": list(CUSIPS.values()), "asset": list(CUSIPS), "first": days[0], "last": days[-1]})
    return filings, holdings, cusip_map, panel, ends


def trader(q, k):
    return 40.0 if (q + k) % 2 else 20.0


def holder(q, k):
    return 30.0


def test_ownership_weights_and_churn():
    filings, holdings, cusip_map, panel, ends = fund_market({"m1": trader, "m2": holder})
    books = fund_books(filings, holdings, cusip_map, panel)
    assert isinstance(books, FundBooks) and list(books.periods) == list(ends) and list(books.managers) == ["m1", "m2"]
    np.testing.assert_allclose(books.ownership[ends[0]].toarray(), [[0.02, 0.04, 0.02], [0.03, 0.03, 0.03]])
    np.testing.assert_allclose(books.weight[ends[0]].toarray()[0], [0.25, 0.5, 0.25])
    churn = books.churn()
    assert churn.iloc[0].isna().all() and (churn["m2"].iloc[1:] == 0).all()
    np.testing.assert_allclose(churn["m1"].iloc[1:], 60 / 90)                                                   # 60 shares traded, 80 and 100 held
    focused = focused_managers(books)
    assert not focused["m2"].any() and focused["m1"].tolist() == [False] * 4 + [True] * 3
    assert not focused_managers(books, max_positions=20)["m1"].any() and not focused_managers(books, min_churn=0.7)["m1"].any()
    with pytest.raises(ValueError, match="min_positions"):
        focused_managers(books, min_positions=5, max_positions=4)


def test_a_split_is_not_a_trade():
    filings, holdings, cusip_map, panel, ends = fund_market({"m2": holder})
    after = filings.set_index("accession")["period"].reindex(holdings["accession"]).to_numpy() >= ends[3]
    split = after & (holdings["cusip"] == CUSIPS["AAA"]).to_numpy()
    holdings.loc[split, "shares"] *= 4                                                                          # each worth a quarter
    days = panel.index.get_level_values(0)
    panel.loc[(days > ends[2]) & (panel.index.get_level_values(1) == "AAA"), "close_unadj"] /= 4
    churn = fund_books(filings, holdings, cusip_map, panel).churn()
    np.testing.assert_allclose(churn["m2"].iloc[1:], 0.0, atol=1e-12)


def test_late_amended_and_doubled_reports():
    filings, holdings, cusip_map, panel, ends = fund_market({"m1": trader, "m2": holder}, late={("m2", 1)})
    books = fund_books(filings, holdings, cusip_map, panel)
    assert books.filed["m2"].tolist() == [True, False] + [True] * 5 and books.counts["late"] == 1
    assert books.churn()["m2"].isna().tolist() == [True] * 3 + [False] * 4                                    # both quarters next to the missing one
    again = filings[filings["accession"] == "m1-0"].assign(accession="new")
    more = pd.concat([holdings, pd.DataFrame({"accession": ["new", "amended"], "cusip": CUSIPS["AAA"], "shares": [70.0, 90.0], "value": [700.0, 900.0]})])
    two = fund_books(pd.concat([filings, again]), more, cusip_map, panel)
    assert two.ownership[ends[0]].toarray()[0].tolist() == [0.07, 0.0, 0.0]                                   # the later of two reports of one day
    change = again.assign(accession="amended", form="13F-HR/A")
    more_holdings = fund_books(pd.concat([filings, change.assign(amendment="NEW HOLDINGS")]), more, cusip_map, panel)
    np.testing.assert_allclose(more_holdings.ownership[ends[0]].toarray()[0], [0.02, 0.04, 0.02])
    assert more_holdings.counts["other amendments"] == 1 and more_holdings.counts["corrected"] == 0
    corrected = fund_books(pd.concat([filings, change.assign(amendment="RESTATEMENT")]), more, cusip_map, panel)
    np.testing.assert_allclose(corrected.ownership[ends[0]].toarray()[0], [0.09, 0.0, 0.0])                    # the whole report anew
    assert corrected.counts["corrected"] == 1
    too_late = change.assign(amendment="RESTATEMENT", filed=filing_deadline_13f(ends[0]) + pd.Timedelta(days=1))
    np.testing.assert_allclose(fund_books(pd.concat([filings, too_late]), more, cusip_map, panel).ownership[ends[0]].toarray()[0], [0.02, 0.04, 0.02])


def test_wrong_numbers_of_shares_are_found_by_the_value():
    filings, holdings, cusip_map, panel, ends = fund_market({f"m{i}": trader for i in range(4)})
    clean = fund_books(filings, holdings, cusip_map, panel)
    thousands = holdings.assign(value=np.where(holdings["accession"].str.startswith("m1"), holdings["value"] / 1000, holdings["value"]))
    same = fund_books(filings.assign(book_value=np.where(filings["cik"] == "m1", filings["book_value"] / 1000, filings["book_value"])), thousands, cusip_map, panel)
    for end in ends:                                                                                            # the unit is that of each report
        np.testing.assert_array_equal(same.ownership[end].toarray(), clean.ownership[end].toarray())
    # one digit too many in one position: left out, the rest of the report stays
    typo = holdings.copy()
    typo.loc[(typo["accession"] == "m2-3") & (typo["cusip"] == CUSIPS["AAA"]), "shares"] *= 10
    books = fund_books(filings, typo, cusip_map, panel)
    assert books.counts["positions with a wrong value or number of shares"] == 1 and books.filed.all().all()
    want = clean.ownership[ends[3]].toarray()
    want[2, 0] = 0.0
    np.testing.assert_array_equal(books.ownership[ends[3]].toarray(), want)
    # the value typed in the column of the shares, for the whole report: as if it had not been filed
    wrong = holdings.assign(shares=np.where(holdings["accession"] == "m2-3", holdings["value"], holdings["shares"]))
    books = fund_books(filings, wrong, cusip_map, panel)
    assert books.counts["reports with mostly wrong positions"] == 1 and books.filed["m2"].tolist() == [True] * 3 + [False] + [True] * 3
    assert books.ownership[ends[3]].toarray()[2].sum() == 0.0
    # nobody's value fits the panel's price of one stock: that stock is missing for the quarter
    days = panel.index.get_level_values(0)
    odd = panel.copy()
    odd.loc[(days == days[days <= ends[3]].max()) & (panel.index.get_level_values(1) == "BBB"), "close_unadj"] = 55.0
    books = fund_books(filings, holdings, cusip_map, odd)
    assert books.cap.isna().stack().loc[lambda x: x].index.tolist() == [(ends[3], "BBB")] and books.counts["stocks with a wrong price"] == 1
    with pytest.raises(ValueError, match="price_band"):
        fund_books(filings, holdings, cusip_map, panel, price_band=1.0)


def test_the_quarter_before_settles_which_of_two_numbers_is_wrong():
    filings, holdings, cusip_map, panel, ends = fund_market({f"m{i}": holder for i in range(8)})
    clean = fund_books(filings, holdings, cusip_map, panel)
    aaa = holdings["cusip"] == CUSIPS["AAA"]
    # a split ten days after the quarter's end: m1 already counts the new shares, and still holds the stock
    counted_later = holdings.copy()
    counted_later.loc[(counted_later["accession"] == "m1-3") & aaa, "shares"] *= 3
    # m2 types one value ten times too high; every value of m3 is ten times too high, the total too
    wrong = counted_later.copy()
    wrong.loc[(wrong["accession"] == "m2-3") & aaa, "value"] *= 10
    wrong.loc[wrong["accession"] == "m3-3", "value"] *= 10
    book = np.where(filings["accession"] == "m3-3", 10.0 * filings["book_value"], filings["book_value"])
    books = fund_books(filings.assign(book_value=book), wrong, cusip_map, panel)
    np.testing.assert_allclose(books.ownership[ends[3]].toarray(), clean.ownership[ends[3]].toarray())
    np.testing.assert_allclose(books.weight[ends[3]].toarray(), clean.weight[ends[3]].toarray())
    assert books.filed.all().all() and books.counts["positions with a wrong value or number of shares"] == 5
    assert (books.counts["of these settled by the value"], books.counts["of these settled by the shares"]) == (1, 4)
    assert (fund_ownership_table(books)["ownership_breadth_change"].dropna() == 0.0).all()
    # in the first quarter there is nothing to compare with
    first = holdings.copy()
    first.loc[(first["accession"] == "m1-0") & aaa, "shares"] *= 3
    assert fund_books(filings, first, cusip_map, panel).ownership[ends[0]].toarray()[1].tolist() == [0.0, 0.03, 0.03]


def test_a_map_may_know_more_assets_than_the_panel():
    filings, holdings, cusip_map, panel, ends = fund_market({f"m{i}": trader for i in range(4)})
    whole = fund_books(filings, holdings, cusip_map, panel)
    part = fund_books(filings, holdings, cusip_map, panel[panel.index.get_level_values(1) != "CCC"])
    assert list(part.assets) == ["AAA", "BBB"] and part.cap.notna().all().all()
    for end in ends:
        np.testing.assert_allclose(part.ownership[end].toarray(), whole.ownership[end].toarray()[:, :2])


def test_an_old_number_of_shares_below_the_limit_is_found_by_the_quarter_before():
    # four managers hold 20% each; a merger paid in shares adds 40% to the company and to what they hold: 112% of the old number
    filings, holdings, cusip_map, panel, ends = fund_market({f"m{i}": (lambda q, k: 280.0 if (k == 0 and q >= 3) else 200.0) for i in range(4)})
    days, tickers = panel.index.get_level_values(0), panel.index.get_level_values(1)
    late = panel.copy()
    late.loc[(tickers == "AAA") & (days > ends[3]), "mkt_cap"] *= 1.4
    books = fund_books(filings, holdings, cusip_map, late)
    for end in ends:
        np.testing.assert_allclose(books.ownership[end].toarray()[:, 0], 0.2)
    assert books.counts["stocks with a late number of shares"] == 1
    # the same later number after a purchase by the managers alone, or because of a split, replaces nothing
    fewer = holdings.copy()
    fewer.loc[(fewer["cusip"] == CUSIPS["AAA"]) & (fewer["shares"] == 280.0), ["shares", "value"]] = [200.0, 2000.0]
    issued = fund_books(filings, fewer, cusip_map, late)
    assert issued.counts["stocks with a late number of shares"] == 0 and issued.cap.loc[ends[3], "AAA"] == 10_000.0
    halved = panel.copy()
    halved.loc[(tickers == "AAA") & (days > ends[3]), "close_unadj"] /= 1.4
    doubled = holdings.copy()
    after = doubled["accession"].str[-1].astype(int) > 3
    doubled.loc[(doubled["cusip"] == CUSIPS["AAA"]) & after, "shares"] *= 1.4
    assert fund_books(filings, doubled, cusip_map, halved).counts["stocks with a late number of shares"] == 0


def test_an_old_number_of_shares_outstanding_is_replaced_or_missing():
    # everybody holds 40% of a company that has just doubled its shares to pay for another one: 160% of the old number
    filings, holdings, cusip_map, panel, ends = fund_market({f"m{i}": (lambda q, k: 400.0 if (k == 0 and q == 3) else 200.0) for i in range(4)})
    days, tickers = panel.index.get_level_values(0), panel.index.get_level_values(1)
    late = panel.copy()
    late.loc[(tickers == "AAA") & (days > ends[3]), "mkt_cap"] *= 2
    books = fund_books(filings, holdings, cusip_map, late)
    np.testing.assert_allclose(books.ownership[ends[3]].toarray()[:, 0], 0.2)                                   # over 2000 shares, known at the deadline
    assert books.cap.loc[ends[3], "AAA"] == 20_000.0 and books.counts["stocks with a late number of shares"] == 1
    never = fund_books(filings, holdings, cusip_map, panel)
    assert np.isnan(never.cap.loc[ends[3], "AAA"]) and never.counts["stocks above the largest total"] == 1
    assert np.isnan(fund_ownership_table(never).loc[(ends[4], "AAA"), "ownership_breadth_change"])


def test_a_report_in_a_wrong_unit_takes_no_stock_from_the_others():
    # the fifth manager writes a thousand times its shares and its values, which agree with each other: 20,000 shares of a company that has 1,000
    filings, holdings, cusip_map, panel, ends = fund_market({**{f"m{i}": holder for i in range(4)}, "m4": lambda q, k: (20.0, 20.0, 0.1)[k]})
    wrong = holdings["accession"] == "m4-3"
    absurd = holdings.copy()
    absurd.loc[wrong, ["shares", "value"]] *= 1000.0
    one = fund_books(filings, absurd, cusip_map, panel)                                                         # two above half of a company, the third at a tenth
    assert one.cap.notna().all(axis=None) and one.counts["stocks above the largest total"] == 0 and one.counts["positions too large"] == 2
    np.testing.assert_allclose(one.ownership[ends[3]].toarray()[:4], 0.03)
    assert one.ownership[ends[3]].toarray()[4].tolist() == [0.0, 0.0, 0.1]
    absurd.loc[wrong & (holdings["cusip"] == CUSIPS["CCC"]), ["shares", "value"]] *= 200.0                      # a third one: nothing in the report is believed
    whole = fund_books(filings, absurd, cusip_map, panel)
    assert whole.ownership[ends[3]].toarray()[4].tolist() == [0.0, 0.0, 0.0] and np.isnan(whole.positions.loc[ends[3], "m4"])
    assert whole.cap.notna().all(axis=None) and whole.counts["reports with mostly wrong positions"] == 1


def test_the_first_report_of_a_manager_is_not_a_purchase():
    filings, holdings, cusip_map, panel, ends = fund_market({"m1": holder, "m2": holder})
    new = filings["accession"].isin([f"m2-{q}" for q in range(5)])
    books = fund_books(filings[~new], holdings, cusip_map, panel)
    everyone = fund_ownership_table(books, books.filed)
    assert (everyone.loc[ends[5], ["fund_ownership", "fund_ownership_usual"]] == 0.03).all().all()                # m2 reports for the first time


def test_what_the_table_says_about_a_stock():
    # m1 and m3 trade a lot; m1 adds to AAA in the last quarter; m2 never trades
    def adds(q, k):
        return 100.0 if (q == 6 and k == 0) else trader(q, k)
    filings, holdings, cusip_map, panel, ends = fund_market({"m1": adds, "m2": lambda q, k: 30.0 if (k < 2 or q == 6) else 0.0, "m3": trader})
    books = fund_books(filings, holdings, cusip_map, panel)
    table = fund_ownership_table(books, min_holders=2)
    last = table.xs(ends[6], level="period")
    np.testing.assert_allclose(last["fund_ownership"], [0.12, 0.08, 0.04])
    np.testing.assert_allclose(last["fund_ownership_usual"], [0.06, 0.06, 0.06])                              # mean of 0.08, 0.04, 0.08, 0.04
    np.testing.assert_allclose(last["ownership_breadth_change"], [0.0, 0.0, 1 / 3])                            # m2 entered CCC
    # m1 has 100, 40, 20 of 160 in 23 positions, m3 has 20, 40, 20 of 80
    np.testing.assert_allclose(last["fund_conviction"], np.log([(100 / 160 + 20 / 80) * 23 / 2, (40 / 160 + 40 / 80) * 23 / 2, (20 / 160 + 20 / 80) * 23 / 2]))
    assert last["fund_holders"].tolist() == [2.0, 2.0, 2.0]
    assert table.xs(ends[6], level="period")["fund_conviction"].notna().all() and fund_ownership_table(books).xs(ends[6], level="period")["fund_conviction"].isna().all()
    assert table.xs(ends[3], level="period")[["fund_ownership", "fund_conviction"]].isna().all().all()        # nobody is focused yet
    assert table.xs(ends[4], level="period")["fund_ownership_usual"].notna().all()


def test_a_stock_without_a_number_is_missing_not_unowned():
    filings, holdings, cusip_map, panel, ends = fund_market({"m1": trader, "m3": trader})
    table = fund_ownership_table(fund_books(filings, holdings, cusip_map[cusip_map["asset"] != "CCC"], panel))
    assert table.xs("CCC", level="asset")[["fund_ownership", "ownership_breadth_change"]].isna().all().all()
    ended = cusip_map.assign(last=pd.Timestamp("2020-07-15"))                                                  # accepted for a hundred days more
    late = fund_ownership_table(fund_books(filings, holdings, ended, panel))
    assert late["ownership_breadth_change"].unstack().notna().all(axis=1).tolist() == [False, True, True] + [False] * 4


def test_a_quarter_shows_after_its_deadline_and_not_for_ever():
    filings, holdings, cusip_map, panel, ends = fund_market({"m1": trader, "m3": trader})
    table = fund_ownership_table(fund_books(filings, holdings, cusip_map, panel))
    out = fund_ownership_panel(panel.index, table)
    period = out["fund_holdings_period"].groupby(level=0).first()
    deadline = filing_deadline_13f(ends[4])
    assert period[deadline] == ends[3] and period[deadline + pd.offsets.BDay(1)] == ends[4]
    assert out.xs("AAA", level=1).loc[deadline + pd.offsets.BDay(1), "fund_ownership"] == pytest.approx(table.loc[(ends[4], "AAA"), "fund_ownership"])
    assert out[out.index.get_level_values(0) <= filing_deadline_13f(ends[0])].isna().all().all()
    short = fund_ownership_panel(panel.index, table, max_age_days=10)
    assert short["fund_holdings_period"].groupby(level=0).first()[deadline + pd.Timedelta(days=30):].iloc[0] is pd.NaT


def test_fund_columns_do_not_change_when_later_reports_are_added():
    rng = np.random.default_rng(3)
    book = rng.uniform(5, 60, (12, 9, 3))
    filings, holdings, cusip_map, panel, ends = fund_market({f"m{i}": (lambda q, k, i=i: book[i, q, k]) for i in range(12)}, quarters=9)
    whole = fund_ownership_panel(panel.index, fund_ownership_table(fund_books(filings, holdings, cusip_map, panel)))
    cut = filing_deadline_13f(ends[6]) + pd.Timedelta(days=20)
    early_index = panel.index[panel.index.get_level_values(0) <= cut]
    early = fund_ownership_panel(early_index, fund_ownership_table(fund_books(filings[filings["filed"] <= cut], holdings, cusip_map, panel.loc[early_index])))
    pd.testing.assert_frame_equal(whole.loc[early_index], early)
    assert early["fund_conviction"].notna().any()
