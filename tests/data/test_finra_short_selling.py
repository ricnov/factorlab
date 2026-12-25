"""
The FINRA short selling client, on files in the layouts FINRA serves (no network).

The samples copy the layout of files downloaded on 23 December 2026 (line ends, record count, six-decimal
share volumes, the bare and the quoted short interest format with its ``\\/`` escape, the flags and the
999.99 marker); the symbols and the numbers are invented. The schedule test uses the 28 settlement and
publication dates of FINRA's own table for November 2026 to December 2027, and the dates on which 19 short
interest files were stamped on FINRA's server.
"""
from __future__ import annotations

import gzip
import os
import time
import urllib.error
import warnings
import zlib
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient
from factorlab.data.sources.finra import (
    DEFAULT_SHORT_INTEREST_LAG,
    FINRA_DISSEMINATION_LAG,
    FINRA_SHORT_PANEL_COLUMNS,
    FinraClient,
    finra_settlement_dates,
    finra_short_panel,
    finra_symbol_to_ticker,
    parse_finra_short_interest,
    parse_finra_short_volume,
    short_interest_available_date,
    ticker_to_finra_symbol,
    us_exchange_holidays,
)

# ------------------------------------------------------------------------------------------------ sample files
DAILY_2018 = (
    "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n"
    "20180801|AAA|120000|15|600000|Q,N\r\n"
    "20180801|BBB/B|250000|100|900000|Q,N\r\n"
    "20180801|CCCpD|2500|0|3000|N\r\n"
    "3\r\n"
)
DAILY_2026 = (
    "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n"
    "20261125|AAA|500000.123456|3500|1000000.654321|B,Q,N\r\n"
    "20261125|BBB/B|750000.500000|1400.310000|1600000.250000|B,Q,N\r\n"
    "20261125|NA|4|0|2000.714589|Q\r\n"
    "20261125|DDD/WS|150|0|4900.202843|B,Q\r\n"
    "4\r\n"
)
INTEREST_HEADER = (
    "accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|"
    "currentShortPositionQuantity|previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|"
    "daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate"
)
#: symbol, name, exchange code, market, current, previous, split flag, average volume, days to cover, revision, % change, change
INTEREST_ROWS = [
    ("AAA", "Alpha Technologies Inc.", "A", "NYSE", 4600000, 5000000, "", 2300000, "2.00", "", "-8.00", -400000),
    ("BBBB", "BETA HOLDINGS Class B", "A", "NYSE", 16000000, 16400000, "", 5000000, "3.20", "", "-2.44", -400000),
    ("CCCPRD", "Gamma Realty Trust, Inc. 6.375", "A", "NYSE", 400, 1600, "", 8000, "1.00", "", "-75.00", -1200),
    ("DDDDF", "DELTA A/S Copenhagen Ordinary", "S", "OTC", 500, 1100, "", 0, "999.99", "", "-54.55", -600),
    ("EEE", "Epsilon, Inc", "A", "NYSE", 14000000, 52000000, "", 4600000, "3.04", "R", "-73.08", -38000000),
    ("FFF", "Zeta Bitcoin ETF", "E", "ARCA", 13000000, 24000000, "S", 21000000, "1.00", "", "-45.83", -11000000),
]


def interest_text(day: str, rows: Sequence[tuple] = INTEREST_ROWS, quoted: bool = False) -> str:
    """A short interest file in the bare layout (2018 to August 2026) or the quoted one (from October 2026)."""
    stamp = pd.Timestamp(day)
    lines = [INTEREST_HEADER.split("|")]
    for symbol, name, code, market, current, previous, split, volume, cover, revision, percent, change in rows:
        lines.append([f"{stamp:%Y%m%d}", symbol, name, code, market, str(current), str(previous), split, str(volume), cover,
                      revision, percent, str(change), f"{stamp:%Y-%m-%d}"])
    if not quoted:
        return "\n".join("|".join(fields) for fields in lines) + "\n"
    # FINRA quotes every non-empty field, leaves an empty field bare and escapes a slash with a backslash
    return "\n".join("|".join('"' + f.replace("/", "\\/") + '"' if f else "" for f in fields) for fields in lines) + "\n"


def daily_text(day: str, rows: Mapping[str, Tuple[float, float]]) -> str:
    """A daily file: symbol -> (short volume, total volume), six decimals as in 2026."""
    stamp = pd.Timestamp(day)
    lines = ["Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market"]
    lines += [f"{stamp:%Y%m%d}|{symbol}|{short:.6f}|0|{total:.6f}|B,Q,N" for symbol, (short, total) in rows.items()]
    return "\r\n".join(lines + [str(len(rows))]) + "\r\n"


class FakeFinra:
    """``fetch(url)``: the text of the files it holds, ``None`` for any other address (FINRA answers 403 there)."""

    def __init__(self, files: Optional[Dict[str, str]] = None):
        self.files: Dict[str, str] = dict(files or {})
        self.calls: List[str] = []

    def add(self, kind: str, day: str, text: str) -> None:
        self.files[FinraClient.file_url(kind, day)] = text

    def __call__(self, url: str) -> Optional[bytes]:
        self.calls.append(url)
        text = self.files.get(url)
        return None if text is None else text.encode()


def november_world() -> FakeFinra:
    """Daily files of 16 to 27 November 2026 (26 November is Thanksgiving) and three short interest reports."""
    fake = FakeFinra()
    days = pd.bdate_range("2026-11-16", "2026-11-27").difference([pd.Timestamp("2026-11-26")])
    for i, day in enumerate(days):
        fake.add("short_volume", day, daily_text(day, {"AAA": (100.5 + i, 250.25 + i), "BBB/B": (40.0 + i, 90.0), "ZZZ": (1.0, 3.0)}))
    for day, scale in (("2026-10-15", 1.0), ("2026-10-30", 2.0), ("2026-11-13", 3.0)):
        rows = [(s, n, c, m, int(cur * scale), prev, sp, vol, cov, rev, pct, chg)
                for s, n, c, m, cur, prev, sp, vol, cov, rev, pct, chg in INTEREST_ROWS]
        fake.add("short_interest", day, interest_text(day, rows, quoted=day != "2026-10-15"))
    return fake


# ------------------------------------------------------------------------------------------------ parsers
def test_daily_file_is_parsed_in_the_whole_share_layout_of_2018_and_the_fractional_layout_of_2026():
    old = parse_finra_short_volume(DAILY_2018, require_trailer=True)
    assert list(old.columns) == ["date", "symbol", "short_volume", "short_exempt_volume", "total_volume", "market"]
    assert old["symbol"].tolist() == ["AAA", "BBB/B", "CCCpD"]
    assert (old["date"] == pd.Timestamp("2018-08-01")).all()
    assert old["short_volume"].tolist() == [120000.0, 250000.0, 2500.0]
    assert old["total_volume"].tolist() == [600000.0, 900000.0, 3000.0]
    assert old["market"].tolist() == ["Q,N", "Q,N", "N"]

    new = parse_finra_short_volume(DAILY_2026, require_trailer=True)
    assert new["short_volume"].tolist() == [500000.123456, 750000.5, 4.0, 150.0]
    assert new["short_exempt_volume"].tolist() == [3500.0, 1400.31, 0.0, 0.0]
    assert new["total_volume"].iloc[0] == 1000000.654321
    # "NA" is a ticker, not a missing value
    assert new["symbol"].tolist() == ["AAA", "BBB/B", "NA", "DDD/WS"]
    assert new["short_volume"].dtype == np.float64 and str(new["date"].dtype) == "datetime64[ns]"
    # bytes, a byte-order mark and plain line ends are read the same way
    assert parse_finra_short_volume(("\ufeff" + DAILY_2026.replace("\r\n", "\n")).encode()).equals(new)


def test_daily_file_before_the_short_exempt_column_and_an_empty_day_are_read():
    legacy = parse_finra_short_volume("Date|Symbol|ShortVolume|TotalVolume|Market\n20100104|AAA|10|40|Q\n1\n")
    assert legacy["short_volume"].tolist() == [10.0] and np.isnan(legacy["short_exempt_volume"].iloc[0])
    empty = parse_finra_short_volume("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n0\r\n", require_trailer=True)
    assert len(empty) == 0 and list(empty.columns) == list(legacy.columns)


def test_daily_file_that_is_cut_short_or_is_an_error_page_is_refused():
    cut = DAILY_2026.replace("20261125|DDD/WS|150|0|4900.202843|B,Q\r\n", "")
    with pytest.raises(DataSourceError, match="announces 4 records and has 3"):
        parse_finra_short_volume(cut)
    without_count = DAILY_2026.rsplit("4\r\n", 1)[0]
    assert len(parse_finra_short_volume(without_count)) == 4               # tolerated when the count is not asked for
    with pytest.raises(DataSourceError, match="not the record count"):
        parse_finra_short_volume(without_count, require_trailer=True)
    with pytest.raises(DataSourceError, match="XML or HTML page"):
        parse_finra_short_volume('<?xml version="1.0"?><Error><Code>AccessDenied</Code></Error>')
    with pytest.raises(DataSourceError, match="unexpected header"):
        parse_finra_short_volume("a|b|c\n1|2|3\n")
    with pytest.raises(DataSourceError, match="has not 6 fields"):
        parse_finra_short_volume("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20261125|AAA|1|0|2\n")
    with pytest.raises(DataSourceError, match="empty"):
        parse_finra_short_volume("  \n")
    with pytest.raises(TypeError, match="text of the file"):
        parse_finra_short_volume(123)


def test_short_interest_file_gives_the_same_table_in_the_bare_and_in_the_quoted_layout():
    bare = parse_finra_short_interest(interest_text("2026-08-31"))
    quoted_text = interest_text("2026-08-31", quoted=True)
    assert quoted_text.splitlines()[1].startswith('"20260831"|"AAA"|"Alpha Technologies Inc."|"A"|"NYSE"|"4600000"|"5000000"||')
    assert '"DELTA A\\/S Copenhagen Ordinary"' in quoted_text
    quoted = parse_finra_short_interest(quoted_text)
    pd.testing.assert_frame_equal(bare, quoted)

    assert list(bare.columns) == ["settlement_date", "symbol", "issue_name", "market", "short_interest", "previous_short_interest",
                                  "average_daily_volume", "days_to_cover", "split_flag", "revision_flag", "change_percent"]
    assert (bare["settlement_date"] == pd.Timestamp("2026-08-31")).all()
    assert bare["symbol"].tolist() == ["AAA", "BBBB", "CCCPRD", "DDDDF", "EEE", "FFF"]
    assert bare["short_interest"].tolist() == [4600000.0, 16000000.0, 400.0, 500.0, 14000000.0, 13000000.0]
    assert bare["previous_short_interest"].iloc[0] == 5000000.0 and bare["average_daily_volume"].iloc[0] == 2300000.0
    assert bare["issue_name"].tolist()[3:5] == ["DELTA A/S Copenhagen Ordinary", "Epsilon, Inc"]    # slash unescaped, comma kept
    assert bare["market"].tolist() == ["NYSE", "NYSE", "NYSE", "OTC", "NYSE", "ARCA"]
    # FINRA writes 999.99 when its average volume is zero: unknown, not a thousand days
    assert bare["days_to_cover"].tolist()[:3] == [2.00, 3.20, 1.00] and np.isnan(bare["days_to_cover"].iloc[3])
    assert bare["revision_flag"].tolist() == [False, False, False, False, True, False]
    assert bare["split_flag"].tolist() == [False, False, False, False, False, True]
    assert bare["change_percent"].iloc[4] == -73.08


def test_short_interest_names_with_a_delimiter_or_a_quote_do_not_shift_the_columns():
    rows = [("AAA", 'Alpha | Beta "Trust"', "A", "NYSE", 10, 8, "", 5, "2.00", "", "25.00", 2)]
    bare = parse_finra_short_interest(interest_text("2026-08-31", rows))
    assert bare["issue_name"].tolist() == ['Alpha | Beta "Trust"'] and bare["short_interest"].tolist() == [10.0]
    quoted = '"symbolCode"|"issueName"|"currentShortPositionQuantity"|"settlementDate"\n"AAA"|"Alpha | Beta \\"Trust\\""|"10"|"2026-11-30"\n'
    table = parse_finra_short_interest(quoted)
    assert table["issue_name"].tolist() == ['Alpha | Beta "Trust"'] and table["short_interest"].tolist() == [10.0]
    assert np.isnan(table["days_to_cover"].iloc[0]) and not table["split_flag"].iloc[0]          # absent columns are unknown


def test_short_interest_file_that_is_not_one_is_refused():
    with pytest.raises(DataSourceError, match="unexpected header"):
        parse_finra_short_interest(DAILY_2026)
    with pytest.raises(DataSourceError, match="XML or HTML page"):
        parse_finra_short_interest("<html><body>Just a moment...</body></html>")
    with pytest.raises(DataSourceError, match="no settlement date or no symbol"):
        parse_finra_short_interest("symbolCode|currentShortPositionQuantity|settlementDate\nAAA|5|not-a-date\n")
    with pytest.raises(DataSourceError, match="has not 3 fields"):
        parse_finra_short_interest("symbolCode|currentShortPositionQuantity|settlementDate\nAAA|5\n")


# ------------------------------------------------------------------------------------------------ symbols
def test_share_classes_preferred_shares_and_warrants_are_translated_to_both_finra_spellings():
    for spelling in ("BRK-B", "BRK.B", "BRK/B", "BRK B", "brk-b"):
        assert ticker_to_finra_symbol(spelling, "daily") == "BRK/B"
        assert ticker_to_finra_symbol(spelling, "short_interest") == "BRKB"
    assert ticker_to_finra_symbol("AAPL") == "AAPL" and ticker_to_finra_symbol(" aapl ", "short_interest") == "AAPL"
    # preferred shares: Yahoo's BFH-PA, the exchange's BFH PRA and FINRA's own BFHpA are one security
    for spelling in ("BFH-PA", "BFH PRA", "BFHpA"):
        assert ticker_to_finra_symbol(spelling, "daily") == "BFHpA"
        assert ticker_to_finra_symbol(spelling, "short_interest") == "BFHPRA"
    assert ticker_to_finra_symbol("ABC-PR", "daily") == "ABCpR"                      # series R, not "no series"
    assert ticker_to_finra_symbol("DCOMp", "short_interest") == "DCOMPR"
    assert ticker_to_finra_symbol("AMPX-WT", "daily") == "AMPX/WS" and ticker_to_finra_symbol("AMPX/WS", "short_interest") == "AMPXWS"
    # FINRA's own symbols pass through unchanged
    assert ticker_to_finra_symbol("BRKB", "short_interest") == "BRKB" and ticker_to_finra_symbol("BFHpA", "daily") == "BFHpA"

    assert finra_symbol_to_ticker("BRK/B") == "BRK-B" and finra_symbol_to_ticker("BF/B") == "BF-B"
    assert finra_symbol_to_ticker("BFHpA") == "BFH-PA" and finra_symbol_to_ticker("DCOMp") == "DCOM-P"
    assert finra_symbol_to_ticker("AMPX/WS") == "AMPX-WS" and finra_symbol_to_ticker("KACQ/U") == "KACQ-U"
    assert finra_symbol_to_ticker("OTAIr") == "OTAI-RI" and finra_symbol_to_ticker("NVDA") == "NVDA"
    # a round trip through the daily spelling is the identity for every kind of suffix
    for symbol in ("BRK/B", "BFHpA", "DCOMp", "ABCpR", "AMPX/WS", "KACQ/U", "OTAIr", "MKC/V", "NVDA"):
        assert ticker_to_finra_symbol(finra_symbol_to_ticker(symbol), "daily") == symbol

    with pytest.raises(ValueError, match="'daily' or 'short_interest'"):
        ticker_to_finra_symbol("AAPL", "monthly")
    with pytest.raises(ValueError, match="must not be empty"):
        ticker_to_finra_symbol("  ")
    with pytest.raises(TypeError, match="must be a string"):
        ticker_to_finra_symbol(123)
    with pytest.raises(ValueError, match="no root"):
        ticker_to_finra_symbol("-B")


# ------------------------------------------------------------------------------------------------ calendar
#: FINRA, "Short Interest Reporting Dates" (read 22 December 2026): settlement date, publication date.
FINRA_SCHEDULE = [
    ("2026-11-13", "2026-11-24"), ("2026-11-30", "2026-12-09"), ("2026-12-15", "2026-12-24"), ("2026-12-31", "2027-01-12"),
    ("2027-01-15", "2027-01-27"), ("2027-01-29", "2027-02-09"), ("2027-02-12", "2027-02-24"), ("2027-02-26", "2027-03-09"),
    ("2027-03-15", "2027-03-24"), ("2027-03-31", "2027-04-09"), ("2027-04-15", "2027-04-26"), ("2027-04-30", "2027-05-11"),
    ("2027-05-14", "2027-05-25"), ("2027-05-28", "2027-06-09"), ("2027-06-15", "2027-06-25"), ("2027-06-30", "2027-07-12"),
    ("2027-07-15", "2027-07-26"), ("2027-07-30", "2027-08-10"), ("2027-08-13", "2027-08-24"), ("2027-08-31", "2027-09-10"),
    ("2027-09-15", "2027-09-24"), ("2027-09-30", "2027-10-11"), ("2027-10-15", "2027-10-26"), ("2027-10-29", "2027-11-09"),
    ("2027-11-15", "2027-11-24"), ("2027-11-30", "2027-12-09"), ("2027-12-15", "2027-12-27"), ("2027-12-31", "2028-01-11"),
]
#: Settlement date and the day its file was stamped on FINRA's server (Last-Modified, read 23 December 2026).
FILE_STAMPS = [
    ("2023-08-15", "2023-08-28"), ("2024-06-28", "2024-07-15"), ("2025-06-30", "2025-07-14"), ("2025-12-15", "2025-12-29"),
    ("2025-12-31", "2026-01-19"), ("2026-04-15", "2026-04-27"), ("2026-04-30", "2026-05-18"), ("2026-05-15", "2026-06-01"),
    ("2026-05-29", "2026-06-15"), ("2026-06-15", "2026-06-29"), ("2026-06-30", "2026-07-13"), ("2026-07-15", "2026-07-27"),
    ("2026-07-31", "2026-08-17"), ("2026-08-14", "2026-08-31"), ("2026-08-31", "2026-09-14"), ("2026-09-15", "2026-09-28"),
    ("2026-09-30", "2026-10-12"), ("2026-10-15", "2026-11-02"), ("2026-11-30", "2026-12-14"),
]


def test_settlement_dates_and_seventh_business_day_reproduce_finras_schedule_for_2026_and_2027():
    settlement = pd.DatetimeIndex([s for s, _ in FINRA_SCHEDULE])
    published = pd.DatetimeIndex([p for _, p in FINRA_SCHEDULE])
    assert finra_settlement_dates("2026-11-01", "2027-12-31").equals(settlement.rename("settlement_date"))
    assert short_interest_available_date(settlement, FINRA_DISSEMINATION_LAG).equals(published)
    # scalar in, scalar out; the default is one business day after FINRA's date
    assert short_interest_available_date("2026-11-30", 7) == pd.Timestamp("2026-12-09")
    assert DEFAULT_SHORT_INTEREST_LAG == FINRA_DISSEMINATION_LAG + 1 == 8
    assert short_interest_available_date("2026-11-30") == pd.Timestamp("2026-12-10")
    assert short_interest_available_date("2026-12-15") == pd.Timestamp("2026-12-28")          # over Christmas
    # settlement dates the files confirm: before a Good Friday, a 31 December, a 15th on a weekend
    for day in ("2022-04-14", "2024-03-28", "2021-12-31", "2019-02-15"):
        assert pd.Timestamp(day) in finra_settlement_dates(pd.Timestamp(day) - pd.Timedelta(days=5), pd.Timestamp(day) + pd.Timedelta(days=5))
    assert finra_settlement_dates("2026-08-01", "2026-08-31").tolist() == [pd.Timestamp("2026-08-14"), pd.Timestamp("2026-08-31")]
    assert len(finra_settlement_dates("2026-08-20", "2026-08-10")) == 0


def test_a_lag_shorter_than_finras_dissemination_is_refused_and_the_file_stamp_rule_matches_the_observed_stamps():
    with pytest.raises(ValueError, match="earlier than FINRA's dissemination"):
        short_interest_available_date("2026-11-30", 6)
    with pytest.raises(ValueError, match="earlier than FINRA's dissemination"):
        short_interest_available_date("2026-11-30", 0)
    with pytest.raises(TypeError, match="must be an integer"):
        short_interest_available_date("2026-11-30", 7.5)
    with pytest.raises(ValueError, match="missing date"):
        short_interest_available_date([None])
    settlement = pd.DatetimeIndex([s for s, _ in FILE_STAMPS])
    stamped = pd.DatetimeIndex([p for _, p in FILE_STAMPS])
    waited = short_interest_available_date(settlement, FINRA_DISSEMINATION_LAG, wait_for_file=True)
    assert waited.equals(stamped)
    assert (stamped.day_of_week == 0).all()
    plain = short_interest_available_date(settlement, FINRA_DISSEMINATION_LAG)
    assert (waited > plain).all() and ((waited - plain).days <= 7).all()
    # waiting for the file never makes a value available earlier than the lag alone
    late = short_interest_available_date(settlement, 15, wait_for_file=True)
    assert (late >= short_interest_available_date(settlement, 15)).all() and (late >= waited).all()
    # one's own holiday list replaces the rule: one more closed day moves the date by one
    closed = us_exchange_holidays("2026-01-01", "2027-12-31").append(pd.DatetimeIndex(["2026-12-03"]))
    assert short_interest_available_date("2026-11-30", 7, holidays=closed) == pd.Timestamp("2026-12-10")


def test_exchange_holidays_follow_the_exchange_rules():
    days = us_exchange_holidays("2018-01-01", "2027-12-31")
    # Juneteenth from 2022; the days of mourning for Presidents Bush (2018) and Carter (2025) were closures too
    for holiday in ("2018-12-05", "2022-06-20", "2023-04-07", "2024-03-29", "2025-01-09", "2026-07-03", "2026-11-26",
                    "2027-06-18", "2027-12-24"):
        assert pd.Timestamp(holiday) in days
    # New Year's Day on a Saturday is not kept on the Friday; Columbus Day and Veterans Day are trading days;
    # 18 June 2021, the Friday before the first Juneteenth holiday, was an ordinary session
    for open_day in ("2021-12-31", "2027-10-11", "2026-11-11", "2021-06-18", "2019-06-19", "2018-12-04"):
        assert pd.Timestamp(open_day) not in days
    assert short_interest_available_date("2021-06-15", 7) == pd.Timestamp("2021-06-24")
    assert (days.day_of_week < 5).all()
    with pytest.raises(ValueError, match="before start"):
        us_exchange_holidays("2026-01-01", "2025-01-01")


# ------------------------------------------------------------------------------------------------ client
def test_client_downloads_each_file_once_and_skips_weekends_holidays_and_days_outside_the_archive(tmp_path):
    fake = november_world()
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    panel = client.short_volume_panel("2026-11-14", "2026-11-29", symbols=["AAA", "BBB-B"])
    asked = [url.rsplit("/", 1)[1] for url in fake.calls]
    # nine sessions: no request for the two weekends nor for Thanksgiving
    assert asked == [f"CNMSshvol{d:%Y%m%d}.txt" for d in pd.bdate_range("2026-11-16", "2026-11-27") if d != pd.Timestamp("2026-11-26")]
    assert all(url.startswith("https://cdn.finra.org/equity/regsho/daily/") for url in fake.calls)
    assert panel.index.names == ["date", "ticker"] and list(panel.columns) == ["short_volume", "short_exempt_volume", "short_total_volume"]
    assert sorted(set(panel.index.get_level_values(1))) == ["AAA", "BBB-B"]                    # named as asked, ZZZ left out
    assert panel.loc[(pd.Timestamp("2026-11-16"), "AAA")].tolist() == [100.5, 0.0, 250.25]
    assert panel.loc[(pd.Timestamp("2026-11-27"), "BBB-B"), "short_volume"] == 48.0
    assert panel.attrs["missing_days"] == [] and client.n_requests == 9

    # the files are kept, compressed, and nothing is asked twice
    stored = sorted(p.name for p in (tmp_path / "finra" / "regsho").iterdir())
    assert stored[0] == "CNMSshvol20261116.txt.gz" and len(stored) == 9
    assert gzip.decompress((tmp_path / "finra" / "regsho" / stored[0]).read_bytes()).decode().startswith("Date|Symbol|")
    again = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23").short_volume_panel("2026-11-14", "2026-11-29", symbols=["AAA", "BBB-B"])
    pd.testing.assert_frame_equal(panel, again)
    assert len(fake.calls) == 9

    # every symbol, in the library's spelling
    everything = client.short_volume_panel("2026-11-16", "2026-11-16")
    assert everything.index.get_level_values(1).tolist() == ["AAA", "BBB-B", "ZZZ"]
    one_day = client.short_volume("2026-11-16")
    assert one_day["symbol"].tolist() == ["AAA", "BBB/B", "ZZZ"] and one_day["ticker"].tolist() == ["AAA", "BBB-B", "ZZZ"]
    # no request for a Saturday, a holiday, a day before the archive or a day after today
    before = len(fake.calls)
    for day in ("2026-11-21", "2026-11-26", "2018-07-31", "2027-01-04"):
        assert len(client.short_volume(day)) == 0
    assert len(client.short_volume_panel("2017-01-01", "2018-07-31")) == 0 and len(fake.calls) == before


def test_client_reads_files_placed_by_hand_in_the_cache_without_any_request(tmp_path):
    folder = tmp_path / "finra"
    (folder / "regsho").mkdir(parents=True)
    (folder / "short_interest").mkdir(parents=True)
    (folder / "regsho" / "CNMSshvol20261125.txt").write_text(DAILY_2026, newline="")
    (folder / "regsho" / "CNMSshvol20180801.txt.gz").write_bytes(gzip.compress(DAILY_2018.encode()))
    (folder / "short_interest" / "shrt20261130.csv").write_text(interest_text("2026-11-30", quoted=True))
    fake = FakeFinra()
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    assert client.short_volume("2026-11-25")["short_volume"].tolist() == [500000.123456, 750000.5, 4.0, 150.0]
    assert client.short_volume("2018-08-01")["ticker"].tolist() == ["AAA", "BBB-B", "CCC-PD"]
    report = client.short_interest("2026-11-30")
    assert report["symbol"].tolist()[:2] == ["AAA", "BBBB"] and report["short_interest"].iloc[1] == 16000000.0
    assert fake.calls == [] and client.n_requests == 0
    assert client.cache_path("short_volume", "2026-11-25") == folder / "regsho" / "CNMSshvol20261125.txt.gz"
    assert FinraClient(cache_dir=False, fetch=fake).cache_path("short_volume", "2026-11-25") is None


def test_a_recent_file_is_fetched_again_and_an_old_one_never(tmp_path):
    fake = november_world()
    # 25 November seen from the 26th: FINRA may still post an updated file, so the stored copy expires
    fresh = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-26", recent_max_age_hours=0.0)
    fresh.short_volume("2026-11-25")
    fresh.short_volume("2026-11-25")
    assert len(fake.calls) == 2
    patient = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-26", recent_max_age_hours=6.0)
    patient.short_volume("2026-11-25")
    assert len(fake.calls) == 2
    # the same file seen three days later is final, whatever the age allowed
    final = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-28", recent_max_age_hours=0.0)
    final.short_volume("2026-11-25")
    assert len(fake.calls) == 2
    # a short interest file is final 45 days after its settlement date
    young = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-01", recent_max_age_hours=0.0)
    young.short_interest("2026-10-30")
    young.short_interest("2026-10-30")
    old = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-14", recent_max_age_hours=0.0)
    old.short_interest("2026-10-30")
    assert sum("shrt20261030" in url for url in fake.calls) == 2
    with pytest.raises(ValueError, match="min_interval"):
        FinraClient(cache_dir=False, min_interval=-1.0)
    with pytest.raises(ValueError, match="recent_max_age_hours"):
        FinraClient(cache_dir=False, recent_max_age_hours=-1.0)
    with pytest.raises(TypeError, match="fetch must be a callable"):
        FinraClient(cache_dir=False, fetch="https://example.org")
    with pytest.raises(ValueError, match="Not a date"):
        fresh.short_volume(None)


def test_a_missing_day_is_skipped_with_a_warning_and_a_damaged_download_is_never_stored(tmp_path):
    fake = november_world()
    del fake.files[FinraClient.file_url("short_volume", "2026-11-18")]
    cut = daily_text("2026-11-19", {"AAA": (1.0, 2.0), "BBB/B": (1.0, 2.0)}).replace("\r\n2\r\n", "\r\n3\r\n")
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    with pytest.warns(RuntimeWarning, match="no short volume file for 1 business day"):
        panel = client.short_volume_panel("2026-11-16", "2026-11-18", symbols=["AAA"])
    assert panel.index.get_level_values(0).unique().tolist() == [pd.Timestamp("2026-11-16"), pd.Timestamp("2026-11-17")]
    assert panel.attrs["missing_days"] == [pd.Timestamp("2026-11-18")]
    assert client.missing_ == [("short_volume", pd.Timestamp("2026-11-18"))]

    fake.add("short_volume", "2026-11-19", cut)
    with pytest.raises(DataSourceError, match="announces 3 records and has 2"):
        client.short_volume("2026-11-19")
    assert not (tmp_path / "finra" / "regsho" / "CNMSshvol20261119.txt.gz").exists()
    # a file whose rows carry another date is refused too
    fake.add("short_volume", "2026-11-20", daily_text("2026-11-19", {"AAA": (1.0, 2.0)}))
    with pytest.raises(DataSourceError, match="holds rows dated"):
        client.short_volume("2026-11-20")
    # a damaged file in the cache is thrown away and downloaded again
    path = tmp_path / "finra" / "regsho" / "CNMSshvol20261117.txt.gz"
    path.write_bytes(gzip.compress(b"Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n20261117|AAA|1|0|2|Q\r\n"))
    calls = len(fake.calls)
    assert client.short_volume("2026-11-17")["short_volume"].tolist() == [101.5, 41.0, 1.0] and len(fake.calls) == calls + 1
    path.write_bytes(b"not gzip at all")
    assert client.short_volume("2026-11-17")["short_volume"].tolist() == [101.5, 41.0, 1.0] and len(fake.calls) == calls + 2


def test_through_the_http_layer_a_403_is_a_missing_file_and_nothing_but_403_is_reported_as_a_blocked_host():
    files = november_world().files
    seen: List[str] = []

    def transport(url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        seen.append(headers.get("User-Agent", ""))
        if url not in files:
            raise urllib.error.HTTPError(url, 403, "Forbidden", hdrs=None, fp=None)      # FINRA: AccessDenied, not 404
        return files[url].encode()

    http = HttpClient(user_agent="factorlab-tests", cache_dir=False, backoff=0.0, transport=transport)
    client = FinraClient(cache_dir=False, http=http, today="2026-12-23")
    with pytest.warns(RuntimeWarning, match="2026-11-30"):
        panel = client.short_volume_panel("2026-11-25", "2026-11-30", symbols=["AAA"])
    assert panel.index.get_level_values(0).unique().tolist() == [pd.Timestamp("2026-11-25"), pd.Timestamp("2026-11-27")]
    assert seen and set(seen) == {"factorlab-tests"}
    with pytest.raises(DataSourceError, match="check the network"):
        client.short_volume_panel("2026-12-01", "2026-12-11", symbols=["AAA"])
    # any other failure is not mistaken for a missing file
    def broken(url: str) -> bytes:
        raise DataSourceError("the line is down")
    with pytest.raises(DataSourceError, match="line is down"):
        FinraClient(cache_dir=False, fetch=broken, today="2026-12-23").short_volume("2026-11-25")
    def not_found(url: str) -> bytes:
        raise DataNotFoundError("nothing here")
    assert len(FinraClient(cache_dir=False, fetch=not_found, today="2026-12-23").short_volume("2026-11-25")) == 0


def test_short_interest_panel_asks_only_for_published_settlement_dates_and_maps_share_classes(tmp_path):
    fake = november_world()
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-23")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        panel = client.short_interest_panel("2026-10-01", "2026-11-23", symbols=["AAA", "BBB-B", "CCC-PD", "NONE"])
    # 13 November is published on the 24th: seen from the 23rd it is not asked for
    assert [url.rsplit("/", 1)[1] for url in fake.calls] == ["shrt20261015.csv", "shrt20261030.csv"]
    assert panel.index.names == ["settlement_date", "ticker"]
    assert panel.loc[pd.Timestamp("2026-10-30")].index.tolist() == ["AAA", "BBB-B", "CCC-PD"]
    assert panel.loc[(pd.Timestamp("2026-10-15"), "BBB-B"), "short_interest"] == 16000000.0
    assert panel.loc[(pd.Timestamp("2026-10-30"), "BBB-B"), "short_interest"] == 2 * 16000000.0
    assert panel.loc[(pd.Timestamp("2026-10-30"), "CCC-PD"), "days_to_cover"] == 1.0
    assert list(panel.columns) == ["short_interest", "previous_short_interest", "average_daily_volume", "days_to_cover",
                                   "split_flag", "revision_flag", "market"]
    assert len(client.short_interest("2026-11-13")) == 0 and len(fake.calls) == 2           # not published yet: no request

    later = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-24")
    full = later.short_interest_panel("2026-10-01", "2026-11-24")
    assert full.index.get_level_values(0).unique().tolist() == [pd.Timestamp(d) for d in ("2026-10-15", "2026-10-30", "2026-11-13")]
    assert "BBBB" in full.index.get_level_values(1) and "BBB-B" not in full.index.get_level_values(1)   # FINRA's own code
    assert len(fake.calls) == 3
    with pytest.warns(RuntimeWarning, match="no short interest file for 1 settlement date"):
        later.short_interest_panel("2026-09-20", "2026-10-20", symbols=["AAA"])
    with pytest.raises(ValueError, match="same FINRA symbol"):
        later.short_interest_panel("2026-10-01", "2026-11-24", symbols=["BBB-B", "BBB.B"])
    with pytest.raises(ValueError, match="is before start"):
        later.short_interest_panel("2026-11-24", "2026-10-01")
    with pytest.raises(ValueError, match="symbols is empty"):
        later.short_volume_panel("2026-11-16", "2026-11-17", symbols=[])


def _age(tmp_path, hours: float) -> None:
    """Make every stored file look `hours` old."""
    then = time.time() - 3600.0 * hours
    for path in (tmp_path / "finra").rglob("*.gz"):
        os.utime(path, (then, then))


def test_a_refused_refresh_uses_the_stored_copy_and_says_so_once(tmp_path):
    """A warm cache and a blocked host: files that are not final yet stay available."""
    fake = november_world()
    first = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-26")
    volume = first.short_volume("2026-11-25")
    report = first.short_interest("2026-11-13")
    assert len(volume) == 3 and len(report) == 6
    _age(tmp_path, 12.0)                                        # older than the 6 hours a young file is reused
    blocked = FakeFinra()                                       # answers nothing, as a refused host does
    client = FinraClient(cache_dir=tmp_path, fetch=blocked, today="2026-11-26")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        again = client.short_volume("2026-11-25")
        report_again = client.short_interest("2026-11-13")
        client.short_volume("2026-11-25")
    pd.testing.assert_frame_equal(again, volume)
    pd.testing.assert_frame_equal(report_again, report)
    assert [str(w.message) for w in caught if "did not answer the refresh" in str(w.message)].__len__() == 1
    assert client.stale_ == [("short_volume", pd.Timestamp("2026-11-25")), ("short_interest", pd.Timestamp("2026-11-13"))]
    assert client.missing_ == [] and len(blocked.calls) == 2    # the third read did not ask again
    # a refresh that fails outright is treated the same way; without a stored copy the error is raised
    def broken(url):
        raise DataSourceError("connection reset")

    failing = FinraClient(cache_dir=tmp_path, fetch=broken, today="2026-11-26")
    with pytest.warns(RuntimeWarning, match="did not answer the refresh"):
        pd.testing.assert_frame_equal(failing.short_volume("2026-11-25"), volume)
    with pytest.raises(DataSourceError, match="connection reset"):
        failing.short_volume("2026-11-24")
    # the panel keeps its newest rows
    days = pd.bdate_range("2026-11-16", "2026-11-25")
    warm = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-11-26")
    before = warm.short_volume_panel(days[0], days[-1], symbols=["AAA"])
    _age(tmp_path, 12.0)
    with pytest.warns(RuntimeWarning, match="did not answer the refresh"):
        after = FinraClient(cache_dir=tmp_path, fetch=FakeFinra(), today="2026-11-26").short_volume_panel(days[0], days[-1], symbols=["AAA"])
    pd.testing.assert_frame_equal(after, before)


def test_a_date_without_a_file_is_asked_once_and_a_file_placed_by_hand_is_never_deleted(tmp_path):
    fake = november_world()
    del fake.files[FinraClient.file_url("short_volume", "2026-11-18")]
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    for _ in range(3):
        assert client.short_volume("2026-11-18").empty
    with pytest.warns(RuntimeWarning, match="no short volume file"):
        client.short_volume_panel("2026-11-16", "2026-11-18")
    url = FinraClient.file_url("short_volume", "2026-11-18")
    assert fake.calls.count(url) == 1 and client.missing_ == [("short_volume", pd.Timestamp("2026-11-18"))]
    # once the file is posted, a client that allows no waiting finds it
    fake.add("short_volume", "2026-11-18", daily_text("2026-11-18", {"AAA": (5.0, 9.0)}))
    assert client.short_volume("2026-11-18").empty                      # this client asked less than 6 hours ago
    eager = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23", recent_max_age_hours=0.0)
    assert eager.short_volume("2026-11-18")["short_volume"].tolist() == [5.0]
    # an answer that is an error page, not a file, is a missing file
    fake.add("short_volume", "2026-11-19", '<?xml version="1.0"?><Error><Code>AccessDenied</Code></Error>')
    assert client.short_volume("2026-11-19").empty and ("short_volume", pd.Timestamp("2026-11-19")) in client.missing_
    assert not (tmp_path / "finra" / "regsho" / "CNMSshvol20261119.txt.gz").exists()
    # a plain file placed by hand that is not that day's complete file: an error that names it, and the file stays
    mine = tmp_path / "finra" / "regsho" / "CNMSshvol20261120.txt"
    mine.write_text("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n20261120|AAA|1|0|2|Q\r\n", newline="")
    calls = len(fake.calls)
    with pytest.raises(DataSourceError, match="placed by hand"):
        client.short_volume("2026-11-20")
    assert mine.exists() and len(fake.calls) == calls


def test_a_cached_file_with_a_damaged_body_is_downloaded_again(tmp_path):
    fake = FakeFinra()
    rows = {f"S{i:03d}": (1000.0 + 7.0 * i, 5000.0 + 11.0 * i) for i in range(400)}
    fake.add("short_volume", "2026-11-16", daily_text("2026-11-16", rows))
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    assert len(client.short_volume("2026-11-16")) == 400
    path = tmp_path / "finra" / "regsho" / "CNMSshvol20261116.txt.gz"
    raw = bytearray(path.read_bytes())
    middle = len(raw) // 2
    for i in range(middle, middle + 40):
        raw[i] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises((zlib.error, OSError, EOFError)):
        gzip.decompress(bytes(raw))
    assert len(client.short_volume("2026-11-16")) == 400 and len(fake.calls) == 2
    assert len(client.short_volume("2026-11-16")) == 400 and len(fake.calls) == 2      # the new copy is good


def test_a_short_interest_download_that_was_cut_is_not_stored(tmp_path):
    """The file has no record count: a missing last line break, or far fewer rows than the reports around it."""
    fake = november_world()
    full = fake.files[FinraClient.file_url("short_interest", "2026-11-13")]
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    stored = tmp_path / "finra" / "short_interest" / "shrt20261113.csv.gz"
    fake.add("short_interest", "2026-11-13", full.rstrip("\n"))                         # cut after the last field
    with pytest.raises(DataSourceError, match="middle of a line"):
        client.short_interest("2026-11-13")
    assert not stored.exists()
    assert len(client.short_interest("2026-10-15")) == 6 and len(client.short_interest("2026-10-30")) == 6
    fake.add("short_interest", "2026-11-13", "\n".join(full.split("\n")[:3]) + "\n")     # cut after the second row
    with pytest.raises(DataSourceError, match="looks cut"):
        client.short_interest("2026-11-13")
    assert not stored.exists()
    fake.add("short_interest", "2026-11-13", full)
    assert len(client.short_interest("2026-11-13")) == 6 and stored.exists()
    # rows that carry another settlement date are refused as well
    fake.add("short_interest", "2026-11-30", interest_text("2026-11-13", quoted=True))
    with pytest.raises(DataSourceError, match="holds rows dated"):
        client.short_interest("2026-11-30")
    assert not (tmp_path / "finra" / "short_interest" / "shrt20261130.csv.gz").exists()


# ------------------------------------------------------------------------------------------------ point-in-time panel
def _reports(values: Mapping[str, Mapping[str, float]], cover: float = 2.5) -> pd.DataFrame:
    """A short interest table: settlement date -> ticker -> shares."""
    rows = [(pd.Timestamp(day), ticker, shares, cover) for day, by_ticker in values.items() for ticker, shares in by_ticker.items()]
    frame = pd.DataFrame(rows, columns=["settlement_date", "ticker", "short_interest", "days_to_cover"])
    return frame.set_index(["settlement_date", "ticker"])


def _volumes(days: pd.DatetimeIndex, tickers: Sequence[str], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([days, tickers], names=["date", "ticker"])
    total = rng.uniform(1e5, 2e5, len(index))
    return pd.DataFrame({"short_volume": total * rng.uniform(0.3, 0.7, len(index)), "short_total_volume": total}, index=index)


def test_short_interest_appears_on_the_eighth_business_day_and_never_before_finras_dissemination():
    days = pd.bdate_range("2026-11-02", "2026-12-18").difference(us_exchange_holidays("2026-11-01", "2026-12-31"))
    reports = _reports({"2026-10-15": {"AAA": 100.0}, "2026-10-30": {"AAA": 200.0}, "2026-11-13": {"AAA": 300.0}, "2026-11-30": {"AAA": 400.0}})
    volumes = _volumes(days, ["AAA"])
    panel = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports)
    assert list(panel.columns) == list(FINRA_SHORT_PANEL_COLUMNS) and panel.index.names == ["date", "ticker"]
    interest = panel["short_interest"].xs("AAA", level=1)
    settlement = panel["short_interest_settlement"].xs("AAA", level=1)
    assert str(panel["short_interest_settlement"].dtype) == "datetime64[ns]"
    # FINRA publishes 30 October on 10 November, 13 November on the 24th and 30 November on 9 December (after
    # the close); with the default lag each value starts one session later
    first_row = {value: interest[interest == value].index[0] for value in (200.0, 300.0, 400.0)}
    assert first_row == {200.0: pd.Timestamp("2026-11-11"), 300.0: pd.Timestamp("2026-11-25"), 400.0: pd.Timestamp("2026-12-10")}
    assert interest[: pd.Timestamp("2026-11-10")].eq(100.0).all() and settlement[pd.Timestamp("2026-11-10")] == pd.Timestamp("2026-10-15")
    assert settlement[pd.Timestamp("2026-11-11")] == pd.Timestamp("2026-10-30")
    assert (panel["short_days_to_cover"] == 2.5).all()

    exact = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, lag_business_days=7)["short_interest"].xs("AAA", level=1)
    assert exact[exact == 300.0].index[0] == pd.Timestamp("2026-11-24") and exact[pd.Timestamp("2026-11-23")] == 200.0
    waited = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, wait_for_file=True)["short_interest"].xs("AAA", level=1)
    assert waited[waited == 300.0].index[0] == pd.Timestamp("2026-11-30") and waited[waited == 400.0].index[0] == pd.Timestamp("2026-12-14")
    # whatever the settings, a value is never on a row before FINRA's dissemination date of its settlement date
    for frame in (panel, finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, lag_business_days=7, wait_for_file=True)):
        shown = frame.reset_index()
        published = short_interest_available_date(pd.DatetimeIndex(shown["short_interest_settlement"]), FINRA_DISSEMINATION_LAG)
        assert (shown["date"].to_numpy() >= published.to_numpy()).all()
    with pytest.raises(ValueError, match="earlier than FINRA's dissemination"):
        finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, lag_business_days=5)


def test_nothing_is_known_before_the_first_report_and_a_stale_value_is_dropped():
    days = pd.bdate_range("2026-10-26", "2027-01-29").difference(us_exchange_holidays("2026-10-01", "2027-01-31"))
    # BBB is missing from the report of 13 November and gone after 30 November
    reports = _reports({"2026-10-30": {"AAA": 200.0, "BBB": 20.0}, "2026-11-13": {"AAA": 300.0},
                        "2026-11-30": {"AAA": 400.0, "BBB": 40.0}, "2026-12-15": {"AAA": 500.0}, "2026-12-31": {"AAA": 600.0}})
    panel = finra_short_panel((days, ["AAA", "BBB", "CCC"]), short_volume=_volumes(days, ["AAA"]), short_interest=reports)
    a, b = panel["short_interest"].xs("AAA", level=1), panel["short_interest"].xs("BBB", level=1)
    assert a[: pd.Timestamp("2026-11-10")].isna().all() and a[pd.Timestamp("2026-11-11")] == 200.0     # nothing is filled backwards
    assert panel["short_interest_settlement"].xs("AAA", level=1)[: pd.Timestamp("2026-11-10")].isna().all()
    # one missed report is bridged with the value before it ...
    assert b[pd.Timestamp("2026-11-25")] == 20.0 and b[pd.Timestamp("2026-12-09")] == 20.0 and b[pd.Timestamp("2026-12-10")] == 40.0
    # ... but 45 days after its settlement date a value is no longer shown
    assert b[pd.Timestamp("2027-01-14")] == 40.0 and np.isnan(b[pd.Timestamp("2027-01-15")])
    assert panel["short_interest_settlement"].xs("BBB", level=1)[pd.Timestamp("2027-01-15"):].isna().all()
    short_lived = finra_short_panel((days, ["BBB"]), short_volume=_volumes(days, ["AAA"]), short_interest=reports, max_stale_days=20)
    assert short_lived["short_interest"].notna().sum() < b.notna().sum()
    # a ticker FINRA never lists, and volumes of a ticker without a file row, are unknown: NaN, not zero
    assert panel.xs("CCC", level=1)[["short_interest", "short_days_to_cover", "short_volume", "short_total_volume"]].isna().all().all()
    assert panel["short_volume"].xs("BBB", level=1).isna().all() and panel["short_volume"].xs("AAA", level=1).notna().all()


def test_daily_volume_is_on_its_own_session_or_delayed_by_the_lag_asked_for():
    days = pd.bdate_range("2026-11-16", "2026-11-27").difference([pd.Timestamp("2026-11-26")])
    volumes = _volumes(days, ["AAA", "BRK-B"])
    reports = _reports({"2026-10-30": {"AAA": 1.0}})
    index = pd.MultiIndex.from_product([days, ["BRK-B", "AAA"]], names=["date", "ticker"])[::-1]      # any row order
    same_day = finra_short_panel(index, short_volume=volumes, short_interest=reports)
    assert same_day.index.equals(index)
    for column in ("short_volume", "short_total_volume"):
        assert np.array_equal(same_day[column].to_numpy(), volumes[column].reindex(index).to_numpy())
    next_day = finra_short_panel(index, short_volume=volumes, short_interest=reports, short_volume_lag=1)
    wide, lagged = volumes["short_volume"].unstack(), next_day["short_volume"].unstack()
    assert lagged.iloc[0].isna().all()
    assert np.array_equal(lagged.iloc[1:].to_numpy(), wide.iloc[:-1][lagged.columns].to_numpy())      # over Thanksgiving too
    # a table spelled as FINRA does is matched to the library's tickers
    finra_style = volumes.rename(index={"BRK-B": "BRK/B"}, level=1)
    pd.testing.assert_frame_equal(finra_short_panel(index, short_volume=finra_style, short_interest=reports), same_day)
    codes = _reports({"2026-10-30": {"BRKB": 7.0}})
    assert finra_short_panel(index, short_volume=volumes, short_interest=codes)["short_interest"].xs("BRK-B", level=1).iloc[-1] == 7.0


def test_changing_every_file_after_a_cut_date_leaves_the_panel_up_to_the_cut_unchanged():
    days = pd.bdate_range("2026-10-26", "2027-01-29").difference(us_exchange_holidays("2026-10-01", "2027-01-31"))
    tickers = ["AAA", "BBB", "CCC"]
    rng = np.random.default_rng(5)
    settlements = finra_settlement_dates("2026-09-15", "2027-01-15")
    reports = _reports({str(day.date()): {t: float(rng.integers(1_000, 9_000)) for t in tickers} for day in settlements})
    volumes = _volumes(days, tickers, seed=1)
    for kwargs in ({}, {"lag_business_days": 7}, {"wait_for_file": True}, {"short_volume_lag": 1}):
        base = finra_short_panel((days, tickers), short_volume=volumes, short_interest=reports, **kwargs)
        for cut in (pd.Timestamp("2026-11-24"), pd.Timestamp("2026-12-09"), pd.Timestamp("2026-12-31")):
            # everything that did not exist at the close of the cut date is replaced: the daily files of later
            # days, and every report FINRA had not yet disseminated
            later_volumes = volumes.copy()
            after = later_volumes.index.get_level_values(0) > cut
            later_volumes.loc[after] = later_volumes.loc[after].to_numpy() * 3.0 + 7.0
            later_reports = reports.copy()
            published = short_interest_available_date(pd.DatetimeIndex(later_reports.index.get_level_values(0)), FINRA_DISSEMINATION_LAG)
            unknown = published > cut
            assert unknown.any() and (~unknown).any()
            later_reports.loc[unknown, "short_interest"] = later_reports.loc[unknown, "short_interest"].to_numpy() * 5.0 + 11.0
            later_reports.loc[unknown, "days_to_cover"] = 9.0
            changed = finra_short_panel((days, tickers), short_volume=later_volumes, short_interest=later_reports, **kwargs)
            past = base.index.get_level_values(0) <= cut
            pd.testing.assert_frame_equal(base[past], changed[past])
            assert not base[~past].equals(changed[~past])


def test_the_whole_chain_from_files_to_panel_runs_offline_and_bad_arguments_are_named(tmp_path):
    fake = november_world()
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    days = pd.bdate_range("2026-11-16", "2026-11-27").difference([pd.Timestamp("2026-11-26")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                    # the fake archive lacks the reports of September
        panel = client.short_panel((days, ["AAA", "BBB-B"]))
    b = panel.xs("BBB-B", level=1)
    assert b["short_volume"].tolist() == [40.0 + i for i in range(9)] and (b["short_total_volume"] == 90.0).all()
    # 30 October (twice the base position) is known from 11 November, 13 November (three times) from the 25th
    assert b.loc[pd.Timestamp("2026-11-24"), "short_interest"] == 2 * 16000000.0
    assert b.loc[pd.Timestamp("2026-11-25"), "short_interest"] == 3 * 16000000.0
    assert b.loc[pd.Timestamp("2026-11-25"), "short_interest_settlement"] == pd.Timestamp("2026-11-13")
    assert b.loc[pd.Timestamp("2026-11-25"), "short_days_to_cover"] == 3.20
    assert panel.attrs["finra"]["lag_business_days"] == 8

    volumes, reports = _volumes(days, ["AAA"]), _reports({"2026-10-30": {"AAA": 1.0}})
    with pytest.raises(TypeError, match="MultiIndex"):
        finra_short_panel(["2026-11-16"], short_volume=volumes, short_interest=reports)
    with pytest.raises(ValueError, match="no rows"):
        finra_short_panel((days[:0], ["AAA"]), short_volume=volumes, short_interest=reports)
    with pytest.raises(ValueError, match="duplicate"):
        finra_short_panel(pd.MultiIndex.from_arrays([[days[0], days[0]], ["AAA", "AAA"]]), short_volume=volumes, short_interest=reports)
    with pytest.raises(ValueError, match="short_volume_lag must be >= 0"):
        finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, short_volume_lag=-1)
    with pytest.raises(ValueError, match="max_stale_days must be >= 1"):
        finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, max_stale_days=0)
    with pytest.raises(TypeError, match="max_stale_days must be an integer"):
        finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, max_stale_days=10.5)
    with pytest.raises(ValueError, match="lacks column"):
        finra_short_panel((days, ["AAA"]), short_volume=volumes[["short_volume"]], short_interest=reports)
    with pytest.raises(TypeError, match="indexed by \\(date, ticker\\)"):
        finra_short_panel((days, ["AAA"]), short_volume=volumes.reset_index(), short_interest=reports)
    # the inputs are not changed
    before = (volumes.copy(), reports.copy())
    finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports)
    pd.testing.assert_frame_equal(volumes, before[0])
    pd.testing.assert_frame_equal(reports, before[1])


def test_the_panel_comes_back_on_the_index_it_was_given(tmp_path):
    """Dates with a time zone or a time of day: `panel.join(result)` must find every row."""
    days = pd.bdate_range("2026-11-02", "2026-12-18").difference(us_exchange_holidays("2026-11-01", "2026-12-31"))
    reports = _reports({"2026-10-15": {"AAA": 100.0}, "2026-10-30": {"AAA": 200.0}, "2026-11-13": {"AAA": 300.0}})
    volumes = _volumes(days, ["AAA"])
    plain = finra_short_panel(pd.MultiIndex.from_product([days, ["AAA"]], names=["date", "ticker"]), short_volume=volumes, short_interest=reports)
    assert plain["short_volume"].notna().all() and plain["short_interest"].notna().sum() > 20
    for stamped in (days.tz_localize("America/New_York"), days + pd.Timedelta(hours=16)):
        index = pd.MultiIndex.from_product([stamped, ["AAA"]], names=["date", "ticker"])
        prices = pd.DataFrame({"close": np.arange(len(index), dtype=float)}, index=index)
        short = finra_short_panel(prices, short_volume=volumes, short_interest=reports)
        assert short.index.equals(index)
        joined = prices.join(short)
        np.testing.assert_array_equal(joined["short_volume"].to_numpy(), plain["short_volume"].to_numpy())
        np.testing.assert_array_equal(joined["short_interest"].to_numpy(), plain["short_interest"].to_numpy())
    # tickers that are not text are matched by their text and come back as given
    numbered = pd.MultiIndex.from_product([days, [7]], names=["date", "ticker"])
    as_number = finra_short_panel(numbered, short_volume=_volumes(days, ["7"]), short_interest=_reports({"2026-10-30": {"7": 5.0}}))
    assert as_number.index.equals(numbered) and as_number["short_volume"].notna().all()
    # a tuple of dates and tickers has no index to give back: the panel is on calendar dates
    assert finra_short_panel((days + pd.Timedelta(hours=16), ["AAA"]), short_volume=volumes, short_interest=reports).index.equals(plain.index)


def test_the_first_row_carries_the_report_in_force_and_the_holidays_argument_is_used(tmp_path):
    fake = november_world()
    client = FinraClient(cache_dir=tmp_path, fetch=fake, today="2026-12-23")
    days = pd.bdate_range("2026-11-09", "2026-11-20")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)    # the fake holds daily files from 16 November and three reports
        panel = finra_short_panel((days, ["AAA"]), client=client)
    interest = panel["short_interest"].xs("AAA", level=1)
    # 9 November: the report of 15 October (known since 27 October) is in force, although it settled 25 days before
    assert interest[pd.Timestamp("2026-11-09")] == 4600000.0
    assert panel["short_interest_settlement"].xs("AAA", level=1)[pd.Timestamp("2026-11-09")] == pd.Timestamp("2026-10-15")
    assert interest[pd.Timestamp("2026-11-10")] == 4600000.0 and interest[pd.Timestamp("2026-11-11")] == 9200000.0
    # with 10 and 11 November declared holidays the report of 30 October is known two sessions later
    reports = _reports({"2026-10-15": {"AAA": 100.0}, "2026-10-30": {"AAA": 200.0}})
    volumes = _volumes(days, ["AAA"])
    usual = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports)["short_interest"].xs("AAA", level=1)
    closed = us_exchange_holidays("2026-10-01", "2026-12-31").union(pd.DatetimeIndex(["2026-11-10", "2026-11-11"]))
    shifted = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports, holidays=closed)["short_interest"].xs("AAA", level=1)
    assert usual[pd.Timestamp("2026-11-11")] == 200.0
    assert shifted[pd.Timestamp("2026-11-12")] == 100.0 and shifted[pd.Timestamp("2026-11-13")] == 200.0
