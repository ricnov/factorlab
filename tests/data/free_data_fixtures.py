"""
Offline fixtures for the free data layer.

Every payload below is written in the exact layout the real service returns
(SEC EDGAR JSON and index files, Ken French CSV archives, FRED CSV, the
``yfinance.download`` frame), with small invented numbers. A ``FakeTransport``
serves them to :class:`HttpClient`, so the whole layer is exercised without a
network connection.
"""
from __future__ import annotations

import io
import json
import urllib.error
import zipfile
from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from factorlab.data.sources._http import HttpClient

ACME_CIK = "0000111111"
DEAD_CIK = "0000222222"


class FakeTransport:
    """Stands in for the network: serves canned bodies and records what was asked."""

    def __init__(self, routes: Mapping[str, bytes]):
        self.routes: Dict[str, bytes] = dict(routes)
        self.calls: List[str] = []
        self.headers: List[Mapping[str, str]] = []

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> bytes:
        self.calls.append(url)
        self.headers.append(dict(headers))
        if url not in self.routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
        return self.routes[url]


def make_http(routes: Mapping[str, bytes], cache_dir=False, user_agent: str = "factorlab-tests") -> HttpClient:
    client = HttpClient(user_agent=user_agent, cache_dir=cache_dir, backoff=0.0, transport=FakeTransport(routes))
    return client


# --------------------------------------------------------------------- EDGAR


def _fact(end, val, accn, fy, fp, form, filed, start=None, frame=None):
    item = {"end": end, "val": val, "accn": accn, "fy": fy, "fp": fp, "form": form, "filed": filed}
    if start is not None:
        item = {"start": start, **item}
    if frame is not None:
        item["frame"] = frame
    return item


def acme_companyfacts() -> dict:
    """
    A calendar-year company, written the way ``companyfacts`` reports it.

    Things the real feed does and this fixture reproduces on purpose:
    * each filing repeats prior-period comparatives, tagged with the *filing's*
      ``fy``/``fp`` rather than the period's;
    * 10-Qs give discrete quarters and year-to-date figures for the income
      statement but only year-to-date for cash flows, and never a discrete Q4;
    * the revenue tag changes in 2020 (``SalesRevenueNet`` before);
    * a 10-K/A restates a balance-sheet number a month after the 10-K;
    * the 2020 10-K restates 2019 revenue.
    """
    k19, ka19 = "0000111111-20-000010", "0000111111-20-000015"
    q1, q2, q3 = "0000111111-20-000020", "0000111111-20-000030", "0000111111-20-000040"
    k20, q1_21 = "0000111111-21-000010", "0000111111-21-000020"

    old_revenue = [
        _fact("2018-12-31", 900, k19, 2019, "FY", "10-K", "2020-02-20", start="2018-01-01"),
        _fact("2019-12-31", 1000, k19, 2019, "FY", "10-K", "2020-02-20", start="2019-01-01", frame="CY2019"),
    ]
    new_revenue = [
        _fact("2019-03-31", 240, q1, 2020, "Q1", "10-Q", "2020-05-05", start="2019-01-01"),
        _fact("2020-03-31", 260, q1, 2020, "Q1", "10-Q", "2020-05-05", start="2020-01-01"),
        _fact("2019-06-30", 250, q2, 2020, "Q2", "10-Q", "2020-08-07", start="2019-04-01"),
        _fact("2019-06-30", 490, q2, 2020, "Q2", "10-Q", "2020-08-07", start="2019-01-01"),
        _fact("2020-06-30", 270, q2, 2020, "Q2", "10-Q", "2020-08-07", start="2020-04-01"),
        _fact("2020-06-30", 530, q2, 2020, "Q2", "10-Q", "2020-08-07", start="2020-01-01"),
        _fact("2019-09-30", 255, q3, 2020, "Q3", "10-Q", "2020-11-03", start="2019-07-01"),
        _fact("2019-09-30", 745, q3, 2020, "Q3", "10-Q", "2020-11-03", start="2019-01-01"),
        _fact("2020-09-30", 280, q3, 2020, "Q3", "10-Q", "2020-11-03", start="2020-07-01"),
        _fact("2020-09-30", 810, q3, 2020, "Q3", "10-Q", "2020-11-03", start="2020-01-01"),
        _fact("2019-12-31", 990, k20, 2020, "FY", "10-K", "2021-02-18", start="2019-01-01"),  # restated
        _fact("2020-12-31", 1100, k20, 2020, "FY", "10-K", "2021-02-18", start="2020-01-01", frame="CY2020"),
        _fact("2020-03-31", 260, q1_21, 2021, "Q1", "10-Q", "2021-05-04", start="2020-01-01"),
        _fact("2021-03-31", 300, q1_21, 2021, "Q1", "10-Q", "2021-05-04", start="2021-01-01"),
    ]
    cash_flow = [
        _fact("2019-12-31", 400, k19, 2019, "FY", "10-K", "2020-02-20", start="2019-01-01"),
        _fact("2019-03-31", 80, q1, 2020, "Q1", "10-Q", "2020-05-05", start="2019-01-01"),
        _fact("2020-03-31", 90, q1, 2020, "Q1", "10-Q", "2020-05-05", start="2020-01-01"),
        _fact("2019-06-30", 170, q2, 2020, "Q2", "10-Q", "2020-08-07", start="2019-01-01"),
        _fact("2020-06-30", 200, q2, 2020, "Q2", "10-Q", "2020-08-07", start="2020-01-01"),
    ]
    assets = [
        _fact("2018-12-31", 4500, k19, 2019, "FY", "10-K", "2020-02-20"),
        _fact("2019-12-31", 5000, k19, 2019, "FY", "10-K", "2020-02-20"),
        _fact("2019-12-31", 4950, ka19, 2019, "FY", "10-K/A", "2020-03-16"),  # restatement
        _fact("2019-12-31", 4950, q1, 2020, "Q1", "10-Q", "2020-05-05"),
        _fact("2020-03-31", 5100, q1, 2020, "Q1", "10-Q", "2020-05-05"),
        _fact("2020-06-30", 5200, q2, 2020, "Q2", "10-Q", "2020-08-07"),
        _fact("2020-09-30", 5300, q3, 2020, "Q3", "10-Q", "2020-11-03"),
        _fact("2020-12-31", 5400, k20, 2020, "FY", "10-K", "2021-02-18"),
        _fact("2021-03-31", 5500, q1_21, 2021, "Q1", "10-Q", "2021-05-04"),
    ]
    equity = [
        _fact("2019-12-31", 2000, k19, 2019, "FY", "10-K", "2020-02-20"),
        _fact("2020-03-31", 2050, q1, 2020, "Q1", "10-Q", "2020-05-05"),
        _fact("2020-12-31", 2200, k20, 2020, "FY", "10-K", "2021-02-18"),
    ]
    shares = [  # cover-page counts, dated a few days before each filing
        _fact("2020-02-14", 1_000_000, k19, 2019, "FY", "10-K", "2020-02-20"),
        _fact("2020-04-30", 1_010_000, q1, 2020, "Q1", "10-Q", "2020-05-05"),
        _fact("2020-07-31", 4_040_000, q2, 2020, "Q2", "10-Q", "2020-08-07"),  # after a 4-for-1 split
    ]
    eur_noise = [_fact("2019-12-31", 123, k19, 2019, "FY", "10-K", "2020-02-20")]
    return {
        "cik": 111111,
        "entityName": "ACME CORP",
        "facts": {
            "dei": {
                "EntityPublicFloat": {
                    "label": "Entity Public Float",
                    "description": "Market value of shares held by non-affiliates at the end of the second quarter.",
                    "units": {"USD": [
                        _fact("2019-06-28", 3_000_000_000, k19, 2019, "FY", "10-K", "2020-02-20"),
                        _fact("2020-06-30", 3_600_000_000, k20, 2020, "FY", "10-K", "2021-02-18"),
                    ]},
                },
                "EntityCommonStockSharesOutstanding": {
                    "label": "Entity Common Stock, Shares Outstanding",
                    "description": "Shares outstanding as of the cover page date.",
                    "units": {"shares": shares},
                }
            },
            "us-gaap": {
                "SalesRevenueNet": {"label": "Revenue, Net", "description": "...", "units": {"USD": old_revenue}},
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "label": "Revenue from Contract with Customer", "description": "...", "units": {"USD": new_revenue},
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "label": "Net Cash Provided by Operating Activities", "description": "...", "units": {"USD": cash_flow},
                },
                "Assets": {"label": "Assets", "description": "...", "units": {"USD": assets, "EUR": eur_noise}},
                "StockholdersEquity": {"label": "Stockholders' Equity", "description": "...", "units": {"USD": equity}},
            },
        },
    }


def acme_submissions() -> dict:
    return {
        "cik": "111111",
        "entityType": "operating",
        "sic": "7372",
        "sicDescription": "Services-Prepackaged Software",
        "name": "ACME CORP",
        "tickers": ["ACME"],
        "exchanges": ["Nasdaq"],
        "ein": "000000000",
        "category": "Large accelerated filer",
        "fiscalYearEnd": "1231",
        "stateOfIncorporation": "DE",
        "formerNames": [{"name": "ACME SOFTWARE INC", "from": "1999-01-04T00:00:00.000Z", "to": "2010-06-01T00:00:00.000Z"}],
        "filings": {
            "recent": {
                "accessionNumber": ["0000111111-21-000020", "0000111111-21-000010"],
                "filingDate": ["2021-05-04", "2021-02-18"],
                "reportDate": ["2021-03-31", "2020-12-31"],
                "form": ["10-Q", "10-K"],
            },
            "files": [],
        },
    }


def dead_submissions() -> dict:
    """A company that was delisted: EDGAR keeps the profile but no ticker."""
    return {
        "cik": "222222",
        "entityType": "operating",
        "sic": "1311",
        "sicDescription": "Crude Petroleum & Natural Gas",
        "name": "GONE OIL CO",
        "tickers": [],
        "exchanges": [],
        "category": "",
        "fiscalYearEnd": "1231",
        "stateOfIncorporation": "TX",
        "formerNames": [],
        "filings": {"recent": {"accessionNumber": ["0000222222-16-000003"], "filingDate": ["2016-03-10"],
                               "reportDate": ["2015-12-31"], "form": ["10-K"]}, "files": []},
    }


def ticker_exchange_json() -> dict:
    return {
        "fields": ["cik", "name", "ticker", "exchange"],
        "data": [
            [111111, "ACME CORP", "ACME", "Nasdaq"],
            [333333, "TWO CLASS HOLDINGS", "TWO-A", "NYSE"],
            [333333, "TWO CLASS HOLDINGS", "TWO-B", "NYSE"],
        ],
    }


_INDEX_HEADER = """Description:           Master Index of EDGAR Dissemination Feed
Last Data Received:    {last}
Comments:              webmaster@sec.gov
Anonymous FTP:         ftp://ftp.sec.gov/edgar/
Cloud HTTP:            https://www.sec.gov/Archives/




CIK|Company Name|Form Type|Date Filed|Filename
--------------------------------------------------------------------------------
"""


def master_index(rows, last="March 31, 2015") -> str:
    """``rows``: iterable of ``(cik, name, form, date)``; returns a ``master.idx`` body."""
    lines = [f"{int(cik)}|{name}|{form}|{date}|edgar/data/{int(cik)}/0000000000-00-{i:06d}.txt"
             for i, (cik, name, form, date) in enumerate(rows)]
    return _INDEX_HEADER.format(last=last) + "\n".join(lines) + "\n"


def filing_rows():
    """
    Four companies with four different fates, 2014Q1-2016Q4.

    111111 ACME       files throughout                         -> active
    222222 GONE OIL   last 10-Q 2015-08, then 25-NSE + 15-12B  -> delisted
    444444 QUIET INC  last 10-K 2015-03, then nothing          -> stopped filing
    555555 PRIVATE CO last 10-Q 2014-11, then 15-12G only      -> deregistered
    """
    rows = {}

    def add(year, quarter, cik, name, form, date):
        rows.setdefault((year, quarter), []).append((cik, name, form, date))

    for year in (2014, 2015, 2016):
        add(year, 1, 111111, "ACME CORP", "10-K", f"{year}-02-20")
        add(year, 2, 111111, "ACME CORP", "10-Q", f"{year}-05-05")
        add(year, 3, 111111, "ACME CORP", "10-Q", f"{year}-08-05")
        add(year, 4, 111111, "ACME CORP", "10-Q", f"{year}-11-05")
        add(year, 1, 111111, "ACME CORP", "8-K", f"{year}-01-15")     # not a periodic report
        add(year, 2, 999999, "DOE JOHN", "4", f"{year}-06-01")        # insider form, not a company report
    add(2014, 1, 222222, "GONE OIL CO", "10-K", "2014-03-10")
    add(2014, 2, 222222, "GONE OIL CO", "10-Q", "2014-05-12")
    add(2014, 3, 222222, "GONE OIL CO", "10-Q", "2014-08-11")
    add(2014, 4, 222222, "GONE OIL CO", "10-Q", "2014-11-10")
    add(2015, 1, 222222, "GONE OIL CO", "10-K", "2015-03-12")
    add(2015, 2, 222222, "GONE OIL CO", "10-Q", "2015-05-11")
    add(2015, 3, 222222, "GONE OIL CO", "10-Q", "2015-08-10")
    add(2015, 4, 222222, "GONE OIL CO", "25-NSE", "2015-10-01")
    add(2015, 4, 222222, "GONE OIL CO", "15-12B", "2015-10-13")
    add(2014, 1, 444444, "QUIET INC", "10-K", "2014-03-28")
    add(2014, 4, 444444, "QUIET INC", "10-Q", "2014-11-14")
    add(2015, 1, 444444, "QUIET INC", "10-K/A", "2015-03-30")
    add(2014, 2, 555555, "PRIVATE CO | HOLDINGS", "10-Q", "2014-05-15")  # a stray pipe in the name
    add(2014, 2, 555555, "PRIVATE CO", "10-Q", "2014-05-15")
    add(2014, 4, 555555, "PRIVATE CO", "10-Q", "2014-11-14")
    add(2015, 1, 555555, "PRIVATE CO", "15-12G", "2015-01-20")
    return rows


def edgar_routes() -> Dict[str, bytes]:
    routes = {
        "https://www.sec.gov/files/company_tickers_exchange.json": json.dumps(ticker_exchange_json()).encode(),
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{ACME_CIK}.json": json.dumps(acme_companyfacts()).encode(),
        f"https://data.sec.gov/submissions/CIK{ACME_CIK}.json": json.dumps(acme_submissions()).encode(),
        f"https://data.sec.gov/submissions/CIK{DEAD_CIK}.json": json.dumps(dead_submissions()).encode(),
    }
    for (year, quarter), rows in filing_rows().items():
        url = f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.idx"
        routes[url] = master_index(rows).encode("latin-1")
    return routes


# ---------------------------------------------------------------- Ken French

FF3_MONTHLY_CSV = """This file was created by CMPT_ME_BEME_RETS using the 202410 CRSP database.
The 1-month TBill return is from Ibbotson and Associates, Inc.

,Mkt-RF,SMB,HML,RF
202301,    6.65,    5.02,   -4.05,    0.35
202302,   -2.58,    1.21,   -0.78,    0.34
202303,    2.51,   -5.51,   -8.85,    0.36

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
      2022,  -21.60,   -6.82,   25.81,    1.43
      2023,   21.69,   -3.33,  -13.70,    4.95

Copyright 2024 Kenneth R. French
"""

FF3_DAILY_CSV = """This file was created by CMPT_ME_BEME_RETS_DAILY using the 202410 CRSP database.
The Tbill return is the simple daily rate that, over the number of trading days
in the month, compounds to 1-month TBill rate from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RF
20230103,   -0.42,    0.31,    0.10,    0.017
20230104,    0.82,    0.63,   -0.04,    0.017
20230105,   -1.15,    0.04,    0.89,    0.017

Copyright 2024 Kenneth R. French
"""

MOM_DAILY_CSV = """This file was created by CMPT_ME_PRIOR_RETS_DAILY using the 202410 CRSP database.
Missing data are indicated by -99.99 or -999.

,Mom
20230103,    1.20
20230104,  -99.99
20230105,   -0.55
20230106,    0.30

Copyright 2024 Kenneth R. French
"""

INDUSTRY_12_CSV = """This file was created by CMPT_IND_RETS using the 202410 CRSP database.
It contains value- and equal-weighted returns for 12 industry portfolios.
Missing data are indicated by -99.99 or -999.

  Average Value Weighted Returns -- Monthly
,NoDur,Durbl,Manuf,Enrgy,Chems,BusEq,Telcm,Utils,Shops,Hlth ,Money,Other
202301,   1.45,  15.55,   4.69,   2.80,   8.01,  11.16,  10.83,  -1.94,   9.11,  -1.77,   7.16,   8.22
202302,  -2.11,  -1.40,  -1.63,  -6.91,  -3.08,  -0.16,  -3.95,  -5.72,  -3.51,  -3.95,  -2.29,  -1.41

  Average Equal Weighted Returns -- Monthly
,NoDur,Durbl,Manuf,Enrgy,Chems,BusEq,Telcm,Utils,Shops,Hlth ,Money,Other
202301,   6.02,  18.92,  11.40,   6.71,  12.20,  17.84,  14.51,  -0.73,  14.90,   9.75,   9.02,  13.66
202302,  -1.02,  -2.05,  -0.75,  -7.80,  -2.44,  -1.38,  -4.12,  -4.60,  -2.91,  -5.33,  -1.07,  -1.72

  Average Value Weighted Returns -- Annual
,NoDur,Durbl,Manuf,Enrgy,Chems,BusEq,Telcm,Utils,Shops,Hlth ,Money,Other
  2022,  -1.90, -47.07, -10.30,  63.04,  -9.95, -30.78, -27.75,   1.50, -24.45,  -4.50, -12.10, -14.30

  Number of Firms in Portfolios
,NoDur,Durbl,Manuf,Enrgy,Chems,BusEq,Telcm,Utils,Shops,Hlth ,Money,Other
202301,174,97,318,129,97,658,66,93,385,1058,893,468
202302,174,97,318,129,97,658,66,93,385,1058,893,-999

Copyright 2024 Kenneth R. French
"""

SICCODES_SMALL_TXT = """ 1 Cnsmr  Consumer Durables, NonDurables, Wholesale, Retail, and Some Services
          0100-0999
          2000-2399 Food and kindred products
          5000-5999

 2 HiTec  Business Equipment, Telephone and Television Transmission
          3570-3579
          7370-7379 Computer programming and data processing

 3 Other  Other -- Mines, Constr, BldMt, Trans, Hotels, Bus Serv, Entertainment, Finance
"""


def zipped(member_name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member_name, text)
    return buffer.getvalue()


def french_routes() -> Dict[str, bytes]:
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
    return {
        f"{base}/F-F_Research_Data_Factors_CSV.zip": zipped("F-F_Research_Data_Factors.csv", FF3_MONTHLY_CSV),
        f"{base}/F-F_Research_Data_Factors_daily_CSV.zip": zipped("F-F_Research_Data_Factors_daily.csv", FF3_DAILY_CSV),
        f"{base}/F-F_Momentum_Factor_daily_CSV.zip": zipped("F-F_Momentum_Factor_daily.csv", MOM_DAILY_CSV),
        f"{base}/12_Industry_Portfolios_CSV.zip": zipped("12_Industry_Portfolios.csv", INDUSTRY_12_CSV),
        f"{base}/Siccodes5.zip": zipped("Siccodes5.txt", SICCODES_SMALL_TXT),
    }


# ---------------------------------------------------------------------- FRED

FRED_CSV_NEW = "observation_date,DGS3MO\n2024-01-02,5.46\n2024-01-03,5.48\n2024-01-04,.\n2024-01-05,5.47\n"
FRED_CSV_OLD = "DATE,DGS3MO\n2024-01-02,5.46\n2024-01-03,5.48\n2024-01-04,\n2024-01-05,5.47\n"


# ------------------------------------------------------------------- yfinance


def yfinance_frame(start="2020-01-02", periods=160, split_on=100) -> pd.DataFrame:
    """
    A frame shaped like ``yfinance.download(..., auto_adjust=False, actions=True)``.

    ``ACME`` splits 4-for-1 on row ``split_on``. As Yahoo does, its Close is
    already restated for the split on every earlier row. ``OLDCO`` stops
    trading half way (delisted). ``GHOST`` was requested but Yahoo has nothing.
    """
    dates = pd.bdate_range(start, periods=periods, name="Date")
    rng = np.random.default_rng(7)
    close = {}
    for i, ticker in enumerate(["ACME", "BETA", "OLDCO"]):
        # Yahoo's Close is continuous through a split: earlier rows are already divided by the ratio.
        close[ticker] = 100.0 / (i + 1) * np.exp(np.cumsum(rng.normal(0.0004, 0.01, periods)))
    close["OLDCO"][periods // 2:] = np.nan
    close["GHOST"] = np.full(periods, np.nan)

    columns = {}
    for ticker, series in close.items():
        columns[("Adj Close", ticker)] = series * 0.98
        columns[("Close", ticker)] = series
        columns[("High", ticker)] = series * 1.01
        columns[("Low", ticker)] = series * 0.99
        columns[("Open", ticker)] = series * 1.001
        columns[("Volume", ticker)] = np.where(np.isnan(series), np.nan, 1_000_000.0)
        columns[("Dividends", ticker)] = np.zeros(periods)
        splits = np.zeros(periods)
        if ticker == "ACME":
            splits[split_on] = 4.0
        columns[("Stock Splits", ticker)] = splits
    frame = pd.DataFrame(columns, index=dates)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["Price", "Ticker"])
    return frame


class FakeYFinance:
    """
    Replaces the ``yfinance`` module: ``download`` returns slices of one canned frame, and
    ``Ticker(symbol).info`` gives the company name from ``names`` (an unknown symbol raises, as the real one does).
    """

    def __init__(self, frame: pd.DataFrame, names: Optional[Mapping[str, str]] = None):
        self.frame = frame
        self.calls: List[dict] = []
        self.names: Dict[str, str] = dict(names or {})
        self.name_calls: List[str] = []

    def Ticker(self, symbol: str):
        fake = self

        class _Ticker:
            @property
            def info(self):
                fake.name_calls.append(symbol)
                if symbol not in fake.names:
                    raise KeyError(symbol)
                return {"symbol": symbol, "longName": fake.names[symbol]}

        return _Ticker()

    def download(self, tickers, start=None, end=None, **kwargs):
        self.calls.append({"tickers": list(tickers), "start": start, "end": end, **kwargs})
        wanted = [t for t in tickers if t in set(self.frame.columns.get_level_values(1))]
        out = self.frame.loc[:, self.frame.columns.get_level_values(1).isin(wanted)]
        if start is not None:
            out = out[out.index >= pd.Timestamp(start)]
        if end is not None:
            out = out[out.index < pd.Timestamp(end)]
        return out.copy()


# ------------------------------------------------------------------ Wikipedia

SP500_HTML = """<html><body>
<table class="wikitable sortable" id="constituents">
<thead><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th>
<th>Headquarters Location</th><th>Date added</th><th>CIK</th><th>Founded</th></tr></thead>
<tbody>
<tr><td>ACME</td><td>Acme Corp</td><td>Information Technology</td><td>Software</td><td>Austin, Texas</td><td>1999-06-01 (1976-08-09)</td><td>111111</td><td>1980</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>Multi-Sector Holdings</td><td>Omaha, Nebraska</td><td>2010-02-16</td><td>1067983</td><td>1839</td></tr>
<tr><td>META</td><td>Meta Platforms</td><td>Communication Services</td><td>Interactive Media</td><td>Menlo Park, California</td><td>2013-12-23</td><td>1326801</td><td>2004</td></tr>
<tr><td>NEWCO</td><td>Newco Inc</td><td>Industrials</td><td>Machinery</td><td>Dayton, Ohio</td><td>2021-03-22</td><td>777777</td><td>1950</td></tr>
</tbody></table>
<table class="wikitable sortable" id="changes">
<thead>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th><th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
</thead>
<tbody>
<tr><td>March 22, 2021<sup>[12]</sup></td><td>NEWCO</td><td>Newco Inc</td><td>OLDCO</td><td>Oldco Corp</td><td>Market capitalization change.</td></tr>
<tr><td>December 23, 2013</td><td>FB</td><td>Facebook</td><td>DEAD</td><td>Dead Inc</td><td>Dead Inc filed for bankruptcy.</td></tr>
<tr><td>February 16, 2010</td><td>BRK.B</td><td>Berkshire Hathaway</td><td>BNI</td><td>Burlington Northern</td><td>Acquired by Berkshire Hathaway.</td></tr>
<tr><td>July 1, 1998</td><td>ANCIENT</td><td>Ancient Co</td><td></td><td></td><td>Too old to trust.</td></tr>
</tbody></table>
</body></html>
"""

# Wikipedia has since moved the change log into an article of its own, "Historical components of the
# S&P 500". The two pages below are written the way MediaWiki serves them: header rows are <th> rows
# inside <tbody>, cells carry links and footnote marks, the list article has no change log any more and
# the log has a trailing "Refs" column. One removal without a replacement (GONE) is added to the data.

SP500_LIST_HTML = """<!DOCTYPE html>
<html class="client-nojs"><body>
<table class="box-Update plainlinks metadata ambox ambox-content" role="presentation"><tbody><tr>
<td class="mbox-image">!</td><td class="mbox-text">This list is maintained by volunteers.</td></tr></tbody></table>
<table class="wikitable sortable sticky-header" id="constituents" style="font-size: 100%;">
<tbody><tr>
<th><a href="/wiki/Ticker_symbol" title="Ticker symbol">Symbol</a>
</th>
<th>Security</th>
<th><a href="/wiki/Global_Industry_Classification_Standard" title="GICS">GICS</a> Sector</th>
<th>GICS Sub-Industry</th>
<th>Headquarters Location</th>
<th>Date added</th>
<th><a href="/wiki/Central_Index_Key" title="Central Index Key">CIK</a></th>
<th>Founded
</th></tr>
<tr>
<td><a rel="nofollow" class="external text" href="https://www.nyse.com/quote/XNYS:ACME">ACME</a>
</td>
<td><a href="/wiki/Acme_Corp" title="Acme Corp">Acme Corp</a></td>
<td>Information Technology</td>
<td>Software</td>
<td><a href="/wiki/Austin,_Texas" title="Austin, Texas">Austin, Texas</a></td>
<td>1999-06-01 (1976-08-09)</td>
<td>0000111111</td>
<td>1980
</td></tr>
<tr>
<td><a rel="nofollow" class="external text" href="https://www.nyse.com/quote/XNYS:BRK.B">BRK.B</a>
</td>
<td><a href="/wiki/Berkshire_Hathaway" title="Berkshire Hathaway">Berkshire Hathaway</a></td>
<td>Financials</td>
<td>Multi-Sector Holdings</td>
<td><a href="/wiki/Omaha,_Nebraska" title="Omaha, Nebraska">Omaha, Nebraska</a></td>
<td>2010-02-16</td>
<td>0001067983</td>
<td>1839
</td></tr>
<tr>
<td><a rel="nofollow" class="external text" href="https://www.nasdaq.com/market-activity/stocks/meta">META</a>
</td>
<td><a href="/wiki/Meta_Platforms" title="Meta Platforms">Meta Platforms</a></td>
<td>Communication Services</td>
<td>Interactive Media &amp; Services</td>
<td><a href="/wiki/Menlo_Park,_California" title="Menlo Park, California">Menlo Park, California</a></td>
<td>2013-12-23</td>
<td>0001326801</td>
<td>2004
</td></tr>
<tr>
<td><a rel="nofollow" class="external text" href="https://www.nyse.com/quote/XNYS:NEWCO">NEWCO</a>
</td>
<td><a href="/wiki/Newco" title="Newco">Newco Inc</a></td>
<td>Industrials</td>
<td>Machinery</td>
<td><a href="/wiki/Dayton,_Ohio" title="Dayton, Ohio">Dayton, Ohio</a></td>
<td>2021-03-22</td>
<td>0000777777</td>
<td>1950
</td></tr>
</tbody></table>
<div class="reflist"><ol class="references"><li id="cite_note-1">S&amp;P U.S. Indices Methodology.</li></ol></div>
</body></html>
"""

SP500_CHANGES_HTML = """<!DOCTYPE html>
<html class="client-nojs"><body>
<p>S&amp;P Dow Jones Indices updates the components of the S&amp;P 500 periodically.</p>
<table class="wikitable sortable sticky-header-multi" id="changes" style="font-size: 100%;">
<tbody><tr>
<th rowspan="2">Effective Date</th>
<th colspan="2">Added</th>
<th colspan="2">Removed</th>
<th rowspan="2">Reason</th>
<th rowspan="2">Refs
</th></tr>
<tr>
<th>Ticker</th>
<th>Security</th>
<th>Ticker</th>
<th>Security
</th></tr>
<tr>
<td>June 30, 2022</td>
<td></td>
<td></td>
<td>GONE</td>
<td><a href="/wiki/Gone_Co" title="Gone Co">Gone Co</a></td>
<td>Market capitalization change.</td>
<td>
</td></tr>
<tr>
<td>March 22, 2021</td>
<td>NEWCO</td>
<td><a href="/wiki/Newco" title="Newco">Newco Inc</a></td>
<td>OLDCO</td>
<td>Oldco Corp</td>
<td>Market capitalization change.</td>
<td><sup id="cite_ref-12" class="reference"><a href="#cite_note-12"><span class="cite-bracket">&#91;</span>12<span class="cite-bracket">&#93;</span></a></sup>
</td></tr>
<tr>
<td>December 23, 2013</td>
<td>FB</td>
<td>Facebook</td>
<td>DEAD</td>
<td>Dead Inc</td>
<td>Dead Inc filed for bankruptcy.</td>
<td>
</td></tr>
<tr>
<td>February 16, 2010</td>
<td>BRK.B</td>
<td>Berkshire Hathaway</td>
<td>BNI</td>
<td>Burlington Northern</td>
<td>Acquired by Berkshire Hathaway.</td>
<td>
</td></tr>
<tr>
<td>July 1, 1998</td>
<td>ANCIENT</td>
<td>Ancient Co</td>
<td></td>
<td></td>
<td>Too old to trust.</td>
<td>
</td></tr>
</tbody></table>
<div class="reflist"><ol class="references"><li id="cite_note-12">S&amp;P Dow Jones Indices announcement.</li></ol></div>
</body></html>
"""
