"""
Offline fixtures for the Tiingo and Massive price sources.

The payloads are written in the layout each service returned on 12 December
2026 (Tiingo's ``supported_tickers`` archive and daily-price CSV, Massive's
aggregates, reference and corporate-action JSON), with small invented numbers.

The cast:

``LIVECO``   trades to the end; splits 4-for-1 and pays one dividend.
``DEADCO``   taken over: its prices stop in June 2021.
``BUST``     went bankrupt; the whole history sits under ``BUSTQ`` at Tiingo.
``REUSE``    the old company died in 2019 and a new one took the ticker in 2023.
``NEWONLY``  Massive only: a recent delisting inside its two-year window.
``SWAP``     died recently and its ticker was reused within months: Tiingo
             cannot serve the old company, Massive returns both in one series.
``TAKEN``    bought in 2018. Its ticker then went to a company that had traded
             for years under another symbol, and Tiingo files that company's
             whole, unbroken history under ``TAKEN``: only the name gives it away.
``FALLEN``   left the index in 2018 for being too small and traded on to 2022.

``TAKEN`` and ``FALLEN`` are served by :func:`tiingo_name_check_routes` only.
"""
from __future__ import annotations

import io
import json
import zipfile
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from factorlab.data.sources.massive import MASSIVE_API_URL
from factorlab.data.sources.tiingo import TIINGO_API_URL, TIINGO_TICKER_LIST_URL

TODAY = pd.Timestamp.today().normalize()
#: LIVECO splits 4-for-1 on this day and goes ex-dividend ten trading days later.
SPLIT_DAY = pd.Timestamp("2020-06-01")
#: First bar Massive serves in these fixtures (its free plan reaches back two years).
MASSIVE_START = TODAY - pd.Timedelta(days=500)
#: NEWONLY and the old SWAP stop trading here, inside those two years.
NEWONLY_LAST = pd.bdate_range(end=TODAY - pd.Timedelta(days=200), periods=1)[0]
#: A new holder of the SWAP ticker starts here, after a long pause.
REUSE_RESTART = pd.bdate_range(end=TODAY - pd.Timedelta(days=60), periods=1)[0]

# ---------------------------------------------------------------------- Tiingo

def tiingo_list_csv(extra_rows: str = "") -> str:
    return f"""ticker,exchange,assetType,priceCurrency,startDate,endDate
{extra_rows}BUSTQ,PINK,Stock,USD,2015-01-02,2023-06-30
DEADCO,NYSE,Stock,USD,2015-01-02,2021-06-18
FAKEQ,NASDAQ,Stock,USD,2015-01-02,{TODAY:%Y-%m-%d}
FUNDQ,PINK,ETF,USD,2015-01-02,{TODAY:%Y-%m-%d}
LIVECO,NASDAQ,Stock,USD,2015-01-02,{TODAY:%Y-%m-%d}
REUSE,NYSE,Stock,USD,2015-01-02,2019-03-29
REUSE,NASDAQ,Stock,USD,2023-02-01,{TODAY:%Y-%m-%d}
SWAP,NYSE,Stock,USD,2015-01-02,{NEWONLY_LAST:%Y-%m-%d}
SWAP,BATS,ETF,USD,{REUSE_RESTART:%Y-%m-%d},{TODAY:%Y-%m-%d}
000001,SHE,Stock,CNY,2007-01-04,{TODAY:%Y-%m-%d}
"""


def tiingo_list_zip(extra_rows: str = "") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("supported_tickers.csv", tiingo_list_csv(extra_rows))
    return buffer.getvalue()


def raw_history(start: str, end: str, level: float, seed: int, split_on: Optional[pd.Timestamp] = None,
                dividend_on: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Daily bars as traded. A split divides the traded price by four from ``split_on`` on."""
    dates = pd.bdate_range(start, end, name="date")
    rng = np.random.default_rng(seed)
    close = level * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))
    volume = np.full(len(dates), 1_000_000.0)
    ratio = np.ones(len(dates))
    cash = np.zeros(len(dates))
    if split_on is not None:
        after = dates >= split_on
        close = np.where(after, close / 4.0, close)
        volume = np.where(after, volume * 4.0, volume)
        ratio[dates.get_loc(split_on)] = 4.0
    if dividend_on is not None:
        cash[dates.get_loc(dividend_on)] = 0.5
    return pd.DataFrame(
        {"open": close * 1.001, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": volume,
         "split_ratio": ratio, "dividend": cash},
        index=dates,
    )


def tiingo_csv(raw: pd.DataFrame) -> bytes:
    """Tiingo's daily-price CSV: traded and adjusted values, ``divCash`` and ``splitFactor``."""
    log_ratio = np.log(raw["split_ratio"].to_numpy())
    after = np.exp(log_ratio.sum() - np.cumsum(log_ratio))
    cash = raw["dividend"].to_numpy()
    step = raw["close"].to_numpy() / (raw["close"].to_numpy() + cash)
    dividend_factor = np.append(np.cumprod(step[::-1])[::-1][1:], 1.0)
    adjust = dividend_factor / after
    table = pd.DataFrame(
        {
            "date": raw.index.strftime("%Y-%m-%d"),
            "close": raw["close"].round(6),
            "high": raw["high"].round(6),
            "low": raw["low"].round(6),
            "open": raw["open"].round(6),
            "volume": raw["volume"].astype("int64"),
            "adjClose": raw["close"] * adjust,
            "adjHigh": raw["high"] * adjust,
            "adjLow": raw["low"] * adjust,
            "adjOpen": raw["open"] * adjust,
            "adjVolume": (raw["volume"] * after).astype("int64"),
            "divCash": cash,
            "splitFactor": raw["split_ratio"],
        }
    )
    return table.to_csv(index=False).encode("utf-8")


def liveco_raw() -> pd.DataFrame:
    dividend_day = pd.bdate_range(SPLIT_DAY, periods=11)[-1]
    return raw_history("2015-01-02", f"{TODAY:%Y-%m-%d}", 400.0, 1, split_on=SPLIT_DAY, dividend_on=dividend_day)


def deadco_raw() -> pd.DataFrame:
    return raw_history("2015-01-02", "2021-06-18", 50.0, 2)


def bust_raw() -> pd.DataFrame:
    raw = raw_history("2015-01-02", "2023-06-30", 80.0, 3)
    collapse = raw.index >= pd.Timestamp("2023-03-10")       # the bank fails: the shares reopen at pennies
    raw.loc[collapse, ["open", "high", "low", "close"]] = raw.loc[collapse, ["open", "high", "low", "close"]] * 0.01
    return raw


def reuse_new_raw() -> pd.DataFrame:
    return raw_history("2023-02-01", f"{TODAY:%Y-%m-%d}", 12.0, 4)


def tiingo_price_url(ticker: str, history_start: str = "1962-01-01") -> str:
    return f"{TIINGO_API_URL}/tiingo/daily/{ticker}/prices?startDate={history_start}&format=csv&resampleFreq=daily"


def tiingo_routes() -> Dict[str, bytes]:
    return {
        TIINGO_TICKER_LIST_URL: tiingo_list_zip(),
        tiingo_price_url("LIVECO"): tiingo_csv(liveco_raw()),
        tiingo_price_url("DEADCO"): tiingo_csv(deadco_raw()),
        tiingo_price_url("BUSTQ"): tiingo_csv(bust_raw()),
        tiingo_price_url("REUSE"): tiingo_csv(reuse_new_raw()),   # by ticker Tiingo serves the newcomer only
    }


def tiingo_metadata_url(ticker: str) -> str:
    return f"{TIINGO_API_URL}/tiingo/daily/{ticker}"


def tiingo_metadata(ticker: str, name: str, start: str, end: str, exchange: str = "NYSE") -> bytes:
    """Tiingo's description of a ticker: the security its price endpoint serves."""
    return json.dumps({"ticker": ticker, "name": name, "description": f"{name} is a company.", "startDate": start,
                       "endDate": end, "exchangeCode": exchange}).encode("utf-8")


def taken_raw() -> pd.DataFrame:
    return raw_history("2015-01-02", "2022-07-19", 35.0, 9)


def fallen_raw() -> pd.DataFrame:
    return raw_history("2015-01-02", "2022-02-25", 8.0, 10)


def tiingo_name_check_routes(bust_name: str = "Bust Financial Group") -> Dict[str, bytes]:
    """The usual routes plus TAKEN and FALLEN, and the descriptions the company-name check asks for."""
    routes = tiingo_routes()
    routes[TIINGO_TICKER_LIST_URL] = tiingo_list_zip(
        "FALLEN,NYSE,Stock,USD,2015-01-02,2022-02-25\nTAKEN,NYSE,Stock,USD,2015-01-02,2022-07-19\n"
    )
    routes[tiingo_price_url("TAKEN")] = tiingo_csv(taken_raw())
    routes[tiingo_price_url("FALLEN")] = tiingo_csv(fallen_raw())
    routes[tiingo_metadata_url("TAKEN")] = tiingo_metadata("TAKEN", "Lifetime Storage Inc", "2015-01-02", "2022-07-19")
    routes[tiingo_metadata_url("FALLEN")] = tiingo_metadata("FALLEN", "Fallen Angel Stores Inc", "2015-01-02", "2022-02-25")
    routes[tiingo_metadata_url("BUSTQ")] = tiingo_metadata("BUSTQ", bust_name, "2015-01-02", "2023-06-30", "PINK")
    return routes


# --------------------------------------------------------------------- Massive


def massive_bars(raw: pd.DataFrame, evening_stamp_from: Optional[pd.Timestamp] = None) -> List[dict]:
    """
    Aggregate bars as Massive returns them, unadjusted.

    The timestamp is midnight in New York (05:00 UTC in winter); from
    ``evening_stamp_from`` on it is 9 pm the evening before (02:00 UTC), the
    convention Massive switched to in December 2026.
    """
    rows = []
    for date, bar in raw.iterrows():
        hour = 2 if (evening_stamp_from is not None and date >= evening_stamp_from) else 5
        stamp = int((date + pd.Timedelta(hours=hour)).value // 1_000_000)
        rows.append({"v": float(bar["volume"]), "vw": float(bar["close"]), "o": float(bar["open"]),
                     "c": float(bar["close"]), "h": float(bar["high"]), "l": float(bar["low"]), "t": stamp, "n": 1000})
    return rows


def massive_agg_url(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    return (f"{MASSIVE_API_URL}/v2/aggs/ticker/{symbol}/range/1/day/{start:%Y-%m-%d}/{end:%Y-%m-%d}"
            "?adjusted=false&sort=asc&limit=50000")


def massive_action_url(kind: str, symbols: List[str], start: pd.Timestamp, end: pd.Timestamp) -> str:
    field = "execution_date" if kind == "splits" else "ex_dividend_date"
    joined = "%2C".join(sorted(symbols))
    return (f"{MASSIVE_API_URL}/stocks/v1/{kind}?ticker.any_of={joined}&{field}.gte={start:%Y-%m-%d}"
            f"&{field}.lte={end:%Y-%m-%d}&limit=5000")


def _json(payload: dict) -> bytes:
    return json.dumps(payload).encode("utf-8")


def massive_newonly_raw() -> pd.DataFrame:
    return raw_history(f"{MASSIVE_START:%Y-%m-%d}", f"{NEWONLY_LAST:%Y-%m-%d}", 30.0, 5)


def massive_class_b_raw() -> pd.DataFrame:
    return raw_history(f"{MASSIVE_START:%Y-%m-%d}", f"{TODAY:%Y-%m-%d}", 200.0, 6)


def massive_swap_raw() -> pd.DataFrame:
    """One ticker, two companies: the old one until NEWONLY_LAST, an unrelated one from REUSE_RESTART."""
    old = raw_history(f"{MASSIVE_START:%Y-%m-%d}", f"{NEWONLY_LAST:%Y-%m-%d}", 300.0, 7)
    new = raw_history(f"{REUSE_RESTART:%Y-%m-%d}", f"{TODAY:%Y-%m-%d}", 15.0, 8)
    return pd.concat([old, new])


def massive_routes(start: pd.Timestamp, end: pd.Timestamp, symbols: List[str]) -> Dict[str, bytes]:
    """Routes for one ``fetch_prices`` call asking for ``symbols`` (Massive spelling) between ``start`` and ``end``."""
    histories = {"NEWONLY": massive_newonly_raw(), "CLS.B": massive_class_b_raw(), "SWAP": massive_swap_raw()}
    routes: Dict[str, bytes] = {}
    served = []
    for symbol in symbols:
        raw = histories.get(symbol)
        if raw is None:
            routes[massive_agg_url(symbol, start, end)] = _json({"ticker": symbol, "queryCount": 0, "resultsCount": 0,
                                                                 "adjusted": False, "status": "OK", "request_id": "x"})
            continue
        served.append(symbol)
        evening = raw.index[len(raw) // 2]                     # both timestamp conventions in one series
        routes[massive_agg_url(symbol, start, end)] = _json(
            {"ticker": symbol, "queryCount": len(raw), "resultsCount": len(raw), "adjusted": False,
             "results": massive_bars(raw, evening_stamp_from=evening), "status": "OK", "request_id": "x", "count": len(raw)}
        )
    if served:
        since = min(histories[s].index[0] for s in served)
        split_day = histories["CLS.B"].index[100]
        ex_day = histories["CLS.B"].index[150]
        splits = [{"id": "E1", "execution_date": f"{split_day:%Y-%m-%d}", "split_from": 1.0, "split_to": 2.0,
                   "ticker": "CLS.B", "adjustment_type": "forward_split", "historical_adjustment_factor": 0.5}]
        dividends = [
            {"id": "D1", "ticker": "CLS.B", "ex_dividend_date": f"{ex_day:%Y-%m-%d}", "cash_amount": 1.0,
             "currency": "USD", "frequency": 4, "distribution_type": "recurring", "split_adjusted_cash_amount": 1.0},
            {"id": "D2", "ticker": "CLS.B", "ex_dividend_date": f"{ex_day:%Y-%m-%d}", "cash_amount": 0.25,
             "currency": "USD", "frequency": 0, "distribution_type": "special", "split_adjusted_cash_amount": 0.25},
            {"id": "D3", "ticker": "CLS.B", "ex_dividend_date": f"{ex_day:%Y-%m-%d}", "cash_amount": 9.0,
             "currency": "CAD", "frequency": 0, "distribution_type": "special", "split_adjusted_cash_amount": 9.0},
        ]
        routes[massive_action_url("splits", served, since, end)] = _json(
            {"status": "OK", "request_id": "x", "results": [s for s in splits if s["ticker"] in served]})
        routes[massive_action_url("dividends", served, since, end)] = _json(
            {"status": "OK", "request_id": "x", "results": [d for d in dividends if d["ticker"] in served]})
    return routes
