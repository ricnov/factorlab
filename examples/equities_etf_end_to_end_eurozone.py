"""
End-to-End FactorLab Showcase on Eurozone Equities (`yfinance` + ECB)
=====================================================================

The Eurozone counterpart of `equities_etf_end_to_end_yfinance.py`: the same eleven stages, from data
to the daily signal report, on the 50 members of the EURO STOXX 50, each on its home exchange in euro.
This script is the command `equities_etf_end_to_end_yfinance.py --market eurozone`; the stages live in
that file and the market in `factorlab.data.markets.EUROZONE_LARGE_CAP`.

What it uses (all free, no API key)
-----------------------------------
  Stocks      : the 50 EURO STOXX 50 members on the date in `EUROZONE_LARGE_CAP.members_as_of`, from Yahoo
                Finance (Xetra, Euronext Paris/Amsterdam/Brussels, Madrid, Milan, Helsinki)
  Benchmark   : iShares Core EURO STOXX 50 UCITS ETF (EXW1.DE), dividends included
  Styles      : SMB = MSCI EMU Small Cap minus MSCI EMU; HML, MOM, BAB, QUAL = the MSCI Europe value,
                momentum, minimum-volatility and quality funds minus the MSCI Europe fund;
                TERM = euro government bonds 15-30 years over the risk-free rate
  Risk-free   : the euro short-term rate from the ECB Data Portal (EONIA minus 8.5 bp before October
                2019). It was negative until 2022 and is never clipped at zero.
  Accounts    : Yahoo statements, taken as public 120 days after a fiscal year ends and 90 days after
                an interim period; accounts in US dollars are converted to euro

What is different from the US run
---------------------------------
  * Seven exchanges with five holiday calendars. A day counts when at least 75% of the stocks traded;
    a stock whose exchange was closed has no bar that day and keeps its latest scores in the report.
  * No SEC filings: `--fundamentals edgar` is refused. Yahoo's statements cover four years and are
    as restated today, so value and quality factors are not point-in-time.
  * France, Italy and Spain tax share purchases; the backtests charge each stock its rate.
  * The style funds for value, momentum, quality and low volatility hold all of Europe (the UK and
    Switzerland included), because no euro-area fund has a long history on Yahoo.
  * SURVIVORSHIP: the stock list is today's index, applied to the whole history. Every run says so.

Usage
-----
  python3 examples/equities_etf_end_to_end_eurozone.py
  python3 examples/equities_etf_end_to_end_eurozone.py --output-dir /tmp/factorlab_eurozone_charts

  # Once a day, after the European close: the signal report only (about a minute).
  # Open factorlab_reports_eurozone/latest.html.
  python3 examples/equities_etf_end_to_end_eurozone.py --daily

  # Without a network connection, on a simulated market (the numbers are not market data).
  python3 examples/equities_etf_end_to_end_eurozone.py --daily --offline
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import List, Optional

_SHOWCASE_FILE = Path(__file__).resolve().with_name("equities_etf_end_to_end_yfinance.py")


def load_showcase():
    """The module that holds the eleven stages (`equities_etf_end_to_end_yfinance.py`, next to this file)."""
    name = "equities_etf_end_to_end_yfinance"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SHOWCASE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_end_to_end_eurozone_showcase(**kwargs):
    """`run_end_to_end_yfinance_showcase(market="eurozone", ...)`: same arguments, same result."""
    kwargs.setdefault("market", "eurozone")
    return load_showcase().run_end_to_end_yfinance_showcase(**kwargs)


def main(argv: Optional[List[str]] = None) -> None:
    load_showcase().main(argv, default_market="eurozone")


if __name__ == "__main__":
    main()
