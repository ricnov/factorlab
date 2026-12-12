"""
Free, open data sources for equity research.

==========================  ====================================================
Source                      What it provides
==========================  ====================================================
``EdgarClient``             SEC EDGAR: point-in-time fundamentals keyed on the
                            filing date, SIC codes, and the history of who was
                            filing reports (dead companies included)
``KenFrenchLibrary``        Fama-French factor returns, industry portfolios and
                            SIC-to-industry definitions (survivorship-free)
``FredClient``              Treasury yields and other FRED series
``fetch_yfinance_prices``   Daily prices from Yahoo Finance (survivors only)
``fetch_sp500_universe``    S&P 500 membership through time, from Wikipedia
``load_us_equity_panel``    All of the above joined into a ``(date, ticker)``
                            panel, with a survivorship audit attached
``SyntheticYahoo``          A simulated market with the ``yfinance`` interface,
                            for offline runs and tests (not market data)
==========================  ====================================================
"""
from factorlab.data.sources._http import DataNotFoundError, DataSourceError, HttpClient
from factorlab.data.sources.edgar import (
    DEFAULT_CONCEPTS,
    SEC_USER_AGENT_ENV,
    EdgarClient,
    FundamentalConcept,
    filer_universe,
    fundamentals_as_of,
    normalize_cik,
    point_in_time_fundamentals,
)
from factorlab.data.sources.equity import (
    DEFAULT_PANEL_FIELDS,
    build_equity_panel,
    load_us_equity_panel,
    market_cap,
)
from factorlab.data.sources.fred import FredClient, yield_to_period_return
from factorlab.data.sources.french import KenFrenchLibrary, parse_french_csv
from factorlab.data.sources.industries import (
    FF12_DEFINITIONS,
    SIC_DIVISIONS,
    parse_sic_definitions,
    sic_to_industry,
)
from factorlab.data.sources.sp500 import fetch_sp500_universe, read_sp500_tables, sp500_universe
from factorlab.data.sources.synthetic import SyntheticMarket, SyntheticYahoo, simulate_equity_market
from factorlab.data.sources.yahoo import (
    PRICE_COLUMNS,
    add_split_factor,
    fetch_yfinance_prices,
    split_event_table,
    yfinance_to_panel,
)

__all__ = [
    "SyntheticMarket",
    "SyntheticYahoo",
    "simulate_equity_market",
    "DataNotFoundError",
    "DataSourceError",
    "HttpClient",
    "DEFAULT_CONCEPTS",
    "SEC_USER_AGENT_ENV",
    "EdgarClient",
    "FundamentalConcept",
    "filer_universe",
    "fundamentals_as_of",
    "normalize_cik",
    "point_in_time_fundamentals",
    "DEFAULT_PANEL_FIELDS",
    "build_equity_panel",
    "load_us_equity_panel",
    "market_cap",
    "FredClient",
    "yield_to_period_return",
    "KenFrenchLibrary",
    "parse_french_csv",
    "FF12_DEFINITIONS",
    "SIC_DIVISIONS",
    "parse_sic_definitions",
    "sic_to_industry",
    "fetch_sp500_universe",
    "read_sp500_tables",
    "sp500_universe",
    "PRICE_COLUMNS",
    "add_split_factor",
    "fetch_yfinance_prices",
    "split_event_table",
    "yfinance_to_panel",
]
