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
``JkpClient``               Jensen-Kelly-Pedersen global factor and theme
                            returns, 93 countries and regions (CC BY-NC)
``OpenAssetPricingClient``  Chen-Zimmermann Open Source Asset Pricing: 212 US
                            academic predictor returns and documentation on
                            Hugging Face (no key required)
``FinnhubClient``           Finnhub free-tier consensus EPS surprises, analyst
                            recommendation trends, Form 4 insider MSPR, and
                            live quotes (free API key, 60 requests a minute)
``FinraClient``             FINRA daily short-sale volume (off-exchange trades,
                            from August 2018) and twice-monthly short interest,
                            point in time (no key; read FINRA's terms of use)
``FinraApiClient``          The same two datasets from FINRA's official API, for
                            chosen symbols (free credential; short interest from
                            December 2017, daily volume for one rolling year)
``FredClient``              Treasury yields and other FRED series, by the
                            key-free download or the API (free key); the macro
                            series of the risk model's sensitivities
``EcbClient``               ECB Data Portal: the euro short-term rate (the euro
                            risk-free rate), euro yield curve and exchange rates
``fetch_yfinance_prices``   Daily prices from Yahoo Finance (survivors only)
``TiingoClient``            Daily prices from Tiingo, delisted stocks included
                            (free API key, 50 requests an hour)
``MassiveClient``           Daily prices from Massive, formerly Polygon.io:
                            every US stock, delisted included, for the last
                            two years (free API key, 5 requests a minute)
``fetch_delisting_aware_prices``  Yahoo first, then Tiingo and Massive for the
                            stocks Yahoo no longer has
``fetch_sp500_universe``    S&P 500 membership through time, from Wikipedia
``fetch_us_large_universe`` S&P 500 and Nasdaq-100 through time as one universe
``load_us_equity_panel``    All of the above joined into a ``(date, ticker)``
                            panel, with a survivorship audit attached
``SyntheticYahoo``          A simulated market with the ``yfinance`` interface,
                            for offline runs and tests (not market data)
==========================  ====================================================
"""
from factorlab.data.sources._http import DataNotFoundError, DataQuotaError, DataSourceError, HttpClient
from factorlab.data.sources.delisted import delisting_aware_price_loader, fetch_delisting_aware_prices
from factorlab.data.sources.ecb import EURO_MACRO_SERIES, EcbClient
from factorlab.data.sources.edgar import (
    DEFAULT_CONCEPTS,
    EXTENDED_CONCEPTS,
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
from factorlab.data.sources.finnhub import (
    FINNHUB_API_KEY_ENV,
    FINNHUB_API_URL,
    FINNHUB_PANEL_COLUMNS,
    FinnhubClient,
    finnhub_pit_panel,
    parse_finnhub_earnings,
    parse_finnhub_insider_sentiment,
    parse_finnhub_recommendations,
)
from factorlab.data.sources.finra import (
    DEFAULT_SHORT_INTEREST_LAG,
    FINRA_CDN_URL,
    FINRA_DISSEMINATION_LAG,
    FINRA_SHORT_INTEREST_START,
    FINRA_SHORT_PANEL_COLUMNS,
    FINRA_SHORT_VOLUME_START,
    FinraClient,
    finra_settlement_dates,
    finra_short_panel,
    finra_symbol_to_ticker,
    parse_finra_short_interest,
    parse_finra_short_volume,
    short_interest_available_date,
    ticker_to_finra_symbol,
    check_finra_symbols,
    trace_finra_symbols,
    us_exchange_holidays,
)
from factorlab.data.sources.finra_api import (
    FINRA_API_CLIENT_ID_ENV,
    FINRA_API_CLIENT_SECRET_ENV,
    FINRA_API_URL,
    FINRA_TOKEN_URL,
    FinraApiClient,
)
from factorlab.data.sources.cftc import (
    CFTC_TFF_URL_TEMPLATE,
    DEFAULT_TFF_CONTRACTS,
    DELAYED_TFF_RELEASES,
    FEDERAL_CLOSURES,
    CftcCotClient,
    cftc_positioning_features,
    parse_cftc_tff_table,
    tff_publication_dates,
)
from factorlab.data.sources.fred import (
    ALFRED_MACRO_SURPRISE_SERIES,
    US_MACRO_SERIES,
    FredClient,
    parse_alfred_vintages,
    yield_to_period_return,
)
from factorlab.data.sources.french import KenFrenchLibrary, parse_french_csv
from factorlab.data.sources.industries import (
    FF12_DEFINITIONS,
    SIC_DIVISIONS,
    parse_sic_definitions,
    sic_to_industry,
)
from factorlab.data.sources.jkp import (
    FACTORLAB_THEME_TO_JKP,
    JKP_RELEASES,
    JKP_THEMES,
    JkpClient,
    jkp_available_from,
    jkp_factor_momentum_prior,
    jkp_long_run_premia,
)
from factorlab.data.sources.massive import MASSIVE_API_KEY_ENV, MassiveClient, fetch_massive_prices
from factorlab.data.sources.openap import (
    FACTORLAB_THEME_TO_OPENAP,
    OPENAP_BASE_URL,
    OPENAP_RELEASES,
    OpenAssetPricingClient,
    openap_available_from,
    openap_factor_momentum_prior,
    openap_file_url,
    openap_long_run_premia,
    parse_openap_ls_wide,
    parse_openap_signal_doc,
)
from factorlab.data.sources.nasdaq100 import (
    NASDAQ100_MEMBERS,
    fetch_nasdaq100_universe,
    fetch_us_large_universe,
    nasdaq100_universe,
)
from factorlab.data.sources.sp500 import fetch_sp500_universe, read_sp500_tables, sp500_universe
from factorlab.data.sources.former_members import FORMER_MEMBER_SECTORS
from factorlab.data.sources.weights import SHARE_CLASSES, cap_weight_basis
from factorlab.data.sources.synthetic import (
    SyntheticMarket,
    SyntheticYahoo,
    eurozone_exchange_holidays,
    simulate_equity_market,
)
from factorlab.data.sources.tiingo import TIINGO_API_KEY_ENV, TiingoClient, fetch_tiingo_prices
from factorlab.data.sources.yahoo import (
    PRICE_COLUMNS,
    add_split_factor,
    fetch_yfinance_prices,
    split_event_table,
    yfinance_to_panel,
)
from factorlab.data.sources.yahoo_fundamentals import (
    YAHOO_BALANCE_CONCEPTS,
    YAHOO_CASHFLOW_CONCEPTS,
    YAHOO_FUNDAMENTAL_FIELDS,
    YAHOO_INCOME_CONCEPTS,
    fetch_yahoo_pit_fundamentals,
    shares_on_current_split_basis,
)
from factorlab.data.sources.sec_13f import (
    FUND_PANEL_COLUMNS,
    FundBooks,
    Sec13FClient,
    filing_deadline_13f,
    focused_managers,
    fund_asset_embeddings,
    fund_books,
    fund_embedding_panel,
    fund_ownership_panel,
    fund_ownership_table,
    parse_13f_set,
)
from factorlab.data.sources.sec_fails import (
    DEFAULT_FTD_DISSEMINATION_LAG_DAYS,
    FTD_PANEL_COLUMNS,
    SecFailsClient,
    estimate_ftd_borrow_bps,
    ftd_available_date,
    match_cusips,
    parse_fails_file,
    sec_fails_panel,
)
from factorlab.data.sources.sec_insiders import (
    INSIDER_PANEL_COLUMNS,
    SecInsiderClient,
    classify_insider_trades,
    insider_panel,
    insider_silence_events,
    join_insider_quarters,
    parse_insider_quarter,
)
from factorlab.data.sources.sec_prices import companies_of_cusips, company_prices, issuer_symbols

__all__ = [
    "SyntheticMarket",
    "SyntheticYahoo",
    "simulate_equity_market",
    "eurozone_exchange_holidays",
    "EcbClient",
    "EURO_MACRO_SERIES",
    "DataNotFoundError",
    "DataQuotaError",
    "DataSourceError",
    "delisting_aware_price_loader",
    "fetch_delisting_aware_prices",
    "FINNHUB_API_KEY_ENV",
    "FINNHUB_API_URL",
    "FINNHUB_PANEL_COLUMNS",
    "FinnhubClient",
    "finnhub_pit_panel",
    "parse_finnhub_earnings",
    "parse_finnhub_insider_sentiment",
    "parse_finnhub_recommendations",
    "DEFAULT_SHORT_INTEREST_LAG",
    "FINRA_CDN_URL",
    "FINRA_DISSEMINATION_LAG",
    "FINRA_SHORT_INTEREST_START",
    "FINRA_SHORT_PANEL_COLUMNS",
    "FINRA_SHORT_VOLUME_START",
    "FinraClient",
    "finra_settlement_dates",
    "finra_short_panel",
    "finra_symbol_to_ticker",
    "parse_finra_short_interest",
    "parse_finra_short_volume",
    "short_interest_available_date",
    "ticker_to_finra_symbol",
    "trace_finra_symbols",
    "check_finra_symbols",
    "us_exchange_holidays",
    "FINRA_API_CLIENT_ID_ENV",
    "FINRA_API_CLIENT_SECRET_ENV",
    "FINRA_API_URL",
    "FINRA_TOKEN_URL",
    "FinraApiClient",
    "MASSIVE_API_KEY_ENV",
    "MassiveClient",
    "fetch_massive_prices",
    "TIINGO_API_KEY_ENV",
    "TiingoClient",
    "fetch_tiingo_prices",
    "HttpClient",
    "DEFAULT_CONCEPTS",
    "EXTENDED_CONCEPTS",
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
    "FORMER_MEMBER_SECTORS",
    "SHARE_CLASSES",
    "cap_weight_basis",
    "market_cap",
    "FredClient",
    "US_MACRO_SERIES",
    "ALFRED_MACRO_SURPRISE_SERIES",
    "parse_alfred_vintages",
    "yield_to_period_return",
    "CFTC_TFF_URL_TEMPLATE",
    "DEFAULT_TFF_CONTRACTS",
    "DELAYED_TFF_RELEASES",
    "FEDERAL_CLOSURES",
    "tff_publication_dates",
    "CftcCotClient",
    "parse_cftc_tff_table",
    "cftc_positioning_features",
    "KenFrenchLibrary",
    "parse_french_csv",
    "JkpClient",
    "JKP_THEMES",
    "JKP_RELEASES",
    "FACTORLAB_THEME_TO_JKP",
    "jkp_available_from",
    "jkp_factor_momentum_prior",
    "jkp_long_run_premia",
    "OPENAP_BASE_URL",
    "OPENAP_RELEASES",
    "FACTORLAB_THEME_TO_OPENAP",
    "OpenAssetPricingClient",
    "openap_file_url",
    "openap_available_from",
    "openap_long_run_premia",
    "openap_factor_momentum_prior",
    "parse_openap_signal_doc",
    "parse_openap_ls_wide",
    "FF12_DEFINITIONS",
    "SIC_DIVISIONS",
    "parse_sic_definitions",
    "sic_to_industry",
    "NASDAQ100_MEMBERS",
    "fetch_nasdaq100_universe",
    "fetch_us_large_universe",
    "nasdaq100_universe",
    "fetch_sp500_universe",
    "read_sp500_tables",
    "sp500_universe",
    "PRICE_COLUMNS",
    "add_split_factor",
    "fetch_yfinance_prices",
    "split_event_table",
    "yfinance_to_panel",
    "YAHOO_BALANCE_CONCEPTS",
    "YAHOO_INCOME_CONCEPTS",
    "YAHOO_CASHFLOW_CONCEPTS",
    "YAHOO_FUNDAMENTAL_FIELDS",
    "shares_on_current_split_basis",
    "fetch_yahoo_pit_fundamentals",
    # SEC: insiders' trades, managers' holdings, CUSIPs, Fails-to-Deliver
    "FUND_PANEL_COLUMNS",
    "FTD_PANEL_COLUMNS",
    "DEFAULT_FTD_DISSEMINATION_LAG_DAYS",
    "FundBooks",
    "INSIDER_PANEL_COLUMNS",
    "Sec13FClient",
    "SecFailsClient",
    "SecInsiderClient",
    "classify_insider_trades",
    "estimate_ftd_borrow_bps",
    "filing_deadline_13f",
    "focused_managers",
    "ftd_available_date",
    "fund_asset_embeddings",
    "fund_books",
    "fund_embedding_panel",
    "fund_ownership_panel",
    "fund_ownership_table",
    "insider_panel",
    "insider_silence_events",
    "join_insider_quarters",
    "match_cusips",
    "parse_13f_set",
    "parse_fails_file",
    "parse_insider_quarter",
    "sec_fails_panel",
    # SEC: prices of all US companies, dead ones included
    "companies_of_cusips",
    "company_prices",
    "issuer_symbols",
]
