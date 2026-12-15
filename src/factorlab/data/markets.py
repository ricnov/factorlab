"""
Equity market definitions: what a research pipeline needs to know about one market.

A pipeline written for US stocks hard-codes more than tickers: the benchmark
fund, the funds behind each style factor, where the risk-free rate comes from,
how long companies take to publish their accounts, which regulator holds the
filings, the currency of the price and of the accounts. :class:`EquityMarket`
gathers those facts so that the same code runs on another market.

Two definitions ship with the library:

* :data:`US_LARGE_CAP`: 20 large US companies, style funds against SPY, the
  13-week Treasury bill. It reproduces what the end-to-end example always did.
* :data:`EUROZONE_LARGE_CAP`: the 50 members of the EURO STOXX 50, each on its
  home exchange in euro, the iShares fund on that index as benchmark, euro-area
  and European style funds, and the euro short-term rate from the ECB.

Both stock lists are **the members on the date in** ``members_as_of``. A list
chosen today holds only companies that survived until today, so history built
on it is biased upwards; :func:`factorlab.data.universe.audit_survivorship`
says so on every run.

What differs in the euro area, and where it is handled:

* **Seven exchanges, five holiday calendars.** ``calendar_min_share`` makes a
  day a trading day when at least that share of the stocks traded. A stock
  whose exchange was closed that day simply has no bar.
* **Negative interest rates** from 2014 to 2022: ``risk_free_floor`` is
  ``None``, so the rate is never clipped at zero.
* **No SEC filings** (``edgar=False``) and **slower reporting**: four months
  for the annual report, three for the half-year report, and many companies
  publish no quarterly accounts at all.
* **Accounts in another currency** than the share price (``reporting_currency``),
  converted with ``fx_tickers``.
* **Taxes on share purchases** in France, Italy and Spain (``transaction_tax``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Tuple, Union

import pandas as pd

__all__ = [
    "EquityMarket",
    "US_LARGE_CAP",
    "US_SECTOR_LEADERS_50",
    "EUROZONE_LARGE_CAP",
    "EUROZONE_EXCHANGES",
    "MARKETS",
    "get_market",
]

#: Yahoo ticker suffix -> (exchange, country) for the euro-area exchanges.
EUROZONE_EXCHANGES: Mapping[str, Tuple[str, str]] = MappingProxyType(
    {
        "DE": ("Xetra", "Germany"),
        "PA": ("Euronext Paris", "France"),
        "AS": ("Euronext Amsterdam", "Netherlands"),
        "BR": ("Euronext Brussels", "Belgium"),
        "MC": ("Bolsa de Madrid", "Spain"),
        "MI": ("Borsa Italiana", "Italy"),
        "HE": ("Nasdaq Helsinki", "Finland"),
        "LS": ("Euronext Lisbon", "Portugal"),
        "IR": ("Euronext Dublin", "Ireland"),
        "VI": ("Wiener Boerse", "Austria"),
    }
)


def _frozen(mapping: Optional[Mapping]) -> Mapping:
    return MappingProxyType(dict(mapping or {}))


@dataclass(frozen=True)
class EquityMarket:
    """
    One equity market, as a research pipeline needs to see it.

    Parameters
    ----------
    key : str
        Short identifier, used on the command line and in cache and report file names.
    name, region : str
        Long name ("Eurozone large caps (EURO STOXX 50)") and the word used in titles ("Eurozone").
    currency, currency_symbol : str
        Currency of the share prices: ISO code and symbol.
    tickers : tuple of str
        Default stocks, as Yahoo Finance tickers.
    sectors, countries, names : mapping
        Ticker -> sector, country and company name. See :meth:`sector_of` and :meth:`country_of`
        for tickers that are not listed.
    benchmark, benchmark_label : str
        Ticker of the fund used as the market return, and how to call it in a chart.
    style_legs : mapping
        Style factor -> ``(long fund, short fund)``. The factor return is the long fund's return
        minus the short fund's; a short leg of ``None`` means minus the risk-free rate.
    risk_free : {"yahoo", "ecb_estr"}
        ``"yahoo"``: ``risk_free_ticker`` is a Yahoo series quoted as an annual yield in percent.
        ``"ecb_estr"``: the euro short-term rate from the ECB Data Portal; ``risk_free_ticker``
        is then only the name under which the offline simulator serves a stand-in.
    risk_free_fallback_fund : str, optional
        A fund that accrues the overnight rate. Its return gives the rate when the first
        source cannot be reached.
    risk_free_floor : float, optional
        Lower bound applied to the annual rate. ``None`` keeps negative rates.
    risk_free_default : float
        Annual rate assumed, with a warning, when no source answers.
    edgar : bool
        Whether the companies file with the US SEC, so EDGAR can supply fundamentals.
    annual_filing_lag_days, interim_filing_lag_days : int
        Days after a fiscal period ends before its accounts are taken as public, for
        annual and for interim (quarterly or half-year) statements from Yahoo.
    reporting_currency : mapping
        Ticker -> currency of the accounts, for companies that do not report in ``currency``.
    fx_tickers : mapping
        Currency -> Yahoo ticker quoting units of that currency per one unit of ``currency``.
    calendar_min_share : float, optional
        ``None``: the trading days are the days the benchmark fund has a price. A number:
        the days on which at least that share of the stocks have a price (for markets
        spread over several exchanges).
    transaction_tax : mapping
        Ticker -> tax rate on purchases (0.004 is 0.4%).
    short_borrow_rate : float
        Annual cost of borrowing a share to sell it short.
    members_as_of, members_source : str
        The date the default list was taken and where from.
    exchanges : mapping
        Ticker suffix -> ``(exchange, country)``.
    lead_ticker : str
        The stock used where an example needs a single name.
    """

    key: str
    name: str
    region: str
    currency: str
    currency_symbol: str
    tickers: Tuple[str, ...]
    benchmark: str
    benchmark_label: str
    style_legs: Mapping[str, Tuple[str, Optional[str]]]
    risk_free: str
    risk_free_ticker: str
    risk_free_label: str
    sectors: Mapping[str, str] = field(default_factory=dict)
    countries: Mapping[str, str] = field(default_factory=dict)
    names: Mapping[str, str] = field(default_factory=dict)
    risk_free_fallback_fund: Optional[str] = None
    risk_free_floor: Optional[float] = None
    risk_free_default: float = 0.02
    edgar: bool = False
    annual_filing_lag_days: int = 120
    interim_filing_lag_days: int = 90
    reporting_currency: Mapping[str, str] = field(default_factory=dict)
    fx_tickers: Mapping[str, str] = field(default_factory=dict)
    calendar_min_share: Optional[float] = None
    transaction_tax: Mapping[str, float] = field(default_factory=dict)
    short_borrow_rate: float = 0.0040
    members_as_of: str = ""
    members_source: str = ""
    exchanges: Mapping[str, Tuple[str, str]] = field(default_factory=dict)
    lead_ticker: str = ""

    def __post_init__(self) -> None:
        if self.risk_free not in ("yahoo", "ecb_estr"):
            raise ValueError("risk_free must be 'yahoo' or 'ecb_estr'.")
        if self.calendar_min_share is not None and not 0.0 < float(self.calendar_min_share) <= 1.0:
            raise ValueError("calendar_min_share must be in (0, 1] or None.")
        if "MKT_RF" not in self.style_legs:
            raise ValueError("style_legs needs a 'MKT_RF' entry (the benchmark fund against the risk-free rate).")
        object.__setattr__(self, "tickers", tuple(dict.fromkeys(self.tickers)))
        for name in ("style_legs", "sectors", "countries", "names", "reporting_currency", "fx_tickers",
                     "transaction_tax", "exchanges"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))

    # ------------------------------------------------------------------ funds
    @property
    def style_funds(self) -> Tuple[str, ...]:
        """The funds behind the market and style factors: the benchmark, then the legs in order."""
        ordered: List[str] = [self.benchmark]
        for long_leg, short_leg in self.style_legs.values():
            ordered.extend(t for t in (long_leg, short_leg) if t)
        return tuple(dict.fromkeys(ordered))

    @property
    def funds(self) -> Tuple[str, ...]:
        """Every fund the definition needs prices for: :attr:`style_funds` and the risk-free fallback fund."""
        extra = (self.risk_free_fallback_fund,) if self.risk_free_fallback_fund else ()
        return tuple(dict.fromkeys([*self.style_funds, *extra]))

    # ---------------------------------------------------------- classification
    def exchange_of(self, ticker: str) -> str:
        """Exchange of a ticker, from its Yahoo suffix ("" when the suffix is not known)."""
        suffix = str(ticker).rsplit(".", 1)[-1] if "." in str(ticker) else ""
        return self.exchanges.get(suffix, ("", ""))[0]

    def country_of(self, ticker: str) -> str:
        """Country of a ticker: the listed one, else the country of its exchange, else "Unknown"."""
        if ticker in self.countries:
            return self.countries[ticker]
        suffix = str(ticker).rsplit(".", 1)[-1] if "." in str(ticker) else ""
        if suffix in self.exchanges:
            return self.exchanges[suffix][1]
        return "United States" if self.key.startswith("us") else "Unknown"

    def sector_of(self, ticker: str) -> str:
        """Sector of a ticker ("Unknown" when it is not in the definition)."""
        return self.sectors.get(ticker, "Unknown")

    def classification(self, tickers: Iterable[str]) -> pd.DataFrame:
        """
        Sector, country and exchange of each ticker, indexed by ticker.

        These are today's labels. A company that changed sector or moved its listing carries
        the new label through its whole history.
        """
        names = list(dict.fromkeys(str(t) for t in tickers))
        return pd.DataFrame(
            {
                "sector": [self.sector_of(t) for t in names],
                "country": [self.country_of(t) for t in names],
                "exchange": [self.exchange_of(t) for t in names],
            },
            index=pd.Index(names, name="ticker"),
        )

    def tax_rate_of(self, ticker: str) -> float:
        """Tax rate on purchases of a ticker (0.0 when none applies or the ticker is not listed)."""
        return float(self.transaction_tax.get(ticker, 0.0))

    def reporting_currency_of(self, ticker: str) -> str:
        """Currency a company's accounts are stated in (the market's currency unless listed)."""
        return self.reporting_currency.get(ticker, self.currency)

    def describe(self) -> Dict[str, object]:
        """A small, JSON-friendly summary for reports and cache keys."""
        return {
            "key": self.key, "name": self.name, "currency": self.currency, "benchmark": self.benchmark,
            "n_tickers": len(self.tickers), "members_as_of": self.members_as_of,
            "members_source": self.members_source, "risk_free": self.risk_free_label,
        }


# --------------------------------------------------------------------------- United States

_US_SECTORS: Dict[str, str] = {
    "AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech",
    "JPM": "Financials", "GS": "Financials", "BAC": "Financials",
    "UNH": "HealthCare", "JNJ": "HealthCare", "LLY": "HealthCare",
    "AMZN": "ConsDisc", "HD": "ConsDisc",
    "PG": "ConsStaples", "KO": "ConsStaples",
    "CAT": "Industrials", "HON": "Industrials",
    "XOM": "Energy", "CVX": "Energy",
    "GOOGL": "CommSvcs", "META": "CommSvcs",
    "NEE": "Utilities",
}

US_LARGE_CAP = EquityMarket(
    key="us",
    name="US large caps",
    region="US",
    currency="USD",
    currency_symbol="$",
    tickers=(
        "AAPL", "MSFT", "NVDA",          # Information Technology
        "JPM", "GS", "BAC",              # Financials
        "UNH", "JNJ", "LLY",             # Health Care
        "AMZN", "HD", "PG", "KO",        # Consumer Discretionary & Staples
        "CAT", "HON",                    # Industrials
        "XOM", "CVX",                    # Energy
        "GOOGL", "META",                 # Communication Services
        "NEE",                           # Utilities
    ),
    sectors=_US_SECTORS,
    benchmark="SPY",
    benchmark_label="SPY",
    style_legs={
        "MKT_RF": ("SPY", None),         # US large-cap market over the bill rate
        "SMB": ("IWM", "SPY"),           # Russell 2000 minus S&P 500
        "HML": ("VLUE", "SPY"),          # MSCI USA Value minus S&P 500
        "MOM": ("MTUM", "SPY"),          # MSCI USA Momentum minus S&P 500
        "BAB": ("USMV", "SPY"),          # MSCI USA Minimum Volatility minus S&P 500
        "QUAL": ("QUAL", "SPY"),         # MSCI USA Quality minus S&P 500
        "TERM": ("TLT", None),           # 20+ year Treasuries over the bill rate
    },
    risk_free="yahoo",
    risk_free_ticker="^IRX",
    risk_free_label="13-week US Treasury bill (^IRX)",
    risk_free_floor=0.0,
    risk_free_default=0.04,
    edgar=True,
    annual_filing_lag_days=60,
    interim_filing_lag_days=60,
    short_borrow_rate=0.0040,
    members_source="20 large US companies picked by hand across sectors",
    lead_ticker="AAPL",
)


_US_50_MEMBERS: Tuple[Tuple[str, str, str], ...] = (
    # Information Technology (8)
    ("AAPL", "Apple", "Tech"),
    ("MSFT", "Microsoft", "Tech"),
    ("NVDA", "NVIDIA", "Tech"),
    ("AVGO", "Broadcom", "Tech"),
    ("ORCL", "Oracle", "Tech"),
    ("CRM", "Salesforce", "Tech"),
    ("ADBE", "Adobe", "Tech"),
    ("TXN", "Texas Instruments", "Tech"),
    # Financials (7)
    ("JPM", "JPMorgan Chase", "Financials"),
    ("GS", "Goldman Sachs", "Financials"),
    ("BAC", "Bank of America", "Financials"),
    ("BRK-B", "Berkshire Hathaway", "Financials"),
    ("MS", "Morgan Stanley", "Financials"),
    ("BLK", "BlackRock", "Financials"),
    ("SPGI", "S&P Global", "Financials"),
    # Health Care (6)
    ("UNH", "UnitedHealth Group", "HealthCare"),
    ("JNJ", "Johnson & Johnson", "HealthCare"),
    ("LLY", "Eli Lilly", "HealthCare"),
    ("ABBV", "AbbVie", "HealthCare"),
    ("MRK", "Merck & Co.", "HealthCare"),
    ("TMO", "Thermo Fisher Scientific", "HealthCare"),
    # Consumer Discretionary (5)
    ("AMZN", "Amazon.com", "ConsDisc"),
    ("HD", "Home Depot", "ConsDisc"),
    ("MCD", "McDonald's", "ConsDisc"),
    ("LOW", "Lowe's", "ConsDisc"),
    ("NKE", "Nike", "ConsDisc"),
    # Consumer Staples (5)
    ("PG", "Procter & Gamble", "ConsStaples"),
    ("KO", "Coca-Cola", "ConsStaples"),
    ("PEP", "PepsiCo", "ConsStaples"),
    ("COST", "Costco Wholesale", "ConsStaples"),
    ("WMT", "Walmart", "ConsStaples"),
    # Industrials (5)
    ("CAT", "Caterpillar", "Industrials"),
    ("HON", "Honeywell", "Industrials"),
    ("GE", "GE Aerospace", "Industrials"),
    ("UNP", "Union Pacific", "Industrials"),
    ("DE", "Deere & Co.", "Industrials"),
    # Energy (4)
    ("XOM", "Exxon Mobil", "Energy"),
    ("CVX", "Chevron", "Energy"),
    ("COP", "ConocoPhillips", "Energy"),
    ("SLB", "SLB", "Energy"),
    # Communication Services (4)
    ("GOOGL", "Alphabet", "CommSvcs"),
    ("META", "Meta Platforms", "CommSvcs"),
    ("NFLX", "Netflix", "CommSvcs"),
    ("DIS", "Walt Disney", "CommSvcs"),
    # Utilities (2)
    ("NEE", "NextEra Energy", "Utilities"),
    ("DUK", "Duke Energy", "Utilities"),
    # Materials (2)
    ("LIN", "Linde", "Materials"),
    ("SHW", "Sherwin-Williams", "Materials"),
    # Real Estate (2)
    ("PLD", "Prologis", "RealEstate"),
    ("AMT", "American Tower", "RealEstate"),
)

US_SECTOR_LEADERS_50 = EquityMarket(
    key="us_50",
    name="US sector leaders (50 large caps across 11 GICS sectors)",
    region="US",
    currency="USD",
    currency_symbol="$",
    tickers=tuple(t for t, _, _ in _US_50_MEMBERS),
    sectors={t: s for t, _, s in _US_50_MEMBERS},
    names={t: n for t, n, _ in _US_50_MEMBERS},
    benchmark="SPY",
    benchmark_label="SPY",
    style_legs=dict(US_LARGE_CAP.style_legs),
    risk_free="yahoo",
    risk_free_ticker="^IRX",
    risk_free_label="13-week US Treasury bill (^IRX)",
    risk_free_floor=0.0,
    risk_free_default=0.04,
    edgar=True,
    annual_filing_lag_days=60,
    interim_filing_lag_days=60,
    short_borrow_rate=0.0040,
    members_as_of="2026-12-14",
    members_source="50 liquid US large-cap sector leaders across all 11 GICS sectors",
    lead_ticker="AAPL",
)


# --------------------------------------------------------------------------- Eurozone

# EURO STOXX 50 members with sector, as listed in the English Wikipedia article "EURO STOXX 50"
# on 13 December 2026. Every ticker was checked against Yahoo Finance on that day: all 50 trade in
# euro on the exchange named by the suffix. (ticker, company, sector)
_EUROZONE_MEMBERS: Tuple[Tuple[str, str, str], ...] = (
    ("ADS.DE", "Adidas", "ConsDisc"),
    ("ADYEN.AS", "Adyen", "Financials"),
    ("AD.AS", "Ahold Delhaize", "ConsStaples"),
    ("AI.PA", "Air Liquide", "Materials"),
    ("AIR.PA", "Airbus", "Industrials"),
    ("ALV.DE", "Allianz", "Financials"),
    ("ABI.BR", "Anheuser-Busch InBev", "ConsStaples"),
    ("ARGX.BR", "argenx", "HealthCare"),
    ("ASML.AS", "ASML Holding", "Tech"),
    ("CS.PA", "AXA", "Financials"),
    ("BAS.DE", "BASF", "Materials"),
    ("BAYN.DE", "Bayer", "HealthCare"),
    ("BBVA.MC", "BBVA", "Financials"),
    ("SAN.MC", "Banco Santander", "Financials"),
    ("BMW.DE", "BMW", "ConsDisc"),
    ("BNP.PA", "BNP Paribas", "Financials"),
    ("BN.PA", "Danone", "ConsStaples"),
    ("DBK.DE", "Deutsche Bank", "Financials"),
    ("DB1.DE", "Deutsche Boerse", "Financials"),
    ("DHL.DE", "DHL Group", "Industrials"),
    ("DTE.DE", "Deutsche Telekom", "CommSvcs"),
    ("ENEL.MI", "Enel", "Utilities"),
    ("ENGI.PA", "Engie", "Utilities"),
    ("ENI.MI", "Eni", "Energy"),
    ("EL.PA", "EssilorLuxottica", "HealthCare"),
    ("RACE.MI", "Ferrari", "ConsDisc"),
    ("RMS.PA", "Hermes", "ConsDisc"),
    ("IBE.MC", "Iberdrola", "Utilities"),
    ("ITX.MC", "Inditex", "ConsDisc"),
    ("IFX.DE", "Infineon Technologies", "Tech"),
    ("INGA.AS", "ING Group", "Financials"),
    ("ISP.MI", "Intesa Sanpaolo", "Financials"),
    ("OR.PA", "L'Oreal", "ConsStaples"),
    ("MC.PA", "LVMH", "ConsDisc"),
    ("MBG.DE", "Mercedes-Benz Group", "ConsDisc"),
    ("MUV2.DE", "Munich Re", "Financials"),
    ("NOKIA.HE", "Nokia", "Tech"),
    ("NDA-FI.HE", "Nordea", "Financials"),
    ("PRX.AS", "Prosus", "ConsDisc"),
    ("RHM.DE", "Rheinmetall", "Industrials"),
    ("SAF.PA", "Safran", "Industrials"),
    ("SGO.PA", "Saint-Gobain", "Industrials"),
    ("SAN.PA", "Sanofi", "HealthCare"),
    ("SAP.DE", "SAP", "Tech"),
    ("SU.PA", "Schneider Electric", "Industrials"),
    ("SIE.DE", "Siemens", "Industrials"),
    ("ENR.DE", "Siemens Energy", "Industrials"),
    ("TTE.PA", "TotalEnergies", "Energy"),
    ("DG.PA", "Vinci", "Industrials"),
    ("UCG.MI", "UniCredit", "Financials"),
)

# Taxes on share purchases, by the company's registered office (not its listing), as in force in
# December 2026. France: 0.4% since April 2025 for French companies above EUR 1 billion. Italy: 0.2%
# on regulated markets since January 2026 (the 2027 budget bill proposes 0.4%). Spain: 0.2% for
# Spanish companies above EUR 1 billion. Airbus, Ferrari, argenx and Prosus are Dutch companies
# listed elsewhere, so none of the three taxes applies to them. Rates change with each budget law:
# check them before relying on the cost figures.
_FRENCH_TAX, _ITALIAN_TAX, _SPANISH_TAX = 0.004, 0.002, 0.002
_EUROZONE_TAX: Dict[str, float] = {
    **{t: _FRENCH_TAX for t in ("AI.PA", "CS.PA", "BNP.PA", "BN.PA", "ENGI.PA", "EL.PA", "RMS.PA", "OR.PA", "MC.PA",
                                "SAF.PA", "SGO.PA", "SAN.PA", "SU.PA", "TTE.PA", "DG.PA")},
    **{t: _ITALIAN_TAX for t in ("ENEL.MI", "ENI.MI", "ISP.MI", "UCG.MI")},
    **{t: _SPANISH_TAX for t in ("BBVA.MC", "SAN.MC", "IBE.MC", "ITX.MC")},
}

EUROZONE_LARGE_CAP = EquityMarket(
    key="eurozone",
    name="Eurozone large caps (EURO STOXX 50)",
    region="Eurozone",
    currency="EUR",
    currency_symbol="€",
    tickers=tuple(t for t, _, _ in _EUROZONE_MEMBERS),
    sectors={t: s for t, _, s in _EUROZONE_MEMBERS},
    names={t: n for t, n, _ in _EUROZONE_MEMBERS},
    benchmark="EXW1.DE",
    benchmark_label="EURO STOXX 50",
    style_legs={
        "MKT_RF": ("EXW1.DE", None),          # iShares Core EURO STOXX 50 (DE) over the euro short-term rate
        "SMB": ("SXRJ.DE", "SXR7.DE"),        # MSCI EMU Small Cap minus MSCI EMU
        # No euro-area value, momentum, quality or low-volatility fund has a long, liquid history on
        # Yahoo. These four are the MSCI Europe factor funds against the MSCI Europe fund: both legs
        # hold the same region (the UK and Switzerland included), so the spread is a style return
        # with no country bet, but it is a European style return, not a euro-area one.
        "HML": ("CEMS.DE", "EUNK.DE"),        # MSCI Europe Value Factor minus MSCI Europe
        "MOM": ("CEMR.DE", "EUNK.DE"),        # MSCI Europe Momentum Factor minus MSCI Europe
        "BAB": ("EUN0.DE", "EUNK.DE"),        # MSCI Europe Minimum Volatility minus MSCI Europe
        "QUAL": ("CEMQ.DE", "EUNK.DE"),       # MSCI Europe Quality Factor minus MSCI Europe
        "TERM": ("IBCL.DE", None),            # euro government bonds 15-30 years over the short-term rate
    },
    risk_free="ecb_estr",
    risk_free_ticker="EURO-SHORT-TERM-RATE",
    risk_free_label="euro short-term rate (ECB)",
    risk_free_fallback_fund="XEON.DE",        # Xtrackers II EUR Overnight Rate Swap
    risk_free_floor=None,                     # euro rates were negative from 2014 to 2022
    risk_free_default=0.02,
    edgar=False,
    annual_filing_lag_days=120,               # EU Transparency Directive: annual report within four months
    interim_filing_lag_days=90,               # half-year report within three months
    # Accounts stated in US dollars (Yahoo's financialCurrency, checked 13 December 2026).
    reporting_currency={"ABI.BR": "USD", "ARGX.BR": "USD", "PRX.AS": "USD", "TTE.PA": "USD"},
    fx_tickers={
        "USD": "EURUSD=X",
        "GBP": "EURGBP=X",
        "CHF": "EURCHF=X",
        "DKK": "EURDKK=X",
        "SEK": "EURSEK=X",
        "NOK": "EURNOK=X",
        "CAD": "EURCAD=X",
    },
    calendar_min_share=0.75,
    transaction_tax=_EUROZONE_TAX,
    short_borrow_rate=0.0040,
    members_as_of="2026-12-13",
    members_source="EURO STOXX 50 members listed in the English Wikipedia article on 13 December 2026",
    exchanges=EUROZONE_EXCHANGES,
    lead_ticker="ASML.AS",
)

#: The primary markets known by key.
MARKETS: Mapping[str, EquityMarket] = MappingProxyType({m.key: m for m in (US_LARGE_CAP, EUROZONE_LARGE_CAP)})


def get_market(market: Union[str, EquityMarket, None]) -> EquityMarket:
    """Resolve a key ("us", "us_50", "eurozone"), pass a definition through, and default to the US."""
    if market is None:
        return US_LARGE_CAP
    if isinstance(market, EquityMarket):
        return market
    key = str(market).strip().lower()
    if key in {"us_50", "us50", "us_sector_leaders_50"}:
        return US_SECTOR_LEADERS_50
    aliases = {"usa": "us", "united states": "us", "euro": "eurozone", "eu": "eurozone", "emu": "eurozone", "euro area": "eurozone"}
    key = aliases.get(key, key)
    if key not in MARKETS:
        raise ValueError(f"Unknown market {market!r}; available: {sorted(MARKETS)}.")
    return MARKETS[key]
