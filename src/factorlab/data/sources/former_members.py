"""
Sectors of companies that have left the S&P 500 since 2021.

The list of members on Wikipedia gives a sector only for the companies of today. A research panel that keeps the
companies that left (bought, merged, too small) would know them as "Unknown", and that label tells every past date who
was going to leave. The table fills the gap with the GICS sector of the company when it left.
"""

from __future__ import annotations

from typing import Dict

__all__ = ["FORMER_MEMBER_SECTORS"]

_BY_SECTOR: Dict[str, str] = {
    "Communication Services": "ATVI DISCA DISCK DISH EA IPG LUMN MTCH TWTR VSNT WBD",
    "Consumer Discretionary": "AAP BBWI BWA CZR ETSY GPS HBI KMX LEG LKQ MHK NWL PENN POOL PVH TIF UA UAA VFC WHR",
    "Consumer Staples": "CAG CPB K KVUE LW TAP WBA",
    "Energy": "CTRA CXO FTI HES HFC MRO NOV PXD",
    "Financials": "CMA DFS FI FRC LNC MKTX PBCT SBNY SIVB UNM WLTW WU ZION",
    "Health Care": "ABMD ALXN BIO CERN CTLT HOLX MOH OGN PRGO TECH TFX VAR XRAY",
    "Industrials": "AAL ALK AMTM BLDR DAY FBHS FLS INFO KSU MBC NLSN PAYC RHI",
    "Information Technology": "ANSS CTXS DXC ENPH EPAM FLIR IPGP JNPR MXIM QRVO SEDG VNT XLNX XRX",
    "Materials": "CE CTVA EMN FMC MOS SEE SOLS",
    "Real Estate": "ARE AVB DRE SLG VNO",
    "Utilities": "AES",
}

#: Ticker -> GICS sector of the companies that left the index between 2021 and December 2026.
FORMER_MEMBER_SECTORS: Dict[str, str] = {ticker: sector for sector, tickers in _BY_SECTOR.items() for ticker in tickers.split()}
