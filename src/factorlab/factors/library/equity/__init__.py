"""
Equity factors: characteristics of single stocks from prices, volumes, financial statements and SEC filings.

The other families of the library work asset by asset on any market. The factors here are specific to
equities: most need a cross-section (industry averages, peer groups, ranks across the universe) or
point-in-time fundamentals, so they are computed on dense ``dates x assets`` arrays.

>>> from factorlab.factors.library.equity import compute_equity_factors, equity_factor_table
>>> equity_factor_table()[["theme", "origin", "sign", "speed", "reference"]]
>>> factors = compute_equity_factors(panel, universe_col="in_universe", oriented=True)
"""
from factorlab.factors.library.equity._wide import PanelView
from factorlab.factors.library.equity.catalog import EQUITY_FACTORS, HOLDING_BARS, EquityFactorSpec, equity_factor_table
from factorlab.factors.library.equity.events import earnings_announcement_flags
from factorlab.factors.library.equity.factor import EquityCharacteristic, available_equity_factors, compute_equity_factors
from factorlab.factors.library.equity.filings import (
    RED_FLAG_FORMS, RED_FLAG_ITEMS, SEC_PANEL_COLUMNS, STRUCTURE_COLUMNS, as_of_filing, filing_structure, red_flag_filings,
    sec_filing_panel,
)
from factorlab.factors.library.equity.simulate import simulate_equity_panel

__all__ = [
    "PanelView",
    "EQUITY_FACTORS",
    "HOLDING_BARS",
    "EquityFactorSpec",
    "equity_factor_table",
    "EquityCharacteristic",
    "available_equity_factors",
    "compute_equity_factors",
    "earnings_announcement_flags",
    "filing_structure",
    "red_flag_filings",
    "as_of_filing",
    "sec_filing_panel",
    "simulate_equity_panel",
    "SEC_PANEL_COLUMNS",
    "STRUCTURE_COLUMNS",
    "RED_FLAG_ITEMS",
    "RED_FLAG_FORMS",
]
