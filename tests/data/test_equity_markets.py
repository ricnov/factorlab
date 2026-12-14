"""Market definitions (US and Eurozone), the purchase tax, and the simulator's Eurozone features."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from factorlab.data import EUROZONE_LARGE_CAP, MARKETS, US_LARGE_CAP, EquityMarket, get_market
from factorlab.data.markets import EUROZONE_EXCHANGES
from factorlab.data.sources import SyntheticYahoo, eurozone_exchange_holidays, simulate_equity_market
from factorlab.data.sources.synthetic import SYNTHETIC_CASH_FUNDS, SYNTHETIC_ETFS, SYNTHETIC_FX, SYNTHETIC_RATES
from factorlab.portfolio.cost_models import FixedCommissionModel, TransactionTaxModel
from factorlab.portfolio.cost_models.market_impact import CompositeCostModel

# ---------------------------------------------------------------- definitions


def test_markets_are_found_by_key_and_alias():
    assert get_market(None) is US_LARGE_CAP and get_market("us") is US_LARGE_CAP and get_market(" USA ") is US_LARGE_CAP
    for name in ("eurozone", "Eurozone", "euro", "EMU", "euro area", "eu"):
        assert get_market(name) is EUROZONE_LARGE_CAP
    assert get_market(EUROZONE_LARGE_CAP) is EUROZONE_LARGE_CAP
    assert set(MARKETS) == {"us", "eurozone"}
    with pytest.raises(ValueError, match="Unknown market 'japan'"):
        get_market("japan")


def test_the_us_definition_is_what_the_example_always_used():
    us = US_LARGE_CAP
    assert len(us.tickers) == 20 and us.tickers[0] == "AAPL" and us.lead_ticker == "AAPL"
    assert us.benchmark == "SPY" and us.style_funds == ("SPY", "IWM", "VLUE", "MTUM", "USMV", "QUAL", "TLT")
    assert list(us.style_legs) == ["MKT_RF", "SMB", "HML", "MOM", "BAB", "QUAL", "TERM"]
    assert us.style_legs["SMB"] == ("IWM", "SPY") and us.style_legs["TERM"] == ("TLT", None)
    assert us.risk_free == "yahoo" and us.risk_free_ticker == "^IRX" and us.risk_free_floor == 0.0
    assert us.edgar and us.annual_filing_lag_days == 60 and us.interim_filing_lag_days == 60
    assert us.calendar_min_share is None and not us.transaction_tax and not us.fx_tickers
    assert us.currency == "USD" and us.country_of("AAPL") == "United States" and us.sector_of("JPM") == "Financials"
    assert us.members_as_of == ""                      # a hand-picked list, not an index composition


def test_the_eurozone_definition_is_complete_and_consistent():
    ez = EUROZONE_LARGE_CAP
    assert len(ez.tickers) == 50 == len(set(ez.tickers)) and ez.members_as_of == "2026-12-13"
    assert set(ez.sectors) == set(ez.names) == set(ez.tickers)
    suffixes = {t.rsplit(".", 1)[-1] for t in ez.tickers}
    assert suffixes == {"DE", "PA", "AS", "BR", "MC", "MI", "HE"} and suffixes <= set(EUROZONE_EXCHANGES)
    assert ez.currency == "EUR" and ez.currency_symbol == "€" and ez.lead_ticker in ez.tickers

    assert ez.benchmark == "EXW1.DE" and ez.style_legs["MKT_RF"] == ("EXW1.DE", None)
    assert list(ez.style_legs) == list(US_LARGE_CAP.style_legs)          # the same factor names in both markets
    assert ez.style_funds[0] == ez.benchmark and len(ez.style_funds) == len(set(ez.style_funds)) == 9
    assert ez.funds == (*ez.style_funds, "XEON.DE")
    # every fund and every stand-in the definition names exists in the offline simulator
    assert set(ez.style_funds) <= set(SYNTHETIC_ETFS) and ez.risk_free_fallback_fund in SYNTHETIC_CASH_FUNDS
    assert ez.risk_free_ticker in SYNTHETIC_RATES and set(ez.fx_tickers.values()) <= set(SYNTHETIC_FX)

    assert ez.risk_free == "ecb_estr" and ez.risk_free_floor is None     # negative euro rates are kept
    assert not ez.edgar and ez.annual_filing_lag_days == 120 and ez.interim_filing_lag_days == 90
    assert ez.calendar_min_share == 0.75
    assert set(ez.reporting_currency) <= set(ez.tickers) and set(ez.reporting_currency.values()) <= set(ez.fx_tickers)
    assert ez.reporting_currency_of("TTE.PA") == "USD" and ez.reporting_currency_of("SAP.DE") == "EUR"


def test_sector_country_and_exchange_come_from_the_definition():
    ez = EUROZONE_LARGE_CAP
    table = ez.classification(ez.tickers)
    assert list(table.columns) == ["sector", "country", "exchange"] and table.index.name == "ticker" and len(table) == 50
    assert not (table == "Unknown").any().any() and not (table == "").any().any()
    assert table.loc["ASML.AS"].tolist() == ["Tech", "Netherlands", "Euronext Amsterdam"]
    assert table.loc["ENEL.MI"].tolist() == ["Utilities", "Italy", "Borsa Italiana"]
    # the country is the one of the listing: Airbus counts as France and Ferrari as Italy, as in the index
    assert table["country"].value_counts().to_dict() == {
        "Germany": 16, "France": 16, "Netherlands": 5, "Italy": 5, "Spain": 4, "Belgium": 2, "Finland": 2,
    }
    assert table["sector"].nunique() == 10 and table["sector"].value_counts()["Financials"] == 13
    # a ticker outside the list: the exchange still tells the country, the sector is not guessed
    extra = ez.classification(["VOW3.DE", "XYZ"])
    assert extra.loc["VOW3.DE"].tolist() == ["Unknown", "Germany", "Xetra"]
    assert extra.loc["XYZ"].tolist() == ["Unknown", "Unknown", ""]


def test_purchase_taxes_follow_the_registered_office():
    ez = EUROZONE_LARGE_CAP
    assert ez.tax_rate_of("MC.PA") == 0.004 and ez.tax_rate_of("ENEL.MI") == 0.002 and ez.tax_rate_of("ITX.MC") == 0.002
    assert ez.tax_rate_of("SAP.DE") == 0.0 and ez.tax_rate_of("ASML.AS") == 0.0 and ez.tax_rate_of("NOT-LISTED") == 0.0
    # Dutch companies listed in Paris, Milan and Brussels pay none of the three taxes
    assert all(ez.tax_rate_of(t) == 0.0 for t in ("AIR.PA", "RACE.MI", "ARGX.BR", "PRX.AS"))
    taxed = {t.rsplit(".", 1)[-1] for t in ez.transaction_tax}
    assert taxed == {"PA", "MI", "MC"} and len(ez.transaction_tax) == 23 and set(ez.transaction_tax) <= set(ez.tickers)


def test_a_definition_is_checked_and_cannot_be_changed_by_accident():
    with pytest.raises(dataclasses.FrozenInstanceError):
        EUROZONE_LARGE_CAP.benchmark = "SPY"
    with pytest.raises(TypeError):
        EUROZONE_LARGE_CAP.sectors["ASML.AS"] = "Energy"
    with pytest.raises(ValueError, match="MKT_RF"):
        dataclasses.replace(US_LARGE_CAP, style_legs={"SMB": ("IWM", "SPY")})
    with pytest.raises(ValueError, match="risk_free must be"):
        dataclasses.replace(US_LARGE_CAP, risk_free="fred")
    with pytest.raises(ValueError, match="calendar_min_share"):
        dataclasses.replace(EUROZONE_LARGE_CAP, calendar_min_share=1.5)
    small = dataclasses.replace(EUROZONE_LARGE_CAP, key="ez-banks", tickers=("BNP.PA", "SAN.MC", "BNP.PA"))
    assert isinstance(small, EquityMarket) and small.tickers == ("BNP.PA", "SAN.MC")       # duplicates dropped, order kept
    assert small.describe()["n_tickers"] == 2 and small.describe()["key"] == "ez-banks"


# ---------------------------------------------------------------- purchase tax


def test_the_tax_is_charged_on_purchases_only_and_per_asset():
    tax = TransactionTaxModel({"MC.PA": 0.004, "ENEL.MI": 0.002})
    old = pd.Series({"MC.PA": 0.10, "ENEL.MI": 0.30, "SAP.DE": 0.60})
    new = pd.Series({"MC.PA": 0.40, "ENEL.MI": 0.10, "SAP.DE": 0.50})
    prices = pd.Series(1.0, index=old.index)
    # bought 30% of MC.PA at 0.4%; ENEL.MI and SAP.DE were sold: no tax
    assert tax.compute_cost(old, new, prices, 1_000_000.0) == pytest.approx(0.30 * 0.004 * 1_000_000.0)
    assert tax.compute_cost(new, old, prices, 1_000_000.0) == pytest.approx(0.20 * 0.002 * 1_000_000.0)
    assert tax.compute_cost(old, old, prices, 1_000_000.0) == 0.0
    # a new holding and a short position bought back are purchases too; an untaxed name costs nothing
    opened = tax.compute_cost(pd.Series(dtype=float), pd.Series({"ENEL.MI": 0.5, "SAP.DE": 0.5}), prices, 100.0)
    assert opened == pytest.approx(0.5 * 0.002 * 100.0)
    covered = tax.compute_cost(pd.Series({"MC.PA": -0.2}), pd.Series({"MC.PA": 0.0}), prices, 100.0)
    assert covered == pytest.approx(0.2 * 0.004 * 100.0)
    assert tax.compute_cost(pd.Series(dtype=float), pd.Series(dtype=float), prices, 100.0) == 0.0


def test_the_tax_default_rate_and_its_place_in_a_composite_cost():
    stamp = TransactionTaxModel(default_rate=0.005)                       # one rate for every asset, like UK stamp duty
    old, new = pd.Series({"A": 0.0, "B": 1.0}), pd.Series({"A": 1.0, "B": 0.0})
    assert stamp.compute_cost(old, new, pd.Series(dtype=float), 2_000.0) == pytest.approx(10.0)
    mixed = TransactionTaxModel({"A": 0.0}, default_rate=0.005)           # a listed zero is an exemption
    assert mixed.compute_cost(old, new, pd.Series(dtype=float), 2_000.0) == 0.0
    both = CompositeCostModel([FixedCommissionModel(rate=0.001), stamp])
    assert both.compute_cost(old, new, pd.Series(dtype=float), 2_000.0) == pytest.approx(2.0 * 0.001 * 2_000.0 + 10.0)
    with pytest.raises(ValueError, match=">= 0"):
        TransactionTaxModel({"A": -0.001})
    with pytest.raises(ValueError, match=">= 0"):
        TransactionTaxModel(default_rate=-0.001)


# ---------------------------------------------------------------- simulator


def test_exchange_holidays_fall_on_the_right_days():
    days = eurozone_exchange_holidays("2024-01-01", "2026-12-31")
    assert set(days) == {"DE", "MI", "HE"}
    milan, helsinki, frankfurt = (set(days[k]) for k in ("MI", "HE", "DE"))
    assert pd.Timestamp("2024-08-15") in milan and pd.Timestamp("2025-08-15") in milan
    assert pd.Timestamp("2024-08-15") not in helsinki | frankfurt
    assert pd.Timestamp("2024-05-09") in helsinki and pd.Timestamp("2025-05-29") in helsinki     # Ascension Day
    assert pd.Timestamp("2024-06-21") in helsinki and pd.Timestamp("2025-06-20") in helsinki     # Midsummer eve, a Friday
    assert pd.Timestamp("2025-01-06") in helsinki and pd.Timestamp("2024-12-06") in helsinki
    for year in (2024, 2025, 2026):                                                               # most exchanges shut
        assert {pd.Timestamp(f"{year}-12-24"), pd.Timestamp(f"{year}-12-31")} <= milan & helsinki & frankfurt


def test_a_closed_exchange_leaves_no_bar_and_the_next_bar_carries_the_move():
    tickers = ["ENEL.MI", "NOKIA.HE", "SAP.DE", "MC.PA", "ASML.AS"]
    kwargs = dict(start="2024-01-02", end="2025-01-10", seed=4, split_tickers={}, etfs=["EXW1.DE"])
    open_all = simulate_equity_market(tickers, **kwargs)
    ragged = simulate_equity_market(tickers, holidays=eurozone_exchange_holidays("2024-01-01", "2025-12-31"), **kwargs)
    close, full = ragged.prices["Close"], open_all.prices["Close"]

    assumption = pd.Timestamp("2024-08-15")
    assert np.isnan(close.loc[assumption, "ENEL.MI"]) and close.loc[assumption, ["NOKIA.HE", "SAP.DE", "MC.PA", "ASML.AS"]].notna().all()
    assert np.isnan(ragged.prices["Volume"].loc[assumption, "ENEL.MI"])
    christmas_eve = pd.Timestamp("2024-12-24")
    assert close.loc[christmas_eve, ["ENEL.MI", "NOKIA.HE", "SAP.DE", "EXW1.DE"]].isna().all()
    assert close.loc[christmas_eve, ["MC.PA", "ASML.AS"]].notna().all()
    assert np.isnan(close.loc[pd.Timestamp("2024-12-06"), "NOKIA.HE"]) and close.loc[pd.Timestamp("2024-12-06"), "ENEL.MI"] > 0

    # every bar that exists is the bar of the market without holidays: a closure removes bars, it moves no price
    assert close.isna().sum().to_dict() == {"ASML.AS": 0, "ENEL.MI": 3, "EXW1.DE": 2, "MC.PA": 0, "NOKIA.HE": 6, "SAP.DE": 2, "^IRX": 0}
    pd.testing.assert_frame_equal(close.where(close.notna()), full.where(close.notna()))
    after = close.index[close.index.get_loc(assumption) + 1]
    before = close.index[close.index.get_loc(assumption) - 1]
    two_day_move = close.loc[after, "ENEL.MI"] / close.loc[before, "ENEL.MI"]
    assert two_day_move == pytest.approx(full.loc[after, "ENEL.MI"] / full.loc[before, "ENEL.MI"])


def test_rates_currencies_and_the_cash_fund():
    market = simulate_equity_market(
        ["SAP.DE"], "2019-01-02", "2026-06-30", seed=2, split_tickers={}, etfs=["EXW1.DE", "XEON.DE"],
        rates=["^IRX", "EURO-SHORT-TERM-RATE"], fx=["EURUSD=X"],
    )
    close = market.prices["Close"]
    euro, bill = close["EURO-SHORT-TERM-RATE"], close["^IRX"]
    assert euro.between(-1.0, 6.0).all() and bill.between(0.05, 9.0).all()
    assert euro.diff().abs().max() < 0.25 and not np.allclose(euro, bill)
    assert close["EURUSD=X"].between(0.8, 1.5).all() and (market.prices["Volume"]["EURUSD=X"] == 0).all()

    # the cash fund earns one day of the rate each day: its return gives the rate back
    fund = market.prices["Adj Close"]["XEON.DE"]
    implied = ((1.0 + fund.pct_change()) ** 252.0 - 1.0) * 100.0
    np.testing.assert_allclose(implied.iloc[1:], euro.iloc[1:], atol=1e-9)

    with pytest.raises(ValueError, match="Unknown synthetic exchange rate"):
        simulate_equity_market(["SAP.DE"], "2024-01-02", "2024-06-28", fx=["EURJPY=X"])
    with pytest.raises(ValueError, match="Unknown synthetic ETF"):
        simulate_equity_market(["SAP.DE"], "2024-01-02", "2024-06-28", etfs=["NOPE.DE"])


def test_the_euro_rate_can_be_negative_and_the_us_series_are_unchanged():
    negative = [
        seed for seed in range(12)
        if (simulate_equity_market(["SAP.DE"], "2019-01-02", "2026-06-30", seed=seed, split_tickers={},
                                   rates=["EURO-SHORT-TERM-RATE"]).prices["Close"]["EURO-SHORT-TERM-RATE"] < 0).any()
    ]
    assert negative, "the simulated euro rate never went below zero on any of 12 seeds"

    # asking for the euro series as well changes nothing in what a US run sees
    us_only = simulate_equity_market(["AAPL", "MSFT"], "2023-01-02", "2024-06-28", seed=3, split_tickers={}, etfs=["SPY", "TLT"])
    with_euro = simulate_equity_market(
        ["AAPL", "MSFT"], "2023-01-02", "2024-06-28", seed=3, split_tickers={}, etfs=["SPY", "TLT", "EXW1.DE", "XEON.DE"],
        rates=["^IRX", "EURO-SHORT-TERM-RATE"], fx=["EURUSD=X"],
    )
    shared = with_euro.prices.loc[:, us_only.prices.columns]
    pd.testing.assert_frame_equal(shared, us_only.prices)
    assert "^IRX" in us_only.prices["Close"].columns                    # the bill is there by default, as before


def test_synthetic_yahoo_serves_the_eurozone_symbols():
    yahoo = SyntheticYahoo(seed=1, today="2026-06-30", split_tickers={})
    frame = yahoo.download(["ASML.AS", "EXW1.DE", "XEON.DE", "EURO-SHORT-TERM-RATE", "EURUSD=X"], start="2025-01-02")
    assert set(frame["Close"].columns) == {"ASML.AS", "EXW1.DE", "XEON.DE", "EURO-SHORT-TERM-RATE", "EURUSD=X"}
    assert frame["Close"].notna().all().all() and frame.index.max() == pd.Timestamp("2026-06-30")
    for symbol in ("EXW1.DE", "XEON.DE", "EURO-SHORT-TERM-RATE", "EURUSD=X"):      # only companies publish accounts
        assert yahoo.Ticker(symbol).quarterly_income_stmt.empty
    assert not yahoo.Ticker("ASML.AS").quarterly_income_stmt.empty
    gone = SyntheticYahoo(seed=1, today="2026-06-30", unavailable={"XEON.DE", "EURUSD=X"})
    left = gone.download(["ASML.AS", "XEON.DE", "EURUSD=X"], start="2025-01-02")
    assert set(left["Close"].columns) == {"ASML.AS"}
