"""Fees, taxes, trading days, price steps and the holdings file of the private account."""
import numpy as np
import pandas as pd
import pytest

from factorlab.data.markets import EUROZONE_LARGE_CAP
from factorlab.portfolio.account import (
    FINECO_PLANS,
    GainsTax,
    OrderFee,
    PurchaseTaxes,
    dividend_drag,
    dividend_tax,
    fee_group_of,
    fineco_fees,
    last_completed_session,
    limit_price,
    price_tick,
    read_holdings,
    sessions_between,
    split_suspects,
)
from factorlab.portfolio.account.holdings import parse_number, shares_after_split


# -- the broker
@pytest.mark.parametrize(
    "plan, ticker, is_etf, value, expected",
    [
        ("standard", "ENEL.MI", False, 5000.0, 19.0),
        ("standard", "VUAA.MI", True, 5000.0, 19.0),
        ("standard", "SAP.DE", False, 5000.0, 19.0),
        ("standard", "MC.PA", False, 5000.0, 19.0),
        ("under30", "ENEL.MI", False, 5000.0, 2.95),
        ("under30", "MC.PA", False, 5000.0, 9.95),
        ("under30", "BNKE.PA", True, 5000.0, 2.95),
        ("under30", "SAN.MC", False, 8000.0, 15.2),
        ("trading", "ENEL.MI", False, 1000.0, 2.95),
        ("trading", "ENEL.MI", False, 5000.0, 9.5),
        ("trading", "ENEL.MI", False, 50000.0, 19.0),
        ("trading", "ASML.AS", False, 1000.0, 9.95),
    ],
)
def test_commission_of_the_bank_sheet(plan, ticker, is_etf, value, expected):
    assert fineco_fees(plan).commission(ticker, value, is_etf=is_etf) == pytest.approx(expected)


def test_dollar_fee_is_paid_in_euro():
    fees = fineco_fees("standard")
    assert fees.commission("AAPL", 3000.0, spot=1.10) == pytest.approx(12.95 / 1.10)
    # A percentage fee with a maximum in euro does not depend on the exchange rate
    assert fineco_fees("trading").commission("AAPL", 3000.0, spot=1.10) == pytest.approx(5.70)


def test_currency_spread_both_ways():
    fees = fineco_fees("band4")
    assert fees.fx_rate("EUR") == 0.0
    # 1,000 dollars cost 1000 / (1.10 - 0.0033) euro instead of 1000 / 1.10
    assert 1.0 + fees.fx_rate("USD", 1.10, buy=True) == pytest.approx((1000 / 1.0967) / (1000 / 1.10))
    assert 1.0 - fees.fx_rate("USD", 1.10, buy=False) == pytest.approx((1000 / 1.1033) / (1000 / 1.10))
    with pytest.raises(ValueError):
        fees.fx_rate("USD", 0.0)


def test_free_etf_purchase_pays_on_the_sale():
    fees = fineco_fees("standard", free_etf_buys=["vuaa.mi"])
    assert fees.commission("VUAA.MI", 5000.0, is_etf=True, buy=True) == 0.0
    assert fees.commission("VUAA.MI", 5000.0, is_etf=True, buy=False) == 19.0
    assert fees.commission("VUAA.MI", 0.0, is_etf=True, buy=False) == 0.0


def test_plans_and_errors():
    assert set(FINECO_PLANS) == {"standard", "band2", "band3", "band4", "under30", "trading"}
    with pytest.raises(ValueError, match="Unknown Fineco plan"):
        fineco_fees("gold")
    with pytest.raises(ValueError, match="Multicurrency"):
        fineco_fees("trading").with_multicurrency()
    with pytest.raises(ValueError):
        OrderFee(minimum=5.0, maximum=1.0)
    assert fee_group_of("XYZ.L") == "phone"
    assert fineco_fees("standard").describe()["fees"]["us"]["currency"] == "USD"


# -- taxes
def test_italian_purchase_tax_doubles_in_2027():
    taxes = PurchaseTaxes.of_market(EUROZONE_LARGE_CAP)
    assert taxes.rate("ENEL.MI", "2026-12-31") == pytest.approx(0.002)
    assert taxes.rate("ENEL.MI", "2027-01-01") == pytest.approx(0.004)
    assert taxes.rate("SAP.DE", "2027-01-01") == 0.0
    changes = taxes.next_change("2026-12-20")
    assert ("Italy", pd.Timestamp("2027-01-01"), 0.002, 0.004) in changes
    assert taxes.next_change("2026-06-01") == []


def test_dividend_tax_is_charged_twice():
    # 100 of dividends of a US share: 15 withheld there, 26% of the remaining 85 in Italy
    assert 100 * (1 - dividend_tax("United States")) == pytest.approx(85 * 0.74)
    assert dividend_drag(0.0, "United States", 0.012, 0.15, 0.0007) < 0.0
    assert dividend_drag(0.04, "Italy") == pytest.approx(0.04 * dividend_tax("Italy"))


def test_gains_tax_on_average_cost_and_loss_rules():
    book = GainsTax()
    book.buy("A", 10, 1000.0)
    book.buy("A", 10, 1400.0)
    assert book.average_cost("A") == pytest.approx(120.0)
    assert book.sell("A", 5, 700.0, 2026) == pytest.approx(0.26 * 100.0)
    book.buy("B", 1, 500.0)
    assert book.sell("B", 1, 300.0, 2026) == 0.0
    # Gains of funds cannot use losses in Italy, gains of shares can
    book.buy("F", 1, 100.0)
    assert book.sell("F", 1, 150.0, 2027, is_fund=True) == pytest.approx(13.0)
    assert book.available_losses(2027) == pytest.approx(200.0)
    assert book.sell("A", 5, 850.0, 2027) == pytest.approx(0.26 * 50.0)
    assert book.available_losses(2027) == 0.0


def test_losses_expire_after_four_years():
    book = GainsTax()
    book.buy("B", 1, 500.0)
    book.sell("B", 1, 300.0, 2022)
    assert book.available_losses(2026) == 200.0
    assert book.available_losses(2027) == 0.0


def test_gains_tax_survives_split_and_json():
    book = GainsTax()
    book.buy("A", 10, 1000.0)
    book.split("A", 4)
    again = GainsTax.from_dict(book.to_dict())
    assert again.average_cost("A") == pytest.approx(25.0)
    assert again.shares["A"] == 40


# -- trading days and price steps
def test_last_completed_session():
    # Saturday morning in Rome: Friday in both markets
    assert last_completed_session("us", "2026-12-19 10:00") == pd.Timestamp("2026-12-18")
    # Night in Rome while New York has just closed, given with its time zone
    night = pd.Timestamp("2026-12-15 23:30", tz="Europe/Rome")
    assert last_completed_session("us", night) == pd.Timestamp("2026-12-15")
    late = pd.Timestamp("2026-12-16 00:30", tz="Europe/Rome")
    assert last_completed_session("us", late) == pd.Timestamp("2026-12-15")
    # New York still trading: the day before
    assert last_completed_session("us", pd.Timestamp("2026-12-15 21:00", tz="Europe/Rome")) == pd.Timestamp("2026-12-14")
    assert last_completed_session("eurozone", pd.Timestamp("2026-12-15 18:30", tz="Europe/Rome")) == pd.Timestamp("2026-12-15")
    # Christmas and Boxing Day in Europe, Christmas in the US
    assert last_completed_session("eurozone", pd.Timestamp("2025-12-26 20:00", tz="Europe/Rome")) == pd.Timestamp("2025-12-24")
    assert last_completed_session("us", pd.Timestamp("2025-12-26 23:00", tz="Europe/Rome")) == pd.Timestamp("2025-12-26")


def test_sessions_between_counts_trading_days():
    assert sessions_between("us", "2026-07-02", "2026-07-06") == 1      # 3 July observed, then the weekend
    assert sessions_between("eurozone", "2026-04-02", "2026-04-07") == 1  # Easter
    assert sessions_between("us", "2026-07-06", "2026-07-06") == 0


@pytest.mark.parametrize("close", [0.057, 0.33, 0.97, 1.93, 7.334, 19.99, 48.7, 87.0, 133.18, 244.45, 731.5, 1265.99, 3990.0])
def test_limit_price_is_on_a_step_and_never_tighter(close):
    for buy in (True, False):
        limit = limit_price(close, buy, 0.01)
        raw = close * (1.01 if buy else 0.99)
        assert (limit >= raw - 1e-9) if buy else (limit <= raw + 1e-9)
        tick = price_tick(raw)
        assert abs(limit / tick - round(limit / tick)) < 1e-6
        assert abs(limit - raw) <= tick + 1e-9
    assert limit_price(100.0, True, 0.01, us=True) == pytest.approx(101.0)


# -- the holdings file
def write(tmp_path, text):
    path = tmp_path / "h.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_holdings_plain_and_italian(tmp_path):
    plain = read_holdings(write(tmp_path, "ticker,shares,avg_cost\n# note\nAAPL,5,150.5\nenel.mi,100,\nAAPL,5,170.5\nCASH,1234.56\nCASH.USD,50\n"))
    assert plain.shares.to_dict() == {"AAPL": 10.0, "ENEL.MI": 100.0}
    assert plain.avg_cost["AAPL"] == pytest.approx(160.5)
    assert np.isnan(plain.avg_cost["ENEL.MI"])
    assert plain.cash == {"EUR": 1234.56, "USD": 50.0}
    italian = read_holdings(write(tmp_path, "Titolo;Quantità;PMC\nENEL.MI;1.000;7,125\nLIQUIDITÀ;12.345,67\n"))
    assert italian.shares["ENEL.MI"] == 1000.0
    assert italian.avg_cost["ENEL.MI"] == pytest.approx(7.125)
    assert italian.cash["EUR"] == pytest.approx(12345.67)


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("AAPL,5\n", "first line"),
        ("ticker,shares\nAAPL,-5\n", "long only"),
        ("ticker,shares\nAAPL,1\nMSFT,x\n", "MSFT"),
        # a decimal comma in a file with commas splits the number
        ("ticker,shares\nAAPL,1,234\n", "more values than columns"),
        ("ticker,shares,avg_cost\nENEL.MI,1000,100,50\n", "more values than columns"),
        ("ticker,shares,avg_cost\nENEL.MI,10,7.1\nCASH,1500,75\n", "one amount"),
        ("ticker,shares,avg_cost\nCASH,1.500,00\n", "1500 or 1.5"),
        # a point that may stand for thousands
        ("ticker,shares\nENEL.MI,1.000\n", "1000 or 1"),
        ("ticker;shares;avg_cost\nENEL.MI;250;7.125\n", "7125 or 7.125"),
        ("ticker;shares\nENEL.MI;1.000\n", "1000 or 1"),
        ("ticker,shares\nCASH,-5\n", "negative cash"),
        ("ticker,shares,weight\nAAPL,5,2\n", "unknown column"),
        ("ticker,shares,avg_cost\nAAPL,5,0\n", "positive"),
        ("ticker,shares\n,5\n", "no ticker"),
        # "7,50" in a file with a column for notes: the 50 would become the note
        ("ticker,shares,avg_cost,note\nENEL.MI,100,7,50\n", "only of digits"),
    ],
)
def test_read_holdings_refuses_what_it_does_not_understand(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_holdings(write(tmp_path, text))


def test_read_holdings_from_a_spreadsheet_in_an_older_encoding(tmp_path):
    path = tmp_path / "h.csv"
    path.write_bytes("Titolo;Quantità;PMC\nENEL.MI;100;7,125\nLIQUIDITÀ;1.500,00;\n".encode("cp1252"))
    old = read_holdings(path)
    assert old.shares.to_dict() == {"ENEL.MI": 100.0} and old.cash == {"EUR": 1500.0}
    path.write_bytes("ticker;shares\nENEL.MI;100\n".encode("utf-16"))
    with pytest.raises(ValueError, match="CSV UTF-8"):
        read_holdings(path)
    path.write_bytes("\ufeffticker,shares\nENEL.MI,100\n".encode("utf-8"))
    assert read_holdings(path).shares.to_dict() == {"ENEL.MI": 100.0}


def test_read_holdings_takes_points_that_can_only_be_read_one_way(tmp_path):
    points = read_holdings(write(tmp_path, "ticker,shares,avg_cost,name\nENEL.MI,250,7.125,Enel\nAAPL,0.125,180.5,\nCASH,1500.00,,money\n"))
    assert points.avg_cost["ENEL.MI"] == 7.125 and points.shares["AAPL"] == 0.125 and points.cash == {"EUR": 1500.0}
    semicolons = read_holdings(write(tmp_path, "ticker;shares;avg_cost\nENEL.MI;1.000;7,125\nMC.PA;2;1.250\nCASH;1.500,00;\n"))
    assert semicolons.shares["ENEL.MI"] == 1000.0 and semicolons.avg_cost["MC.PA"] == 1250.0 and semicolons.cash == {"EUR": 1500.0}


def test_parse_number_refuses_what_reads_two_ways():
    assert parse_number("1,234.56") == pytest.approx(1234.56)
    assert parse_number("1\u00a0234.5") == pytest.approx(1234.5)
    with pytest.raises(ValueError):
        parse_number("1,234")
    with pytest.raises(ValueError):
        parse_number("12.34", decimal_comma=True)


@pytest.mark.parametrize("held, ratio, left", [
    (100, 3.0 * (1.0 - 1e-7), 300), (100, 3.0002, 300), (50, 1.09999, 55), (19, 1.1, 20), (8, 1.1, 8), (8, 1.05, 8), (33, 0.3333333, 11), (7, 0.1, 0), (999, 0.05, 49),
    (30, 1.253, 37), (2.5, 2.0, 5.0), (0.5, 3.0, 1.5),
])
def test_shares_after_a_split_are_whole_and_not_one_short_from_rounded_prices(held, ratio, left):
    assert shares_after_split(held, ratio) == left


def test_split_suspects():
    found = split_suspects({"A": 1000.0, "B": 50.0, "C": 10.0}, {"A": 100.0, "B": 50.4, "C": 9.0})
    assert found == {"A": pytest.approx(10.0)}
