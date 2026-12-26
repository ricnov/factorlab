"""Market value through a share split: which basis a reported share count is on depends on when it was reported."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from factorlab.data.share_basis import reported_split_product, share_split_events
from factorlab.data.sources import EdgarClient, build_equity_panel, load_us_equity_panel, market_cap
from factorlab.data.sources.edgar import fundamentals_as_of
from tests.data.free_data_fixtures import ACME_CIK, edgar_routes, make_http

DATES = pd.bdate_range("2022-03-01", "2022-12-30")
SPLIT = pd.Timestamp("2022-07-18")          # 20 for 1, a Monday
RATIO = 20.0
SHARES = 13.0e9                             # on today's basis, constant: every change of the value is a price change


def one_company(reports, period_end=True, filed=True, dates=DATES, ticker="ACME"):
    """``reports``: (first row that shows the count, count as reported, the date it is a count of, filing date)."""
    close = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.2, len(dates))), index=dates)      # restated, as Yahoo serves it
    frame = pd.DataFrame({"close": close, "shares_outstanding": np.nan})
    frame["shares_outstanding_period_end"] = frame["shares_outstanding_filed"] = pd.Series(pd.NaT, index=dates, dtype="datetime64[ns]")
    for shown, count, counted, public in reports:
        rows = frame.index >= pd.Timestamp(shown)
        frame.loc[rows, "shares_outstanding"] = count
        frame.loc[rows, "shares_outstanding_period_end"] = pd.Timestamp(counted)
        frame.loc[rows, "shares_outstanding_filed"] = pd.Timestamp(public)
    dropped = [f"shares_outstanding_{what}" for what, kept in (("period_end", period_end), ("filed", filed)) if not kept]
    frame = frame.drop(columns=dropped)
    frame.index = pd.MultiIndex.from_product([frame.index, [ticker]], names=["date", "ticker"])
    return frame, close


def shares_used(frame, events=((SPLIT, "ACME", RATIO),), ticker="ACME"):
    """The share count behind the market value, on today's basis."""
    cap = market_cap(frame, split_events=list(events), fallback_shares_col=None)
    return (cap / frame["close"]).xs(ticker, level=1).dropna()


# The first quarter's report (old shares) and the second quarter's, filed eight days after the split for a period
# that ended before it: its count has the new shares already.
Q1 = ("2022-04-27", SHARES / RATIO, "2022-03-31", "2022-04-26")
Q2 = ("2022-07-27", SHARES, "2022-06-30", "2022-07-26")
Q3 = ("2022-10-26", SHARES, "2022-09-30", "2022-10-25")


@pytest.mark.parametrize("period_end, filed", [(True, True), (True, False), (False, True)])
def test_a_count_filed_after_a_split_for_a_period_before_it_is_not_multiplied_again(period_end, filed):
    frame, _ = one_company([Q1, Q2, Q3], period_end, filed)
    used = shares_used(frame)
    assert used.index[0] == pd.Timestamp("2022-04-27") and np.allclose(used, SHARES, rtol=1e-12)


def test_a_cover_page_count_dated_before_a_split_and_filed_after_it_is_restated():
    # the cover page gives the count of 13 July; the split is on the 18th, the filing on the 19th
    cover = ("2022-07-20", SHARES / RATIO, "2022-07-13", "2022-07-19")
    for filed in (True, False):
        for reports in ([Q1, cover, Q3], [cover, Q3]):                         # also as a first report, with nothing before it
            frame, _ = one_company(reports, filed=filed)
            assert np.allclose(shares_used(frame), SHARES, rtol=1e-12)
        # a merger paid in shares in the same quarter does not hide it
        more = (cover[0], 1.4 * SHARES / RATIO, *cover[2:])
        assert np.allclose(shares_used(one_company([Q1, more], filed=filed)[0])["2022-07-20":], 1.4 * SHARES)
        # a cover page that gives the count in new shares already is recognized by the report before
        assert np.allclose(shares_used(one_company([Q1, (cover[0], SHARES, *cover[2:])], filed=filed)[0]), SHARES)


@pytest.mark.parametrize("ratio", [0.1, 1.05, 1.5, 3.0])
@pytest.mark.parametrize("new_shares", [True, False])
def test_both_readings_are_told_apart_for_every_kind_of_split(ratio, new_shares):
    # 1% fewer shares at the second report, on either basis
    second = ("2022-07-27", 0.99 * SHARES / (1.0 if new_shares else ratio), "2022-06-30", "2022-07-26")
    frame, _ = one_company([("2022-04-27", SHARES / ratio, "2022-03-31", "2022-04-26"), second], ticker="ACME.PA")
    used = shares_used(frame, [(SPLIT, "ACME.PA", ratio)], ticker="ACME.PA")       # Paris: a ratio of 1.05 is bonus shares
    assert np.allclose(used[:"2022-07-26"], SHARES, rtol=1e-12) and np.allclose(used["2022-07-27":], 0.99 * SHARES, rtol=1e-12)


def test_the_first_report_of_a_stock_is_read_by_its_filing_date():
    # nothing to compare it with: accounts that come out after the split have the new shares
    frame, _ = one_company([Q2, Q3])
    used = shares_used(frame)
    assert used.index[0] == pd.Timestamp("2022-07-27") and np.allclose(used, SHARES, rtol=1e-12)
    # a count that is there on the first row was not seen arriving: without a filing date it is read by its own
    late = DATES[DATES >= "2022-08-01"]
    for filed in (True, False):
        frame, _ = one_company([("2022-08-01", SHARES / RATIO, "2022-03-31", "2022-04-26")], filed=filed, dates=late)
        assert np.allclose(shares_used(frame), SHARES, rtol=1e-12)


def test_a_report_that_arrives_between_two_rows_with_a_split_on_the_second():
    # filed on Friday evening, split on Monday: the first row that shows the count is the day of the split
    friday = ("2022-07-18", 1.01 * SHARES / RATIO, "2022-06-30", "2022-07-15")
    for period_end, filed in ((True, True), (True, False), (False, True)):
        frame, _ = one_company([Q1, friday, Q3], period_end, filed)
        assert np.allclose(shares_used(frame)["2022-07-18":"2022-10-25"], 1.01 * SHARES, rtol=1e-12)


@pytest.mark.parametrize("filed", [True, False])
def test_a_report_can_state_new_shares_before_the_split_takes_place(filed):
    # A. O. Smith, 6 May 2013: average shares of the first quarter in new shares, ten days before the split
    early = ("2022-07-08", 1.002 * SHARES, "2022-06-30", "2022-07-07")
    used = shares_used(one_company([Q1, early, Q3], filed=filed)[0])
    assert np.allclose(used[:"2022-07-07"], SHARES) and np.allclose(used["2022-07-08":"2022-10-25"], 1.002 * SHARES)
    # not when the split comes much later: then the company has issued the shares
    soon, late = ("2022-05-10", SHARES, "2022-03-31", "2022-05-09"), ("2022-03-10", SHARES / RATIO, "2021-12-31", "2022-03-09")
    assert np.allclose(shares_used(one_company([late, soon], filed=filed)[0])["2022-05-10":], RATIO * SHARES)


def test_a_count_without_any_date_is_a_count_of_the_day_of_its_row():
    # today's share count on every row: right from the split on, and never multiplied by a split that is over
    frame, _ = one_company([("2022-03-01", SHARES, "2022-03-01", "2022-03-01")], period_end=False, filed=False)
    used = shares_used(frame)
    assert np.allclose(used[:"2022-07-15"], RATIO * SHARES) and np.allclose(used["2022-07-18":], SHARES)
    daily = one_company([("2022-03-01", SHARES / RATIO, "2022-03-01", "2022-03-01"), ("2022-07-18", SHARES, "2022-07-18", "2022-07-18")],
                        period_end=False, filed=False)[0]
    assert np.allclose(shares_used(daily), SHARES)


def test_two_splits_between_two_reports():
    events = [(pd.Timestamp("2022-05-16"), "ACME", 2.0), (SPLIT, "ACME", RATIO)]
    first = ("2022-04-27", SHARES / RATIO / 2.0, "2022-03-31", "2022-04-26")
    for second in (Q2, ("2022-07-20", SHARES / RATIO, "2022-07-13", "2022-07-19")):
        frame, _ = one_company([first, second, Q3])
        assert np.allclose(shares_used(frame, events), SHARES, rtol=1e-12)


def test_a_change_of_the_share_count_that_no_split_explains_is_left_alone():
    first = ("2022-04-27", SHARES, "2022-03-31", "2022-04-26")
    tripled = ("2022-07-27", 3.0 * SHARES, "2022-06-30", "2022-07-26")
    for events in ([], [(pd.Timestamp("2022-03-15"), "ACME", RATIO)]):         # no split, and one before both counts
        used = shares_used(one_company([first, tripled])[0], events)
        assert np.allclose(used[:"2022-07-26"], SHARES) and np.allclose(used["2022-07-27":], 3.0 * SHARES)
    # a spin-off between the two reports is no split either
    spin_off = [(SPLIT, "ACME", 1.253)]
    used = shares_used(one_company([first, ("2022-07-27", SHARES, "2022-06-30", "2022-07-26")])[0], spin_off)
    assert np.allclose(used[:"2022-07-15"], SHARES * 1.253) and np.allclose(used["2022-07-18":], SHARES)


def test_each_company_is_read_on_its_own_and_in_any_order_of_the_rows():
    acme, _ = one_company([Q1, Q2, Q3])
    beta, _ = one_company([("2022-04-27", 5.0e8, "2022-03-31", "2022-04-26"), ("2022-07-27", 5.1e8, "2022-06-30", "2022-07-26")],
                          ticker="BETA")
    both = pd.concat([beta, acme]).sample(frac=1.0, random_state=0)
    assert np.allclose(shares_used(both), SHARES, rtol=1e-12)
    used = shares_used(both, ticker="BETA").sort_index()
    assert np.allclose(used[:"2022-07-26"], 5.0e8) and np.allclose(used["2022-07-27":], 5.1e8)


def test_a_gap_in_the_counts_and_days_without_a_split_list():
    frame, _ = one_company([Q1, Q2, Q3], filed=False)
    frame.loc["2022-08-10":"2022-09-05", ["shares_outstanding", "shares_outstanding_period_end"]] = np.nan
    assert np.allclose(shares_used(frame), SHARES, rtol=1e-12)
    # a count from before the split that is missing for a while comes back on the old basis
    frame, _ = one_company([Q1], filed=False)
    frame.loc["2022-07-11":"2022-08-05", "shares_outstanding"] = np.nan
    assert np.allclose(shares_used(frame), SHARES, rtol=1e-12)
    events = share_split_events([])
    assert (reported_split_product(events, ["ACME"] * 3, DATES[:3], [1.0, np.nan, 2.0]) == 1.0).all()


def test_no_row_depends_on_a_later_one():
    frame, _ = one_company([Q1, Q2, Q3])
    whole = shares_used(frame)
    for day in ("2022-07-15", "2022-07-18", "2022-07-26", "2022-07-27", "2022-08-31"):
        part = shares_used(frame.loc[:day])
        assert np.allclose(part, whole.loc[:day])


def test_the_assembled_panel_uses_the_filing_date_and_drops_it():
    frame, close = one_company([Q2, Q3])
    prices = frame[["close"]].assign(adj_close=frame["close"], volume=1e6,
                                     split_factor=np.where(frame.index.get_level_values(0) < SPLIT, RATIO, 1.0))
    filings = frame.drop(columns="close").assign(revenue=1.0, revenue_filed=3.0)
    panel = build_equity_panel(prices, fundamentals=filings, on_bias="ignore")
    cap = panel["mkt_cap"].droplevel(1).dropna()
    assert np.allclose(cap, close.reindex(cap.index) * SHARES, rtol=1e-12) and len(cap) == (DATES >= "2022-07-27").sum()
    assert not {"shares_outstanding_period_end", "shares_outstanding_filed"} & set(panel.columns)
    assert (panel["revenue_filed"] == 3.0).all()                               # not used, so left to the caller


def client_serving(tag, facts):
    """An EDGAR client for one company with one tag. ``facts``: (start of the period or None, its end, filing date, value)."""
    served = [{**({"start": start} if start else {}), "end": end, "val": value, "accn": f"{ACME_CIK}-22-{i:06d}", "fy": 2022,
               "fp": "Q2", "form": "10-Q", "filed": filed} for i, (start, end, filed, value) in enumerate(facts)]
    company = {"cik": int(ACME_CIK), "entityName": "ACME CORP", "facts": {"us-gaap": {tag: {"units": {"shares": served}}}}}
    routes = edgar_routes()
    routes[f"https://data.sec.gov/api/xbrl/companyfacts/CIK{ACME_CIK}.json"] = json.dumps(company).encode()
    return EdgarClient(http=make_http(routes))


@pytest.mark.parametrize("tag, starts", [("CommonStockSharesOutstanding", (None, None)),
                                         ("WeightedAverageNumberOfSharesOutstandingBasic", ("2022-04-01", "2022-07-01"))])
def test_a_loaded_panel_that_starts_after_the_report_reads_it_by_its_filing_date(tag, starts):
    edgar = client_serving(tag, [(starts[0], "2022-06-30", "2022-07-26", SHARES), (starts[1], "2022-09-30", "2022-10-25", SHARES)])

    def loader(ids, start, end):
        index = pd.MultiIndex.from_product([pd.bdate_range(start, end), ids], names=["date", "ticker"])
        prices = pd.DataFrame({"close": 1.0, "adj_close": 1.0, "volume": 1.0,
                               "split_factor": np.where(index.get_level_values(0) < SPLIT, RATIO, 1.0)}, index=index)
        prices.attrs["split_events"] = [(SPLIT, "ACME", RATIO)]
        return prices

    for start in ("2022-03-01", "2022-08-01"):
        panel = load_us_equity_panel(["ACME"], start, "2022-12-30", edgar=edgar, price_loader=loader, industry_scheme=None,
                                     fields=["shares_outstanding", "weighted_shares"], on_bias="ignore")
        cap = panel["mkt_cap"].droplevel(1).dropna()
        assert np.allclose(cap, SHARES, rtol=1e-12) and len(cap) == (panel.index.get_level_values(0) >= "2022-07-27").sum()
        assert not [c for c in panel.columns if c.endswith(("_filed", "_period_end"))]


def test_fundamentals_as_of_returns_the_filing_date_when_asked():
    events = pd.DataFrame({
        "field": "shares_outstanding",
        "available": pd.to_datetime(["2022-04-27", "2022-07-27"]),
        "filed": pd.to_datetime(["2022-04-26", "2022-07-26"]),
        "period_end": pd.to_datetime(["2022-03-31", "2022-06-30"]),
        "value": [6.5e8, 13.0e9],
    })
    table = fundamentals_as_of(events, DATES, period_end_for=["shares_outstanding"], filed_for=["shares_outstanding", "revenue"])
    assert table.loc["2022-04-26", "shares_outstanding_filed"] is pd.NaT       # nothing known yet, nothing filled
    assert table.loc["2022-07-26", "shares_outstanding_filed"] == pd.Timestamp("2022-04-26")
    assert table.loc["2022-07-27", "shares_outstanding_filed"] == pd.Timestamp("2022-07-26")
    assert table.loc["2022-07-27", "shares_outstanding_period_end"] == pd.Timestamp("2022-06-30")
    assert table["revenue_filed"].isna().all()                                 # a field the company never reported
    assert "shares_outstanding_filed" not in fundamentals_as_of(events, DATES).columns
