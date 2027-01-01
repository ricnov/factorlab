"""
Spin-offs listed among the splits: share counts, market values and share issuance.

Yahoo divides the prices before a spin-off by a ratio and lists that ratio as a split. The true values here are
built from the traded price and the shares outstanding of each day, and everything a source would deliver is
derived from them.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.data.share_basis import (
    KNOWN_SHARE_RATIOS,
    add_share_factor,
    filed_share_counts,
    is_share_split,
    lists_spin_offs,
    share_ratio,
    share_split_events,
    share_split_table,
    spin_off_product_after,
    spin_off_table,
    spin_offs_so_far,
    split_product_after,
)
from factorlab.data.sources import build_equity_panel, fetch_yahoo_pit_fundamentals, market_cap
from factorlab.factors.library.equity import compute_equity_factors
from factorlab.risk.characteristics import style_characteristics

DAYS = pd.bdate_range("2024-01-02", periods=160, name="date")
EVENT = 60                                       # 26 March 2024
NEXT_COUNT = 110                                 # the first filing after the event, with a new share count


def company(ratio: float, shares_ratio: float, ticker: str = "GE", seed: int = 0, event: int = EVENT):
    """
    One company with one event on ``DAYS[event]``: what a source delivers, and the true capitalization.

    ``ratio`` is what Yahoo divides older prices by, ``shares_ratio`` what one share becomes. 1,000 shares are
    outstanding before the event; the filings before it carry that count, the filing on ``NEXT_COUNT`` the count
    after it (2% lower through buybacks since day 90).
    """
    n = len(DAYS)
    value = 100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, 0.01, n)))
    after = np.arange(n) >= event
    traded = np.where(after, value / ratio, value)
    outstanding = np.where(after, 1000.0 * shares_ratio, 1000.0) * np.where(np.arange(n) >= 90, 0.98, 1.0)
    counted = np.where(np.arange(n) >= NEXT_COUNT, NEXT_COUNT - 5, 0)
    index = pd.MultiIndex.from_product([DAYS, [ticker]], names=["date", "ticker"])
    close = np.where(after, traded, traded / ratio)                             # restated for the event, as at Yahoo
    prices = pd.DataFrame({
        "open": close, "high": close, "low": close, "close": close, "adj_close": close, "volume": 1e6,
        "dividends": 0.0, "splits": np.where(np.arange(n) == event, ratio, 0.0), "split_factor": np.where(after, 1.0, ratio),
    }, index=index)
    filings = pd.DataFrame({
        "shares_outstanding": outstanding[counted],
        "shares_outstanding_period_end": DAYS.to_numpy()[counted],
    }, index=index)
    truth = pd.Series(traded * np.where(np.arange(n) >= NEXT_COUNT, outstanding, np.where(after, 1000.0 * shares_ratio, 1000.0)), index=index)
    return prices, filings, truth


# --------------------------------------------------------------------------------------------------- one ratio
def test_which_ratios_are_share_splits():
    splits = [2.0, 3.0, 4.0, 10.0, 50.0, 1.998, 2.002, 1.5, 1.25, 2.5, 4 / 3, 0.5, 0.125, 1 / 3, 0.02, 0.1, 1.0,
              0.8, 0.6667, 0.75, 0.4]
    others = [1.004, 1.04, 1.196, 1.2465, 1.253, 1.281, 1.324, 1.327, 1.3348, 1.489, 1.589, 1.806, 1.973, 2.39, 3.502, 6.665,
              0.9535, 0.4725, 0.4873, 0.405, 0.8757]
    assert all(is_share_split(ratio) for ratio in splits)
    assert not any(is_share_split(ratio) for ratio in others)
    assert not any(is_share_split(ratio) for ratio in (0.0, -2.0, np.nan, np.inf))


def test_a_spin_off_leaves_one_share_and_only_north_american_listings_have_them():
    assert share_ratio(1.253, "GE", "2024-04-02") == 1.0 and share_ratio(1.253) == 1.0
    assert share_ratio(10.0, "NVDA", "2024-06-10") == 10.0
    assert share_ratio(1.18, "BN.TO") == 1.0 and share_ratio(1.09, "BRK-B") == 1.0
    # Air Liquide gave 1 bonus share for 10, Prosus 2.1796 new shares for one: at those exchanges the ratio is a share ratio
    assert share_ratio(1.1, "AI.PA", "2024-06-10") == 1.1 and share_ratio(2.1796, "PRX.AS") == 2.1796
    assert share_ratio(0.8889, "UNA.AS") == 0.8889
    assert lists_spin_offs("GE") and lists_spin_offs("TRP.TO") and not lists_spin_offs("SIE.DE")
    assert share_ratio(1.033, "LEN-B") == share_ratio(1.033, "LEN.B") == 1.0     # a US share class, not an exchange
    # a ratio below one is taken as it is, unless the event is known
    assert share_ratio(0.9, "XYZ", "2024-04-02") == 0.9
    assert share_ratio(0.9535, "HON", "2026-06-29") == 0.5 and share_ratio(0.9535, "HON", "2026-06-30") == 0.9535
    for (ticker, day), (listed, value) in KNOWN_SHARE_RATIOS.items():
        assert f"{pd.Timestamp(day):%Y-%m-%d}" == day and lists_spin_offs(ticker) and not is_share_split(listed)
        # what is left is a spin-off, nothing, or the stock dividend that a reverse split of the same size made good
        assert value > 0.0 and (listed / value > 0.999 or value == 1.0)
        assert share_ratio(listed, ticker, day) == value
    # a source that lists the two parts of DuPont's day one by one: a reverse split and a spin-off
    parts = share_split_events([("2019-06-03", "DD", 1.0 / 3.0), ("2019-06-03", "DD", 1.4175)])
    assert parts["share_ratio"].tolist() == [1.0 / 3.0, 1.0]


# ------------------------------------------------------------------------------------------------ lists of events
def test_filed_counts_settle_what_the_ratio_leaves_open():
    day = pd.Timestamp("2024-04-01")

    def settle(ratio, before, after, gap=60, ticker="ABC"):
        counts = pd.DataFrame({"ticker": [ticker, ticker], "date": [day - pd.Timedelta(days=gap), day + pd.Timedelta(days=gap)],
                               "shares": [before, after]})
        row = share_split_events([(day, ticker, ratio)], counts=counts).iloc[0]
        return row["share_ratio"], row["source"]

    assert settle(1.253, 1000.0, 990.0) == (1.0, "counts")
    assert settle(1.10, 1000.0, 1100.0) == (1.10, "counts")                    # a 10% stock dividend after all
    assert settle(0.9535, 1000.0, 495.0) == (0.5, "counts")                    # 1 for 2, and a spin-off worth 1.907
    assert settle(0.4725, 1000.0, 331.0) == (1.0 / 3.0, "counts")
    assert settle(3.5, 1000.0, 3000.0) == (3.0, "counts")                      # 3 for 1, and a spin-off worth 1.167
    assert settle(1.0417, 1000.0, 500.0) == (0.5, "counts")                    # 1 for 2, and more than half spun off
    # counts that fit no reading, lie too far away, or are missing on one side decide nothing
    assert settle(1.253, 1000.0, 1120.0) == (1.0, "spin-off")
    assert settle(0.9535, 1000.0, 740.0) == (0.9535, "assumed")
    assert settle(0.9535, 1000.0, 500.0, gap=300) == (0.9535, "assumed")
    # nor do they touch a clean split: a share count next to a 2-for-1 may be restated already
    assert settle(2.0, 1000.0, 1000.0) == (2.0, "ratio")
    # close readings (a ratio of 1.03 against no change) need a close count
    assert settle(1.03, 1000.0, 1014.0) == (1.0, "spin-off") and settle(1.03, 1000.0, 1029.0) == (1.03, "counts")


def test_counts_are_compared_without_what_other_events_did():
    counts = pd.DataFrame({"ticker": "ABC", "date": ["2024-01-31", "2024-04-30"], "shares": [1000.0, 1500.0]})
    events = share_split_events([("2024-02-15", "ABC", 1.5), ("2024-04-02", "ABC", 1.489)], counts=counts)
    assert events["share_ratio"].tolist() == [1.5, 1.0] and events["source"].tolist() == ["ratio", "counts"]
    # Aimco's December 2020 under another name: a reverse split made good by a stock dividend, and a spin-off two weeks later
    counts = pd.DataFrame({"ticker": "ABC", "date": pd.to_datetime(["2020-10-28", "2021-02-24"]), "shares": [148.866, 149.0]})
    events = share_split_events([("2020-12-01", "ABC", 0.807), ("2020-12-15", "ABC", 9.295)], counts=counts)
    assert events["share_ratio"].tolist() == [1.0, 1.0]
    # a halving between two events that could each hold it stays open
    counts = pd.DataFrame({"ticker": "ABC", "date": ["2024-01-31", "2024-04-30"], "shares": [1000.0, 500.0]})
    events = share_split_events([("2024-02-15", "ABC", 1.0417), ("2024-04-02", "ABC", 1.489)], counts=counts)
    assert (events["source"] == "spin-off").all()
    # two open reverse splits between the same two counts: neither can be read from them
    counts = pd.DataFrame({"ticker": "ABC", "date": ["2020-10-28", "2021-02-24"], "shares": [148.866, 149.0]})
    events = share_split_events([("2020-12-01", "ABC", 0.807), ("2020-12-15", "ABC", 0.9)], counts=counts)
    assert events["share_ratio"].tolist() == [0.807, 0.9] and (events["source"] == "assumed").all()


def test_a_count_that_may_be_restated_shows_a_change_and_never_that_there_was_none():
    def settle(ratio, before, after, restated=True, more=()):
        counts = pd.DataFrame({"ticker": "ABC", "date": ["2024-01-31", "2024-04-30"], "shares": [before, after], "restated": restated})
        row = share_split_events([("2024-04-02", "ABC", ratio), *more], counts=counts).iloc[0]
        return row["share_ratio"], row["source"]

    assert settle(1.2, 1000.0, 1200.0) == (1.2, "counts") and settle(0.9535, 1000.0, 500.0) == (0.5, "counts")
    assert settle(0.9, 1000.0, 1000.0) == (0.9, "assumed") and settle(0.9, 1000.0, 1000.0, restated=False) == (1.0, "counts")
    assert settle(1.253, 1000.0, 1000.0) == (1.0, "spin-off")
    # with another split between the two counts nobody knows which of them the first one already holds
    assert settle(1.2, 1000.0, 2400.0, more=[("2024-04-10", "ABC", 2.0)]) == (1.0, "spin-off")
    assert settle(1.2, 1000.0, 2400.0, restated=False, more=[("2024-04-10", "ABC", 2.0)]) == (1.2, "counts")


def test_dates_with_a_time_zone_and_misnamed_columns():
    prices, filings, truth = company(1.253, 1.0)
    index = pd.DatetimeIndex([DAYS[EVENT]]).tz_localize("America/New_York")
    events = pd.DataFrame({"date": index, "ticker": "GE", "ratio": 1.253})
    assert np.allclose(market_cap(prices.join(filings), split_events=events), truth, rtol=1e-12)
    assert share_split_events(events)["date"].tolist() == [DAYS[EVENT]]
    with pytest.raises(KeyError, match="ratio"):
        market_cap(prices.join(filings), split_events=events.rename(columns={"ratio": "split_ratio"}))
    with pytest.raises(ValueError, match="soon"):
        share_split_events([("soon", "GE", 1.253)])


@pytest.mark.parametrize("dates", [
    ["2024-04-02", "2024-06-10"],
    [pd.Timestamp("2024-04-02 09:30"), pd.Timestamp("2024-06-10 09:00")],
    [pd.Period("2024-04-02", "D"), pd.Period("2024-06-10", "D")],
    pd.PeriodIndex(["2024-04-02", "2024-06-10"], freq="D"),
    [pd.Timestamp("2024-04-02", tz="America/New_York"), pd.Timestamp("2024-06-10", tz="Europe/Paris")],
    pd.DatetimeIndex(["2024-04-02 04:00", "2024-06-09 22:00"], tz="UTC"),        # the same two midnights joined by pandas
    [pd.Timestamp("2024-04-02 04:00", tz="UTC"), pd.Timestamp("2024-06-10", tz="Europe/Paris")],
    [pd.Timestamp("2024-04-02").date(), pd.Timestamp("2024-06-10").date()],
    ["2024-04-02", "2024-06-10 09:00:00"],
    ["2024-04-02 00:00:00-04:00", "2024-06-10 00:00:00+02:00"],
], ids=["text", "times", "periods", "period index", "two zones", "utc", "utc and a zone", "date objects", "two formats", "two offsets"])
def test_dates_of_every_kind_are_days(dates):
    want = [pd.Timestamp("2024-04-02"), pd.Timestamp("2024-06-10")]
    assert share_split_events(pd.DataFrame({"date": dates, "ticker": ["GE", "AI.PA"], "ratio": [1.253, 1.1]}))["date"].tolist() == want
    assert share_split_events(list(zip(dates, ["GE", "AI.PA"], [1.253, 1.1])))["date"].tolist() == want
    table = pd.DataFrame({"GE": [1.253, np.nan], "AI.PA": [np.nan, 1.1]}, index=pd.Index(dates))
    assert share_split_table(table).to_numpy()[[0, 1], [0, 1]].tolist() == [1.0, 1.1]
    days = pd.bdate_range("2024-04-01", "2024-06-11")
    assert np.allclose(spin_off_table(table, days)["GE"], np.where(days < want[0], 1.253, 1.0))


@pytest.mark.parametrize("zone", ["America/New_York", "Europe/Paris", "Asia/Tokyo", "UTC"])
def test_a_panel_whose_dates_have_a_time_zone(zone):
    prices, filings, truth = company(1.253, 1.0)
    panel = prices.join(filings)
    local = panel.set_index(panel.index.set_levels(panel.index.levels[0].tz_localize(zone), level=0))
    local["shares_outstanding_period_end"] = local["shares_outstanding_period_end"].dt.tz_localize(zone)
    assert np.allclose(market_cap(local), truth, rtol=1e-12)
    assert (add_share_factor(local)["share_factor"] == 1.0).all()
    split = company(4.0, 4.0, "AAPL")[0]
    local = split.set_index(split.index.set_levels(split.index.levels[0].tz_localize(zone), level=0))
    assert np.allclose(add_share_factor(local.drop(columns="split_factor"))["share_factor"], split["split_factor"])


def test_what_the_caller_says_is_kept_and_bad_rows_are_dropped():
    events = pd.DataFrame({"date": ["2024-04-02", "2024-05-01", None, "2024-06-03", "2024-07-01"],
                           "ticker": ["GE", "ABC", "ABC", "ABC", "ABC"], "ratio": [1.253, 0.7, 2.0, 0.0, 2.0],
                           "share_ratio": [np.nan, 0.5, np.nan, np.nan, np.nan]})
    out = share_split_events(events)
    assert out["ticker"].tolist() == ["GE", "ABC", "ABC"]
    assert out["share_ratio"].tolist() == [1.0, 0.5, 2.0] and out["source"].tolist() == ["spin-off", "given", "ratio"]
    pd.testing.assert_frame_equal(share_split_events(out), out)                  # settled events stay as they are
    pd.testing.assert_frame_equal(share_split_events([(e.date, e.ticker, e.ratio, e.share_ratio) for e in events.itertuples()])
                                  .drop(columns="source"), out.drop(columns="source"))
    for nothing in (None, [], pd.DataFrame(columns=["date", "ticker", "ratio"])):
        empty = share_split_events(nothing)
        assert empty.empty and list(empty.columns) == list(out.columns)
        assert split_product_after(empty, ["A"], DAYS[:1]).tolist() == [1.0]
        assert spin_off_product_after(empty, ["A"], DAYS[:1]).tolist() == [1.0]


def test_a_reverse_split_that_could_hide_a_spin_off_is_reported_once():
    prices, filings, _ = company(0.9, 0.9, "XYZ")
    filings = filings.iloc[:0].reindex(prices.index)                             # no filed count: nothing settles it
    filings["shares_outstanding"], filings["shares_outstanding_period_end"] = 1000.0, DAYS[0]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        build_equity_panel(prices, fundamentals=filings, on_bias="ignore")
    seen = [w for w in seen if "of an unusual size" in str(w.message)]
    assert len(seen) == 1 and "XYZ 2024-03-26 (0.9)" in str(seen[0].message) and "'share_ratio' column" in str(seen[0].message)
    # a table has no such column: the advice is another
    with pytest.warns(UserWarning, match="KNOWN_SHARE_RATIOS"):
        spin_off_table(pd.DataFrame({"XYZ": [0.9]}, index=DAYS[:1]), DAYS[:2], warn=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        share_split_events([(DAYS[3], "GE", 1.253), (DAYS[3], "AAPL", 4.0), (DAYS[3], "UNA.AS", 0.8889)], warn=True)


def test_products_after_a_date():
    events = share_split_events([(DAYS[10], "GE", 1.253), (DAYS[20], "GE", 2.0), (DAYS[10], "HON", 0.9),
                                 (DAYS[15], "ABC", 1.5)])
    events.loc[events["ticker"] == "HON", "share_ratio"] = 0.5
    asked = DAYS[[9, 10, 19, 20]].to_numpy()
    ge = np.full(4, "GE")
    assert np.allclose(split_product_after(events, ge, asked), [2.506, 2.0, 2.0, 1.0])
    assert np.allclose(split_product_after(events, ge, asked, column="share_ratio"), [2.0, 2.0, 2.0, 1.0])
    assert np.allclose(spin_off_product_after(events, ge, asked), [1.253, 1.0, 1.0, 1.0])
    assert np.allclose(spin_off_product_after(events, np.full(4, "HON"), asked), [1.8, 1.0, 1.0, 1.0])
    assert (spin_off_product_after(events, np.full(4, "ABC"), asked) == 1.0).all()   # exactly one: nothing to take out
    assert np.isnan(split_product_after(events, ["GE"], np.array(["NaT"], dtype="datetime64[ns]"))).all()


# ------------------------------------------------------------------------------------------------ market values
@pytest.mark.parametrize("ticker, ratio, shares_ratio", [
    ("GE", 1.253, 1.0),                  # a spin-off
    ("NVDA", 10.0, 10.0),                # a split
    ("XYZ", 0.125, 0.125),               # a reverse split
    ("ABC", 0.9535, 0.5),                # a reverse split on the day of a spin-off, told by the filed counts
    ("AI.PA", 1.1, 1.1),                 # a bonus issue in Paris
])
def test_market_value_is_traded_price_times_shares_outstanding(ticker, ratio, shares_ratio):
    prices, filings, truth = company(ratio, shares_ratio, ticker)
    panel = build_equity_panel(prices, fundamentals=filings, on_bias="ignore")
    assert np.allclose(panel["mkt_cap"], truth, rtol=1e-12)
    assert np.allclose(market_cap(prices.join(filings)), truth, rtol=1e-12)
    # the traded price does not depend on the kind of event; the share factor says what one share became
    after = np.arange(len(DAYS)) >= EVENT
    assert np.allclose(panel["close_unadj"], prices["close"] * np.where(after, 1.0, ratio), rtol=1e-12)
    assert np.allclose(panel["share_factor"], np.where(after, 1.0, shares_ratio), rtol=1e-12)
    assert np.allclose(add_share_factor(prices.join(filings).drop(columns="split_factor"),
                                        [(DAYS[EVENT], ticker, ratio, shares_ratio)])["share_factor"], panel["share_factor"])


def test_share_factor_from_other_descriptions_of_the_same_events():
    prices, filings, truth = company(1.253, 1.0)
    want = np.ones(len(DAYS))
    # overlapping downloads: a row that comes twice is one event
    twice = pd.concat([prices.iloc[:80], prices.iloc[40:]])
    panel = build_equity_panel(twice, fundamentals=filings, on_bias="ignore")
    assert np.allclose(panel["mkt_cap"], truth) and np.allclose(panel["share_factor"], want)
    # no list of events: the steps of split_factor tell them
    bare = prices.drop(columns="splits")
    assert np.allclose(build_equity_panel(bare, on_bias="ignore")["share_factor"], want)
    split = company(4.0, 4.0, "AAPL")[0].drop(columns="splits")
    assert np.allclose(build_equity_panel(split, on_bias="ignore")["share_factor"], split["split_factor"])
    # a panel that ends before the event, with a split_factor that knows of it and with one that does not
    cut, event = prices.iloc[:EVENT], [(DAYS[EVENT], "GE", 1.253)]
    for factor in (1.253, 1.0):
        assert np.allclose(add_share_factor(cut.assign(split_factor=factor), event)["share_factor"], 1.0)
    # with a later split too: the factor holds the events up to the day its prices were downloaded
    later = event + [(DAYS[EVENT + 20], "GE", 2.0)]
    for factor, shares in ((1.0, 1.0), (1.253, 1.0), (1.2532, 1.0), (2.506, 2.0)):
        assert np.allclose(add_share_factor(cut.assign(split_factor=factor), later)["share_factor"], shares, rtol=2e-4)


def test_a_split_known_from_the_split_factor_alone_counts_for_the_market_value():
    for ratio, shares_ratio in ((4.0, 4.0), (1.253, 1.0)):
        prices, filings, truth = company(ratio, shares_ratio, "ABC")
        bare = prices.drop(columns="splits")
        assert np.allclose(build_equity_panel(bare, fundamentals=filings, on_bias="ignore")["mkt_cap"], truth, rtol=1e-12)
        assert np.allclose(market_cap(bare.join(filings)), truth, rtol=1e-12)


def test_the_value_that_was_spun_off_leaves_the_parent_on_the_day():
    """Until the next filing the count of the last one is the right one: a spin-off issues no shares."""
    prices, filings, truth = company(1.253, 1.0)
    cap = build_equity_panel(prices, fundamentals=filings, on_bias="ignore")["mkt_cap"].to_numpy()
    close = prices["close"].to_numpy()
    assert cap[EVENT] / cap[EVENT - 1] == pytest.approx(close[EVENT] / close[EVENT - 1] / 1.253)
    counted_as_split = close * np.where(np.arange(len(DAYS)) < NEXT_COUNT, 1253.0, 980.0)        # the former reading
    wrong = counted_as_split / truth.to_numpy()
    assert np.allclose(wrong[:EVENT], 1.0) and np.allclose(wrong[EVENT:NEXT_COUNT], 1.253) and np.allclose(wrong[NEXT_COUNT:], 1.0)
    # the caller can say what the event was
    said = [(DAYS[EVENT], "GE", 1.253, 1.253)]
    assert np.allclose(build_equity_panel(prices, fundamentals=filings, on_bias="ignore", split_events=said)["mkt_cap"].to_numpy()[:NEXT_COUNT],
                       counted_as_split[:NEXT_COUNT])


def test_values_before_the_next_filing_do_not_depend_on_it_for_a_spin_off():
    prices, filings, truth = company(1.253, 1.0)
    short = slice(0, NEXT_COUNT)
    cut = build_equity_panel(prices.iloc[short], fundamentals=filings.iloc[short], on_bias="ignore")["mkt_cap"]
    assert np.allclose(cut, truth.iloc[short], rtol=1e-12)


def test_weighted_share_counts_follow_the_same_rule():
    prices, filings, truth = company(1.253, 1.0)
    weighted = filings.rename(columns=lambda c: c.replace("shares_outstanding", "weighted_shares"))
    assert np.allclose(build_equity_panel(prices, fundamentals=weighted, on_bias="ignore")["mkt_cap"], truth, rtol=1e-12)
    filings["shares_outstanding"] = np.nan
    assert np.allclose(build_equity_panel(prices, fundamentals=filings.join(weighted), on_bias="ignore")["mkt_cap"], truth, rtol=1e-12)


@pytest.mark.parametrize("ratio, shares_ratio", [(1.1, 1.1), (0.9535, 0.5)])
def test_average_share_counts_settle_an_event_where_no_other_count_is_filed(ratio, shares_ratio):
    prices, filings, truth = company(ratio, shares_ratio, "ABC")
    weighted = filings.rename(columns=lambda c: c.replace("shares_outstanding", "weighted_shares"))
    empty = filings.assign(shares_outstanding=np.nan, shares_outstanding_period_end=pd.NaT)
    after = np.arange(len(DAYS)) >= EVENT
    for given in (weighted, empty.join(weighted)):
        panel = build_equity_panel(prices, fundamentals=given, on_bias="ignore")
        assert np.allclose(panel["mkt_cap"], truth, rtol=1e-12)
        assert np.allclose(panel["share_factor"], np.where(after, 1.0, shares_ratio), rtol=1e-12)
    assert np.allclose(market_cap(prices.join(empty).join(weighted)), truth, rtol=1e-12)
    # one ticker, one kind of count: the averages are left alone where the company files the number itself
    counts = filed_share_counts(prices.join(filings).join(weighted.assign(weighted_shares=5.0)))
    assert (counts["shares"] > 5.0).all()
    assert filed_share_counts(prices.join(weighted))["shares"].tolist() == [1000.0, 1000.0 * shares_ratio * 0.98]


def test_filed_counts_are_read_with_their_own_dates():
    prices, filings, _ = company(1.253, 1.0)
    counts = filed_share_counts(prices.join(filings))
    assert counts["shares"].tolist() == [1000.0, 980.0] and counts["date"].tolist() == [DAYS[0], DAYS[NEXT_COUNT - 5]]
    assert filed_share_counts(prices) is None
    # and with the day they became public: the filing date, else the first row that shows them
    assert counts["known"].tolist() == [DAYS[0], DAYS[NEXT_COUNT]]
    filed = np.where(np.arange(len(DAYS)) >= NEXT_COUNT, DAYS[NEXT_COUNT - 1], pd.Timestamp("2023-11-20"))
    counts = filed_share_counts(prices.join(filings.assign(shares_outstanding_filed=pd.to_datetime(filed))))
    assert counts["known"].tolist() == [pd.Timestamp("2023-11-20"), DAYS[NEXT_COUNT - 1]]


def test_a_count_filed_after_an_event_is_no_proof_that_nothing_happened():
    def settle(ratio, rows, more=()):
        counts = pd.DataFrame(rows, columns=["date", "known", "shares"]).assign(ticker="ABC")
        row = share_split_events([("2024-04-02", "ABC", ratio), *more], counts=counts).iloc[0]
        return row["share_ratio"], row["source"]

    before, late = ("2023-12-31", "2024-02-05", 1000.0), ("2024-03-31", "2024-04-26", 1100.0)
    after = ("2024-06-30", "2024-07-26", 1100.0)
    # a 10% stock dividend: the count of 31 March was filed after it and has the new shares, like the one of June
    assert settle(1.1, [before, late, after]) == (1.1, "counts")
    assert settle(1.1, [late, after]) == (1.0, "spin-off")                     # nothing to compare them with
    assert settle(0.9, [late, after]) == (0.9, "assumed")
    # the cover page of the same filing, still in old shares, shows the change as well
    assert settle(1.1, [("2024-03-31", "2024-04-26", 1000.0), after]) == (1.1, "counts")
    # a count from before the event that is too far away to decide gives way to the later one
    assert settle(1.1, [("2024-01-31", "2024-02-05", 1000.0), ("2024-03-29", "2024-04-05", 970.0), ("2024-06-28", "2024-07-26", 1067.0)]) \
        == (1.1, "counts")
    # a second split that the count before may or may not hold, or the count after
    other = [("2024-01-15", "ABC", 2.0)]
    assert settle(1.1, [("2023-12-31", "2024-01-10", 1000.0), ("2024-06-30", "2024-07-26", 2200.0)], other) == (1.1, "counts")
    assert settle(1.1, [("2023-12-31", "2024-02-05", 2000.0), ("2024-06-30", "2024-07-26", 2200.0)], other) == (1.0, "spin-off")
    assert settle(1.973, [before, ("2024-06-30", "2024-07-26", 1980.0)], [("2024-07-15", "ABC", 2.0)]) == (1.0, "spin-off")
    assert settle(1.973, [before, ("2024-06-30", "2024-07-12", 1980.0)], [("2024-07-15", "ABC", 2.0)]) == (1.973, "counts")


# ------------------------------------------------------------------------------------------------ share issuance
def issuance_panel(n: int = 420) -> pd.DataFrame:
    """Eight companies with a constant number of shares: one splits 4 for 1, one spins off a fifth, both on row 300."""
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2023-01-02", periods=n, name="date")
    before = np.arange(n) < 300
    frames = []
    for i in range(8):
        value = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
        ratio, became = {1: (4.0, 4.0), 2: (1.253, 1.0)}.get(i, (1.0, 1.0))
        traded = np.where(before, value, value / ratio)
        shares = np.where(before, 1e6, 1e6 * became)
        frames.append(pd.DataFrame({
            "date": dates, "ticker": f"S{i}", "close": np.where(before, traded / ratio, traded), "close_unadj": traded,
            "split_factor": np.where(before, ratio, 1.0), "share_factor": np.where(before, became, 1.0),
            "mkt_cap": traded * shares, "in_universe": True, "volume": 1e5, "industry": "A",
            "total_assets": 1e8 * (1.0 + 0.001 * i * np.arange(n)),
        }))
    return pd.concat(frames).set_index(["date", "ticker"]).sort_index()


def without_its_share_factor(panel: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """As after joining with a panel of an older version, which has no such column."""
    return panel.assign(share_factor=panel["share_factor"].where(panel.index.get_level_values(1) != ticker))


def from_two_versions(panel: pd.DataFrame, new: slice) -> pd.DataFrame:
    """Rows of the current version put next to rows of an older one, and a few days without a row."""
    days = panel.index.get_level_values(0).unique()
    out = panel.assign(share_factor=panel["share_factor"].where(panel.index.get_level_values(0).isin(days[new])))
    return out.drop(index=[(day, "S2") for day in days[[200, 201, 258]]])


@pytest.mark.parametrize("columns", ["all", "no share_factor", "no share_factor for one stock", "no share_factor on old rows",
                                     "no share_factor on new rows", "no split_factor", "periods"])
def test_a_spin_off_is_no_buyback(columns):
    panel = {
        "all": lambda p: p,
        "no share_factor": lambda p: p.drop(columns="share_factor"),             # then the ratio alone tells it
        "no share_factor for one stock": lambda p: without_its_share_factor(without_its_share_factor(p, "S1"), "S2"),
        "no share_factor on old rows": lambda p: from_two_versions(p, slice(200, None)),
        "no share_factor on new rows": lambda p: from_two_versions(p, slice(0, 250)),
        "no split_factor": lambda p: p.drop(columns="split_factor"),
        "periods": lambda p: p.drop(columns="share_factor").set_index(p.index.set_levels(p.index.levels[0].to_period("D"), level=0)),
    }[columns](issuance_panel())
    issued = compute_equity_factors(panel, ["net_stock_issuance"], universe_col="in_universe")["net_stock_issuance"].unstack()
    assert issued.iloc[260:].notna().all().all() and np.abs(issued.iloc[260:].to_numpy()).max() < 1e-9
    style = style_characteristics(panel, universe_col="in_universe", styles=["investment_quality"], descriptors=True)
    style = style["net_issuance"].unstack()
    assert style.iloc[260:].notna().all().all() and np.abs(style.iloc[260:].to_numpy()).max() < 1e-9


def test_share_counts_from_the_adjusted_price_alone():
    """A panel without the traded price: Yahoo's close counts the spin-off as a split, the capitalization does not."""
    panel = issuance_panel().drop(columns=["close_unadj", "share_factor"])
    issued = compute_equity_factors(panel, ["net_stock_issuance"], universe_col="in_universe")["net_stock_issuance"].unstack()
    assert issued.iloc[260:].notna().all().all() and np.abs(issued.iloc[260:].to_numpy()).max() < 1e-9


def test_spin_offs_so_far_uses_no_later_row():
    split_factor = np.array([[2.506, 1.0], [2.506, 1.0], [2.0, 1.0], [2.0, 1.0], [1.0, 1.0]])
    days = DAYS[:5]
    out = spin_offs_so_far(split_factor, ["GE", "ABC"], days)
    assert np.allclose(out[:, 0], [1.0, 1.0, 1.253, 1.253, 1.253]) and (out[:, 1] == 1.0).all()
    assert np.allclose(spin_offs_so_far(split_factor[:3], ["GE", "ABC"], days[:3]), out[:3])
    # with it, split_factor is the share factor up to a constant per stock
    basis = split_factor[:, 0] * out[:, 0]
    assert np.allclose(basis / basis[-1], [2.0, 2.0, 2.0, 2.0, 1.0])
    # what the panel says wins over the rule, stock by stock
    said = np.column_stack([np.array([2.0, 2.0, 2.0, 2.0, 1.0]) * 1.1, np.full(5, np.nan)])
    said[:2, 0] = 1.1 * 2.0 * 1.253                                                  # here the 1.253 counted as a split
    mixed = spin_offs_so_far(split_factor, ["GE", "ABC"], days, share_factor=said)
    assert np.allclose(mixed[:, 0] / mixed[0, 0], [1.0, 1.0, 1.0, 1.0, 1.0]) and (mixed[:, 1] == 1.0).all()
    listed_late = np.where(np.arange(5)[:, None] < 2, np.nan, split_factor)
    assert np.isfinite(spin_offs_so_far(listed_late, ["GE", "ABC"], days)).all()
    # 1.1 is a spin-off in New York and a bonus issue in Paris
    step = np.array([[1.1, 1.1], [1.0, 1.0]])
    assert np.allclose(spin_offs_so_far(step, ["ABC", "AI.PA"], days[:2])[-1], [1.1, 1.0])


# ------------------------------------------------------------------------------------------------ Yahoo's own tables
def test_wide_tables_of_splits_and_of_spin_offs():
    listed = pd.DataFrame(0.0, index=DAYS[:40].tz_localize("America/New_York"), columns=["GE", "NVDA", "AI.PA", "HON"])
    listed.iloc[10] = [1.253, 10.0, 1.1, 0.0]
    listed.iloc[20, 0] = 2.0
    shares = share_split_table(listed)
    assert shares.iloc[10].tolist() == [1.0, 10.0, 1.1, 0.0] and shares.iloc[20, 0] == 2.0
    assert listed.iloc[10, 0] == 1.253 and shares.index.equals(listed.index)     # the input is left alone
    price_only = spin_off_table(listed, DAYS[:40])
    assert np.allclose(price_only["GE"], np.where(np.arange(40) < 10, 1.253, 1.0))
    assert (price_only[["NVDA", "AI.PA", "HON"]] == 1.0).all().all() and price_only.index.equals(DAYS[:40])
    assert spin_off_table(listed.iloc[:0], DAYS[:3]).eq(1.0).all().all()


class _Statements:
    """A company at Yahoo that reports the given share counts at its quarter ends."""

    def __init__(self, shares: pd.Series):
        self.quarterly_balance_sheet = pd.DataFrame(
            {day: {"Ordinary Shares Number": n, "Stockholders Equity": 1e6} for day, n in shares.items()})
        self.balance_sheet = self.quarterly_income_stmt = self.income_stmt = pd.DataFrame()
        self.quarterly_cashflow = self.cashflow = pd.DataFrame()
        self.fast_info, self.info = {}, {}

    def get_earnings_dates(self, limit=24):
        return pd.DataFrame()


class _Yahoo:
    def __init__(self, shares):
        self._shares = shares

    def Ticker(self, symbol):  # noqa: N802 - mirrors yfinance
        return _Statements(self._shares)


@pytest.mark.parametrize("restated", [False, True])
@pytest.mark.parametrize("ticker, day, ratio, shares_ratio", [
    ("GE", "2024-04-02", 1.253, 1.0), ("NVDA", "2024-06-10", 10.0, 10.0), ("HON", "2026-06-29", 0.9535, 0.5),
    ("ABC", "2024-06-10", 3.5, 3.5), ("ABC", "2024-06-10", 0.9535, 0.5)])
def test_market_value_from_yahoo_statements(ticker, day, ratio, shares_ratio, restated):
    """Yahoo's statements can carry share counts as reported or already restated for a split, never for a spin-off."""
    day = pd.Timestamp(day)
    dates = pd.bdate_range(day - pd.Timedelta(days=300), day + pd.Timedelta(days=200))
    quarters = pd.date_range(day - pd.Timedelta(days=500), day + pd.Timedelta(days=120), freq="QE")
    before = np.asarray(dates < day)
    traded = np.where(before, 100.0, 100.0 / ratio)
    close = pd.DataFrame({ticker: np.where(before, traded / ratio, traded)}, index=dates)
    splits = pd.DataFrame({ticker: np.where(dates == day, ratio, 0.0)}, index=dates)
    as_reported = np.where(quarters < day, 1e6, 1e6 * shares_ratio)
    counts = pd.Series(1e6 * shares_ratio if restated else as_reported, index=quarters)
    if restated and ticker == "ABC":
        pytest.skip("restated counts show nothing: a ratio like that needs an entry in KNOWN_SHARE_RATIOS")
    out = fetch_yahoo_pit_fundamentals([ticker], dates, market="us", close_prices=close, splits=splits, yf_module=_Yahoo(counts))
    assert out.attrs["split_events"] == [(day, ticker, ratio, shares_ratio)]
    cap = out.xs(ticker, level=1)["mkt_cap"]
    truth = pd.Series(traded * np.where(before, 1e6, 1e6 * shares_ratio), index=dates)
    assert cap.notna().sum() > 300
    assert np.allclose(cap.dropna(), truth[cap.notna()], rtol=1e-12)
