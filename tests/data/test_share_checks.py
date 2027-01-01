"""Share counts that cannot be right: wrong units, one class only, an echo of a split, no count at all."""
import numpy as np
import pandas as pd
import pytest

from factorlab.data.share_checks import SHARES_PER_RECEIPT, plausible_counts, repair_market_caps, shares_per_receipt

DAYS = pd.bdate_range("2022-01-03", periods=900)


def _counts(*steps):
    """Counts that change on the given row numbers: ``(0, 90.0), (300, 90000.0)``."""
    out = pd.Series(np.nan, index=DAYS)
    for (start, value), end in zip(steps, [*(s for s, _ in steps[1:]), len(DAYS)]):
        out.iloc[start:end] = value
    return out


def test_count_filed_in_the_wrong_unit_is_replaced_by_the_one_before():
    counts = _counts((0, 90.0), (300, 90_000.0), (365, 89.0))
    fixed, done = plausible_counts(counts)
    assert (fixed.iloc[300:365] == 90.0).all()
    assert (done.iloc[300:365] == "corrected").all()
    assert (done.iloc[:300] == "").all() and (done.iloc[365:] == "").all()
    assert fixed.iloc[-1] == 89.0


def test_second_reading_decides_when_there_is_one():
    counts = _counts((0, 90.0), (300, 900.0))
    agrees = _counts((0, 88.0), (299, 880.0))
    fixed, done = plausible_counts(counts, agrees)           # both say so: the company has issued shares
    assert (done == "").all() and fixed.iloc[400] == 900.0
    against = _counts((0, 88.0))
    fixed, _ = plausible_counts(counts, against)
    assert fixed.iloc[400] == 88.0


def test_wrong_first_count_is_caught_by_the_second_reading():
    fixed, done = plausible_counts(_counts((0, 0.09), (65, 90.0)), _counts((0, 89.0)))
    assert (fixed.iloc[:65] == 89.0).all() and (done.iloc[:65] == "corrected").all()
    assert fixed.iloc[65] == 90.0


def test_echo_of_a_split_is_no_growth():
    split = [(DAYS[290], 4.0)]
    fixed, done = plausible_counts(_counts((0, 100.0), (300, 400.0), (360, 101.0)), splits=split)
    assert (fixed.iloc[300:360] == 100.0).all()
    assert (done.iloc[300:360] == "corrected").all()
    # Without a split a fourfold count is within the limit and stays
    fixed, _ = plausible_counts(_counts((0, 100.0), (300, 400.0), (360, 101.0)))
    assert (fixed.iloc[300:360] == 400.0).all()


def test_doubt_ends_and_so_does_the_stand_in():
    fixed, done = plausible_counts(_counts((0, 90.0), (300, 900.0)), patience=100)
    assert (done.iloc[300:401] == "corrected").all()
    assert (fixed.iloc[401:] == 900.0).all()
    fixed, done = plausible_counts(_counts((0, 90.0), (300, np.nan)), keep=200)
    assert (fixed.iloc[300:500] == 90.0).all() and (done.iloc[300:500] == "carried").all()
    assert fixed.iloc[500:].isna().all()


def test_nothing_later_is_used():
    counts = _counts((0, 90.0), (300, 90_000.0), (365, 89.0), (600, np.nan))
    fixed, _ = plausible_counts(counts)
    for cut in (301, 340, 366, 650):
        early, _ = plausible_counts(counts.iloc[:cut])
        pd.testing.assert_series_equal(early, fixed.iloc[:cut])


def test_receipts():
    index = pd.MultiIndex.from_product([DAYS[:3], ["PDD", "AAPL"]], names=["date", "ticker"])
    out = shares_per_receipt(index)
    assert out.xs("PDD", level=1).eq(SHARES_PER_RECEIPT["PDD"][0][0]).all()
    assert out.xs("AAPL", level=1).eq(1.0).all()
    moved = shares_per_receipt(index, {"PDD": ((2.0, str(DAYS[1].date())), (4.0, None))})
    assert moved.xs("PDD", level=1).tolist() == [2.0, 2.0, 4.0]


def _panel(counts, price, caps_of=("PKG", "AAA")):
    index = pd.MultiIndex.from_product([DAYS, list(caps_of)], names=["date", "ticker"])
    px = pd.Series([price[t].loc[d] for d, t in index], index=index)
    n = pd.Series([counts[t].loc[d] for d, t in index], index=index)
    return pd.DataFrame({"mkt_cap": px * n}, index=index), px


def test_market_values_are_repaired_and_reported():
    rng = np.random.default_rng(0)
    price = {t: pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS)))), index=DAYS) for t in ("PKG", "AAA")}
    counts = {"PKG": _counts((0, 90e6), (300, 90e9), (365, 89e6)), "AAA": _counts((0, 10e6), (200, 11e6))}
    panel, px = _panel(counts, price)
    cap, touched = repair_market_caps(panel, px)
    mine = cap.xs("PKG", level=1)
    np.testing.assert_allclose(mine.iloc[300:365], 90e6 * price["PKG"].iloc[300:365])
    pd.testing.assert_series_equal(cap.xs("AAA", level=1), panel["mkt_cap"].xs("AAA", level=1))
    assert touched["ticker"].tolist() == ["PKG"]
    row = touched.iloc[0]
    assert row["what"] == "corrected" and row["factor"] == pytest.approx(1000.0) and row["first"] == DAYS[300] and row["last"] == DAYS[364]


def test_shell_company_is_no_measure_for_what_it_becomes():
    price = {t: pd.Series(50.0, index=DAYS) for t in ("NEW", "AAA")}
    counts = {"NEW": _counts((0, 100.0), (130, 500e6)), "AAA": _counts((0, 10e6))}
    panel, px = _panel(counts, price, ("NEW", "AAA"))
    cap, touched = repair_market_caps(panel, px)
    assert cap.loc[(DAYS[200], "NEW")] == pytest.approx(25e9)
    assert touched.empty
