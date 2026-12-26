"""
Tests of the short selling factors (`factorlab.factors.library.equity.shorting`).

Each factor is compared with an independent pandas computation, on a hand-made case and on a simulated
market; a share split is simulated to check that FINRA's as-traded share counts and the panel's restated
ones are put on one basis; inputs after a cut date are replaced to check that nothing looks ahead; and the
whole chain from FINRA reports to a factor is run to check that a short interest value is never used before
FINRA disseminated it. No network.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources.finra import (
    FINRA_DISSEMINATION_LAG,
    finra_settlement_dates,
    finra_short_panel,
    short_interest_available_date,
    us_exchange_holidays,
)
from factorlab.factors.library.equity import shorting
from factorlab.factors.library.equity._wide import PanelView
from factorlab.factors.library.equity.catalog import EQUITY_FACTORS, HOLDING_BARS, EquityFactorSpec
from factorlab.factors.library.equity.factor import EquityCharacteristic, available_equity_factors, compute_equity_factors
from factorlab.factors.library.equity.shorting import (
    abnormal_short_volume,
    days_to_cover,
    short_interest_change,
    short_interest_ratio,
    short_volume_ratio,
)

FACTORS = {
    "short_volume_ratio": short_volume_ratio, "abnormal_short_volume": abnormal_short_volume,
    "short_interest_ratio": short_interest_ratio, "days_to_cover": days_to_cover,
    "short_interest_change": short_interest_change,
}
#: The catalogue entries proposed for these factors (the lead adds them to catalog.py).
SPECS = [
    EquityFactorSpec("short_volume_ratio", shorting.short_volume_ratio, "shorting", "published", -1, "fast",
                     ("short_volume", "short_total_volume"), "Diether, Lee and Werner (2009); Boehmer, Jones and Zhang (2008)"),
    EquityFactorSpec("abnormal_short_volume", shorting.abnormal_short_volume, "shorting", "new", -1, "fast",
                     ("short_volume", "short_total_volume"), "factorlab (2026), after Diether, Lee and Werner (2009)"),
    EquityFactorSpec("short_interest_ratio", shorting.short_interest_ratio, "shorting", "published", -1, "medium",
                     ("short_interest", "mkt_cap"), "Asquith, Pathak and Ritter (2005)"),
    EquityFactorSpec("days_to_cover", shorting.days_to_cover, "shorting", "published", -1, "medium",
                     ("short_interest", "volume"), "Hong, Li, Ni, Scheinkman and Yan (2015)"),
    EquityFactorSpec("short_interest_change", shorting.short_interest_change, "shorting", "new", -1, "medium",
                     ("short_interest", "short_interest_settlement", "mkt_cap"), "factorlab (2026)"),
]


# ------------------------------------------------------------------------------------------------ simulated market
def make_market(n_dates: int = 320, n_assets: int = 8, seed: int = 0, split: Optional[Dict[str, float]] = None,
                report_every: int = 10, lag: int = 8) -> SimpleNamespace:
    """
    A market with FINRA-style short selling columns, and the same quantities in constant shares.

    ``split = {"asset": j, "row": r, "ratio": R}`` splits stock ``j`` ``R`` for 1 on row ``r``: from that row
    the traded price is divided by ``R`` and every share count as traded (shares outstanding, volume, FINRA's
    two volumes, a short position settled on or after the row) is multiplied by it. The panel carries what a
    real one does: FINRA's numbers as traded, ``volume`` restated for the split, ``close_unadj``, ``mkt_cap``
    and ``split_factor``. A report settles on rows 3, 13, 23 ... and is on the panel ``lag`` rows later.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    tickers = [f"S{i:02d}" for i in range(n_assets)]
    factor = np.ones((n_dates, n_assets))                                   # the panel's split_factor
    if split is not None:
        factor[: int(split["row"]), int(split["asset"])] = float(split["ratio"])
    common = SimpleNamespace()                                              # everything in today's shares
    common.price = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (n_dates, n_assets)), axis=0))
    common.shares = np.tile(rng.uniform(1e8, 5e8, n_assets), (n_dates, 1)) * np.exp(np.cumsum(rng.normal(0, 1e-4, (n_dates, n_assets)), axis=0))
    common.volume = rng.lognormal(13.0, 0.4, (n_dates, n_assets))
    daily_ratio = np.clip(0.45 + 0.08 * rng.normal(size=(n_dates, n_assets)), 0.05, 0.95)
    common.total = 0.4 * common.volume
    common.short = daily_ratio * common.total
    # reports: a position (share of the shares outstanding) per settlement row
    settle_rows = np.arange(3, n_dates, report_every)
    share = rng.uniform(0.01, 0.10, (len(settle_rows), n_assets))
    common.position = share * common.shares[settle_rows]                    # reports x assets, today's shares
    known = np.searchsorted(settle_rows + lag, np.arange(n_dates), side="right") - 1   # latest report on the panel, per row
    common.known_position = np.where(known[:, None] >= 0, common.position[np.clip(known, 0, None)], np.nan)
    common.previous_position = np.where(known[:, None] >= 1, common.position[np.clip(known - 1, 0, None)], np.nan)
    settlement_row = np.where(known >= 0, settle_rows[np.clip(known, 0, None)], -1)
    as_traded_position = common.position / factor[settle_rows]              # what FINRA publishes
    data = {
        "close": common.price, "close_unadj": common.price * factor, "split_factor": factor,
        "volume": common.volume, "mkt_cap": common.price * common.shares,
        "short_volume": common.short / factor, "short_total_volume": common.total / factor,
        "short_interest": np.where(known[:, None] >= 0, as_traded_position[np.clip(known, 0, None)], np.nan),
    }
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    panel = pd.DataFrame({name: values.reshape(-1) for name, values in data.items()}, index=index)
    settlement = np.where(settlement_row >= 0, dates.to_numpy()[np.clip(settlement_row, 0, None)], np.datetime64("NaT", "ns"))
    panel["short_interest_settlement"] = np.repeat(settlement.astype("datetime64[ns]"), n_assets)
    panel["in_universe"] = True
    return SimpleNamespace(panel=panel, dates=dates, tickers=tickers, common=common, settle_rows=settle_rows, known=known,
                           lag=lag, frame=lambda a: pd.DataFrame(a, index=dates, columns=tickers))


def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    return panel[column].unstack()


def pooled_ratio(short: pd.DataFrame, total: pd.DataFrame, window: int = 5, need: int = 3) -> pd.DataFrame:
    """sum(short) / sum(total) over the last ``window`` rows, counting the days on which both are known."""
    ok = short.notna() & total.notna() & (total > 0)
    count = ok.astype(float).rolling(window, min_periods=1).sum()
    out = short.where(ok).rolling(window, min_periods=1).sum() / total.where(ok).rolling(window, min_periods=1).sum()
    return out.where(count >= need)


def change_by_loop(panel: pd.DataFrame, max_gap_days: int = 20) -> pd.DataFrame:
    """Change of the position between the two latest reports over the shares of the day, stock by stock, row by row."""
    interest, settlement = wide(panel, "short_interest"), wide(panel, "short_interest_settlement")
    shares = wide(panel, "mkt_cap") / wide(panel, "close_unadj" if "close_unadj" in panel.columns else "close")
    out = pd.DataFrame(np.nan, index=interest.index, columns=interest.columns)
    for ticker in interest.columns:
        current, previous = None, None
        for day in interest.index:
            value, date = interest.at[day, ticker], settlement.at[day, ticker]
            if pd.isna(value) or pd.isna(date):
                continue
            if current is None or date != current[1]:
                previous, current = current, (value, date)
            if previous is not None and 0 < (current[1] - previous[1]).days <= max_gap_days:
                out.at[day, ticker] = (current[0] - previous[0]) / shares.at[day, ticker]
    return out


def compute(panel: pd.DataFrame, name: str, **params) -> pd.DataFrame:
    view = PanelView(panel)
    return view.frame(FACTORS[name](view, **params))


def same(a, b, rtol: float = 1e-10) -> bool:
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=0.0, equal_nan=True))


def rank_ic(factor: pd.DataFrame, forward_return: pd.DataFrame) -> pd.Series:
    return factor.rank(axis=1).corrwith(forward_return.rank(axis=1), axis=1).dropna()


# ------------------------------------------------------------------------------------------------ hand-made case
def hand_panel() -> pd.DataFrame:
    """One stock, eight days. 10,000 shares at 5 dollars; 500 shares trade a day; reports settle on days 0 and 3."""
    dates = pd.bdate_range("2026-03-02", periods=8)
    panel = pd.DataFrame({
        "close": 5.0, "mkt_cap": 50_000.0, "volume": 500.0,
        "short_volume": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], "short_total_volume": 100.0,
        "short_interest": [np.nan, 1000.0, 1000.0, 1000.0, 1000.0, 1500.0, 1500.0, 1500.0],
        "short_interest_settlement": [pd.NaT] + [dates[0]] * 4 + [dates[3]] * 3,
    }, index=pd.MultiIndex.from_product([dates, ["ONE"]], names=["date", "ticker"]))
    return panel


def test_each_factor_gives_the_value_worked_out_by_hand_on_one_stock():
    panel = hand_panel()
    ratio = compute(panel, "short_volume_ratio")["ONE"].tolist()
    # sums of the last five days: 60/300 after three days, then 100/400, 150/500, 200/500, 250/500, 300/500
    assert np.isnan(ratio[0]) and np.isnan(ratio[1])
    assert np.allclose(ratio[2:], [0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
    assert np.allclose(compute(panel, "short_volume_ratio", window=1)["ONE"], np.arange(1, 9) / 10.0)
    # 1,000 of 10,000 shares, then 1,500
    level = compute(panel, "short_interest_ratio")["ONE"].tolist()
    assert np.isnan(level[0]) and np.allclose(level[1:], [0.1] * 4 + [0.15] * 3)
    # 1,000 shares short at 500 shares a day is two days; a one-day window needs no history
    cover = compute(panel, "days_to_cover", window=3, min_periods=3)["ONE"].tolist()
    assert np.isnan(cover[0]) and np.isnan(cover[1]) and np.allclose(cover[2:], [2.0] * 3 + [3.0] * 3)
    assert np.allclose(compute(panel, "days_to_cover", window=1)["ONE"].tolist()[1:], [2.0] * 4 + [3.0] * 3)
    # 500 more shares short between the two reports (three days apart), over 10,000 shares
    change = compute(panel, "short_interest_change")["ONE"].tolist()
    assert all(np.isnan(x) for x in change[:5]) and np.allclose(change[5:], [0.05] * 3)
    assert compute(panel, "short_interest_change", max_gap_days=2).isna().all().all()            # further apart than allowed
    # the surprise: days 7's ratio of the last two days against the three days before them
    surprise = compute(panel, "abnormal_short_volume", window=2, baseline=3, min_baseline=3)["ONE"]
    daily = np.arange(1, 9) / 10.0
    expected = ((70.0 + 80.0) / 200.0 - daily[3:6].mean()) / daily[3:6].std(ddof=1)
    assert np.isclose(surprise.iloc[7], expected) and surprise.iloc[:4].isna().all()


# ------------------------------------------------------------------------------------------------ definitions
def test_each_factor_equals_an_independent_pandas_computation_on_a_market_without_splits():
    market = make_market(seed=1)
    panel = market.panel.copy()
    rng = np.random.default_rng(3)
    hole = rng.random(len(panel)) < 0.05                                     # days without a FINRA row
    panel.loc[hole, ["short_volume", "short_total_volume"]] = np.nan
    panel.loc[rng.random(len(panel)) < 0.03, "volume"] = np.nan
    short, total = wide(panel, "short_volume"), wide(panel, "short_total_volume")
    interest, shares = wide(panel, "short_interest"), wide(panel, "mkt_cap") / wide(panel, "close_unadj")

    assert same(compute(panel, "short_volume_ratio"), pooled_ratio(short, total))
    assert same(compute(panel, "short_volume_ratio", window=10, min_periods=10), pooled_ratio(short, total, 10, 10))

    daily = short / total
    expected = (pooled_ratio(short, total) - daily.rolling(63, min_periods=42).mean().shift(5)) / daily.rolling(63, min_periods=42).std().shift(5)
    got = compute(panel, "abnormal_short_volume")
    assert same(got, expected, rtol=1e-7) and got.notna().mean().mean() > 0.6
    expected = (pooled_ratio(short, total, 3, 2) - daily.rolling(40, min_periods=30).mean().shift(3)) / daily.rolling(40, min_periods=30).std().shift(3)
    assert same(compute(panel, "abnormal_short_volume", window=3, baseline=40, min_baseline=30), expected, rtol=1e-7)

    assert same(compute(panel, "short_interest_ratio"), interest / shares)
    volume = wide(panel, "volume")
    assert same(compute(panel, "days_to_cover"), interest / volume.rolling(21, min_periods=14).mean())
    assert same(compute(panel, "days_to_cover", window=5, min_periods=5), interest / volume.rolling(5, min_periods=5).mean())
    assert same(compute(panel, "short_interest_change"), change_by_loop(panel))
    # the simulated truth: the position of the latest report over the shares of the day
    truth = market.frame(market.common.known_position / market.common.shares)
    assert same(compute(panel, "short_interest_ratio"), truth)
    truth = market.frame((market.common.known_position - market.common.previous_position) / market.common.shares)
    assert same(compute(panel, "short_interest_change"), truth, rtol=1e-8)


def test_a_one_session_window_reduces_each_flow_factor_to_the_daily_numbers():
    panel = make_market(n_dates=120, seed=2).panel
    daily = wide(panel, "short_volume") / wide(panel, "short_total_volume")
    assert same(compute(panel, "short_volume_ratio", window=1), daily)
    assert same(compute(panel, "days_to_cover", window=1), wide(panel, "short_interest") / wide(panel, "volume"))
    # with equal total volume every day the pooled ratio is the plain mean of the daily ratios
    flat = panel.copy()
    flat["short_volume"] = flat["short_volume"] / flat["short_total_volume"] * 1000.0
    flat["short_total_volume"] = 1000.0
    assert same(compute(flat, "short_volume_ratio", min_periods=5), daily.rolling(5).mean())
    # without splits the panel's volume is the traded volume: the two volume conventions agree
    assert same(compute(panel, "days_to_cover", adjusted_volume=False), compute(panel, "days_to_cover"))
    # and the split columns can be left out altogether
    bare = panel.drop(columns=["split_factor", "close_unadj"])
    for name in FACTORS:
        assert same(compute(bare, name), compute(panel, name)), name


# ------------------------------------------------------------------------------------------------ splits
def test_a_split_leaves_every_factor_equal_to_its_value_in_constant_shares():
    split = {"asset": 2, "row": 157, "ratio": 4.0}                           # row 157: between a settlement (153) and its release (161)
    market = make_market(seed=4, split=split)
    panel, common, name = market.panel, market.common, market.tickers[2]
    assert wide(panel, "split_factor")[name].iloc[156] == 4.0 and wide(panel, "split_factor")[name].iloc[157] == 1.0
    # FINRA's numbers are as traded: before the split a quarter of the restated ones
    assert np.isclose(wide(panel, "short_total_volume")[name].iloc[100] * 4.0, common.total[100, 2])

    truth = {
        "short_volume_ratio": pooled_ratio(market.frame(common.short), market.frame(common.total)),
        "short_interest_ratio": market.frame(common.known_position / common.shares),
        "days_to_cover": market.frame(common.known_position) / market.frame(common.volume).rolling(21, min_periods=14).mean(),
        "short_interest_change": market.frame((common.known_position - common.previous_position) / common.shares),
    }
    daily = market.frame(common.short / common.total)
    truth["abnormal_short_volume"] = ((truth["short_volume_ratio"] - daily.rolling(63, min_periods=42).mean().shift(5))
                                      / daily.rolling(63, min_periods=42).std().shift(5))
    for factor, expected in truth.items():
        assert same(compute(panel, factor), expected, rtol=1e-7), factor

    # the same market without the split gives the same factors: a split carries no information
    plain = make_market(seed=4).panel
    for factor in FACTORS:
        assert same(compute(panel, factor), compute(plain, factor), rtol=1e-7), factor

    # what goes wrong without the care. On rows 161 to 170 the report in force settled on row 153, before the
    # split, and counts old shares: against the new share count it is four times too small.
    naive_level = wide(panel, "short_interest") / (wide(panel, "mkt_cap") / wide(panel, "close_unadj"))
    assert np.allclose(naive_level[name].iloc[161:171] * 4.0, truth["short_interest_ratio"][name].iloc[161:171])
    assert np.allclose(naive_level[name].iloc[171:], truth["short_interest_ratio"][name].iloc[171:])
    # before the split FINRA's position is in old shares and the restated volume in new ones
    naive_cover = wide(panel, "short_interest") / wide(panel, "volume").rolling(21, min_periods=14).mean()
    assert np.allclose(naive_cover[name].iloc[40:150] * 4.0, truth["days_to_cover"][name].iloc[40:150])
    # in the five-session window that holds the split the raw sums give the days after it four times the weight
    naive_ratio = pooled_ratio(wide(panel, "short_volume"), wide(panel, "short_total_volume"))
    assert not np.allclose(naive_ratio[name].iloc[157:161], truth["short_volume_ratio"][name].iloc[157:161], rtol=1e-4)
    assert same(naive_ratio.drop(columns=name), truth["short_volume_ratio"].drop(columns=name))

    # a panel whose volume is as traded is handled with adjusted_volume=False
    traded = panel.copy()
    traded["volume"] = traded["volume"] / traded["split_factor"]
    assert same(compute(traded, "days_to_cover", adjusted_volume=False), truth["days_to_cover"], rtol=1e-7)
    assert not same(compute(traded, "days_to_cover"), truth["days_to_cover"], rtol=1e-3)


@pytest.mark.parametrize("ratio", [1.281, 1.04, 6.665, 2.39])
def test_a_spin_off_listed_as_a_split_changes_no_share_count(ratio):
    """Yahoo multiplies the earlier split factor and the earlier volume by the ratio; the shares are the same."""
    market = make_market(seed=4)
    spun, name, row = market.panel.copy(), market.tickers[2], 157            # between a settlement (153) and its release (161)
    before = (spun.index.get_level_values(0) < market.dates[row]) & (spun.index.get_level_values(1) == name)
    spun.loc[before, "split_factor"] *= ratio
    spun.loc[before, "volume"] *= ratio
    for factor in FACTORS:
        assert same(compute(spun, factor), compute(market.panel, factor), rtol=1e-7), factor
    # ... and with a real split before and one after it
    both = make_market(seed=4, split={"asset": 2, "row": 120, "ratio": 4.0}).panel
    for column in ("split_factor", "volume"):
        both.loc[before, column] *= ratio
    for factor in FACTORS:
        assert same(compute(both, factor), compute(market.panel, factor), rtol=1e-7), factor
    # without the traded price: the split-adjusted price is lower before the spin-off, by the same ratio
    bare = spun.drop(columns="close_unadj")
    bare.loc[before, "close"] /= ratio
    assert same(compute(bare, "short_interest_ratio"), compute(market.panel, "short_interest_ratio"), rtol=1e-7)


def test_which_ratios_are_share_splits():
    splits = [2.0, 3.0, 4.0, 10.0, 50.0, 1.998, 2.002, 1.5, 1.25, 2.5, 4 / 3, 0.5, 0.125, 1 / 3, 0.02, 0.4725]
    spin_offs = [1.004, 1.04, 1.196, 1.2465, 1.253, 1.281, 1.324, 1.327, 1.3348, 1.489, 1.589, 1.806, 1.973, 2.39, 3.502, 6.665]
    assert all(shorting._is_share_split(ratio) for ratio in splits)
    assert not any(shorting._is_share_split(ratio) for ratio in spin_offs)


@pytest.mark.parametrize("row", [153, 11, 3, 161])
def test_a_split_on_a_settlement_row_or_on_the_row_that_first_shows_a_report_is_handled(row):
    """Row 153 and row 3 are settlement dates; rows 11 and 161 are the first rows on which a report is on the panel."""
    market = make_market(seed=6, split={"asset": 2, "row": row, "ratio": 4.0})
    panel, common, name = market.panel, market.common, market.tickers[2]
    assert row in market.settle_rows or row - market.lag in market.settle_rows
    truth = {
        "short_interest_ratio": market.frame(common.known_position / common.shares),
        "days_to_cover": market.frame(common.known_position) / market.frame(common.volume).rolling(21, min_periods=14).mean(),
        "short_interest_change": market.frame((common.known_position - common.previous_position) / common.shares),
    }
    for factor, expected in truth.items():
        got = compute(panel, factor)
        assert same(got, expected, rtol=1e-7), factor
        assert got[name].iloc[max(row - 2, 25): row + 12].notna().all(), factor
    # a position settled on the day of the split is already in new shares: the factor of that row applies, not the one before
    plain = make_market(seed=6).panel
    for factor in truth:
        assert same(compute(panel, factor), compute(plain, factor), rtol=1e-7), factor


def test_the_split_factor_is_carried_over_the_rows_a_stock_lacks():
    """A stock without rows around a settlement date: the report is restated with the factor of its last row before it."""
    market = make_market(seed=7, split={"asset": 2, "row": 100, "ratio": 2.0})
    panel, common, name = market.panel, market.common, market.tickers[2]
    assert 153 in market.settle_rows
    gone = panel.index.get_level_values(0).isin(market.dates[150:157]) & (panel.index.get_level_values(1) == name)
    holed = panel[~gone]
    expected = market.frame(common.known_position / common.shares)
    got = compute(holed, "short_interest_ratio")
    # rows 161 to 170 show the report settled on row 153, on which the stock has no row
    assert got[name].iloc[161:171].notna().all()
    assert same(got[name].iloc[161:171], expected[name].iloc[161:171], rtol=1e-7)
    assert same(got.drop(columns=name), expected.drop(columns=name), rtol=1e-7)
    change = compute(holed, "short_interest_change")
    assert same(change[name].iloc[161:181], market.frame((common.known_position - common.previous_position) / common.shares)[name].iloc[161:181], rtol=1e-7)


def test_the_gap_rule_blanks_no_change_on_finras_own_calendar():
    """Consecutive settlement dates are 13 to 19 days apart from 2018 to 2029: the default gap of 20 keeps them all."""
    settlements = finra_settlement_dates("2018-01-01", "2029-12-31")
    gaps = np.diff(settlements.values).astype("timedelta64[D]").astype(int)
    assert gaps.min() == 13 and gaps.max() == 19 and len(settlements) == 288
    days = pd.bdate_range("2018-01-02", "2029-12-31")
    reports = pd.DataFrame(
        {"short_interest": 1e6 + 1e4 * np.arange(len(settlements)), "days_to_cover": 2.0},
        index=pd.MultiIndex.from_product([settlements, ["AAA"]], names=["settlement_date", "ticker"]),
    )
    volumes = pd.DataFrame({"short_volume": 1.0, "short_total_volume": 2.0},
                           index=pd.MultiIndex.from_product([days, ["AAA"]], names=["date", "ticker"]))
    panel = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=reports)
    panel["close"], panel["mkt_cap"], panel["volume"], panel["in_universe"] = 10.0, 1e9, 1e6, True
    change = compute(panel, "short_interest_change")["AAA"]
    second = short_interest_available_date(settlements[1])
    assert change[:second].iloc[:-1].isna().all()
    assert change[second:].notna().all() and np.allclose(change[second:], 1e4 / 1e8)
    # a missing report is a gap of 26 days or more, which the rule does blank
    thinned = reports.drop(index=settlements[10], level=0)
    holed = finra_short_panel((days, ["AAA"]), short_volume=volumes, short_interest=thinned)
    holed["close"], holed["mkt_cap"], holed["volume"], holed["in_universe"] = 10.0, 1e9, 1e6, True
    blanked = compute(holed, "short_interest_change")["AAA"]
    first_after = short_interest_available_date(settlements[11])
    assert blanked[first_after: short_interest_available_date(settlements[12]) - pd.Timedelta(days=1)].isna().all()
    assert blanked[second:].isna().sum() < 25
    with pytest.raises(AssertionError):
        assert compute(panel, "short_interest_change", max_gap_days=15)["AAA"][second:].notna().all()


def test_a_split_that_happens_later_does_not_change_the_values_before_it():
    market = make_market(seed=5, split={"asset": 1, "row": 90, "ratio": 2.0})
    panel = market.panel
    cut = market.dates[219]
    # the same panel downloaded after a 3-for-1 split of stock 1 on row 220: every earlier split factor and
    # every earlier restated volume of that stock is three times larger, the traded quantities are the same
    later = panel.copy()
    earlier = (later.index.get_level_values(0) <= cut) & (later.index.get_level_values(1) == market.tickers[1])
    later.loc[earlier, "split_factor"] *= 3.0
    later.loc[earlier, "volume"] *= 3.0
    later.loc[earlier, "close"] /= 3.0
    for factor in FACTORS:
        a, b = compute(panel, factor).loc[:cut], compute(later, factor).loc[:cut]
        assert a[market.tickers[1]].notna().any(), factor
        # equal up to rounding (the surprise is a difference of two ratios, hence the absolute tolerance)
        assert np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True), factor
        assert not np.array_equal(wide(panel, "split_factor").loc[:cut].to_numpy(), wide(later, "split_factor").loc[:cut].to_numpy())


def test_short_interest_is_missing_where_its_share_basis_cannot_be_known():
    market = make_market(n_dates=80, seed=6)
    panel = market.panel.copy()
    first = market.dates[market.lag + 3]                                    # first row with a report
    # a report that settled before the panel starts: its split factor is not in the panel
    old = panel.copy()
    rows = old.index.get_level_values(0) == first
    old.loc[rows, "short_interest_settlement"] = market.dates[0] - pd.Timedelta(days=7)
    assert compute(old, "short_interest_ratio").loc[first].isna().all()
    assert compute(old.drop(columns=["split_factor"]), "short_interest_ratio").loc[first].notna().all()   # no splits assumed
    # a settlement date after the row's own date cannot have been known: never used
    future = panel.copy()
    future.loc[rows, "short_interest_settlement"] = first + pd.Timedelta(days=1)
    for factor in ("short_interest_ratio", "days_to_cover", "short_interest_change"):
        assert compute(future, factor, **({"window": 3} if factor == "days_to_cover" else {})).loc[first].isna().all(), factor
    # without the settlement column the position is read in shares of the row's date
    undated = panel.drop(columns=["short_interest_settlement"])
    assert same(compute(undated, "short_interest_ratio"), compute(panel, "short_interest_ratio"))
    assert compute(undated, "short_interest_change").isna().all().all()     # the reports cannot be told apart


# ------------------------------------------------------------------------------------------------ no look-ahead
@pytest.mark.parametrize("name", list(FACTORS))
def test_replacing_everything_after_a_cut_date_leaves_the_factor_up_to_the_cut_unchanged(name):
    market = make_market(seed=7, split={"asset": 3, "row": 200, "ratio": 5.0})
    base = market.panel
    rng = np.random.default_rng(11)
    for cut_row in (150, 199, 205, 260):
        cut = market.dates[cut_row]
        changed = base.copy()
        after = changed.index.get_level_values(0) > cut
        numeric = [c for c in changed.columns if c not in ("short_interest_settlement", "in_universe")]
        changed.loc[after, numeric] = changed.loc[after, numeric].to_numpy() * rng.uniform(0.3, 3.0, (int(after.sum()), len(numeric)))
        shift = pd.to_timedelta(rng.integers(-9, 1, int(after.sum())), unit="D")
        changed.loc[after, "short_interest_settlement"] = (changed.loc[after, "short_interest_settlement"] + shift).to_numpy()
        a, b = compute(base, name), compute(changed, name)
        assert a.loc[:cut].notna().any().any()
        assert np.array_equal(a.loc[:cut].to_numpy(), b.loc[:cut].to_numpy(), equal_nan=True)
        assert not np.array_equal(a.loc[cut:].to_numpy(), b.loc[cut:].to_numpy(), equal_nan=True)


def test_a_short_interest_report_moves_no_factor_before_finra_disseminated_it():
    days = pd.bdate_range("2026-09-01", "2027-01-29").difference(us_exchange_holidays("2026-09-01", "2027-01-31"))
    tickers = ["AAA", "BBB", "CCC", "DDD"]
    rng = np.random.default_rng(8)
    settlements = finra_settlement_dates("2026-07-15", "2027-01-15")
    reports = pd.DataFrame(
        {"short_interest": rng.uniform(1e6, 9e6, len(settlements) * len(tickers)), "days_to_cover": 2.0},
        index=pd.MultiIndex.from_product([settlements, tickers], names=["settlement_date", "ticker"]))
    index = pd.MultiIndex.from_product([days, tickers], names=["date", "ticker"])
    total = rng.uniform(1e5, 2e5, len(index))
    volumes = pd.DataFrame({"short_volume": total * rng.uniform(0.3, 0.7, len(index)), "short_total_volume": total}, index=index)
    prices = pd.DataFrame({"close": 20.0 + rng.random(len(index)), "volume": rng.uniform(1e6, 2e6, len(index)), "mkt_cap": 2e9}, index=index)

    def factors(report_table: pd.DataFrame, **kwargs) -> Dict[str, pd.DataFrame]:
        panel = prices.join(finra_short_panel(index, short_volume=volumes, short_interest=report_table, **kwargs))
        return {name: compute(panel, name) for name in ("short_interest_ratio", "days_to_cover", "short_interest_change")}

    target = pd.Timestamp("2026-11-13")                                     # FINRA: published on 24 November, after the close
    published = short_interest_available_date(target, FINRA_DISSEMINATION_LAG)
    assert published == pd.Timestamp("2026-11-24")
    revised = reports.copy()
    revised.loc[revised.index.get_level_values(0) == target, "short_interest"] *= 1.5
    for kwargs, first_use in (({}, "2026-11-25"), ({"lag_business_days": 7}, "2026-11-24"), ({"wait_for_file": True}, "2026-11-30"),
                              ({"lag_business_days": 12}, "2026-12-02")):
        before, after = factors(reports, **kwargs), factors(revised, **kwargs)
        for name in before:
            moved = ~np.isclose(before[name], after[name], rtol=1e-12, equal_nan=True).all(axis=1)
            moved_days = before[name].index[moved]
            assert moved_days.min() == pd.Timestamp(first_use), (name, kwargs)
            assert moved_days.min() >= published, (name, kwargs)             # never before the dissemination date
    # and on every row the level is the report FINRA had published by then, nothing newer
    panel = prices.join(finra_short_panel(index, short_volume=volumes, short_interest=reports, lag_business_days=7))
    known = panel.reset_index().dropna(subset=["short_interest_settlement"])
    assert len(known) == len(panel)
    assert (known["date"].to_numpy() >= short_interest_available_date(pd.DatetimeIndex(known["short_interest_settlement"]), 7).to_numpy()).all()
    level = compute(panel, "short_interest_ratio")
    position = reports["short_interest"].unstack().reindex(pd.DatetimeIndex(wide(panel, "short_interest_settlement")["AAA"]))["AAA"]
    assert same(level["AAA"], position.to_numpy() / (2e9 / wide(panel, "close")["AAA"].to_numpy()))


# ------------------------------------------------------------------------------------------------ edge cases
def test_missing_inputs_give_missing_values_and_never_zero():
    market = make_market(n_dates=120, seed=9)
    panel = market.panel
    blank = panel.copy()
    blank[["short_volume", "short_total_volume", "short_interest"]] = np.nan
    blank["short_interest_settlement"] = pd.NaT
    for name in FACTORS:
        assert compute(blank, name).isna().all().all(), name
    # a panel that never had the columns behaves the same way
    prices_only = panel[["close", "volume", "mkt_cap"]]
    for name in FACTORS:
        assert compute(prices_only, name).isna().all().all(), name
    # short interest without a capitalization or a volume: unknown, not a ratio to something else
    assert compute(panel.drop(columns=["mkt_cap"]), "short_interest_ratio").isna().all().all()
    assert compute(panel.drop(columns=["mkt_cap"]), "short_interest_change").isna().all().all()
    assert compute(panel.drop(columns=["volume"]), "days_to_cover").isna().all().all()
    # a day without reported trades (total of zero) or with a negative number does not count as a day
    odd = panel.copy()
    day = market.dates[60]
    odd.loc[odd.index.get_level_values(0) == day, ["short_volume", "short_total_volume"]] = 0.0
    assert same(compute(odd, "short_volume_ratio", window=1).loc[day], np.full(len(market.tickers), np.nan))
    assert compute(odd, "short_volume_ratio").loc[day].notna().all()         # the other four days carry the window
    negative = panel.copy()
    negative.loc[negative.index.get_level_values(0) == day, "short_volume"] = -5.0
    assert compute(negative, "short_volume_ratio", window=1).loc[day].isna().all()
    # a stock whose ratio never moves has no surprise to measure
    flat = panel.copy()
    flat["short_volume"] = 0.5 * flat["short_total_volume"]
    assert compute(flat, "abnormal_short_volume").isna().all().all()
    # zero trading volume: days to cover is unknown, not infinite
    still = panel.copy()
    still["volume"] = 0.0
    assert compute(still, "days_to_cover").isna().all().all()
    # the first rows of each factor are missing until the window is filled, and the result has the panel's shape
    assert compute(panel, "short_volume_ratio").iloc[:2].isna().all().all() and compute(panel, "short_volume_ratio").iloc[2:].notna().all().all()
    assert compute(panel, "days_to_cover").iloc[:13].isna().all().all()
    assert compute(panel, "abnormal_short_volume").shape == (120, len(market.tickers))
    # the panel is not changed
    before = panel.copy()
    for name in FACTORS:
        compute(panel, name)
    pd.testing.assert_frame_equal(panel, before)


def test_bad_parameters_are_refused_with_the_value_in_the_message():
    view = PanelView(make_market(n_dates=40, seed=10).panel)
    with pytest.raises(ValueError, match="window must be at least 1, got 0"):
        short_volume_ratio(view, window=0)
    with pytest.raises(TypeError, match="window must be an integer, got 2.5"):
        short_volume_ratio(view, window=2.5)
    with pytest.raises(ValueError, match="min_periods=6 is larger than its window of 5"):
        short_volume_ratio(view, min_periods=6)
    with pytest.raises(ValueError, match="baseline must be at least 2"):
        abnormal_short_volume(view, baseline=1)
    with pytest.raises(ValueError, match="min_baseline=70 is larger than its window of 63"):
        abnormal_short_volume(view, min_baseline=70)
    with pytest.raises(ValueError, match="window must be at least 1, got -3"):
        days_to_cover(view, window=-3)
    with pytest.raises(TypeError, match="adjusted_volume must be True or False"):
        days_to_cover(view, adjusted_volume="yes")
    with pytest.raises(ValueError, match="max_gap_days must be at least 1"):
        short_interest_change(view, max_gap_days=0)
    with pytest.raises(TypeError, match="max_gap_days must be an integer"):
        short_interest_change(view, max_gap_days=True)


# ------------------------------------------------------------------------------------------------ known answers
def test_a_planted_effect_is_found_with_the_right_sign_and_noise_gives_nothing():
    market = make_market(n_dates=520, n_assets=40, seed=12)
    panel = market.panel
    rng = np.random.default_rng(13)
    daily = wide(panel, "short_volume") / wide(panel, "short_total_volume")
    z_flow = (daily - 0.45) / 0.08                                          # today's short-sale share, standardised
    level = market.frame(market.common.known_position / market.common.shares)
    z_level = level.sub(level.mean(axis=1), axis=0).div(level.std(axis=1), axis=0).fillna(0.0)
    noise = pd.DataFrame(rng.normal(0.0, 0.02, daily.shape), index=daily.index, columns=daily.columns)
    # tomorrow's return (written on today's row) falls with today's shorting flow, or with the level of short
    # interest known today, or with neither
    after_nothing = noise.shift(-1)
    after_flow = -0.004 * z_flow + after_nothing
    after_level = -0.004 * z_level + after_nothing
    for name in ("short_volume_ratio", "abnormal_short_volume"):
        factor = compute(panel, name)
        assert rank_ic(factor, after_flow).mean() < -0.04, name            # the catalogue sign is -1
        assert abs(rank_ic(factor, after_nothing).mean()) < 0.03, name
    for name in ("short_interest_ratio", "days_to_cover"):
        factor = compute(panel, name)
        assert rank_ic(factor, after_level).mean() < -0.04, name
        assert abs(rank_ic(factor, after_nothing).mean()) < 0.03, name
    # the change picks up a return that follows the change of the position, and not one that follows the level
    change = compute(panel, "short_interest_change")
    z_change = change.sub(change.mean(axis=1), axis=0).div(change.std(axis=1), axis=0).fillna(0.0)
    assert rank_ic(change, -0.004 * z_change + after_nothing).mean() < -0.04
    assert abs(rank_ic(change, after_nothing).mean()) < 0.03
    # the surprise is the ratio with the stock's own level taken out: a constant difference between stocks,
    # which carries the plain ratio, leaves it unchanged
    tilted = panel.copy()
    bump = pd.Series(np.linspace(0.6, 1.4, 40), index=market.tickers)
    tilted["short_volume"] = tilted["short_volume"] * bump.reindex(tilted.index.get_level_values(1)).to_numpy()
    spread = lambda frame: frame.mean().std()                                # dispersion of the stocks' average values
    assert spread(compute(tilted, "short_volume_ratio")) > 5.0 * spread(compute(panel, "short_volume_ratio"))
    scale = lambda frame: frame.mean().abs().mean()
    assert scale(compute(tilted, "abnormal_short_volume")) < 0.2 and scale(compute(panel, "abnormal_short_volume")) < 0.2


# ------------------------------------------------------------------------------------------------ the library around it
def test_the_proposed_catalogue_entries_run_through_the_library(monkeypatch):
    for spec in SPECS:
        monkeypatch.setitem(EQUITY_FACTORS, spec.name, spec)
        assert spec.sign == -1 and spec.theme == "shorting" and len(spec.description) > 20
        assert spec.holding_bars == HOLDING_BARS[spec.speed]
        if spec.origin == "new":
            assert spec.reference.startswith("factorlab") and spec.description.startswith("NEW (factorlab).")
    assert [s.name for s in SPECS] == list(FACTORS) and set(shorting.__all__) == set(FACTORS)
    assert [EQUITY_FACTORS[n].speed for n in FACTORS] == ["fast", "fast", "medium", "medium", "medium"]

    market = make_market(n_dates=200, seed=14, split={"asset": 0, "row": 120, "ratio": 2.0})
    panel = market.panel
    names = list(FACTORS)
    assert set(names) <= set(available_equity_factors(panel))
    values = compute_equity_factors(panel, names, universe_col="in_universe")
    assert list(values.columns) == names and values.index.equals(panel.index)
    for name in names:
        assert same(values[name].unstack(), compute(panel, name)), name
    oriented = compute_equity_factors(panel, names, oriented=True)
    assert same(oriented.to_numpy(), -values.to_numpy())
    assert (values.notna().mean() > 0.6).all() and (values.groupby(level=0).std().mean() > 0).all()
    # parameters reach the function, and a panel without the FINRA columns is refused by name
    wider = compute_equity_factors(panel, ["short_volume_ratio"], params={"short_volume_ratio": {"window": 10}})
    assert same(wider["short_volume_ratio"].unstack(), compute(panel, "short_volume_ratio", window=10))
    without = panel.drop(columns=["short_interest"])
    assert "days_to_cover" not in available_equity_factors(without) and "short_volume_ratio" in available_equity_factors(without)
    with pytest.raises(ValueError, match="needs column"):
        compute_equity_factors(without, ["short_interest_ratio"])
    # as a pipeline step
    step = EquityCharacteristic("days_to_cover", oriented=True, window=10)
    out = step.fit_transform(panel)
    assert same(out["days_to_cover"].unstack(), -compute(panel, "days_to_cover", window=10))
    assert step.inputs == ["close", "short_interest", "volume"]
