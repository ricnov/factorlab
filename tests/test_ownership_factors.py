"""
Tests of the factors built from insiders' trades and managers' holdings (`factorlab.factors.library.equity.ownership`) and of
the reversal of residual returns (`price.asymmetric_residual_reversal`): each against an independent pandas or least-squares
computation. No network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.library.equity import EQUITY_FACTORS, compute_equity_factors, ownership, price
from factorlab.factors.library.equity._wide import PanelView
from factorlab.factors.library.equity.simulate import simulate_equity_panel


@pytest.fixture(scope="module")
def panel():
    return simulate_equity_panel(n_dates=420, n_assets=45, seed=7)


def wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    return panel[column].unstack()


def test_the_catalogue_entries():
    names = [n for n, s in EQUITY_FACTORS.items() if s.theme == "ownership"]
    assert set(names) == set(ownership.__all__) and all(EQUITY_FACTORS[n].sign == 1 for n in names)
    assert {n for n in names if EQUITY_FACTORS[n].discrete} == {"insider_opportunistic_trading", "insider_silence"}
    reversal = EQUITY_FACTORS["asymmetric_residual_reversal"]
    assert (reversal.sign, reversal.speed, reversal.theme) == (-1, "fast", "reversal")


def test_insider_factors_add_up_the_news_of_a_quarter(panel):
    out = compute_equity_factors(panel, ["insider_opportunistic_trading", "insider_silence"])
    for name, plus, minus in (("insider_opportunistic_trading", "insider_buys", "insider_sales"),
                              ("insider_silence", "insider_silent_sellers", "insider_silent_buyers")):
        expected = (wide(panel, plus) - wide(panel, minus)).rolling(63, min_periods=63).sum()
        np.testing.assert_allclose(wide(out, name), expected, atol=1e-15)
        assert (expected == 0).sum().sum() > 0


def test_a_stock_that_lists_late_counts_from_its_first_day_and_a_gap_does_not_count_as_zero(panel):
    dates = panel.index.get_level_values(0).unique()
    late = panel[~((panel.index.get_level_values(1) == "S001") & (panel.index.get_level_values(0) < dates[200]))].copy()
    gap = (late.index.get_level_values(1) == "S002") & (late.index.get_level_values(0) == dates[250])
    late.loc[gap, "insider_buys"] = np.nan
    ticker = panel.index.get_level_values(1).unique()
    assert {"S001", "S002"} <= set(ticker)
    got = wide(compute_equity_factors(late, ["insider_opportunistic_trading"]), "insider_opportunistic_trading")
    flow = wide(panel, "insider_buys") - wide(panel, "insider_sales")
    assert got.loc[dates[210], "S001"] == pytest.approx(flow["S001"].iloc[200:211].sum())
    assert got["S002"].iloc[250:313].isna().all() and got["S002"].iloc[313:].notna().all() and got["S002"].iloc[249] == got["S002"].iloc[249]


def test_fund_factors_read_the_columns(panel):
    out = compute_equity_factors(panel, ["abnormal_fund_ownership", "fund_conviction", "ownership_breadth_change"])
    pd.testing.assert_series_equal(out["abnormal_fund_ownership"], panel["fund_ownership"] - panel["fund_ownership_usual"], check_names=False)
    for name in ("fund_conviction", "ownership_breadth_change"):
        pd.testing.assert_series_equal(out[name], panel[name])
    # the factors hand out copies: writing on one leaves the panel's column alone
    view = PanelView(panel)
    ownership.fund_conviction(view)[:] = 0.0
    assert np.abs(view.wide("fund_conviction")).sum() > 0


def test_both_sides_of_arbitrage(panel):
    out = compute_equity_factors(panel, ["net_arbitrage_trading", "informed_agreement", "abnormal_fund_ownership", "insider_opportunistic_trading",
                                         "short_interest_ratio"], universe_col="in_universe")
    ratio = wide(out, "short_interest_ratio")
    abnormal = ratio - (ratio.shift(63) + ratio.shift(126) + ratio.shift(189) + ratio.shift(252)) / 4
    np.testing.assert_allclose(wide(out, "net_arbitrage_trading"), wide(out, "abnormal_fund_ownership") - abnormal, atol=1e-14)
    parts = [wide(out, "abnormal_fund_ownership"), -abnormal, wide(out, "insider_opportunistic_trading")]
    known = np.logical_and.reduce([p.notna() for p in parts])
    ranks = [p.where(known).rank(axis=1) for p in parts]
    agreement, mean = wide(out, "informed_agreement"), sum(ranks) / 3
    assert (agreement.notna().to_numpy() == known).all() and known.any()
    for day in agreement.index[known.any(axis=1)][::20]:
        assert agreement.loc[day].corr(mean.loc[day]) == pytest.approx(1.0)


def z_score(values: pd.Series) -> pd.Series:
    """Clipped at five robust deviations from the median, standardized, clipped at three; missing counts as average."""
    middle = values.median()
    scale = 1.4826 * (values - middle).abs().median()
    held = values.clip(middle - 5 * scale, middle + 5 * scale)
    return ((held - held.mean()) / held.std()).clip(-3, 3).fillna(0.0)


def residuals_by_hand(panel: pd.DataFrame) -> pd.DataFrame:
    """The daily regression, one day at a time, on the exposures of the day before."""
    names = ["size", "market_beta", "idiosyncratic_volatility", "momentum", "short_term_reversal", "share_turnover"]
    traits = compute_equity_factors(panel, names, universe_col="in_universe").assign(book=panel["book_equity"] / panel["mkt_cap"])
    ret, cap, industry = wide(panel, "ret"), wide(panel, "mkt_cap"), wide(panel, "industry")
    member = wide(panel, "in_universe").astype(bool)
    out = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for before, day in zip(ret.index[:-1], ret.index[1:]):
        chosen = ret.columns[member.loc[before] & ret.loc[day].notna()]
        exposures = traits.loc[before].reindex(ret.columns).where(member.loc[before]).apply(z_score).loc[chosen]
        design = pd.concat([pd.get_dummies(industry.loc[before, chosen]).astype(float), exposures], axis=1).to_numpy()
        root = cap.loc[before, chosen].to_numpy() ** 0.25
        y = ret.loc[day, chosen].to_numpy()
        out.loc[day, chosen] = y - design @ np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
    return out


def test_residual_reversal_against_a_regression_a_day(panel):
    short = panel[panel.index.get_level_values(0) >= panel.index.get_level_values(0).unique()[-330]]
    residual = residuals_by_hand(short)
    np.testing.assert_allclose(price._characteristic_residuals(PanelView(short, universe_col="in_universe")), residual, atol=1e-10)
    shock = residual.where(~(residual < 0), 0.4 * residual)
    release = wide(short, "earnings_announcement").fillna(0.0) > 0
    got = wide(compute_equity_factors(short, ["asymmetric_residual_reversal"], universe_col="in_universe"), "asymmetric_residual_reversal")
    checked = 0
    for t in range(280, 330, 7):
        for name in shock.columns[::6]:
            days = shock.index[t - 20:t + 1]
            left_out = set()
            for day in range(t - 21, t + 1):                                  # releases known on day t
                if release[name].iloc[day]:
                    left_out |= {day - 1, day, day + 1}
            kept = [k for k in range(t - 20, t + 1) if k not in left_out]
            assert len(days) == 21 and got.iloc[t][name] == pytest.approx(shock[name].iloc[kept].sum(), abs=1e-9)
            checked += len(kept) < 21
    assert checked > 3                                                         # some of these windows hold a release


def test_residual_reversal_options(panel):
    view = PanelView(panel, universe_col="in_universe")
    plain = price.asymmetric_residual_reversal(view, loser_weight=1.0, column="no_such_column")
    residual = pd.DataFrame(price._characteristic_residuals(view))
    np.testing.assert_allclose(plain[300:], residual.rolling(21, min_periods=21).sum().to_numpy()[300:], atol=1e-10)
    rises = price.asymmetric_residual_reversal(view, loser_weight=0.0, column="no_such_column")
    np.testing.assert_allclose(rises[300:], residual.clip(lower=0).rolling(21, min_periods=21).sum().to_numpy()[300:], atol=1e-10)
    with pytest.raises(ValueError, match="loser_weight"):
        price.asymmetric_residual_reversal(view, loser_weight=1.5)
    few = panel[panel.index.get_level_values(1) < "S012"]                      # too few names for the regression
    assert np.isnan(price.asymmetric_residual_reversal(PanelView(few))).all()
