"""
Six defects found in the review of the commits of 29 and 30 December 2026, each with a test that fails on the old code.

1. A filing made before the panel starts marked an event on the first session (8-K catalysts, earnings releases
   from the SEC and from Yahoo) and was counted in the first window of sessions (trouble filings).
2. The default noise scale of ``bbp_clean_cross_covariance`` read too low and kept modes of pure noise.
3. ``covol_equicorrelation_test`` reported the smaller of two p-values.
4. The CFTC client matched contracts by a part of their name and dated reports delayed by a shutdown too early.
5. Two new factors were labelled as published although their papers do not test returns.
"""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from factorlab.data.sources import (
    DEFAULT_TFF_CONTRACTS,
    DELAYED_TFF_RELEASES,
    cftc_positioning_features,
    parse_cftc_tff_table,
)
from factorlab.data.sources.yahoo_fundamentals import _extract_earnings_announcements
from factorlab.factors.library.equity import (
    as_of_filing,
    catalyst_8k_flags,
    earnings_announcement_flags,
    equity_factor_table,
    reaction_sessions,
    red_flag_filings,
)
from factorlab.risk.covol import covol_equicorrelation_test
from factorlab.risk.rmt_cleaning import bbp_clean_cross_covariance, bbp_singular_value_edge


# ----------------------------------------------------------------------------------------------------------------------
# 1. filings made before the panel starts
# ----------------------------------------------------------------------------------------------------------------------
def _filings(rows):
    return pd.DataFrame(rows, columns=["form", "items", "filed", "accepted"])


def test_a_filing_made_before_the_panel_starts_marks_no_session():
    sessions = pd.bdate_range("2024-01-08", periods=30)                       # a Monday
    old = _filings([
        ("8-K", "1.01", "2019-05-06", "2019-05-06 09:00:00"),                 # years before
        ("8-K", "8.01", "2023-11-14", "2023-11-14 17:30:00"),                 # weeks before
        ("8-K", "2.02", "2023-10-26", "2023-10-26 07:00:00"),                 # an earnings release, months before
        ("8-K", "1.01", "2024-01-05", "2024-01-05 10:00:00"),                 # the Friday before, during trading
        ("8-K", "2.02", "2024-01-05", "2024-01-05 15:59:00"),
    ])
    assert reaction_sessions(old, sessions).size == 0
    assert catalyst_8k_flags(old, sessions).sum() == 0.0
    assert earnings_announcement_flags(old, sessions).sum() == 0.0


def test_the_first_session_takes_the_evening_and_the_weekend_before_it():
    sessions = pd.bdate_range("2024-01-08", periods=30)
    near = _filings([
        ("8-K", "1.01", "2024-01-05", "2024-01-05 17:05:00"),                 # Friday after the close
        ("8-K", "2.02", "2024-01-06", "2024-01-06 12:00:00"),                 # Saturday
        ("8-K", "8.01", "2024-01-08", "2024-01-08 08:00:00"),                 # the first session, before the open
        ("8-K", "2.02", "2024-01-08", "2024-01-08 16:30:00"),                 # the first session, after the close
        ("8-K", "1.01", "2024-03-29", "2024-03-29 09:00:00"),                 # after the panel ends
    ])
    assert sorted(reaction_sessions(near, sessions).tolist()) == [0, 0, 0, 1]
    catalyst = catalyst_8k_flags(near, sessions)
    assert list(catalyst.index[catalyst == 1.0]) == [pd.Timestamp("2024-01-08")]
    earnings = earnings_announcement_flags(near, sessions)
    assert list(earnings.index[earnings == 1.0]) == [pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-09")]
    # no time of acceptance: the close of the day it was filed, so the next session
    undated = _filings([("8-K", "1.01", "2024-01-05", None), ("8-K", "1.01", "2024-01-04", None)])
    assert reaction_sessions(undated, sessions).tolist() == [0]


def test_the_flags_of_a_session_do_not_depend_on_where_the_panel_starts():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2021-01-04", "2024-06-28")
    stamps = pd.to_datetime(rng.choice(days, size=160)) + pd.to_timedelta(rng.integers(6 * 60, 20 * 60, size=160), unit="min")
    filings = pd.DataFrame({"form": "8-K", "items": rng.choice(["1.01", "2.02", "8.01", "7.01,2.02"], size=160),
                            "filed": stamps.normalize(), "accepted": stamps})
    long_panel = pd.bdate_range("2021-01-04", "2024-06-28")
    for start in ["2022-03-01", "2023-01-02", "2024-01-02"]:
        short_panel = long_panel[long_panel >= start]
        for flags in (catalyst_8k_flags, earnings_announcement_flags):
            full, part = flags(filings, long_panel), flags(filings, short_panel)
            assert (part.iloc[1:] == full.reindex(short_panel).iloc[1:]).all()
            assert part.iloc[0] == full.reindex(short_panel).iloc[0]          # business days: the day before is known
    # the old rule put every earlier filing on the first session
    assert earnings_announcement_flags(filings, long_panel[long_panel >= "2024-01-02"]).mean() < 0.2


class _Ticker:
    """Stands in for a yfinance ticker: only the table of release times."""

    def __init__(self, stamps):
        self._table = pd.DataFrame({"Reported EPS": 1.0}, index=pd.DatetimeIndex(stamps, tz="America/New_York"))

    def get_earnings_dates(self, limit=24):
        return self._table


def test_a_yahoo_release_before_the_panel_starts_marks_no_session():
    sessions = pd.bdate_range("2024-01-08", periods=120)                      # a Monday
    as_of = sessions[-1]
    old = _Ticker(["2021-02-03 16:05", "2023-07-27 07:00", "2023-10-26 16:05", "2024-01-05 11:00"])
    assert _extract_earnings_announcements(old, sessions, as_of).sum() == 0.0
    near = _Ticker(["2023-10-26 16:05", "2024-01-05 16:05", "2024-01-25 16:05", "2024-04-25 07:00"])
    flags = _extract_earnings_announcements(near, sessions, as_of)
    assert list(flags.index[flags == 1.0]) == [pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-26"), pd.Timestamp("2024-04-25")]
    # the same releases on a panel that starts earlier: every common session agrees
    longer = pd.bdate_range("2023-06-01", sessions[-1])
    full = _extract_earnings_announcements(near, longer, as_of)
    assert full[pd.Timestamp("2023-10-27")] == 1.0
    assert (flags == full.reindex(sessions)).all()


def test_trouble_filings_before_the_panel_are_counted_only_while_inside_the_window():
    rng = np.random.default_rng(5)
    long_panel = pd.bdate_range("2020-01-01", "2024-06-28")
    flags = pd.DataFrame({"available": pd.to_datetime(rng.choice(long_panel[:-5], size=60))})
    full = as_of_filing(flags, long_panel, date_col="available", lag=0, count_window=60)["count"]
    assert full.max() >= 2
    for start in ["2021-06-01", "2023-01-02"]:
        short_panel = long_panel[long_panel >= start]
        part = as_of_filing(flags, short_panel, date_col="available", lag=0, count_window=60)["count"]
        assert (part == full.reindex(short_panel)).all()
        lagged = as_of_filing(flags, short_panel, date_col="available", lag=1, count_window=60)["count"]
        assert (lagged == as_of_filing(flags, long_panel, date_col="available", lag=1,
                                       count_window=60)["count"].reindex(short_panel)).all()
    # every event of the history used to be counted for the first window
    old_history = pd.DataFrame({"available": pd.to_datetime(["2019-02-01", "2019-08-15", "2020-03-02"])})
    late = as_of_filing(old_history, long_panel[long_panel >= "2023-01-02"], date_col="available", lag=0, count_window=60)
    assert late["count"].sum() == 0.0
    # the function's own example is unchanged
    filings = _filings([("8-K", "2.05", "2024-01-16", "2024-01-16 17:10"), ("NT 10-K", "", "2024-02-01", "2024-02-01 09:00")])
    sessions = pd.bdate_range("2024-01-01", "2024-04-30")
    count = as_of_filing(red_flag_filings(filings), sessions, date_col="available", lag=0, count_window=20)["count"]
    assert count[pd.Timestamp("2024-01-16")] == 0 and count[pd.Timestamp("2024-01-17")] == 1
    assert count[pd.Timestamp("2024-02-01")] == 2 and count[pd.Timestamp("2024-02-14")] == 1


# ----------------------------------------------------------------------------------------------------------------------
# 2. the noise scale of the lead-lag cleaner
# ----------------------------------------------------------------------------------------------------------------------
def _cross(rng, t, n1, n2, sigma=1.0):
    x, y = rng.standard_normal((t, n2)), rng.standard_normal((t, n1))
    return sigma * (y.T @ x) / t


@pytest.mark.parametrize("t,n1,n2", [(500, 100, 100), (252, 150, 150), (600, 30, 240)])
def test_the_estimated_noise_scale_is_right_on_white_noise(t, n1, n2):
    scales, kept = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        for sigma in (1.0, 2.5):
            res = bbp_clean_cross_covariance(_cross(rng, t, n1, n2, sigma), n_obs=t)
            scales.append(res.noise_scale / sigma)
            kept.append(res.n_retained)
    assert 0.98 < min(scales) and max(scales) < 1.02                          # the median rule read 0.77 to 0.89
    assert np.mean(kept) < 0.5 and max(kept) <= 2                             # it kept 3 to 18 modes in every sample
    assert np.mean(np.array(kept) > 0) < 0.35


def test_a_true_lead_lag_mode_is_still_found_with_the_estimated_scale():
    found = []
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        t, n = 500, 80
        x, y = rng.standard_normal((t, n)), rng.standard_normal((t, n))
        a = rng.standard_normal(n); a /= np.linalg.norm(a)
        b = rng.standard_normal(n); b /= np.linalg.norm(b)
        y = y + 1.5 * np.outer(x @ b, a)                                      # y follows one direction of x
        res = bbp_clean_cross_covariance((y.T @ x) / t, n_obs=t)
        u, s, vt = np.linalg.svd(np.asarray(res.cleaned))
        found.append(res.n_retained == 1 and abs(u[:, 0] @ a) > 0.9 and abs(vt[0] @ b) > 0.8)
        assert res.noise_scale < 1.2                                          # one mode raises the estimate only a little
        assert res.bulk_edge == pytest.approx(bbp_singular_value_edge(n / t, n / t, noise_scale=res.noise_scale))
    assert all(found)


# ----------------------------------------------------------------------------------------------------------------------
# 3. the p-value of the common-volatility test
# ----------------------------------------------------------------------------------------------------------------------
def test_the_common_volatility_test_holds_its_size_and_keeps_its_power():
    dates = pd.bdate_range("2022-01-03", periods=260)
    rejected = {"normal": [], "t5": []}
    for seed in range(120):
        rng = np.random.default_rng(seed)
        draws = {"normal": rng.standard_normal((260, 14)), "t5": rng.standard_t(5, (260, 14)) / np.sqrt(5.0 / 3.0)}
        for kind, values in draws.items():
            res = covol_equicorrelation_test(pd.DataFrame(values, index=dates))
            assert res.p_value == pytest.approx(norm.sf(res.z_statistic))
            rejected[kind].append(res.p_value < 0.05)
    assert np.mean(rejected["normal"]) < 0.10                                 # the smaller of two p-values: 9% to 15%
    assert np.mean(rejected["t5"]) < 0.10                                     # and 21% to 23% with fat tails
    rng = np.random.default_rng(9)
    shock = np.exp(0.6 * rng.standard_normal(260))
    shock = shock / shock.mean()
    common = np.sqrt(0.2 + 0.8 * shock)[:, None] * rng.standard_normal((260, 14))
    res = covol_equicorrelation_test(pd.DataFrame(common, index=dates))
    assert res.p_value < 1e-6 and res.lm_chi2 > res.df


# ----------------------------------------------------------------------------------------------------------------------
# 4. the CFTC client
# ----------------------------------------------------------------------------------------------------------------------
_HEADER = ("Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,Open_Interest_All,Asset_Mgr_Positions_Long_All,"
           "Asset_Mgr_Positions_Short_All,Lev_Money_Positions_Long_All,Lev_Money_Positions_Short_All")


def _tff(lines):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("FinFutYY.txt", "\n".join([_HEADER, *lines]))
    return buf.getvalue()


def test_a_contract_is_matched_by_its_exact_names_old_and_new():
    lines = []
    for day in pd.date_range("2022-01-04", periods=10, freq="W-TUE"):         # the names changed on 8 February 2022
        new = day >= pd.Timestamp("2022-02-08")
        mini = "E-MINI S&P 500" if new else "E-MINI S&P 500 STOCK INDEX"
        note = "UST 10Y NOTE" if new else "10-YEAR U.S. TREASURY NOTES"
        ultra = "ULTRA UST 10Y" if new else "ULTRA 10-YEAR U.S. T-NOTES"
        lines += [
            f"{mini} - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},2000000,900000,400000,250000,550000",
            f"MICRO E-MINI S&P 500 INDEX - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},200000,10000,150000,120000,5000",
            f"{note} - CHICAGO BOARD OF TRADE,{day:%Y-%m-%d},4000000,2000000,800000,300000,1500000",
            f"{ultra} - CHICAGO BOARD OF TRADE,{day:%Y-%m-%d},1000000,100000,700000,600000,50000",
            f"EURO FX - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},600000,300000,120000,60000,90000",
            f"EURO FX/BRITISH POUND XRATE - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},30000,1000,20000,15000,500",
        ]
    table = parse_cftc_tff_table(_tff(lines))
    feats = cftc_positioning_features(table, z_window=4, min_periods=2)
    assert len(feats) == 10                                                    # no gap at the change of names
    assert np.allclose(feats["sp500_asset_mgr_net"], (900000 - 400000) / 2000000)
    assert np.allclose(feats["ust10y_asset_mgr_net"], (2000000 - 800000) / 4000000)
    assert np.allclose(feats["eur_fx_lev_money_net"], (60000 - 90000) / 600000)
    # a plain string is matched as a part of the name, as before: the Micro contracts are then added one for one
    loose = cftc_positioning_features(table, contracts={"sp500": "E-MINI S&P 500"}, z_window=4, min_periods=2)
    assert np.allclose(loose["sp500_asset_mgr_net"], (910000 - 550000) / 2200000)
    assert all(isinstance(names, tuple) and names for names in DEFAULT_TFF_CONTRACTS.values())


def test_a_report_delayed_by_a_shutdown_is_not_available_before_it_was_published():
    days = ["2025-09-23", "2025-09-30", "2025-10-28", "2025-12-16", "2025-12-23", "2025-12-30",
            "2018-12-18", "2018-12-24", "2019-02-26", "2019-03-05", "2013-10-01", "2013-10-08", "2013-10-15", "2013-11-05"]
    lines = [f"VIX FUTURES - CBOE FUTURES EXCHANGE,{d},400000,{100000 + 1000 * k},50000,60000,90000" for k, d in enumerate(days)]
    table = parse_cftc_tff_table(_tff(lines)).set_index("report_date")["available_date"]
    on_time = ["2025-09-23", "2025-12-30", "2018-12-18", "2019-03-05", "2013-11-05"]
    for d in on_time:
        assert table[pd.Timestamp(d)] == pd.Timestamp(d) + pd.Timedelta(days=4)
    assert table[pd.Timestamp("2025-09-30")] == pd.Timestamp("2025-11-20")    # published on 19 November
    assert table[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-12-06")    # published on 5 December
    assert table[pd.Timestamp("2025-12-16")] == pd.Timestamp("2025-12-24")
    assert table[pd.Timestamp("2018-12-24")] == pd.Timestamp("2019-02-02")    # published on 1 February
    assert table[pd.Timestamp("2019-02-26")] == pd.Timestamp("2019-03-06")
    assert table[pd.Timestamp("2013-10-01")] == pd.Timestamp("2013-10-26")
    fixed = parse_cftc_tff_table(_tff(lines), delayed_releases={}).set_index("report_date")["available_date"]
    assert (fixed == fixed.index + pd.Timedelta(days=4)).all()
    own = parse_cftc_tff_table(_tff(lines), delayed_releases={"2025-09-23": "2025-10-31"}).set_index("report_date")["available_date"]
    assert own[pd.Timestamp("2025-09-23")] == pd.Timestamp("2025-11-01") and own[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-11-01")

    # the table itself: never earlier than the usual Friday, and in the order of the reports
    report = pd.to_datetime(list(DELAYED_TFF_RELEASES))
    published = pd.to_datetime(list(DELAYED_TFF_RELEASES.values()))
    assert ((published - report).days >= 6).all() and ((published - report).days <= 50).all()
    assert list(report) == sorted(report) and list(published) == sorted(published)

    # two reports that become available on one day give one row, the later report
    feats = cftc_positioning_features(parse_cftc_tff_table(_tff(lines)), contracts={"vix": ("VIX FUTURES",)},
                                      z_window=4, min_periods=2)
    assert feats.index.is_unique
    k_later = days.index("2013-10-15")
    assert feats.loc[pd.Timestamp("2013-11-02"), "vix_asset_mgr_net"] == pytest.approx((100000 + 1000 * k_later - 50000) / 400000)
    # on a daily calendar the report of 28 October 2025 is first seen on Monday 8 December
    cal = pd.bdate_range("2025-10-27", "2025-12-12")
    daily = cftc_positioning_features(parse_cftc_tff_table(_tff(lines)), contracts={"vix": ("VIX FUTURES",)},
                                      z_window=4, min_periods=2, calendar=cal)
    late_value = (100000 + 1000 * days.index("2025-10-28") - 50000) / 400000
    first_seen = daily.index[np.isclose(daily["vix_asset_mgr_net"], late_value)].min()
    assert first_seen == pd.Timestamp("2025-12-08")
    assert not np.isclose(daily.loc[:"2025-12-05", "vix_asset_mgr_net"].dropna(), late_value).any()


# ----------------------------------------------------------------------------------------------------------------------
# 5. labels
# ----------------------------------------------------------------------------------------------------------------------
def test_a_factor_whose_papers_do_not_test_returns_is_not_called_published():
    table = equity_factor_table()
    for name in ("total_q_investment", "sec_voluntary_8k_delta"):
        assert table.loc[name, "origin"] == "new"
        assert str(table.loc[name, "reference"]).startswith("factorlab (2026), after")
    assert "Weber" in table.loc["sec_voluntary_8k_delta", "reference"]
