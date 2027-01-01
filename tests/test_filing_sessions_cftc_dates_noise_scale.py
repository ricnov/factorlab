"""
Defects found in the review of the commits of 29 and 30 December 2026, and in the independent review of their fixes.

1. A filing made before the panel starts marked an event on the first session (8-K catalysts, earnings releases
   from the SEC and from Yahoo) and was counted in the first window of sessions (trouble filings).
2. The default noise scale of ``bbp_clean_cross_covariance`` read too low and kept modes of pure noise; the second
   moment that replaced it counted true modes as noise.
3. ``covol_equicorrelation_test`` reported the smaller of two p-values, then one read from the normal law.
4. The CFTC client matched contracts by a part of their name and dated reports by a fixed lag: too early after a
   shutdown, after the ION incident of 2023 and in every week with a federal holiday.
5. Two new factors were labelled as published although their papers do not test returns.
"""
import io
import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from scipy.stats import chi2, norm

from factorlab.data.sources import (
    DEFAULT_TFF_CONTRACTS,
    DELAYED_TFF_RELEASES,
    CftcCotClient,
    cftc_positioning_features,
    parse_cftc_tff_table,
    tff_publication_dates,
)
from factorlab.data.sources._http import DataNotFoundError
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
from factorlab.risk.rmt_cleaning import _white_cross_quantile, bbp_clean_cross_covariance, bbp_singular_value_edge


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
    short = long_panel[long_panel >= "2024-01-02"]
    assert ((filings["accepted"] < short[0]) & filings["items"].str.contains("2.02", regex=False)).sum() > 30
    assert earnings_announcement_flags(filings, short).iloc[0] == 0.0


def test_only_the_dates_of_the_sessions_are_read():
    sessions = pd.bdate_range("2024-01-08", periods=30)
    filings = _filings([
        ("8-K", "1.01", "2024-01-09", "2024-01-09 10:00:00"),                 # during the session
        ("8-K", "2.02", "2024-01-10", "2024-01-10 16:30:00"),                 # after the close: the next session
        ("8-K", "8.01", "2024-01-12", "2024-01-12 18:00:00"),                 # Friday evening: Monday
    ])
    plain = sorted(reaction_sessions(filings, sessions).tolist())
    assert plain == [1, 3, 5]
    # a panel stamped at the close kept a filing made after that close on the same session
    at_close = sessions + pd.Timedelta(hours=16)
    assert sorted(reaction_sessions(filings, at_close).tolist()) == plain
    assert sorted(reaction_sessions(filings, sessions.tz_localize("America/New_York")).tolist()) == plain
    flags = earnings_announcement_flags(filings, at_close)
    assert list(flags.index[flags == 1.0]) == [at_close[3]]
    with pytest.raises(ValueError, match="sorted"):
        reaction_sessions(filings, sessions[::-1])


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
    # a panel stamped at the close: the release of 25 January after the close still belongs to the 26th
    stamped = _extract_earnings_announcements(near, sessions + pd.Timedelta(hours=16), as_of)
    assert (stamped.to_numpy() == flags.to_numpy()).all()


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
    # a window longer than any history counts every earlier event, and a window of no session is refused
    ever = as_of_filing(old_history, long_panel[long_panel >= "2023-01-02"], date_col="available", lag=0, count_window=100_000)
    assert (ever["count"] == 3.0).all()
    for bad in (0, -5):
        with pytest.raises(ValueError, match="count_window"):
            as_of_filing(old_history, long_panel, date_col="available", lag=0, count_window=bad)
    empty = as_of_filing(old_history.iloc[:0], long_panel, date_col="available", lag=0, count_window=60)
    assert (empty["count"] == 0.0).all() and len(empty) == len(long_panel)


def test_a_trouble_filing_without_an_acceptance_time_counts_from_the_next_day():
    filings = _filings([("8-K", "2.02,4.02", "2024-01-09", None), ("8-K", "4.02", "2024-01-11", "2024-01-11 09:30:00"),
                        ("NT 10-Q", "", "2024-01-16", "2024-01-16 16:00:00")])
    flagged = red_flag_filings(filings).set_index("filed")["available"]
    flagged.index = pd.to_datetime(flagged.index)
    assert flagged[pd.Timestamp("2024-01-09")] == pd.Timestamp("2024-01-10")  # unknown time: it may be after the close
    assert flagged[pd.Timestamp("2024-01-11")] == pd.Timestamp("2024-01-11")
    assert flagged[pd.Timestamp("2024-01-16")] == pd.Timestamp("2024-01-17")  # at the close is after it
    sessions = pd.bdate_range("2024-01-08", periods=10)
    count = as_of_filing(red_flag_filings(filings), sessions, date_col="available", lag=0, count_window=1)["count"]
    assert count[pd.Timestamp("2024-01-09")] == 0 and count[pd.Timestamp("2024-01-10")] == 1
    # the flags of the same filing agree: the session after
    assert earnings_announcement_flags(filings, sessions)[pd.Timestamp("2024-01-10")] == 1.0
    without = red_flag_filings(filings.drop(columns=["accepted"]))
    assert (without["available"] == pd.to_datetime(without["filed"]) + pd.Timedelta(days=1)).all()


def test_on_a_calendar_with_holidays_an_earlier_filing_leaves_the_window_within_a_few_sessions():
    holidays = CustomBusinessDay(calendar=USFederalHolidayCalendar())
    long_panel = pd.date_range("2016-01-04", "2024-06-28", freq=holidays)       # 249 to 251 sessions a year
    rng = np.random.default_rng(11)
    events = pd.to_datetime(rng.choice(long_panel[500:-400], size=40, replace=False))
    shifts = []
    for event in events:
        one = pd.DataFrame({"available": [event]})
        full = as_of_filing(one, long_panel, date_col="available", lag=0, count_window=252)["count"]
        for back in (30, 120, 220):                                            # the panel starts this many sessions later
            short = long_panel[long_panel.get_loc(event) + back:]
            part = as_of_filing(one, short, date_col="available", lag=0, count_window=252)["count"]
            ref = full.reindex(short)
            assert (part.iloc[260:] == ref.iloc[260:]).all() and part.max() == 1.0
            shifts.append(int(part.sum() - ref.sum()))
    # business days in place of sessions dropped such a filing up to 11 sessions early, and never late
    assert min(shifts) >= -4 and max(shifts) <= 4
    assert np.mean(np.abs(shifts)) < 1.6
    # a panel too short to say how many business days are sessions: business days stand in, never late
    for event in events[:10]:
        one = pd.DataFrame({"available": [event]})
        full = as_of_filing(one, long_panel, date_col="available", lag=0, count_window=252)["count"]
        brief = long_panel[long_panel.get_loc(event) + 200:][:100]
        part = as_of_filing(one, brief, date_col="available", lag=0, count_window=252)["count"]
        assert (part <= full.reindex(brief)).all()


# ----------------------------------------------------------------------------------------------------------------------
# 2. the noise scale of the lead-lag cleaner
# ----------------------------------------------------------------------------------------------------------------------
def _cross(rng, t, n1, n2, sigma=1.0):
    x, y = rng.standard_normal((t, n2)), rng.standard_normal((t, n1))
    return sigma * (y.T @ x) / t


def test_the_white_noise_law_has_the_known_median_and_edge():
    # few series per observation on both sides: the quarter-circle law, whose median is 0.40397 of its edge
    for q in (1e-4, 1e-3):
        edge = bbp_singular_value_edge(q, q)
        assert _white_cross_quantile(q, q) / edge == pytest.approx(0.40397, rel=5e-3)
        assert _white_cross_quantile(q, q, 1.0) / edge == pytest.approx(1.0, rel=2e-3)
    low, mid, high = (_white_cross_quantile(0.2, 0.6, prob) for prob in (0.25, 0.5, 0.75))
    assert 0.0 < low < mid < high < bbp_singular_value_edge(0.2, 0.6)
    assert _white_cross_quantile(0.6, 0.2) == pytest.approx(mid)               # the two sides can be exchanged


# the last shape has more series than observations on both sides: only 252 of its 400 singular values are not zero
@pytest.mark.parametrize("t,n1,n2", [(500, 100, 100), (252, 150, 150), (600, 30, 240), (252, 400, 400)])
def test_the_estimated_noise_scale_is_right_on_white_noise(t, n1, n2):
    scales, kept = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        for sigma in (1.0, 2.5):
            res = bbp_clean_cross_covariance(_cross(rng, t, n1, n2, sigma), n_obs=t)
            scales.append(res.noise_scale / sigma)
            kept.append(res.n_retained)
    # The first median rule read 0.89, 0.75, 1.09 and 0.77 on average on these four shapes and kept 3.5, 13, 0 and 24
    # modes of pure noise a sample. One sample spreads by 1% to 2% around 1, so the mean is held tightly and a
    # sample loosely.
    assert abs(np.mean(scales) - 1.0) < 0.01
    assert 0.93 < min(scales) and max(scales) < 1.07
    assert np.mean(kept) < 0.5 and max(kept) <= 2


def test_a_true_lead_lag_mode_is_still_found_with_the_estimated_scale():
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        t, n = 500, 80
        x, y = rng.standard_normal((t, n)), rng.standard_normal((t, n))
        a = rng.standard_normal(n); a /= np.linalg.norm(a)
        b = rng.standard_normal(n); b /= np.linalg.norm(b)
        y = y + 1.5 * np.outer(x @ b, a)                                      # y follows one direction of x
        res = bbp_clean_cross_covariance((y.T @ x) / t, n_obs=t)
        u, s, vt = np.linalg.svd(np.asarray(res.cleaned))
        assert abs(u[:, 0] @ a) > 0.9 and abs(vt[0] @ b) > 0.8
        # a second value passes the edge in two of the ten samples, and is shrunk to 2% of the first or less
        assert 1 <= res.n_retained <= 2 and s[1] < 0.05 * s[0]
        assert 0.9 < res.noise_scale < 1.1                                    # one mode of 80 hardly moves the median
        assert res.bulk_edge == pytest.approx(bbp_singular_value_edge(n / t, n / t, noise_scale=res.noise_scale))


def test_several_true_modes_in_a_small_matrix_are_kept():
    # Three modes of 0.2 among ten values, series standardised in the sample (the true scale is 1). The second moment
    # of all the values counted the modes as noise, read 2.0 and kept none of them in three samples of four.
    kept = []
    for seed in range(20):
        rng = np.random.default_rng(300 + seed)
        t, n, k = 2500, 10, 3
        a, _ = np.linalg.qr(rng.standard_normal((n, k)))
        b, _ = np.linalg.qr(rng.standard_normal((n, k)))
        x = rng.standard_normal((t, n))
        y = x @ (0.2 * a @ b.T).T + rng.standard_normal((t, n))
        x, y = (x - x.mean(0)) / x.std(0), (y - y.mean(0)) / y.std(0)
        res = bbp_clean_cross_covariance((y.T @ x) / t, n_obs=t)
        assert bbp_clean_cross_covariance((y.T @ x) / t, n_obs=t, noise_scale=1.0).n_retained == 3
        assert res.noise_scale < 1.5
        kept.append(res.n_retained)
    assert min(kept) >= 2 and np.mean(kept) > 2.7
    # a matrix of exact low rank has no noise: its modes are kept as they are, rounding error is not
    rng = np.random.default_rng(7)
    a, _ = np.linalg.qr(rng.standard_normal((10, 3)))
    b, _ = np.linalg.qr(rng.standard_normal((10, 3)))
    exact = 0.5 * a @ b.T
    res = bbp_clean_cross_covariance(exact, n_obs=100_000)
    assert res.n_retained == 3 and np.allclose(np.asarray(res.cleaned), exact, atol=1e-9)
    assert bbp_clean_cross_covariance(np.zeros((5, 7)), n_obs=100).n_retained == 0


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
            # the statistic is a centred chi-square over the days, skewed to the right: its p-value is read from that
            # law and is larger than the normal one in the tail, where a test is decided
            dof = res.n_obs - 1
            assert res.p_value == pytest.approx(chi2.sf(dof + res.z_statistic * np.sqrt(2.0 * dof), dof))
            if res.z_statistic > 1.645:
                assert res.p_value > norm.sf(res.z_statistic)
            rejected[kind].append(res.p_value < 0.05)
    # the smaller of two p-values rejected 16 and 19 of these 120 samples
    assert np.mean(rejected["normal"]) < 0.10
    assert np.mean(rejected["t5"]) < 0.10
    rng = np.random.default_rng(9)
    shock = np.exp(0.6 * rng.standard_normal(260))
    shock = shock / shock.mean()
    common = np.sqrt(0.2 + 0.8 * shock)[:, None] * rng.standard_normal((260, 14))
    res = covol_equicorrelation_test(pd.DataFrame(common, index=dates))
    assert res.p_value < 1e-6 and res.lm_chi2 > res.df
    # a panel with gaps: the degrees of freedom follow the days two series share
    gappy = pd.DataFrame(np.random.default_rng(4).standard_normal((260, 14)), index=dates)
    gappy.iloc[:100, :7] = np.nan
    res = covol_equicorrelation_test(gappy)
    assert res.n_obs < 260
    assert res.p_value == pytest.approx(chi2.sf(res.n_obs - 1 + res.z_statistic * np.sqrt(2.0 * (res.n_obs - 1)), res.n_obs - 1))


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


def _vix(days):
    return [f"VIX FUTURES - CBOE FUTURES EXCHANGE,{d},400000,{100000 + 1000 * k},50000,60000,90000" for k, d in enumerate(days)]


def test_a_contract_is_matched_by_its_exact_names_old_and_new():
    lines = []
    for day in pd.date_range("2022-01-04", periods=10, freq="W-TUE"):         # the names changed on 8 February 2022
        new = day >= pd.Timestamp("2022-02-08")
        mini = "E-MINI S&P 500" if new else "E-MINI S&P 500 STOCK INDEX"
        note = "UST 10Y NOTE" if new else "10-YEAR U.S. TREASURY NOTES"
        ultra = "ULTRA UST 10Y" if new else "ULTRA 10-YEAR U.S. T-NOTES"
        lines += [
            f"S&P 500 Consolidated - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},2020000,901000,415000,262000,550500",
            f"{mini} - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},2000000,900000,400000,250000,550000",
            f"MICRO E-MINI S&P 500 INDEX - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},200000,10000,150000,120000,5000",
            f"NASDAQ-100 Consolidated - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},300000,120000,60000,30000,75000",
            f"{note} - CHICAGO BOARD OF TRADE,{day:%Y-%m-%d},4000000,2000000,800000,300000,1500000",
            f"{ultra} - CHICAGO BOARD OF TRADE,{day:%Y-%m-%d},1000000,100000,700000,600000,50000",
            f"EURO FX - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},600000,300000,120000,60000,90000",
            f"EURO FX/BRITISH POUND XRATE - CHICAGO MERCANTILE EXCHANGE,{day:%Y-%m-%d},30000,1000,20000,15000,500",
            f"VIX FUTURES - CBOE FUTURES EXCHANGE,{day:%Y-%m-%d},400000,100000,50000,60000,90000",
            f"DTCC REPO-US TREASURY <30 YR - NYSE LIFFE - NYPC,{day:%Y-%m-%d},50000,20000,5000,1000,9000",
        ]
    table = parse_cftc_tff_table(_tff(lines))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                         # every default contract finds its line
        feats = cftc_positioning_features(table, z_window=4, min_periods=2)
    assert len(feats) == 10                                                    # no gap at the change of names
    # the two indices read the line the CFTC consolidates over the contract sizes
    assert np.allclose(feats["sp500_asset_mgr_net"], (901000 - 415000) / 2020000)
    assert np.allclose(feats["nasdaq100_lev_money_net"], (30000 - 75000) / 300000)
    assert np.allclose(feats["ust10y_asset_mgr_net"], (2000000 - 800000) / 4000000)
    assert np.allclose(feats["eur_fx_lev_money_net"], (60000 - 90000) / 600000)
    assert np.allclose(feats["vix_asset_mgr_net"], (100000 - 50000) / 400000)
    # the E-mini alone, by its two exact names: the Micro contract is not taken in
    mini = cftc_positioning_features(table, contracts={"es": ("E-MINI S&P 500", "E-MINI S&P 500 STOCK INDEX")}, z_window=4, min_periods=2)
    assert len(mini) == 10 and np.allclose(mini["es_asset_mgr_net"], (900000 - 400000) / 2000000)
    # a plain string is matched as a part of the name, as before: the Micro contracts are then added one for one
    loose = cftc_positioning_features(table, contracts={"sp500": "E-MINI S&P 500"}, z_window=4, min_periods=2)
    assert np.allclose(loose["sp500_asset_mgr_net"], (910000 - 550000) / 2200000)
    assert all(isinstance(names, tuple) and names for names in DEFAULT_TFF_CONTRACTS.values())
    # a name written in full with its exchange, the only way to name a market whose exchange holds the separator
    full = cftc_positioning_features(table, contracts={"repo": ("DTCC REPO-US TREASURY <30 YR - NYSE LIFFE - NYPC",),
                                                       "vix": ("VIX FUTURES - CBOE FUTURES EXCHANGE",)}, z_window=4, min_periods=2)
    assert np.allclose(full["repo_asset_mgr_net"], (20000 - 5000) / 50000) and np.allclose(full["vix_lev_money_net"], -30000 / 400000)
    # a key that matches nothing says so, and a table without the report dates is refused
    with pytest.warns(UserWarning, match="No market of the CFTC table matches"):
        part = cftc_positioning_features(table, contracts={"vix": ("VIX FUTURES",), "repo": ("DTCC REPO-US TREASURY <30 YR",)},
                                         z_window=4, min_periods=2)
    assert [c.split("_")[0] for c in part.columns] == ["vix"] * 5
    with pytest.raises(ValueError, match="report_date"):
        cftc_positioning_features(table.drop(columns=["report_date"]), contracts={"vix": ("VIX FUTURES",)})


def test_a_report_is_dated_by_the_day_the_cftc_publishes_it():
    # the days the agency states itself in its notices of holiday weeks (report date -> day of publication)
    stated = {"2008-12-22": "2008-12-29", "2008-12-30": "2009-01-05", "2014-12-23": "2014-12-30", "2015-06-30": "2015-07-06",
              "2018-12-24": "2018-12-28", "2020-12-21": "2020-12-28", "2021-06-15": "2021-06-21", "2024-11-26": "2024-12-02",
              "2025-01-07": "2025-01-13", "2025-11-10": "2025-11-14", "2025-11-25": "2025-12-01", "2025-12-30": "2026-01-05"}
    by_rule = tff_publication_dates(list(stated), delayed_releases={})
    assert [f"{d:%Y-%m-%d}" for d in by_rule] == list(stated.values())
    # an ordinary week: Tuesday's data on Friday; Inauguration Day and a Monday holiday before the data change nothing
    ordinary = pd.DatetimeIndex(["2024-03-05", "2021-01-19", "2025-01-21", "2026-10-13", "2026-12-08"])
    assert (tff_publication_dates(ordinary).to_numpy() == (ordinary + pd.Timedelta(days=3)).to_numpy()).all()
    # two reports a week since 14 December 2026: Monday's data on Wednesday, Wednesday's on Friday, and the starred
    # dates of the agency's schedule for 2027
    twice = {"2026-12-14": "2026-12-16", "2026-12-16": "2026-12-18", "2026-12-21": "2026-12-23", "2026-12-28": "2026-12-30",
             "2026-12-30": "2027-01-04", "2027-06-16": "2027-06-21", "2027-11-10": "2027-11-15", "2027-11-24": "2027-11-29",
             "2027-12-22": "2027-12-27", "2027-10-11": "2027-10-13"}
    assert [f"{d:%Y-%m-%d}" for d in tff_publication_dates(list(twice))] == list(twice.values())
    # a series keeps its index and its gaps
    series = pd.Series(pd.to_datetime(["2024-03-05", None, "2025-10-28"]), index=["a", "b", "c"])
    out = tff_publication_dates(series)
    assert list(out.index) == ["a", "b", "c"] and pd.isna(out["b"]) and out["c"] == pd.Timestamp("2025-12-05")
    # a closure of the government that is not in the list can be passed
    assert tff_publication_dates(["2024-03-05"], closures=["2024-03-07"]).iloc[0] == pd.Timestamp("2024-03-11")

    # the table of delayed reports: 35 of them in four episodes, each a week after the one before, in order
    report = pd.to_datetime(list(DELAYED_TFF_RELEASES))
    published = pd.to_datetime(list(DELAYED_TFF_RELEASES.values()))
    assert len(report) == 35
    assert ((published - report).days >= 7).all() and ((published - report).days <= 50).all()
    assert list(report) == sorted(report) and list(published) == sorted(published)
    episodes = {"2013": ("2013-10-01", "2013-10-29", 5), "2018-19": ("2018-12-24", "2019-02-26", 10),
                "2023": ("2023-01-31", "2023-03-14", 7), "2025": ("2025-09-30", "2025-12-23", 13)}
    for first, last, count in episodes.values():
        inside = report[(report >= first) & (report <= last)]
        assert len(inside) == count and inside[0] == pd.Timestamp(first) and inside[-1] == pd.Timestamp(last)
        assert set(np.diff(inside.to_numpy()).astype("timedelta64[D]").astype(int)) <= {6, 7, 8}
    # the three reports dated on a Monday, and the ends of each episode
    for day, pub in {"2018-12-24": "2019-02-01", "2018-12-31": "2019-02-05", "2025-11-10": "2025-12-10", "2013-10-29": "2013-11-08",
                     "2019-02-26": "2019-03-05", "2023-01-31": "2023-02-24", "2023-03-14": "2023-03-21", "2025-12-23": "2025-12-31"}.items():
        assert DELAYED_TFF_RELEASES[day] == pub
    assert all(pd.Timestamp(day).weekday() == 0 for day in ("2018-12-24", "2018-12-31", "2025-11-10"))


def test_a_report_is_not_available_before_the_day_after_it_was_published():
    days = ["2025-09-23", "2025-09-30", "2025-10-28", "2025-11-04", "2025-12-16", "2025-12-23", "2025-12-30", "2018-12-18",
            "2018-12-24", "2019-01-15", "2019-02-26", "2019-03-05", "2013-10-01", "2013-10-08", "2013-10-15", "2013-10-22",
            "2013-11-05", "2023-01-24", "2023-01-31", "2023-03-14", "2023-03-21", "2024-11-26", "2026-12-14", "2026-12-16"]
    lines = _vix(days)
    table = parse_cftc_tff_table(_tff(lines)).set_index("report_date")["available_date"]
    for d in ["2025-09-23", "2018-12-18", "2019-03-05", "2013-11-05", "2023-01-24", "2023-03-21"]:
        assert table[pd.Timestamp(d)] == pd.Timestamp(d) + pd.Timedelta(days=4)    # an ordinary week: Saturday
    expected = {
        "2025-09-30": "2025-11-20",        # lapse in appropriations: published on 19 November
        "2025-10-28": "2025-12-06", "2025-11-04": "2025-12-10", "2025-12-16": "2025-12-24", "2025-12-23": "2026-01-01",
        "2018-12-24": "2019-02-02", "2019-01-15": "2019-02-13", "2019-02-26": "2019-03-06",
        "2013-10-01": "2013-10-26", "2013-10-22": "2013-11-09",
        "2023-01-31": "2023-02-25",        # the ION incident: published on 24 February
        "2023-03-14": "2023-03-22",
        "2025-12-30": "2026-01-06",        # New Year's Day: published on Monday 5 January, not on the Friday
        "2024-11-26": "2024-12-03",        # Thanksgiving: published on Monday 2 December
        "2026-12-14": "2026-12-17",        # two reports a week: Monday's data is published on Wednesday
        "2026-12-16": "2026-12-19",
    }
    for d, available in expected.items():
        assert table[pd.Timestamp(d)] == pd.Timestamp(available), d
    # the reports in their order never become available in another order
    assert table.sort_index().is_monotonic_increasing
    # without the table every report follows the rule of working days; with a lag of 3 it is the day of publication
    by_rule = parse_cftc_tff_table(_tff(lines), delayed_releases={}).set_index("report_date")["available_date"]
    assert by_rule[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-11-01") and by_rule[pd.Timestamp("2025-12-30")] == pd.Timestamp("2026-01-06")
    same_day = parse_cftc_tff_table(_tff(lines), publication_lag_days=3).set_index("report_date")["available_date"]
    assert ((table - same_day) == pd.Timedelta(days=1)).all()
    assert same_day[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-12-05")
    # a table of one's own: a day later than the rule is taken, an earlier one is not
    own_table = parse_cftc_tff_table(_tff(lines), delayed_releases={"2025-09-23": "2025-10-31", "2025-10-28": "2025-10-29"})
    own = own_table.set_index("report_date")["available_date"]
    assert own[pd.Timestamp("2025-09-23")] == pd.Timestamp("2025-11-01") and own[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-11-01")
    # that table dates the report of 23 September after the one of 30 September (4 October by the rule): the newer
    # report waits for the older one, which is in the history of its z-score
    assert own[pd.Timestamp("2025-09-30")] == pd.Timestamp("2025-10-04")
    own_feats = cftc_positioning_features(own_table, contracts={"vix": ("VIX FUTURES",)}, z_window=4, min_periods=2)
    assert own_feats.index.is_unique and own_feats.index.is_monotonic_increasing
    assert own_feats.loc["2025-09-01":].index[0] == pd.Timestamp("2025-11-01")
    assert own_feats.loc[pd.Timestamp("2025-11-01"), "vix_asset_mgr_net"] == pytest.approx(
        (100000 + 1000 * days.index("2025-10-28") - 50000) / 400000)

    # two reports that become available on one day give one row, the later report
    feats = cftc_positioning_features(parse_cftc_tff_table(_tff(lines)), contracts={"vix": ("VIX FUTURES",)}, z_window=4, min_periods=2)
    assert feats.index.is_unique and feats.index.is_monotonic_increasing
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
    # a calendar with a time zone reads the same reports on the same days, and keeps its zone
    aware = cftc_positioning_features(parse_cftc_tff_table(_tff(lines)), contracts={"vix": ("VIX FUTURES",)},
                                      z_window=4, min_periods=2, calendar=cal.tz_localize("America/New_York"))
    assert str(aware.index.tz) == "America/New_York"
    assert np.allclose(aware.to_numpy(), daily.to_numpy(), equal_nan=True)
    # with the day of publication as the day of availability, an older report never follows a newer one
    feats3 = cftc_positioning_features(parse_cftc_tff_table(_tff(lines), publication_lag_days=3),
                                       contracts={"vix": ("VIX FUTURES",)}, z_window=4, min_periods=2)
    seen = feats3.loc["2013-10-01":"2013-12-31", "vix_asset_mgr_net"]
    assert seen.is_monotonic_increasing                                        # the long share rises with every report here


def test_the_z_scores_read_every_report_and_a_window_of_weeks():
    # Weekly reports with a noisy share, then two reports a week. Two reports of 2013 share a day of availability.
    rng = np.random.default_rng(2)
    weekly = list(pd.date_range("2013-06-04", "2013-12-31", freq="W-TUE"))
    lines = [f"VIX FUTURES - CBOE FUTURES EXCHANGE,{d:%Y-%m-%d},400000,{int(100000 + 20000 * rng.standard_normal())},50000,60000,90000"
             for d in weekly]
    table = parse_cftc_tff_table(_tff(lines))
    feats = cftc_positioning_features(table, contracts={"vix": ("VIX FUTURES",)}, z_window=8, min_periods=4)
    # the same z-scores from the shares in the order of the reports, each against the eight reports before it
    by_report = table.set_index("report_date").sort_index()
    share = (by_report["asset_mgr_long"] - by_report["asset_mgr_short"]) / by_report["open_interest"]
    z = (share - share.shift(1).rolling(8, min_periods=4).mean()) / share.shift(1).rolling(8, min_periods=4).std(ddof=1)
    z.index = pd.DatetimeIndex(by_report["available_date"])
    shared = z.index[z.index.duplicated(keep=False)].unique()
    assert len(shared) == 2                                                    # two reports on 2 November, three on the 9th
    z = z[~z.index.duplicated(keep="last")]
    assert len(feats) == len(weekly) - 3
    assert np.allclose(feats["vix_asset_mgr_z"].to_numpy(), z.clip(-5, 5).to_numpy(), equal_nan=True)
    # dropping the earlier report of a shared day before the z-scores, as was done, changes those of the weeks after
    kept_rows = by_report[~by_report["available_date"].duplicated(keep="last")]
    share_kept = (kept_rows["asset_mgr_long"] - kept_rows["asset_mgr_short"]) / kept_rows["open_interest"]
    z_kept = (share_kept - share_kept.shift(1).rolling(8, min_periods=4).mean()) / share_kept.shift(1).rolling(8, min_periods=4).std(ddof=1)
    assert not np.allclose(z_kept.to_numpy()[-6:], feats["vix_asset_mgr_z"].to_numpy()[-6:])

    # two reports a week: the window stays eight weeks long and holds twice as many reports
    days = list(pd.date_range("2026-09-01", "2026-12-08", freq="W-TUE"))
    days += [d for d in pd.date_range("2026-12-14", "2027-03-31", freq="D") if d.weekday() in (0, 2)]
    values = 100000 + 20000 * rng.standard_normal(len(days))
    lines = [f"VIX FUTURES - CBOE FUTURES EXCHANGE,{d:%Y-%m-%d},400000,{int(v)},50000,60000,90000" for d, v in zip(days, values)]
    table = parse_cftc_tff_table(_tff(lines))
    feats = cftc_positioning_features(table, contracts={"vix": ("VIX FUTURES",)}, z_window=8, min_periods=4)
    by_report = table.set_index("report_date").sort_index()
    share = (by_report["asset_mgr_long"] - by_report["asset_mgr_short"]) / by_report["open_interest"]
    last = share.index[-1]
    history = share[(share.index >= last - pd.Timedelta(days=59)) & (share.index < last)]
    assert len(history) == 17                                                  # eight weeks and three days of two reports a week
    assert feats["vix_asset_mgr_z"].iloc[-1] == pytest.approx((share.iloc[-1] - history.mean()) / history.std(ddof=1))


class _Files:
    """Stands in for the HTTP client: one annual file per year, and no file for the years in ``missing``."""

    def __init__(self, missing=()):
        self.missing, self.asked = set(missing), []

    def get(self, url, max_age=None):
        year = int(url.rsplit("_", 1)[1][:4])
        self.asked.append(year)
        if year in self.missing:
            raise DataNotFoundError(f"HTTP 404 for {url}")
        return _tff(_vix([f"{year}-10-28", f"{year}-11-04"]))


def test_the_yearly_download_passes_its_arguments_on_and_survives_a_year_without_a_file_yet():
    client = CftcCotClient(http=_Files())
    default = client.fetch_years(2025, 2025).set_index("report_date")["available_date"]
    assert default[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-12-06")
    plain = client.fetch_years(2025, 2025, delayed_releases={}, publication_lag_days=5).set_index("report_date")["available_date"]
    assert plain[pd.Timestamp("2025-10-28")] == pd.Timestamp("2025-11-02")
    # in the first days of January the file of the new year is not there yet: the earlier years are returned
    this_year = pd.Timestamp.today().year
    files = _Files(missing={this_year})
    got = CftcCotClient(http=files).fetch_years(this_year - 2)
    assert files.asked == [this_year - 2, this_year - 1, this_year]
    assert sorted(got["report_date"].dt.year.unique()) == [this_year - 2, this_year - 1]
    # a missing year that was asked for by name, or a missing first year, is still an error
    with pytest.raises(DataNotFoundError):
        CftcCotClient(http=_Files(missing={2024})).fetch_years(2023, 2024)
    with pytest.raises(DataNotFoundError):
        CftcCotClient(http=_Files(missing={this_year})).fetch_years(this_year)


# ----------------------------------------------------------------------------------------------------------------------
# 5. labels
# ----------------------------------------------------------------------------------------------------------------------
def test_a_factor_whose_papers_do_not_test_returns_is_not_called_published():
    table = equity_factor_table()
    for name in ("total_q_investment", "sec_voluntary_8k_delta"):
        assert table.loc[name, "origin"] == "new"
        assert str(table.loc[name, "reference"]).startswith("factorlab (2026), after")
        assert str(table.loc[name, "description"]).startswith("NEW (factorlab).")
    assert "Weber" in table.loc["sec_voluntary_8k_delta", "reference"]
