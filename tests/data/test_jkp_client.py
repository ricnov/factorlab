"""
Offline tests for the Jensen-Kelly-Pedersen Global Factor Data client.

The fixtures are zipped CSVs in the exact long layout served at
``https://data.jkpfactors.com/public/[loc]_[name]_[freq]_[weighting].zip``
(columns ``location,name,freq,weighting,n_factors,date,ret`` for theme files,
``...,direction,n_stocks,n_stocks_min,date,ret`` for factor files), with small
invented numbers. No network is used.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import (
    FACTORLAB_THEME_TO_JKP,
    JKP_THEMES,
    DataNotFoundError,
    DataSourceError,
    JkpClient,
    jkp_available_from,
    jkp_factor_momentum_prior,
    jkp_long_run_premia,
)
from factorlab.data.sources.jkp import jkp_file_url, parse_jkp_csv
from tests.data.free_data_fixtures import make_http

BASE = "https://data.jkpfactors.com/public"
MONTHS = pd.date_range("2024-01-31", periods=6, freq="ME")


def _zip(member: str, text: str, date_time=(2026, 4, 14, 17, 4, 0)) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo(member, date_time=date_time)
        archive.writestr(info, text)
    return buffer.getvalue()


def _theme_csv(location: str, rets: dict, freq: str = "monthly", dates=MONTHS) -> str:
    lines = ["location,name,freq,weighting,n_factors,date,ret"]
    for name, values in rets.items():
        for d, r in zip(dates, values):
            cell = "" if r is None else repr(float(r))
            lines.append(f"{location},{name},{freq},vw_cap,3,{d:%Y-%m-%d},{cell}")
    return "\n".join(lines) + "\n"


THEMES_USA = {
    "momentum": [0.01, 0.02, -0.01, 0.03, 0.01, 0.02],
    "value": [-0.02, -0.01, 0.00, -0.03, 0.01, -0.02],
    "low_risk": [0.005, None, 0.004, 0.006, 0.002, 0.003],
}

FACTORS_USA = (
    "location,name,freq,weighting,direction,n_stocks,n_stocks_min,date,ret\n"
    "usa,be_me,monthly,vw_cap,1,1500,300,2024-01-31,0.012\n"
    "usa,be_me,monthly,vw_cap,1,1510,301,2024-02-29,-0.004\n"
    "usa,ret_12_1,monthly,vw_cap,1,1500,300,2024-01-31,0.020\n"
    "usa,ret_12_1,monthly,vw_cap,1,1510,301,2024-02-29,0.015\n"
)
MKT_USA = (
    "location,name,freq,weighting,direction,n_stocks,n_stocks_min,date,ret\n"
    "usa,mkt,monthly,vw_cap,na,4000,na,2024-01-31,0.031\n"
    "usa,mkt,monthly,vw_cap,na,4010,na,2024-02-29,0.052\n"
)
REGION_DEV = (
    "location,name,freq,weighting,n_countries,date,ret\n"
    "developed,value,monthly,vw_cap,23,2024-01-31,0.004\n"
    "developed,momentum,monthly,vw_cap,23,2024-01-31,0.011\n"
)
DAILY_FRA = (
    "location,name,freq,weighting,n_factors,date,ret\n"
    "fra,momentum,daily,vw_cap,8,2024-01-30,0.001\n"
    "fra,momentum,daily,vw_cap,8,2024-01-31,0.002\n"
    "fra,momentum,daily,vw_cap,8,2024-02-01,-0.003\n"
)


def _url(loc, name, freq="monthly", w="vw_cap"):
    return f"{BASE}/%5B{loc}%5D_%5B{name}%5D_%5B{freq}%5D_%5B{w}%5D.zip"


@pytest.fixture
def routes():
    return {
        _url("usa", "all_themes"): _zip("[usa]_[all_themes]_[monthly]_[vw_cap].csv", _theme_csv("usa", THEMES_USA)),
        _url("fra", "all_themes"): _zip("[fra]_[all_themes]_[monthly]_[vw_cap].csv", _theme_csv("fra", {"value": [0.01] * 6})),
        _url("usa", "all_factors"): _zip("[usa]_[all_factors]_[monthly]_[vw_cap].csv", FACTORS_USA),
        _url("usa", "be_me"): _zip("[usa]_[be_me]_[monthly]_[vw_cap].csv", FACTORS_USA.replace(
            "usa,ret_12_1,monthly,vw_cap,1,1500,300,2024-01-31,0.020\nusa,ret_12_1,monthly,vw_cap,1,1510,301,2024-02-29,0.015\n", "")),
        _url("usa", "mkt"): _zip("[usa]_[mkt]_[monthly]_[vw_cap].csv", MKT_USA),
        _url("developed", "all_themes"): _zip("[developed]_[all_themes]_[monthly]_[vw_cap].csv", REGION_DEV),
        _url("fra", "momentum", "daily"): _zip("[fra]_[momentum]_[daily]_[vw_cap].csv", DAILY_FRA),
        f"{BASE}/not_a_zip.zip": b"<html>oops</html>",
    }


@pytest.fixture
def jkp(routes) -> JkpClient:
    return JkpClient(http=make_http(routes))


# ------------------------------------------------------------------- URLs / parsing


def test_url_pattern_matches_the_site():
    assert jkp_file_url("USA", "all_themes") == _url("usa", "all_themes")
    assert jkp_file_url("fr", "value", "daily", "ew", "parquet") == f"{BASE}/%5Bfra%5D_%5Bvalue%5D_%5Bdaily%5D_%5Bew%5D.parquet"
    with pytest.raises(ValueError):
        jkp_file_url("usa", "value", "weekly")
    with pytest.raises(ValueError):
        jkp_file_url("usa", "value", "monthly", "cap")


def test_parse_keeps_schema_and_month_ends():
    frame = parse_jkp_csv(_theme_csv("usa", THEMES_USA).encode())
    assert {"location", "name", "freq", "weighting", "n_factors", "date", "ret"} <= set(frame.columns)
    assert frame["date"].dt.is_month_end.all()
    assert frame["ret"].isna().sum() == 1
    with pytest.raises(DataSourceError):
        parse_jkp_csv("a,b\n1,2\n")


# ------------------------------------------------------------------ client


def test_theme_returns_wide_decimal(jkp):
    themes = jkp.theme_returns("usa")
    assert list(themes.columns) == ["low_risk", "momentum", "value"]
    assert themes.index.equals(pd.DatetimeIndex(MONTHS, name="date"))
    assert themes.loc["2024-02-29", "momentum"] == pytest.approx(0.02)
    assert np.isnan(themes.loc["2024-02-29", "low_risk"])
    assert themes.attrs["file_date"] == pd.Timestamp("2026-04-14 17:04")
    assert themes.attrs["last_date"] == pd.Timestamp("2024-06-30")
    only = jkp.theme_returns("USA", themes=["value", "momentum"], start="2024-03-01", end="2024-04-30")
    assert list(only.columns) == ["value", "momentum"] and len(only) == 2
    with pytest.raises(ValueError, match="Unknown JKP theme"):
        jkp.theme_returns("usa", themes="growth")


def test_factor_returns_single_file_all_factors_and_regions(jkp):
    one = jkp.factor_returns("usa", factors="be_me")
    assert list(one.columns) == ["be_me"] and one.iloc[0, 0] == pytest.approx(0.012)
    assert jkp.http._transport.calls[-1] == _url("usa", "be_me")
    both = jkp.factor_returns("usa", factors=["ret_12_1", "be_me"])
    assert list(both.columns) == ["ret_12_1", "be_me"]
    assert jkp.http._transport.calls[-1] == _url("usa", "all_factors")
    dev = jkp.factor_returns("developed", theme_level=True)
    assert dev.loc["2024-01-31", "momentum"] == pytest.approx(0.011)
    mkt = jkp.market_returns("us")
    assert mkt.name == "mkt" and mkt.iloc[-1] == pytest.approx(0.052)
    daily = jkp.factor_returns("fra", factors="momentum", frequency="daily")
    assert daily.index[-1] == pd.Timestamp("2024-02-01")


def test_missing_files_raise_data_source_errors(jkp):
    with pytest.raises(DataNotFoundError, match="no monthly vw_cap file for location='nld'"):
        jkp.theme_returns("nld")
    with pytest.raises(DataSourceError):
        jkp.factor_returns("usa", factors=["be_me", "not_a_factor"])
    with pytest.raises(ValueError, match="long_returns"):
        jkp.theme_returns("all_countries")


def test_bad_zip_is_a_data_source_error(routes):
    client = JkpClient(http=make_http({_url("usa", "all_themes"): b"<html>oops</html>"}))
    with pytest.raises(DataSourceError, match="not a zip"):
        client.theme_returns("usa")


# ------------------------------------------------------------------ point in time


def test_available_from_month_end_plus_business_days():
    stamps = jkp_available_from(pd.to_datetime(["2024-01-31", "2024-03-15", "2024-08-31"]), "monthly", 1)
    # Jan 31 2024 is a Wednesday; March is stamped at its month end (Sunday) -> Monday Apr 1; Aug 31 is a Saturday.
    assert list(stamps) == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-04-01"), pd.Timestamp("2024-09-02")]
    assert list(jkp_available_from(["2024-01-31"], "monthly", 0)) == [pd.Timestamp("2024-01-31")]
    assert list(jkp_available_from(["2024-02-02"], "daily", 1)) == [pd.Timestamp("2024-02-05")]
    with pytest.raises(ValueError):
        jkp_available_from(["2024-01-31"], "monthly", -1)


def test_months_become_public_with_their_release_not_at_month_end(jkp):
    # One release rebuilds the whole history. The one on record came out on 16 April 2026 and ends in
    # December 2025; a year without a recorded release is public from 30 April of the next year.
    months = pd.to_datetime(["2019-12-31", "2020-01-31", "2024-12-31", "2025-01-31", "2025-12-31", "2026-01-31"])
    expected = ["2020-04-30", "2021-04-30", "2025-04-30", "2026-04-16", "2026-04-16", "2027-04-30"]
    assert list(jkp_available_from(months)) == [pd.Timestamp(d) for d in expected]
    assert list(jkp_available_from(pd.to_datetime(["2025-12-30", "2026-01-02"]), "daily")) == [
        pd.Timestamp("2026-04-16"), pd.Timestamp("2027-04-30")]
    # a file built before the schedule proves that what it holds was public by then; a recorded release stays
    capped = jkp_available_from(months, file_date="2027-03-10 12:00")
    assert list(capped) == [pd.Timestamp(d) for d in expected[:5]] + [pd.Timestamp("2027-03-10")]

    # the readers use the releases by default: the months of 2024 are not public until 30 April 2025
    assert jkp.theme_returns("usa", as_of="2025-04-29").empty
    released = jkp.theme_returns("usa", as_of="2025-04-30")
    assert released.index[-1] == pd.Timestamp("2024-06-30") and released.attrs["publication_lag_bdays"] is None

    themes = _themes()
    # the newest public month is eleven months old in May 2025: momentum is off unless the guard is lifted
    assert jkp_factor_momentum_prior(themes, "2025-05-15", lookback_months=3, min_months=2).isna().all()
    live = jkp_factor_momentum_prior(themes, "2025-05-15", lookback_months=3, min_months=2, max_stale_months=None)
    assert live.attrs["window_end"] == pd.Timestamp("2024-06-30") and live["momentum"] == 1.0
    # and before the release it sees nothing, whatever the months of 2024 hold
    assert jkp_factor_momentum_prior(themes, "2025-04-15", min_months=1, max_stale_months=None).isna().all()
    assert jkp_long_run_premia(themes, as_of="2025-04-15", min_months=2)["n_months"].eq(0).all()
    assert jkp_long_run_premia(themes, as_of="2025-05-15", min_months=2).loc["momentum", "n_months"] == 6


def test_as_of_excludes_months_not_yet_published(jkp):
    # With a lag given in business days. March 2024 ends on a Sunday: published Monday April 1 with one day.
    on_month_end = jkp.theme_returns("usa", as_of="2024-03-31", publication_lag_bdays=1)
    assert on_month_end.index[-1] == pd.Timestamp("2024-02-29")
    next_bday = jkp.theme_returns("usa", as_of="2024-04-01", publication_lag_bdays=1)
    assert next_bday.index[-1] == pd.Timestamp("2024-03-31")
    lagged = jkp.theme_returns("usa", as_of="2024-04-01", publication_lag_bdays=5)
    assert lagged.index[-1] == pd.Timestamp("2024-02-29")
    assert lagged.attrs["publication_lag_bdays"] == 5


# ------------------------------------------------------------------ factor momentum


def _themes() -> pd.DataFrame:
    return pd.DataFrame(THEMES_USA, index=MONTHS).astype(float)


def test_factor_momentum_sign_uses_only_published_months():
    themes = _themes()
    # As of 2024-05-15: Jan-Apr published (May not finished). Lookback 3 -> Feb, Mar, Apr.
    prior = jkp_factor_momentum_prior(themes, "2024-05-15", lookback_months=3, min_months=2, publication_lag_bdays=1)
    assert prior.attrs["window_start"] == pd.Timestamp("2024-02-29")
    assert prior.attrs["window_end"] == pd.Timestamp("2024-04-30")
    assert prior["momentum"] == 1.0                     # 0.02 - 0.01 + 0.03 > 0
    assert prior["value"] == -1.0                       # -0.01 + 0 - 0.03 < 0
    assert prior["low_risk"] == 1.0                     # NaN skipped: 2 months >= min_months
    strict = jkp_factor_momentum_prior(themes, "2024-05-15", lookback_months=3, min_months=3, publication_lag_bdays=1)
    assert np.isnan(strict["low_risk"]) and strict["momentum"] == 1.0
    # Changing an unpublished month leaves the signal unchanged (causality).
    bumped = themes.copy()
    bumped.loc["2024-05-31":, :] = -0.5
    pd.testing.assert_series_equal(prior, jkp_factor_momentum_prior(bumped, "2024-05-15", 3, 2, publication_lag_bdays=1))


def test_factor_momentum_vol_scaled_and_mean_arithmetic():
    themes = _themes()
    window = themes.loc["2024-01-31":"2024-06-30", "momentum"]
    vs = jkp_factor_momentum_prior(themes, "2024-07-02", lookback_months=12, min_months=6, method="vol_scaled",
                                   publication_lag_bdays=1)
    assert vs["momentum"] == pytest.approx(window.mean() / window.std(ddof=1))
    assert np.isnan(vs["low_risk"])                     # only 5 non-missing months
    mean = jkp_factor_momentum_prior(themes, "2024-07-02", lookback_months=12, min_months=5, method="mean",
                                     publication_lag_bdays=1)
    assert mean["low_risk"] == pytest.approx(np.mean([0.005, 0.004, 0.006, 0.002, 0.003]))
    empty = jkp_factor_momentum_prior(themes, "2024-01-15", publication_lag_bdays=1)
    assert empty.isna().all()
    stale = jkp_factor_momentum_prior(themes, "2025-06-30", min_months=1, max_stale_months=3, publication_lag_bdays=1)
    assert stale.isna().all()


def test_factor_momentum_aggregates_daily_returns_to_complete_months():
    days = pd.bdate_range("2024-01-01", "2024-03-15")
    daily = pd.DataFrame({"momentum": 0.001}, index=days)
    prior = jkp_factor_momentum_prior(daily, "2024-03-15", lookback_months=12, min_months=1, method="mean",
                                      publication_lag_bdays=1)
    assert prior.attrs["window_end"] == pd.Timestamp("2024-02-29")   # March is not finished
    feb = (1.001 ** len(days[(days.month == 2)])) - 1
    jan = (1.001 ** len(days[(days.month == 1)])) - 1
    assert prior["momentum"] == pytest.approx((jan + feb) / 2)


# ------------------------------------------------------------------ long-run premia


def test_long_run_premia_empirical_bayes_shrinkage():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    themes = pd.DataFrame({
        "a": rng.normal(0.010, 0.03, len(idx)),
        "b": rng.normal(0.002, 0.03, len(idx)),
        "c": rng.normal(-0.004, 0.03, len(idx)),
        "short": np.r_[np.full(len(idx) - 20, np.nan), rng.normal(0.01, 0.03, 20)],
    }, index=idx)
    out = jkp_long_run_premia(themes, as_of="2025-01-01", min_months=36)
    monthly = themes[["a", "b", "c"]]
    m, s, n = monthly.mean(), monthly.std(ddof=1), monthly.count()
    assert out.loc["a", "mean"] == pytest.approx(m["a"] * 12)
    assert out.loc["a", "sharpe"] == pytest.approx(m["a"] / s["a"] * np.sqrt(12))
    se2 = s ** 2 / n
    tau2 = max(m.var(ddof=1) - se2.mean(), 0.0)
    b = se2 / (se2 + tau2)
    expected = (b * m.mean() + (1 - b) * m) * 12
    assert out.loc[["a", "b", "c"], "shrunk_mean"].to_numpy() == pytest.approx(expected.to_numpy())
    assert out.attrs["prior_mean"] == pytest.approx(m.mean() * 12)
    assert ((out.loc[["a", "b", "c"], "shrinkage_sharpe"] > 0) & (out.loc[["a", "b", "c"], "shrinkage_sharpe"] < 1)).all()
    # Shrinkage pulls toward the prior: the spread of shrunk Sharpe ratios is smaller.
    assert out["shrunk_sharpe"].std() < out["sharpe"].std()
    assert np.isnan(out.loc["short", "shrunk_mean"]) and out.loc["short", "n_months"] == 20
    full = jkp_long_run_premia(themes, "2025-01-01", shrink=1.0)
    assert full.loc[["a", "b", "c"], "shrunk_sharpe"].nunique() == 1
    none = jkp_long_run_premia(themes, "2025-01-01", shrink=0.0)
    assert none["shrunk_mean"].dropna().to_numpy() == pytest.approx(none["mean"].dropna().to_numpy())
    with pytest.raises(ValueError):
        jkp_long_run_premia(themes, "2025-01-01", shrink=1.5)


def test_long_run_premia_respects_as_of():
    idx = pd.date_range("2010-01-31", periods=60, freq="ME")
    themes = pd.DataFrame({"x": np.linspace(-0.01, 0.02, 60), "y": 0.001 + np.sin(np.arange(60)) / 100}, index=idx)
    early = jkp_long_run_premia(themes, as_of="2013-01-01", min_months=12, publication_lag_bdays=1)
    assert early.loc["x", "n_months"] == 36           # Jan 2010 .. Dec 2012
    assert early.attrs["window_end"] == pd.Timestamp("2012-12-31")
    by_release = jkp_long_run_premia(themes, as_of="2013-01-01", min_months=12)
    assert by_release.loc["x", "n_months"] == 24      # 2012 comes out in April 2013
    assert by_release.attrs["window_end"] == pd.Timestamp("2011-12-31")


def test_long_run_premia_shrinks_toward_a_target_region():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2000-01-31", periods=120, freq="ME")
    country = pd.DataFrame({k: rng.normal(mu, 0.03, len(idx)) for k, mu in
                            {"a": 0.01, "b": 0.0, "c": -0.005, "d": 0.004}.items()}, index=idx)
    region = pd.DataFrame({"shrunk_mean": [0.06, 0.0, -0.03], "shrunk_sharpe": [0.5, 0.1, -0.2]}, index=["a", "b", "c"])
    out = jkp_long_run_premia(country, "2011-01-01", shrink=1.0, target=region)
    assert out.loc[["a", "b", "c"], "shrunk_sharpe"].to_numpy() == pytest.approx([0.5, 0.1, -0.2])
    assert out.loc[["a", "b", "c"], "shrunk_mean"].to_numpy() == pytest.approx([0.06, 0.0, -0.03])
    assert out.loc["d", "shrunk_mean"] == pytest.approx(country.mean().mean() * 12)   # no target -> cross-theme mean
    auto = jkp_long_run_premia(country, "2011-01-01", target=region)
    w = auto["shrinkage_sharpe"]
    expected = w * region["shrunk_sharpe"].reindex(auto.index).fillna(country.mean().div(country.std()).mean() * np.sqrt(12)) \
        + (1 - w) * auto["sharpe"]
    assert auto["shrunk_sharpe"].to_numpy() == pytest.approx(expected.to_numpy())
    assert auto.attrs["target"] is True
    with pytest.raises(ValueError, match="target"):
        jkp_long_run_premia(country, "2011-01-01", target=pd.DataFrame({"x": [1.0]}))


def test_theme_mapping_targets_real_jkp_themes():
    from factorlab.factors.library.equity import EQUITY_FACTORS

    expected_keys = {"momentum", "value", "profitability", "quality", "accruals", "investment", "issuance", "risk",
                     "size", "volume", "reversal", "peers", "earnings", "seasonality", "intangibles", "filings", "shorting", "ownership"}
    catalog_themes = {sp.theme for sp in EQUITY_FACTORS.values()}
    assert set(FACTORLAB_THEME_TO_JKP) == expected_keys == catalog_themes
    assert {v for v in FACTORLAB_THEME_TO_JKP.values() if v is not None} <= set(JKP_THEMES)
    assert len(JKP_THEMES) == 13
    assert FACTORLAB_THEME_TO_JKP["risk"] == "low_risk" and FACTORLAB_THEME_TO_JKP["peers"] is None
