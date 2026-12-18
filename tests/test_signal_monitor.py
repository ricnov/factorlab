"""The signal monitor: factor evidence that holds up to scrutiny, today's ranking, and what changed since the last run."""
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from factorlab.factors.analysis import compute_ic, ic_summary
from factorlab.research import (
    benjamini_yekutieli,
    build_signal_report,
    cross_sectional_ic,
    describe_regime,
    factor_evidence,
    load_signal_state,
    long_short_weights,
    previous_summary,
    signal_changes,
    signal_risk,
    signal_snapshot,
    update_signal_state,
    write_signal_report,
)
from factorlab.risk import FactorRiskModel
from factorlab.visualization.report import HtmlReport

HORIZON = 5


def _market(n_dates: int = 420, n_names: int = 30, seed: int = 0, n_noise: int = 12) -> pd.DataFrame:
    """
    A panel with one factor that really predicts the next `HORIZON` days ("real"), a persistent
    score ("score") built on it, and `n_noise` factors that predict nothing.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    names = [f"S{i:02d}" for i in range(n_names)]
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    # A slow-moving characteristic, so that the ranking is persistent from day to day.
    real = np.zeros((n_dates, n_names))
    real[0] = rng.normal(size=n_names)
    for t in range(1, n_dates):
        real[t] = 0.97 * real[t - 1] + np.sqrt(1 - 0.97 ** 2) * rng.normal(size=n_names)
    daily = 0.004 * np.vstack([real[:1] * 0, real[:-1]]) + rng.normal(0, 0.02, (n_dates, n_names))  # return on t uses real[t-1]
    prices = np.cumprod(1 + daily, axis=0)
    fwd = np.full((n_dates, n_names), np.nan)
    fwd[:-HORIZON] = prices[HORIZON:] / prices[:-HORIZON] - 1
    panel = pd.DataFrame({"real": real.ravel(), "ret": daily.ravel(), f"fwd_ret_{HORIZON}": fwd.ravel()}, index=index)
    panel["score"] = panel["real"]
    for k in range(n_noise):
        panel[f"noise_{k:02d}"] = rng.normal(size=len(panel))
    return panel


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _market()


@pytest.fixture(scope="module")
def factor_cols(panel) -> list:
    return ["real", "score", *[c for c in panel.columns if c.startswith("noise_")]]


# ------------------------------------------------------------------------------- information coefficients


def _reference_ic(factor: pd.Series, target: pd.Series, method: str, min_names: int = 3) -> pd.Series:
    """The slow, obviously correct version: one correlation per date."""
    out = {}
    for date, group in pd.DataFrame({"f": factor, "r": target}).dropna().groupby(level=0):
        enough = len(group) >= min_names and group["f"].nunique() > 1 and group["r"].nunique() > 1
        out[date] = group["f"].corr(group["r"], method=method) if enough else np.nan
    return pd.Series(out, dtype=float)


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_ic_for_all_dates_at_once_equals_one_correlation_per_date(panel, method):
    work = panel[["real", "noise_00"]].copy()
    target = panel[f"fwd_ret_{HORIZON}"].copy()
    dates = work.index.get_level_values(0).unique()
    work.loc[work.sample(400, random_state=1).index, "real"] = np.nan
    work["noise_00"] = work["noise_00"].round(0)                          # many ties
    work.loc[dates[10], "real"] = 2.0                                     # the same value for every name
    target.loc[dates[11]] = 0.01                                          # the same return for every name
    keep_two = work.loc[dates[12]].index[2:]
    work.loc[[(dates[12], name) for name in keep_two], "real"] = np.nan   # two names only

    fast = cross_sectional_ic(work, target, method=method, min_names=3)
    for column in work.columns:
        slow = _reference_ic(work[column], target, method).reindex(fast.index)
        assert np.allclose(fast[column], slow, equal_nan=True, atol=1e-12)
        assert fast[column].isna().equals(slow.isna())
    assert np.isnan(fast.loc[dates[10], "real"]) and np.isnan(fast.loc[dates[11], "real"]) and np.isnan(fast.loc[dates[12], "real"])
    assert fast["real"].iloc[-HORIZON:].isna().all()                      # no realised return yet

    # compute_ic is built on the same routine and keeps its old shape: only dates with at least one pair.
    series = compute_ic(work["real"], target, method=method)
    assert isinstance(series, pd.Series) and series.index.max() == dates[-HORIZON - 1]
    assert np.allclose(series, fast["real"].reindex(series.index), equal_nan=True)

    assert cross_sectional_ic(work, target, method=method, min_names=31).isna().all().all()   # 30 names exist
    with pytest.raises(ValueError, match="spearman"):
        cross_sectional_ic(work, target, method="kendall")
    with pytest.raises(ValueError, match="indexed by"):
        cross_sectional_ic(work.reset_index(drop=True), target)


def test_benjamini_yekutieli_q_values():
    p = pd.Series([0.001, 0.008, 0.039, 0.041, 0.6, np.nan], index=list("abcdef"))
    q = benjamini_yekutieli(p)
    harmonic = 1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5
    assert q["a"] == pytest.approx(0.001 * 5 * harmonic / 1)
    assert q["b"] == pytest.approx(0.008 * 5 * harmonic / 2)
    assert q["c"] == pytest.approx(min(0.039 * 5 * harmonic / 3, 0.041 * 5 * harmonic / 4))   # never above a larger p's q
    assert q["e"] == 1.0 and np.isnan(q["f"])
    assert (q.dropna().sort_values().index == p.dropna().sort_values().index).all()           # order is kept
    assert (q.dropna() >= p.dropna()).all()
    assert benjamini_yekutieli(pd.Series([0.03])).iloc[0] == pytest.approx(0.03)
    assert benjamini_yekutieli(pd.Series([np.nan, np.nan])).isna().all()
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        benjamini_yekutieli(pd.Series([0.2, 1.4]))


# ------------------------------------------------------------------------------- factor evidence


def test_the_real_factor_passes_and_the_noise_does_not(panel, factor_cols):
    evidence = factor_evidence(panel[factor_cols], panel[f"fwd_ret_{HORIZON}"], horizon=HORIZON, fdr=0.10)
    assert evidence.attrs["n_tested"] == len(factor_cols) and evidence.attrs["horizon"] == HORIZON
    assert list(evidence.index[:2]) == ["real", "score"] or list(evidence.index[:2]) == ["score", "real"]
    assert bool(evidence.loc["real", "significant"]) and evidence.loc["real", "t_stat"] > 4
    noise = evidence.loc[[c for c in factor_cols if c.startswith("noise_")]]
    assert not noise["significant"].any()
    # Several noise factors clear the single-test line by luck; the correction is what keeps them out.
    lucky = factor_evidence(_market(seed=3, n_noise=60).filter(like="noise_"), _market(seed=3, n_noise=60)[f"fwd_ret_{HORIZON}"], horizon=HORIZON)
    assert (lucky["p_value"] < 0.05).sum() >= 1 and not lucky["significant"].any()

    # The t-statistic is the library's Newey-West one; the p-value is more careful than the normal one.
    summary = ic_summary(compute_ic(panel["real"], panel[f"fwd_ret_{HORIZON}"]), horizon=HORIZON)
    assert evidence.loc["real", "t_stat"] == pytest.approx(summary["t_stat"]) and evidence.loc["real", "mean_ic"] == pytest.approx(summary["mean_ic"])
    from scipy import stats

    t_noise = float(noise["t_stat"].iloc[0])
    assert noise["p_value"].iloc[0] > 2 * stats.norm.sf(abs(t_noise))
    assert evidence.loc["real", "last_date"] == panel.index.get_level_values(0).unique()[-HORIZON - 1]


def test_evidence_never_uses_a_return_that_has_not_played_out(panel, factor_cols):
    target = panel[f"fwd_ret_{HORIZON}"]
    base = factor_evidence(panel[factor_cols], target, horizon=HORIZON)
    changed = panel[factor_cols].copy()
    last_days = changed.index.get_level_values(0) >= changed.index.get_level_values(0).unique()[-HORIZON]
    changed.loc[last_days] = 99.0 * np.random.default_rng(5).normal(size=(int(last_days.sum()), len(factor_cols)))
    again = factor_evidence(changed, target, horizon=HORIZON)
    pd.testing.assert_frame_equal(base, again)


def test_a_factor_with_little_history_is_reported_but_not_tested(panel):
    short = panel[["real", "noise_00"]].copy()
    dates = short.index.get_level_values(0)
    short.loc[dates < dates.unique()[-40], "noise_00"] = np.nan
    evidence = factor_evidence(short, panel[f"fwd_ret_{HORIZON}"], horizon=HORIZON, min_dates=60)
    assert evidence.attrs["n_tested"] == 1
    assert np.isnan(evidence.loc["noise_00", "t_stat"]) and not evidence.loc["noise_00", "significant"]
    assert evidence.loc["noise_00", "n_dates"] == 40 - HORIZON and np.isfinite(evidence.loc["noise_00", "mean_ic"])
    with pytest.raises(ValueError, match="horizon"):
        factor_evidence(short, panel[f"fwd_ret_{HORIZON}"], horizon=0)
    with pytest.raises(ValueError, match="fdr"):
        factor_evidence(short, panel[f"fwd_ret_{HORIZON}"], fdr=1.5)


# ------------------------------------------------------------------------------- today's signal


def _scores() -> pd.Series:
    dates = pd.bdate_range("2025-03-03", periods=3)
    values = {
        dates[0]: {"A": 2.0, "B": 1.0, "C": 0.5, "D": 0.0, "E": -0.5, "F": -1.0, "G": -2.0},
        dates[1]: {"A": 2.0, "B": 1.0, "C": 0.5, "D": 0.0, "E": -0.5, "F": -1.0, "G": -2.0},
        dates[2]: {"A": 0.4, "B": 1.0, "C": 2.5, "D": 0.0, "E": -3.0, "F": -1.0, "H": 0.7},   # G is gone, H is new
    }
    return pd.DataFrame(values).T.rename_axis(index="date", columns="ticker").stack().rename("score")


def test_snapshot_ranks_groups_and_moves():
    scores = _scores()
    snap = signal_snapshot(scores, quantile=0.3, lookbacks=(1, 2, 5))
    assert snap.attrs["as_of"] == "2025-03-05" and snap.attrs["n_names"] == 7 and snap.attrs["group_size"] == 2
    assert list(snap.index) == ["C", "B", "H", "A", "D", "F", "E"]
    assert list(snap["rank"]) == [1, 2, 3, 4, 5, 6, 7]
    assert list(snap.index[snap["side"] == "long"]) == ["C", "B"] and list(snap.index[snap["side"] == "short"]) == ["F", "E"]
    assert snap.loc["C", "rank_chg_1d"] == 2 and snap.loc["A", "rank_chg_1d"] == -3      # up two places, down three
    assert snap.loc["C", "score_chg_1d"] == pytest.approx(2.0) and np.isnan(snap.loc["H", "score_chg_1d"])
    assert snap.attrs["reference_dates"] == {"1d": "2025-03-04", "2d": "2025-03-03"}        # five days back does not exist
    assert snap["rank_chg_5d"].isna().all()

    changes = signal_changes(snap, lookback=1)
    assert changes == {"entered_long": ["C"], "left_long": ["A"], "entered_short": ["E"], "left_short": []}
    assert signal_changes(snap, lookback=5) == {"entered_long": [], "left_long": [], "entered_short": [], "left_short": []}
    with pytest.raises(ValueError, match="lookbacks"):
        signal_changes(snap, lookback=3)

    earlier = signal_snapshot(scores, as_of="2025-03-04", top_n=1)
    assert earlier.attrs["as_of"] == "2025-03-04" and list(earlier.index[earlier["side"] == "long"]) == ["A"]
    assert list(earlier.index[earlier["side"] == "short"]) == ["G"]
    with pytest.raises(ValueError, match="No date has at least"):
        signal_snapshot(scores, min_names=20)
    with pytest.raises(ValueError, match="indexed by"):
        signal_snapshot(scores.reset_index(drop=True))


def test_snapshot_ties_do_not_depend_on_row_order_and_components_are_attached():
    dates = pd.bdate_range("2025-03-03", periods=2)
    index = pd.MultiIndex.from_product([dates, list("ABCDEF")], names=["date", "ticker"])
    scores = pd.Series([1.0, 1.0, 0.0, 0.0, -1.0, -1.0] * 2, index=index, name="score")
    parts = pd.DataFrame({"value": np.arange(12.0), "momentum": -np.arange(12.0)}, index=index)
    one = signal_snapshot(scores, components=parts, top_n=1, lookbacks=(1,))
    two = signal_snapshot(scores.sample(frac=1.0, random_state=4), components=parts.sample(frac=1.0, random_state=5), top_n=1, lookbacks=(1,))
    pd.testing.assert_frame_equal(one, two)
    assert list(one.index[one["side"] == "long"]) == ["A"] and list(one.index[one["side"] == "short"]) == ["F"]
    assert one.loc["B", "value"] == 7.0 and one.loc["B", "momentum"] == -7.0


def test_describe_regime():
    dates = pd.bdate_range("2025-01-01", periods=8)
    regime = pd.Series([0, 0, 1, 1, 0, 0, 0, np.nan], index=dates)
    info = describe_regime(regime, labels={0: "calm", 1: "stress"})
    assert info == {"state": "calm", "since": "2025-01-07", "days": 3, "previous_state": "stress", "as_of": "2025-01-09"}
    assert describe_regime(regime, as_of="2025-01-06", labels={0: "calm", 1: "stress"})["state"] == "stress"
    steady = describe_regime(pd.Series([True, True], index=dates[:2]), labels={True: "stress"})
    assert steady["days"] == 2 and steady["previous_state"] is None and steady["state"] == "stress"
    with pytest.raises(ValueError, match="no state"):
        describe_regime(regime, as_of="2024-12-01")


# ------------------------------------------------------------------------------- the report and what is new


def _report(panel, factor_cols, as_of, previous=None, **kwargs):
    options = dict(horizon=HORIZON, components=["noise_00", "noise_01"], as_of=as_of, run_date=pd.Timestamp(as_of) + pd.Timedelta(days=1))
    options.update(kwargs)
    return build_signal_report(panel[factor_cols], panel[f"fwd_ret_{HORIZON}"], score="score", previous=previous, **options)


def test_first_run_then_the_next_day(panel, factor_cols):
    dates = panel.index.get_level_values(0).unique()
    first = _report(panel, factor_cols, dates[-2])
    assert first.as_of == dates[-2].strftime("%Y-%m-%d") and first.previous_as_of is None
    assert any(item["kind"] == "data" and "First run" in item["text"] for item in first.news)
    assert first.summary["significant"] == [name for name in first.evidence.index if first.evidence.loc[name, "significant"]]
    assert "real" in first.summary["significant"]
    assert first.summary["streaks"]["real"] == {"passes": True, "runs": 1, "since": first.as_of}
    json.dumps(first.summary)                                                # the summary can be stored as it is

    second = _report(panel, factor_cols, dates[-1], previous=first.summary)
    assert second.previous_as_of == first.as_of
    assert second.summary["streaks"]["real"] == {"passes": True, "runs": 2, "since": first.as_of}
    assert not any("First run" in item["text"] for item in second.news)
    assert not any(item["kind"] == "factor" and item["level"] == "new" for item in second.news)    # nothing changed status
    moved = second.changes["previous_run"]
    assert set(moved["entered_long"]) == set(second.summary["long"]) - set(first.summary["long"])
    assert set(moved["left_short"]) == set(first.summary["short"]) - set(second.summary["short"])
    names_news = [item for item in second.news if item["kind"] == "names"]
    assert names_news and all(first.as_of in item["text"] for item in names_news)
    assert second.has_news == any(item["level"] == "new" for item in second.news)

    with pytest.raises(ValueError, match="not before"):
        _report(panel, factor_cols, dates[-2], previous=second.summary)
    with pytest.raises(ValueError, match="no 'nope' column"):
        build_signal_report(panel[factor_cols], panel[f"fwd_ret_{HORIZON}"], score="nope")
    with pytest.raises(ValueError, match="components not found"):
        build_signal_report(panel[factor_cols], panel[f"fwd_ret_{HORIZON}"], score="score", components=["nope"])


def test_replaying_a_past_day_sees_only_what_was_known_then(panel, factor_cols):
    dates = panel.index.get_level_values(0).unique()
    day = dates[-30]
    replay = _report(panel, factor_cols, day)
    # The same report from a panel that simply ends on that day, with forward returns computed from prices up to it.
    truncated = panel[panel.index.get_level_values(0) <= day].copy()
    prices = (1 + truncated["ret"].unstack()).cumprod()
    truncated[f"fwd_ret_{HORIZON}"] = (prices.shift(-HORIZON) / prices - 1).stack(future_stack=True)
    assert truncated[f"fwd_ret_{HORIZON}"].notna().groupby(level=0).any().sum() == len(dates) - 29 - HORIZON
    then = build_signal_report(truncated[factor_cols], truncated[f"fwd_ret_{HORIZON}"], score="score", horizon=HORIZON,
                               components=["noise_00", "noise_01"], run_date=day + pd.Timedelta(days=1))
    pd.testing.assert_frame_equal(replay.evidence, then.evidence)
    pd.testing.assert_frame_equal(replay.snapshot, then.snapshot)
    assert replay.evidence["last_date"].max() == dates[-30 - HORIZON]


def test_a_factor_that_starts_or_stops_passing_is_news(panel, factor_cols):
    dates = panel.index.get_level_values(0).unique()
    first = _report(panel, factor_cols, dates[-2])
    before = json.loads(json.dumps(first.summary))
    before["streaks"]["real"] = {"passes": False, "runs": 7, "since": "2025-01-01"}       # it did not pass yesterday
    before["streaks"]["noise_03"] = {"passes": True, "runs": 4, "since": "2025-02-01"}     # this one did
    before["streaks"]["retired"] = {"passes": True, "runs": 9, "since": "2025-01-01"}      # and this one is gone
    second = _report(panel, factor_cols, dates[-1], previous=before)
    texts = [item["text"] for item in second.news if item["kind"] == "factor" and item["level"] == "new"]
    assert any(text.startswith("real now passes") and first.as_of in text for text in texts)
    assert any(text.startswith("noise_03 no longer passes") for text in texts)
    assert any(text.startswith("retired passed on") and "no longer among" in text for text in texts)
    assert second.summary["streaks"]["real"] == {"passes": True, "runs": 1, "since": second.as_of}
    assert second.summary["streaks"]["noise_03"]["runs"] == 1 and second.has_news


def test_warnings_stale_data_revisions_fading_edge_and_alerts(panel, factor_cols):
    dates = panel.index.get_level_values(0).unique()
    first = _report(panel, factor_cols, dates[-2])

    stale = _report(panel, factor_cols, dates[-1], run_date=dates[-1] + pd.Timedelta(days=9))
    assert stale.news[0]["level"] == "warning" and "9 days before the run" in stale.news[0]["text"]
    assert not any(item["level"] == "warning" for item in _report(panel, factor_cols, dates[-1], run_date=dates[-1] + pd.Timedelta(days=3)).news)

    edited = json.loads(json.dumps(first.summary))
    name = first.summary["long"][0]
    edited["scores"][name] -= 0.8                                                          # what was stored that day
    revised = _report(panel, factor_cols, dates[-1], previous=edited)
    notes = [item["text"] for item in revised.news if item["kind"] == "revision"]
    assert len(notes) == 1 and "differ" in notes[0] and name in notes[0] and "1 of" in notes[0]
    assert not any(item["kind"] == "revision" for item in _report(panel, factor_cols, dates[-1], previous=first.summary).news)

    # A factor that passes on the whole history while its recent IC has the other sign is flagged.
    faded = panel[factor_cols].copy()
    recent_days = faded.index.get_level_values(0) >= dates[-90]
    faded.loc[recent_days, "real"] = -faded.loc[recent_days, "real"]
    watch = build_signal_report(faded, panel[f"fwd_ret_{HORIZON}"], score="score", horizon=HORIZON, recent=60, run_date=dates[-1])
    assert bool(watch.evidence.loc["real", "significant"]) and watch.evidence.loc["real", "recent_ic"] < 0
    assert any(item["level"] == "watch" and item["text"].startswith("real passes on the whole history") for item in watch.news)

    alerted = _report(panel, factor_cols, dates[-1], alerts=["SIMULATED DATA"], notes=["30 names"])
    assert alerted.news[0] == {"kind": "data", "level": "warning", "text": "SIMULATED DATA"} and alerted.notes == ["30 names"]


def test_regime_changes_are_news(panel, factor_cols):
    dates = panel.index.get_level_values(0).unique()
    regime = pd.Series(False, index=dates)
    regime.iloc[-1:] = True
    labels = {False: "calm", True: "stress"}
    first = _report(panel, factor_cols, dates[-2], regime=regime, regime_labels=labels)
    assert first.regime["state"] == "calm" and any(item["kind"] == "regime" and item["level"] == "info" for item in first.news)
    second = _report(panel, factor_cols, dates[-1], previous=first.summary, regime=regime, regime_labels=labels)
    assert second.regime == {"state": "stress", "since": second.as_of, "days": 1, "previous_state": "calm", "as_of": second.as_of}
    assert any(item["kind"] == "regime" and item["level"] == "new" and "from calm to stress" in item["text"] for item in second.news)
    # Without an earlier run, a regime that changed within the last days is still pointed out.
    alone = _report(panel, factor_cols, dates[-1], regime=regime, regime_labels=labels)
    assert any(item["kind"] == "regime" and item["level"] == "new" for item in alone.news)


# ------------------------------------------------------------------------------- risk of the long-short portfolio


@pytest.fixture(scope="module")
def risk_model(panel) -> FactorRiskModel:
    """The market and two styles, fitted on the same panel: "real" moves the returns, "noise_00" does not."""
    return FactorRiskModel(style_factors=["real", "noise_00"], return_col="ret", min_assets=20).fit(panel)


def test_long_short_weights_are_the_two_groups_equally_weighted():
    scores = _scores()
    day = scores.xs(pd.Timestamp("2025-03-05"), level=0)
    snap = signal_snapshot(scores, quantile=0.3)
    weights = long_short_weights(day, quantile=0.3)
    assert weights.to_dict() == {"C": 0.5, "B": 0.5, "F": -0.5, "E": -0.5}
    assert set(weights.index[weights > 0]) == set(snap.index[snap["side"] == "long"])
    assert set(weights.index[weights < 0]) == set(snap.index[snap["side"] == "short"])
    assert long_short_weights(day, top_n=1).to_dict() == {"C": 1.0, "E": -1.0}
    thirds = long_short_weights(day, top_n=3)
    assert thirds[thirds > 0].sum() == pytest.approx(1.0) and thirds[thirds < 0].sum() == pytest.approx(-1.0) and len(thirds) == 6
    # the order of the rows does not matter, and a score that is not a number is no score
    pd.testing.assert_series_equal(long_short_weights(day.sample(frac=1.0, random_state=1), quantile=0.3).sort_index(), weights.sort_index())
    odd = day.copy()
    odd["C"] = np.inf
    assert "C" not in long_short_weights(odd, quantile=0.3).index
    assert long_short_weights(pd.Series({"A": 1.0})).empty and long_short_weights(pd.Series({"A": 1.0, "B": np.nan})).empty
    assert long_short_weights(pd.Series(dtype=float)).empty


def test_signal_risk_is_the_models_decomposition_of_the_two_groups(panel, risk_model):
    snap = signal_snapshot(panel["score"])
    as_of = pd.Timestamp(snap.attrs["as_of"])
    risk = signal_risk(risk_model, snap)
    weights = long_short_weights(panel["score"].xs(as_of, level=0))
    direct = risk_model.decompose(weights, as_of)

    assert risk["date"] == snap.attrs["as_of"] and risk["n_long"] == 6 and risk["n_short"] == 6 and risk["uncovered"] == []
    assert risk["volatility"] == pytest.approx(direct["total_vol"], abs=1e-6) and 0.05 < risk["volatility"] < 0.60
    assert list(risk["sources"]) == ["market", "style", "specific"]
    assert sum(risk["sources"].values()) == pytest.approx(1.0, abs=1e-5)
    assert risk["sources"]["market"] == pytest.approx(0.0, abs=1e-6)             # one unit long, one unit short
    assert risk["sources"]["specific"] == pytest.approx(direct["specific_share"], abs=1e-6)
    assert risk["source_names"] == {"market": "Market", "style": "Styles", "specific": "Stock-specific"}
    # the score is the "real" characteristic, so the portfolio is loaded on that style and on nothing else
    lead = risk["factors"][0]
    assert lead["factor"] == "real" and lead["group"] == "style" and lead["exposure"] > 1.5 and lead["share"] > 0.05
    assert [item["factor"] for item in risk["factors"]] == list(direct["factor_contribution"].abs().sort_values(ascending=False).index)
    assert lead["share"] == pytest.approx(direct["factor_contribution"]["real"], abs=1e-6)
    assert json.loads(json.dumps(risk)) == risk                                    # plain numbers and text: it can be stored

    assert len(signal_risk(risk_model, snap, top=1)["factors"]) == 1
    renamed = signal_risk(risk_model, snap, source_names={"style": "Characteristics"})
    assert renamed["source_names"]["style"] == "Characteristics" and renamed["source_names"]["market"] == "Market"

    # an earlier day is decomposed with the forecast of that day, not today's
    earlier = signal_snapshot(panel["score"], as_of=panel.index.get_level_values(0).unique()[-40])
    then = signal_risk(risk_model, earlier)
    assert then["date"] == earlier.attrs["as_of"] and then["volatility"] != pytest.approx(risk["volatility"], abs=1e-9)
    cut = panel[panel.index.get_level_values(0) <= earlier.attrs["as_of"]]
    refit = FactorRiskModel(style_factors=["real", "noise_00"], return_col="ret", min_assets=20).fit(cut)
    assert signal_risk(refit, earlier)["volatility"] == pytest.approx(then["volatility"], rel=1e-6)   # nothing from later days

    # no forecast yet on that date, an empty group, or an object that is not a risk model
    first_days = signal_snapshot(panel["score"], as_of=panel.index.get_level_values(0).unique()[20])
    assert signal_risk(risk_model, first_days) is None
    one_sided = snap.copy()
    one_sided.loc[one_sided["side"] == "short", "side"] = "neutral"
    assert signal_risk(risk_model, one_sided) is None
    with pytest.raises(ValueError, match="decompose"):
        signal_risk(object(), snap)


class _ClosedExchange:
    """A risk model in which the stock "S00" has no forecast on the latest date, as when its exchange was closed."""

    def __init__(self, model: FactorRiskModel, closed: str = "S00", days: int = 1):
        self._model, self._closed = model, closed
        self.dates_, self.factor_groups_ = model.dates_, model.factor_groups_
        self._no_bar = set(model.dates_[-int(days):])

    def decompose(self, weights: pd.Series, date):
        day = self.dates_[self.dates_.searchsorted(pd.Timestamp(date), side="right") - 1]
        if day not in self._no_bar or self._closed not in weights.index:
            return self._model.decompose(weights, date)
        out = self._model.decompose(weights.drop(self._closed), date)
        return {**out, "uncovered": [self._closed]}


def test_a_stock_without_a_bar_today_gets_the_forecast_of_its_latest_bar(panel, risk_model):
    dates = panel.index.get_level_values(0).unique()
    scores = panel["score"].copy()
    scores.loc[(dates[-1], "S00")] = scores.xs(dates[-1], level=0).max() + 1.0      # "S00" leads the long group
    snap = signal_snapshot(scores)
    assert snap.loc["S00", "side"] == "long"
    complete = signal_risk(risk_model, snap, as_of=dates[-2])

    # the day before, every name of the two groups had a forecast: that one is used, whole
    risk = signal_risk(_ClosedExchange(risk_model), snap)
    assert risk["date"] == f"{dates[-2]:%Y-%m-%d}" and risk["uncovered"] == [] and risk == complete
    # closed for longer than the model is allowed to look back: the stock is left out, and the report says so
    for stale in (signal_risk(_ClosedExchange(risk_model, days=10), snap), signal_risk(_ClosedExchange(risk_model), snap, max_stale=0)):
        assert stale["date"] == f"{dates[-1]:%Y-%m-%d}" and stale["uncovered"] == ["S00"]
        assert stale["volatility"] != pytest.approx(complete["volatility"], rel=1e-3)

    report = build_signal_report(panel[["real", "score"]].assign(score=scores), panel[f"fwd_ret_{HORIZON}"], score="score",
                                 horizon=HORIZON, risk_model=_ClosedExchange(risk_model))
    note = [item["text"] for item in report.news if item["kind"] == "risk"]
    assert len(note) == 1 and f"The risk model's latest forecast for these stocks is from {dates[-2]:%Y-%m-%d}." in note[0]
    left_out = build_signal_report(panel[["real", "score"]].assign(score=scores), panel[f"fwd_ret_{HORIZON}"], score="score",
                                   horizon=HORIZON, risk_model=_ClosedExchange(risk_model, days=10))
    assert "It has no forecast for S00, left out here." in [item["text"] for item in left_out.news if item["kind"] == "risk"][0]


def test_the_report_says_how_risky_the_long_short_portfolio_is(panel, factor_cols, risk_model, tmp_path):
    dates = panel.index.get_level_values(0).unique()
    plain = _report(panel, factor_cols, dates[-2])
    assert plain.risk is None and plain.summary["risk"] is None and not any(item["kind"] == "risk" for item in plain.news)
    assert "Risk of the long-short portfolio" not in plain.to_markdown()

    first = _report(panel, factor_cols, dates[-2], risk_model=risk_model)
    risk = first.risk
    assert risk == signal_risk(risk_model, first.snapshot) and first.summary["risk"] == risk
    json.dumps(first.summary)
    news = [item for item in first.news if item["kind"] == "risk"]
    assert len(news) == 1 and news[0]["level"] == "info"
    own = risk["sources"]["specific"]
    assert news[0]["text"] == (
        f"Predicted volatility of the long-short portfolio: {risk['volatility']:.1%} a year, {own:.0%} of the variance "
        f"stock-specific and {1 - own:.0%} from the factors the stocks share; the largest is real ({risk['factors'][0]['share']:+.0%})."
    )
    assert first.has_news == any(item["level"] == "new" for item in first.news)       # a risk figure alone is not news
    text = first.to_markdown()
    assert "### Risk of the long-short portfolio" in text and f"Predicted volatility {risk['volatility']:.1%} a year" in text
    assert "market 0%" in text and "Largest factors: real (exposure +" in text and "-0%" not in text

    # the next day: no risk news while the forecast moves little
    second = _report(panel, factor_cols, dates[-1], previous=first.summary, risk_model=risk_model)
    assert [item["level"] for item in second.news if item["kind"] == "risk"] == ["info"]
    # ... and news when it moved by more than a quarter since the previous run, in either direction
    for stored, word in ((0.5 * second.risk["volatility"], "rose"), (2.0 * second.risk["volatility"], "fell")):
        before = json.loads(json.dumps(first.summary))
        before["risk"]["volatility"] = stored
        moved = _report(panel, factor_cols, dates[-1], previous=before, risk_model=risk_model)
        items = [item for item in moved.news if item["kind"] == "risk"]
        assert [item["level"] for item in items] == ["new", "info"] and moved.has_news
        assert items[0]["text"] == (
            f"The predicted volatility of the long-short portfolio {word} from {stored:.1%} to {second.risk['volatility']:.1%} "
            f"a year since the run for {first.as_of}."
        )
    steady = json.loads(json.dumps(first.summary))
    steady["risk"]["volatility"] = 1.2 * second.risk["volatility"]                       # a sixth lower: within the band
    assert [item["level"] for item in _report(panel, factor_cols, dates[-1], previous=steady, risk_model=risk_model).news
            if item["kind"] == "risk"] == ["info"]
    wide_band = _report(panel, factor_cols, dates[-1], previous=before, risk_model=risk_model, risk_change=1.5)
    assert [item["level"] for item in wide_band.news if item["kind"] == "risk"] == ["info"]
    # a previous run made without a risk model has nothing to compare with
    assert [item["level"] for item in _report(panel, factor_cols, dates[-1], previous=plain.summary, risk_model=risk_model).news
            if item["kind"] == "risk"] == ["info"]
    # ... and neither has one that ranked the names on another score: it held another portfolio
    other_score = {**before, "score": "noise_00"}
    assert [item["level"] for item in _report(panel, factor_cols, dates[-1], previous=other_score, risk_model=risk_model).news
            if item["kind"] == "risk"] == ["info"]

    # before the model's first forecast the report says so and carries on
    early = _report(panel, factor_cols, dates[40], risk_model=risk_model)
    assert early.risk is None and early.summary["risk"] is None
    assert [item["text"] for item in early.news if item["kind"] == "risk"] == [
        f"The risk model has no forecast for the long-short portfolio on {dates[40]:%Y-%m-%d}."
    ]

    # on the page: a fifth key figure and a section with the sources and the largest factors
    named = _report(panel, factor_cols, dates[-1], previous=first.summary, risk_model=risk_model,
                    risk_source_names={"style": "Characteristics"}, notes=["Thirty simulated names."])
    paths = write_signal_report(named, tmp_path / "with_risk", charts=False, labels={"real": "The real one"})
    page = paths["html"].read_text(encoding="utf-8")
    assert "Predicted risk" in page and f"{named.risk['volatility']:.1%}" in page and "a year, long-short portfolio" in page
    assert page.index("<h3>Short group") < page.index("<h2>Risk of the long-short portfolio</h2>") < page.index("<h2>Data notes</h2>")
    assert "6 names long, 6 short" in page and "Share of variance" in page and "Characteristics" in page and "The real one" in page
    assert "Stock-specific" in page and "+0.0%" not in page and "-0.0%" not in page
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["risk"] == named.risk
    assert "### Risk of the long-short portfolio" in paths["markdown"].read_text(encoding="utf-8")
    without = write_signal_report(plain, tmp_path / "without_risk", charts=False)["html"].read_text(encoding="utf-8")
    assert "Predicted risk" not in without and "Risk of the long-short portfolio" not in without


# ------------------------------------------------------------------------------- state between runs


def test_state_keeps_one_run_per_day_and_finds_the_previous_one(tmp_path):
    path = tmp_path / "nested" / "signal_state.json"
    assert load_signal_state(path) == {"version": 1, "runs": []} and previous_summary(load_signal_state(path)) is None
    for day, n in [("2025-03-03", 1), ("2025-03-04", 2), ("2025-03-04", 3), ("2025-03-06", 4)]:
        update_signal_state(path, {"as_of": day, "n": n})
    state = load_signal_state(path)
    assert [(run["as_of"], run["n"]) for run in state["runs"]] == [("2025-03-03", 1), ("2025-03-04", 3), ("2025-03-06", 4)]
    assert previous_summary(state)["n"] == 4
    assert previous_summary(state, as_of="2025-03-06")["n"] == 3            # strictly earlier
    assert previous_summary(state, as_of=pd.Timestamp("2025-03-04"))["n"] == 1
    assert previous_summary(state, as_of="2025-03-03") is None

    update_signal_state(path, {"as_of": "2025-03-07", "n": 5}, keep=2)
    assert [run["as_of"] for run in load_signal_state(path)["runs"]] == ["2025-03-06", "2025-03-07"]
    assert not list(path.parent.glob("*.tmp"))

    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not a signal state file"):
        load_signal_state(path)
    path.write_text(json.dumps({"runs": [{"no_date": 1}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a signal state file"):
        load_signal_state(path)


# ------------------------------------------------------------------------------- files


def test_two_days_of_reports_on_disk(panel, factor_cols, tmp_path):
    dates = panel.index.get_level_values(0).unique()
    out = tmp_path / "reports"
    market = (1 + panel["ret"].groupby(level=0).mean()).cumprod()
    stress = pd.Series(False, index=dates)
    stress.iloc[100:140] = True
    strategy = panel["ret"].groupby(level=0).mean()

    for day in (dates[-2], dates[-1]):
        state = load_signal_state(out / "signal_state.json")
        report = _report(panel, factor_cols, day, previous=previous_summary(state, as_of=day), regime=stress,
                         regime_labels={False: "calm", True: "stress"}, alerts=["SIMULATED <DATA>"])
        paths = write_signal_report(report, out, market=market.loc[:day], stress=stress.loc[:day], strategy_returns=strategy.loc[:day],
                                    labels={"score": "My score", "noise_00": "First part"})

    assert {path.name for path in out.iterdir()} == {
        "latest.html", f"signals_{dates[-2]:%Y-%m-%d}.html", f"signals_{dates[-1]:%Y-%m-%d}.html", "latest.json", "whats_new.md", "signal_state.json",
    }
    assert [run["as_of"] for run in load_signal_state(paths["state"])["runs"]] == [f"{dates[-2]:%Y-%m-%d}", f"{dates[-1]:%Y-%m-%d}"]
    page = paths["html"].read_text(encoding="utf-8")
    assert page == paths["dated_html"].read_text(encoding="utf-8")
    for heading in ("What is new", "Evidence for each factor", "Today&#x27;s signal: My score", "How the signal has predicted",
                    "Strategy built on the signal", "Market regime", "Recent runs"):
        assert heading in page
    assert page.count("data:image/png;base64,") == 6 and "http://" not in page and "https://" not in page    # nothing fetched from outside
    assert "SIMULATED &lt;DATA&gt;" in page and "<DATA>" not in page                                         # text is escaped
    assert f"Compared with the run for {dates[-2]:%Y-%m-%d}" in page and "First part" in page
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == report.summary
    text = paths["markdown"].read_text(encoding="utf-8")
    assert text.startswith(f"## Signal report as of {dates[-1]:%Y-%m-%d}") and "### What is new" in text and "| real |" in text
    assert "**WARNING** SIMULATED <DATA>" in text and "Runs in a row" in text

    # Running again for the same day replaces that day's entry and still compares with the day before.
    state = load_signal_state(out / "signal_state.json")
    again = _report(panel, factor_cols, dates[-1], previous=previous_summary(state, as_of=dates[-1]))
    assert again.previous_as_of == f"{dates[-2]:%Y-%m-%d}"
    tables_only = write_signal_report(again, out, charts=False)
    assert len(load_signal_state(tables_only["state"])["runs"]) == 2
    assert "data:image/png" not in tables_only["html"].read_text(encoding="utf-8")


def test_html_report_builder(tmp_path):
    import matplotlib.pyplot as plt

    page = HtmlReport("Title & <more>", subtitle="As of today", footer="The end")
    page.heading("Section").paragraph("Body <script>alert(1)</script>").heading("Sub", level=3)
    page.status_list([("new", "one"), ("warning", "two <b>")]).status_list([])
    page.key_figures([("Label", "12", "detail"), ("Other", "x", None)])
    table = pd.DataFrame(
        {"value": [1.23456, np.nan], "count": [1200, 3], "flag": [True, False], "when": pd.to_datetime(["2025-01-02", "2025-01-03"]), "names": [["a", "b"], []]},
        index=pd.Index(["first", "<second>"], name="row"),
    )
    page.table(table, formats={"value": "{:+.1f}", "count": lambda v: f"{v} pcs"}, rename={"value": "Value"}, caption="A caption", index_label="Row name")
    page.table(table, max_rows=1, collapsed="Show it", index=False)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    page.figure(fig, caption="A line", alt='Line "chart"')
    html = page.to_html()

    assert html.startswith("<!DOCTYPE html>") and "<title>Title &amp; &lt;more&gt;</title>" in html
    assert "<script>" not in html and "&lt;script&gt;" in html and "two &lt;b&gt;" in html
    assert '<span class="tag new">New</span>' in html and '<span class="tag warning">Warning</span>' in html
    assert "<td>+1.2</td>" in html and "<td>1200 pcs</td>" in html and "<td></td>" in html              # NaN is an empty cell
    assert '<td class="text">Yes</td>' in html and '<td class="text">2025-01-02</td>' in html and '<td class="text">a, b</td>' in html
    assert "<th>&lt;second&gt;</th>" in html and '<th class="text">Row name</th>' in html and ">Value</th>" in html
    assert "1 more rows not shown." in html and "<details><summary>Show it</summary>" in html
    assert 'alt="Line &quot;chart&quot;"' in html and html.count("data:image/png;base64,") == 1
    assert not plt.get_fignums()                                                                        # the figure was closed
    saved = page.save(tmp_path / "deep" / "page.html")
    assert saved.read_text(encoding="utf-8") == html

    with pytest.raises(ValueError, match="Unknown status"):
        page.status_list([("urgent", "x")])
    with pytest.raises(ValueError, match="level must be"):
        page.heading("x", level=1)
    with pytest.raises(ValueError, match="DataFrame"):
        page.table([1, 2])
