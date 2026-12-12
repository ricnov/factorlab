"""The survivorship audit must be loud exactly when the data is limited to survivors."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.data.universe import (
    PointInTimeUniverse,
    SurvivorshipBiasError,
    SurvivorshipBiasWarning,
    audit_survivorship,
)

DATES = pd.bdate_range("2018-01-01", "2021-12-31")


def _panel(spans: dict) -> pd.DataFrame:
    """``spans``: ticker -> (first date, last date) of available prices."""
    pieces = []
    for ticker, (first, last) in spans.items():
        days = DATES[(DATES >= first) & (DATES <= last)]
        pieces.append(pd.DataFrame({"close": 10.0}, index=pd.MultiIndex.from_product([days, [ticker]], names=["date", "ticker"])))
    return pd.concat(pieces).sort_index()


def _universe() -> PointInTimeUniverse:
    intervals = pd.DataFrame(
        {
            "id": ["LIVE1", "LIVE2", "LIVE3", "DEAD1", "DEAD2"],
            "start": ["2018-01-01"] * 5,
            "end": [None, None, None, "2019-07-01", "2020-03-02"],
        }
    )
    return PointInTimeUniverse(intervals, name="toy index", known_through="2021-12-31")


def test_static_ticker_list_triggers_the_warning():
    panel = _panel({t: ("2018-01-01", "2021-12-31") for t in ["A", "B", "C", "D"]})
    with pytest.warns(SurvivorshipBiasWarning, match="SURVIVOR-ONLY DATA"):
        report = audit_survivorship(panel, PointInTimeUniverse.static(["A", "B", "C", "D"]))
    assert report.survivor_only and report.severity == "high" and not report.point_in_time
    with pytest.warns(SurvivorshipBiasWarning, match="no membership history"):
        bare = audit_survivorship(panel)                               # no universe at all: same verdict
    assert bare.survivor_only and bare.n_survivors == 4 and bare.n_departed == 0


def test_point_in_time_universe_with_survivor_only_prices_is_caught():
    panel = _panel({t: ("2018-01-01", "2021-12-31") for t in ["LIVE1", "LIVE2", "LIVE3"]})
    with pytest.warns(SurvivorshipBiasWarning, match="SURVIVOR-ONLY PRICES"):
        report = audit_survivorship(panel, _universe())
    assert report.point_in_time and report.survivor_only and report.severity == "high"
    assert (report.n_ever, report.n_departed, report.n_departed_missing) == (5, 2, 2)
    assert report.departed_missing_ids == ["DEAD1", "DEAD2"] and report.missing_ids == ["DEAD1", "DEAD2"]
    # Coverage is measured on each date against that date's members: 3 of 5, then 3 of 4, then 3 of 3.
    assert report.coverage.loc["2018-06-01"] == pytest.approx(3 / 5)
    assert report.coverage.loc["2019-12-02"] == pytest.approx(3 / 4)
    assert report.coverage.loc["2021-06-01"] == pytest.approx(1.0)
    assert report.min_coverage == pytest.approx(0.6)
    assert "DEAD1" in report.summary()


def test_complete_point_in_time_data_passes_silently():
    spans = {t: ("2018-01-01", "2021-12-31") for t in ["LIVE1", "LIVE2", "LIVE3"]}
    spans.update({"DEAD1": ("2018-01-01", "2019-06-28"), "DEAD2": ("2018-01-01", "2020-02-28")})
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                  # any warning would fail the test
        report = audit_survivorship(_panel(spans), _universe())
    assert report.severity == "none" and not report.biased and not report.survivor_only
    assert report.n_missing == 0 and report.mean_coverage == pytest.approx(1.0)


def test_partial_coverage_is_reported_as_partial():
    spans = {t: ("2018-01-01", "2021-12-31") for t in ["LIVE1", "LIVE2", "LIVE3"]}
    spans["DEAD2"] = ("2018-01-01", "2020-02-28")                       # one of the two dead names has prices
    with pytest.warns(SurvivorshipBiasWarning, match="PARTIAL SURVIVORSHIP BIAS: 1 of 2"):
        report = audit_survivorship(_panel(spans), _universe())
    assert not report.survivor_only and report.severity == "moderate"
    assert report.n_departed_with_data == 1 and report.departed_missing_ids == ["DEAD1"]


def test_on_bias_raise_and_ignore():
    panel = _panel({t: ("2018-01-01", "2021-12-31") for t in ["LIVE1", "LIVE2", "LIVE3"]})
    with pytest.raises(SurvivorshipBiasError, match="SURVIVOR-ONLY PRICES"):
        audit_survivorship(panel, _universe(), on_bias="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = audit_survivorship(panel, _universe(), on_bias="ignore")
    assert report.survivor_only                                         # still reported, just not shouted
    with pytest.raises(ValueError):
        audit_survivorship(panel, _universe(), on_bias="whatever")


def test_universe_without_departures_is_suspicious():
    tickers = [f"T{i:02d}" for i in range(25)]
    intervals = pd.DataFrame({"id": tickers, "start": pd.Timestamp("2017-01-01") + pd.to_timedelta(range(25), unit="D"), "end": pd.NaT})
    universe = PointInTimeUniverse(intervals, name="too good to be true")
    panel = _panel({t: ("2018-01-01", "2021-12-31") for t in tickers})
    with pytest.warns(SurvivorshipBiasWarning, match="NO DEPARTURES"):
        report = audit_survivorship(panel, universe)
    assert report.survivor_only


def test_panel_with_names_that_stop_trading_is_not_called_survivor_only():
    spans = {"A": ("2018-01-01", "2021-12-31"), "B": ("2018-01-01", "2021-12-31"), "C": ("2018-01-01", "2019-05-31")}
    with pytest.warns(SurvivorshipBiasWarning, match="No membership history supplied"):
        report = audit_survivorship(_panel(spans))
    assert not report.survivor_only and report.severity == "moderate" and report.n_departed == 1


def test_warning_is_repeated_and_report_survives_pandas_attrs():
    panel = _panel({t: ("2018-01-01", "2021-12-31") for t in ["A", "B", "C"]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        import factorlab.data.universe.survivorship as module
        warnings.simplefilter("always", module.SurvivorshipBiasWarning)
        for _ in range(3):
            audit_survivorship(panel)                                   # same call site three times
    assert sum(issubclass(w.category, SurvivorshipBiasWarning) for w in caught) == 3
    report = audit_survivorship(panel, on_bias="ignore")
    left, right = panel.copy(), panel.copy()
    left.attrs["survivorship"] = report
    right.attrs["survivorship"] = report
    combined = pd.concat([left, right])                                 # must not choke on comparing attrs
    assert len(combined) == 2 * len(panel)
    assert np.isnan(report.mean_coverage) and set(report.to_dict()) >= {"severity", "survivor_only"}


def test_rejects_panels_it_cannot_audit():
    with pytest.raises(ValueError):
        audit_survivorship(pd.DataFrame({"close": [1.0]}, index=[0]))
    panel = _panel({"A": ("2018-01-01", "2018-12-31")})
    with pytest.raises(ValueError):
        audit_survivorship(panel, price_col="nope")


def test_a_report_in_attrs_does_not_slow_the_panel_down():
    """pandas deep-copies attrs on every operation; the report and the split list are shared instead."""
    import copy

    from factorlab.data.sources._meta import SharedList

    panel = _panel({"A": ("2020-01-01", "2020-12-31"), "B": ("2020-01-01", "2020-12-31")})
    report = audit_survivorship(panel, on_bias="ignore")
    assert copy.deepcopy(report) is report and copy.copy(report) is report
    events = SharedList([("2020-06-01", "A", 2.0)])
    assert copy.deepcopy(events) is events and events == [("2020-06-01", "A", 2.0)]

    panel.attrs["survivorship"] = report
    panel.attrs["split_events"] = events
    # A frame selection, not panel["close"]: pandas 2 caches a column the first time it is read, together
    # with the attrs the frame had at that moment.
    derived = (panel[["close"]] * 2.0).groupby(level=0).mean()
    assert derived.attrs["survivorship"] is report and derived.attrs["split_events"] is events
    # Combining two panels compares their attrs with ==; that must not raise.
    assert len(pd.concat([panel, panel])) == 2 * len(panel)
