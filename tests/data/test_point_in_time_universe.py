"""Point-in-time universes: membership must only ever depend on what was known on the date."""
from __future__ import annotations

import pandas as pd
import pytest

from factorlab.core import Pipeline
from factorlab.data.universe import PointInTimeUniverse, UniverseFilter


@pytest.fixture
def universe() -> PointInTimeUniverse:
    intervals = pd.DataFrame(
        {
            "id": ["AAA", "AAA", "BBB", "CCC", "DDD"],
            "start": ["2020-01-01", "2021-01-01", "2020-06-01", None, "2020-01-01"],
            "end": ["2020-07-01", None, None, "2020-03-01", "2020-09-15"],
        }
    )
    return PointInTimeUniverse(intervals, name="toy", known_through="2022-01-01")


def test_membership_is_half_open_and_keeps_departed_names(universe):
    assert universe.members("2020-02-28") == ["AAA", "CCC", "DDD"]
    assert universe.members("2020-03-01") == ["AAA", "DDD"]            # CCC leaves on its end date
    assert universe.members("2020-06-30") == ["AAA", "BBB", "DDD"]
    assert universe.members("2020-07-01") == ["BBB", "DDD"]            # AAA out ...
    assert universe.members("2021-01-01") == ["AAA", "BBB"]            # ... and back in
    # Departed names are still part of the object: that is the whole point.
    assert set(universe.ids) == {"AAA", "BBB", "CCC", "DDD"}
    assert set(universe.departed()) == {"CCC", "DDD"}
    assert set(universe.departed(as_of="2020-08-01")) == {"AAA", "CCC"}
    assert universe.ever_members("2020-04-01", "2020-05-01") == ["AAA", "DDD"]
    assert not universe.is_survivor_only


def test_membership_matrix_matches_pointwise_queries(universe):
    dates = pd.bdate_range("2019-12-30", "2021-02-01")
    matrix = universe.membership(dates)
    assert matrix.shape == (len(dates), 4)
    for date in dates[::17]:
        assert sorted(matrix.columns[matrix.loc[date]]) == universe.members(date)
    counts = universe.counts(dates)
    assert counts.loc["2020-02-03"] == 3 and counts.loc["2020-12-01"] == 1
    assert not matrix.reindex(columns=["ZZZ"]).any().any()
    assert not universe.membership(dates, ["ZZZ"]).to_numpy().any()   # unknown ids are never members


def test_overlapping_and_touching_intervals_are_merged():
    frame = pd.DataFrame(
        {"id": ["X", "X", "X", "X"], "start": ["2020-01-01", "2020-02-01", "2020-03-01", "2021-01-01"],
         "end": ["2020-02-15", "2020-03-01", "2020-04-01", "2021-02-01"]}
    )
    merged = PointInTimeUniverse(frame).to_frame()
    assert merged["start"].tolist() == [pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")]
    assert merged["end"].tolist() == [pd.Timestamp("2020-04-01"), pd.Timestamp("2021-02-01")]


def test_mask_and_filter_panel(universe):
    dates = pd.to_datetime(["2020-02-03", "2020-08-03", "2021-02-01"])
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB", "CCC", "ZZZ"]], names=["date", "ticker"])
    panel = pd.DataFrame({"close": 1.0, "signal": 0.5}, index=index)
    mask = universe.mask(panel.index)
    expected = {
        ("2020-02-03", "AAA"): True, ("2020-02-03", "BBB"): False, ("2020-02-03", "CCC"): True,
        ("2020-08-03", "AAA"): False, ("2020-08-03", "BBB"): True, ("2020-08-03", "CCC"): False,
        ("2021-02-01", "AAA"): True, ("2021-02-01", "BBB"): True, ("2021-02-01", "CCC"): False,
    }
    for (date, ticker), value in expected.items():
        assert bool(mask.loc[(pd.Timestamp(date), ticker)]) is value
    assert not mask.xs("ZZZ", level=1).any()

    kept = universe.filter_panel(panel)
    assert len(kept) == sum(expected.values())
    flagged = universe.filter_panel(panel, flag_col="in_universe")
    assert len(flagged) == len(panel) and flagged["in_universe"].sum() == len(kept)


def test_universe_filter_blanks_signal_outside_membership_inside_a_pipeline(universe):
    dates = pd.to_datetime(["2020-02-03", "2020-08-03"])
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "ticker"])
    panel = pd.DataFrame({"close": [10.0, 20.0, 11.0, 21.0], "signal": [1.0, 2.0, 3.0, 4.0]}, index=index)
    out = Pipeline([("membership", UniverseFilter(universe, filter_col="signal"))]).fit_transform(panel)
    assert out["signal"].isna().tolist() == [False, True, True, False]
    assert out["close"].notna().all()                                  # prices are left alone
    with pytest.raises(ValueError):
        UniverseFilter(universe, filter_col="missing").fit(panel)


def test_static_list_is_flagged_as_survivor_only():
    static = PointInTimeUniverse.static(["AAPL", "MSFT", "AAPL"])
    assert static.is_survivor_only and static.ids == ["AAPL", "MSFT"]
    assert "SURVIVOR-ONLY" in repr(static)
    assert static.members("1995-01-01") == ["AAPL", "MSFT"]            # which is exactly the look-ahead problem


def test_from_changes_rolls_todays_members_back_through_the_log():
    changes = pd.DataFrame(
        {
            "date": ["2021-03-01", "2022-05-02", "2023-01-10", "2019-01-01"],
            "added": ["X", "Y", None, "TOO_OLD"],
            "removed": ["P", "Q", "X", "Z"],
        }
    )
    universe = PointInTimeUniverse.from_changes(
        ["Y", "M", "K"], changes, as_of="2024-01-01", start="2020-01-01", current_start={"K": "2020-09-01"}
    )
    frame = universe.to_frame().set_index("id")
    assert frame.loc["P", "end"] == pd.Timestamp("2021-03-01")         # removed names come back ...
    assert frame.loc["Q", "end"] == pd.Timestamp("2022-05-02")
    assert frame.loc["X", "start"] == pd.Timestamp("2021-03-01")       # ... and a name added then removed
    assert frame.loc["X", "end"] == pd.Timestamp("2023-01-10")
    assert frame.loc["Y", "start"] == pd.Timestamp("2022-05-02")       # never backdated before its addition
    assert frame.loc["K", "start"] == pd.Timestamp("2020-09-01")       # known joining date caps the start
    assert frame.loc["M", "start"] == pd.Timestamp("2020-01-01")
    assert "TOO_OLD" not in frame.index and "Z" not in frame.index     # before `start`: ignored

    assert universe.members("2020-06-01") == ["M", "P", "Q"]
    assert universe.members("2021-06-01") == ["K", "M", "Q", "X"]
    assert universe.members("2023-06-01") == ["K", "M", "Y"]
    assert set(universe.departed()) == {"P", "Q", "X"}
    with pytest.raises(ValueError, match="no membership records before"):
        universe.members("2019-06-01")                                 # refuses to guess


def test_from_changes_reports_contradictions_and_applies_aliases():
    changes = pd.DataFrame(
        {"date": ["2015-01-05", "2018-06-01"], "added": ["FB", "NEVER_SEEN_AGAIN"], "removed": ["OLD", "META"]}
    )
    universe = PointInTimeUniverse.from_changes(["META"], changes, as_of="2024-01-01", start="2010-01-01", aliases={"FB": "META"})
    frame = universe.to_frame().set_index("id")
    assert frame.loc["META", "start"] == pd.Timestamp("2015-01-05")    # the FB addition is matched to META
    assert frame.loc["OLD", "end"] == pd.Timestamp("2015-01-05")
    assert len(universe.notes) == 2                                     # both inconsistent rows are reported
    assert any("NEVER_SEEN_AGAIN" in n for n in universe.notes) and any("still a member" in n for n in universe.notes)


def test_from_snapshots_and_csv_round_trip(tmp_path):
    universe = PointInTimeUniverse.from_snapshots(
        {"2020-01-31": ["A", "B"], "2020-02-29": ["A", "C"], "2020-03-31": ["A", "B", "C"]}
    )
    assert universe.members("2020-02-10") == ["A", "B"]
    assert universe.members("2020-03-10") == ["A", "C"]
    assert universe.members("2020-04-10") == ["A", "B", "C"]
    path = tmp_path / "universe.csv"
    universe.to_csv(path)
    again = PointInTimeUniverse.read_csv(path)
    pd.testing.assert_frame_equal(again.to_frame(), universe.to_frame())
    renamed = universe.rename_ids({"A": "ALPHA"}).restrict(["ALPHA", "B"])
    assert renamed.ids == ["ALPHA", "B"]
    assert universe.describe()["n_ids_ever"] == 3


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        PointInTimeUniverse(pd.DataFrame({"id": ["A"], "start": ["2020-01-01"]}))
    with pytest.raises(ValueError):
        PointInTimeUniverse.from_snapshots({})
    with pytest.raises(ValueError):
        PointInTimeUniverse.static(["A"]).mask(pd.Index([1, 2, 3]))
    empty = PointInTimeUniverse(pd.DataFrame({"id": [], "start": [], "end": []}))
    assert len(empty) == 0 and empty.counts(["2020-01-01"]).iloc[0] == 0 and empty.members("2020-01-01") == []
