"""Nasdaq-100 through time: a pinned member list, the change log, and one universe with the S&P 500."""
import pandas as pd
import pytest

from factorlab.data.sources import NASDAQ100_MEMBERS, fetch_nasdaq100_universe, fetch_us_large_universe, nasdaq100_universe
from factorlab.data.sources._http import DataSourceError
from factorlab.data.universe.point_in_time import PointInTimeUniverse

CHANGES = pd.DataFrame(
    [
        ("2020-06-22", "BBB", "OLD", "Bee Inc", "Old Co"),
        ("2024-12-23", "CCC", "OUT", "Cee Inc", "Out Co"),
        ("2027-03-01", "NEW", "AAA", "New Inc", "Aye Inc"),
        ("2027-05-03", "XXX", "WHO", "Ex Inc", "Who Inc"),
    ],
    columns=["date", "added", "removed", "added_name", "removed_name"],
).assign(date=lambda f: pd.to_datetime(f["date"]))
PINNED = dict(members=("AAA", "BBB", "CCC"), members_as_of="2026-12-24", start="2015-01-01")


def test_the_past_is_rebuilt_and_later_changes_are_applied():
    then = nasdaq100_universe(CHANGES, as_of="2026-12-26", **PINNED)
    assert sorted(then.members("2026-12-26")) == ["AAA", "BBB", "CCC"]
    assert sorted(then.members("2022-01-03")) == ["AAA", "BBB", "OUT"]
    assert sorted(then.members("2019-01-02")) == ["AAA", "OLD", "OUT"]
    # a day after the pinned list: its changes are applied first, one that does not fit is told and skipped
    later = nasdaq100_universe(CHANGES, as_of="2027-06-01", **PINNED)
    assert sorted(later.members("2027-06-01")) == ["BBB", "CCC", "NEW", "XXX"]
    assert sorted(later.members("2027-02-01")) == ["AAA", "BBB", "CCC"]
    assert any("'WHO' was removed but is not in the pinned list" in n for n in later.notes)
    # a day before the pinned list: what happened in between is undone
    before = nasdaq100_universe(CHANGES, as_of="2024-12-01", **PINNED)
    assert sorted(before.members("2024-12-01")) == ["AAA", "BBB", "OUT"]
    assert then.metadata.loc["CCC", "name"] == "Cee Inc"


def test_the_pinned_list_is_whole():
    assert len(NASDAQ100_MEMBERS) == len(set(NASDAQ100_MEMBERS)) == 101
    assert {"AAPL", "GOOG", "GOOGL", "ASML", "NVDA"} <= set(NASDAQ100_MEMBERS)


class _Page:
    def __init__(self, html):
        self.html = html

    def get_text(self, url, **kwargs):
        return self.html


def test_the_change_log_is_read_from_the_page():
    row = "<tr><td>June 22, 2020</td><td>DOCU</td><td>DocuSign</td><td>UAL</td><td>United Airlines</td><td>x</td></tr>"
    html = (
        "<table><tr><th rowspan=2>Date</th><th colspan=2>Added</th><th colspan=2>Removed</th><th rowspan=2>Reason</th></tr>"
        f"<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>{row}</table>"
    )
    universe = fetch_nasdaq100_universe(start="2019-01-01", http=_Page(html))
    assert "UAL" in universe.members("2020-06-19") and "UAL" not in universe.members("2020-06-22")
    with pytest.raises(DataSourceError, match="layout has changed"):
        fetch_nasdaq100_universe(http=_Page("<table><tr><th>Date</th></tr><tr><td>1</td></tr></table>"))


def test_both_indices_make_one_universe(monkeypatch):
    import factorlab.data.sources.nasdaq100 as source

    def universe(rows, meta):
        frame = pd.DataFrame(rows, columns=["id", "start", "end"])
        u = PointInTimeUniverse(frame, known_from="2020-01-01", known_through="2026-12-26")
        u.metadata = pd.DataFrame(meta).set_index("ticker")
        return u

    sp = universe([("AAA", "2020-01-01", None), ("BBB", "2020-01-01", "2022-01-03")], [dict(ticker="AAA", name="Aye", gics_sector=None), dict(ticker="BBB", name="Bee", gics_sector="Energy")])
    nq = universe([("BBB", "2021-06-01", "2023-01-03"), ("CCC", "2020-01-01", None), ("AAA", "2020-01-01", None)], [dict(ticker="AAA", name="Other", gics_sector="Industrials"), dict(ticker="CCC", name="Cee", gics_sector="Energy")])
    monkeypatch.setattr(source, "fetch_sp500_universe", lambda **k: sp)
    monkeypatch.setattr(source, "fetch_nasdaq100_universe", lambda **k: nq)
    both = fetch_us_large_universe()
    assert sorted(both.members("2021-01-04")) == ["AAA", "BBB", "CCC"]
    assert "BBB" in both.members("2022-06-01") and "BBB" not in both.members("2023-06-01")     # in either index is enough
    assert both.metadata.loc["AAA", "name"] == "Aye" and both.metadata.loc["AAA", "gics_sector"] == "Industrials"
    assert both.metadata["in_nasdaq100"].to_dict() == {"AAA": True, "BBB": False, "CCC": True}
