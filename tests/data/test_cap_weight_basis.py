"""Weights by market capitalisation while the capitalisations of a history are only partly known."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import cap_weight_basis


def _panel(caps_by_date, tickers, universe=None):
    dates = pd.bdate_range("2023-01-02", periods=len(caps_by_date))
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    cap = pd.Series(np.nan, index=index)
    for day, row in zip(dates, caps_by_date):
        for ticker, value in row.items():
            cap.loc[(day, ticker)] = value
    panel = pd.DataFrame({"mkt_cap": cap})
    if universe is not None:
        panel["in_universe"] = [t in universe for t in index.get_level_values(1)]
    return panel, dates


def test_share_counts_that_arrive_one_company_at_a_time_never_make_an_index_of_one_stock():
    tickers = list("ABCDEF")
    panel, dates = _panel(
        [
            {},                                                      # nothing known: equal weights
            {"A": 10.0},                                             # the first report: still equal weights
            {"A": 10.0, "B": 20.0},                                  # two of six: still equal weights
            {"A": 10.0, "B": 20.0, "C": 60.0},                       # half: capitalisations, the median for the rest
            {"A": 10.0, "B": 20.0, "C": 60.0, "D": 5.0, "E": 100.0},
        ],
        tickers,
    )
    basis, covered = cap_weight_basis(panel, return_coverage=True)
    wide = basis.unstack(level=1)
    assert covered.tolist() == [False, False, False, True, True]
    assert (wide.iloc[:3] == 1.0).all().all()
    assert wide.iloc[3].to_dict() == {"A": 10.0, "B": 20.0, "C": 60.0, "D": 20.0, "E": 20.0, "F": 20.0}
    assert wide.iloc[4].to_dict() == {"A": 10.0, "B": 20.0, "C": 60.0, "D": 5.0, "E": 100.0, "F": 20.0}
    weights = wide.div(wide.sum(axis=1), axis=0)
    assert float(weights.max().max()) < 0.5                         # no stock is the index
    assert (basis > 0.0).all() and basis.name == "cap_weight_basis"


def test_coverage_is_counted_among_the_members_of_the_universe():
    tickers = list("ABCDEFGH")
    # four members, two of them with a capitalisation; the four outsiders have none
    panel, _ = _panel([{"A": 10.0, "B": 30.0, "G": 500.0}], tickers, universe=set("ABCD"))
    basis, covered = cap_weight_basis(panel, min_names=2, return_coverage=True)
    assert bool(covered.iloc[0])
    row = basis.droplevel(0)
    assert row["C"] == 20.0 and row["D"] == 20.0                     # the median of the members, not of everyone
    assert row["G"] == 500.0 and row["E"] == 20.0
    # counted over all eight rows the same date is not covered: three of eight
    _, covered_all = cap_weight_basis(panel, universe_col=None, return_coverage=True)
    assert not bool(covered_all.iloc[0])


def test_zero_negative_and_infinite_capitalisations_count_as_unknown():
    panel, _ = _panel([{"A": 0.0, "B": -5.0, "C": np.inf, "D": 10.0, "E": 30.0, "F": 50.0}], list("ABCDEF"))
    row = cap_weight_basis(panel).droplevel(0)
    assert row.to_dict() == {"A": 30.0, "B": 30.0, "C": 30.0, "D": 10.0, "E": 30.0, "F": 50.0}


def test_two_share_classes_of_one_company_count_once():
    # both rows of Alphabet hold the value of the whole company
    panel, _ = _panel([{"GOOG": 100.0, "GOOGL": 100.0, "MSFT": 60.0, "NWS": 8.0}], ["GOOG", "GOOGL", "MSFT", "NWS"])
    row = cap_weight_basis(panel).droplevel(0)
    assert row.to_dict() == {"GOOG": 50.0, "GOOGL": 50.0, "MSFT": 60.0, "NWS": 8.0}      # one class alone keeps all of it
    assert cap_weight_basis(panel, companies={}).droplevel(0)["GOOG"] == 100.0
    # a class outside the universe does not take a part of the value
    panel["in_universe"] = [t != "GOOG" for t in panel.index.get_level_values(1)]
    assert cap_weight_basis(panel).droplevel(0)["GOOGL"] == 100.0


def test_inputs_are_checked():
    panel, _ = _panel([{"A": 1.0}], list("AB"))
    with pytest.raises(ValueError, match="no 'cap'"):
        cap_weight_basis(panel, cap_col="cap")
    with pytest.raises(ValueError, match="min_share"):
        cap_weight_basis(panel, min_share=0.0)
    with pytest.raises(ValueError, match="MultiIndex"):
        cap_weight_basis(panel.reset_index(drop=True))
