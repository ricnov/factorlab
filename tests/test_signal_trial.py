"""Signals followed on paper (factorlab.research.signal_trial): the rule, the record, and what it must never do."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources._http import DataSourceError
from factorlab.research.signal_trial import (
    FundHoldingsScore,
    SignalTrial,
    TrialData,
    TrialSignal,
    best_fifth,
    default_signals,
    holdings_quarter,
    rd_to_market_score,
)

STOCKS = [f"S{i:02d}" for i in range(40)]


def world(days: int = 150, seed: int = 0, skill: float = 0.0, start: str = "2026-11-02") -> TrialData:
    """Forty stocks with a value that changes each month; ``skill`` is what one unit of it earns a day."""
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(start, periods=days)
    month = sessions.to_period("M")
    value = pd.DataFrame(rng.normal(size=(month.nunique(), len(STOCKS))), index=month.unique(), columns=STOCKS)
    known = value.shift(1).bfill().reindex(month).to_numpy()                             # the return of a month follows the value of the month before
    ret = pd.DataFrame(0.0004 + skill * known + 0.01 * rng.normal(size=known.shape), index=sessions, columns=STOCKS)
    ret.iloc[0] = np.nan                                                                 # as in every panel: the first day has no return
    cap = pd.DataFrame(np.tile(np.geomspace(1e9, 1e11, len(STOCKS)), (days, 1)), index=sessions, columns=STOCKS)
    return TrialData(ret, cap, lambda day: STOCKS, {"value": pd.DataFrame(value.reindex(month).to_numpy(), index=sessions, columns=STOCKS)})


def until(data: TrialData, end: int) -> TrialData:
    return TrialData(data.ret.iloc[:end], data.cap.iloc[:end], data.members, {k: v.iloc[:end] for k, v in data.fields.items()})


SIGNAL = TrialSignal("value", "A value", "stocks with a high value", lambda data, day: data.fields["value"].loc[day],
                     past_sharpe=1.0, past_ranking=0.1, past_buyer=0.03, past_years="2015 to 2026", first="2026-12")


def test_the_best_fifth_shares_a_tie_at_its_border():
    plain = best_fifth(pd.Series(np.arange(10.0), index=list("abcdefghij")))
    assert plain.to_dict() == {"i": 0.5, "j": 0.5}
    tied = best_fifth(pd.Series([3.0, 2.0, 2.0, 2.0, 1.0, 0, 0, 0, 0, np.nan], index=list("abcdefghij")))      # 1.8 of nine
    assert tied.sum() == pytest.approx(1.0) and tied["a"] == pytest.approx(1 / 1.8)
    assert tied[["b", "c", "d"]].tolist() == pytest.approx([0.8 / 3 / 1.8] * 3)


@pytest.mark.parametrize("day, quarter", [
    ("2026-12-31", "2026-09-30"), ("2027-01-29", "2026-09-30"), ("2027-02-26", "2026-09-30"), ("2027-03-31", "2026-12-31"),
    ("2026-11-30", "2026-06-30"), ("2026-05-29", "2025-12-31"), ("2026-06-30", "2026-03-31"),
])
def test_a_quarter_of_holdings_enters_three_months_after_its_end(day, quarter):
    assert holdings_quarter(pd.Timestamp(day)) == pd.Timestamp(quarter)


def test_research_spending_needs_a_report_and_a_market_value():
    day = pd.Timestamp("2026-12-31")
    row = lambda *v: pd.DataFrame([v], index=[day], columns=list("abcd"))  # noqa: E731
    data = TrialData(row(0, 0, 0, 0), row(100.0, 200.0, np.nan, 50.0), lambda d: "abcd", {"rd_expense": row(10.0, 0.0, 5.0, 10.0)})
    assert rd_to_market_score(data, day).to_dict() == {"a": 0.1, "d": 0.2}
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        rd_to_market_score(TrialData(data.ret, data.cap, data.members), day)


def test_the_record_is_what_the_rule_says():
    """Against a calculation of its own: lists of three month ends, prices followed by hand, costs at each purchase and sale."""
    data = world(305, start="2026-02-02")
    trial = SignalTrial([SIGNAL])
    assert trial.advance(data, "2027-04-02") == {}
    days = trial.days("value")
    r, value = data.ret, data.fields["value"]
    month = pd.Series(r.index.to_period("M"), index=r.index)
    opening = [d for d in r.index[1:] if month[d] != month.shift()[d] and month[d] >= pd.Period("2027-01")]
    assert days.index[0] == opening[0] == pd.Timestamp("2027-01-01") and days.index[-1] == r.index[-1] and len(opening) == 4
    cost = pd.Series(np.where(data.cap.iloc[0] >= 1e10, 0.0015, np.where(data.cap.iloc[0] >= 2e9, 0.0020, 0.0040)), index=STOCKS)
    money = np.zeros((3, 40))
    expected, everyone, ranking, signed = [], [], [], np.zeros((3, 40))
    fifth = lambda s: (s.rank() > 32).to_numpy() / 8.0  # noqa: E731
    for d in r.index[r.index >= opening[0]]:
        grown = money * (1.0 + r.loc[d].to_numpy())
        with np.errstate(invalid="ignore"):
            gain = np.where(money.sum(1) > 0, grown.sum(1) / money.sum(1) - 1.0, 0.0)
            money = np.nan_to_num(grown / grown.sum(1, keepdims=True))
        fee = np.zeros(3)
        ranking.append(float(signed.mean(0) @ r.loc[d].to_numpy()))
        if d in opening:
            before = value.loc[:d].iloc[-2]                                          # the last session of the month before
            k = opening.index(d)
            for third in range(3) if k == 0 else [k % 3]:
                new = fifth(before)
                fee[third] = np.abs(new - money[third]) @ cost.to_numpy()
                money[third] = new
                year = r.iloc[1:].loc[:d].iloc[:-1].iloc[-252:]                               # no bet on the market: the rest of a regression on the betas
                beta = np.round(np.polyfit(year.mean(axis=1), year, 1)[0], 3)
                z = before.rank() - np.polyval(np.polyfit(beta, before.rank(), 1), beta)
                signed[third] = z / z.clip(lower=0).sum()
        expected.append(gain.mean() - fee.mean())
        everyone.append(np.nan)
    np.testing.assert_allclose(days["best"], expected, atol=2e-8)
    np.testing.assert_allclose(days["ranking"], ranking, atol=1e-6)                      # the record keeps the ranks with five digits
    # all candidates: equal weights that drift for three months, so close to the plain average of the day
    assert np.abs(days["all"].iloc[1:] - r.mean(axis=1).reindex(days.index[1:])).max() < 1.5e-3
    assert days["all"].iloc[1] == pytest.approx(r.loc[days.index[1]].mean(), abs=1e-8)


def test_running_every_day_or_once_gives_the_same_record(tmp_path):
    data = world(100, seed=1)
    once = SignalTrial([SIGNAL])
    once.advance(data, "2027-03-22")
    path = tmp_path / "trial.json"
    for end in [30, 44, 45, 46, 47, 50, 51, 64, 70, 71, 90, 100]:
        daily = SignalTrial.load(path, [SIGNAL])
        assert daily.advance(until(data, end), "2027-03-22") == {}
        path.write_text(json.dumps(daily.to_dict()))
    assert [v["ranks"] for v in daily.state["value"]["lists"].values()] == [v["ranks"] for v in once.state["value"]["lists"].values()]
    pd.testing.assert_frame_equal(daily.days("value"), once.days("value"), atol=1e-7)
    assert len(daily.days("value", settled=True)) == len(daily.days("value")) - 5


def test_what_is_settled_and_every_list_stay_when_the_data_change_later():
    data = world(100, seed=2)
    trial = SignalTrial([SIGNAL])
    trial.advance(until(data, 80), "2027-02-20")
    lists, settled = json.dumps(trial.state["value"]["lists"]), trial.days("value", settled=True)
    changed = world(100, seed=3)
    changed.ret.iloc[75:] = data.ret.iloc[75:]
    trial.advance(changed, "2027-03-22")
    assert json.dumps({m: trial.state["value"]["lists"][m] for m in json.loads(lists)}) == lists
    pd.testing.assert_frame_equal(trial.days("value").loc[settled.index], settled)
    # a wrong price of the last sessions is still corrected
    wrong = until(data, 80)
    wrong.ret = wrong.ret.copy()
    wrong.ret.iloc[-2, :] = 0.5
    repaired, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    repaired.advance(wrong)
    assert repaired.days("value")["all"].iloc[-2] == pytest.approx(0.5)
    repaired.advance(data)
    right.advance(data)
    pd.testing.assert_frame_equal(repaired.days("value"), right.days("value"))


def test_before_the_first_list_there_is_only_a_preview():
    trial = SignalTrial([SIGNAL])
    data = world(30)                                                                       # to 11 December 2026
    trial.advance(data, "2026-12-13")
    assert trial.days("value").empty and trial.state["value"]["lists"] == {}
    shown = trial.latest("value")
    assert shown["month"] == "2026-11" and shown["counts"] is False
    report = trial.report(["S01"])
    assert "a preview that does not count" in report["lists"][0] and report["table"].loc["Followed since", "A value"] == "the list of the end of December 2026"
    assert report["table"].loc["In other years or markets", "A value"] == "not tested"
    trial.advance(world(46), "2027-01-04")
    assert trial.latest("value")["month"] == "2026-12" and trial.state["value"]["preview"] is None


def test_a_share_that_leaves_the_market_goes_to_the_others_and_a_closed_day_counts_as_zero():
    data = world(80, seed=4)
    trial = SignalTrial([SIGNAL])
    trial.advance(until(data, 50), "2027-01-08")
    first = max(trial.state["value"]["best"][0], key=trial.state["value"]["best"][0].get)
    ret = data.ret.copy()
    ret.iloc[60:, ret.columns.get_loc(first)] = np.nan                                     # gone from the 61st session on
    other = next(t for t in trial.state["value"]["best"][0] if t != first)
    ret.iloc[55, ret.columns.get_loc(other)] = np.nan                                      # one day without a price; the next return covers it
    gone = TrialData(ret, data.cap, data.members, data.fields)
    zero = TrialData(ret.assign(**{other: ret[other].where(ret.index != ret.index[55], 0.0)}), data.cap, data.members, data.fields)
    a, b = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    a.advance(gone)
    b.advance(zero)
    pd.testing.assert_frame_equal(a.days("value"), b.days("value"))
    assert first not in a.state["value"]["best"][0] and sum(a.state["value"]["best"][0].values()) == pytest.approx(1.0)
    held = [t for t in trial.state["value"]["best"][0] if t != first]
    assert min(ret[held].iloc[60]) <= a.days("value")["best"].loc[ret.index[60]] <= max(ret[held].iloc[60])
    for part in a.state["value"]["ranking"]:                                               # still one unit long and one short
        assert sum(max(w, 0.0) for w in part.values()) == pytest.approx(1.0) == -sum(min(w, 0.0) for w in part.values())


def test_two_prices_on_a_holiday_make_no_session():
    data = world(90, seed=16)
    holiday = pd.Timestamp("2027-01-16")
    row = pd.DataFrame([[0.01, 0.02]], index=[holiday], columns=["S01", "S02"]).reindex(columns=STOCKS)
    data.ret.iloc[70:, 9] = np.nan                                                         # and a company that leaves afterwards does so on its day
    odd = TrialData(pd.concat([data.ret, row]).sort_index(), data.cap.reindex(data.cap.index.union([holiday])).ffill(), data.members, data.fields)
    a, b = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    assert a.advance(odd) == {} == b.advance(data)
    assert "S09" not in a.state["value"]["all"][0]
    pd.testing.assert_frame_equal(a.days("value"), b.days("value"))


def test_a_share_that_one_download_lacks_is_waited_for():
    data = world(100, seed=12)
    lost = data.ret.drop(columns="S07")
    ends = [50, 58, 66, 100]
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    for end in ends:                                                                       # the second run lacks the share altogether
        part = until(data, end)
        assert trial.advance(TrialData(lost.iloc[:end], part.cap, part.members, part.fields) if end == 58 else part) == {}
        if end == 58:
            # settled as far as the first run saw its returns, no further
            assert trial.days("value", settled=True).index[-1] == data.ret.index[49] and "Without a price in today's download: S07." in trial.report()["lists"][0]
            assert trial.days("value").index[-1] == data.ret.index[57]                     # shown to today
    right.advance(data)
    a, b = trial.days("value"), right.days("value")
    pd.testing.assert_frame_equal(a.drop(columns="x"), b.drop(columns="x"), atol=1e-7)
    assert (a["x"] / b["x"] - 1.0).abs().max() < 0.06                                      # the volatility before lacks one share of 40 on five days
    assert trial.state["value"]["absent"] == {} and "Without a price" not in trial.report()["lists"][0]


def test_the_last_losses_of_a_company_do_not_disappear_with_it():
    """A crash that an earlier run saw counts, also when the source has since dropped the company with its whole past."""
    data = world(100, seed=13)
    crash = data.ret.copy()
    crash.iloc[47, 5], crash.iloc[48, 5] = -0.6, -0.7
    crash.iloc[49:, 5] = np.nan
    seen = TrialData(crash, data.cap, data.members, data.fields)
    dropped = TrialData(crash.drop(columns="S05"), data.cap, data.members, data.fields)
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    trial.advance(until(seen, 49))
    for end in (52, 60, 70):
        assert trial.advance(until(dropped, end)) == {}
    right.advance(until(seen, 70))
    money = ["ranking", "best", "all"]                                                      # the volatility before needs the past the source has dropped
    pd.testing.assert_frame_equal(trial.days("value")[money], right.days("value")[money], atol=1e-6)
    assert trial.days("value")["all"].iloc[3] < -0.01 and "S05" not in trial.state["value"]["all"][0]


@pytest.mark.parametrize("case", ["the last day is taken back", "a halt before the crash"])
def test_a_crash_that_one_run_saw_counts(case):
    data = world(100, seed=17)
    crash = data.ret.copy()
    crash.iloc[51, 5], crash.iloc[52, 5] = -0.6, -0.8
    crash.iloc[53:, 5] = np.nan
    if case == "a halt before the crash":
        crash.iloc[47:50, 5] = np.nan
    full = TrialData(crash, data.cap, data.members, data.fields)
    later = crash.copy()
    later.iloc[52 if case == "the last day is taken back" else 46:, 5] = np.nan
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    for end in range(46, 75):
        trial.advance(until(full if end <= 53 else TrialData(later, data.cap, data.members, data.fields), end))
        right.advance(until(full, end))
    money = ["ranking", "best", "all"]
    pd.testing.assert_frame_equal(trial.days("value")[money], right.days("value")[money], atol=1e-6)
    assert trial.days("value")["all"].min() < -0.01 and "S05" not in trial.state["value"]["all"][0]


@pytest.mark.parametrize("lost", ["two shares", "the last session"])
def test_a_second_look_does_not_drop_a_share_that_crashed_since(lost):
    data = world(80, seed=13)
    crash = data.ret.copy()
    crash.iloc[46, 5], crash.iloc[47, 5] = -0.6, -0.7
    crash.iloc[48:, 5] = np.nan
    full = TrialData(crash, data.cap, data.members, data.fields)
    flawed = crash.assign(S20=np.nan, S21=np.nan) if lost == "two shares" else crash.drop(index=pd.Timestamp("2026-12-31"))
    dropped = TrialData(crash.drop(columns="S05"), data.cap, data.members, data.fields)
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    trial.advance(until(TrialData(flawed, data.cap, data.members, data.fields), 48 if lost == "two shares" else 47))
    for end in range(49, 81):
        trial.advance(until(dropped, end))
    right.advance(full)
    assert "S05" in trial.state["value"]["lists"]["2026-12"]["ranks"]
    a, b = trial.days("value")["all"], right.days("value")["all"]
    assert abs(a.sum() - b.sum()) < 1e-3 and a.min() == pytest.approx(b.min(), abs=1e-4) and b.min() < -0.011


def test_a_list_made_from_fewer_values_is_made_again():
    data = world(60, seed=19)
    few = data.fields["value"].copy()
    few.iloc[:, :5] = np.nan
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    trial.advance(until(TrialData(data.ret, data.cap, data.members, {"value": few}), 46))
    assert len(trial.latest("value")["ranks"]) == 35
    for part in (until(data, 47), until(TrialData(data.ret, data.cap, data.members, {"value": few}), 48)):
        trial.advance(part)                                                                # better, then worse again
        assert len(trial.latest("value")["ranks"]) == 40
    right.advance(data)
    trial.advance(data)
    pd.testing.assert_frame_equal(trial.days("value"), right.days("value"))


def test_a_share_whose_past_the_source_has_cut_off_keeps_the_return_a_run_saw():
    data = world(90, seed=20)
    data.ret.iloc[62, 5] = -0.5
    cut = data.ret.copy()
    cut.iloc[:64, 5] = np.nan
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    for end in range(50, 91):
        trial.advance(until(data if end <= 64 else TrialData(cut, data.cap, data.members, data.fields), end))
    right.advance(data)
    money = ["ranking", "best", "all"]
    pd.testing.assert_frame_equal(trial.days("value")[money], right.days("value")[money], atol=1e-6)


def test_a_session_and_a_share_that_one_download_lacks():
    data = world(80, seed=13)
    data.ret.iloc[47, 5], data.ret.iloc[48, 5] = -0.6, -0.7
    data.ret.iloc[49:, 5] = np.nan
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    trial.advance(until(data, 49))
    lost = data.ret.drop(columns="S05").drop(index=data.ret.index[47])
    lost.iloc[47] = (1.0 + data.ret.drop(columns="S05").iloc[47]) * (1.0 + data.ret.drop(columns="S05").iloc[48]) - 1.0
    for end in range(56, 79, 7):
        trial.advance(until(TrialData(lost, data.cap, data.members, data.fields), end))
    right.advance(until(data, 78))
    # the money at the end is the same: one row fewer, with the return of two days in one
    assert (1.0 + trial.days("value")["all"]).prod() == pytest.approx((1.0 + right.days("value")["all"].loc[:trial.days("value").index[-1]]).prod(), abs=2e-4)


def test_the_page_names_what_was_taken_out_and_left_out():
    data = world(150, seed=5)
    data.ret.iloc[70:, :6] = np.nan
    trial = SignalTrial([SIGNAL])
    for end in range(50, 131, 4):
        trial.advance(until(data, end))
    text = trial.report()["lists"][0]
    assert "Months without a list: February 2027 (6 of 40 candidates have no price on 2027-02-26); March 2027" in text
    assert f"because their prices ended: S00 ({data.ret.index[70].date()})" in text and [t for _, t in trial.state["value"]["left"]] == STOCKS[:6]


def test_a_list_waits_for_the_shares_its_download_lacked():
    data = world(100, seed=14)
    first, whole = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    lost = data.ret.assign(S00=np.nan)
    first.advance(TrialData(lost.iloc[:46], data.cap.iloc[:46], data.members, {k: v.iloc[:46] for k, v in data.fields.items()}))
    assert first.state["value"]["lists"]["2026-12"]["missing"] == ["S00"] and len(first.latest("value")["ranks"]) == 39
    first.advance(until(data, 48))                                                         # the list has not been used for a settled day
    whole.advance(until(data, 48))
    assert first.state["value"]["lists"] == {"2026-12": {**whole.state["value"]["lists"]["2026-12"], "made": first.state["value"]["lists"]["2026-12"]["made"]}}
    first.advance(data)
    kept = json.dumps(first.state["value"]["lists"])
    first.advance(TrialData(lost, data.cap, data.members, data.fields))
    assert json.dumps(first.state["value"]["lists"]) == kept


def test_a_failed_download_makes_the_record_wait():
    data = world(90, seed=5)
    holes = data.ret.copy()
    holes.iloc[70:, :10] = np.nan                                                          # the end of February is among these days
    trial, right = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    problems = trial.advance(TrialData(holes, data.cap, data.members, data.fields))
    assert "10 of 40 candidates have no price" in problems["value"] and "2027-02" not in trial.state["value"]["lists"]
    assert trial.days("value").index[-1] == data.ret.index[69]
    assert any("not moved on today" in t for t in trial.report()["problems"])
    assert trial.advance(data) == {} and right.advance(data) == {}
    pd.testing.assert_frame_equal(trial.days("value"), right.days("value"))


def test_nothing_waits_for_ever():
    """Shares that no download brings back: after 21 sessions the month goes without a list and the days go on."""
    data = world(150, seed=5)
    holes = data.ret.copy()
    holes.iloc[70:, :10] = np.nan
    kept = TrialData(holes, data.cap, data.members, data.fields)
    trial = SignalTrial([SIGNAL])
    assert "10 of 40 candidates" in trial.advance(until(kept, 90))["value"]
    assert "10 of 40 candidates" in trial.advance(until(kept, 100))["value"]
    assert "10 of 40 candidates have no price on 2027-03-31" in trial.advance(until(kept, 111))["value"]
    lists = trial.state["value"]["lists"]
    assert lists["2027-02"]["skipped"] == "10 of 40 candidates have no price on 2027-02-26" and trial.latest("value")["month"] == "2027-01"
    assert trial.days("value").index[-1] == pd.Timestamp("2027-03-31") and np.isfinite(trial.days("value")["best"]).all()
    assert not set(STOCKS[:10]) & {t for part in trial.state["value"]["all"] for t in part}
    # the prices are back: the months without a list stay as they are, and April has one again
    back = data.ret.copy()
    back.iloc[70:110, :10] = np.nan
    assert trial.advance(TrialData(back, data.cap, data.members, data.fields)) == {}
    assert "skipped" in lists["2027-02"] and len(trial.latest("value")["ranks"]) == 40 and trial.latest("value")["month"] == "2027-04"
    assert trial.days("value").index[-1] == data.ret.index[-1] and trial.state["value"]["waits"] == {}


@pytest.mark.parametrize("step", [1, 10, 20, 30])
def test_a_lasting_gap_does_not_leave_the_record_further_and_further_behind(step):
    data = world(300, seed=5)
    data.ret.iloc[60:, :6] = np.nan                                                        # 15% of the members never come back
    trial = SignalTrial([SIGNAL])
    for end in range(50, 301, step):
        trial.advance(until(data, end))
    assert (data.ret.index[:end] > trial.days("value", settled=True).index[-1]).sum() <= 21 + 5 + step
    assert len(trial.state["value"]["seen"]) <= 21 + 5 + step


def test_a_lost_session_is_waited_for_and_the_first_purchase_keeps_its_month():
    data = world(100, seed=15)
    trial = SignalTrial([SIGNAL])
    trial.advance(until(data, 60))
    last = pd.Timestamp(trial.state["value"]["last"])
    lost = TrialData(data.ret.drop(index=last), data.cap, data.members, data.fields)
    assert "is missing in today's prices" in trial.advance(until(lost, 62))["value"]
    assert trial.advance(data) == {}
    right = SignalTrial([SIGNAL])
    right.advance(data)
    pd.testing.assert_frame_equal(trial.days("value"), right.days("value"), atol=1e-7)
    # the last session of December is missing in the first run: the list is made again while no settled day has used it
    short = TrialData(data.ret.drop(index=pd.Timestamp("2026-12-31")), data.cap, data.members, data.fields)
    for end, day in ((47, "2026-12-31"), (50, "2026-12-30")):
        other = SignalTrial([SIGNAL])
        other.advance(until(short, end))
        assert other.state["value"]["lists"]["2026-12"]["on"] == "2026-12-30"
        other.advance(data)
        assert other.state["value"]["lists"]["2026-12"]["on"] == day and other.days("value").index[0] == pd.Timestamp("2027-01-01")


def test_a_missing_market_value_does_not_make_a_purchase_dearer():
    data = world(60, seed=18)
    lost = TrialData(data.ret, data.cap.copy(), data.members, data.fields)
    lost.cap.loc["2026-12-31"] = np.nan
    a, b = SignalTrial([SIGNAL]), SignalTrial([SIGNAL])
    a.advance(data)
    b.advance(lost)
    pd.testing.assert_frame_equal(a.days("value"), b.days("value"))


def test_a_source_that_does_not_answer_stops_only_its_own_signal():
    data, calls = world(100, seed=6), []

    def broken(d, day):
        calls.append(day)
        if len(calls) in (2, 3):
            raise OSError("no answer")
        return d.fields["value"].loc[day]

    trial = SignalTrial([replace(SIGNAL, key="other", score=broken), SIGNAL])
    assert trial.advance(data) == {"other": "OSError: no answer"}
    assert list(trial.state["other"]["lists"]) == ["2026-12"] and len(trial.state["value"]["lists"]) == 2 + 1 - (data.ret.index[-1] < pd.Timestamp("2027-03-01"))
    january = data.ret.index[data.ret.index.to_period("M") == pd.Period("2027-01")]
    assert trial.days("other").index[-1] == january[-1] and trial.days("value").index[-1] == data.ret.index[-1]
    trial.advance(data)                                                                    # fails once more
    assert trial.advance(data) == {}
    pd.testing.assert_frame_equal(trial.days("other"), trial.days("value"))
    assert trial.state["other"]["lists"]["2027-01"]["late"] is True


def test_too_few_candidates_make_no_list():
    data = world(60)
    data.members = lambda day: STOCKS[:20]
    assert "only 20 candidates have a value on 2026-12-31" in SignalTrial([SIGNAL]).advance(data)["value"]


def test_no_list_is_made_from_half_of_the_values():
    data = world(100, seed=11)
    values = data.fields["value"].copy()
    values.iloc[60:, :12] = np.nan
    trial = SignalTrial([SIGNAL])
    problems = trial.advance(TrialData(data.ret, data.cap, data.members, {"value": values}))
    assert problems["value"] == "only 28 candidates have a value on 2027-01-29, 40 had one in the list before"
    assert trial.advance(data) == {} and len(trial.latest("value")["ranks"]) == 40


def test_a_record_under_another_rule_is_refused(tmp_path):
    trial = SignalTrial([SIGNAL])
    trial.advance(world(60))
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(trial.to_dict()))
    for other in (replace(SIGNAL, rule="2"), replace(SIGNAL, first="2027-01")):
        with pytest.raises(ValueError, match="another rule"):
            SignalTrial.load(path, [other])
    half = tmp_path / "half.json"
    for text in (path.read_text()[:500], "[]", '{"version": 1, "signals": {"value": {"rule": "1"}}}'):
        half.write_text(text)
        with pytest.raises(ValueError, match="half.json cannot be read. Put back a copy"):
            SignalTrial.load(half, [SIGNAL])
    # a signal that is no longer followed keeps its record
    kept = SignalTrial.load(path, [replace(SIGNAL, key="new")])
    assert kept.to_dict()["signals"]["value"] == trial.to_dict()["signals"]["value"]


def test_the_verdicts():
    strong, noise = SignalTrial([SIGNAL]), SignalTrial([replace(SIGNAL, past_sharpe=6.0)])
    strong.advance(world(500, seed=7, skill=0.001))
    noise.advance(world(500, seed=8))
    s, n = strong.evidence("value"), noise.evidence("value")
    assert s["verdict"] == "works" and s["best_odds"] >= 20.0 and s["sharpe"] > 2.0
    assert n["verdict"] == "weaker" and n["best_odds"] < 20.0 and n["best_odds_weaker"] >= 20.0
    assert s["years_needed"] == pytest.approx(5.99, abs=0.01) and s["years_if_half"] == pytest.approx(4 * 5.99, abs=0.04)
    empty = SignalTrial([SIGNAL]).evidence("value")
    assert empty["verdict"] == "open" and empty["odds"] == 1.0 and empty["days"] == 0


def test_the_report_names_the_best_and_places_the_picks():
    trial = SignalTrial([SIGNAL])
    trial.advance(world(70, seed=9))
    ranks = list(trial.latest("value")["ranks"])
    out = trial.report([ranks[0], ranks[-1], ranks[20], "UNKNOWN"], {ranks[0]: "First Inc"}, top=3)
    assert f"no advice to buy: First Inc ({ranks[0]}), {ranks[1]}, {ranks[2]}." in out["lists"][0]
    assert f"{ranks[0]} in the highest fifth and {ranks[-1]} in the lowest fifth" in out["lists"][0]
    column = out["table"]["A value"]
    assert column["Verdict"] == "none yet" and "in the past +3.0% a year" in column["Best fifth less average, after costs"]
    assert column["Ranking, before costs"].endswith("% in all, in the past +10.0% a year") and column["Evidence that it works (20 needed)"].count("at its highest") == 1
    assert "none in the highest or the lowest fifth" in trial.report([ranks[20]])["lists"][0]
    trial.advance(world(72, seed=9))
    assert "filled in" not in trial.report()["lists"][0]
    trial = SignalTrial([SIGNAL])
    trial.advance(world(72, seed=9))
    out = trial.report()
    assert f"on 2027-01-29 (filled in on {trial.latest('value')['made']}), no advice" in out["lists"][0]


class Holdings:
    """Stands for the SEC's files: remembers what was asked for."""

    def __init__(self, newest="2026-11-30"):
        self.newest, self.asked = pd.Timestamp(newest), []

    def sets(self):
        return pd.DataFrame({"start": [self.newest - pd.Timedelta(days=90)], "end": [self.newest], "url": ["x"]})

    def reports(self, start, end, cusips):
        """Eight managers with 10 stocks each; the first four trade a lot, and they double their part of S00 in the last quarter."""
        self.asked.append((start, end, sorted(cusips)))
        filings, lines = [], []
        for k, q in enumerate(pd.date_range("2025-09-30", "2026-09-30", freq="QE")):
            for m in range(8):
                name = f"{m}-{k}"
                filings.append({"accession": name, "filed": q + pd.Timedelta(days=40), "cik": f"{m:010d}", "period": q, "form": "13F-HR",
                                "amendment": "", "manager": f"M{m}", "book_value": 1e9, "positions": 12})
                for j in range(40):
                    turn = 1.0 if m >= 4 else 0.3 + 1.4 * ((j + k) % 2)
                    held = 1e5 * turn if j else 1e5 * (2.0 if (k == 4 and m < 4) else 1.0)
                    lines.append({"accession": name, "cusip": f"C{j:08d}", "shares": held, "value": held * (20.0 + j)})
        return pd.DataFrame(filings), pd.DataFrame(lines)


class Fails:
    def __init__(self, close):
        self.close, self.asked = close, []

    def fails(self, start, end):
        self.asked.append((start, end))
        long = self.close.shift(1).iloc[1:].stack().reset_index()
        long.columns = ["date", "symbol", "price"]
        return long.assign(cusip="C" + long["symbol"].str[1:].astype(int).map("{:08d}".format))[["date", "cusip", "symbol", "price"]]


def fund_world() -> TrialData:
    sessions = pd.bdate_range("2025-05-01", "2026-12-31")
    rng = np.random.default_rng(3)
    path = np.round((20.0 + np.arange(40)) * np.exp(np.cumsum(rng.normal(0, 1e-3, (len(sessions), 40)), axis=0)), 2)
    close = pd.DataFrame(path, index=sessions, columns=STOCKS)
    return TrialData(close.pct_change(), close * 1e7, lambda day: STOCKS, {"close_unadj": close, "class_cap": close * 1e7})


def test_fund_holdings_are_read_for_five_quarters_and_for_the_candidates_only():
    data = fund_world()
    holdings, fails = Holdings(), Fails(data.fields["close_unadj"])
    score = FundHoldingsScore(holdings, fails)
    out = score(data, pd.Timestamp("2026-12-31"))
    assert out.idxmax() == "S00" and out.index.isin(STOCKS).all() and out.attrs == {}
    assert out["S00"] == pytest.approx(4 * 1e5 / 1e7, rel=0.02)                            # four managers hold 1% more each
    (start, end, cusips), = holdings.asked
    assert start == pd.Timestamp("2025-10-01") and end == pd.Timestamp("2026-11-16") and len(cusips) == 40
    # a stock that is not a candidate, and half of a company with two share classes
    more = TrialData(data.ret.assign(X=0.0), data.cap.assign(X=1e9), data.members, {"close_unadj": data.fields["close_unadj"].assign(X=33.0),
                                                                                  "class_cap": data.fields["class_cap"].assign(X=1e9, S00=lambda c: c["S00"] / 2)})
    again = score(more, pd.Timestamp("2026-12-31"))
    assert holdings.asked[1] == holdings.asked[0] and again["S00"] == pytest.approx(2 * out["S00"])
    pd.testing.assert_series_equal(again.drop("S00"), out.drop("S00"))


def test_a_quarter_the_sec_has_not_published_is_waited_for():
    data = fund_world()
    with pytest.raises(DataSourceError, match="not published the holdings of the quarter to 2026-09-30"):
        FundHoldingsScore(Holdings("2026-08-31"), Fails(data.fields["close_unadj"]))(data, pd.Timestamp("2026-12-31"))


def test_the_two_signals_of_the_daily_script():
    signals = default_signals()
    assert [s.key for s in signals] == ["rd_to_market", "abnormal_fund_ownership"] and {s.first for s in signals} == {"2026-12"}
    panel = pd.concat({d: pd.DataFrame({"ret": 0.0, "mkt_cap": 10.0, "rd_expense": 1.0, "other": 2.0}, index=["a", "b"]) for d in pd.bdate_range("2026-12-01", periods=3)})
    data = TrialData.from_panel(panel, lambda day: ["b", "c"])
    assert set(data.fields) == {"rd_expense", "class_cap"} and list(data.candidates(data.ret.index[-1])) == ["b"]
    assert data.fields["class_cap"].equals(data.cap)


def test_two_share_classes_of_one_company():
    """The panel gives each class the value of the whole company: right for its research, twice too much for the shares funds hold."""
    days = pd.bdate_range("2026-12-01", periods=2)
    rows = pd.MultiIndex.from_product([days, ["GOOG", "GOOGL", "MRK"]], names=["date", "ticker"])
    panel = pd.DataFrame({"ret": 0.0, "mkt_cap": [4000.0, 4000.0, 200.0, np.nan, 4100.0, 200.0], "rd_expense": [50.0, 50.0, 20.0] * 2}, index=rows)
    data = TrialData.from_panel(panel, lambda day: ["GOOG", "GOOGL", "MRK"])
    assert data.fields["class_cap"].loc[days[0]].to_dict() == {"GOOG": 2000.0, "GOOGL": 2000.0, "MRK": 200.0}
    assert data.fields["class_cap"].loc[days[1], "GOOGL"] == 4100.0
    assert rd_to_market_score(data, days[0]).to_dict() == {"GOOG": 0.0125, "GOOGL": 0.0125, "MRK": 0.1}
