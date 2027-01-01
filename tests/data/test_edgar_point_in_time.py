"""
SEC EDGAR source: fundamentals must be keyed on the filing date, and the filer
universe must keep companies that later disappeared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import (
    DEFAULT_CONCEPTS,
    DataSourceError,
    EdgarClient,
    FundamentalConcept,
    filer_universe,
    fundamentals_as_of,
    normalize_cik,
    point_in_time_fundamentals,
)
from factorlab.data.sources.edgar import _flatten_facts, _parse_master_index
from tests.data.free_data_fixtures import ACME_CIK, DEAD_CIK, edgar_routes, filing_rows, make_http, master_index

FIELDS = ["revenue", "operating_cash_flow", "total_assets", "book_equity", "shares_outstanding"]


@pytest.fixture
def client() -> EdgarClient:
    return EdgarClient(http=make_http(edgar_routes()))


@pytest.fixture
def events(client) -> pd.DataFrame:
    return point_in_time_fundamentals(client.company_facts(ACME_CIK), fields=FIELDS)


def _timeline(events: pd.DataFrame, field: str) -> pd.DataFrame:
    return events[events["field"] == field].set_index("filed")[["period_end", "value", "available"]]


def test_a_mistyped_year_in_a_filing_is_left_out():
    """Filings of real companies carry periods such as "0202-12-31", which no nanosecond timestamp can hold."""
    row = {"val": 5.0, "filed": "2021-02-01", "form": "10-K", "accn": "a", "fy": 2020, "fp": "FY"}
    rows = [{**row, "end": "2020-12-31"}, {**row, "end": "0202-12-31", "val": 7.0}, {**row, "end": "202-12-31", "val": 8.0}]
    facts = _flatten_facts({"facts": {"us-gaap": {"Assets": {"units": {"USD": rows}}}}})
    assert facts["end"].isna().tolist() == [False, True, True]
    known = point_in_time_fundamentals(facts.assign(cik=ACME_CIK), fields=["total_assets"])
    assert known["value"].tolist() == [5.0]


# ------------------------------------------------------------ identification


def test_a_user_agent_is_required_and_never_defaulted(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(DataSourceError, match="SEC_USER_AGENT"):
        EdgarClient(cache_dir=tmp_path)
    monkeypatch.setenv("SEC_USER_AGENT", "Research Desk desk@example.com")
    assert EdgarClient(cache_dir=tmp_path).http.user_agent == "Research Desk desk@example.com"
    assert EdgarClient(user_agent="Explicit ua@example.com", cache_dir=tmp_path).http.user_agent == "Explicit ua@example.com"
    with pytest.raises(ValueError):
        EdgarClient(user_agent="x y@example.com", cache_dir=tmp_path, requests_per_second=50)


def test_user_agent_is_sent_with_every_request(client):
    client.ticker_table()
    client.submissions(ACME_CIK)
    transport = client.http._transport
    assert transport.calls and all(h.get("User-Agent") == "factorlab-tests" for h in transport.headers)


def test_cik_normalisation_and_ticker_resolution(client):
    assert normalize_cik(320193) == normalize_cik("CIK0000320193") == normalize_cik("320193") == "0000320193"
    with pytest.raises(ValueError):
        normalize_cik("AAPL")
    resolved = client.resolve_ciks(["ACME", "two.b", DEAD_CIK, 111111, "DELISTED"])
    assert resolved["ACME"] == ACME_CIK and resolved["two.b"] == "0000333333"
    assert resolved[DEAD_CIK] == DEAD_CIK and resolved["111111"] == ACME_CIK
    assert pd.isna(resolved["DELISTED"])                               # not in the SEC's list of current tickers
    table = client.ticker_table()
    assert table.attrs["survivor_only"] is True                        # and the table says so itself
    assert client.cik_to_ticker()["0000333333"] == "TWO-A"


# -------------------------------------------------------------- fundamentals


def test_facts_are_flattened_with_filing_dates(client):
    facts = client.company_facts(ACME_CIK)
    assert {"key", "unit", "start", "end", "val", "accn", "form", "filed"} <= set(facts.columns)
    assert str(facts["filed"].dtype) == "datetime64[ns]" and str(facts["end"].dtype) == "datetime64[ns]"
    assets = facts[facts["key"] == "us-gaap:Assets"]
    assert assets["start"].isna().all() and set(assets["unit"]) == {"USD", "EUR"}
    only = client.company_facts(ACME_CIK, tags=["us-gaap:Assets"])
    assert set(only["key"]) == {"us-gaap:Assets"}


def test_trailing_twelve_month_revenue_is_built_only_from_what_was_filed(events):
    revenue = _timeline(events, "revenue")
    expected = {
        "2020-02-20": ("2019-12-31", 1000.0),                 # 10-K: the fiscal year itself
        "2020-05-05": ("2020-03-31", 1000.0 + 260 - 240),     # FY2019 + Q1'20 - Q1'19, across a tag change
        "2020-08-07": ("2020-06-30", 1000.0 + 530 - 490),     # FY2019 + H1'20 - H1'19
        "2020-11-03": ("2020-09-30", 1000.0 + 810 - 745),
        "2021-02-18": ("2020-12-31", 1100.0),
        "2021-05-04": ("2021-03-31", 1100.0 + 300 - 260),
    }
    assert [d.strftime("%Y-%m-%d") for d in revenue.index] == list(expected)
    for filed, (period_end, value) in expected.items():
        row = revenue.loc[pd.Timestamp(filed)]
        assert row["period_end"] == pd.Timestamp(period_end) and row["value"] == pytest.approx(value)


def test_cash_flow_ttm_works_from_year_to_date_figures_alone(events):
    cash = _timeline(events, "operating_cash_flow")
    assert cash.loc[pd.Timestamp("2020-05-05"), "value"] == pytest.approx(400 + 90 - 80)
    assert cash.loc[pd.Timestamp("2020-08-07"), "value"] == pytest.approx(400 + 200 - 170)


def test_restatement_appears_on_its_own_filing_date_not_before(events):
    assets = _timeline(events, "total_assets")
    assert assets.loc[pd.Timestamp("2020-02-20"), "value"] == 5000.0   # as first reported
    assert assets.loc[pd.Timestamp("2020-03-16"), "value"] == 4950.0   # the 10-K/A, a month later
    assert assets.loc[pd.Timestamp("2020-03-16"), "period_end"] == pd.Timestamp("2019-12-31")
    table = fundamentals_as_of(events, pd.bdate_range("2020-02-17", "2020-03-20"))
    assert table.loc["2020-03-16", "total_assets"] == 5000.0           # still the original on the amendment day
    assert table.loc["2020-03-17", "total_assets"] == 4950.0           # usable from the next business day


def test_values_become_usable_one_business_day_after_filing(events):
    table = fundamentals_as_of(events, pd.bdate_range("2020-02-10", "2020-08-14"))
    assert table.loc[:"2020-02-20"].isna().all().all()                 # nothing before the first filing: no backfill
    assert table.loc["2020-02-21", "revenue"] == 1000.0
    assert table.loc["2020-05-05", "revenue"] == 1000.0                # the 10-Q is filed that day ...
    assert table.loc["2020-05-06", "revenue"] == 1020.0                # ... and is in the panel the day after
    assert table.loc["2020-08-07", "revenue"] == 1020.0                # filed on a Friday ...
    assert table.loc["2020-08-10", "revenue"] == 1040.0                # ... usable on Monday
    same_day = point_in_time_fundamentals(_facts(), fields=["revenue"], availability_lag=0)
    assert (same_day["available"] == same_day["filed"]).all()
    with pytest.raises(ValueError, match="look into the future"):
        point_in_time_fundamentals(_facts(), availability_lag=-1)


def _facts() -> pd.DataFrame:
    return EdgarClient(http=make_http(edgar_routes())).company_facts(ACME_CIK)


def test_stale_values_expire_instead_of_living_forever(events):
    days = pd.bdate_range("2021-05-01", "2023-01-31")
    capped = fundamentals_as_of(events, days, max_staleness_days=456)
    assert capped.loc["2021-06-01", "revenue"] == 1140.0
    assert capped.loc["2022-08-01", "revenue"] == 1140.0               # 15 months of grace ...
    assert pd.isna(capped.loc["2022-08-05", "revenue"])                # ... then the dead company goes blank
    forever = fundamentals_as_of(events, days, max_staleness_days=None)
    assert forever.loc["2023-01-31", "revenue"] == 1140.0


def test_period_end_is_available_for_split_alignment(events):
    table = fundamentals_as_of(events, pd.bdate_range("2020-02-21", "2020-08-14"), period_end_for=["shares_outstanding"])
    assert table.loc["2020-03-02", "shares_outstanding"] == 1_000_000
    assert table.loc["2020-03-02", "shares_outstanding_period_end"] == pd.Timestamp("2020-02-14")
    assert table.loc["2020-08-10", "shares_outstanding"] == 4_040_000
    assert table.loc["2020-08-10", "shares_outstanding_period_end"] == pd.Timestamp("2020-07-31")


def test_public_float_gives_a_size_measure_without_prices(client):
    events = point_in_time_fundamentals(client.company_facts(ACME_CIK), fields=["public_float"])
    table = fundamentals_as_of(events, pd.bdate_range("2020-02-18", "2021-02-24"))
    assert pd.isna(table.loc["2020-02-20", "public_float"])            # measured in June 2019, public in February 2020
    assert table.loc["2020-02-21", "public_float"] == 3.0e9
    assert table.loc["2021-02-18", "public_float"] == 3.0e9 and table.loc["2021-02-19", "public_float"] == 3.6e9


def test_annual_and_custom_concepts(client):
    facts = client.company_facts(ACME_CIK)
    custom = {"revenue_fy": FundamentalConcept("revenue_fy", DEFAULT_CONCEPTS["revenue"].tags, "duration", agg="annual")}
    events = point_in_time_fundamentals(facts, fields=["revenue_fy"], concepts=custom)
    by_filing = events.set_index("filed")["value"]
    assert by_filing.loc["2020-02-20"] == 1000.0
    assert by_filing.loc["2021-02-18"] == 1100.0
    assert len(by_filing) == 2                                         # 10-Qs do not move the annual figure
    with pytest.raises(ValueError, match="Unknown fundamental field"):
        point_in_time_fundamentals(facts, fields=["not_a_field"])
    with pytest.raises(ValueError):
        FundamentalConcept("bad", ("Assets",), "instant")              # the taxonomy prefix is mandatory


def test_fundamentals_panel_is_date_ticker_and_reports_what_it_could_not_find(client):
    days = pd.bdate_range("2020-02-10", "2020-06-30")
    with pytest.warns(UserWarning, match="no CIK in the SEC's current ticker list"):
        panel = client.fundamentals(["ACME", "DELISTED", DEAD_CIK], days, fields=FIELDS)
    assert panel.index.names == ["date", "ticker"]
    assert set(panel.index.get_level_values(1)) == {"ACME"}
    assert list(panel.columns) == FIELDS
    assert panel.attrs["unresolved"] == ["DELISTED"] and panel.attrs["no_xbrl"] == [DEAD_CIK]
    assert panel.index.get_level_values(0).min() == pd.Timestamp("2020-02-21")
    assert panel.loc[(pd.Timestamp("2020-05-06"), "ACME"), "revenue"] == 1020.0
    assert panel.loc[(pd.Timestamp("2020-05-06"), "ACME"), "book_equity"] == 2050.0


def test_profiles_and_sic_codes_also_cover_dead_companies(client):
    profiles = client.company_profiles(["ACME", DEAD_CIK, "DELISTED"])
    assert profiles.loc["ACME", "sic"] == 7372 and profiles.loc["ACME", "tickers"] == "ACME"
    assert profiles.loc[DEAD_CIK, "sic"] == 1311 and profiles.loc[DEAD_CIK, "tickers"] == ""
    assert profiles.loc[DEAD_CIK, "last_filing"] == pd.Timestamp("2016-03-10")
    assert pd.isna(profiles.loc["DELISTED", "cik"])
    codes = client.sic_codes(["ACME", DEAD_CIK])
    assert codes.to_dict() == {"ACME": 7372.0, DEAD_CIK: 1311.0}
    assert codes.attrs["point_in_time"] is False


# ------------------------------------------------------------ filer universe


def test_master_index_parser_keeps_only_well_formed_rows():
    rows = [(111111, "ACME CORP", "10-K", "2015-02-20"), (5, "ODD | NAME", "10-Q", "2015-03-01"),
            (222222, "GONE OIL CO", "25-NSE", "2015-03-02")]
    table = _parse_master_index(master_index(rows))
    assert table["cik"].tolist() == ["0000111111", "0000222222"]       # the row with a stray pipe is dropped
    assert table["form"].tolist() == ["10-K", "25-NSE"]
    assert table["date"].tolist() == [pd.Timestamp("2015-02-20"), pd.Timestamp("2015-03-02")]
    with pytest.raises(DataSourceError):
        _parse_master_index("<html>not an index</html>")


def test_filing_history_filters_forms_and_caches_the_parsed_index(tmp_path):
    client = EdgarClient(http=make_http(edgar_routes(), cache_dir=tmp_path))
    history = client.filing_history("2014-01-01", "2016-12-31")
    assert set(history["form"]) == {"10-K", "10-Q", "10-K/A", "25-NSE", "15-12B", "15-12G"}   # no 8-K, no Form 4
    assert history["date"].is_monotonic_increasing and "0000999999" not in set(history["cik"])
    assert len(list((tmp_path / "edgar_full_index").glob("*.csv.gz"))) == 12
    requests = len(client.http._transport.calls)
    again = client.filing_history("2014-01-01", "2016-12-31")
    assert len(client.http._transport.calls) == requests                # second pass is served from disk
    pd.testing.assert_frame_equal(again, history)
    with pytest.raises(ValueError):
        client.quarterly_index(2015, 5)


def test_filer_universe_keeps_companies_until_they_stop_reporting(client):
    history = client.filing_history("2014-01-01", "2016-12-31")
    universe = filer_universe(history, max_gap_days=400, known_through="2016-12-31")
    acme, gone, quiet, private = "0000111111", "0000222222", "0000444444", "0000555555"

    assert not universe.is_survivor_only and set(universe.ids) == {acme, gone, quiet, private}
    assert universe.members("2014-12-01") == [acme, gone, quiet, private]
    # GONE OIL is a member right up to its deregistration notice: the bias-free answer.
    assert gone in universe.members("2015-10-12") and gone not in universe.members("2015-10-13")
    # PRIVATE CO deregisters in January 2015.
    assert private in universe.members("2015-01-19") and private not in universe.members("2015-01-20")
    # QUIET INC just stops: it lapses 400 days after its last report (the 10-K/A of 2015-03-30).
    assert quiet in universe.members("2016-05-02") and quiet not in universe.members("2016-05-03")
    assert universe.members("2016-12-30") == [acme]

    status = universe.metadata["status"].to_dict()
    assert status == {acme: "active", gone: "delisted", quiet: "stopped_filing", private: "deregistered"}
    assert universe.metadata.loc[gone, "name"] == "GONE OIL CO"
    assert set(universe.departed()) == {gone, quiet, private}


def test_filer_universe_membership_never_uses_later_filings(client):
    """Truncating the filing history at any date must not change membership before that date."""
    history = client.filing_history("2014-01-01", "2016-12-31")
    full = filer_universe(history, known_through="2016-12-31")
    for cutoff in ("2014-12-31", "2015-06-30", "2015-10-12", "2016-03-31"):
        partial = filer_universe(history[history["date"] <= cutoff], known_through=cutoff)
        days = pd.bdate_range("2014-04-01", cutoff)
        ids = full.ids
        pd.testing.assert_frame_equal(partial.membership(days, ids), full.membership(days, ids))


def test_client_filer_universe_refuses_dates_without_a_full_look_back(client):
    universe = client.filer_universe("2014-01-01", "2016-12-31", max_gap_days=400)
    assert universe.known_from == pd.Timestamp("2015-02-05")
    assert "0000222222" in universe.members("2015-06-01")
    with pytest.raises(ValueError, match="no membership records before"):
        universe.members("2014-06-01")
    labelled = universe.rename_ids(client.cik_to_ticker())
    assert "ACME" in labelled.ids and "0000222222" in labelled.ids      # dead companies keep their CIK


def test_filer_universe_input_validation():
    with pytest.raises(ValueError):
        filer_universe(pd.DataFrame({"cik": [1], "form": ["8-K"], "date": ["2020-01-01"]}))
    with pytest.raises(ValueError):
        filer_universe(pd.DataFrame({"cik": [1], "form": ["10-K"]}))
    assert len(filing_rows()) == 12


# ------------------------------------------------- randomised filing calendars


def _simulated_facts(seed: int, year_end_month: int, weeks_calendar: bool, discrete_quarters: bool, years: int = 5):
    """
    A filer with a random fiscal calendar, reporting the way real companies do.

    Returns the ``companyfacts``-style table and the true quarterly values, so
    the trailing-twelve-month figure can be checked against a plain sum.
    """
    rng = np.random.default_rng(seed)
    first_year_end = pd.Timestamp(year=2012, month=year_end_month, day=1) + pd.offsets.MonthEnd(0)
    ends = []
    for k in range(-4, years * 4):
        end = first_year_end + pd.DateOffset(months=3 * (k + 1)) + pd.offsets.MonthEnd(0)
        if weeks_calendar:                                    # 52/53-week year: quarters end on a Saturday
            end = end - pd.Timedelta(days=(end.weekday() - 5) % 7)
        ends.append(end.normalize())
    starts = [ends[0] - pd.Timedelta(days=90)] + [e + pd.Timedelta(days=1) for e in ends[:-1]]
    values = rng.integers(50, 500, size=len(ends)).astype(float)

    rows = []

    def report(start, end, value, form, filed, accn):
        rows.append(("us-gaap:Revenues", "USD", start, end, value, accn, 0, "", form, filed, None))

    for q in range(4, len(ends)):
        position = q % 4                                       # 0..3 within the fiscal year; 3 is the year end
        year_start_q = q - position
        accn = f"0000000000-00-{q:06d}"
        if position == 3:
            filed = ends[q] + pd.Timedelta(days=60)
            for back in (0, 4):                                # this year and last year's comparative
                if year_start_q - back >= 0:
                    lo, hi = year_start_q - back, q - back
                    report(starts[lo], ends[hi], values[lo:hi + 1].sum(), "10-K", filed, accn)
        else:
            filed = ends[q] + pd.Timedelta(days=40)
            for back in (0, 4):
                lo, hi = year_start_q - back, q - back
                report(starts[lo], ends[hi], values[lo:hi + 1].sum(), "10-Q", filed, accn)     # year to date
                if discrete_quarters and position > 0:
                    report(starts[hi], ends[hi], values[hi], "10-Q", filed, accn)              # the quarter alone
    facts = pd.DataFrame(rows, columns=["key", "unit", "start", "end", "val", "accn", "fy", "fp", "form", "filed", "frame"])
    truth = {ends[q]: values[q - 3:q + 1].sum() for q in range(4, len(ends))}
    return facts, truth


@pytest.mark.parametrize("year_end_month", [12, 9, 6, 1])
@pytest.mark.parametrize("weeks_calendar", [False, True])
@pytest.mark.parametrize("discrete_quarters", [True, False])
def test_ttm_equals_the_sum_of_the_last_four_quarters(year_end_month, weeks_calendar, discrete_quarters):
    facts, truth = _simulated_facts(year_end_month * 7 + weeks_calendar, year_end_month, weeks_calendar, discrete_quarters)
    events = point_in_time_fundamentals(facts, fields=["revenue"])
    # The very first filings lack a prior fiscal year to build on; from the first 10-K on every quarter resolves.
    first_annual = facts.loc[facts["form"] == "10-K", "filed"].min()
    resolved = events[events["filed"] >= first_annual]
    assert len(resolved) >= 16
    for period_end, value in zip(resolved["period_end"], resolved["value"]):
        assert value == pytest.approx(truth[period_end]), f"TTM wrong for the period ending {period_end.date()}"
    assert (events["available"] > events["filed"]).all() and (events["filed"] > events["period_end"]).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cutting_the_feed_at_any_date_never_changes_the_past(seed):
    """What the panel says for date t must be computable from filings made up to t, and nothing else."""
    facts, _ = _simulated_facts(seed, 12, bool(seed % 2), True)
    full = point_in_time_fundamentals(facts, fields=["revenue"])
    rng = np.random.default_rng(seed)
    for cut in rng.choice(facts["filed"].unique(), size=6, replace=False):
        partial = point_in_time_fundamentals(facts[facts["filed"] <= cut], fields=["revenue"])
        expected = full[full["filed"] <= cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(partial.reset_index(drop=True), expected, check_dtype=False)


# ----------------------------------------------------------- a run every day


def test_a_daily_run_downloads_and_reads_the_facts_only_after_a_new_filing(tmp_path, monkeypatch):
    import json
    import time

    from factorlab.data.sources import edgar as module

    routes = edgar_routes()
    facts_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{ACME_CIK}.json"
    list_url = f"https://data.sec.gov/submissions/CIK{ACME_CIK}.json"
    http = make_http(routes, cache_dir=tmp_path)
    asked = http._transport.calls
    dates = pd.bdate_range("2022-01-03", "2023-12-29")
    read = []
    original = module._flatten_facts
    monkeypatch.setattr(module, "_flatten_facts", lambda *a, **k: read.append(1) or original(*a, **k))

    def run():
        asked.clear()
        read.clear()
        return EdgarClient(http=http).fundamentals([ACME_CIK], dates, fields=FIELDS)

    now = time.time

    def days_later(days):
        monkeypatch.setattr(time, "time", lambda: now() + days * 86400.0)

    first = run()
    assert asked.count(facts_url) == 1 and len(read) == 1
    pd.testing.assert_frame_equal(run(), first)                         # the same day: nothing asked, nothing read again
    assert facts_url not in asked and not read

    # the next day: only the small filing list is downloaded, and it names nothing new
    days_later(2)
    pd.testing.assert_frame_equal(run(), first)
    assert facts_url not in asked and list_url in asked and not read

    # a new report: the facts are downloaded and read again
    submissions = json.loads(routes[list_url])
    recent = submissions["filings"]["recent"]
    n = len(recent["filingDate"])
    today = time.strftime("%Y-%m-%d", time.gmtime())
    for key, values in recent.items():
        if len(values) == n:
            recent[key] = [today if key == "filingDate" else values[0], *values]
    http._transport.routes[list_url] = json.dumps(submissions).encode()
    days_later(4)
    facts = json.loads(routes[facts_url])
    facts["facts"]["us-gaap"]["Assets"]["units"]["USD"].append(
        {"end": "2023-06-30", "val": 123.0, "accn": "9999", "fy": 2023, "fp": "Q2", "form": "10-Q", "filed": "2023-08-01"}
    )
    http._transport.routes[facts_url] = json.dumps(facts).encode()
    changed = run()
    assert facts_url in asked and read
    assert changed["total_assets"].dropna().iloc[-1] == 123.0 != first["total_assets"].dropna().iloc[-1]

    # other settings are another result, and a damaged file is worked out again
    lagged = EdgarClient(http=http).fundamentals([ACME_CIK], dates, fields=FIELDS, availability_lag=5)
    assert not lagged.equals(changed)
    for path in (tmp_path / "edgar_derived").iterdir():
        path.write_bytes(b"not a pickle")
    pd.testing.assert_frame_equal(run(), changed)


def test_a_stored_result_is_the_one_of_this_code(tmp_path, monkeypatch):
    from factorlab.data.sources import edgar as module

    client = EdgarClient(http=make_http(edgar_routes(), cache_dir=tmp_path))
    calls = []

    def count(facts):
        calls.append(len(facts))
        return facts.head(1)

    a = client.from_facts(ACME_CIK, count)
    pd.testing.assert_frame_equal(client.from_facts(ACME_CIK, count), a)
    assert len(calls) == 1
    client.from_facts(ACME_CIK, count, key="other")
    assert len(calls) == 2
    monkeypatch.setattr(module, "_SOURCE_DIGESTS", {module.__file__: "changed"})      # a new version of the module
    client.from_facts(ACME_CIK, count)
    assert len(calls) == 3
    # without a cache there is nothing to keep it in
    plain = EdgarClient(http=make_http(edgar_routes()))
    plain.from_facts(ACME_CIK, count), plain.from_facts(ACME_CIK, count)
    assert len(calls) == 5
