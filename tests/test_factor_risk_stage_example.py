"""
The factor risk model stage of the end-to-end example (``run_factor_risk_model_stage``) on the
simulated US and Eurozone markets.

A factor return is estimated from one day's cross-section of stocks, so a universe of twenty or
fifty stocks carries only so many factors. These tests pin down how the stage sizes the model to
the universe, which factors it leaves out and why, what it reports, and that thin data (Yahoo's
four years of statements, a company without accounts, no capitalizations, a short history) gives
a smaller model or a reason, never an error.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factorlab.data.sources import SyntheticYahoo
from factorlab.research import long_short_weights
from factorlab.risk import FactorRiskModel
from factorlab.risk.characteristics import STYLE_CHARACTERISTICS

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "examples" / "equities_etf_end_to_end_yfinance.py"
TODAY = "2026-12-11"
EVAL_START = "2024-01-02"
SEED = 3
SOURCES = ["Market", "Sectors", "Countries", "Styles", "Stock-specific"]


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("equities_etf_end_to_end_yfinance", EXAMPLE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["equities_etf_end_to_end_yfinance"] = module
    spec.loader.exec_module(module)
    return module


def _panel(example, market="us", equities=None, start="2022-06-01", today=TODAY, yahoo=None, **simulation):
    """Stage 1 on the simulated market, plus the two columns the later stages add: the daily return and a score."""
    simulation.setdefault("split_tickers", {})
    source = yahoo if yahoo is not None else example.offline_market(market, seed=SEED, today=today, **simulation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel, *_ = example.fetch_yfinance_equities_and_macro_factors(
            equities=equities, start=start, as_of=today, on_bias="ignore", market=market, yf_module=source
        )
    panel["ret"] = panel["close"].groupby(level=1).pct_change()
    momentum = panel["close"].groupby(level=1).pct_change(126)
    panel["composite_alpha"] = momentum.groupby(level=0).transform(lambda s: (s - s.mean()) / s.std())
    return panel


def _stage(example, panel, eval_start=EVAL_START, **options):
    options.setdefault("scorecard", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                         # the stage reports; it does not warn
        return example.run_factor_risk_model_stage(panel, eval_start, **options)


@pytest.fixture(scope="module")
def us_panel(example):
    return _panel(example)


@pytest.fixture(scope="module")
def us(example, us_panel):
    return _stage(example, us_panel, scorecard=True)


@pytest.fixture(scope="module")
def eurozone_panel(example):
    return _panel(example, "eurozone")


@pytest.fixture(scope="module")
def eurozone(example, eurozone_panel):
    # as the Eurozone run calls it: a stock whose exchange is closed keeps its place in the model for three bars
    return _stage(example, eurozone_panel, scorecard=True, holiday_bars=3)


@pytest.fixture(scope="module")
def recent_panel(example):
    """Two years of the US market: enough for the variants that are not about a long history."""
    return _panel(example, start="2025-01-02")


RECENT_EVAL = "2026-06-01"


# ---------------------------------------------------------------- how many factors a universe carries


def test_twenty_us_stocks_carry_the_market_and_five_styles(example, us, us_panel):
    info = us["structure"]
    assert info["n_names"] == 20 and info["max_free_factors"] == 6            # one free factor per three stocks
    assert info["groups"] == {} and info["left_out"]["sectors"] == "no sector has 5 stocks"
    assert len(info["styles"]) == 5 and info["n_free_factors"] == 6 and info["n_factors"] == 6
    assert info["min_assets"] == 15                                            # 2.5 stocks per parameter in a day's regression
    assert info["regression_weights"] == "square root of the capitalization"
    # the styles come in the order of priority, and only those the data cover and that last a month
    order = [name for name in example.RISK_STYLE_PRIORITY if name in info["styles"]]
    assert info["styles"] == order and info["styles"][:3] == ["beta", "momentum", "size"]
    assert all(info["style_stability"][name] >= 0.80 for name in info["styles"])

    model = us["model"]
    assert isinstance(model, FactorRiskModel) and list(model.factors_) == ["market", *info["styles"]]
    assert info["first_date"] == model.first_date() and info["as_of"] == pd.Timestamp(TODAY)
    assert info["split_date"] == us_panel.index.get_level_values(0)[us_panel.index.get_level_values(0) < EVAL_START].max()

    factors = us["factors"]
    assert list(factors.index) == list(model.factors_) and list(factors["group"]) == ["market"] + ["style"] * 5
    assert np.isfinite(factors["predicted_vol"]).all() and (factors["predicted_vol"] > 0.0).all()
    assert 0.08 < factors.loc["market", "predicted_vol"] < 0.60
    assert factors.loc["market", "predicted_vol"] > factors["predicted_vol"].drop("market").max()
    assert factors.loc["market", "share_abs_t_above_2"] > 0.25                 # the market return is significant on most days
    assert set(us["exposure_diagnostics"].index) == set(info["styles"])


def test_the_short_term_reversal_is_left_out_because_it_does_not_last_a_month(example, us, us_panel):
    info = us["structure"]
    assert "reversal" not in info["styles"]
    assert info["left_out"]["reversal"].startswith("unstable: its values a month apart correlate")
    assert abs(info["style_stability"]["reversal"]) < 0.30
    # five years of prices and of accounts are not there yet in a panel that starts in 2022
    for name in ("long_term_reversal", "growth", "earnings_variability"):
        assert info["left_out"][name] == f"known for 0% of the stocks on {info['split_date']:%Y-%m-%d}"
    # the accounts of this panel have no cash-flow statement, which the earnings quality is read from
    assert info["left_out"]["earnings_quality"] == "the panel lacks the columns it is built from"
    # everything else waits for room
    waiting = [name for name, reason in info["left_out"].items() if reason == "no room: 20 stocks carry 6 free factors"]
    assert len(waiting) == len(STYLE_CHARACTERISTICS) - 5 - 3 - 2
    assert "investment_quality" in waiting
    assert set(info["left_out"]) == {"sectors"} | (set(STYLE_CHARACTERISTICS) - set(info["styles"]))

    # the rule, on a table: a characteristic that never moves, one that moves slowly, one redrawn every day
    dates = pd.bdate_range("2025-01-01", periods=120)
    names = [f"S{i:02d}" for i in range(30)]
    rng = np.random.default_rng(SEED)
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    level = rng.normal(size=len(names))
    slow = np.zeros((len(dates), len(names)))
    slow[0] = level
    for t in range(1, len(dates)):
        slow[t] = 0.995 * slow[t - 1] + np.sqrt(1 - 0.995 ** 2) * rng.normal(size=len(names))
    table = pd.DataFrame({"fixed": np.tile(level, len(dates)), "slow": slow.ravel(),
                          "noise": rng.normal(size=len(index)), "unknown": np.nan}, index=index)
    lasting = example.style_stability(table)
    assert lasting["fixed"] == pytest.approx(1.0) and 0.80 < lasting["slow"] < 1.0 and abs(lasting["noise"]) < 0.15
    assert np.isnan(lasting["unknown"])
    early = example.style_stability(table, step=5, until=dates[30])
    assert early["fixed"] == pytest.approx(1.0) and early["slow"] > lasting["slow"]      # five days apart is closer than a month


def test_fifty_eurozone_stocks_carry_sectors_countries_and_styles(example, eurozone, eurozone_panel):
    info = eurozone["structure"]
    assert info["n_names"] == 50 and info["max_free_factors"] == 16
    sectors, countries = info["groups"]["industry"], info["groups"]["country"]
    # a sector or a country is a factor of its own with five stocks; the others are pooled
    latest = eurozone_panel.xs(pd.Timestamp(TODAY), level=0)
    for group, column, rest in ((sectors, "sector", "Other sectors"), (countries, "country", "Other countries")):
        counts = latest[column].value_counts()
        assert set(group["labels"]) == {str(k) for k, v in counts.items() if v >= 5} | {rest}
        assert group["pooled"] == sorted(str(k) for k, v in counts.items() if v < 5) and len(group["pooled"]) >= 2
        assert group["names"][rest] == int(counts[counts < 5].sum()) and sum(group["names"].values()) == 50
        assert all(group["names"][label] == counts[label] for label in group["labels"] if label != rest)
    assert {"France", "Germany"} <= set(countries["labels"])

    # the budget: the market, one less than the labels of each group, and the styles take what is left
    free = 1 + (len(sectors["labels"]) - 1) + (len(countries["labels"]) - 1) + len(info["styles"])
    assert info["n_free_factors"] == free <= 16 and len(info["styles"]) == 16 - (free - len(info["styles"]))
    assert info["n_factors"] == 1 + len(sectors["labels"]) + len(countries["labels"]) + len(info["styles"])
    assert info["min_assets"] == min(50, int(np.ceil(2.5 * free)))
    assert "reversal" not in info["styles"] and len(info["styles"]) >= 5

    model = eurozone["model"]
    assert list(model.factors_) == ["market", *sectors["labels"], *countries["labels"], *info["styles"]]
    assert set(model.factor_groups_) >= {"market", "industry", "country", "style"}
    assert len(set(model.factors_)) == len(model.factors_)                     # "Other sectors" and "Other countries" do not collide
    assert list(eurozone["factors"]["group"]) == (
        ["market"] + ["industry"] * len(sectors["labels"]) + ["country"] * len(countries["labels"]) + ["style"] * len(info["styles"])
    )


# ---------------------------------------------------------------- what the stage reports


@pytest.mark.parametrize("market", ["us", "eurozone"])
def test_predicted_risk_and_its_sources(example, us, us_panel, eurozone, eurozone_panel, market):
    risk, panel = (us, us_panel) if market == "us" else (eurozone, eurozone_panel)
    model, table, by_factor = risk["model"], risk["risk_decomposition"], risk["risk_by_factor"]
    assert list(table.index) == ["Equal-weighted universe", "Cap-weighted universe", "Long-short on composite_alpha"]
    shown = [name for name in SOURCES if name in table.columns]
    assert shown == (["Market", "Styles", "Stock-specific"] if market == "us" else SOURCES)
    assert np.allclose(table[shown].astype(float).sum(axis=1), 1.0, atol=1e-9)                # shares of variance
    assert list(by_factor.index) == [*model.factors_, "Stock-specific"] and list(by_factor.columns) == list(table.index)
    assert np.allclose(by_factor.sum(), 1.0, atol=1e-9)
    assert np.allclose(by_factor.loc["Stock-specific"], table["Stock-specific"].astype(float))
    assert table["predicted_vol"].astype(float).between(0.05, 0.80).all()

    # a diversified long-only portfolio is mostly market risk; the dollar-neutral one has none
    assert table.loc["Cap-weighted universe", "Market"] > 0.60 and table.loc["Equal-weighted universe", "Market"] > 0.60
    assert table.loc["Long-short on composite_alpha", "Market"] == pytest.approx(0.0, abs=1e-9)
    assert table.loc["Long-short on composite_alpha", "Stock-specific"] > table.loc["Cap-weighted universe", "Stock-specific"]
    assert table.loc["Cap-weighted universe", "largest_factor"] == "market"
    assert table.loc["Long-short on composite_alpha", "largest_factor"] != "market"

    # the long-short row is the two groups of the daily report, equally weighted, decomposed by the model
    today = pd.Timestamp(TODAY)
    weights = long_short_weights(panel["composite_alpha"].xs(today, level=0), 0.2)
    size = max(1, round(0.2 * len(panel.xs(today, level=0))))
    assert (weights > 0).sum() == size and (weights < 0).sum() == size
    assert weights[weights > 0].sum() == pytest.approx(1.0) and weights[weights < 0].sum() == pytest.approx(-1.0)
    direct = model.decompose(weights, today)
    row = table.loc["Long-short on composite_alpha"]
    assert row["predicted_vol"] == pytest.approx(direct["total_vol"]) and row["n_names"] == 2 * size
    assert row["Stock-specific"] == pytest.approx(direct["specific_share"])
    stored = risk["signal_weights"]
    assert stored.index.max() == today and np.allclose(stored.loc[today].reindex(weights.index), weights)
    assert np.allclose(stored.abs().sum(axis=1), 2.0)                          # every day: one unit long, one unit short

    lines = example.describe_factor_risk_model(risk)
    text = "\n".join(lines)
    assert lines[0].strip().startswith(f"Structural Factor Risk Model: {len(model.factors_)} factors for {risk['structure']['n_names']} stocks")
    assert ("market, 5 styles" in lines[0]) if market == "us" else ("market, 4 sectors" in lines[0] or " sectors, " in lines[0])
    assert "Left out" in text and "Predicted risk on 2026-12-11 and where it comes from" in text
    assert "-0.000" not in text and "One-day risk forecasts after" in text


@pytest.mark.parametrize("market", ["us", "eurozone"])
def test_the_model_joins_the_covariance_comparison_and_is_scored(example, us, us_panel, eurozone, eurozone_panel, market):
    risk, panel = (us, us_panel) if market == "us" else (eurozone, eurozone_panel)
    model, info = risk["model"], risk["structure"]
    wide, train, test = example._train_test_returns(panel, EVAL_START)
    row = risk["covariance_row"]
    assert row["Estimator"] == "FactorRiskModel" and row["MinEig"] > 0.0 and np.isfinite(row["CondNumber"])
    cov = model.covariance(info["split_date"], list(train.columns))
    assert row == example._covariance_comparison_row("FactorRiskModel", cov, test)
    # the same test as the other estimators of Stage 7: the minimum-variance portfolio held after the split
    sample = example._covariance_comparison_row("SampleCov", train.cov(), test)
    assert 0.5 * sample["OOS_GMV_AnnVol"] < row["OOS_GMV_AnnVol"] < 1.5 * sample["OOS_GMV_AnnVol"]

    card = risk["scorecard"]
    models = list(card.index.get_level_values(0).unique())
    assert models == ["FactorRiskModel", "LedoitWolf(252d)", "SampleCov(252d)"]
    tests = set(card.index.get_level_values(1))
    assert {"equal_weight", "cap_weight", "signal_long_short", "random_long_short", "min_variance"} <= tests
    bias = card["bias"].unstack(0)
    assert card["n_obs"].max() > 600                                           # every day after the split is scored
    # calibrated within a quarter on every test portfolio, the signal's own long-short portfolio included
    assert bias["FactorRiskModel"].between(0.75, 1.25).all()
    # the sample covariance under-predicts the risk of the minimum-variance portfolio it is asked to build
    assert bias.loc["min_variance", "SampleCov(252d)"] > bias.loc["min_variance", "FactorRiskModel"]
    assert set(card.attrs["precision"]["min_variance_realized_vol"].index) == set(models)


def test_without_a_score_or_a_scorecard(example, recent_panel):
    plain = _stage(example, recent_panel.drop(columns=["composite_alpha"]), RECENT_EVAL)
    assert plain["scorecard"] is None and plain["signal_weights"].empty
    assert list(plain["risk_decomposition"].index) == ["Equal-weighted universe", "Cap-weighted universe"]
    other = _stage(example, recent_panel.rename(columns={"composite_alpha": "my_score"}), RECENT_EVAL, score="my_score", quantile=0.3)
    assert list(other["risk_decomposition"].index)[-1] == "Long-short on my_score"
    assert other["risk_decomposition"].loc["Long-short on my_score", "n_names"] == 12          # six long, six short
    assert "One-day risk forecasts" not in "\n".join(example.describe_factor_risk_model(other))


# ---------------------------------------------------------------- the budget can be changed


def test_the_budget_and_the_styles_can_be_set_by_hand(example, recent_panel):
    default = _stage(example, recent_panel, RECENT_EVAL)["structure"]
    assert default["max_free_factors"] == 6 and default["groups"] == {}

    # sectors of three stocks and 2.5 stocks per factor: the sectors come first, the styles take the rest
    wider = _stage(example, recent_panel, RECENT_EVAL, min_group_names=3, names_per_factor=2.5)["structure"]
    sectors = wider["groups"]["industry"]
    assert wider["max_free_factors"] == 8 and "Other sectors" in sectors["labels"] and len(sectors["labels"]) >= 3
    assert all(count >= 3 for label, count in sectors["names"].items() if label != "Other sectors")
    assert len(wider["styles"]) == 8 - len(sectors["labels"]) and wider["styles"] == default["styles"][: len(wider["styles"])]
    assert "sectors" not in wider["left_out"]

    # more stocks per factor: fewer factors
    tight = _stage(example, recent_panel, RECENT_EVAL, names_per_factor=5)["structure"]
    assert tight["max_free_factors"] == 4 and tight["styles"] == default["styles"][:3]

    # a stricter stability rule drops momentum-like styles; a looser one lets the reversal in
    assert "reversal" in _stage(example, recent_panel, RECENT_EVAL, min_stability=-1.0)["structure"]["styles"]

    # styles named by hand are used as given, also beyond the budget
    mine = ["size", "book_to_price", "earnings_yield", "profitability", "dividend_yield", "liquidity", "beta"]
    chosen = _stage(example, recent_panel, RECENT_EVAL, styles=mine)
    assert chosen["structure"]["styles"] == mine and list(chosen["model"].factors_) == ["market", *mine]
    assert chosen["structure"]["n_free_factors"] == 8 > chosen["structure"]["max_free_factors"]
    assert chosen["structure"]["left_out"]["momentum"] == "not among the styles asked for"

    with pytest.raises(ValueError, match=r"cannot give the style\(s\) \['quality'\]"):
        _stage(example, recent_panel, RECENT_EVAL, styles=["size", "quality"])
    with pytest.raises(ValueError, match="names_per_factor must be at least 2"):
        _stage(example, recent_panel, RECENT_EVAL, names_per_factor=1.5)
    with pytest.raises(ValueError, match="no 'ret' column"):
        _stage(example, recent_panel.drop(columns=["ret"]), RECENT_EVAL)


# ---------------------------------------------------------------- thin data gives a smaller model or a reason


def test_yahoo_serves_four_years_of_statements(example):
    """Capitalizations are unknown before the oldest statement is public; the model simply starts later."""
    panel = _panel(example, statement_history="yahoo")
    first_cap = panel["mkt_cap"].dropna().index.get_level_values(0).min()
    assert first_cap == pd.Timestamp("2023-03-01")
    risk = _stage(example, panel)
    info = risk["structure"]
    assert info["n_names"] == 20 and info["regression_weights"] == "square root of the capitalization"
    assert info["styles"][:3] == ["beta", "momentum", "size"] and len(info["styles"]) == 5
    assert info["first_date"] > first_cap + pd.Timedelta(days=60)                # sixty regressions after the first capitalization
    assert info["first_date"] < info["split_date"]
    assert len(info["notes"]) == 1 and "dates have no cross-sectional regression" in info["notes"][0]
    assert any(line.strip().startswith("Note") for line in example.describe_factor_risk_model(risk))
    assert risk["covariance_row"] is not None and risk["covariance_row"]["MinEig"] > 0.0
    assert risk["risk_decomposition"]["predicted_vol"].astype(float).between(0.05, 0.80).all()


def test_missing_accounts_and_missing_capitalizations(example, recent_panel):
    class NoStatements(SyntheticYahoo):
        def Ticker(self, symbol):  # noqa: N802
            if symbol == "XOM":
                raise RuntimeError("statement endpoint down")
            return super().Ticker(symbol)

    yahoo = NoStatements(seed=SEED, today=TODAY, split_tickers={}, sectors=dict(example.SECTOR_MAP))
    one_missing = _panel(example, start="2025-01-02", yahoo=yahoo)
    assert one_missing.xs("XOM", level=1)[["mkt_cap", "pit_total_assets"]].isna().all().all()
    risk = _stage(example, one_missing, RECENT_EVAL)
    assert risk["structure"]["n_names"] == 19 and risk["structure"]["max_free_factors"] == 6
    table = risk["risk_decomposition"]
    assert table.loc["Cap-weighted universe", "n_names"] == 19 and table.loc["Equal-weighted universe", "n_names"] == 20

    # no capitalization at all: equal regression weights, and the styles that need one are left out
    no_caps = recent_panel.copy()
    no_caps["mkt_cap"] = np.nan
    risk = _stage(example, no_caps, RECENT_EVAL)
    info = risk["structure"]
    assert info["regression_weights"] == "equal (no capitalization known)" and info["n_names"] == 20
    assert not {"size", "nonlinear_size", "book_to_price", "earnings_yield", "liquidity"} & set(info["styles"])
    assert info["left_out"]["size"].startswith("known for 0% of the stocks")
    assert list(risk["risk_decomposition"].index) == ["Equal-weighted universe", "Long-short on composite_alpha"]
    assert risk["covariance_row"] is not None

    # prices only: the styles built on returns still make a model
    bare = recent_panel[["close", "ret", "composite_alpha"]]
    risk = _stage(example, bare, RECENT_EVAL)
    info = risk["structure"]
    assert set(info["styles"]) <= {"beta", "momentum", "residual_volatility", "nonlinear_beta", "long_term_reversal"} and info["styles"]
    assert info["left_out"]["leverage"] == "the panel lacks the columns it is built from" and info["groups"] == {}


def test_too_few_stocks_or_too_short_a_history_give_a_reason(example, recent_panel):
    names = sorted(recent_panel.index.get_level_values(1).unique())
    keep = recent_panel.index.get_level_values(1)

    six = _stage(example, recent_panel[keep.isin(names[:6])], RECENT_EVAL)
    assert six["structure"]["n_names"] == 6 and six["structure"]["max_free_factors"] == 2
    assert list(six["model"].factors_) == ["market", six["structure"]["styles"][0]] and six["structure"]["min_assets"] == 5
    assert six["risk_decomposition"].loc["Long-short on composite_alpha", "n_names"] == 2

    five = _stage(example, recent_panel[keep.isin(names[:5])], RECENT_EVAL)
    assert five == {"skipped": "5 stocks are too few for a factor risk model: at 3 stocks per factor they carry no factor besides the market."}
    assert example.describe_factor_risk_model(five) == [
        "          Factor risk model: not fitted. 5 stocks are too few for a factor risk model: at 3 stocks per factor "
        "they carry no factor besides the market."
    ]

    days = recent_panel.index.get_level_values(0).unique()

    def last(n: int) -> pd.DataFrame:
        cut = recent_panel[recent_panel.index.get_level_values(0) >= days[-n]].copy()
        cut["ret"] = cut["close"].groupby(level=1).pct_change()
        return cut

    assert _stage(example, last(1), RECENT_EVAL) == {"skipped": "The panel has no return yet."}
    for n in (2, 40):
        short = _stage(example, last(n), RECENT_EVAL)
        assert set(short) == {"skipped"} and short["skipped"].startswith("No factor risk model could be fitted.")
    # 120 days: a model of the styles that need no long window, with forecasts only for the last weeks
    young = _stage(example, last(120), "2026-10-01")
    info = young["structure"]
    assert "beta" not in info["styles"] and "momentum" not in info["styles"] and "size" in info["styles"]
    assert info["first_date"] > info["split_date"] and young["covariance_row"] is None         # no forecast at the split yet
    assert young["risk_decomposition"]["predicted_vol"].astype(float).between(0.05, 0.80).all()

    # a last bar on which nothing traded is not "today"
    stale = recent_panel.copy()
    stale.loc[stale.index.get_level_values(0) == days[-1], "ret"] = np.nan
    assert _stage(example, stale, RECENT_EVAL)["structure"]["as_of"] == days[-2]


def test_a_day_on_which_one_exchange_is_closed(example):
    """15 August 2025: the Italian stocks have no bar. With `holiday_bars` they keep their place in the model."""
    panel = _panel(example, "eurozone", start="2023-01-02", today="2025-08-15")
    day, before = pd.Timestamp("2025-08-15"), pd.Timestamp("2025-08-14")
    on_the_day = panel.xs(day, level=0)
    italian = sorted(set(panel.index.get_level_values(1)) - set(on_the_day.index))
    assert len(italian) >= 5 and all(name.endswith(".MI") for name in italian)
    weights = pd.Series({italian[0]: 0.5, on_the_day.index[0]: 0.5})

    # One calendar assumed: the model has no forecast for a stock without a bar, and the universe is the stocks that traded
    plain = _stage(example, panel, "2024-06-03")
    info = plain["structure"]
    assert info["n_names"] == 50 and info["as_of"] == day
    assert "Italy" in info["groups"]["country"]["labels"] and "Italy" not in info["groups"]["country"]["names"]
    table = plain["risk_decomposition"]
    assert table.loc["Equal-weighted universe", "n_names"] == 50 - len(italian)
    assert np.allclose(table[SOURCES].astype(float).sum(axis=1), 1.0, atol=1e-9)
    assert plain["model"].decompose(weights, day)["uncovered"] == [italian[0]]
    assert plain["model"].decompose(weights, before)["uncovered"] == []
    assert not set(italian) & set(plain["signal_weights"].loc[day].loc[lambda w: w != 0.0].index)

    # What the Eurozone run sets: the stock keeps its place for three bars, with its latest exposures and specific risk
    held = _stage(example, panel, "2024-06-03", holiday_bars=3)
    info = held["structure"]
    assert info["as_of"] == day and info["styles"] == plain["structure"]["styles"]
    assert info["groups"]["country"]["names"]["Italy"] == len(italian) and sum(info["groups"]["country"]["names"].values()) == 50
    table = held["risk_decomposition"]
    assert table.loc["Equal-weighted universe", "n_names"] == 50 and table.loc["Cap-weighted universe", "n_names"] == 50
    assert np.allclose(table[SOURCES].astype(float).sum(axis=1), 1.0, atol=1e-9)
    model = held["model"]
    assert model.max_stale_bars == 3
    split = model.decompose(weights, day)
    assert split["uncovered"] == [] and split["date"] == day
    assert split["total_vol"] == pytest.approx(model.decompose(weights, before)["total_vol"], rel=0.05)
    risk_before, risk_on_the_day = model.specific_variance(before), model.specific_variance(day)
    assert np.sqrt(risk_on_the_day[italian] / risk_before[italian]).between(0.95, 1.05).all()
    assert (model.exposures(day).loc[italian] - model.exposures(before).loc[italian]).abs().max().max() < 0.25
    # the long-short portfolio of that day is the one the daily report shows: scores carried over the closed day
    carried = example.carry_scores_over_closed_exchanges(panel[["composite_alpha"]], ["composite_alpha"], limit=3)[0]
    expected = long_short_weights(carried["composite_alpha"].xs(day, level=0), 0.2)
    got = held["signal_weights"].loc[day]
    assert got[got != 0.0].sort_index().to_dict() == pytest.approx(expected.sort_index().to_dict())
    assert len(expected) == 20 and set(italian) & set(expected.index)
    assert table.loc["Long-short on composite_alpha", "predicted_vol"] == pytest.approx(model.decompose(expected, day)["total_vol"])
    # on a day every exchange traded, the two models say almost the same
    everyone = pd.Series(1.0 / 50, index=sorted(set(panel.index.get_level_values(1))))
    assert model.decompose(everyone, before)["total_vol"] == pytest.approx(plain["model"].decompose(everyone, before)["total_vol"], rel=0.02)

    with pytest.raises(ValueError, match="holiday_bars"):
        _stage(example, panel, "2024-06-03", holiday_bars=-1)
