"""What rates, oil and the dollar did to the holdings of an account: returns in its currency, the reading, the words."""
import numpy as np
import pandas as pd
import pytest
from account_worlds import market_world

from factorlab.portfolio.account import AccountData
from factorlab.portfolio.account.macro import MACRO_LABELS, account_macro_reading, account_returns, macro_block
from factorlab.portfolio.account.report import _macro_section
from factorlab.risk.macro_reading import TRUST_BY_T
from factorlab.visualization.report import HtmlReport


@pytest.fixture(scope="module")
def data():
    return market_world(seed=4, days=420)


def test_returns_are_in_the_currency_of_the_account(data):
    day = data.calendar()[-1]
    assets, reference, currencies = account_returns(data, day, bars=120)
    us, eu = data.markets
    fx = data.fx["USD"]
    t = assets.index[-40]
    before = assets.index[-41]
    ticker = us.ret.columns[3]
    assert assets.at[t, ticker] == pytest.approx((1.0 + us.ret.at[t, ticker]) * fx[before] / fx[t] - 1.0, abs=1e-12)
    assert assets.at[t, eu.ret.columns[5]] == pytest.approx(eu.ret.at[t, eu.ret.columns[5]], abs=1e-12)
    fund = data.fund_ret.columns[0]
    assert assets.at[t, fund] == pytest.approx(data.fund_ret.at[t, fund], abs=1e-12)
    # the mix of the two indices, each at its own close, the US one turned into euro
    mix = 0.7 * ((1.0 + us.index_ret[t]) * fx[before] / fx[t] - 1.0) + 0.3 * eu.index_ret[t]
    assert reference[t] == pytest.approx(mix, abs=1e-12) and np.isnan(reference.iloc[0]) and len(reference) == 120
    assert list(currencies.columns) == ["dollar"] and currencies.at[t, "dollar"] == pytest.approx(np.log(fx[before] / fx[t]), abs=1e-12)
    # nothing after the day is read
    early, _, _ = account_returns(data, assets.index[-10], bars=60)
    assert early.index[-1] == assets.index[-10] and len(early) == 60


def test_us_shares_gain_with_the_dollar_and_euro_shares_lose_against_the_mix(data):
    day = data.calendar()[-1]
    us, eu = data.markets
    american = account_macro_reading(data, pd.Series(1.0 / 25, index=us.ret.columns[:25]), None, day)
    european = account_macro_reading(data, pd.Series(1.0 / 25, index=eu.ret.columns[:25]), None, day)
    assert list(american.table.index) == ["dollar"] and american.observations == 252
    assert american.table.at["dollar", "effect"] > 0.0 and american.table.at["dollar", "t_stat"] > 2.0
    assert european.table.at["dollar", "effect"] < 0.0 and european.table.at["dollar", "t_stat"] < -2.0
    # the mix itself leans on nothing
    both = pd.concat([0.7 * us.index_ret_weights(day), 0.3 * eu.index_ret_weights(day)])
    neutral = account_macro_reading(data, both, None, day)
    assert abs(neutral.table.at["dollar", "effect"]) < 0.3 * american.table.at["dollar", "effect"]
    assert neutral.market_beta == pytest.approx(1.0, abs=0.05)


def test_cash_scales_the_reading_and_a_planted_series_is_found(data):
    day = data.calendar()[-1]
    us = data.markets[0]
    names = us.ret.columns[:10]
    assets, reference, _ = account_returns(data, day, bars=300)
    rng = np.random.default_rng(0)
    apart = assets[names].mean(axis=1) - reference
    shocks = pd.DataFrame({"rate": 8.0 * apart.fillna(0.0) + 0.02 * rng.standard_normal(len(apart)), "oil": 0.02 * rng.standard_normal(len(apart))}, index=assets.index)
    full = account_macro_reading(data, pd.Series(0.1, index=names), shocks, day)
    half = account_macro_reading(data, pd.Series(0.05, index=names), shocks, day)
    assert list(full.table.index) == ["rate", "oil", "dollar"]
    pd.testing.assert_series_equal(half.table["effect"], 0.5 * full.table["effect"], rtol=1e-9)
    pd.testing.assert_series_equal(half.table["t_stat"], full.table["t_stat"], rtol=1e-9)
    assert full.table.at["rate", "t_stat"] > 4.0 and abs(full.table.at["oil", "t_stat"]) < 3.0
    block = macro_block(full, "EUR")
    assert "the US 10-year yield (gains when it rises)" in block["text"] and "beyond what the index mix did" in block["text"]
    table = block["table"]
    assert list(table.index) == ["US 10-year yield", "Oil price", "Dollar against the euro"]
    assert table.at["US 10-year yield", "reading"] == "clear" and table.at["US 10-year yield", "move"].endswith("points") and table.at["Oil price", "move"].endswith("%")
    assert set(table["held"]) <= {100.0 * row[2] for row in TRUST_BY_T}
    assert table.at["US 10-year yield", "expected"] == pytest.approx(table.at["US 10-year yield", "effect"] * 0.70)
    assert block["reading"]["series"]["rate"]["t_stat"] == pytest.approx(full.table.at["rate", "t_stat"])
    # a series the account names itself keeps its name and its numbers
    own = account_macro_reading(data, pd.Series(0.1, index=names), shocks.assign(dollar=0.01 * rng.standard_normal(len(apart))), day)
    assert list(own.table.index) == ["rate", "oil", "dollar"] and abs(own.table.at["dollar", "t_stat"]) < 3.0
    # a series with a broken history is left out, the others keep their year
    broken = shocks.copy()
    broken.iloc[-150:, broken.columns.get_loc("oil")] = np.nan
    rest = account_macro_reading(data, pd.Series(0.1, index=names), broken, day)
    assert list(rest.table.index) == ["rate", "dollar"] and rest.observations == 252
    page = HtmlReport(title="t")
    _macro_section(page, block)
    html = page.to_html()
    assert "What rates, oil and the dollar did to these holdings" in html and "Dollar against the euro" in html and "in 100" in html


def test_an_account_without_a_series_or_without_holdings_says_so(data):
    day = data.calendar()[-1]
    eu = data.markets[1]
    one = AccountData([eu], data.fund_close, data.fund_ret, data.fx, {"eurozone": 1.0})
    with pytest.raises(ValueError, match="No macroeconomic series"):
        account_macro_reading(one, pd.Series(0.1, index=eu.ret.columns[:10]), None, day)
    with pytest.raises(ValueError, match="holds nothing"):
        account_macro_reading(data, pd.Series(dtype=float), None, day)
    # a holding the account has no prices for: a small one is left out, a large one is named as the reason
    some = pd.Series(0.09, index=eu.ret.columns[:10])
    with_small = account_macro_reading(data, pd.concat([some, pd.Series({"UNKNOWN.L": 0.10})]), None, day)
    assert with_small.observations == 252
    with pytest.raises(ValueError, match="Only 50% of the holdings have prices"):
        account_macro_reading(data, pd.concat([some.iloc[:5], pd.Series({"UNKNOWN.L": 0.45})]), None, day)
    assert {"rate", "oil", "dollar"} <= set(MACRO_LABELS)
    words = macro_block(account_macro_reading(data, pd.Series(0.1, index=eu.ret.columns[:10]), None, day), "EUR")["text"]
    assert "lean" in words
