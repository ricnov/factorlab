"""
Do stocks that short sellers sell heavily earn less? Five factors on the S&P 500 with FINRA's data
==================================================================================================
The catalogue `factorlab.factors.library.equity` has five factors built on FINRA's short selling data. This example
loads that data through FINRA's official API for every S&P 500 member since 2018, departed companies included,
puts it on the panel as it was known on each day, and tests the factors after trading costs.

    short_interest_ratio    shares held short over shares outstanding          (Asquith, Pathak and Ritter 2005)
    days_to_cover           shares held short over a normal day's volume       (Hong, Li, Ni, Scheinkman and Yan 2015)
    short_interest_change   change of the first between two reports            (factorlab)
    short_volume_ratio      short sales in the off-exchange volume, 5 days     (Diether, Lee and Werner 2009)
    abnormal_short_volume   the same against the stock's own last 3 months     (factorlab)

The rules, written on 26 December 2026 BEFORE any of the data was downloaded
----------------------------------------------------------------------------
(After the download and before the first result, reviews of the code and of the data led to corrections, none of them
to the rules: how companies are followed through symbol changes, with a check against the panel's own volume;
spin-offs that the price data lists as share splits; the rank correlation measured with the same one-day delay as the
portfolios; and the size of effect this test can find. A review after the first result corrected two companies for a
few weeks, Fox in 2019 and Chesapeake in 2018, which moved no figure by more than 0.1 points, and added the comparison
of days to cover with random short interest. It is reported as what it is: a question asked after the result.)

* Direction and holding period are the catalogue's: heavy shorting is followed by LOW returns (sign -1); 21 bars for
  the three short interest factors, 5 bars for the two volume factors.
* MAIN TEST: the three short interest factors, from 1 February 2018 (the first month in which all three exist
  throughout: the oldest report is that of 29 December 2017) to the last day of the panel. Long the least shorted fifth of the index
  members, short the most shorted fifth, equally weighted, traded one day after the value was known. Costs are those of
  `equity_factor_zoo_real_prices.py`; the short side pays 30 basis points a year.
* A factor HOLDS when its net return is positive, its Romano-Wolf p-value among the three is at most 5%, and what it
  earns beyond the market and the eight textbook styles has a t-statistic of at least 2. Anything less is reported
  as "not shown", with the size of an effect that this much data could have shown.
* The two volume factors are DESCRIBED, not judged: FINRA's API holds one rolling year.
* Reported next to the main test, whatever it says: the fee on borrowed shares at which nothing is left (heavily
  shorted shares cost more to borrow than others, and the 30 basis points are an average); what an investor who
  cannot sell short gets from the least shorted fifth and from avoiding the most shorted one; each market period;
  the result when a report is used a few days later still (`wait_for_file`); and the result when tickers are matched
  by their letters alone instead of being followed through symbol changes.

Data
----
Short interest from 29 December 2017, daily short volume for the last 12 months, both from FINRA's API, for one's
own non-commercial use (https://developer.finra.org/specific-terms-equity-data). The API needs a free credential in
FINRA_API_CLIENT_ID and FINRA_API_CLIENT_SECRET. Source of the short selling data: FINRA.

Run:
    python examples/short_selling_factors_real_prices.py                    # builds the panel (15 minutes when cold)
    python examples/short_selling_factors_real_prices.py --panel panel.pkl  # a panel saved before (pickle or csv)
    python examples/short_selling_factors_real_prices.py --offline          # simulated market, no network
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.data.sources.finra import (
    FINRA_SHORT_PANEL_COLUMNS,
    check_finra_symbols,
    finra_short_panel,
    trace_finra_symbols,
)
from factorlab.factors.analysis.net_of_cost import net_factor_returns
from factorlab.factors.library.equity import EQUITY_FACTORS, compute_equity_factors, simulate_equity_panel
from factorlab.research.factor_zoo import FactorZooResult, evaluate_factor_zoo, forward_returns, spanning_alpha
from factorlab.research.signal_monitor import cross_sectional_ic
from factorlab.research.sota import romano_wolf_stepdown

INTEREST_FACTORS = ["short_interest_ratio", "days_to_cover", "short_interest_change"]
VOLUME_FACTORS = ["short_volume_ratio", "abnormal_short_volume"]
STYLES = [name for name, spec in EQUITY_FACTORS.items() if spec.origin == "style"]
TEST_START = "2018-02-01"             # first day a return of the main test counts
PANEL_START = "2017-01-03"            # the tests read rows from here on; the styles are computed on all rows first
BORROW_BPS = 30.0
#: Symbol changes that FINRA's reports do not show, or show wrongly: ticker of the panel -> former symbols and the last
#: day of each. Mergers after which FINRA started the position at zero, letters that passed to another company (DOC), a
#: company that was not listed for seven months (CHK), and Twenty-First Century Fox, whose last symbol lived for two days.
#: The volume check below confirms every one.
FORMER_SYMBOLS = {
    "BBWI": [("LB", "2021-08-02")], "CHK": [("CHK", "2020-06-29")], "CRH": [("CRH", "2023-09-22")], "DD": [("DWDP", "2019-05-31")],
    "DOC": [("PEAK", "2024-03-01")], "LIN": [("PX", "2018-10-30")],
    "SKYD": [("PARA", "2025-08-06"), ("VIAC", "2022-02-16"), ("CBS", "2019-12-04")],
    "TFCF": [("FOX", "2019-03-18")], "TFCFA": [("FOXA", "2019-03-18")], "VTRS": [("MYL", "2020-11-16")],
}
FAMILY_LEVEL, ALPHA_T = 0.05, 2.0     # the verdict of the main test
N_BOOT = 10_000
ANN = 252


def say(*parts: Any) -> None:
    print(*parts, flush=True)


def zoo_example() -> Any:
    """The factor zoo example, for its panel, its cost model and its market periods."""
    name = "equity_factor_zoo_real_prices"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ====================================================================================================================
# 1. The data
# ====================================================================================================================
def read_panel(path: str) -> pd.DataFrame:
    """A research panel saved as a pickle or as a (gzipped) csv with the columns `date` and `ticker`."""
    if str(path).endswith((".pkl", ".pickle")):
        return pd.read_pickle(path)
    panel = pd.read_csv(path, parse_dates=["date"], dtype={"cik": str, "ticker": str}).set_index(["date", "ticker"])
    for column in [c for c in panel.columns if c.endswith("_fiscal_period")]:
        panel[column] = pd.to_datetime(panel[column])
    return panel


def add_short_selling(panel: pd.DataFrame, client: Any, since: str = "2018-01-01", **options: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    The panel with FINRA's five columns, each value on the first row on which it was known.

    `options` go to `finra_short_panel`. Tickers are followed through symbol changes unless `follow_symbols=False` is
    given, and a symbol whose volume at FINRA is not the volume of the panel's company is left out. Without a client
    the panel must carry the columns already (`--offline`).
    """
    if client is None:
        return panel, {"symbol_history": pd.DataFrame()}
    rows = panel.index[panel.index.get_level_values(0) >= pd.Timestamp(since)]
    days, tickers = rows.get_level_values(0), rows.get_level_values(1)
    history = pd.DataFrame()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*have no short volume.*")                # said in the report instead
        warnings.filterwarnings("ignore", message=".*not around their last date.*")
        if options.pop("follow_symbols", True):
            first, last = days.min() - pd.Timedelta(days=75), days.max()
            last_rows, member_days = pd.Series(days, index=tickers).groupby(level=0).max(), last_member_days(panel)
            history = trace_finra_symbols(client, last_rows.index, first, last + pd.Timedelta(days=40),
                                          last_dates={ticker: [day, member_days[ticker]] for ticker, day in last_rows.items()},
                                          former_symbols=FORMER_SYMBOLS)
            interest = client.short_interest_panel(first, last, symbol_history=history)
            traded = (panel["volume"] / panel.get("split_factor", 1.0)).where(around_membership(panel))
            history = check_finra_symbols(history, interest, traded[traded.index.get_level_values(0) >= first])
            right = history[history["fits"]]
            options.update(short_interest=client.short_interest_panel(first, last, symbol_history=right),
                           short_volume=client.short_volume_panel(days.min(), last, symbol_history=right))
        short = finra_short_panel(rows, client=client, **options)
    out = panel.drop(columns=[c for c in FINRA_SHORT_PANEL_COLUMNS if c in panel.columns]).join(short)
    return out, {"symbol_history": history, **short.attrs["finra"]}


def last_member_days(panel: pd.DataFrame) -> Dict[str, Any]:
    """
    Last day of each ticker in the index (`None`: never a member).

    The panel follows some companies over the counter after their delisting (First Republic, FRC until May 2023, then
    FRCB). FINRA does not know the old letters on the last day of those rows, and this day is where to start instead.
    """
    member = panel["in_universe"].astype(bool).to_numpy()
    days = pd.Series(panel.index.get_level_values(0), index=panel.index.get_level_values(1).astype(str))
    last = days[member].groupby(level=0).max()
    return {ticker: last.get(ticker) for ticker in days.index.unique()}


def around_membership(panel: pd.DataFrame, before: int = 12) -> pd.Series:
    """
    Whether a stock is in the index on a row's day or joins it within the next `before` days of the panel.

    FINRA's average volume covers half a month. The days before a stock joins an index are its busiest, so without
    them the first report of a new member looks like another company's.
    """
    member = panel["in_universe"].astype(bool).unstack(fill_value=False).sort_index()
    near = member[::-1].astype("float64").rolling(before + 1, min_periods=1).max()[::-1] > 0.0
    return near.stack().reindex(panel.index)


def without_short_interest(panel: pd.DataFrame, start: Any) -> pd.Series:
    """Members without short interest from `start` on: the number of their days in the index without a value, largest first."""
    rows = panel[panel["in_universe"].astype(bool) & (panel.index.get_level_values(0) >= pd.Timestamp(start))]
    missing = rows["short_interest"].isna().groupby(level=1).sum()
    return missing[missing > 0].sort_values(ascending=False)


def coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """Per year: the share of member rows with short interest and with short volume."""
    members = panel[panel["in_universe"].astype(bool)]
    year = members.index.get_level_values(0).year
    share = members[["short_interest", "short_volume"]].notna().groupby(year).mean()
    return share[share.sum(axis=1).cumsum() > 0]


# ====================================================================================================================
# 2. The tests
# ====================================================================================================================
def market_return(panel: pd.DataFrame) -> pd.Series:
    """Capitalization-weighted return of the members, weights and membership of the day before."""
    by_asset = panel.groupby(level=1, sort=False)
    cap = by_asset["mkt_cap"].shift(1).where(by_asset["in_universe"].shift(1).eq(True))
    return (cap * panel["ret"]).groupby(level=0).sum() / cap.where(panel["ret"].notna()).groupby(level=0).sum()


def delayed_ic(factors: pd.DataFrame, returns: pd.Series, universe: pd.Series, start: Any) -> pd.DataFrame:
    """Mean daily rank correlation of the day before's value, signed, with the return over the holding period, and its
    t-statistic. A factor the catalogue does not have counts as positive and held 21 days, as in `evaluate_factor_zoo`."""
    rows = {}
    for name in factors.columns:
        spec = EQUITY_FACTORS.get(name)
        sign, hold = (spec.sign, spec.holding_bars) if spec else (1, 21)
        signal = (factors[name] * sign).where(universe).groupby(level=1).shift(1)
        daily = cross_sectional_ic(signal.to_frame(name), forward_returns(returns, hold).reindex(factors.index))[name].dropna()
        daily = daily[daily.index >= pd.Timestamp(start)]
        fit = spanning_alpha(daily, pd.DataFrame(index=daily.index), lags=hold - 1) if len(daily) > 60 else {"alpha_t": np.nan}
        rows[name] = {"ic": float(daily.mean()), "ic_t": float(fit["alpha_t"])}
    return pd.DataFrame(rows).T


def main_test(factors: pd.DataFrame, panel: pd.DataFrame, costs: pd.Series, names: Sequence[str], start: Any,
              periods: Mapping[str, Tuple[Any, Any]], n_boot: int = N_BOOT) -> Tuple[pd.DataFrame, FactorZooResult]:
    """
    The factors of one family, traded net of costs and corrected for one another.

    Returns the table of the family with the columns of `evaluate_factor_zoo`, `p_family` (Romano-Wolf among
    `names` only), `borrow_breakeven` (the yearly fee on the short side, in basis points, that takes the net return
    to zero), `se_sharpe` and the verdict of the rules above. The styles are in the call as controls. The rank
    correlation `ic` is that of the value of the day BEFORE with the returns that follow, the delay with which the
    portfolios trade.
    """
    universe = panel["in_universe"].astype(bool)
    controls = [s for s in STYLES if s in factors.columns]
    result = evaluate_factor_zoo(
        factors[[*names, *controls]], panel["ret"], universe=universe, cost_bps=costs, borrow_bps=BORROW_BPS, start=start,
        periods=periods, controls=controls, market=market_return(panel), n_boot=n_boot,
        trial_params={"study": "short_selling_factors"})
    table = result.table.loc[list(names)].copy()
    delayed = delayed_ic(factors[list(names)], panel["ret"], universe, start)
    table[["ic", "ic_t"]] = delayed.loc[list(names), ["ic", "ic_t"]]
    net = result.net_returns[list(names)]
    family = romano_wolf_stepdown(net, n_boot=n_boot, ann_factor=ANN)
    table["p_family"] = family["p_val_romano_wolf"].reindex(names)
    table["borrow_breakeven"] = BORROW_BPS + table["ann_net"] * 1e4
    table["se_sharpe"] = 1.0 / np.sqrt(result.settings["years"])
    held = (table["ann_net"] > 0) & (table["p_family"] <= FAMILY_LEVEL) & (table["alpha_t"] >= ALPHA_T)
    table["family_verdict"] = np.where(held, "holds", "not shown")
    return table, result


def days_to_cover_placebo(factors: pd.DataFrame, panel: pd.DataFrame, start: Any, n_draws: int = 200, seed: int = 0) -> Dict[str, Any]:
    """
    Does the short interest in days to cover add anything to the trading volume in it?

    Days to cover is short interest per share outstanding divided by the turnover of the shares. In each draw the first
    part is dealt out again: every day's values go to the members in a random order that a stock keeps for the whole
    sample, and the turnover stays with its stock. Returned are yearly long-short returns before costs (long the lowest
    fifth of the members, short the highest, holding 21 days, one day of delay) of the factor, of one over turnover
    alone, and of each draw. Asked after the result of the main test was known.
    """
    from_day = pd.Timestamp(start) - pd.Timedelta(days=60)
    rows = panel[panel.index.get_level_values(0) >= from_day]
    member = rows["in_universe"].astype(bool)
    ret = rows["ret"].unstack().sort_index()
    cover, interest = (factors[name].reindex(rows.index).where(member).unstack().reindex_like(ret).to_numpy()
                       for name in ("days_to_cover", "short_interest_ratio"))
    known = np.isfinite(cover) & np.isfinite(interest) & (cover > 0.0) & (interest > 0.0)
    cover, interest = np.where(known, cover, np.nan), np.where(known, interest, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        slowness = cover / interest                                      # one over turnover: shares outstanding per share traded
    moves, counted = np.nan_to_num(ret.to_numpy()), np.asarray(ret.index >= pd.Timestamp(start))

    def yearly(values: np.ndarray) -> float:
        order = pd.DataFrame(values).rank(axis=1, pct=True).to_numpy()
        low, high = order <= 0.2, order > 0.8
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = np.nan_to_num(low / low.sum(axis=1, keepdims=True)) - np.nan_to_num(high / high.sum(axis=1, keepdims=True))
        held = pd.DataFrame(weights).rolling(21, min_periods=1).mean().shift(1).to_numpy()
        return float(np.nansum(held * moves, axis=1)[counted].mean() * ANN)

    rng = np.random.default_rng(seed)
    ranked = np.sort(interest, axis=1)                                   # missing values go last
    draws = []
    for _ in range(n_draws):
        key = np.where(known, rng.permutation(known.shape[1])[None, :], np.inf)
        place = np.argsort(np.argsort(key, axis=1), axis=1)
        draws.append(yearly(np.where(known, np.take_along_axis(ranked, place, axis=1), np.nan) * slowness))
    return {"days_to_cover": yearly(cover), "one over turnover": yearly(slowness), "random short interest": np.array(draws)}


def detectable(n_factors: int, power: float = 0.8) -> float:
    """Standard errors that a true Sharpe ratio must measure to pass a one-sided test among `n_factors` with this power."""
    from scipy.stats import norm

    return float(norm.ppf((1.0 - FAMILY_LEVEL) ** (1.0 / n_factors)) + norm.ppf(power))


def without_short_selling(factor: pd.Series, panel: pd.DataFrame, costs: pd.Series, sign: int, holding: int, start: Any) -> Dict[str, float]:
    """
    What the factor is worth to an investor who only buys: yearly returns above an equally weighted index.

    `least shorted` holds the fifth of the members with the best value, net of its own trading costs. `without the most
    shorted` is the equally weighted index without the worst fifth, before costs. Both are measured against the
    equally weighted return of all members that have a value, before costs, which is hard on the first.
    """
    values = (factor * sign).where(panel["in_universe"].astype(bool))
    settings = dict(holding_period=holding, weighting="equal", lag=1, ann_factor=ANN)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        best = net_factor_returns(values, panel["ret"], quantiles=5, cost_bps=costs, long_only=True, **settings)
        worst = net_factor_returns(-values, panel["ret"], quantiles=5, cost_bps=0.0, long_only=True, **settings)["gross_series"]
    known = values.notna().groupby(level=1).shift(1, fill_value=False)
    everyone = panel["ret"].where(known).groupby(level=0).mean()
    window = everyone.index >= pd.Timestamp(start)
    ahead = (best["net_series"] - everyone)[window].dropna()
    avoided = ((everyone - 0.2 * worst) / 0.8 - everyone)[window].dropna()
    out = {}
    for name, series in (("least shorted", ahead), ("without the most shorted", avoided)):
        fit = spanning_alpha(series, pd.DataFrame(index=series.index), ann_factor=ANN) if len(series) > 60 else None
        out[name] = float(series.mean() * ANN) if len(series) else np.nan
        out[f"{name}, t"] = float(fit["alpha_t"]) if fit is not None else np.nan
    return out


def run_study(panel: pd.DataFrame, client: Any, start: Any = TEST_START, periods: Optional[Mapping[str, Tuple[Any, Any]]] = None,
              n_boot: int = N_BOOT, variants: bool = True, n_placebo: int = 200) -> Dict[str, Any]:
    """Load FINRA's columns, compute the factors and run every test of the rules above."""
    zoo = zoo_example()
    started = time.time()
    costs = zoo.trading_costs(panel)
    styles = [s for s in STYLES if s in EQUITY_FACTORS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        controls = compute_equity_factors(panel, names=styles, universe_col="in_universe", return_col="ret")
    say(f"   {len(styles)} textbook styles computed ({time.time() - started:.0f}s)")
    started = time.time()

    def factors_of(**options: Any) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        joined, info = add_short_selling(panel, client, **options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values = compute_equity_factors(joined, names=INTEREST_FACTORS + VOLUME_FACTORS, universe_col="in_universe", return_col="ret")
        return joined, values.join(controls), info

    keep = panel.index.get_level_values(0) >= min(pd.Timestamp(PANEL_START), pd.Timestamp(start))
    joined, factors, info = factors_of()
    say(f"   FINRA's columns joined and five factors computed ({time.time() - started:.0f}s)")
    started = time.time()
    out: Dict[str, Any] = {"info": info, "coverage": coverage(joined)}
    out["interest"], result = main_test(factors[keep], joined[keep], costs[keep], INTEREST_FACTORS, start, periods or {}, n_boot)
    out.update(by_period=result.by_period.loc[INTEREST_FACTORS], settings=result.settings, net_returns=result.net_returns[INTEREST_FACTORS])
    first = {name: factors[name].dropna().index.get_level_values(0).min() for name in VOLUME_FACTORS}
    out["volume"] = {}
    for name, day in first.items():
        days = joined.index.get_level_values(0).unique()
        if pd.isna(day) or (days > day).sum() < 40:
            continue
        table, _ = main_test(factors[keep], joined[keep], costs[keep], [name], day + pd.Timedelta(days=1), {}, max(n_boot // 10, 1000))
        out["volume"][name] = {**table.iloc[0].to_dict(), "start": day, "days": int((days > day).sum())}
    out["long_only"] = pd.DataFrame({
        name: without_short_selling(factors[name][keep], joined[keep], costs[keep], EQUITY_FACTORS[name].sign,
                                    EQUITY_FACTORS[name].holding_bars, start) for name in INTEREST_FACTORS}).T
    out["missing"] = without_short_interest(joined, start)
    say(f"   main test and what comes with it ({time.time() - started:.0f}s)")
    started = time.time()
    out["placebo"] = days_to_cover_placebo(factors, joined, start, n_draws=n_placebo)
    say(f"   {n_placebo} draws of random short interest ({time.time() - started:.0f}s)")
    if variants:
        started = time.time()
        rows = {"as in the main test": out["interest"]}
        for label, options in (("report used on the Monday after its publication", {"wait_for_file": True}),
                               ("tickers matched by their letters alone", {"follow_symbols": False})):
            other, values, _ = factors_of(**options)
            rows[label], _ = main_test(values[keep], other[keep], costs[keep], INTEREST_FACTORS, start, {}, max(n_boot // 10, 1000))
        out["variants"] = pd.concat({label: table[["ann_net", "net_sharpe", "net_t", "ic", "ic_t"]] for label, table in rows.items()})
        say(f"   the two variants ({time.time() - started:.0f}s)")
    return out


# ====================================================================================================================
# 3. The report
# ====================================================================================================================
def market_periods() -> Dict[str, Tuple[Any, Any]]:
    """The market periods of the other examples, the first one cut to where this test starts."""
    periods = dict(zoo_example().risk_example().PERIODS)
    first = next(iter(periods))
    end = pd.Timestamp(periods.pop(first)[1])
    return {f"{pd.Timestamp(TEST_START):%b %Y}-{end:%b %Y}": (TEST_START, str(end.date())), **periods}


def print_report(out: Mapping[str, Any]) -> None:
    table, settings = out["interest"], out["settings"]
    say("\nShare of index members with FINRA data")
    say("   year   short interest   short volume")
    for year, row in out["coverage"].iterrows():
        say(f"   {year}   {row['short_interest']:>14.1%}   {row['short_volume']:>12.1%}")
    history = out["info"]["symbol_history"]
    if len(history):
        compared = history[history["compared"] > 0]
        say(f"   {(history['begins'] == 'renamed').sum()} symbol changes found in FINRA's reports, {(history['begins'] == 'given').sum()} given by hand. "
            f"FINRA's average volume against the panel's: {len(compared)} symbols")
        say(f"   compared while in the index, median ratio {compared['volume_ratio'].median():.2f}, {(~history['fits']).sum()} left out as another company's")
    missing = out["missing"]
    if len(missing):
        say(f"   Members without short interest on some of their days: {len(missing)}, {missing.sum():,} rows in all. The most: "
            + ", ".join(f"{ticker} {days}" for ticker, days in missing.head(6).items()))

    say(f"\nMain test, {settings['start']:%d %b %Y} to {settings['end']:%d %b %Y} ({settings['years']:.1f} years): long the least shorted fifth, "
        "short the most shorted")
    say(f"   {'factor':<24}{'gross':>7}{'net':>7}{'Sharpe':>8}{'t':>6}{'t alpha':>9}{'IC':>8}{'t IC':>6}{'turnover':>10}{'p family':>10}{'borrow b/e':>12}  verdict")
    for name, row in table.iterrows():
        say(f"   {name:<24}{row['ann_gross'] * 100:>6.1f}%{row['ann_net'] * 100:>6.1f}%{row['net_sharpe']:>8.2f}{row['net_t']:>6.1f}{row['alpha_t']:>9.1f}"
            f"{row['ic']:>8.3f}{row['ic_t']:>6.1f}{row['ann_turnover']:>9.1f}x{row['p_family']:>10.2f}{row['borrow_breakeven']:>9.0f} bp  {row['family_verdict']}")
    se = float(table["se_sharpe"].iloc[0])
    say(f"   One standard error of a yearly Sharpe ratio over this window is {se:.2f}. To be found with 80% certainty among {len(table)} factors at the")
    say(f"   5% level, a factor needs a true Sharpe ratio of about {detectable(len(table)) * se:.2f}: a smaller effect can exist and not show here.")

    by_period = out["by_period"]
    periods = [c for c in by_period.columns if c != "all" and by_period[c].notna().any()]
    if periods:
        say("\nNet Sharpe ratio by period")
        say("   " + f"{'factor':<24}" + "".join(f"{p[:14]:>15}" for p in periods))
        for name, row in by_period.iterrows():
            say("   " + f"{name:<24}" + "".join(f"{row[p]:>15.2f}" for p in periods))

    say("\nFor an investor who only buys: yearly return above the equally weighted members")
    for name, row in out["long_only"].iterrows():
        say(f"   {name:<24} least shorted fifth, after costs {row['least shorted'] * 100:+.1f}% (t {row['least shorted, t']:+.1f});  "
            f"all but the most shorted fifth, before costs {row['without the most shorted'] * 100:+.1f}% (t {row['without the most shorted, t']:+.1f})")

    placebo = out["placebo"]
    draws = placebo["random short interest"]
    say("\nDoes short interest add to volume? Days to cover, long-short before costs, on the members with a share count (asked after the result)")
    say(f"   as it is {placebo['days_to_cover'] * 100:+.1f}% a year;  volume alone (one over turnover) {placebo['one over turnover'] * 100:+.1f}%")
    say(f"   with short interest dealt out at random, {len(draws)} draws: {draws.mean() * 100:+.1f}% on average, 90% of them between "
        f"{np.quantile(draws, 0.05) * 100:+.1f}% and {np.quantile(draws, 0.95) * 100:+.1f}%; {(draws >= placebo['days_to_cover']).mean():.0%} are at least as good as the real data")

    if "variants" in out:
        say("\nThe same test with one choice changed (net return a year, Sharpe ratio)")
        for label, rows in out["variants"].groupby(level=0, sort=False):
            say(f"   {label:<50}" + "".join(f"{name}: {rows.loc[(label, name), 'ann_net'] * 100:+.1f}%, {rows.loc[(label, name), 'net_sharpe']:+.2f}   "
                                            for name in rows.index.get_level_values(1)))

    say("\nDaily short volume: described, not judged (FINRA's API holds one rolling year)")
    for name, row in out["volume"].items():
        half = 1.96 / np.sqrt(row["days"] / ANN)
        say(f"   {name:<24} {row['days']} days from {row['start']:%d %b %Y}: net {row['ann_net'] * 100:+.1f}% a year, Sharpe {row['net_sharpe']:+.2f} "
            f"(95% range {row['net_sharpe'] - half:+.1f} to {row['net_sharpe'] + half:+.1f}), turnover {row['ann_turnover']:.0f}x, IC {row['ic']:+.3f} (t {row['ic_t']:+.1f})")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default=None, metavar="FILE", help="research panel saved before (pickle or csv); default: build it")
    parser.add_argument("--finra-store", default=None, metavar="DIR",
                        help="read FINRA's data from a copy of a store (the folder that holds finra/api) and make no request")
    parser.add_argument("--offline", action="store_true", help="run on a simulated market (no network)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap draws (default %(default)s)")
    parser.add_argument("--no-variants", action="store_true", help="skip the two runs with one choice changed")
    parser.add_argument("--save", default=None, metavar="FILE", help="pickle every table and the daily returns to FILE")
    args = parser.parse_args(argv)

    if args.offline:
        say("Simulated market: the short selling columns are noise, so nothing should hold.")
        panel = simulate_equity_panel(n_dates=900, n_assets=80, seed=3)
        days = panel.index.get_level_values(0).unique()
        out = run_study(panel, None, start=days[300], periods={"first half": (days[300], days[600]), "second half": (days[601], None)},
                        n_boot=args.n_boot, variants=False, n_placebo=50)
    else:
        from factorlab.data.sources import FinraApiClient

        client = FinraApiClient(cache_dir=args.finra_store, offline=args.finra_store is not None)
        client.available_dates("short_interest")          # a refused credential shows now, not after the panel is built
        say("The S&P 500 panel")
        panel = read_panel(args.panel) if args.panel else zoo_example().build_research_panel()[0]
        say(f"   {len(panel):,} rows, {panel.index.get_level_values(1).nunique()} tickers")
        out = run_study(panel, client, periods=market_periods(), n_boot=args.n_boot, variants=not args.no_variants)
    print_report(out)
    if args.save:
        with open(args.save, "wb") as handle:
            pickle.dump(out, handle)
        say(f"\nSaved to {args.save}")
    return out


if __name__ == "__main__":
    main()
