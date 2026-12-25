"""
Which equity factors survive costs and multiple testing? Real S&P 500 prices, point-in-time membership.

The equity factor catalogue of factorlab (`factorlab.factors.library.equity`) has 132 factors: 8 textbook
styles, 88 published anomalies and 36 new ones (including SEC filing signals). This example puts all of them, and eight
ways of combining them, through the same test and prints which ones hold:

    1. Panel. The S&P 500 as it was on each day since 2013, departed companies included (the panel of
       `factor_risk_model_real_prices.py`, extended with 45 fundamentals as known on each date and with the
       SEC filing columns: earnings dates, how the reports change, filings that signal trouble).
    2. One configuration per factor, fixed before looking: the direction (sign) and the holding period come
       from the catalogue, which takes them from the paper that proposed the factor.
    3. Trading. Top fifth minus bottom fifth of the index members, equally weighted, positions taken one bar
       after the factor is observed and held 5, 21 or 63 bars in overlapping cohorts. Costs per stock and day:
       half a bid-ask spread plus a commission on every trade, and a borrow fee on the short side.
    4. Judgement. Every trial is logged to a `TrialRegistry`. A factor "holds" when its net return is positive
       with a Benjamini-Yekutieli q-value of at most 10% across ALL trials, and when it adds something to the
       eight styles and the market. Romano-Wolf p-values, the deflated Sharpe ratio and the Sharpe ratio in
       each market period are printed next to it.

The eight combinations are the "can many weak factors make one strong one" candidates:

    combo_equal_weight            average rank of the 88 published factors, nothing estimated
    combo_post2005_survivors      average rank of the eight factors Chen and Welch (2026) found alive after 2005
    combo_factor_momentum         each factor signed by its own return over the past year
    combo_ridge                   ridge regression on all 132, refitted every month on the past only
    combo_cost_aware_sdf          ridge regression with a trade penalty on all 132, refitted every month on the past only
    combo_nonlinear_rff_sdf       ridge regression on random Fourier features of all 132, refitted every month on the past only
    combo_boosted_trees           gradient-boosted trees on all 132, refitted every year on the past only
    principal_industry_momentum   principal portfolios (Kelly, Malamud and Pedersen 2023) of industry momentum

Run:
    python examples/equity_factor_zoo_real_prices.py              # real data; the first run downloads for
                                                                  # about 15 minutes, later runs take about 6
    python examples/equity_factor_zoo_real_prices.py --offline    # simulated market, no network, half a minute
    python examples/equity_factor_zoo_real_prices.py --save zoo.pkl --registry my_trials/

Free data only: Yahoo, Tiingo and Massive prices (the last two need the free keys TIINGO_API_KEY and
MASSIVE_API_KEY; without them fewer departed companies have prices), fundamentals and filings from data.sec.gov.

What the test cannot tell: eleven years is short. With this much data a factor needs a Sharpe ratio near 0.9
for a t-statistic of 3, so "does not hold" means "not shown here", not "does not exist". And the universe is
large companies only, where anomalies are weakest.
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.factors.library.equity import (EQUITY_FACTORS, SEC_PANEL_COLUMNS, compute_equity_factors, equity_factor_table,
                                              sec_filing_panel, simulate_equity_panel)
from factorlab.research.factor_combination import (cost_aware_ridge_combination, equal_weight_composite,
                                                   factor_momentum_composite, principal_portfolios,
                                                   random_feature_ridge_combination, walk_forward_combination)
from factorlab.research.factor_zoo import VERDICTS, FactorZooResult, evaluate_factor_zoo
from factorlab.research.overfitting import TrialRegistry

START = "2013-01-01"                  # first price: three years of history before the first test day
TEST_START = "2016-01-04"             # first day a factor return counts
FISCAL_PERIOD_OF = ["net_income", "revenue", "total_assets"]
STYLES = [name for name, spec in EQUITY_FACTORS.items() if spec.origin == "style"]
PUBLISHED = [name for name, spec in EQUITY_FACTORS.items() if spec.origin == "published"]
# The anomalies with the highest returns after 2005 outside micro-caps in Chen and Welch (2026), "What Useful
# Alphas?", arXiv 2607.06502. The list was fixed from the paper, before any result of this example was seen.
SURVIVORS = ["cash_operating_profitability", "operating_profitability", "gross_profitability", "net_external_financing",
             "net_stock_issuance", "rd_to_market", "operating_leverage", "seasonality"]
COMBINATIONS = {
    "combo_equal_weight": f"average rank of the {len(PUBLISHED)} published factors, each in its published direction",
    "combo_post2005_survivors": "average rank of the eight factors Chen and Welch (2026) found alive after 2005",
    "combo_factor_momentum": f"all {len(EQUITY_FACTORS)} factors, each signed by its own long-short return over the past year",
    "combo_ridge": f"ridge regression of the 21-day return rank on all {len(EQUITY_FACTORS)} factors, refitted monthly on the past",
    # the two keys keep the names of the first run, so that registries and saved tables stay comparable
    "combo_cost_aware_sdf": f"ridge regression with a trade penalty on all {len(EQUITY_FACTORS)} factors, refitted monthly on the past",
    "combo_nonlinear_rff_sdf": f"ridge regression on random Fourier features of all {len(EQUITY_FACTORS)} factors, refitted monthly on the past",
    "combo_boosted_trees": f"gradient-boosted trees on all {len(EQUITY_FACTORS)} factors, refitted yearly on the past",
    "principal_industry_momentum": "principal portfolios of one-month industry momentum (12 industries)",
}
COMBINATION_HOLDING = 21              # bars; also the horizon the fitted combinations predict
DISCRETE_COMBINATIONS = ["principal_industry_momentum"]     # one value per industry: traded with rank weights

# ---- trading costs: one-way, per stock and day ------------------------------------------------------------------
COMMISSION_BPS = 1.0                  # broker commission and fees
SPREAD_VOL_SHARE = 0.01               # half-spread as a share of the stock's daily volatility (1.5 bp at 1.5% a day)
SPREAD_FLOOR_BPS, SPREAD_CAP_BPS = 0.5, 25.0
TICK = 0.01                           # the spread cannot be below one cent
BORROW_BPS = 30.0                     # yearly fee on the short side (general collateral)
FDR = 0.10


def say(*parts: Any) -> None:
    print(*parts, flush=True)


def risk_example() -> Any:
    """The example next to this one, which downloads and repairs the S&P 500 panel."""
    name = "factor_risk_model_real_prices"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ====================================================================================================================
# 1. The panel
# ====================================================================================================================
def build_research_panel(start: str = START, end: Optional[str] = None, tiingo_requests: Optional[int] = None,
                         refresh: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    The S&P 500 panel with every fundamental the catalogue reads and the SEC filing columns.

    Prices, membership, capitalizations and repairs are those of `factor_risk_model_real_prices.build_panel`.
    Both steps are cached once a day under the factorlab cache directory.
    """
    from factorlab.data.sources import EdgarClient
    from factorlab.data.sources._http import default_cache_dir
    from factorlab.data.sources.edgar import DEFAULT_CONCEPTS, EXTENDED_CONCEPTS

    risk = risk_example()
    fields = [f for f in [*DEFAULT_CONCEPTS, *EXTENDED_CONCEPTS] if f != "public_float"]
    panel, info = risk.build_panel(start, end, tiingo_requests, refresh, fundamentals=fields,
                                   fiscal_period_of=FISCAL_PERIOD_OF, store_name="sp500_factor_panel")
    sessions = panel.index.get_level_values(0).unique().sort_values()
    store = default_cache_dir() / "examples" / f"sp500_sec_filing_columns_{start}_{sessions[-1]:%Y-%m-%d}.pkl"
    if store.exists() and not refresh:
        filings = pd.read_pickle(store)
    else:
        started = time.time()
        cik = info["cik"]["cik"].dropna().astype(str)
        ciks = {ticker: [code, *risk.PREDECESSOR_CIKS.get(ticker, [])] for ticker, code in cik.items()}
        client = EdgarClient(user_agent=risk.GENERIC_AGENT, max_age_days=1.0)
        filings = sec_filing_panel(client, ciks, sessions)
        filings.index = filings.index.set_names(list(panel.index.names))
        store.parent.mkdir(parents=True, exist_ok=True)
        filings.to_pickle(store)
        say(f"   SEC filings: earnings dates, report structure and red flags of {len(ciks)} companies "
            f"({time.time() - started:.0f}s)")
    panel = panel.drop(columns=[c for c in SEC_PANEL_COLUMNS if c in panel.columns]).join(filings.reindex(panel.index))
    return panel, info


def simulated_panel(n_dates: int = 900, n_assets: int = 80, seed: int = 1) -> Tuple[pd.DataFrame, Dict[str, Any], Any]:
    """A simulated market for `--offline`: one effect is planted, on gross profit over assets."""
    panel = simulate_equity_panel(n_dates=n_dates, n_assets=n_assets, seed=seed, premium=0.0006)
    dates = panel.index.get_level_values(0).unique()
    first = dates[min(380, n_dates // 2)]
    middle = dates[(dates.get_loc(first) + n_dates) // 2]
    return panel, {"first half": (first, middle), "second half": (middle + pd.Timedelta(days=1), None)}, first


def trading_costs(panel: pd.DataFrame, window: int = 63) -> pd.Series:
    """
    One-way cost of trading each stock on each day, in basis points: commission plus half the bid-ask spread.

    The half-spread is the largest of half a cent on the share price as traded, 1% of the stock's daily
    volatility over the last 63 days (spreads widen with volatility: 1.5 bp in normal times, 4 bp and more in
    March 2020) and 0.5 bp. Spread estimators on daily bars (EDGE, Corwin-Schultz) cannot resolve spreads this
    small: on this panel EDGE returns zero on 43% of the stock-days and more than 49 bp on a quarter of them. Market
    impact is left out: with one million dollars in 200 index members an order is a few thousand dollars.
    """
    ret = panel["ret"].unstack(level=1)
    vol = ret.rolling(window, min_periods=window // 3).std().shift(1)
    from_vol = (SPREAD_VOL_SHARE * vol * 1e4).stack(future_stack=True).reindex(panel.index)
    price = panel["close_unadj"] if "close_unadj" in panel.columns else panel["close"]
    from_tick = 0.5 * TICK / price.where(price > 0.0) * 1e4
    half = pd.concat([from_vol, from_tick], axis=1).max(axis=1).clip(SPREAD_FLOOR_BPS, SPREAD_CAP_BPS)
    half = half.fillna(half.groupby(level=0).transform("median")).fillna(SPREAD_CAP_BPS)
    return (half + COMMISSION_BPS).rename("cost_bps")


# ====================================================================================================================
# 2. The candidates
# ====================================================================================================================
def industry_principal_scores(panel: pd.DataFrame, horizon: int = COMBINATION_HOLDING, lookback: int = 21,
                              window: int = 756, min_obs: int = 252) -> pd.Series:
    """
    Principal portfolios on industries, as a score per stock.

    The assets are the industries (capitalization-weighted returns of the index members), the signal is each
    industry's return over the last `lookback` bars. `principal_portfolios` estimates, on the past only, how
    the momentum of every industry predicts the return of every other, and returns a position per industry;
    each stock gets the position of its industry.
    """
    dates, industry = panel.index.get_level_values(0), panel["industry"].astype(str)
    by_asset = panel.groupby(level=1, sort=False)
    weight = by_asset["mkt_cap"].shift(1).where(by_asset["in_universe"].shift(1).eq(True))
    weight = weight.where(panel["ret"].notna())
    earned = (weight * panel["ret"]).groupby([dates, industry]).sum(min_count=1).unstack()
    industry_return = earned / weight.groupby([dates, industry]).sum(min_count=1).unstack()
    signal = np.expm1(np.log1p(industry_return).rolling(lookback, min_periods=lookback).sum())
    positions = principal_portfolios(signal, industry_return, horizon=horizon, window=window, min_obs=min_obs)
    lookup = positions.stack(future_stack=True)
    values = lookup.reindex(pd.MultiIndex.from_arrays([dates, industry])).to_numpy()
    return pd.Series(values, index=panel.index, name="principal_industry_momentum")


def combined_candidates(panel: pd.DataFrame, factors: pd.DataFrame, returns: pd.Series, universe: pd.Series,
                        costs: Optional[pd.Series] = None,
                        min_train: int = 504, tree_refit: int = 252, tree_rounds: int = 200,
                        window: int = 756, n_rff: int = 64) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """The eight combinations of `COMBINATIONS`, and the weights the fitted ones used."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    out, details = {}, {}
    published = [name for name in PUBLISHED if name in factors.columns]
    survivors = [name for name in SURVIVORS if name in factors.columns]
    eff_costs = trading_costs(panel) if costs is None else costs
    out["combo_equal_weight"] = equal_weight_composite(factors[published], universe=universe)
    out["combo_post2005_survivors"] = equal_weight_composite(factors[survivors], universe=universe)
    out["combo_factor_momentum"], details["factor_momentum_signs"] = factor_momentum_composite(
        factors, returns, universe=universe, lookback=252, return_weights=True)
    out["combo_ridge"], details["ridge_weights"] = walk_forward_combination(
        factors, returns, horizon=COMBINATION_HOLDING, ridge=0.1, universe=universe, min_train=min_train,
        refit_every=21, return_weights=True)
    out["combo_cost_aware_sdf"], details["cost_sdf_weights"] = cost_aware_ridge_combination(
        factors, returns, cost_bps=eff_costs, horizon=COMBINATION_HOLDING, ridge=0.25, cost_aversion=1.0,
        prior_shrinkage=0.15, pc_momentum_weight=0.15, universe=universe, min_train=min_train,
        refit_every=21, return_weights=True)
    out["combo_nonlinear_rff_sdf"], details["rff_sdf_weights"] = random_feature_ridge_combination(
        factors, returns, cost_bps=eff_costs, horizon=COMBINATION_HOLDING, n_rff=n_rff, ridge=2.0,
        cost_aversion=1.0, universe=universe, min_train=min_train, refit_every=21, return_weights=True)
    trees = HistGradientBoostingRegressor(max_iter=tree_rounds, max_depth=3, learning_rate=0.05, min_samples_leaf=100,
                                          random_state=0)
    out["combo_boosted_trees"] = walk_forward_combination(
        factors, returns, horizon=COMBINATION_HOLDING, estimator=trees, universe=universe, min_train=min_train,
        refit_every=tree_refit, train_step=5)
    out["principal_industry_momentum"] = industry_principal_scores(panel, window=window, min_obs=min_train // 2)
    return pd.DataFrame(out, index=factors.index)[list(COMBINATIONS)], details


def run_zoo(panel: pd.DataFrame, start: Any, periods: Mapping[str, Tuple[Any, Any]], registry: Optional[TrialRegistry] = None,
            offline: bool = False, n_boot: Optional[int] = None, universe_name: str = "S&P 500 members, point in time",
            ) -> Tuple[FactorZooResult, Dict[str, Any]]:
    """Compute every factor and combination, trade them net of costs and judge them together."""
    started = time.time()
    universe = panel["in_universe"].where(lambda s: s.notna(), False).astype(bool)
    returns = panel["ret"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        factors = compute_equity_factors(panel, universe_col="in_universe", return_col="ret")
    say(f"   {factors.shape[1]} catalogue factors computed ({time.time() - started:.0f}s)")
    started = time.time()
    costs = trading_costs(panel)
    settings = dict(min_train=150, tree_refit=126, tree_rounds=40, window=300, n_rff=48) if offline else {}
    combos, details = combined_candidates(panel, factors, returns, universe, costs=costs, **settings)
    say(f"   {combos.shape[1]} combinations built, each on past data only ({time.time() - started:.0f}s)")
    started = time.time()
    cap = panel["mkt_cap"].groupby(level=1).shift(1).where(panel.groupby(level=1)["in_universe"].shift(1).eq(True))
    market = (cap * returns).groupby(level=0).sum() / cap.where(returns.notna()).groupby(level=0).sum()
    labels = equity_factor_table()[["theme", "origin"]]
    labels = pd.concat([labels, pd.DataFrame({"theme": "combination", "origin": "new"}, index=list(COMBINATIONS))])
    everything = factors.join(combos)
    discrete = [name for name, spec in EQUITY_FACTORS.items() if spec.discrete] + DISCRETE_COMBINATIONS
    result = evaluate_factor_zoo(
        everything, returns,
        signs={name: 1 for name in COMBINATIONS},
        holding_bars={**{name: EQUITY_FACTORS[name].holding_bars for name in factors.columns},
                      **{name: COMBINATION_HOLDING for name in COMBINATIONS}},
        discrete=discrete, universe=universe, cost_bps=costs, borrow_bps=BORROW_BPS, start=start, periods=periods,
        controls=[s for s in STYLES if s in factors.columns], market=market, registry=registry, labels=labels, fdr=FDR,
        n_boot=n_boot, trial_params={"universe": universe_name, "study": "equity_factor_zoo"},
    )
    say(f"   {len(result.table)} long-short portfolios traded net of costs and tested together ({time.time() - started:.0f}s)")
    member_costs = costs[universe & (costs.index.get_level_values(0) >= result.settings["start"])]
    details.update(costs=member_costs.describe(percentiles=[0.05, 0.5, 0.95]), factors=everything, market=market)
    return result, details


# ====================================================================================================================
# 3. The report
# ====================================================================================================================
def net_at_flat_cost(table: pd.DataFrame, cost_bps: float = 10.0) -> pd.Series:
    """Yearly net return if every trade cost `cost_bps` one way: a stress test of the cost model."""
    return table["ann_gross"] - table["ann_turnover"] * cost_bps / 1e4 - BORROW_BPS / 1e4


def print_report(result: FactorZooResult, details: Mapping[str, Any]) -> None:
    table, settings = result.table, result.settings
    say(f"\nTest window {settings['start']:%Y-%m-%d} to {settings['end']:%Y-%m-%d}: {settings['n_dates']} days, "
        f"{settings['years']:.1f} years.")
    cost = details["costs"]
    say(f"One-way cost per trade: median {cost['50%']:.1f} bp (5% of stock-days below {cost['5%']:.1f}, 5% above "
        f"{cost['95%']:.1f}); short side pays {BORROW_BPS:.0f} bp a year.")
    say(f"Trials in the registry: {settings['n_trials_registry']} (effectively {settings['n_effective']:.0f} independent). "
        f"The best of that many factors with no skill is expected to show a Sharpe ratio of "
        f"{settings['expected_max_sharpe']:.2f}.")
    say(f"A t-statistic of 3 needs a Sharpe ratio of {settings['sharpe_for_t3']:.2f} over this window. "
        f"p-values from {settings['n_boot']} bootstrap draws.")

    say("\nVerdicts (false discovery rate 10% across all trials)")
    counts = result.verdicts()
    by_origin = table.groupby(["origin", "verdict"]).size().unstack(fill_value=0).reindex(columns=VERDICTS, fill_value=0)
    for verdict in VERDICTS:
        parts = ", ".join(f"{int(by_origin.loc[o, verdict])} {o}" for o in by_origin.index if by_origin.loc[o, verdict])
        say(f"   {int(counts.get(verdict, 0)):3d}  {verdict}" + (f"  ({parts})" if parts else ""))

    say("\nAll candidates, best net Sharpe ratio first (returns in % a year, costs in bp)")
    say(f"   {'factor':<32}{'origin':<10}{'dir':>4}{'hold':>5}{'gross':>7}{'net':>7}{'SR net':>7}{'t':>6}{'t alpha':>8}"
        f"{'turnover':>9}{'b/even':>7}{'q':>7}{'p RW':>6}{'DSR':>6}{'up':>6}  verdict")
    for name, row in table.iterrows():
        say(f"   {name:<32}{row['origin']:<10}{int(row['sign']):>+4d}{int(row['holding_bars']):>5d}"
            f"{row['ann_gross'] * 100:>7.1f}{row['ann_net'] * 100:>7.1f}{row['net_sharpe']:>7.2f}{row['net_t']:>6.1f}"
            f"{row['alpha_t']:>8.1f}{row['ann_turnover']:>8.1f}x{row['breakeven_bps']:>7.0f}{row['q_bhy']:>7.2f}"
            f"{row['p_romano_wolf']:>6.2f}{row['dsr']:>6.2f}{row.get('positive_periods', ''):>6}  {row['verdict']}")

    periods = [c for c in result.by_period.columns if c != "all" and result.by_period[c].notna().any()]
    if periods:
        shown = table.index[: min(15, len(table))]
        say("\nNet Sharpe ratio by period, the fifteen best")
        say("   " + f"{'factor':<32}" + "".join(f"{p[:13]:>14}" for p in periods))
        for name in shown:
            say("   " + f"{name:<32}" + "".join(f"{result.by_period.loc[name, p]:>14.2f}" for p in periods))

    say("\nMedian by origin")
    groups = table.assign(net_10bp=net_at_flat_cost(table)).groupby("origin")
    summary = groups.agg(n=("net_sharpe", "size"), gross_sharpe=("gross_sharpe", "median"), net_sharpe=("net_sharpe", "median"),
                         share_positive=("ann_net", lambda x: float((x > 0).mean())),
                         share_positive_at_10bp=("net_10bp", lambda x: float((x > 0).mean())))
    for origin, row in summary.iterrows():
        say(f"   {origin:<10} {int(row['n']):3d} candidates: median Sharpe {row['gross_sharpe']:+.2f} gross, {row['net_sharpe']:+.2f} net; "
            f"{row['share_positive']:.0%} positive net, {row['share_positive_at_10bp']:.0%} if every trade cost 10 bp")

    weights = details.get("ridge_weights")
    if weights is not None and len(weights):
        last = weights.iloc[-1].sort_values()
        say("\nWhat the ridge combination leans on at the last refit (" + f"{weights.index[-1]:%Y-%m-%d}" + ")")
        say("   for:     " + ", ".join(f"{k} {v:+.3f}" for k, v in last.iloc[::-1].head(6).items()))
        say("   against: " + ", ".join(f"{k} {v:+.3f}" for k, v in last.head(6).items()))
    signs = details.get("factor_momentum_signs")
    if signs is not None and len(signs):
        catalogue = pd.Series({name: EQUITY_FACTORS[name].sign for name in signs.columns if name in EQUITY_FACTORS})
        live = signs.loc[signs.index >= settings["start"], catalogue.index]
        agree = float((np.sign(live) == catalogue).where(live != 0).stack().mean())
        say(f"\nFactor momentum went with the published direction of a factor on {agree:.0%} of the factor-days.")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="run on a simulated market (no network, half a minute)")
    parser.add_argument("--start", default=START, help="first price date (default %(default)s)")
    parser.add_argument("--end", default=None, help="last price date (default today)")
    parser.add_argument("--test-start", default=TEST_START, help="first day a factor return counts (default %(default)s)")
    parser.add_argument("--tiingo-requests", type=int, default=None, help="cap on Tiingo requests in this run (0: cache only)")
    parser.add_argument("--refresh", action="store_true", help="rebuild the panel even if today's copy is cached")
    parser.add_argument("--registry", default=None, metavar="DIR",
                        help="trial registry to log to and to judge against (default: a new one in memory)")
    parser.add_argument("--n-boot", type=int, default=None, help="bootstrap draws (default: sized from the number of trials)")
    parser.add_argument("--save", default=None, metavar="FILE", help="pickle the tables and the daily factor returns to FILE")
    parser.add_argument("--n-dates", type=int, default=900, help="offline: days simulated")
    parser.add_argument("--n-assets", type=int, default=80, help="offline: stocks simulated")
    parser.add_argument("--seed", type=int, default=1, help="offline: seed")
    args = parser.parse_args(argv)
    started = time.time()
    registry = TrialRegistry(args.registry) if args.registry else None

    if args.offline:
        panel, periods, first = simulated_panel(args.n_dates, args.n_assets, args.seed)
        say(f"Simulated market: {args.n_dates} days, {args.n_assets} stocks. One effect is planted: gross profit over "
            f"assets. The profitability factors should hold and momentum picks up part of it. Value ratios fail, because "
            f"the prices of the winners rise; the rest is noise.")
        result, details = run_zoo(panel, first, periods, registry, offline=True, n_boot=args.n_boot,
                                  universe_name="simulated market")
        info: Dict[str, Any] = {}
    else:
        say("Building the S&P 500 panel (cached once a day)")
        panel, info = build_research_panel(args.start, args.end, args.tiingo_requests, args.refresh)
        result, details = run_zoo(panel, pd.Timestamp(args.test_start), risk_example().PERIODS, registry, n_boot=args.n_boot)
    print_report(result, details)

    out = {"result": result, "table": result.table, "by_period": result.by_period, "settings": result.settings,
           "details": details, "info": info}
    if args.save:
        keep = {"table": result.table, "by_period": result.by_period, "settings": result.settings,
                "net_returns": result.net_returns, "gross_returns": result.gross_returns,
                "ridge_weights": details.get("ridge_weights"), "cost_sdf_weights": details.get("cost_sdf_weights"),
                "rff_sdf_weights": details.get("rff_sdf_weights"),
                "factor_momentum_signs": details.get("factor_momentum_signs"),
                "costs": details["costs"], "market": details["market"], "combinations": dict(COMBINATIONS)}
        with open(args.save, "wb") as handle:
            pickle.dump(keep, handle)
    say(f"\nDone in {time.time() - started:.0f}s")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
