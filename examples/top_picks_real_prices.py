"""
A short list of stocks to buy: which score makes the best one, and is it more than a list of risky stocks?
==========================================================================================================
For an investor who only buys and holds 10 or 20 stocks of the S&P 500. The 132 factors and the risk model are those of
`hedged_learning_real_prices.py`, the model is the same ridge regression refitted every month on past data, and four
scores are compared that differ in what the model was taught:

    return rank, 1 month      the rank of the stock's return over the next 21 days     (what most studies train on)
    hedged, 1 month           that return with market and beta taken out, in units of the stock's own risk
    hedged, 1 to 6 months     the average of three such models for 21, 63 and 126 days, averaged over the last 21 days
                              (`multi_horizon_scores`)
    top fifth, 1 month        1 for the fifth of the stocks with the best returns, 0 for the others: a model that learns the
                              top of the list only

A list is read every five days. A stock is sold when it has fallen into the lower half of the ranking, and the money buys
the best stock not yet held (`buy_only_list`). `compare_picks` runs the rule on random halves of the index, so that the
result depends less on ten names, and compares every list with what stocks of the same beta and specific volatility earned,
with what stocks of the same industry and styles earned, with the index, and with lists sorted on beta and on volatility
alone. A year of a high-beta list in a rising market is not skill.

Run:
    python examples/top_picks_real_prices.py                      # builds the panel (15 minutes when cold)
    python examples/top_picks_real_prices.py --panel panel.pkl    # a panel saved before (pickle or csv)
    python examples/top_picks_real_prices.py --offline            # simulated market, no network, half a minute
    python examples/top_picks_real_prices.py --cost-bps 50        # what a small account pays with a currency exchange

What it shows on real prices, and what it does not, is in docs/top_picks.md. It is research, not advice.
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from factorlab.factors.library.equity import compute_equity_factors, simulate_equity_panel
from factorlab.research import TrialRegistry, buy_only_list, compare_picks, hedged_labels, multi_horizon_scores, walk_forward_combination

HORIZONS, LAG, RIDGE = (21, 63, 126), 1, 1.0
SIZES, EXIT_SHARE, REVIEW_EVERY = (10, 20), 0.5, 5


def say(*parts: Any) -> None:
    print(*parts, flush=True)


def neighbour(name: str) -> Any:
    """Another example of this folder, loaded once."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def top_label(labels: pd.Series, share: float = 0.2) -> pd.Series:
    """1 for the best ``share`` of the labels of each day and 0 for the rest, less the mean of the day."""
    rank = labels.groupby(level=0).rank(pct=True)
    top = (rank > 1.0 - share).astype("float64").where(labels.notna())
    out = top - top.groupby(level=0).transform("mean")
    out.attrs.update(labels.attrs)                                  # the horizon, which the fit checks
    return out


def index_return(panel: pd.DataFrame, universe: pd.Series) -> pd.Series:
    """The members weighted by their market value of the day before."""
    size = panel["mkt_cap"].where(universe & (panel["mkt_cap"] > 0.0)).unstack().shift(1)
    returns = panel["ret"].unstack()
    size = size.where(returns.notna())
    return ((size * returns).sum(axis=1) / size.sum(axis=1)).rename("index")


def make_scores(factors: pd.DataFrame, returns: pd.Series, risk_model: Any, universe: pd.Series, horizons: Sequence[int] = HORIZONS,
                min_train: int = 504) -> Dict[str, pd.Series]:
    """The four scores, each made on past data only."""
    fit = dict(ridge=RIDGE, min_train=min_train)
    common = dict(horizon=horizons[0], lag=LAG, universe=universe, **fit)
    clock = time.time()
    # units: all stocks alike, as in a list of equal positions, so that the top fifth is that of the plain hedged return
    plain = hedged_labels(returns, risk_model, horizon=horizons[0], lag=LAG, universe=universe, specific_risk=False)
    out = {"return rank, 1 month": walk_forward_combination(factors, returns, **common)}
    average, parts = multi_horizon_scores(factors, returns, risk_model, horizons=horizons, lag=LAG, universe=universe, return_parts=True, **fit)
    out["hedged, 1 month"], out["hedged, 1 to 6 months"] = parts[horizons[0]], average
    out["top fifth, 1 month"] = walk_forward_combination(factors, returns, target=top_label(plain), **common)
    say(f"   four scores learned ({time.time() - clock:.0f}s)")
    return out


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    zoo, hedged = neighbour("equity_factor_zoo_real_prices"), neighbour("hedged_learning_real_prices")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="run on a simulated market (no network, half a minute)")
    parser.add_argument("--panel", default=None, metavar="FILE", help="a panel saved before (pickle or csv) instead of building one")
    parser.add_argument("--test-start", default=zoo.TEST_START, help="first day the lists may be read (default %(default)s)")
    parser.add_argument("--cost-bps", type=float, default=20.0, help="cost of a trade in basis points of its value (default %(default)s)")
    parser.add_argument("--registry", default=None, metavar="DIR", help="trial registry to log to (default: a new one in memory)")
    parser.add_argument("--save", default=None, metavar="FILE", help="pickle the tables, the daily returns and the last list to FILE")
    parser.add_argument("--n-dates", type=int, default=900, help="offline: days simulated")
    parser.add_argument("--n-assets", type=int, default=120, help="offline: stocks simulated")
    parser.add_argument("--seed", type=int, default=1, help="offline: seed")
    args = parser.parse_args(argv)
    started = time.time()
    registry = TrialRegistry(args.registry) if args.registry else TrialRegistry()

    sizes, horizons, settings, styles = SIZES, HORIZONS, {}, hedged.RISK_STYLES
    if args.offline:
        panel = simulate_equity_panel(n_dates=args.n_dates, n_assets=args.n_assets, seed=args.seed, premium=0.0006)
        dates = panel.index.get_level_values(0).unique()
        start, sizes, horizons, settings, styles = dates[len(dates) // 2], (5, 10), (5, 21), dict(min_train=150), hedged.FEW_STYLES
        say(f"Simulated market: {args.n_dates} days, {args.n_assets} stocks, one effect planted on gross profit over assets.")
    else:
        if args.panel:
            panel = neighbour("short_selling_factors_real_prices").read_panel(args.panel)
        else:
            say("Building the S&P 500 panel (cached once a day)")
            panel, _ = zoo.build_research_panel()
        start = pd.Timestamp(args.test_start)
    universe = panel["in_universe"].where(panel["in_universe"].notna(), False).astype(bool)
    returns, index = panel["ret"], index_return(panel, universe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        risk_model = hedged.fit_risk_model(panel, styles)
        factors = compute_equity_factors(panel, universe_col="in_universe", return_col="ret")
    say(f"   risk model and {factors.shape[1]} factors ({time.time() - started:.0f}s)")
    del panel
    scores = make_scores(factors, returns, risk_model, universe, horizons, **settings)
    del factors

    result = compare_picks(scores, returns, risk_model, n=sizes, exit_share=EXIT_SHARE, review_every=REVIEW_EVERY, lag=LAG, cost_bps=args.cost_bps,
                           universe=universe, start=start, benchmark=index, registry=registry)
    days = next(iter(result.returns.values())).index
    say(f"\nLISTS OF {' AND '.join(map(str, sizes))} STOCKS   {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}, a year, {args.cost_bps:g} bp a trade")
    say(f"   {'':<34}{'above the':>15}{'above the':>15}{'of which':>10}{'same beta':>14}{'first':>8}{'second':>8}{'same industry':>15}{'':>7}{'traded':>8}")
    say(f"   {'score':<30}{'n':>4}{'average':>15}{'index':>15}{'risk':>10}{'and volatility':>15}{'half':>7}{'half':>8}{'and styles':>15}{'beta':>7}{'a year':>8}")
    for (score, size), row in result.table.iterrows():
        say(f"   {score:<30}{size:>4}{row['active_net']:>+8.1%} ({row['active_std_error']:.1%}){row['above_benchmark']:>+8.1%} ({row['benchmark_std_error']:.1%}){row['style']:>+10.1%}"
            f"{row['selection_net']:>+8.1%} ({row['std_error']:.1%}){row['first_half']:>+8.1%}{row['second_half']:>+8.1%}"
            f"{row['specific_net']:>+8.1%} ({row['specific_std_error']:.1%}){row['beta']:>7.2f}{row['turnover']:>7.1f}x")
    say("   (standard errors in brackets; 'of which risk': what stocks of the same beta and volatility earned above the average stock)")
    say("   the five stocks that added most, a year")
    for (score, size), row in result.table.iterrows():
        say(f"   {score:<30}{size:>4}{row['five_best']:>+10.1%}  {row['names']}")
    say(f"   against '{next(iter(scores))}' with the same rule, after costs (standard error)")
    for _, row in result.against.iterrows():
        say(f"   {row['score']:<30}{row['n']:>4}   return {row['net']:>+6.1%} ({row['net_std_error']:.1%})   same beta and volatility {row['selection_net']:>+6.1%} ({row['selection_std_error']:.1%})"
            f"   same industry and styles {row['specific_net']:>+6.1%} ({row['specific_std_error']:.1%})")

    best = "hedged, 1 to 6 months"
    now = buy_only_list(scores[best], returns, n=sizes[-1], exit_share=EXIT_SHARE, review_every=REVIEW_EVERY, lag=LAG, cost_bps=args.cost_bps,
                        universe=universe, start=start)
    held = now.weights.iloc[-1].loc[lambda w: w > 0.0].sort_values(ascending=False)
    rank = scores[best].where(universe).xs(scores[best].last_valid_index()[0]).rank(ascending=False)
    say(f"\nONE LIST ON ALL STOCKS, '{best}', held on {now.weights.index[-1]:%Y-%m-%d}: weight and rank today")
    say("   " + ", ".join(f"{name} {weight:.0%} ({rank.get(name, float('nan')):.0f})" for name, weight in held.items()))
    say(f"   {int((now.trades['change'] < 0.0).sum())} sales since {now.weights.index[0]:%Y-%m-%d}, one for every {now.holding_bars / 252:.1f} years that a position was held")
    say(f"\nTO HOLD IT   {'return':>46}{'volatility':>12}{'deepest fall':>14}{'behind the average':>20}")
    average = next(iter(result.returns.values()))["average"]
    for label, r in (("the average member", average), ("the index", index), ("the list of all stocks", now.returns["net"]),
                     *((f"{best}, {size} stocks (lists of halves)", result.returns[(best, size)]["net"]) for size in sizes)):
        r = r.reindex(average.index).fillna(0.0)
        value, against = (1.0 + r).cumprod(), (1.0 + r).cumprod() / (1.0 + average).cumprod()
        say(f"   {label:<51}{252 * r.mean():>5.1%}{252 ** 0.5 * r.std():>12.0%}{(value / value.cummax() - 1.0).min():>14.0%}"
            f"{(against / against.cummax() - 1.0).min():>20.0%}")
    say(f"\nTrials logged: {len(registry)}. Done in {time.time() - started:.0f}s")
    out = {"comparison": result, "list": now, "index": index, "registry": registry, "start": start}
    if args.save:
        with open(args.save, "wb") as handle:
            pickle.dump({"table": result.table, "against": result.against, "returns": result.returns, "list": now, "index": index}, handle)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
