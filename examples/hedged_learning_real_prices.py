"""
Teach the model what the portfolio earns: hedged labels and hedged portfolios on the S&P 500
============================================================================================
The 132 factors of `equity_factor_zoo_real_prices.py` and two models, a ridge regression refitted every month and
boosted trees refitted every year, on past data only. Two things are changed:

    label       the rank of the stock's return over the next 21 days     (what most studies train on)
                the same return with market and beta taken out, in units of the stock's own risk (`hedged_labels`)
    portfolio   rank weights, one dollar long and one short
                the same, each day's portfolio resized to a forecast volatility of 10% a year
                the same, with the exposures to market and beta taken out
                the same, with every stock measured in units of its specific risk (`hedged_portfolio_weights`)
                the same, built from the size of the scores instead of their ranks
                the same target every day, of which 5% of the gap is traded, instead of 21 overlapping cohorts

`design_ladder` climbs from the first portfolio to the last one step at a time and tests each step with a paired test
of the Sharpe ratio after costs, so that a gain is credited to the change that made it. The exposures, the specific
risks and the factor covariance are those of the library's risk model, fitted on the same panel.

An investor who cannot sell short holds only the first half of the list. The last table asks what the two labels do for
the top fifth of the stocks, against holding every member of the index in equal amounts.

What was fixed, and when. The settings of the trees, the horizon, the costs and the test window are those of the
factor zoo example, fixed before this study. The penalty of the ridge regression is 1.0 here and 0.1 there; the gain
is the same for 0.1, 1 and 10. The hedge (market and beta), the size of the scores and the trading speed were chosen
after seeing alternatives on this panel and on 195 portfolios of the Ken French library since 1966
(docs/hedged_learning.md lists what was tried). Every portfolio of this example is a trial: pass `--registry` to count
them.

Run:
    python examples/hedged_learning_real_prices.py                      # builds the panel (15 minutes when cold)
    python examples/hedged_learning_real_prices.py --panel panel.pkl    # a panel saved before (pickle or csv)
    python examples/hedged_learning_real_prices.py --offline            # simulated market, no network, a minute
    python examples/hedged_learning_real_prices.py --models ridge       # without the trees, which take longest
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

from factorlab.factors.analysis.net_of_cost import factor_portfolio_weights, net_portfolio_returns
from factorlab.factors.library.equity import compute_equity_factors, simulate_equity_panel
from factorlab.research.factor_combination import walk_forward_combination
from factorlab.research.hedged_learning import DesignLadder, design_ladder, hedged_labels
from factorlab.research.overfitting import TrialRegistry, sharpe_difference_test
from factorlab.risk.characteristics import style_characteristics
from factorlab.risk.factor_model import FactorRiskModel

HORIZON, LAG = 21, 1                  # bars predicted and held, and bars between the close of the score and the trade
HEDGE = ("market", "beta")
TARGET_VOL = 0.10
TRADE_RATE = 0.05                     # share of the gap to the target traded every day, in the last portfolio
LABELS = {"return rank": "rank of the return", "hedged label": "return without market and beta, in units of own risk"}
RISK_STYLES = ["size", "beta", "residual_volatility", "momentum", "reversal", "liquidity", "book_to_price", "earnings_yield",
               "leverage", "growth", "dividend_yield", "long_term_reversal", "profitability"]
FEW_STYLES = ["size", "beta", "residual_volatility", "momentum"]    # 80 simulated stocks cannot carry thirteen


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


# ====================================================================================================================
# 1. The risk model and the scores
# ====================================================================================================================
def fit_risk_model(panel: pd.DataFrame, styles: Sequence[str] = tuple(RISK_STYLES)) -> FactorRiskModel:
    """The library's risk model on the panel: market, industries and the styles the panel has the data for."""
    styles = style_characteristics(panel, styles=list(styles), universe_col="in_universe", return_col="ret")
    usable = [c for c in styles.columns if styles[c].notna().any()]
    frame = panel[["ret", "mkt_cap", "in_universe", "industry"]].join(styles[usable])
    return FactorRiskModel(style_factors=usable, industry_col="industry", weight_col="mkt_cap", universe_col="in_universe").fit(frame)


def model_scores(factors: pd.DataFrame, returns: pd.Series, labels: pd.Series, universe: pd.Series, models: Sequence[str],
                 min_train: int = 504, tree_refit: int = 252, tree_rounds: int = 200) -> Dict[str, Dict[str, pd.Series]]:
    """``{model: {label: score}}``, every score made on past data only."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    trees = HistGradientBoostingRegressor(max_iter=tree_rounds, max_depth=3, learning_rate=0.05, min_samples_leaf=100, random_state=0)
    settings = {"ridge": dict(ridge=1.0, refit_every=21), "trees": dict(estimator=trees, refit_every=tree_refit, train_step=5)}
    out: Dict[str, Dict[str, pd.Series]] = {}
    for model in models:
        started = time.time()
        common = dict(horizon=HORIZON, lag=LAG, universe=universe, min_train=min_train, **settings[model])
        out[model] = {"return rank": walk_forward_combination(factors, returns, **common),
                      "hedged label": walk_forward_combination(factors, returns, target=labels, **common)}
        say(f"   {model}: two labels learned ({time.time() - started:.0f}s)")
    return out


# ====================================================================================================================
# 2. The investor who cannot sell short
# ====================================================================================================================
def top_fifth(scores: Mapping[str, pd.Series], returns: pd.Series, universe: pd.Series, costs: Any,
              start: Any) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """The top fifth of each score, bought and held, against all members in equal amounts. Costs are paid by both."""
    inside = universe.astype("float64").where(universe)
    trading = dict(cost_bps=costs, holding_period=HORIZON, lag=LAG)
    even = inside.unstack()
    even = even.div(even.sum(axis=1), axis=0)
    index = net_portfolio_returns(even, returns, **trading)["net_series"]
    active, rows = {}, []
    for name, score in scores.items():
        weights = factor_portfolio_weights(score.where(universe), quantiles=5, long_only=True)
        res = net_portfolio_returns(weights, returns, **trading)
        series = (res["net_series"] - index).loc[pd.Timestamp(start):].dropna()
        active[name] = series
        risk = float(series.std(ddof=1) * np.sqrt(252))
        rows.append({"label": name, "active_return": float(series.mean() * 252), "tracking_error": risk,
                     "information_ratio": float(series.mean() * 252 / risk) if risk > 0 else np.nan,
                     "ann_turnover": float(res["turnover_series"].reindex(series.index).mean() * 252)})
    return pd.DataFrame(rows).set_index("label"), active


# ====================================================================================================================
# 3. The report
# ====================================================================================================================
def print_ladder(model: str, ladder: DesignLadder) -> None:
    any_series = next(iter(ladder.returns.values()))
    say(f"\n{model.upper()}   {any_series.index[0]:%Y-%m-%d} to {any_series.index[-1]:%Y-%m-%d}, {len(any_series)} days")
    middle = any_series.index[len(any_series) // 2]
    say(f"   {'':<30}{'Sharpe':>14}{'after':>13}{'':>37}{'after costs, from':>24}")
    say(f"   {'label':<14}{'portfolio':<16}{'before costs':>14}{'costs':>13}{'return':>9}{'risk':>8}{'turnover':>10}{'exposure':>10}"
        f"{'start':>12}{format(middle, '%Y-%m-%d'):>12}")
    for (score, rung), row in ladder.table.iterrows():
        series = ladder.returns[(score, rung)]
        halves = [part.mean() / part.std() * np.sqrt(252) for part in (series[series.index < middle], series[series.index >= middle])]
        say(f"   {score:<14}{rung:<16}{row['gross_sharpe']:>14.2f}{row['net_sharpe']:>13.2f}{row['ann_net']:>9.1%}{row['ann_vol']:>8.1%}"
            f"{row['ann_turnover']:>9.0f}x{row['gross_exposure']:>9.1f}x{halves[0]:>12.2f}{halves[1]:>12.2f}")
    say("   what each step changes in the Sharpe ratio after costs (paired test)")
    for _, row in ladder.steps.iterrows():
        what = {"portfolio": f"{row['score']}: {row['what']}", "score": f"{row['portfolio']}: {row['what']}",
                "whole": f"all together: {row['score']}, {row['portfolio']} against {row['against']}"}[row["kind"]]
        say(f"   {row['difference']:>+7.2f}  (standard error {row['std_error']:.2f}, p {row['p_value']:.3f})  {what}")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    zoo = neighbour("equity_factor_zoo_real_prices")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="run on a simulated market (no network, a minute)")
    parser.add_argument("--panel", default=None, metavar="FILE", help="a panel saved before (pickle or csv) instead of building one")
    parser.add_argument("--test-start", default=zoo.TEST_START, help="first day a return counts (default %(default)s)")
    parser.add_argument("--models", nargs="+", choices=["ridge", "trees"], default=["ridge", "trees"])
    parser.add_argument("--registry", default=None, metavar="DIR", help="trial registry to log to (default: a new one in memory)")
    parser.add_argument("--save", default=None, metavar="FILE", help="pickle the tables and the daily returns to FILE")
    parser.add_argument("--n-dates", type=int, default=900, help="offline: days simulated")
    parser.add_argument("--n-assets", type=int, default=80, help="offline: stocks simulated")
    parser.add_argument("--seed", type=int, default=1, help="offline: seed")
    args = parser.parse_args(argv)
    started = time.time()
    registry = TrialRegistry(args.registry) if args.registry else TrialRegistry()

    settings: Dict[str, Any] = {}
    risk_styles = FEW_STYLES if args.offline else RISK_STYLES
    if args.offline:
        panel = simulate_equity_panel(n_dates=args.n_dates, n_assets=args.n_assets, seed=args.seed, premium=0.0006)
        dates = panel.index.get_level_values(0).unique()
        start = dates[min(380, len(dates) // 2)]
        settings = dict(min_train=150, tree_refit=126, tree_rounds=40)
        say(f"Simulated market: {args.n_dates} days, {args.n_assets} stocks, one effect planted on gross profit over assets.")
    else:
        if args.panel:
            panel = neighbour("short_selling_factors_real_prices").read_panel(args.panel)
        else:
            say("Building the S&P 500 panel (cached once a day)")
            panel, _ = zoo.build_research_panel()
        start = pd.Timestamp(args.test_start)
    universe = panel["in_universe"].where(panel["in_universe"].notna(), False).astype(bool)
    returns, costs = panel["ret"], zoo.trading_costs(panel)

    clock = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        risk_model = fit_risk_model(panel, risk_styles)
        say(f"   risk model: {len(risk_model.factors_)} factors ({time.time() - clock:.0f}s)")
        clock = time.time()
        factors = compute_equity_factors(panel, universe_col="in_universe", return_col="ret")
    say(f"   {factors.shape[1]} catalogue factors ({time.time() - clock:.0f}s)")
    labels = hedged_labels(returns, risk_model, horizon=HORIZON, lag=LAG, hedge=HEDGE, universe=universe)
    scores = model_scores(factors, returns, labels, universe, args.models, **settings)
    del factors

    # stock-days without a cost estimate are charged the panel median: said once here, not by every portfolio
    warnings.filterwarnings("ignore", message="net_portfolio_returns: .* have no cost data", category=RuntimeWarning)
    say(f"   {int((costs.isna() & universe).sum()):,} stock-days of members have no cost estimate and are charged the median of the panel")
    ladders, long_only = {}, {}
    for model, by_label in scores.items():
        ladders[model] = design_ladder(
            {name: score for name, score in by_label.items()}, returns, risk_model, hedge=HEDGE, cost_bps=costs,
            borrow_bps=zoo.BORROW_BPS, holding_period=HORIZON, lag=LAG, target_vol=TARGET_VOL, universe=universe, start=start,
            trade_rate=TRADE_RATE)
        for (label, rung), series in ladders[model].returns.items():
            registry.log(series, name=f"{model} | {label} | {rung}", params={"study": "hedged_learning", "model": model, "label": label,
                                                                            "portfolio": rung, "hedge": list(HEDGE)})
        long_only[model] = top_fifth(by_label, returns, universe, costs, start)
        for label, series in long_only[model][1].items():
            registry.log(series, name=f"{model} | {label} | top fifth", params={"study": "hedged_learning", "model": model, "label": label,
                                                                               "portfolio": "top fifth against all members"})

    say(f"\nTwo labels: {'; '.join(f'{k} = {v}' for k, v in LABELS.items())}.")
    for model, ladder in ladders.items():
        print_ladder(model, ladder)
    say("\nWITHOUT SHORT SALES   top fifth against all members in equal amounts, both after costs")
    say(f"   {'model':<8}{'label':<14}{'a year':>8}{'tracking error':>16}{'ratio':>8}{'turnover':>10}")
    for model, (table, active) in long_only.items():
        for label, row in table.iterrows():
            say(f"   {model:<8}{label:<14}{row['active_return']:>+8.1%}{row['tracking_error']:>16.1%}{row['information_ratio']:>8.2f}{row['ann_turnover']:>9.0f}x")
        test = sharpe_difference_test(active["hedged label"], active["return rank"])
        say(f"   {'':<8}the hedged label changes the ratio by {test['difference']:+.2f} (standard error {test['std_error']:.2f}, p {test['p_value']:.3f})")
    say(f"\nTrials logged: {len(registry)}. Done in {time.time() - started:.0f}s")

    out = {"ladders": ladders, "long_only": long_only, "registry": registry, "start": start, "risk_model": risk_model}
    if args.save:
        with open(args.save, "wb") as handle:
            pickle.dump({"tables": {m: l.table for m, l in ladders.items()}, "steps": {m: l.steps for m, l in ladders.items()},
                         "returns": {m: l.returns for m, l in ladders.items()}, "long_only": long_only}, handle)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
