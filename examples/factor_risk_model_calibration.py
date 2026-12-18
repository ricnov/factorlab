"""
Is the factor risk model calibrated, and does the optimizer keep its risk budget?
    examples/factor_risk_model_calibration.py

Real returns never show the true covariance matrix. This example simulates a market where it is known
(`simulate_factor_panel`: a market factor, industries, styles, stock-specific risk that is larger for small
stocks, fat tails) and whose volatility doubles for a quarter of the test period, and answers two questions.

1. Scorecard. Four covariance forecasts are scored out of sample with `compare_risk_models`: the
   `FactorRiskModel` (also with a faster regime adjustment, and without the market factor's own volatility
   forecast), and the sample, Ledoit-Wolf and QIS (nonlinear shrinkage) covariances of a rolling
   window. A bias statistic of 1 means predicted and realised risk agree; above 1 the risk was
   under-predicted. Random long-short portfolios are the average case. The minimum-variance portfolio is
   the hard one, because an optimizer goes where the forecast is too low. The statistic is shown for the
   whole test period and for its three parts (before, during and after the shock), because a figure pooled
   over a shock can hide errors that offset each other.

2. Backtest. The same signal (information coefficient 0.05 on the next day's specific return) is traded
   daily against a capitalization-weighted benchmark by `ConstrainedMeanVarianceOptimizer` with a 4%
   tracking-error limit, industries within 2% and names within 3% of the benchmark and a 10% daily
   turnover cap, once with the factor risk model and once with a Ledoit-Wolf covariance of the rolling
   window. "True" figures use the covariance and the value of the signal that the simulation implies, so
   they carry no sampling noise; one year of realised returns does.

Run:  python examples/factor_risk_model_calibration.py [n_dates] [n_assets] [seed] [window]

Result of the default run (760 days, 150 stocks, seed 1, 504-day window; about 100 seconds):

    1. Scorecard: one-day-ahead forecasts on 255 dates. Bias statistic: 1.00 is calibrated, above 1 the risk was under-predicted.
       Periods: calm (101 dates), volatility shock (64), after the shock (90).

                                       random long-short portfolios    minimum-variance portfolio        whole test period
                                           all   calm  shock  after       all   calm  shock  after     min-var vol  Mahalanobis
    factor model                          0.98   1.01   1.15   0.79      1.10   0.98   1.43   0.95           21.5%         0.97
    factor model, 10-day regime           1.00   1.01   1.06   0.92      1.10   0.98   1.42   0.96           21.6%         1.00
    factor model, own market variance     0.98   1.01   1.15   0.79      0.95   0.97   1.15   0.75           21.3%         0.96
    sample                                1.23   1.01   1.82   0.87      1.86   1.46   2.90   1.24           26.7%         2.34
    Ledoit-Wolf                           1.22   1.01   1.80   0.86      1.73   1.38   2.67   1.15           24.5%         1.90
    QIS shrinkage                         1.22   1.00   1.81   0.86      1.61   1.28   2.48   1.10           23.7%         1.58

    2. Backtest: 255 trading days, daily rebalancing, tracking-error (TE) limit 4%, industries within 2%
       and names within 3% of the benchmark, one-way turnover cap 10% per day.

                                          true tracking error         realised         expected    expected
                                          all   calm  shock  after          TE    active return          IR
    factor risk model                    4.0%   4.1%   4.8%   3.2%        3.9%            12.1%        3.03
    factor risk model, 10-day regime     4.1%   4.1%   4.5%   3.7%        4.0%            12.2%        3.00
    Ledoit-Wolf covariance               5.1%   4.1%   7.6%   3.6%        4.8%            13.0%        2.56

What it shows:

- Calm market. Every forecast is calibrated on random portfolios. Only the factor model is calibrated on
  the minimum-variance portfolio (0.98); the rolling windows under-predict its risk by 28% to 46%, because
  a 150 x 150 matrix estimated from 504 days is too optimistic about the portfolio that is optimized on it
  (for the sample covariance theory gives 1 / (1 - 150/504) = 1.42). The factor model's minimum-variance
  portfolio is also the least risky: 21% to 22% against 24% to 27%.
- Shock, long-short portfolios. Every forecast is too low. The factor model adapts within weeks and
  under-predicts by 15%; the rolling windows hardly move and under-predict by 80%. After the shock the
  factor model stays too high for a while (0.79). Its 0.98 for the whole period is the average of the two
  errors, not a sign that it was right throughout. The faster reaction comes from the exponential weights
  and the regime adjustment, not from the factor structure.
- `regime_half_life` is the lever for them. With 10 days instead of the default 21 the bias statistic is
  1.06 in the shock and 0.92 after it, at no visible cost in the calm period; with 42 days, the default
  until December 2026, it is 1.25 and 0.69. This shock is a clean step in the level of every volatility,
  the case the adjustment is built for. Real volatility moves less cleanly: on real S&P 500 prices 10 days
  loses accuracy at a one-month horizon in calm periods, which is why the default is 21 and not 10
  (`examples/factor_risk_model_real_prices.py`).
- The market factor is this market's hard case. Its variance is a GARCH forecast made from the market
  factor's own returns (`market_vol`, the default since December 2026), not the estimate that takes the
  regime adjustment. The minimum-variance portfolio is fully invested and shows it: 1.43 in the shock and
  0.95 after it, against 1.15 and 0.75 for the model with the market factor's own variance (third row,
  `market_vol=None`), and the half-life of the regime adjustment no longer moves it. Here the volatility
  is constant until the day it doubles, so the estimates made before the shock find no clustering (a
  weight near zero on the latest squared return): the forecast follows the step late and leaves it
  sooner. Over 12 seeds the two models read 1.52 and 1.20 in the shock and 0.92 and 0.77 after it. On a
  market that clusters as real ones do (`simulate_factor_panel(market_garch=(0.12, 0.84))`, the same
  shock) they read 1.25 and 1.19, then 0.95 and 0.75, and on real S&P 500 prices the forecast is the
  better one in both crashes of the sample (`examples/factor_risk_model_real_prices.py`).
- Backtest. In the calm period all three portfolios run at the limit (4.1%): the signal and the limits
  shape the portfolio, the choice of covariance matters little. In the shock the Ledoit-Wolf portfolio
  runs at 7.6%, the factor model at 4.8%, or 4.5% with the faster regime adjustment. After the shock the
  default model leaves risk budget unused (3.2%).
- Speed. A rebalance takes about 40 ms with the factor form of the risk and about 250 ms with the dense
  covariance.

The simulated returns follow a factor structure with the very factors the model is given. The example
therefore checks the estimation, not whether those factors describe real stocks.
"""

import sys
import time
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from factorlab.backtesting import BacktestEngine
from factorlab.backtesting.cpcv import PrecomputedPipeline
from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
from factorlab.risk import FactorRiskModel, RollingCovariance, compare_risk_models, simulate_factor_panel
from factorlab.strategy.strategy import Strategy

ANN, IC = 252, 0.05
TRACKING_ERROR, GROUP_LIMIT, ACTIVE_LIMIT, TURNOVER_CAP = 0.04, 0.02, 0.03, 0.10
FAST_REGIME = 10.0          # half-life, in days, of a faster volatility regime adjustment (the default is 21)
FAST = f"{FAST_REGIME:.0f}-day regime"
OWN_MARKET = "factor model, own market variance"   # market_vol=None, the default until December 2026
PERIODS = ("all", "calm", "shock", "after")
TESTS = {"random_long_short": "random L/S", "min_variance": "min-var"}


def make_market(n_dates: int, n_assets: int, seed: int, window: int):
    """The volatility shock (twice the usual level) starts two fifths into the test period and lasts a quarter of it."""
    test = n_dates - window
    panel, truth = simulate_factor_panel(
        n_dates=n_dates, n_assets=n_assets, n_industries=8, n_styles=4, seed=seed,
        regime=(window + 2 * test // 5, test // 4, 2.0), t_dof=5, ic=IC,
    )
    styles = [c for c in panel.columns if c.startswith("style")]
    return panel, truth, styles


def split_test_period(truth: dict, window: int) -> dict:
    """First and last bar of each part of the test period: the bars whose returns are forecast and traded."""
    scale = truth["vol_scale"].to_numpy()
    shock, last = np.flatnonzero(scale > 1.0), len(scale) - 1
    return {"all": (window + 1, last), "calm": (window + 1, shock[0] - 1),
            "shock": (shock[0], shock[-1]), "after": (shock[-1] + 1, last)}


def scorecard(panel: pd.DataFrame, truth: dict, factor_models: dict, window: int) -> pd.DataFrame:
    """Bias statistics by model, test portfolio and period. `.attrs` holds the precision tests and the dates per period."""
    returns, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    dates = returns.index
    models = {
        **factor_models,
        "sample": RollingCovariance(returns, "covariance", window=window),
        "Ledoit-Wolf": RollingCovariance(returns, "ledoit_wolf", window=window),
        "QIS shrinkage": RollingCovariance(returns, "qis_covariance", window=window),
    }
    bias, n_dates, precision = {}, {}, None
    for period, (first, last) in split_test_period(truth, window).items():
        # the forecast that is scored on the return of bar t is made at the close of bar t - 1
        table = compare_risk_models(models, returns, start=dates[first - 1], end=dates[last - 1], caps=caps, n_random=50)
        bias[period] = table["bias"].unstack("test")[list(TESTS)].rename(columns=TESTS)
        n_dates[period] = int(table.attrs["precision"]["n_dates"].iloc[0])
        if period == "all":
            precision = table.attrs["precision"][["min_variance_realized_vol", "mahalanobis_mean"]]
    card = pd.concat(bias, axis=1).swaplevel(axis=1)
    card = card.reindex(index=list(models), columns=pd.MultiIndex.from_product([list(TESTS.values()), PERIODS]))
    card.attrs["n_dates"] = n_dates
    card.attrs["precision"] = precision.reindex(list(models)).rename(
        columns={"min_variance_realized_vol": "min-var realised vol", "mahalanobis_mean": "Mahalanobis mean"})
    return card


def true_covariance(truth: dict, caps: pd.DataFrame, t: int) -> np.ndarray:
    """Covariance of the returns of bar t + 1 that the simulation implies, given what is known at bar t."""
    exposures, factor_cov = truth["exposures"][t], truth["factor_cov"].to_numpy()
    inds = [i for i, name in enumerate(truth["factors"]) if name.startswith("IND")]
    share = exposures[:, inds].T @ caps.iloc[t].to_numpy()          # the simulator removes the cap-weighted
    demean = np.eye(len(factor_cov))                                # mean of the industry factor returns
    demean[np.ix_(inds, inds)] -= np.outer(np.ones(len(inds)), share / share.sum())
    cov = exposures @ demean @ factor_cov @ demean.T @ exposures.T + np.diag(truth["specific_vol"].to_numpy() ** 2)
    return float(truth["vol_scale"].iloc[t + 1]) ** 2 * cov


def backtest(panel: pd.DataFrame, truth: dict, window: int, model: Optional[FactorRiskModel] = None) -> dict:
    """Trade the signal with the risk forecast of `model`, or of a rolling Ledoit-Wolf covariance without one."""
    caps = panel["mkt_cap"].unstack()
    benchmark = caps.div(caps.sum(axis=1), axis=0)
    risk = dict(risk_estimator="ledoit_wolf", ann_factor=ANN) if model is None else dict(risk_model=model)
    optimizer = ConstrainedMeanVarianceOptimizer(
        benchmark=benchmark, tracking_error=TRACKING_ERROR, groups=panel["industry"],
        group_bounds={"*": (-GROUP_LIMIT, GROUP_LIMIT)}, max_turnover=TURNOVER_CAP, ic=IC,
        fully_invested=True, max_active_weight=ACTIVE_LIMIT, risk_aversion=1.0, window_size=window, **risk,
    )
    strategy = Strategy("active", PrecomputedPipeline(panel), optimizer, rebal_freq="d")
    engine = BacktestEngine(strategy, panel, verbose=False, ann_factor=ANN)
    started = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = engine.run_backtest()
    seconds = time.time() - started

    returns, signal = panel["ret"].unstack(), panel["signal"].unstack()
    dates = returns.index
    days = res["target_weights"].index[1:]                           # the first rebalance only builds the portfolio
    held = (benchmark.shift(1) * returns).sum(axis=1)
    active = (res["returns"] - held.reindex(res["returns"].index)).reindex(days)
    specific_vol, scale = truth["specific_vol"].to_numpy(), truth["vol_scale"]
    true_var, expected = [], []
    for day in days:
        t = dates.get_loc(day) - 1                                   # the trade of `day` is decided on the bar before
        tilt = (res["target_weights"].loc[day] - benchmark.iloc[t]).to_numpy()
        true_var.append(float(tilt @ true_covariance(truth, caps, t) @ tilt))
        # what the signal is worth: E[specific return | signal] = IC x specific volatility x signal
        expected.append(float(tilt @ (IC * specific_vol * float(scale.loc[day]) * signal.iloc[t].to_numpy())))
    true_var, expected, bars = np.asarray(true_var), np.asarray(expected), dates.get_indexer(days)
    out = {}
    for period, (first, last) in split_test_period(truth, window).items():
        inside = (bars >= first) & (bars <= last)
        out[f"true TE {period}"] = float(np.sqrt(true_var[inside].mean() * ANN)) if inside.any() else np.nan
    out.update({
        "realised TE": float(active.std() * np.sqrt(ANN)),
        "expected active return": float(expected.mean() * ANN),
        "expected IR": float(expected.mean() * ANN / out["true TE all"]),
        "realised active return": float(active.mean() * ANN),
        "turnover per day": float(res["turnover"].reindex(days).mean() / 2.0),
        "relaxed": len(res["optimizer_warnings"]),
        "failed": len(res["rebalance_failures"]),
        "days": len(days),
        "seconds": seconds,
    })
    return out


def print_scorecard(card: pd.DataFrame) -> None:
    n, precision = card.attrs["n_dates"], card.attrs["precision"]
    pad = max(len(str(name)) for name in card.index) + 2
    print(f"1. Scorecard: one-day-ahead forecasts on {n['all']} dates. Bias statistic: 1.00 is calibrated, above 1 the risk "
          f"was under-predicted.\n   Periods: calm ({n['calm']} dates), volatility shock ({n['shock']}), after the shock ({n['after']}).\n")
    periods = "".join(f"{period:>7}" for period in PERIODS)
    print((" " * pad + f"{'random long-short portfolios':^28}   {'minimum-variance portfolio':^28}   {'whole test period':^26}").rstrip())
    print(" " * pad + periods + "   " + periods + "   " + f"{'min-var vol':>13}{'Mahalanobis':>13}")
    for name in card.index:
        cells = ["".join(f"{card.loc[name, (test, period)]:7.2f}" for period in PERIODS) for test in TESTS.values()]
        print(f"{name:<{pad}}" + cells[0] + "   " + cells[1] + "   "
              + f"{precision.loc[name, 'min-var realised vol']:>13.1%}{precision.loc[name, 'Mahalanobis mean']:>13.2f}")


def print_backtests(table: pd.DataFrame) -> None:
    pad = max(len(str(name)) for name in table.index) + 2
    print(f"\n2. Backtest: {int(table['days'].iloc[0])} trading days, daily rebalancing, tracking-error (TE) limit "
          f"{TRACKING_ERROR:.0%}, industries within {GROUP_LIMIT:.0%}\n   and names within {ACTIVE_LIMIT:.0%} of the benchmark, "
          f"one-way turnover cap {TURNOVER_CAP:.0%} per day.\n")
    print(" " * pad + f"{'true tracking error':^28}   {'realised':>9}   {'expected':>14}   {'expected':>9}")
    print(" " * pad + "".join(f"{period:>7}" for period in PERIODS) + f"   {'TE':>9}   {'active return':>14}   {'IR':>9}")
    for name, row in table.iterrows():
        print(f"{name:<{pad}}" + "".join(f"{row[f'true TE {period}']:>7.1%}" for period in PERIODS)
              + f"   {row['realised TE']:>9.1%}   {row['expected active return']:>14.1%}   {row['expected IR']:>9.2f}")
    print()
    for name, row in table.iterrows():
        print(f"{name}: realised active return {row['realised active return']:.1%}, one-way turnover "
              f"{row['turnover per day']:.1%} per day, {int(row['relaxed'])} rebalances with a relaxed limit, "
              f"{int(row['failed'])} failed, {row['seconds']:.0f}s")


def main(n_dates: int = 760, n_assets: int = 150, seed: int = 1, window: int = 504) -> dict:
    """`window` is the length of the rolling windows and the number of bars before the first trade."""
    if n_dates < window + 30:
        raise ValueError("n_dates must exceed window by at least 30 bars: forecasts are scored and traded after the first window.")
    started = time.time()
    panel, truth, styles = make_market(n_dates, n_assets, seed, window)
    settings = dict(style_factors=styles, industry_col="industry", weight_col="mkt_cap")
    fitting = time.time()
    model = FactorRiskModel(**settings).fit(panel)
    seconds = time.time() - fitting
    fast = FactorRiskModel(regime_half_life=FAST_REGIME, **settings).fit(panel)
    own = FactorRiskModel(market_vol=None, **settings).fit(panel)
    print(f"Simulated market: {n_dates} days, {n_assets} stocks, {len(model.factors_)} factors "
          f"(market, {len(model.factor_groups_['industry'])} industries, {len(styles)} styles). "
          f"One model fit takes {seconds:.1f}s.\n")

    card = scorecard(panel, truth, {"factor model": model, f"factor model, {FAST}": fast, OWN_MARKET: own}, window)
    print_scorecard(card)

    table = pd.DataFrame({
        "factor risk model": backtest(panel, truth, window, model),
        f"factor risk model, {FAST}": backtest(panel, truth, window, fast),
        "Ledoit-Wolf covariance": backtest(panel, truth, window),
    }).T
    print_backtests(table)
    print(f"\nTotal time {time.time() - started:.0f}s")
    return {"scorecard": card, "backtests": table}


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:5]))
