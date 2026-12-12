"""
How well does strategy-level CPCV estimate out-of-sample performance?
    examples/strategy_cpcv_calibration.py

Simulates panels where the truth is known and compares four estimates of a strategy's Sharpe ratio:

  - in sample:            fit on the whole sample and evaluate on the same sample
  - walk-forward:         BacktestEngine(refit_every=21), expanding window
  - CPCV, no purging:     run_cpcv(purge_bars=0, embargo_pct=0)
  - CPCV:                 run_cpcv() with the default purge and embargo

The yardstick is the Sharpe ratio that the final model (trained on the whole sample) earns on fresh data
from the same process, averaged over the simulations: what the research procedure delivers out of sample.

Setup: 10 assets and 750 daily bars per sample, trading from bar 125. Every asset has six persistent
characteristics (AR(1) with coefficient 0.98, like value or 12-month momentum). The next return is
`beta * vol * x1 + noise`; beta = 0 is the null of no skill. A 5-nearest-neighbour regression is trained on
5-day forward returns (overlapping labels), positions are proportional to the forecast, and the book is
rebalanced daily without costs.

Run:  python examples/strategy_cpcv_calibration.py [n_seeds] [n_jobs]

Result of a run with 40 samples per case (about 10 minutes on 4 cores); the standard error of each mean
is about 0.1:

                        no skill (truth 0)        skill (truth 1.22, s.e. 0.08)
                        mean estimate   RMSE      mean estimate   RMSE
    in sample                   15.33  15.34              15.99  14.78
    walk-forward                -0.16   0.65               1.08   0.71
    CPCV, no purging             0.33   0.70               1.54   0.75
    CPCV                         0.03   0.62               1.26   0.66

Purging lowers the CPCV estimate by 0.30 (s.e. 0.03) without skill and by 0.28 (s.e. 0.04) with skill, on
the same samples: without it the overlapping labels next to each test group leak. With the default purge
CPCV is unbiased within the simulation noise, and so is walk-forward. CPCV is not much more precise than
walk-forward here, because the sampling error of a Sharpe ratio over 2.5 years (about 0.65) dominates both.
"""

import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.neighbors import KNeighborsRegressor

from factorlab.backtesting import BacktestEngine
from factorlab.backtesting.cpcv import PrecomputedPipeline
from factorlab.core.pipeline import Pipeline
from factorlab.learning.sklearn_wrapper import SKLearnWrapper
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.strategy.strategy import Strategy
from factorlab.targets import ForwardReturns

N_ASSETS, N_BARS, N_FRESH, GAP = 10, 750, 1500, 50
N_FEATURES, PHI, VOL, HORIZON, WINDOW = 6, 0.98, 0.01, 5, 125
FEATURES = [f"x{k + 1}" for k in range(N_FEATURES)]
ANN = 252


def make_panels(seed: int, beta: float):
    """One long simulated history, cut into the research sample and a later fresh sample."""
    rng = np.random.default_rng(seed)
    n = N_BARS + GAP + N_FRESH
    x = np.zeros((n, N_ASSETS, N_FEATURES))
    x[0] = rng.normal(size=(N_ASSETS, N_FEATURES))
    shocks = rng.normal(size=(n, N_ASSETS, N_FEATURES)) * np.sqrt(1.0 - PHI ** 2)
    for t in range(1, n):
        x[t] = PHI * x[t - 1] + shocks[t]
    ret = rng.normal(0.0, VOL, size=(n, N_ASSETS))
    ret[1:] += beta * VOL * x[:-1, :, 0]
    dates = pd.bdate_range("2015-01-01", periods=n)
    idx = pd.MultiIndex.from_product([dates, [f"A{i}" for i in range(N_ASSETS)]], names=["date", "ticker"])
    df = pd.DataFrame({"ret": ret.ravel()}, index=idx)
    for k, name in enumerate(FEATURES):
        df[name] = x[:, :, k].ravel()
    lvl0 = df.index.get_level_values(0)

    def cut(sub: pd.DataFrame) -> pd.DataFrame:
        sub = sub.copy()
        sub["close"] = 100.0 * (1.0 + sub["ret"]).groupby(level=1).cumprod()
        return sub

    return cut(df.loc[lvl0 < dates[N_BARS]]), cut(df.loc[lvl0 >= dates[N_BARS + GAP]])


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("target", ForwardReturns(input_col="close", horizon=HORIZON, ret_type="simple", output_col="fwd")),
            ("model", SKLearnWrapper(KNeighborsRegressor(n_neighbors=5), FEATURES, "fwd", output_col="signal", horizon=HORIZON)),
        ]
    )


def make_engine(pipeline, data: pd.DataFrame, **kwargs) -> BacktestEngine:
    opt = EqualWeighted(window_size=WINDOW)
    return BacktestEngine(Strategy("knn", pipeline, opt, rebal_freq="d"), data, verbose=False, ann_factor=ANN, **kwargs)


def sharpe_of(engine: BacktestEngine) -> float:
    engine.run_backtest()
    return float(engine.get_summary()["sharpe_ratio"])


def one_seed(seed: int, beta: float) -> dict:
    warnings.simplefilter("ignore")
    sample, fresh = make_panels(seed, beta)

    final_model = make_pipeline().fit(sample)
    truth = sharpe_of(make_engine(PrecomputedPipeline(final_model.transform(fresh)), fresh))
    in_sample = sharpe_of(make_engine(PrecomputedPipeline(final_model.transform(sample)), sample))
    walk_forward = sharpe_of(make_engine(make_pipeline(), sample, refit_every=21))
    cpcv_raw = make_engine(make_pipeline(), sample).run_cpcv(purge_bars=0, embargo_pct=0.0)
    cpcv = make_engine(make_pipeline(), sample).run_cpcv()
    return {
        "truth": truth,
        "in sample": in_sample,
        "walk-forward": walk_forward,
        "CPCV, no purging": float(cpcv_raw.summary()["sharpe_mean"]),
        "CPCV": float(cpcv.summary()["sharpe_mean"]),
        "CPCV path std": float(cpcv.summary()["sharpe_std"]),
        "purge_bars": cpcv.config["purge_bars"],
    }


def report(rows: pd.DataFrame, label: str, target: float = None) -> pd.DataFrame:
    n = len(rows)
    truth_mean, truth_se = rows["truth"].mean(), rows["truth"].std(ddof=1) / np.sqrt(n)
    target = truth_mean if target is None else target
    out = {}
    for col in ("in sample", "walk-forward", "CPCV, no purging", "CPCV"):
        err = rows[col] - target
        out[col] = {
            "mean estimate": rows[col].mean(),
            "bias": err.mean(),
            "bias s.e.": rows[col].std(ddof=1) / np.sqrt(n),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "std of estimate": rows[col].std(ddof=1),
        }
    table = pd.DataFrame(out).T
    leak = rows["CPCV, no purging"] - rows["CPCV"]
    print(f"\n{label}: {n} simulated samples")
    print(f"Out-of-sample Sharpe of the final model on fresh data: {truth_mean:.2f} on average (s.e. {truth_se:.2f}); "
          f"bias and RMSE are measured against {target:.2f}")
    print(table.round(2).to_string())
    print(f"Purging {int(rows['purge_bars'].iloc[0])} bars lowers the CPCV estimate by {leak.mean():.2f} "
          f"(s.e. {leak.std(ddof=1) / np.sqrt(n):.2f}) on the same samples. "
          f"Sharpe spread across the CPCV paths of one sample: {rows['CPCV path std'].mean():.2f} on average.")
    return table


def main(n_seeds: int = 40, n_jobs: int = 4) -> None:
    for beta, label, target in ((0.0, "No skill (beta = 0)", 0.0), (0.1, "Skill (beta = 0.1)", None)):
        rows = Parallel(n_jobs=n_jobs)(delayed(one_seed)(seed, beta) for seed in range(n_seeds))
        report(pd.DataFrame(rows), label, target)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
