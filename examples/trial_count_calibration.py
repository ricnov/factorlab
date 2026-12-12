"""
How well does each `deflated_sharpe_table` benchmark match the best Sharpe ratio that unskilled trials
actually produce?

The Deflated Sharpe Ratio compares a strategy with the Sharpe ratio you would expect from the best of
your trials if none of them had any skill. This script simulates such trials with a known correlation
structure, measures the average best Sharpe ratio they realise, and prints each method's benchmark as
a multiple of it: 1.00 is exact, below 1 is too lenient (false discoveries pass), above 1 is too strict.

    python examples/trial_count_calibration.py            # both settings, a few minutes
    python examples/trial_count_calibration.py --quick    # fewer panels, under a minute

Methods (see `factorlab.research.effective_n_trials`):
    mc        expected maximum simulated from the trial correlation matrix (the default)
    raw       False Strategy Theorem with N = number of trials
    avg_corr  False Strategy Theorem with N = rho + (1 - rho) * M        (Bailey & Lopez de Prado 2014)
    onc       False Strategy Theorem with N = number of ONC clusters     (Lopez de Prado & Lewis 2019)
"""

import argparse
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from factorlab.research import deflated_sharpe_table

METHODS = ("mc", "raw", "avg_corr", "onc")

# name: (cluster sizes, correlation inside a cluster, correlation with a factor common to all trials)
TRIAL_SETS: Dict[str, Tuple[List[int], float, float]] = {
    "independent, 30": ([1] * 30, 0.0, 0.0),
    "all correlated 0.3, 30": ([1] * 30, 0.0, 0.3),
    "all correlated 0.6, 30": ([1] * 30, 0.0, 0.6),
    "all correlated 0.9, 30": ([1] * 30, 0.0, 0.9),
    "3 ideas x 5 variants (0.8)": ([5] * 3, 0.8, 0.0),
    "5 ideas x 4 variants (0.5)": ([4] * 5, 0.5, 0.0),
    "10 ideas x 3 variants (0.7)": ([3] * 10, 0.7, 0.0),
    "30 ideas x 2 variants (0.9)": ([2] * 30, 0.9, 0.0),
    "10x5 (0.9) + 20 unrelated": ([5] * 10 + [1] * 20, 0.9, 0.0),
    "3x8 (0.7) + 10 unrelated": ([8] * 3 + [1] * 10, 0.7, 0.0),
    "unequal 20,5,2,1,1 (0.8)": ([20, 5, 2, 1, 1], 0.8, 0.0),
    "4x6 (0.6) + common 0.3": ([6] * 4, 0.6, 0.3),
}


def trial_correlation(sizes: List[int], rho: float, common: float) -> np.ndarray:
    m = sum(sizes)
    corr, pos = np.zeros((m, m)), 0
    for size in sizes:
        corr[pos:pos + size, pos:pos + size] = rho if size > 1 else 0.0
        pos += size
    corr = common + (1.0 - common) * corr
    np.fill_diagonal(corr, 1.0)
    return corr


def unskilled_panels(chol: np.ndarray, n_bars: int, n_panels: int, rng: np.random.Generator, fat_tails: bool) -> np.ndarray:
    """`n_panels` return panels (bars x trials) with zero true Sharpe ratio."""
    shape = (n_panels, n_bars, chol.shape[0])
    shocks = rng.standard_t(4, shape) / np.sqrt(2.0) if fat_tails else rng.standard_normal(shape)
    return 0.01 * shocks @ chol.T


def run(n_bars: int, fat_tails: bool, n_truth: int, n_eval: int, n_onc: int, seed: int = 7) -> pd.DataFrame:
    rows = {}
    for name, (sizes, rho, common) in TRIAL_SETS.items():
        corr = trial_correlation(sizes, rho, common)
        chol = np.linalg.cholesky(corr + 1e-12 * np.eye(len(corr)))
        rng = np.random.default_rng(seed)

        best = []
        for _ in range(max(1, n_truth // 250)):
            x = unskilled_panels(chol, n_bars, 250, rng, fat_tails)
            best.append((x.mean(axis=1) / x.std(axis=1, ddof=1)).max(axis=1))
        realised = float(np.concatenate(best).mean())  # per-period expected maximum Sharpe ratio

        benchmarks = {method: [] for method in METHODS}
        x = unskilled_panels(chol, n_bars, n_eval, rng, fat_tails)
        for p in range(n_eval):
            panel = pd.DataFrame(x[p])
            for method in METHODS:
                if method == "onc" and p >= n_onc:
                    continue  # clustering is the slow one
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    kwargs = {"n_init": 3} if method == "onc" else {}
                    table = deflated_sharpe_table(panel, ann_factor=1, method=method, **kwargs)
                benchmarks[method].append(table.attrs["expected_max_sharpe"])
        rows[name] = {"E[max] x sqrt(T)": realised * np.sqrt(n_bars)}
        rows[name].update({method: float(np.mean(v)) / realised for method, v in benchmarks.items()})
    return pd.DataFrame.from_dict(rows, orient="index").round(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="fewer simulated panels")
    args = parser.parse_args()
    n_truth, n_eval, n_onc = (500, 6, 2) if args.quick else (2000, 40, 12)

    pd.set_option("display.width", 160)
    for n_bars, fat_tails in ((750, False), (250, True)):
        label = "Student-t(4)" if fat_tails else "normal"
        print(f"\n{n_bars} bars, {label} returns: benchmark / realised expected maximum Sharpe")
        table = run(n_bars, fat_tails, n_truth, n_eval, n_onc)
        print(table.to_string())
        print("range:", {m: (float(table[m].min()), float(table[m].max())) for m in METHODS})


if __name__ == "__main__":
    main()
