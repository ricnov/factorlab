"""
Times `BacktestEngine.run_backtest` on synthetic equity panels.

    python benchmarks/bench_backtest_engine.py                  # 10 years of daily bars, up to 500 names
    python benchmarks/bench_backtest_engine.py --dates 1260 --repeat 5
    python benchmarks/bench_backtest_engine.py --only weekly_costs_next_open --profile

The pipeline is a pass-through, so the numbers isolate the engine: feature extraction, the bar loop,
the optimizer calls and the cost models. Run it on two checkouts to compare them.
"""

import argparse
import cProfile
import pstats
import time
import warnings

import numpy as np
import pandas as pd

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.portfolio.cost_models import FixedCommissionModel, PerTradeCommissionModel, SpreadCostModel
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.portfolio.optimization.inverse_vol import InverseVolatility
from factorlab.portfolio.optimization.signal_weighted import SignalWeighted
from factorlab.strategy.strategy import Strategy


class PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


def make_panel(n_dates: int, n_assets: int, seed: int = 0):
    """Long (date, ticker) panel with late listings, delistings, missing prices, ADV and a tradable flag."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n_dates)
    tickers = [f"T{k:04d}" for k in range(n_assets)]
    shape = (n_dates, n_assets)
    rets = rng.normal(0.0004, 0.02, shape)
    close = 50.0 * np.cumprod(1.0 + rets, axis=0)
    prev_close = np.vstack([np.full((1, n_assets), 50.0), close[:-1]])
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.007, shape))
    signal = rng.normal(0.0, 1.0, shape)
    adv = np.exp(rng.normal(15.0, 1.5, (1, n_assets))) * np.exp(rng.normal(0.0, 0.3, shape))
    spreads = np.clip(np.exp(rng.normal(-7.0, 0.7, shape)), 1e-5, 0.05)

    alive = np.ones(shape, dtype=bool)
    for k in rng.choice(n_assets, n_assets // 10, replace=False):
        alive[: rng.integers(50, n_dates // 2), k] = False
    for k in rng.choice(n_assets, n_assets // 20, replace=False):
        alive[rng.integers(n_dates // 2, n_dates - 5) :, k] = False
    priced = alive & (rng.random(shape) >= 0.01)

    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    df = pd.DataFrame(
        {
            "close": np.where(priced, close, np.nan).ravel(),
            "open": np.where(priced, open_, np.nan).ravel(),
            "signal": np.where(alive, signal, np.nan).ravel(),
            "adv": adv.ravel(),
            "tradable": (alive & (rng.random(shape) > 0.02)).ravel(),
        },
        index=idx,
    )
    df["ret"] = df["close"].groupby(level=1).pct_change(fill_method=None)
    return df, pd.DataFrame(spreads, index=dates, columns=tickers)


def scenarios(n_dates: int, max_assets: int):
    def engine(df, optimizer, cost_model, rebal_freq, **kw):
        strategy = Strategy("bench", PassThrough(), optimizer, cost_model=cost_model, rebal_freq=rebal_freq)
        return BacktestEngine(strategy, df, verbose=False, ann_factor=252, **kw)

    def monthly_equal_weight():
        df, _ = make_panel(n_dates, max_assets)
        return engine(df, EqualWeighted(window_size=60), FixedCommissionModel(0.0005), "month_end")

    def weekly_costs_next_open():
        df, spreads = make_panel(n_dates, max(max_assets * 3 // 5, 2))
        costs = [SpreadCostModel(spreads=spreads), PerTradeCommissionModel(min_fee=1.0, rate=0.0002, per_share=0.005)]
        return engine(
            df, SignalWeighted(window_size=60), costs, "w", initial_capital=100_000.0, signal_lag=1, fill="next_open",
            max_stale_bars=5, max_participation=0.05, min_trade_notional=50.0,
        )

    def daily_signal_weighted():
        df, _ = make_panel(n_dates, max_assets)
        return engine(df, SignalWeighted(window_size=60), FixedCommissionModel(0.0005), "d")

    def weekly_inverse_vol():
        df, spreads = make_panel(n_dates, max(max_assets * 2 // 5, 2))
        costs = [SpreadCostModel(spreads=spreads), PerTradeCommissionModel(min_fee=1.0, rate=0.0002)]
        return engine(df, InverseVolatility(window_size=120), costs, "w", initial_capital=250_000.0)

    return {f.__name__: f for f in (monthly_equal_weight, weekly_costs_next_open, daily_signal_weighted, weekly_inverse_vol)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--dates", type=int, default=2520, help="number of daily bars (default: 2520)")
    parser.add_argument("--assets", type=int, default=500, help="largest universe size (default: 500)")
    parser.add_argument("--repeat", type=int, default=3, help="runs per scenario; the fastest is reported")
    parser.add_argument("--only", default=None, help="comma-separated scenario names")
    parser.add_argument("--profile", action="store_true", help="print a cProfile summary for each scenario")
    args = parser.parse_args()

    selected = scenarios(args.dates, args.assets)
    if args.only:
        selected = {k: v for k, v in selected.items() if k in set(args.only.split(","))}

    print(f"{'scenario':26s} {'bars':>6s} {'assets':>7s} {'rebalances':>11s} {'seconds':>9s} {'ms/bar':>8s}")
    for name, make in selected.items():
        best, eng = np.inf, None
        for _ in range(max(args.repeat, 1)):
            eng = make()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                start = time.perf_counter()
                eng.run_backtest()
                best = min(best, time.perf_counter() - start)
        n_bars = len(eng.results["returns"])
        print(f"{name:26s} {n_bars:6d} {len(eng.assets):7d} {eng.n_rebalances_:11d} {best:9.3f} {1e3 * best / n_bars:8.3f}")
        if args.profile:
            eng = make()
            profiler = cProfile.Profile()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                profiler.runcall(eng.run_backtest)
            pstats.Stats(profiler).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
