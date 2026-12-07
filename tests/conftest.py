from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA_DIR = TESTS_DIR / "datasets" / "data"


def load_binance_spot_csv(include_volume: bool = False) -> pd.DataFrame:
    """Load binance_spot_prices.csv independent of working directory, with synthetic fallback."""
    csv_path = DATA_DIR / "binance_spot_prices.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col=["date", "ticker"], parse_dates=["date"])
        if not include_volume:
            df = df.loc[:, :"close"]

        obs = df.groupby(level=1).count().min(axis=1)
        drop_tickers = obs[obs < 365].index.to_list()
        df = df.drop(drop_tickers, level=1, axis=0)

        obs_cs = df.groupby(level=0).count().min(axis=1)
        idx_start = obs_cs[obs_cs > 3].index[0]
        unstacked = df.unstack()
        unstacked = unstacked[unstacked.index > idx_start]
        try:
            df = unstacked.stack(future_stack=True).dropna(how="all")
        except TypeError:
            df = unstacked.stack()
        return df.sort_index()

    # Deterministic synthetic fallback if CSV is absent
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=450, freq="D", name="date")
    tickers = [
        "BTC", "ETH", "ADA", "BNB", "DOT", "LINK",
        "LTC", "SOL", "UNI", "XLM", "XRP", "AVAX",
    ]
    rows = []
    for i, tkr in enumerate(tickers):
        r = rng.normal(0.0008, 0.025 + 0.001 * i, len(dates))
        close = (100.0 * (i + 1)) * np.exp(np.cumsum(r))
        open_p = close * np.exp(rng.normal(0.0, 0.005, len(dates)))
        high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.012, len(dates))) + 0.001)
        low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.012, len(dates))) - 0.001)
        d = {"date": dates, "ticker": tkr, "open": open_p, "high": high, "low": low, "close": close}
        if include_volume:
            d["volume"] = np.exp(rng.normal(14.0, 0.6, len(dates)))
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()


def load_us_real_rates_csv() -> pd.Series:
    """Load us_real_rates_10y_monthly.csv independent of working directory, with synthetic fallback."""
    csv_path = DATA_DIR / "us_real_rates_10y_monthly.csv"
    if csv_path.exists():
        return (
            pd.read_csv(csv_path, index_col=["date"], parse_dates=["date"])
            .loc[:, "US_Rates_3M"]
            / 100.0
        )
    dates = pd.date_range("2018-01-31", periods=84, freq="ME", name="date")
    return pd.Series(0.02, index=dates, name="US_Rates_3M")
