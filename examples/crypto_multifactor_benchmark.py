"""
End-to-End Multi-Factor Crypto Perpetuals Research & Backtest Benchmark
for FactorLab V2 (Audit Passes 1-6).

Audit Pass 6 Fixes:
  - Fixed `_mdd30()` to compute exact vectorized window-local 30-day MaxDD with
    entry wealth `1.0` (eliminating the 59-day double-rolling peak leak).
  - Fixed perpetual weight drift numerator to `(1.0 + asset_ret)` and bankruptcy
    guard to `denom > 1e-12 and mv > 1e-12` (no funding notional distortion or sign flip).
  - Handles optional `funding_rate` column gracefully when running on spot-only CSVs.
  - Wired up full executable `__main__` CLI so `python examples/crypto_multifactor_benchmark.py`
    runs directly out of the box against local CSVs or synthetic data.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.stats import spearmanr


def generate_synthetic_crypto_panel(n_days: int = 420, n_assets: int = 24, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic MultiIndex (date, ticker) crypto perps + on-chain panel."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D", name="date")
    tickers = [f"COIN{i:02d}" for i in range(n_assets)]
    mkt = rng.standard_t(df=5, size=n_days) * 0.025
    sectors = rng.standard_t(df=6, size=(n_days, 3)) * 0.015

    rows = []
    for idx, tkr in enumerate(tickers):
        sec = idx % 3
        beta = 0.7 + 0.6 * rng.random()
        base_vol = 0.018 + 0.025 * (idx / n_assets)
        drift, funding = np.zeros(n_days), np.zeros(n_days)
        for t in range(1, n_days):
            drift[t] = 0.92 * drift[t - 1] + rng.normal(0.0, 0.0008)
            funding[t] = 0.85 * funding[t - 1] + 0.0001 + 0.04 * drift[t] + rng.normal(0.0, 0.00025)
        rets = np.clip(drift + beta * mkt + 0.5 * sectors[:, sec] + rng.standard_t(df=6, size=n_days) * base_vol, -0.35, 0.50)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = close * np.exp(rng.normal(0.0, 0.004, n_days))
        spread_noise = np.abs(rng.normal(0.0, base_vol * 0.8, n_days)) + 0.002
        high = np.maximum(open_p, close) * (1.0 + spread_noise)
        low = np.maximum(np.minimum(open_p, close) * (1.0 - spread_noise * 0.95), 1e-6)
        adv_base = 5e7 * np.exp(-0.08 * idx)
        volume = (adv_base / close) * np.exp(rng.normal(0.0, 0.35, n_days))
        mkt_cap = close * (1e7 * (1.0 + 0.1 * idx))
        mkt_cap_real = pd.Series(mkt_cap).ewm(span=90).mean().to_numpy()
        add_act = np.maximum(1000.0 * np.sqrt(mkt_cap_real / 1e6) * np.exp(rng.normal(0, 0.12, n_days)), 50.0)
        rows.append(pd.DataFrame({
            "date": dates, "ticker": tkr, "open": open_p, "high": high, "low": low,
            "close": close, "volume": volume, "funding_rate": funding,
            "mkt_cap": mkt_cap, "mkt_cap_real": mkt_cap_real, "add_act": add_act,
        }))
    return pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()


def load_crypto_panel(data_dir: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    if data_dir:
        perp_path = os.path.join(data_dir, "binance_perp_fut_prices.csv")
        mcap_path = os.path.join(data_dir, "crypto_mkt_cap.csv")
        onchain_path = os.path.join(data_dir, "crypto_onchain_data.csv")
        if os.path.exists(perp_path):
            perp = pd.read_csv(perp_path, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
            if os.path.exists(mcap_path):
                mcap = pd.read_csv(mcap_path, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
                cols = [c for c in ["mkt_cap", "mkt_cap_real"] if c in mcap.columns]
                if cols:
                    perp = perp.join(mcap[cols], how="left")
            if os.path.exists(onchain_path):
                oc = pd.read_csv(onchain_path, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
                cols = [c for c in ["add_act", "tfr_val_usd"] if c in oc.columns]
                if cols:
                    perp = perp.join(oc[cols], how="left")
            return perp, f"CSV datasets from {data_dir}"
    return generate_synthetic_crypto_panel(), "Synthetic 24-asset 420-day Crypto Perps Panel"


def cs_zscore(series: pd.Series, clip_z: float = 3.0) -> pd.Series:
    def _z(x: pd.Series) -> pd.Series:
        std = x.std(ddof=1)
        if not np.isfinite(std) or std <= 1e-12:
            return pd.Series(0.0, index=x.index)
        return ((x - x.mean()) / std).clip(-clip_z, clip_z)
    return series.groupby(level=0, group_keys=False).apply(_z)


def compute_rank_ic(signal: pd.Series, fwd_ret: pd.Series) -> pd.Series:
    joined = pd.concat([signal.rename("sig"), fwd_ret.rename("fwd")], axis=1).dropna()
    ics = {}
    for dt, grp in joined.groupby(level=0):
        if len(grp) >= 5 and grp["sig"].nunique() > 1 and grp["fwd"].nunique() > 1:
            corr, _ = spearmanr(grp["sig"], grp["fwd"])
            if np.isfinite(corr):
                ics[dt] = float(corr)
    return pd.Series(ics, name="rank_ic").sort_index()


def _exact_rolling_mdd(r: pd.Series, window: int = 30) -> pd.Series:
    """Exact window-local MaxDD over W return periods with entry wealth 1.0."""
    w_arr = (1.0 + r.fillna(0.0).clip(lower=-0.999999)).cumprod().to_numpy(dtype=float)
    n = len(w_arr)
    out = np.full(n, np.nan, dtype=float)
    for t in range(min(window - 1, n)):
        sub = np.concatenate([[1.0], w_arr[: t + 1]])
        rm = np.maximum.accumulate(sub)
        out[t] = float(np.min((sub / rm - 1.0)[1:]))
    if n >= window:
        w_ext = np.concatenate([[1.0], w_arr])
        wins = sliding_window_view(w_ext, window + 1)
        rm = np.maximum.accumulate(wins, axis=1)
        out[window - 1 :] = np.min(((wins / rm) - 1.0)[:, 1:], axis=1)
    return pd.Series(out, index=r.index, dtype=float)


def build_multifactor_signals(panel: pd.DataFrame, edge_cls) -> pd.DataFrame:
    df = panel.sort_index().copy()
    g = df.groupby(level=1, group_keys=False)
    df["ret"] = g["close"].pct_change()
    pos_c = df["close"].astype(float).where(df["close"].astype(float) > 0.0, np.nan)
    df["log_ret"] = np.log(pos_c / pos_c.groupby(level=1).shift(1))

    df["notional_value"] = df["close"] * df["volume"]
    df["adv_30"] = g["notional_value"].apply(lambda s: s.rolling(30, min_periods=10).mean())
    df["edge_spread"] = edge_cls(window_type="rolling", window_size=30)._compute_liquidity(df)

    vol_30 = g["log_ret"].apply(lambda s: s.rolling(30, min_periods=15).std())
    mom_14 = g["log_ret"].apply(lambda s: s.rolling(14).sum()) / vol_30.replace(0, np.nan)
    mom_30 = g["log_ret"].apply(lambda s: s.rolling(30).sum()) / vol_30.replace(0, np.nan)
    mom_90 = g["log_ret"].apply(lambda s: s.rolling(90, min_periods=30).sum()) / vol_30.replace(0, np.nan)
    df["sleeve_trend"] = (cs_zscore(mom_14) + cs_zscore(mom_30) + cs_zscore(mom_90)) / 3.0

    if "funding_rate" in df.columns:
        smooth_fund = g["funding_rate"].apply(lambda s: s.ewm(span=14, min_periods=5).mean())
        df["sleeve_carry"] = cs_zscore((-smooth_fund / vol_30.replace(0, np.nan)) * np.sqrt(365.0))
    else:
        df["funding_rate"] = 0.0
        df["sleeve_carry"] = 0.0

    if {"add_act", "mkt_cap", "mkt_cap_real"}.issubset(df.columns):
        metcalfe_val = np.log((df["add_act"].clip(lower=1.0) ** 1.5) / df["mkt_cap"].clip(lower=1.0))
        inv_mvrv = np.log(df["mkt_cap_real"].clip(lower=1.0) / df["mkt_cap"].clip(lower=1.0))
        df["sleeve_value"] = 0.5 * cs_zscore(metcalfe_val) + 0.5 * cs_zscore(inv_mvrv)
    else:
        df["sleeve_value"] = 0.0

    prev_c = pos_c.groupby(level=1).shift(1)
    log_oc = np.log(df["open"].where(df["open"] > 0, np.nan) / prev_c)
    log_co = np.log(pos_c / df["open"].where(df["open"] > 0, np.nan))
    rs = (
        np.log(df["high"] / pos_c) * np.log(df["high"] / df["open"])
        + np.log(df["low"] / pos_c) * np.log(df["low"] / df["open"])
    )
    n_yz = 30
    k_yz = 0.34 / (1.34 + (n_yz + 1.0) / (n_yz - 1.0))
    yz_var = (
        log_oc.groupby(level=1, group_keys=False).apply(lambda s: s.rolling(n_yz).var(ddof=1))
        + k_yz * log_co.groupby(level=1, group_keys=False).apply(lambda s: s.rolling(n_yz).var(ddof=1))
        + (1.0 - k_yz) * rs.groupby(level=1, group_keys=False).apply(lambda s: s.rolling(n_yz).mean())
    )
    df["yz_vol"] = np.sqrt(yz_var.clip(lower=0.0))
    df["max_dd_30"] = g["ret"].apply(lambda s: _exact_rolling_mdd(s, window=30))
    df["skew_30"] = g["ret"].apply(lambda s: s.rolling(30, min_periods=15).skew())
    df["sleeve_low_risk"] = (cs_zscore(-df["yz_vol"]) + cs_zscore(df["max_dd_30"]) + cs_zscore(-df["skew_30"])) / 3.0

    raw_comp = (
        0.35 * df["sleeve_trend"].fillna(0.0)
        + 0.25 * df["sleeve_carry"].fillna(0.0)
        + 0.20 * df["sleeve_value"].fillna(0.0)
        + 0.20 * df["sleeve_low_risk"].fillna(0.0)
    )
    edge_q90 = df.groupby(level=0)["edge_spread"].transform(lambda s: s.quantile(0.90))
    liquid_mask = df["edge_spread"].isna() | (df["edge_spread"] <= edge_q90)
    df["signal"] = cs_zscore(raw_comp.where(liquid_mask, 0.0))
    df["fwd_ret_7"] = np.log(pos_c.groupby(level=1).shift(-7) / pos_c)
    df["fwd_ret_7_excess"] = df["fwd_ret_7"] - df.groupby(level=0)["fwd_ret_7"].transform("mean")
    return df


def run_benchmark(
    data_dir: Optional[str] = None,
    edge_cls=None,
    optimizers_dict: Optional[Dict] = None,
    cost_model_factory=None,
    metrics_cls=None,
    cv_cls=None,
) -> pd.DataFrame:
    panel, source_label = load_crypto_panel(data_dir)
    print(f"Loaded dataset: {source_label} | shape={panel.shape}")
    df = build_multifactor_signals(panel, edge_cls=edge_cls)

    print("\n--- Sleeve & Composite 7-Day Forward Rank IC ---")
    for col in ["sleeve_trend", "sleeve_carry", "sleeve_value", "sleeve_low_risk", "signal"]:
        ic = compute_rank_ic(df[col], df["fwd_ret_7_excess"])
        ic_ir = (ic.mean() / ic.std(ddof=1)) * np.sqrt(365 / 7) if len(ic) > 1 and ic.std(ddof=1) > 0 else 0.0
        print(f"  {col:16s} | Mean IC = {ic.mean():+.4f} | ICIR = {ic_ir:+.2f} | N = {len(ic)}")

    if cv_cls is not None:
        valid_df = df[["signal", "fwd_ret_7_excess"]].dropna()
        pkf = cv_cls(n_splits=5, embargo_pct=0.02, horizon=7)
        fold_ics = [compute_rank_ic(valid_df.iloc[te]["signal"], valid_df.iloc[te]["fwd_ret_7_excess"]).mean() for _, te in pkf.split(valid_df)]
        print(f"  PurgedKFold (5-fold, 2% embargo, h=7) OOS Mean IC = {np.nanmean(fold_ics):+.4f}")

    unstacked_ret = df["ret"].unstack().fillna(0.0)
    unstacked_fund = df["funding_rate"].unstack().fillna(0.0)
    unstacked_sig = df["signal"].unstack().fillna(0.0)
    unstacked_price = df["close"].unstack().ffill()
    unstacked_spread = df["edge_spread"].unstack().ffill().fillna(0.0010)
    unstacked_vol = df["yz_vol"].unstack().ffill().fillna(0.025)
    unstacked_adv = df["adv_30"].unstack().ffill().fillna(1e7)

    dates = unstacked_ret.index
    lookback = 90
    initial_capital = 1_000_000.0
    equity_curves, summary_rows = {}, []

    for opt_name, optimizer in optimizers_dict.items():
        cost_model = cost_model_factory(unstacked_spread, unstacked_vol, unstacked_adv)
        mv = initial_capital
        w_curr = pd.Series(0.0, index=unstacked_ret.columns, dtype=float)
        eq_vals = {dates[lookback - 1]: mv}
        total_tcost, turnovers = 0.0, []

        for i in range(lookback, len(dates)):
            dt, dt_prev = dates[i], dates[i - 1]
            if mv <= 1e-12:
                w_curr = w_curr * 0.0
                eq_vals[dt] = 0.0
                continue
            if (i - lookback) % 7 == 0:
                lb_rets = unstacked_ret.iloc[i - lookback : i]
                sig_prev = unstacked_sig.loc[dt_prev]
                if hasattr(cost_model, "update_market_state"):
                    cost_model.update_market_state(date=dt_prev)
                optimizer.fit(lb_rets)
                w_target = optimizer.transform(sig_prev, w_curr).reindex(unstacked_ret.columns).fillna(0.0)
                tcost = cost_model.compute_cost(w_curr, w_target, unstacked_price.loc[dt_prev], mv)
                turnovers.append(float((w_target - w_curr).abs().sum()))
                mv = max(mv - tcost, 0.0)
                total_tcost += tcost
                w_curr = w_target

            asset_r = unstacked_ret.loc[dt]
            period_ret = asset_r - unstacked_fund.loc[dt]
            port_ret = float((w_curr * period_ret).sum())
            mv = max(mv * (1.0 + port_ret), 0.0)
            denom = 1.0 + port_ret
            w_curr = (w_curr * (1.0 + asset_r)) / denom if (denom > 1e-12 and mv > 1e-12) else w_curr * 0.0
            eq_vals[dt] = mv

        eq_s = pd.Series(eq_vals, name=opt_name)
        equity_curves[opt_name] = eq_s
        rets_s = eq_s.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).iloc[1:]
        m = metrics_cls(rets_s, ret_type="simple", ann_factor=365)
        summary_rows.append({
            "Optimizer": opt_name,
            "CAGR": float(m.annualized_return().iloc[0]),
            "AnnVol": float(m.annualized_vol().iloc[0]),
            "Sharpe": float(m.sharpe_ratio().iloc[0]),
            "Sortino": float(m.sortino_ratio().iloc[0]),
            "PSR(0)": float(m.probabilistic_sharpe_ratio(0.0).iloc[0]),
            "MaxDD": float(m.max_drawdown().iloc[0]),
            "Calmar": float(m.calmar_ratio().iloc[0]),
            "AvgRebalTO": float(np.mean(turnovers)) if turnovers else 0.0,
            "TotalTCost($)": total_tcost,
        })

    all_rets = pd.DataFrame({k: v.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).iloc[1:] for k, v in equity_curves.items()})
    dsr_series = metrics_cls(all_rets, ret_type="simple", ann_factor=365).deflated_sharpe_ratio(n_trials=len(optimizers_dict))
    summary_df = pd.DataFrame(summary_rows).set_index("Optimizer")
    summary_df["DSR(N)"] = dsr_series.reindex(summary_df.index)

    print("\n--- Multi-Optimizer Backtest Comparison (Net of Commission + EDGE Spread + Sqrt Impact + Funding) ---")
    print(summary_df.to_string(float_format=lambda x: f"{x:,.4f}"))
    return summary_df


def main():
    here = Path(__file__).resolve()
    for parent in [here.parent, here.parent.parent]:
        src_dir = parent / "src"
        if (src_dir / "factorlab").exists() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))

    from factorlab.analytics.metrics import Metrics
    from factorlab.factors.library.liquidity.edge import EDGE
    from factorlab.learning.cross_validation import PurgedKFold
    from factorlab.portfolio.cost_models.fixed import FixedCommissionModel
    from factorlab.portfolio.cost_models.market_impact import CompositeCostModel, SquareRootImpactModel
    from factorlab.portfolio.cost_models.spread import SpreadCostModel
    from factorlab.portfolio.optimization.cvar import CVaROptimizer
    from factorlab.portfolio.optimization.herc import HERC
    from factorlab.portfolio.optimization.hrp import HRP
    from factorlab.portfolio.optimization.mvo import MeanVarianceOptimizer
    from factorlab.portfolio.optimization.nco import NCO

    parser = argparse.ArgumentParser(description="FactorLab V2 Multi-Factor Crypto Benchmark")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to tests/datasets/data/")
    args = parser.parse_args()

    optimizers = {
        "HRP": HRP(vol_target=0.20, risk_estimator="ledoit_wolf"),
        "HERC(CVaR)": HERC(risk_measure="cvar", n_clusters="silhouette", vol_target=0.20, risk_estimator="ledoit_wolf"),
        "NCO(Denoised)": NCO(objective="min_var", denoise=True, vol_target=0.20, risk_estimator="ledoit_wolf"),
        "CVaR(95%)": CVaROptimizer(objective="min_cvar", confidence_level=0.95, vol_target=0.20, risk_estimator="ledoit_wolf"),
        "MVO(L1-TO)": MeanVarianceOptimizer(risk_aversion=2.0, turnover_penalty=0.002, min_weight=-0.25, max_weight=0.25, budget=1.0, dollar_neutral=True, vol_target=0.20, risk_estimator="ledoit_wolf"),
    }

    def _cost_factory(spreads, vols, advs):
        return CompositeCostModel([
            FixedCommissionModel(rate=0.0004),
            SpreadCostModel(spreads=spreads, half_spread_factor=0.5),
            SquareRootImpactModel(volatilities=vols, adv=advs, impact_coeff=0.5),
        ])

    run_benchmark(
        data_dir=args.data_dir,
        edge_cls=EDGE,
        optimizers_dict=optimizers,
        cost_model_factory=_cost_factory,
        metrics_cls=Metrics,
        cv_cls=PurgedKFold,
    )


if __name__ == "__main__":
    main()
