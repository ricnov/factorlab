"""
Do finer industries and country factors pay? A test on markets where the truth is known.
    examples/factor_risk_model_industries_countries.py

A factor risk model can only see the risks it has a factor for. This example simulates two markets
(`simulate_factor_panel`) and scores `FactorRiskModel` with different sets of 0/1 factors on each.

1. Industries. 400 stocks in 6 sectors, each sector split into finer industries of very unequal size, 30 in
   all. Every finer industry has a factor of its own on top of the factor of its sector. Three models:
   the 6 sectors, the 30 finer industries, and the finer industries with the thin ones folded
   (`fold_thin_groups`: an industry needs 10 stocks to get a factor, the others are pooled into the rest of
   their sector).

2. Countries. 300 stocks in 6 industries and 5 countries of unequal size, each country with a factor of its
   own. Two models: industries only, and industries with countries (`country_col`).

The test portfolios that matter are the ones a sector model cannot see: a finer industry against its own
sector, and a country against the market. A bias statistic of 1 means predicted and realised risk agree;
above 1 the risk was under-predicted.

Run:  python examples/factor_risk_model_industries_countries.py [n_dates] [n_assets] [seed]

Result of the default run (600 days, 400 stocks, seed 1; about 45 seconds):

    1. Industries: 400 stocks, 6 sectors, 30 finer industries of 3 to 101 stocks (11 with 10 or more).
       Folded: 11 industries keep a factor of their own, 19 are pooled into the rest of their sector (6 pools).
       Bias statistics on 531 one-day forecasts; 1.00 is calibrated, above 1 the risk was under-predicted.

                                                    industry against its sector      random      minimum variance
                                         factors    10 stocks or more    fewer   long-short     bias   volatility
    6 sectors                                 10                 1.14     1.03         1.01     1.04        15.5%
    30 finer industries                       34                 0.96     0.98         1.00     1.02        15.9%
    finer industries, thin ones folded        21                 0.98     1.00         1.00     1.05        15.7%

    2. Countries: 300 stocks, 6 industries, 5 countries of 26 to 132 stocks.
       Bias statistics on 539 one-day forecasts.

                                                    country against      random      minimum variance
                                         factors         the market  long-short     bias   volatility
    industries only                           10               1.36        1.00     1.01        14.7%
    industries and countries                  15               1.00        1.00     1.00        14.8%

What it shows:

- A model with sectors only under-predicts the risk of an industry bet inside a sector by about 14% (12%
  to 18% on 16 seeds), and a model without countries the risk of a country bet by about a third (23% to
  40% on 20 seeds). With a factor for the industry or the country the forecast is calibrated. Random
  portfolios do not show the difference, because their industry and country bets are small: test a risk
  model on the bets you take.
- Folding costs nothing where it matters. The folded model has 13 factors fewer than the unfolded one and
  the same calibration for the large industries. Even the thin industries, which it pools, are forecast
  about right: three stocks against their sector are mostly specific risk.
- More factors are not free. The minimum-variance portfolio built on 34 factors is riskier than the one
  built on 10 (15.9% against 15.5% here; in every one of 16 seeds, 15.7% against 15.4% on average),
  although the 34 factors are the true ones: every factor adds correlations that have to be estimated, and
  an optimizer trades on their errors. Folding gives back half of that.

On real prices the balance is more favourable to finer industries, because real industries inside a sector
differ more than these simulated ones. On the S&P 500, 2016 to 2026, with the 49 Fama-French industries
folded at 10 stocks (24 industry factors instead of 12 sectors), the bias of an industry against its sector
falls from 1.35 to 1.03, and the minimum-variance portfolio gets less risky, not more (12.0% against
12.2%); see the README, section 5.7.

The simulated returns follow a factor structure with the very factors the models are given. The example
checks what a missing or a thin factor costs, not which classification describes real stocks.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factorlab.risk import FactorRiskModel, evaluate_risk_model, fold_thin_groups, simulate_factor_panel  # noqa: E402

STYLES = ["style0", "style1", "style2"]
MIN_NAMES = 10


def relative_portfolios(panel: pd.DataFrame, col: str, caps: pd.DataFrame, parent_col: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Cap-weighted portfolio of every label of ``col`` minus the market, or minus the label's parent group."""
    first = panel.xs(panel.index.get_level_values(0)[0], level=0)
    labels = first[col].reindex(caps.columns)
    parents = None if parent_col is None else first[parent_col].reindex(caps.columns)
    out = {}
    for name in sorted(labels.dropna().unique()):
        inside = (labels == name).to_numpy()
        base = np.ones(len(inside), dtype=bool) if parents is None else (parents == parents[inside].iloc[0]).to_numpy()
        if inside.sum() == base.sum():
            continue                                       # the label is its whole parent: nothing to compare
        long, short = caps * inside[None, :], caps * base[None, :]
        out[name] = long.div(long.sum(axis=1), axis=0) - short.div(short.sum(axis=1), axis=0)
    return out


def score(models: Mapping[str, FactorRiskModel], panel: pd.DataFrame, families: Mapping[str, Mapping[str, pd.DataFrame]]) -> pd.DataFrame:
    """One row per model: mean bias of each family of test portfolios, and the standard tests."""
    returns, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    start = max(model.first_date() for model in models.values())
    portfolios = {f"{family}|{name}": w for family, members in families.items() for name, w in members.items()}
    rows = {}
    for name, model in models.items():
        card = evaluate_risk_model(model, returns, start=start, caps=caps, portfolios=portfolios, n_random=50)
        row = {"factors": len(model.factors_)}
        for family, members in families.items():
            row[family] = float(card.loc[[f"{family}|{m}" for m in members], "bias"].mean())
        row["random long-short"] = float(card.loc["random_long_short", "bias"])
        row["min-var bias"] = float(card.loc["min_variance", "bias"])
        row["min-var vol"] = float(card.loc["min_variance", "realized_vol"])
        row["n_dates"] = int(card.attrs["n_dates"])
        rows[name] = row
    return pd.DataFrame(rows).T


def industries(n_dates: int, n_assets: int, seed: int, n_fine: int = 30) -> dict:
    panel, truth = simulate_factor_panel(n_dates=n_dates, n_assets=n_assets, n_industries=6, n_styles=3, n_subindustries=n_fine, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        folded, table = fold_thin_groups(panel, "subindustry", parent_col="industry", min_names=MIN_NAMES, return_table=True)
    panel = panel.assign(folded=folded)
    settings = dict(style_factors=STYLES, weight_col="mkt_cap")
    models = {
        "6 sectors": FactorRiskModel(industry_col="industry", **settings).fit(panel),
        f"{n_fine} finer industries": FactorRiskModel(industry_col="subindustry", **settings).fit(panel),
        "finer industries, thin ones folded": FactorRiskModel(industry_col="folded", **settings).fit(panel),
    }
    sizes = truth["subindustry"].value_counts()
    inside = relative_portfolios(panel, "subindustry", panel["mkt_cap"].unstack(), parent_col="industry")
    families = {
        "large": {name: w for name, w in inside.items() if sizes[name] >= MIN_NAMES},
        "thin": {name: w for name, w in inside.items() if sizes[name] < MIN_NAMES},
    }
    first = table[table["review_date"] == table["review_date"].min()]
    return {
        "card": score(models, panel, families), "sizes": sizes, "folding": table,
        "kept": int((first["folded"] == first["label"]).sum()), "pooled": int((first["folded"] != first["label"]).sum()),
        "pools": int(first.loc[first["folded"] != first["label"], "folded"].nunique()),
    }


def countries(n_dates: int, n_assets: int, seed: int, n_countries: int = 5) -> dict:
    panel, truth = simulate_factor_panel(n_dates=n_dates, n_assets=n_assets, n_industries=6, n_styles=3, n_countries=n_countries, seed=seed)
    settings = dict(style_factors=STYLES, industry_col="industry", weight_col="mkt_cap")
    models = {
        "industries only": FactorRiskModel(**settings).fit(panel),
        "industries and countries": FactorRiskModel(country_col="country", **settings).fit(panel),
    }
    families = {"country": relative_portfolios(panel, "country", panel["mkt_cap"].unstack())}
    return {"card": score(models, panel, families), "sizes": truth["country"].value_counts()}


def print_industries(out: dict, n_assets: int) -> None:
    card, sizes = out["card"], out["sizes"]
    print(f"1. Industries: {n_assets} stocks, 6 sectors, {len(sizes)} finer industries of {sizes.min()} to {sizes.max()} stocks "
          f"({int((sizes >= MIN_NAMES).sum())} with {MIN_NAMES} or more).")
    print(f"   Folded: {out['kept']} industries keep a factor of their own, {out['pooled']} are pooled into the rest of their "
          f"sector ({out['pools']} pools).")
    print(f"   Bias statistics on {int(card['n_dates'].iloc[0])} one-day forecasts; 1.00 is calibrated, above 1 the risk was under-predicted.\n")
    print(f"{'':48s}industry against its sector      random      minimum variance")
    print(f"{'':37s}factors    {MIN_NAMES} stocks or more    fewer   long-short     bias   volatility")
    for name, row in card.iterrows():
        print(f"{name:38s}{int(row['factors']):6d}{row['large']:21.2f}{row['thin']:9.2f}{row['random long-short']:13.2f}"
              f"{row['min-var bias']:9.2f}{row['min-var vol']:13.1%}")


def print_countries(out: dict, n_assets: int) -> None:
    card, sizes = out["card"], out["sizes"]
    print(f"\n2. Countries: {n_assets} stocks, 6 industries, {len(sizes)} countries of {sizes.min()} to {sizes.max()} stocks.")
    print(f"   Bias statistics on {int(card['n_dates'].iloc[0])} one-day forecasts.\n")
    print(f"{'':48s}country against      random      minimum variance")
    print(f"{'':37s}factors         the market  long-short     bias   volatility")
    for name, row in card.iterrows():
        print(f"{name:38s}{int(row['factors']):6d}{row['country']:19.2f}{row['random long-short']:12.2f}"
              f"{row['min-var bias']:9.2f}{row['min-var vol']:13.1%}")


def main(n_dates: int = 600, n_assets: int = 400, seed: int = 1, n_fine: int = 30, n_countries: int = 5) -> dict:
    t0 = time.time()
    ind = industries(n_dates, n_assets, seed, n_fine)
    print_industries(ind, n_assets)
    n_world = max(3 * n_assets // 4, 4 * n_countries)
    cty = countries(n_dates, n_world, seed, n_countries)
    print_countries(cty, n_world)
    print(f"\n({time.time() - t0:.0f} seconds)")
    return {"industries": ind, "countries": cty}


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:4]]
    main(*args)
