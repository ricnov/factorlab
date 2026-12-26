"""
Do insiders and hedge funds show which stocks will earn more? New factors from the SEC's Forms 4 and 13F on the S&P 500
=========================================================================================================================
None of the catalogue's factors held on the S&P 500 from 2016 to 2026 after costs and multiple testing, and nearly all of
them are transformations of prices, volumes and accounts. This example tests factors on information none of them had: what
insiders do with their own shares, and what investment managers report to the SEC. Both sources are free and without a key.

    insider_opportunistic_trading   net purchases of insiders who do not trade by habit      (Cohen, Malloy and Pomorski 2012)
    insider_silence                 insiders who stopped a yearly sale                       (Hong and Li 2019)
    abnormal_fund_ownership         hedge-fund-like managers hold more than they used to     (Chen, Da and Huang 2019)
    fund_conviction                 how large the stock is in the books of these managers    (Anton, Cohen and Polk 2021)
    ownership_breadth_change        more managers hold the stock than a quarter before       (Chen, Hong and Stein 2002)
    net_arbitrage_trading           funds buying less short sellers selling                  (Chen, Da and Huang 2019)
    informed_agreement              funds, short sellers and insiders on the same side       (factorlab)
    asymmetric_residual_reversal    unexplained rises reverse, falls less                    (Baldi-Lanfranchi and others 2026)

The rules, written on 26 December 2026 BEFORE any return of these factors was computed
----------------------------------------------------------------------------------------
* Long the best fifth of the index members, short the worst fifth, equally weighted (rank weights for the two insider factors,
  which have many ties), traded one day after the value was known. Costs are those of `equity_factor_zoo_real_prices.py`; the
  short side pays 30 basis points a year. Direction and holding period are the catalogue's.
* Window A, from 4 January 2016: the factors that need no short interest. Window B, from 1 April 2019: `net_arbitrage_trading` and
  `informed_agreement`, because FINRA's short interest starts in 2018 and a year of it is needed first.
* A factor HOLDS when its net return is positive, its Romano-Wolf p-value among the factors of its window is at most 4% (window A) or
  1% (window B; together 5%), and what it earns beyond the market and the eight textbook styles has a t-statistic of at least 2.
* Reported next to it, whatever it says: each market period; what an investor who cannot sell short gets from the best fifth.

Data
----
SEC: Insider Transactions Data Sets (2006 on), Form 13F Data Sets (mid-2013 on; 30 to 110 MB each), fails-to-deliver files (they
translate the CUSIPs of Form 13F). Set SEC_USER_AGENT ("Your Name your@email"), which the SEC asks automated clients for. FINRA's
short interest needs the free credential of `short_selling_factors_real_prices.py`; without it window B is skipped.

Run:
    python examples/ownership_factors_real_prices.py                     # builds the panel, downloads about 4.5 GB once
    python examples/ownership_factors_real_prices.py --panel panel.pkl   # a panel saved before (pickle or csv)
    python examples/ownership_factors_real_prices.py --offline           # simulated market, no network
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.data.sources.sec_13f import (
    FUND_PANEL_COLUMNS,
    Sec13FClient,
    focused_managers,
    fund_books,
    fund_ownership_panel,
    fund_ownership_table,
)
from factorlab.data.sources.sec_fails import SecFailsClient, match_cusips
from factorlab.data.sources.sec_insiders import INSIDER_PANEL_COLUMNS, SecInsiderClient, insider_panel
from factorlab.factors.library.equity import EQUITY_FACTORS, compute_equity_factors, simulate_equity_panel

WINDOW_A = ["insider_opportunistic_trading", "insider_silence", "abnormal_fund_ownership", "fund_conviction", "ownership_breadth_change",
            "asymmetric_residual_reversal"]
WINDOW_B = ["net_arbitrage_trading", "informed_agreement"]
START = {"A": "2016-01-04", "B": "2019-04-01"}
LEVEL = {"A": 0.04, "B": 0.01}
ALPHA_T = 2.0
N_BOOT = 10_000
#: Companies of the panel whose insiders filed under another SEC number before (a new holding company, a merger): ticker -> former numbers.
FORMER_CIKS = {
    "APA": ["0000006769"], "AVGO": ["0001441634", "0001649338"], "BG": ["0001144519"], "BLK": ["0001364742"], "CI": ["0000701221"],
    "DD": ["0000030554"], "DINO": ["0000048039"], "DIS": ["0001001039"], "FTI": ["0001135152"], "GOOG": ["0001288776"],
    "ICE": ["0001174746"], "LIN": ["0000884905"], "LLL": ["0001039101"], "MDT": ["0000064670"], "NAVI": ["0001593538"], "PRGO": ["0000820096"],
    "SKYD": ["0000813828"], "VTRS": ["0000069499", "0001623613"], "WBA": ["0000104207"], "XOM": ["0000034088"], "XRX": ["0000108772"],
}


def say(*parts: Any) -> None:
    print(*parts, flush=True)


def short_selling_example() -> Any:
    """The short selling example, for its test, its long-only reading and FINRA's columns."""
    name = "short_selling_factors_real_prices"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# ====================================================================================================================
# 1. The data
# ====================================================================================================================
def former_numbers(panel: pd.DataFrame) -> Dict[str, list]:
    """`FORMER_CIKS` by the SEC number the panel gives the company (a number that is already the panel's own is left out)."""
    number = panel["cik"].dropna().groupby(level=1).last()
    return {number[t]: [c for c in old if c != number[t]] for t, old in FORMER_CIKS.items() if t in number.index and set(old) != {number[t]}}


def add_insiders(panel: pd.DataFrame, client: Optional[SecInsiderClient] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """The panel with the four insider columns, each value on the first session after the filing."""
    client = client or SecInsiderClient()
    former = former_numbers(panel)
    first = panel.index.get_level_values(0).min() - pd.DateOffset(years=4)
    ciks = set(panel["cik"].dropna().unique()) | {c for old in former.values() for c in old}
    columns = insider_panel(panel, client.trades(first, ciks=ciks), former_ciks=former)
    return panel.drop(columns=[c for c in INSIDER_PANEL_COLUMNS if c in panel.columns]).join(columns), columns.attrs["insiders"]


def add_fund_holdings(panel: pd.DataFrame, holdings: Optional[Sec13FClient] = None, fails: Optional[SecFailsClient] = None
                      ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """The panel with the columns of Form 13F, each quarter from the first session after its reporting deadline."""
    first = panel.index.get_level_values(0).min()
    numbers = match_cusips((fails or SecFailsClient()).fails(first), panel["close_unadj"])
    filings, positions = (holdings or Sec13FClient()).reports(first, cusips=numbers["cusip"].unique())
    books = fund_books(filings, positions, numbers, panel)
    focused = focused_managers(books)
    columns = fund_ownership_panel(panel.index, fund_ownership_table(books, focused))
    info = {**books.counts, "tickers with a CUSIP": numbers["asset"].nunique(), "focused managers": focused.sum(axis=1)}
    return panel.drop(columns=[c for c in FUND_PANEL_COLUMNS if c in panel.columns]).join(columns), info


def coverage(panel: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """Per year: the share of member rows with a value of each factor."""
    member = panel["in_universe"].astype(bool)
    return factors[member].notna().groupby(factors[member].index.get_level_values(0).year).mean()


# ====================================================================================================================
# 2. The tests
# ====================================================================================================================
def verdict(table: pd.DataFrame, level: float) -> pd.Series:
    held = (table["ann_net"] > 0) & (table["p_family"] <= level) & (table["alpha_t"] >= ALPHA_T)
    return pd.Series(np.where(held, "holds", "not shown"), index=table.index)


def run_study(panel: pd.DataFrame, starts: Mapping[str, Any] = START, periods: Optional[Mapping[str, Tuple[Any, Any]]] = None,
              n_boot: int = N_BOOT, extra: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Compute the factors on a panel that has the columns, and run every test of the rules above.

    `extra` adds factors computed elsewhere to window A (columns in the catalogue's direction, held 21 days).
    """
    short = short_selling_example()
    started = time.time()
    costs = short.zoo_example().trading_costs(panel)
    window_b = WINDOW_B if "short_interest" in panel.columns and panel["short_interest"].notna().any() else []
    names = WINDOW_A + window_b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        factors = compute_equity_factors(panel, names=[*names, *short.STYLES], universe_col="in_universe", return_col="ret")
    window_a = list(WINDOW_A)
    if extra is not None:
        factors, window_a = factors.join(extra), window_a + list(extra.columns)
    say(f"   {len(window_a) + len(window_b)} factors and {len(short.STYLES)} textbook styles computed ({time.time() - started:.0f}s)")
    started = time.time()
    out: Dict[str, Any] = {"coverage": coverage(panel, factors[window_a + window_b])}
    days = panel.index.get_level_values(0)
    for window, chosen in (("A", window_a), ("B", window_a + window_b)):
        if window == "B" and not window_b:
            continue
        keep = days >= pd.Timestamp(starts[window]) - pd.Timedelta(days=400)
        table, result = short.main_test(factors[keep], panel[keep], costs[keep], chosen, starts[window], periods or {}, n_boot)
        table["verdict_of_window"] = verdict(table, LEVEL[window])
        judged = window_a if window == "A" else window_b
        out[window] = {"table": table, "judged": judged, "by_period": result.by_period.loc[chosen], "settings": result.settings,
                       "net_returns": result.net_returns[chosen]}
    out["long_only"] = pd.DataFrame({
        name: short.without_short_selling(factors[name], panel, costs, _spec(name)[0], _spec(name)[1],
                                          starts["B" if name in window_b else "A"]) for name in window_a + window_b}).T
    say(f"   tests ({time.time() - started:.0f}s)")
    return out


def _spec(name: str) -> Tuple[int, int]:
    return (EQUITY_FACTORS[name].sign, EQUITY_FACTORS[name].holding_bars) if name in EQUITY_FACTORS else (1, 21)


# ====================================================================================================================
# 3. The report
# ====================================================================================================================
def print_report(out: Mapping[str, Any]) -> None:
    for window in ("A", "B"):
        if window not in out:
            say(f"\nWindow {window}: skipped, the panel has no short interest.")
            continue
        part = out[window]
        table, settings = part["table"].loc[part["judged"]], part["settings"]
        say(f"\nWindow {window}, {settings['start']:%d %b %Y} to {settings['end']:%d %b %Y} ({settings['years']:.1f} years); p-values among "
            f"{len(part['table'])} factors, level {LEVEL[window]:.0%}")
        say(f"   {'factor':<32}{'gross':>7}{'net':>7}{'Sharpe':>8}{'t':>6}{'t alpha':>9}{'IC':>8}{'t IC':>6}{'turnover':>10}{'p family':>10}  verdict")
        for name, row in table.iterrows():
            say(f"   {name:<32}{row['ann_gross'] * 100:>6.1f}%{row['ann_net'] * 100:>6.1f}%{row['net_sharpe']:>8.2f}{row['net_t']:>6.1f}"
                f"{row['alpha_t']:>9.1f}{row['ic']:>8.3f}{row['ic_t']:>6.1f}{row['ann_turnover']:>9.1f}x{row['p_family']:>10.2f}  {row['verdict_of_window']}")
        se = float(table["se_sharpe"].iloc[0])
        say(f"   One standard error of a yearly Sharpe ratio over this window is {se:.2f}.")
        by_period = part["by_period"].loc[part["judged"]]
        names = [c for c in by_period.columns if c != "all" and by_period[c].notna().any()]
        if names:
            say("   Net Sharpe ratio by period")
            say("   " + f"{'':<32}" + "".join(f"{p[:14]:>15}" for p in names))
            for name, row in by_period.iterrows():
                say("   " + f"{name:<32}" + "".join(f"{row[p]:>15.2f}" for p in names))
    say("\nFor an investor who only buys: yearly return above the equally weighted members")
    for name, row in out["long_only"].iterrows():
        say(f"   {name:<32} best fifth, after costs {row['least shorted'] * 100:+.1f}% (t {row['least shorted, t']:+.1f});  "
            f"all but the worst fifth, before costs {row['without the most shorted'] * 100:+.1f}% (t {row['without the most shorted, t']:+.1f})")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default=None, metavar="FILE", help="research panel saved before (pickle or csv); default: build it")
    parser.add_argument("--finra-store", default=None, metavar="DIR", help="read FINRA's short interest from a copy of a store")
    parser.add_argument("--offline", action="store_true", help="run on a simulated market (no network)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help="bootstrap draws (default %(default)s)")
    parser.add_argument("--save", default=None, metavar="FILE", help="pickle every table and the daily returns to FILE")
    args = parser.parse_args(argv)
    short = short_selling_example()
    if args.offline:
        say("Simulated market: the ownership columns are noise, so nothing should hold.")
        panel = simulate_equity_panel(n_dates=900, n_assets=80, seed=3)
        days = panel.index.get_level_values(0).unique()
        out = run_study(panel, starts={"A": days[300], "B": days[450]}, n_boot=args.n_boot)
    else:
        say("The S&P 500 panel")
        panel = short.read_panel(args.panel) if args.panel else short.zoo_example().build_research_panel()[0]
        say(f"   {len(panel):,} rows, {panel.index.get_level_values(1).nunique()} tickers")
        panel, insiders = add_insiders(panel)
        say(f"   Insider trades: {insiders}")
        panel, funds = add_fund_holdings(panel)
        managers = funds.pop("focused managers")
        say(f"   Form 13F: {funds}; focused managers {managers[managers > 0].min():.0f} to {managers.max():.0f}")
        if args.finra_store or os.environ.get("FINRA_API_CLIENT_ID"):
            from factorlab.data.sources import FinraApiClient

            panel, _ = short.add_short_selling(panel, FinraApiClient(cache_dir=args.finra_store, offline=args.finra_store is not None))
        out = run_study(panel, periods=short.zoo_example().risk_example().PERIODS, n_boot=args.n_boot)
    print_report(out)
    if args.save:
        with open(args.save, "wb") as handle:
            pickle.dump(out, handle)
        say(f"\nSaved to {args.save}")
    return out


if __name__ == "__main__":
    main()
