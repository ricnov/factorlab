"""
Survivorship-Aware US Equity Panel from Free Data Sources
=========================================================

Builds a point-in-time ``(date, ticker)`` research panel without any paid data:

  Step 1 : S&P 500 membership through time, removed companies included (Wikipedia)
  Step 2 : Daily prices for every company that was ever a member (Yahoo Finance)
  Step 3 : Fundamentals keyed on their SEC filing date, plus SIC industries (SEC EDGAR)
  Step 4 : Risk-free rate (FRED) and survivorship-free benchmark factors (Ken French library)
  Step 5 : Survivorship audit: which historical members have no prices, and how much that matters
  Step 6 : A point-in-time book-to-market signal restricted to each day's index members

The audit in step 5 is the point of the exercise. Yahoo Finance has no prices for
most companies that were delisted, so a part of the historical index is missing.
The panel says so explicitly instead of pretending the survivors are the index.

With ``--delisted-prices`` the stocks Yahoo no longer has are asked from Tiingo and
Massive, which keep delisted stocks (free API keys in TIINGO_API_KEY and
MASSIVE_API_KEY). Tiingo allows 50 requests an hour, so a long history fills up
over a few runs; each run continues from the cache and the audit shows what is left.

Usage
-----
  export SEC_USER_AGENT="Your Name you@example.com"     # the SEC requires this of automated clients
  python3 examples/free_equity_data_layer.py --start 2018-01-01
  python3 examples/free_equity_data_layer.py --start 2018-01-01 --max-names 60   # quick look
  python3 examples/free_equity_data_layer.py --start 2018-01-01 --delisted-prices
"""

from __future__ import annotations

import argparse
import warnings
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd

from factorlab.data.sources import (
    EdgarClient,
    FredClient,
    KenFrenchLibrary,
    delisting_aware_price_loader,
    fetch_sp500_universe,
    load_us_equity_panel,
)
from factorlab.data.universe import PointInTimeUniverse, SurvivorshipBiasWarning, UniverseFilter


def build_panel(
    start: str,
    end: Optional[str] = None,
    universe: Optional[PointInTimeUniverse] = None,
    edgar: Optional[EdgarClient] = None,
    fred: Optional[FredClient] = None,
    french: Optional[KenFrenchLibrary] = None,
    price_loader: Optional[Callable[..., pd.DataFrame]] = None,
    max_names: Optional[int] = None,
    cache_dir: Optional[str] = None,
    delisted_prices: bool = False,
) -> Dict[str, Any]:
    """Run the six steps and return the panel, the audit and the benchmark comparison."""
    last = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()

    # Step 1: who was in the index on each date, including the companies that have since left.
    if universe is None:
        universe = fetch_sp500_universe(start=start)
    if max_names is not None:
        # A subset keeps the demo fast. Departed names are taken first so the audit still has something to show.
        departed = universe.departed(since=start)
        current = [i for i in universe.ever_members(start, last) if i not in set(departed)]
        universe = universe.restrict((departed + current)[:max_names])
    members_then, members_now = universe.members(start), universe.members(last)
    print(f"Universe '{universe.name}': {len(universe.ever_members(start, last))} companies were members at some point,")
    print(f"  {len(members_then)} on {pd.Timestamp(start).date()}, {len(members_now)} on {last.date()}, "
          f"{len(universe.departed(as_of=last, since=start))} left in between.")

    # Steps 2-4: prices, point-in-time fundamentals, industries and the risk-free rate in one panel.
    edgar = edgar or EdgarClient(cache_dir=cache_dir)
    fred = fred or FredClient(cache_dir=cache_dir)
    french = french or KenFrenchLibrary(cache_dir=cache_dir)
    risk_free = fred.risk_free_rate(start, last.strftime("%Y-%m-%d"))
    if price_loader is None and delisted_prices:
        # Yahoo first, then Tiingo and Massive for the members Yahoo has no prices for.
        price_loader = delisting_aware_price_loader(universe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SurvivorshipBiasWarning)       # printed in full below instead
        warnings.filterwarnings("ignore", message=".*no CIK in the SEC's current ticker list.*")
        panel = load_us_equity_panel(
            universe, start, last, edgar=edgar, risk_free=risk_free, price_loader=price_loader, on_bias="warn"
        )

    # Step 5: the audit. Read it before reading any backtest number.
    report = panel.attrs["survivorship"]
    print()
    print(report.summary())
    if panel.attrs.get("source_counts"):
        print(f"Tickers by price source: {dict(panel.attrs['source_counts'])}")
        if panel.attrs.get("not_fetched"):
            print(f"  {len(panel.attrs['not_fetched'])} more are waiting for Tiingo's hourly allowance: run again later.")

    # Step 6: book-to-market from filing-dated book equity and split-consistent market cap,
    # kept only on the days a company was actually in the index.
    panel["book_to_market"] = (panel["book_equity"] / panel["mkt_cap"]).where(panel["mkt_cap"] > 0.0)
    panel = UniverseFilter(universe, filter_col="book_to_market").fit_transform(panel)
    covered = panel["book_to_market"].notna().groupby(level=0).sum()
    print()
    print(f"Book-to-market available for {int(covered.iloc[-1])} of {len(members_now)} members on the last day.")

    # How far does the surviving sample drift from the survivorship-free CRSP market?
    close = panel["close"].unstack("ticker")
    member = panel["in_universe"].unstack("ticker").reindex_like(close).eq(True)
    daily = close.pct_change(fill_method=None).where(member.shift(1, fill_value=False))
    sample_return = daily.mean(axis=1).dropna()
    factors = french.factors("ff3", "daily", start=start, end=last)
    market = (factors["Mkt-RF"] + factors["RF"]).reindex(sample_return.index).dropna()
    comparison = None
    if len(market) > 20:
        ours = float((1.0 + sample_return.reindex(market.index)).prod() ** (252.0 / len(market)) - 1.0)
        crsp = float((1.0 + market).prod() ** (252.0 / len(market)) - 1.0)
        comparison = {"sample_equal_weighted": ours, "crsp_market": crsp, "days": int(len(market))}
        print(f"Annualised return over the {len(market)} days both series cover: equal-weighted sample "
              f"{ours:+.1%}, CRSP market (all listed stocks, delistings included) {crsp:+.1%}.")
        print("  The two differ in weighting and breadth as well, so read the gap as context, not as a bias estimate.")

    return {"panel": panel, "universe": universe, "report": report, "benchmark": comparison}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="2018-01-01", help="first date of the panel")
    parser.add_argument("--end", default=None, help="last date of the panel (default: today)")
    parser.add_argument("--max-names", type=int, default=None, help="limit the number of companies, for a quick run")
    parser.add_argument("--cache-dir", default=None, help="where downloads are cached (default: ~/.cache/factorlab)")
    parser.add_argument("--output", default=None, help="write the panel to this .csv.gz file")
    parser.add_argument("--delisted-prices", action="store_true",
                        help="ask Tiingo and Massive for the stocks Yahoo no longer has (needs their API keys)")
    args = parser.parse_args()

    result = build_panel(args.start, args.end, max_names=args.max_names, cache_dir=args.cache_dir,
                         delisted_prices=args.delisted_prices)
    panel = result["panel"]
    numeric = panel.select_dtypes(include=[np.number])
    print()
    print(f"Panel: {len(panel):,} rows, {panel.index.get_level_values(1).nunique()} tickers, {len(numeric.columns)} numeric columns.")
    if args.output:
        panel.reset_index().to_csv(args.output, index=False, compression="gzip")
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
