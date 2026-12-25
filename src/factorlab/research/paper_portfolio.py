"""
Paper portfolio: a ledger that carries a hypothetical portfolio from one daily run to the next.

A daily script that builds a fresh portfolio from cash every day tells nothing about how its
forecasts and its risk numbers hold up. This module keeps the missing memory in one JSON file:

* **positions and cash** in whole (or fractional) shares, marked to market at each close;
* **pending orders**: the orders of one run are filled at the close of the *next* trading day,
  with the broker's commission (and its minimum per order), the half-spread and purchase taxes;
* **corporate actions**: cash dividends are credited on the ex-date, splits rescale the shares;
* **a benchmark account** invested at the same close as the first fills;
* **the forecasts of each run**, so that their realised information coefficient can be read
  once the horizon has passed, next to the calibrated value the run assumed;
* **the predicted volatility and tracking error of the holdings**, so that the realised returns
  can be standardised into the bias statistic of the risk model (1 = well calibrated).

Everything is a plain function on a ``dict`` (the ledger) and pandas inputs; nothing here
downloads data or depends on a particular example script.

Conventions
-----------
``closes`` is a wide frame (dates x tickers) of close prices that carry no dividend adjustment
and are expressed in the share basis of the day of the run (Yahoo's ``Close`` column: adjusted
for splits, not for dividends). ``total_returns`` is the matching frame of daily total returns
(from dividend-adjusted closes). The cash dividend per share on day ``d`` is then
``close[d-1] * (1 + total_return[d]) - close[d]``, and a split between two runs shows as a
change of the stored close of the last mark date when it is read again in the new share basis.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "LEDGER_VERSION",
    "new_ledger",
    "load_ledger",
    "save_ledger",
    "ledger_holdings",
    "roll_forward",
    "set_pending_orders",
    "record_run",
    "history_frame",
    "realised_forecast_ic",
    "paper_scorecard",
]

LEDGER_VERSION = 1
ANN_FACTOR = 252
# A change of the stored close larger than this (when read again in the new share basis) is a split or a stock
# dividend; smaller differences are data revisions and are ignored.
SPLIT_TOLERANCE = 0.02
# A dividend smaller than this share of the price is rounding noise of the adjusted closes.
MIN_DIVIDEND_YIELD = 0.0003
MAX_HISTORY_ROWS = 2600
MAX_FORECAST_RUNS = 520
MAX_EVENTS = 400


def _ts(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def _iso(value: Any) -> str:
    return _ts(value).strftime("%Y-%m-%d")


def _f(value: Any, digits: int = 6) -> Optional[float]:
    """JSON-safe float (``None`` for missing or non-finite values)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def new_ledger(
    market: str,
    currency: str,
    capital: float,
    inception_date: Any,
    benchmark: str = "",
    portfolio_mode: str = "",
    fractional: bool = False,
) -> Dict[str, Any]:
    """An empty ledger: ``capital`` in cash on ``inception_date``, no positions."""
    cap = float(capital)
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"capital must be finite and > 0, got {capital!r}.")
    day = _iso(inception_date)
    return {
        "version": LEDGER_VERSION,
        "market": str(market),
        "currency": str(currency),
        "benchmark": str(benchmark),
        "portfolio_mode": str(portfolio_mode),
        "fractional": bool(fractional),
        "inception_date": day,
        "initial_capital": cap,
        "cash": cap,
        "positions": {},
        "last_prices": {},
        "last_mark_date": day,
        "benchmark_nav": cap,
        "benchmark_start_date": None,
        "pending_orders": [],
        "risk_forecast": None,
        "history": [
            {
                "date": day,
                "nav": cap,
                "cash": cap,
                "invested": 0.0,
                "n_positions": 0,
                "ret": None,
                "bench_ret": None,
                "benchmark_nav": cap,
                "traded": 0.0,
                "costs": 0.0,
                "dividends": 0.0,
                "pred_vol_ann": None,
                "pred_te_ann": None,
            }
        ],
        "forecasts": [],
        "events": [],
    }


def load_ledger(path: Any) -> Optional[Dict[str, Any]]:
    """Read a ledger file; ``None`` when the file does not exist."""
    p = Path(path)
    if not p.is_file():
        return None
    ledger = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(ledger, dict) or int(ledger.get("version", 0)) != LEDGER_VERSION:
        raise ValueError(
            f"{p} is not a paper-portfolio ledger of version {LEDGER_VERSION}; move it away to start a new one."
        )
    return ledger


def save_ledger(ledger: Mapping[str, Any], path: Any) -> Path:
    """Write the ledger atomically (temporary file, then rename)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(ledger, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(p)
    return p


def ledger_holdings(ledger: Mapping[str, Any]) -> Tuple[pd.Series, float]:
    """Current positions in shares (non-zero only) and the cash balance."""
    pos = {str(k): float(v) for k, v in dict(ledger.get("positions", {})).items() if abs(float(v)) > 1e-12}
    return pd.Series(pos, dtype=float).sort_index(), float(ledger.get("cash", 0.0))


def _event(ledger: Dict[str, Any], date: Any, kind: str, text: str, **extra: Any) -> Dict[str, Any]:
    ev = {"date": _iso(date), "kind": kind, "text": text, **extra}
    ledger.setdefault("events", []).append(ev)
    del ledger["events"][:-MAX_EVENTS]
    return ev


def _nav(ledger: Mapping[str, Any]) -> float:
    prices = ledger.get("last_prices", {})
    invested = sum(float(sh) * float(prices.get(t, 0.0) or 0.0) for t, sh in ledger.get("positions", {}).items())
    return float(ledger.get("cash", 0.0)) + invested


def _apply_share_basis(ledger: Dict[str, Any], closes: pd.DataFrame, mark_date: pd.Timestamp) -> List[Dict[str, Any]]:
    """Rescale shares (and pending orders) of stocks whose stored close no longer matches the panel's."""
    events: List[Dict[str, Any]] = []
    if mark_date not in closes.index:
        return events
    row = closes.loc[mark_date]
    # Close of the mark date as the ledger saw it: the mark price of a holding, the reference price of an order
    stored: Dict[str, Any] = {
        str(o["ticker"]): o.get("ref_price")
        for o in ledger.get("pending_orders", [])
        if _ts(o["decision_date"]) == mark_date
    }
    stored.update(dict(ledger.get("last_prices", {})))
    names = set(ledger.get("positions", {})) | {str(o["ticker"]) for o in ledger.get("pending_orders", [])}
    for t in sorted(names):
        old_px = stored.get(t)
        new_px = row.get(t, np.nan) if t in row.index else np.nan
        if old_px is None or not np.isfinite(new_px) or float(new_px) <= 0.0 or float(old_px) <= 0.0:
            continue
        ratio = float(old_px) / float(new_px)
        if abs(ratio - 1.0) <= SPLIT_TOLERANCE:
            continue
        cash_in_lieu = 0.0
        if t in ledger["positions"]:
            new_sh = float(ledger["positions"][t]) * ratio
            if not ledger.get("fractional", False):
                whole = math.floor(new_sh + 1e-9) if new_sh >= 0.0 else math.ceil(new_sh - 1e-9)
                cash_in_lieu = (new_sh - whole) * float(new_px)
                new_sh = float(whole)
            ledger["positions"][t] = round(new_sh, 6)
            ledger["cash"] = float(ledger["cash"]) + cash_in_lieu
        for order in ledger.get("pending_orders", []):
            if str(order["ticker"]) == t:
                scaled = float(order["shares"]) * ratio
                order["shares"] = round(scaled, 6) if ledger.get("fractional", False) else float(round(scaled))
                order["ref_price"] = _f(new_px, 4)
        if t in ledger["positions"]:
            ledger["last_prices"][t] = float(new_px)
        events.append(
            _event(
                ledger,
                mark_date,
                "split",
                f"{t}: share basis changed by a factor {ratio:.4g} (split or stock dividend)",
                ticker=t,
                ratio=_f(ratio),
                cash_in_lieu=_f(cash_in_lieu, 2),
            )
        )
    return events


def _fill_orders(
    ledger: Dict[str, Any],
    date: pd.Timestamp,
    prices: Mapping[str, float],
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Fill the pending orders decided before ``date`` at ``prices``; returns (traded value, costs, fills)."""
    due = [o for o in ledger.get("pending_orders", []) if _ts(o["decision_date"]) < date]
    if not due:
        return 0.0, 0.0, []
    ledger["pending_orders"] = [o for o in ledger["pending_orders"] if _ts(o["decision_date"]) >= date]
    fractional = bool(ledger.get("fractional", False))
    traded = 0.0
    costs = 0.0
    fills: List[Dict[str, Any]] = []
    # Sells first: their proceeds fund the buys
    for order in sorted(due, key=lambda o: float(o["shares"])):
        t = str(order["ticker"])
        shares = float(order["shares"])
        px = prices.get(t)
        if px is None or not math.isfinite(float(px)) or float(px) <= 0.0:
            px = ledger.get("last_prices", {}).get(t) or order.get("ref_price")
        if px is None or not math.isfinite(float(px)) or float(px) <= 0.0 or abs(shares) < 1e-12:
            _event(ledger, date, "unfilled", f"{t}: order of {shares:g} shares not filled (no price)", ticker=t)
            continue
        px = float(px)
        held = float(ledger["positions"].get(t, 0.0))
        rate = float(order.get("commission_rate", 0.0)) + float(order.get("half_spread", 0.0))
        min_comm = float(order.get("min_commission", 0.0))
        comm_rate = float(order.get("commission_rate", 0.0))
        tax_rate = float(order.get("tax_rate", 0.0)) if shares > 0.0 else 0.0
        note = ""
        if shares < 0.0 and not bool(order.get("allow_short", False)):
            # A long-only account cannot sell more than it holds
            if -shares > held + 1e-9:
                shares = -max(held, 0.0)
                note = "cut to the shares held"
        if shares > 0.0 and not bool(order.get("allow_short", False)):
            # A cash account cannot spend more than it has
            def _cash_needed(n: float) -> float:
                value = n * px
                return value * (1.0 + rate + tax_rate) + max(min_comm - value * comm_rate, 0.0)

            cash = float(ledger["cash"])
            if _cash_needed(shares) > cash + 1e-9:
                unit = px * (1.0 + rate + tax_rate)
                affordable = max((cash - min_comm) / unit, 0.0) if unit > 0.0 else 0.0
                affordable = math.floor(affordable * 1e4) / 1e4 if fractional else float(math.floor(affordable))
                while affordable > 0.0 and _cash_needed(affordable) > cash + 1e-9:
                    affordable = affordable - (1e-4 if fractional else 1.0)
                shares = max(min(shares, affordable), 0.0)
                note = "cut to the cash available"
        if abs(shares) < 1e-12:
            _event(ledger, date, "unfilled", f"{t}: order not filled ({note or 'nothing to trade'})", ticker=t)
            continue
        value = abs(shares) * px
        commission = max(min_comm, value * comm_rate)
        cost = commission + value * float(order.get("half_spread", 0.0)) + value * tax_rate
        ledger["cash"] = float(ledger["cash"]) - shares * px - cost
        new_sh = held + shares
        if abs(new_sh) < 1e-9:
            ledger["positions"].pop(t, None)
        else:
            ledger["positions"][t] = round(new_sh, 6)
        ledger["last_prices"][t] = px
        traded += value
        costs += cost
        fill = {
            "date": _iso(date),
            "ticker": t,
            "shares": _f(shares),
            "price": _f(px, 4),
            "ref_price": _f(order.get("ref_price"), 4),
            "cost": _f(cost, 4),
            "decision_date": str(order["decision_date"]),
        }
        if note:
            fill["note"] = note
        fills.append(fill)
    return traded, costs, fills


def roll_forward(
    ledger: Dict[str, Any],
    closes: pd.DataFrame,
    total_returns: Optional[pd.DataFrame],
    benchmark_ret: Optional[pd.Series],
    as_of: Any,
) -> Dict[str, Any]:
    """
    Advance the ledger from its last mark date to ``as_of`` along the dates of ``closes``.

    On each new date, in this order: dividends of the shares held overnight are credited, the pending
    orders decided on an earlier date are filled at that date's close, and the account is marked to market.
    The benchmark account starts to earn ``benchmark_ret`` on the day after the first fills.

    Returns ``{"n_days", "fills", "dividends", "events"}`` for the days added. A run on the last mark date
    adds nothing; a run on an earlier date raises ``ValueError`` (the ledger cannot be rewound).
    """
    as_of_ts = _ts(as_of)
    last = _ts(ledger["last_mark_date"])
    if as_of_ts < last:
        raise ValueError(
            f"The paper-portfolio ledger is marked at {last.date()}, later than this run's date {as_of_ts.date()}; "
            "a ledger cannot be rewound. Use another report directory for a run in the past."
        )
    closes = closes.sort_index()
    closes.index = pd.DatetimeIndex(closes.index).normalize()
    closes.columns = closes.columns.astype(str)
    if total_returns is not None:
        total_returns = total_returns.sort_index()
        total_returns.index = pd.DatetimeIndex(total_returns.index).normalize()
        total_returns.columns = total_returns.columns.astype(str)
    if benchmark_ret is not None:
        benchmark_ret = benchmark_ret.sort_index()
        benchmark_ret.index = pd.DatetimeIndex(benchmark_ret.index).normalize()

    out: Dict[str, Any] = {"n_days": 0, "fills": [], "dividends": 0.0, "events": []}
    out["events"].extend(_apply_share_basis(ledger, closes, last))
    new_dates = [d for d in closes.index if last < d <= as_of_ts]
    risk_fc = ledger.get("risk_forecast")
    for d in new_dates:
        row = closes.loc[d]
        prev_nav = _nav(ledger)
        prev_bench = float(ledger.get("benchmark_nav", ledger["initial_capital"]))

        # 1. Cash dividends on the shares held overnight
        div_cash = 0.0
        if total_returns is not None and d in total_returns.index:
            tr_row = total_returns.loc[d]
            for t, sh in list(ledger["positions"].items()):
                prev_px = ledger["last_prices"].get(t)
                px = row.get(t, np.nan) if t in row.index else np.nan
                tr = tr_row.get(t, np.nan) if t in tr_row.index else np.nan
                if prev_px is None or not np.isfinite(px) or not np.isfinite(tr) or float(prev_px) <= 0.0:
                    continue
                per_share = float(prev_px) * (1.0 + float(tr)) - float(px)
                if per_share > MIN_DIVIDEND_YIELD * float(prev_px):
                    div_cash += per_share * float(sh)
        ledger["cash"] = float(ledger["cash"]) + div_cash

        # 2. Fills of the orders decided on an earlier date, at this close
        px_today = {str(t): float(v) for t, v in row.items() if np.isfinite(v) and float(v) > 0.0}
        had_fills_before = ledger.get("benchmark_start_date") is not None
        traded, costs, fills = _fill_orders(ledger, d, px_today)
        if fills and not had_fills_before:
            ledger["benchmark_start_date"] = _iso(d)

        # 3. Mark to market (a stock without a close today keeps its last price)
        for t in list(ledger["positions"]):
            if t in px_today:
                ledger["last_prices"][t] = px_today[t]
        ledger["last_prices"] = {t: p for t, p in ledger["last_prices"].items() if t in ledger["positions"]}
        nav = _nav(ledger)
        invested = nav - float(ledger["cash"])

        bench_r: Optional[float] = None
        if had_fills_before and benchmark_ret is not None and d in benchmark_ret.index:
            b = float(benchmark_ret.loc[d])
            if math.isfinite(b):
                bench_r = b
                ledger["benchmark_nav"] = prev_bench * (1.0 + b)
        use_fc = risk_fc if (risk_fc and _ts(risk_fc["date"]) == _ts(ledger["last_mark_date"])) else None
        ledger["history"].append(
            {
                "date": _iso(d),
                "nav": _f(nav, 4),
                "cash": _f(ledger["cash"], 4),
                "invested": _f(invested, 4),
                "n_positions": int(len(ledger["positions"])),
                "ret": _f(nav / prev_nav - 1.0, 8) if prev_nav > 0.0 else None,
                "bench_ret": _f(bench_r, 8),
                "benchmark_nav": _f(ledger["benchmark_nav"], 4),
                "traded": _f(traded, 4),
                "costs": _f(costs, 4),
                "dividends": _f(div_cash, 4),
                # Risk predicted on the previous mark date for the holdings carried through this day
                "pred_vol_ann": _f(use_fc.get("vol_ann")) if use_fc else None,
                "pred_te_ann": _f(use_fc.get("te_ann")) if use_fc else None,
            }
        )
        ledger["last_mark_date"] = _iso(d)
        out["n_days"] += 1
        out["fills"].extend(fills)
        out["dividends"] += div_cash
    del ledger["history"][:-MAX_HISTORY_ROWS]
    ledger["cash"] = round(float(ledger["cash"]), 6)
    return out


def set_pending_orders(
    ledger: Dict[str, Any],
    orders: pd.DataFrame,
    decision_date: Any,
    commission_rate: float = 0.0,
    min_commission: float = 0.0,
    half_spread: Optional[pd.Series] = None,
    tax_rate: Optional[pd.Series] = None,
    allow_short: bool = False,
) -> int:
    """
    Replace the pending orders by the orders of this run (filled at the next trading day's close).

    ``orders`` is indexed by ticker with a signed ``trade_shares`` column (and optionally ``price``, the
    reference close of the decision date). ``half_spread`` and ``tax_rate`` (purchase tax, buys only) are
    decimals per ticker. Returns the number of orders stored.
    """
    day = _iso(decision_date)
    if _ts(day) != _ts(ledger["last_mark_date"]):
        raise ValueError(
            f"Orders decided on {day} cannot be queued on a ledger marked at {ledger['last_mark_date']}; "
            "call roll_forward to that date first."
        )
    pending: List[Dict[str, Any]] = []
    if orders is not None and len(orders) and "trade_shares" in orders.columns:
        for t, rec in orders.iterrows():
            shares = float(pd.to_numeric(rec["trade_shares"], errors="coerce"))
            if not math.isfinite(shares) or abs(shares) < 1e-9:
                continue
            name = str(t)
            pending.append(
                {
                    "ticker": name,
                    "shares": round(shares, 6),
                    "decision_date": day,
                    "ref_price": _f(rec.get("price"), 4),
                    "commission_rate": float(commission_rate),
                    "min_commission": float(min_commission),
                    "half_spread": float(half_spread.get(name, 0.0)) if half_spread is not None else 0.0,
                    "tax_rate": float(tax_rate.get(name, 0.0)) if tax_rate is not None else 0.0,
                    "allow_short": bool(allow_short),
                }
            )
    for order in pending:
        for key in ("half_spread", "tax_rate"):
            if not math.isfinite(order[key]) or order[key] < 0.0:
                order[key] = 0.0
    ledger["pending_orders"] = pending
    return len(pending)


def record_run(
    ledger: Dict[str, Any],
    date: Any,
    scores: Optional[pd.Series] = None,
    expected_ic: Optional[float] = None,
    held_vol_ann: Optional[float] = None,
    held_te_ann: Optional[float] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Store what this run forecast: the cross-section of ``scores`` (for the realised IC), the IC the run
    assumed, and the predicted volatility and tracking error of the *holdings* carried into the next day.
    A second run on the same date replaces the first.
    """
    day = _iso(date)
    ledger["risk_forecast"] = {"date": day, "vol_ann": _f(held_vol_ann), "te_ann": _f(held_te_ann)}
    if scores is not None and len(scores):
        clean = pd.to_numeric(scores, errors="coerce").dropna()
        entry: Dict[str, Any] = {
            "date": day,
            "expected_ic": _f(expected_ic),
            "scores": {str(t): round(float(v), 4) for t, v in clean.items()},
        }
        if extra:
            entry.update({str(k): v for k, v in extra.items()})
        ledger["forecasts"] = [f for f in ledger.get("forecasts", []) if f.get("date") != day] + [entry]
        del ledger["forecasts"][:-MAX_FORECAST_RUNS]


def history_frame(ledger: Mapping[str, Any]) -> pd.DataFrame:
    """The daily history as a frame indexed by date."""
    hist = pd.DataFrame(list(ledger.get("history", [])))
    if hist.empty:
        return hist
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.drop_duplicates("date", keep="last").set_index("date").sort_index()
    for col in hist.columns:
        hist[col] = pd.to_numeric(hist[col], errors="coerce")
    return hist


def realised_forecast_ic(
    ledger: Mapping[str, Any],
    adjusted_close: pd.DataFrame,
    horizons: Sequence[int] = (5, 21),
    min_names: int = 5,
) -> pd.DataFrame:
    """
    Rank IC of each stored forecast against the total return over the following ``h`` trading days.

    Only forecasts whose horizon has fully passed are scored. Returns one row per horizon with the number of
    forecasts scored, the mean realised IC, a t-statistic on non-overlapping blocks (``n / h`` effective
    observations), the share of positive ICs and the mean IC the runs assumed.
    """
    px = adjusted_close.sort_index()
    px.index = pd.DatetimeIndex(px.index).normalize()
    px.columns = px.columns.astype(str)
    dates = px.index
    rows: List[Dict[str, Any]] = []
    for h in horizons:
        ics: List[float] = []
        assumed: List[float] = []
        for fc in ledger.get("forecasts", []):
            d = _ts(fc["date"])
            if d not in dates:
                continue
            i0 = int(dates.get_loc(d))
            if i0 + int(h) >= len(dates):
                continue
            s = pd.Series(fc.get("scores", {}), dtype=float)
            names = [t for t in s.index if t in px.columns]
            if len(names) < min_names:
                continue
            fwd = px[names].iloc[i0 + int(h)] / px[names].iloc[i0] - 1.0
            both = pd.concat([s.reindex(names), fwd], axis=1).dropna()
            if len(both) < min_names or both.iloc[:, 0].nunique() < 2 or both.iloc[:, 1].nunique() < 2:
                continue
            ics.append(float(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank())))
            if fc.get("expected_ic") is not None:
                assumed.append(float(fc["expected_ic"]))
        n = len(ics)
        mean_ic = float(np.mean(ics)) if n else np.nan
        sd = float(np.std(ics, ddof=1)) if n > 1 else np.nan
        n_eff = max(n / float(h), 1.0) if n else 0.0
        t_stat = mean_ic / (sd / math.sqrt(n_eff)) if (n > 1 and sd > 0.0 and n_eff >= 2.0) else np.nan
        rows.append(
            {
                "horizon": int(h),
                "n_forecasts": n,
                "realised_ic": mean_ic,
                "t_stat": t_stat,
                "share_positive": float(np.mean(np.asarray(ics) > 0.0)) if n else np.nan,
                "assumed_ic": float(np.mean(assumed)) if assumed else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("horizon") if rows else pd.DataFrame()


def _bias(returns: pd.Series, pred_ann: pd.Series) -> Tuple[float, int]:
    """Bias statistic: standard deviation of the returns standardised by their predicted volatility."""
    sigma = pred_ann / math.sqrt(float(ANN_FACTOR))
    z = (returns / sigma.where(sigma > 1e-8)).replace([np.inf, -np.inf], np.nan).dropna()
    n = int(len(z))
    if n < 2:
        return float("nan"), n
    # Deviations from zero: a daily mean return is not estimated from so few days
    return float(np.sqrt(np.mean(np.square(z.to_numpy(dtype=float))))), n


def paper_scorecard(
    ledger: Mapping[str, Any],
    adjusted_close: Optional[pd.DataFrame] = None,
    horizons: Sequence[int] = (5, 21),
    min_days: int = 60,
) -> Dict[str, Any]:
    """
    What the paper portfolio has shown so far: value against the benchmark account, realised against
    predicted risk, trading costs, and the realised IC of the stored forecasts.

    ``enough_history`` is ``False`` under ``min_days`` invested days: the numbers are then shown for
    information and say nothing yet about skill (the standard error of a yearly return is the yearly
    volatility divided by the square root of the years observed).
    """
    hist = history_frame(ledger)
    cap0 = float(ledger["initial_capital"])
    nav = float(hist["nav"].iloc[-1]) if len(hist) else cap0
    bench_nav = float(ledger.get("benchmark_nav", cap0))
    start = ledger.get("benchmark_start_date")
    inv = hist.loc[hist.index > _ts(start)] if (start is not None and len(hist)) else hist.iloc[0:0]
    n_inv = int(len(inv))
    r = inv["ret"].dropna() if n_inv else pd.Series(dtype=float)
    b = inv["bench_ret"].reindex(r.index) if n_inv else pd.Series(dtype=float)
    active = (r - b).dropna()

    def _ann_vol(x: pd.Series) -> Optional[float]:
        return _f(float(x.std(ddof=1)) * math.sqrt(float(ANN_FACTOR))) if len(x) >= 20 else None

    bias_total, n_bt = _bias(r, inv["pred_vol_ann"].reindex(r.index)) if n_inv else (float("nan"), 0)
    bias_active, n_ba = _bias(active, inv["pred_te_ann"].reindex(active.index)) if n_inv else (float("nan"), 0)
    nav_path = hist["nav"].dropna() if len(hist) else pd.Series(dtype=float)
    drawdown = float((nav_path / nav_path.cummax() - 1.0).min()) if len(nav_path) else 0.0
    traded = float(hist["traded"].fillna(0.0).sum()) if len(hist) else 0.0
    avg_nav = float(hist["nav"].mean()) if len(hist) else cap0
    years = max(n_inv, 1) / float(ANN_FACTOR)
    # Capital the benchmark account had when it was invested (the paper account's value on its first fill date)
    bench_base = cap0
    card: Dict[str, Any] = {
        "inception_date": ledger["inception_date"],
        "invested_since": start,
        "last_mark_date": ledger["last_mark_date"],
        "n_days": int(max(len(hist) - 1, 0)),
        "n_invested_days": n_inv,
        "enough_history": bool(n_inv >= int(min_days)),
        "min_days": int(min_days),
        "initial_capital": cap0,
        "nav": _f(nav, 2),
        "cash": _f(ledger.get("cash"), 2),
        "n_positions": int(len(ledger.get("positions", {}))),
        "total_return": _f(nav / cap0 - 1.0),
        "benchmark_return": _f(bench_nav / bench_base - 1.0),
        "active_return": _f(nav / cap0 - bench_nav / bench_base),
        "realised_vol_ann": _ann_vol(r),
        "realised_te_ann": _ann_vol(active),
        "mean_pred_vol_ann": _f(inv["pred_vol_ann"].mean()) if n_inv else None,
        "mean_pred_te_ann": _f(inv["pred_te_ann"].mean()) if n_inv else None,
        "bias_total": _f(bias_total, 4),
        "bias_total_n": n_bt,
        "bias_active": _f(bias_active, 4),
        "bias_active_n": n_ba,
        # Two-sided 95% band of the bias statistic of a well-calibrated model with n observations
        "bias_band": [_f(1.0 - math.sqrt(2.0 / n_bt), 4), _f(1.0 + math.sqrt(2.0 / n_bt), 4)] if n_bt >= 8 else None,
        "max_drawdown": _f(drawdown),
        "turnover_one_way_ann": _f(0.5 * traded / avg_nav / years) if (avg_nav > 0.0 and n_inv >= 20) else None,
        "traded_value": _f(traded, 2),
        "total_costs": _f(hist["costs"].fillna(0.0).sum(), 2) if len(hist) else 0.0,
        "total_dividends": _f(hist["dividends"].fillna(0.0).sum(), 2) if len(hist) else 0.0,
        "n_pending_orders": int(len(ledger.get("pending_orders", []))),
        "n_forecasts_stored": int(len(ledger.get("forecasts", []))),
    }
    card["costs_pct_of_capital"] = _f(float(card["total_costs"] or 0.0) / cap0 * 100.0, 4)
    if adjusted_close is not None and len(ledger.get("forecasts", [])):
        ic = realised_forecast_ic(ledger, adjusted_close, horizons=horizons)
        card["forecast_ic"] = {
            str(h): {k: (_f(v, 4) if k != "n_forecasts" else int(v)) for k, v in row.items()}
            for h, row in ic.iterrows()
        }
    else:
        card["forecast_ic"] = {}
    return card
