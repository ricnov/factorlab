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
  can be standardised into the bias statistic of the risk model (1 = well calibrated);
* **the evidence each day adds**: what a portfolio long the stocks the stored forecasts favour and short
  those they disfavour earned on that day alone, in units of its own volatility, and the day's return
  of the account divided by the risk predicted for it. A record read every day needs tests that stay
  valid under daily reading (``factorlab.research.anytime``); ``evidence_summary`` runs them on these
  observations.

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
    "score_portfolio_weights",
    "evidence_summary",
    "replay_evidence",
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
# Evidence is one short row per day and its tests need the record whole, so it is kept far longer than the rest
MAX_EVIDENCE_ROWS = 13000
# Score vectors of this many previous trading days are scored against each day's returns (the forecast horizon)
IC_EVIDENCE_HORIZON = 21
# A day's return of a score portfolio is divided by its own volatility over the previous EVIDENCE_VOL_WINDOW days
# (at least EVIDENCE_VOL_MIN of them) and cut at +/- EVIDENCE_CLIP_SIGMAS of those, which bounds the observation.
# Eight standard deviations are out of reach of an ordinary day, and the cut costs no power while the daily
# Sharpe ratio is under 1 / EVIDENCE_CLIP_SIGMAS (an annual Sharpe ratio of 2).
EVIDENCE_VOL_WINDOW = 63
EVIDENCE_VOL_MIN = 20
EVIDENCE_CLIP_SIGMAS = 8.0
# Candidate means of the bounded observation for the confidence band: steps of 0.0005, which is 0.06 of an
# annual Sharpe ratio
EVIDENCE_BAND_GRID = tuple(float(v) for v in np.round(np.arange(-0.125, 0.125 + 1e-9, 0.0005), 4))
EVIDENCE_ALPHA = 0.05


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
        "evidence": _empty_evidence(),
    }


def _empty_evidence() -> Dict[str, Any]:
    """Daily observations for the anytime-valid tests: rows ``[date, ...]`` (see ``roll_forward``)."""
    return {"ic_horizon": int(IC_EVIDENCE_HORIZON), "skill": [], "z_total": [], "z_active": []}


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


def _apply_share_basis(
    ledger: Dict[str, Any],
    closes: pd.DataFrame,
    mark_date: pd.Timestamp,
    splits: Optional[pd.DataFrame] = None,
) -> List[Dict[str, Any]]:
    """
    Bring the ledger onto the panel's price basis of today.

    ``closes`` are split-adjusted, so a split after the mark date moves the close of the mark date too. The shares
    (and the pending orders) are rescaled by the ratio in ``splits`` when the event is listed there, otherwise by
    the ratio of the two prices when it is above ``SPLIT_TOLERANCE``. A smaller difference is a corrected close:
    the holding is marked again at the corrected price. Without that, the next day's return, which starts from the
    corrected close, would be read as a dividend or miss a part of the move.
    """
    events: List[Dict[str, Any]] = []
    remarked = False
    listed: Dict[str, float] = {}
    if splits is not None and len(splits):
        later = splits.loc[(splits.index > mark_date) & (splits.index <= closes.index.max())]
        factors = later.where(np.isfinite(later) & (later > 0.0), 1.0).prod()
        listed = {str(t): float(v) for t, v in factors.items() if abs(float(v) - 1.0) > 1e-9}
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
        if t in listed and abs(ratio / listed[t] - 1.0) <= SPLIT_TOLERANCE:
            ratio = listed[t]
        elif abs(ratio - 1.0) <= SPLIT_TOLERANCE:
            if t in ledger["last_prices"] and abs(ratio - 1.0) > 1e-9:
                ledger["last_prices"][t] = float(new_px)
                remarked = True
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
                f"{t}: share basis changed by a factor {ratio:.4g} (split, stock dividend or spin-off)",
                ticker=t,
                ratio=_f(ratio),
                cash_in_lieu=_f(cash_in_lieu, 2),
            )
        )
    history = ledger.get("history", [])
    if remarked and history and _ts(history[-1]["date"]) == mark_date:
        # The value of the last day changes with the corrected closes, and its return with it
        nav = _nav(ledger)
        history[-1]["nav"] = _f(nav, 4)
        history[-1]["invested"] = _f(nav - float(ledger["cash"]), 4)
        if len(history) > 1 and float(history[-2].get("nav") or 0.0) > 0.0 and history[-1].get("ret") is not None:
            history[-1]["ret"] = _f(nav / float(history[-2]["nav"]) - 1.0, 8)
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


def _score_weights(z: np.ndarray, b: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """``score_portfolio_weights`` on arrays: ``z`` finite scores, ``b`` betas aligned with them (NaN = unknown)."""
    n = int(len(z))
    if n < 2:
        return None
    z = z - float(z.mean())
    if b is not None:
        known = np.isfinite(b)
        if int(known.sum()) >= max(2, n // 2):
            centre = float(b[known].mean())
            dev = np.where(known, b, centre) - centre
            norm = float(dev @ dev)
            if norm > 1e-12:
                z = z - dev * (float(z @ dev) / norm)
    gross = float(np.abs(z).sum())
    if not math.isfinite(gross) or gross <= 1e-12:
        return None
    return 2.0 * z / gross


def score_portfolio_weights(scores: pd.Series, betas: Optional[pd.Series] = None) -> Optional[pd.Series]:
    """
    The portfolio a score vector stands for: one unit long and one unit short, each stock in proportion to
    its score less the mean score. With ``betas`` (on any scale) the weights are also made orthogonal to
    them, so the portfolio carries no market exposure. ``None`` when all scores are equal.
    """
    z = pd.to_numeric(scores, errors="coerce").dropna().astype(float)
    b = (
        pd.to_numeric(pd.Series(betas, dtype=float).reindex(z.index), errors="coerce").to_numpy(dtype=float)
        if betas is not None
        else None
    )
    weights = _score_weights(z.to_numpy(dtype=float), b)
    return None if weights is None else pd.Series(weights, index=z.index)


def _names_and_values(stored: Any) -> Tuple[List[str], np.ndarray]:
    """Names and float values of a stored cross-section (a ``dict`` in a ledger, a ``Series`` in a replay)."""
    if isinstance(stored, pd.Series):
        return [str(t) for t in stored.index], pd.to_numeric(stored, errors="coerce").to_numpy(dtype=float)
    names = [str(t) for t in stored]
    values = np.array([np.nan if v is None else v for v in stored.values()], dtype=float)
    return names, values


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their mean rank (what ``Series.rank`` gives)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_vals = values[order]
    start = 0
    for stop in range(1, len(values) + 1):
        if stop == len(values) or sorted_vals[stop] != sorted_vals[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
            start = stop
    return ranks


def _daily_skill_observation(
    forecasts: Sequence[Mapping[str, Any]],
    date_pos: Mapping[str, int],
    day_pos: int,
    total_returns: pd.DataFrame,
    horizon: int,
    min_names: int = 5,
) -> Optional[Dict[str, Any]]:
    """
    One day's evidence on the stored forecasts.

    Every score vector stored on one of the ``horizon`` trading days before this one is turned into its
    portfolio (``score_portfolio_weights``: long what it favours, short what it disfavours, no market
    exposure when betas were stored), and the return of that portfolio **on this day alone** is divided by
    its own volatility over the previous ``EVIDENCE_VOL_WINDOW`` days, cut at ``EVIDENCE_CLIP_SIGMAS`` of
    them and averaged over the score vectors. Three things make the series fit for a test that is read
    every day (``factorlab.research.anytime``):

    * returns of single days do not overlap, where a 21-day return observed daily shares 20 days with its
      neighbour; scoring each of the last ``horizon`` vectors is the calendar-time counterpart of holding
      each forecast for its horizon (Jegadeesh & Titman 1993);
    * weights and volatility are fixed before the day's returns are known;
    * the observation is a return, so each day counts by what it earns. A rank correlation counts every day
      alike, and on two live panels (50 US and 50 Eurozone stocks, 2022 to 2026) the composite ranked
      returns on ordinary days and lost on the fifth of days with the widest moves: the mean daily rank IC
      overstated what the portfolio earned by a factor of two. The rank IC is stored for comparison only.

    Returns ``{"x", "assumed", "n_forecasts", "n_names", "ret", "rank_ic"}`` or ``None`` when no stored
    forecast can be scored. ``x`` lies in [-1, 1]; ``x * EVIDENCE_CLIP_SIGMAS * sqrt(252)`` averaged over days
    is the annual Sharpe ratio of the score portfolio. ``assumed`` is the same quantity for the return the
    forecasts expected (from the ``expected_returns`` stored with them).
    """
    lo = max(0, int(day_pos) - int(EVIDENCE_VOL_WINDOW))
    block = total_returns.iloc[lo: int(day_pos) + 1].to_numpy(dtype=float)
    window, day_values = block[:-1], block[-1]
    column_of = {str(c): i for i, c in enumerate(total_returns.columns)}
    xs: List[float] = []
    assumed: List[float] = []
    rets: List[float] = []
    ics: List[float] = []
    n_names = 0
    for fc in forecasts:
        f_pos = date_pos.get(str(fc.get("date")))
        if f_pos is None or not (1 <= int(day_pos) - int(f_pos) <= int(horizon)):
            continue
        stored_scores = fc.get("scores")
        if stored_scores is None or not len(stored_scores):
            continue
        names, score = _names_and_values(stored_scores)
        col = np.array([column_of.get(n, -1) for n in names], dtype=int)
        y_all = np.where(col >= 0, day_values[np.clip(col, 0, None)], np.nan)
        keep = np.isfinite(score) & np.isfinite(y_all)
        if int(keep.sum()) < int(min_names):
            continue
        z, y, col = score[keep], y_all[keep], col[keep]
        kept_names = [n for n, k in zip(names, keep) if k]
        stored_betas = fc.get("betas")
        beta: Optional[np.ndarray] = None
        if stored_betas is not None and len(stored_betas):
            b_names, b_values = _names_and_values(stored_betas)
            lookup = dict(zip(b_names, b_values))
            beta = np.array([lookup.get(n, np.nan) for n in kept_names], dtype=float)
        weights = _score_weights(z, beta)
        if weights is None:
            continue
        past = window[:, col]
        past = past[np.isfinite(past).sum(axis=1) >= max(int(min_names), len(weights) // 2)]
        if len(past) < int(EVIDENCE_VOL_MIN):
            continue
        vol = float((np.nan_to_num(past, nan=0.0) @ weights).std(ddof=1))
        if not math.isfinite(vol) or vol <= 1e-10:
            continue
        day_ret = float(weights @ y)
        scale = float(EVIDENCE_CLIP_SIGMAS) * vol
        xs.append(min(max(day_ret / scale, -1.0), 1.0))
        rets.append(day_ret)
        n_names = max(n_names, int(len(weights)))
        expected = fc.get("expected_returns")
        if expected is not None and len(expected):
            m_names, m_values = _names_and_values(expected)
            lookup = dict(zip(m_names, m_values))
            mu = np.array([lookup.get(n, np.nan) for n in kept_names], dtype=float)
            if int(np.isfinite(mu).sum()) >= max(int(min_names), len(mu) // 2):
                assumed.append(min(max(float(weights @ np.nan_to_num(mu, nan=0.0)) / scale, -1.0), 1.0))
        # For comparison: the rank correlation of the same vector with the day's returns (beta taken out)
        resid = y
        if beta is not None:
            known = np.isfinite(beta)
            if int(known.sum()) >= max(int(min_names), len(beta) // 2) and len(np.unique(beta[known])) > 1:
                design = np.column_stack([np.ones(len(beta)), np.where(known, beta, float(beta[known].mean()))])
                coef, *_ = np.linalg.lstsq(design, resid, rcond=None)
                resid = resid - design @ coef
        s_rank, y_rank = _average_ranks(z), _average_ranks(resid)
        s_dev, y_dev = s_rank - s_rank.mean(), y_rank - y_rank.mean()
        denom = math.sqrt(float(s_dev @ s_dev) * float(y_dev @ y_dev))
        if denom > 0.0:
            ic = float(s_dev @ y_dev) / denom
            if math.isfinite(ic):
                ics.append(ic)
    if not xs:
        return None
    return {
        "x": float(np.mean(xs)),
        "assumed": float(np.mean(assumed)) if assumed else None,
        "n_forecasts": len(xs),
        "n_names": n_names,
        "ret": float(np.mean(rets)),
        "rank_ic": float(np.mean(ics)) if ics else None,
    }


def roll_forward(
    ledger: Dict[str, Any],
    closes: pd.DataFrame,
    total_returns: Optional[pd.DataFrame],
    benchmark_ret: Optional[pd.Series],
    as_of: Any,
    splits: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Advance the ledger from its last mark date to ``as_of`` along the dates of ``closes``.

    On each new date, in this order: dividends of the shares held overnight are credited, the pending
    orders decided on an earlier date are filled at that date's close, and the account is marked to market.
    The benchmark account starts to earn ``benchmark_ret`` on the day after the first fills.

    ``closes`` are split-adjusted closes of finished sessions; ``splits`` (optional, same shape, the ratio on the
    day of the event and 0 or missing otherwise) gives the exact ratio of a split. A close that the source has
    corrected since the last run is marked again.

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
    if splits is not None:
        splits = splits.sort_index()
        splits.index = pd.DatetimeIndex(splits.index).normalize()
        splits.columns = splits.columns.astype(str)
    out["events"].extend(_apply_share_basis(ledger, closes, last, splits))
    new_dates = [d for d in closes.index if last < d <= as_of_ts]
    risk_fc = ledger.get("risk_forecast")
    evidence = ledger.setdefault("evidence", _empty_evidence())
    for key in ("skill", "z_total", "z_active"):
        evidence.setdefault(key, [])
    ic_horizon = int(evidence.setdefault("ic_horizon", IC_EVIDENCE_HORIZON))
    ret_pos = {_iso(d): i for i, d in enumerate(total_returns.index)} if total_returns is not None else {}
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
        # 4. What this day alone adds to the evidence: on the scores stored before it, and on the risk
        #    predicted for it the day before (both fixed before the day's returns were known)
        if total_returns is not None and _iso(d) in ret_pos and ledger.get("forecasts"):
            obs = _daily_skill_observation(ledger["forecasts"], ret_pos, ret_pos[_iso(d)], total_returns, ic_horizon)
            if obs is not None:
                evidence["skill"].append(
                    [_iso(d), _f(obs["x"], 6), _f(obs["assumed"], 6), int(obs["n_forecasts"]), int(obs["n_names"]),
                     _f(obs["ret"], 8), _f(obs["rank_ic"], 6)]
                )
        if use_fc and had_fills_before and prev_nav > 0.0:
            day_ret = nav / prev_nav - 1.0
            vol_d = float(use_fc.get("vol_ann") or 0.0) / math.sqrt(float(ANN_FACTOR))
            te_d = float(use_fc.get("te_ann") or 0.0) / math.sqrt(float(ANN_FACTOR))
            if vol_d > 1e-8:
                evidence["z_total"].append([_iso(d), _f(day_ret / vol_d, 5)])
            if bench_r is not None and te_d > 1e-8:
                evidence["z_active"].append([_iso(d), _f((day_ret - bench_r) / te_d, 5)])
        ledger["last_mark_date"] = _iso(d)
        out["n_days"] += 1
        out["fills"].extend(fills)
        out["dividends"] += div_cash
    del ledger["history"][:-MAX_HISTORY_ROWS]
    for key in ("skill", "z_total", "z_active"):
        del evidence[key][:-MAX_EVIDENCE_ROWS]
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
    betas: Optional[pd.Series] = None,
    expected_returns: Optional[pd.Series] = None,
) -> None:
    """
    Store what this run forecast: the cross-section of ``scores`` (for the realised IC), the IC the run
    assumed, and the predicted volatility and tracking error of the *holdings* carried into the next day.
    A second run on the same date replaces the first.

    ``betas`` (optional, one per stock, on any scale) are stored with the scores; the portfolio that scores
    the forecasts each day is then free of market exposure. ``expected_returns`` (optional, the return each
    stock is forecast to earn in one day) gives the daily evidence the size of what the forecasts claim.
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
        if betas is not None and len(betas):
            b_clean = pd.to_numeric(betas, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            b_clean = b_clean.reindex([t for t in clean.index if t in b_clean.index])
            if len(b_clean):
                entry["betas"] = {str(t): round(float(v), 3) for t, v in b_clean.items()}
        if expected_returns is not None and len(expected_returns):
            mu = pd.to_numeric(expected_returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            mu = mu.reindex([t for t in clean.index if t in mu.index])
            if len(mu):
                entry["expected_returns"] = {str(t): round(float(v), 8) for t, v in mu.items()}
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


def _evidence_series(rows: Iterable[Sequence[Any]], column: int = 1) -> pd.Series:
    data = {str(r[0]): r[column] for r in rows if len(r) > column and r[column] is not None}
    out = pd.Series(data, dtype=float)
    out.index = pd.to_datetime(out.index)
    return out.sort_index()


def evidence_summary(ledger: Mapping[str, Any], alpha: float = EVIDENCE_ALPHA) -> Dict[str, Any]:
    """
    What the record shows so far, in numbers that stay valid however often they are read.

    A paper portfolio is looked at every day, and a t-statistic or a 95% band read every day is crossed by
    chance sooner or later. The tests here are bets at odds that are fair under the hypothesis under test
    (``factorlab.research.anytime``): the chance that the capital of such a bet *ever* reaches ``1 / alpha``
    is at most ``alpha``, for any distribution of returns.

    ``skill``
        Null: the portfolios the stored scores stand for earn nothing on the days after they were stored
        (``_daily_skill_observation``). ``e_value`` is the capital now, ``rejected`` whether it has ever
        reached ``1 / alpha``. ``sharpe`` is the annual Sharpe ratio of those portfolios so far (returns over
        the volatility of the 63 days before each), ``sharpe_band`` a band that holds it on every day at once
        with probability ``1 - alpha`` (``None`` until the record can exclude anything), ``assumed_sharpe``
        what the forecasts claim and ``years_to_decision`` how long a record takes to reach the level if
        they are right. ``status`` is ``"shown"`` (skill established), ``"short"`` (the band lies below what
        the forecasts claim), else ``"open"``. ``mean_rank_ic`` is the mean daily rank IC, for comparison.
    ``active``
        The same test on the account itself: its daily return over the benchmark's, in units of the
        tracking error predicted the day before. ``information_ratio`` and its band are annual.
    ``risk_total``, ``risk_active``
        Null: the predicted volatility (tracking error) does not understate the realised one
        (``variance_forecast_test``). A rejection is a warning that holds under daily reading.
    """
    from factorlab.research.anytime import (
        betting_confidence_sequence,
        betting_test,
        observations_to_decision,
        variance_forecast_test,
    )

    ev = dict(ledger.get("evidence") or {})
    horizon = int(ev.get("ic_horizon", IC_EVIDENCE_HORIZON))
    clip = float(EVIDENCE_CLIP_SIGMAS)
    annual = clip * math.sqrt(float(ANN_FACTOR))  # bounded daily observation -> annual Sharpe ratio
    out: Dict[str, Any] = {"alpha": float(alpha), "threshold": 1.0 / float(alpha), "clip_sigmas": clip}

    def _mean_test(x: pd.Series) -> Dict[str, Any]:
        """E-value of "the mean is at most zero" and the band of the mean, in annual Sharpe units."""
        res = betting_test(x, 0.0, -1.0, 1.0, alternative="greater", alpha=alpha).summary()
        band = betting_confidence_sequence(x, -1.0, 1.0, alpha=alpha, grid=EVIDENCE_BAND_GRID, n_bets=12).iloc[-1]
        lo, hi = float(band["lower"]), float(band["upper"])
        settled = lo > -1.0 and hi < 1.0  # both ends inside the grid: the record excludes something on each side
        return {
            "from": str(x.index[0].date()),
            "to": str(x.index[-1].date()),
            "e_value": _f(res["e_value"], 4),
            "max_e_value": _f(res["max_e_value"], 4),
            "p_value": _f(res["p_value"], 5),
            "rejected": bool(res["rejected"]),
            "first_rejection": res["first_rejection"][:10] if res["first_rejection"] else None,
            "ratio": _f(float(x.mean()) * annual, 3),
            "ratio_band": [_f(lo * annual, 2), _f(hi * annual, 2)] if settled else None,
            "_upper": hi,
        }

    rows = list(ev.get("skill", []))
    x = _evidence_series(rows, 1).clip(-1.0, 1.0)
    skill: Dict[str, Any] = {"n": int(len(x)), "horizon": horizon, "status": "open"}
    if len(x):
        res = _mean_test(x)
        upper = res.pop("_upper")
        assumed = _evidence_series(rows, 2)
        assumed_x = float(assumed.mean()) if len(assumed) else None
        # A return over its own volatility has a standard deviation of one, 1 / clip after the scaling
        sd = float(x.std(ddof=1)) if len(x) >= 60 else 1.0 / clip
        years = (
            observations_to_decision(assumed_x, sd, alpha) / float(ANN_FACTOR)
            if (assumed_x is not None and assumed_x > 0.0 and sd > 0.0)
            else None
        )
        day_ret, rank_ic = _evidence_series(rows, 5), _evidence_series(rows, 6)
        skill.update(res)
        skill["sharpe"], skill["sharpe_band"] = skill.pop("ratio"), skill.pop("ratio_band")
        skill.update(
            {
                "assumed_sharpe": _f(assumed_x * annual, 3) if assumed_x is not None else None,
                "years_to_decision": _f(years, 1) if (years is not None and math.isfinite(years)) else None,
                "mean_return_ann": _f(float(day_ret.mean()) * float(ANN_FACTOR), 5) if len(day_ret) else None,
                "mean_rank_ic": _f(float(rank_ic.mean()), 5) if len(rank_ic) else None,
            }
        )
        if skill["rejected"]:
            skill["status"] = "shown"
        elif assumed_x is not None and upper < assumed_x:
            skill["status"] = "short"
    out["skill"] = skill

    z_active = _evidence_series(ev.get("z_active", []), 1)
    active: Dict[str, Any] = {"n": int(len(z_active))}
    if len(z_active):
        res = _mean_test((z_active / clip).clip(-1.0, 1.0))
        res.pop("_upper")
        active.update(res)
        active["information_ratio"], active["information_ratio_band"] = active.pop("ratio"), active.pop("ratio_band")
    out["active"] = active

    for key, label in (("z_total", "risk_total"), ("z_active", "risk_active")):
        z = _evidence_series(ev.get(key, []), 1)
        block: Dict[str, Any] = {"n": int(len(z))}
        if len(z):
            res = variance_forecast_test(z, pd.Series(1.0, index=z.index), alpha=alpha).summary()
            block.update(
                {
                    "e_value": _f(res["e_value"], 4),
                    "max_e_value": _f(res["max_e_value"], 4),
                    "p_value": _f(res["p_value"], 5),
                    "rejected": bool(res["rejected"]),
                    "first_rejection": res["first_rejection"][:10] if res["first_rejection"] else None,
                }
            )
        out[label] = block
    return out


def replay_evidence(
    scores: pd.DataFrame,
    total_returns: pd.DataFrame,
    betas: Optional[pd.DataFrame] = None,
    expected_returns: Optional[pd.DataFrame] = None,
    horizon: int = IC_EVIDENCE_HORIZON,
    alpha: float = EVIDENCE_ALPHA,
    min_names: int = 5,
) -> Dict[str, Any]:
    """
    The daily evidence a ledger would hold had it been run on every date of ``scores``.

    A new paper portfolio starts with an empty record, while the forecasts behind it usually have an
    out-of-sample history. This function reads that history with the same instrument as the live record:
    each day of ``total_returns`` after the first score date is scored exactly as ``roll_forward`` scores a
    live day (the score vectors of the ``horizon`` trading days before, each turned into its beta-neutral
    portfolio and scored on that day's returns alone), and the result is tested as ``evidence_summary``
    tests the ledger. The answer is conditional on what goes in: ``scores`` (dates x tickers) must be
    walk-forward, each row computed from data up to its own date, or the replay tests a look-ahead. A replay
    is also a backtest of today's code, so its e-value says how the check would have read, not that the
    record is live: forecasts selected on this history have already used it once.

    ``betas`` and ``expected_returns`` (optional, dates x tickers; ``expected_returns`` per day) play the
    role they play in ``record_run``.

    Returns
    -------
    dict
        ``"observations"``: one row per scored day with ``x``, ``assumed``, ``n_forecasts``, ``n_names``,
        ``ret`` (return of the score portfolios on the day), ``rank_ic`` and ``dispersion`` (cross-sectional
        standard deviation of the day's returns over the stocks last scored);
        ``"skill"``: the block ``evidence_summary`` reports for these observations;
        ``"by_dispersion"``: the days sorted into fifths by ``dispersion``, calm to wide, with the mean
        ``ret`` and ``rank_ic`` of each fifth. A portfolio earns the correlation between scores and returns
        times the dispersion of the day, so a signal that ranks returns on calm days only shows here.
    """
    sc = scores.sort_index()
    sc.index = pd.DatetimeIndex(sc.index).normalize()
    sc.columns = sc.columns.astype(str)
    tr = total_returns.sort_index()
    tr.index = pd.DatetimeIndex(tr.index).normalize()
    tr.columns = tr.columns.astype(str)

    def _aligned(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if frame is None:
            return None
        out = frame.sort_index()
        out.index = pd.DatetimeIndex(out.index).normalize()
        out.columns = out.columns.astype(str)
        return out

    be, mu = _aligned(betas), _aligned(expected_returns)
    pos = {_iso(d): i for i, d in enumerate(tr.index)}
    stored: List[Dict[str, Any]] = []
    rows: List[List[Any]] = []
    dispersion: Dict[str, float] = {}
    last_names: Optional[pd.Index] = None
    for d in tr.index:
        day = _iso(d)
        live = [f for f in stored if 1 <= pos[day] - pos[f["date"]] <= int(horizon)]
        if live:
            obs = _daily_skill_observation(live, pos, pos[day], tr, int(horizon), min_names=int(min_names))
            if obs is not None:
                rows.append([day, obs["x"], obs["assumed"], obs["n_forecasts"], obs["n_names"], obs["ret"], obs["rank_ic"]])
                if last_names is not None:
                    spread = pd.to_numeric(tr.loc[d].reindex(last_names), errors="coerce").dropna()
                    if len(spread) >= int(min_names):
                        dispersion[day] = float(spread.std(ddof=1))
        if d in sc.index:
            # Stored as a ledger stores them (scores to 4 decimals), so a replay and a live record agree
            row = pd.to_numeric(sc.loc[d], errors="coerce").dropna().round(4)
            if len(row) >= int(min_names) and row.nunique() > 1:
                entry: Dict[str, Any] = {"date": day, "scores": {str(t): float(v) for t, v in row.items()}}
                if be is not None and d in be.index:
                    b_row = pd.to_numeric(be.loc[d].reindex(row.index), errors="coerce").dropna().round(3)
                    if len(b_row):
                        entry["betas"] = {str(t): float(v) for t, v in b_row.items()}
                if mu is not None and d in mu.index:
                    m_row = pd.to_numeric(mu.loc[d].reindex(row.index), errors="coerce").dropna().round(8)
                    if len(m_row):
                        entry["expected_returns"] = {str(t): float(v) for t, v in m_row.items()}
                stored.append(entry)
                del stored[: -(int(horizon) + 10)]
                last_names = row.index
    obs_frame = pd.DataFrame(rows, columns=["date", "x", "assumed", "n_forecasts", "n_names", "ret", "rank_ic"])
    obs_frame["date"] = pd.to_datetime(obs_frame["date"])
    obs_frame = obs_frame.set_index("date")
    disp = pd.Series(dispersion, dtype=float)
    disp.index = pd.to_datetime(disp.index)
    obs_frame["dispersion"] = disp.reindex(obs_frame.index)
    skill = evidence_summary(
        {"evidence": {"ic_horizon": int(horizon), "skill": rows, "z_total": [], "z_active": []}}, alpha=alpha
    )["skill"]
    by_disp = pd.DataFrame(columns=["n", "dispersion", "ret", "rank_ic"])
    usable = obs_frame.dropna(subset=["dispersion", "ret"])
    if len(usable) >= 50 and usable["dispersion"].nunique() >= 5:
        fifth = pd.qcut(usable["dispersion"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        grouped = usable.groupby(fifth, observed=True)
        by_disp = pd.DataFrame(
            {
                "n": grouped["ret"].size(),
                "dispersion": grouped["dispersion"].mean(),
                "ret": grouped["ret"].mean(),
                "rank_ic": grouped["rank_ic"].mean(),
            }
        )
        by_disp.index = [int(i) for i in by_disp.index]
        by_disp.index.name = "fifth"
    return {"observations": obs_frame, "skill": skill, "by_dispersion": by_disp}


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
    predicted risk, trading costs, the realised IC of the stored forecasts, and under ``"evidence"`` the
    tests that may be read every day (``evidence_summary``).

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
    # Turnover of the invested portfolio: the first purchases put the cash to work and are not turnover
    traded_later = float(inv["traded"].fillna(0.0).sum()) if n_inv else 0.0
    avg_nav = float(inv["nav"].mean()) if n_inv else cap0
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
        "turnover_one_way_ann": _f(0.5 * traded_later / avg_nav / years) if (avg_nav > 0.0 and n_inv >= 20) else None,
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
    card["evidence"] = evidence_summary(ledger)
    return card
