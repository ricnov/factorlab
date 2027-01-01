"""
What rates, oil and the currencies did to the holdings of an account, beyond its index mix.

The account's risk model measures how far the holdings can stray from the index mix, and divides that
distance into markets, industries, styles and the shares' own risk. It has no word for the question a
person asks when the news are about bond yields or the oil price. :func:`account_macro_reading`
answers it from the past year of today's holdings, in the account's currency
(:func:`~factorlab.risk.macro_reading.macro_reading`), and :func:`macro_block` puts the answer into
the words and the table of the report, with how much such a reading has been worth.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.portfolio.account.inputs import AccountData
from factorlab.portfolio.account.simulation import AccountPrices
from factorlab.risk.macro_reading import MacroReading, backcast_returns, macro_reading

__all__ = ["CURRENCY_SERIES", "MACRO_LABELS", "account_macro_reading", "account_returns", "macro_block"]

#: Name of the series of each foreign currency of an account: its value in the account's currency.
CURRENCY_SERIES: Dict[str, str] = {"USD": "dollar", "GBP": "pound", "CHF": "franc", "JPY": "yen"}

#: Words of the report for each series: what it is, and whether its move is in points of yield or in percent.
MACRO_LABELS: Dict[str, Tuple[str, str]] = {
    "rate": ("US 10-year yield", "points"),
    "euro_rate": ("Euro-area 10-year yield", "points"),
    "oil": ("Oil price", "percent"),
    "dollar": ("Dollar against the {home}", "percent"),
    "pound": ("Pound against the {home}", "percent"),
    "franc": ("Swiss franc against the {home}", "percent"),
    "yen": ("Yen against the {home}", "percent"),
}


#: Share of the window's days a series needs to be read, and share of the holdings that needs a return on a day.
_LEAST_HISTORY, _LEAST_WEIGHT = 0.7, 0.8


def account_returns(data: AccountData, day: Any, bars: int = 300) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Returns in the account's currency over the last ``bars`` days up to ``day``.

    Returns
    -------
    assets : pd.DataFrame
        Total return of every share and fund, days in the rows. A day on which an asset does not trade has no return:
        what its currency did on that day comes with its next price.
    reference : pd.Series
        Return of the index mix: the indices of the markets at their own closes, in the account's currency, weighted
        by ``data.mix``. (The index funds of the mix close in Milan hours before New York, which would set the US
        shares of the account against prices of another hour.)
    currencies : pd.DataFrame
        One column per foreign currency (:data:`CURRENCY_SERIES`): the log return of its value in the account's currency.
    """
    days = data.calendar()
    days = days[days <= pd.Timestamp(day)][-int(bars):]
    if len(days) < 3:
        raise ValueError("The account has fewer than three days of prices.")
    home = data.currency.upper()
    prices = AccountPrices(data, days)
    assets = (prices.px + prices.dividends.reindex_like(prices.px).fillna(0.0)) / prices.px.shift(1) - 1.0
    values: Dict[str, pd.Series] = {}
    for currency in data.fx.columns:
        q = pd.to_numeric(data.fx[currency], errors="coerce").dropna()
        q = q[q > 0.0]
        if len(q):
            values[str(currency).upper()] = 1.0 / q                  # one unit of it, in the account's currency

    def on(index: pd.DatetimeIndex, series: pd.Series) -> pd.Series:
        return series.reindex(series.index.union(index)).ffill().reindex(index)

    total = 0.0
    reference = pd.Series(0.0, index=days)
    for m in data.markets:
        share = float(data.mix.get(m.key, 0.0))
        if share <= 0.0:
            continue
        local = m.index_ret.dropna()
        level = (1.0 + local[local.index <= days[-1]]).cumprod()
        if m.currency.upper() != home:
            level = level * on(level.index, values[m.currency.upper()])
        # as the shares of the market: no return on a day it is closed, the currency's move with its next close
        reference = reference + share * on(days, level).pct_change().fillna(0.0)
        total += share
    reference = reference / total
    reference.iloc[0] = np.nan
    moves = {c: np.log(on(days, v)).diff() for c, v in values.items()}
    foreign = {m.currency.upper() for m in data.markets} - {home}
    currencies = pd.DataFrame({CURRENCY_SERIES.get(c, c.lower()): s for c, s in moves.items() if c in foreign}, index=days)
    return assets, reference.rename("reference"), currencies


def account_macro_reading(
    data: AccountData,
    weights: pd.Series,
    shocks: Optional[pd.DataFrame],
    day: Any,
    window: int = 252,
    return_bars: int = 5,
    horizon: int = 21,
) -> MacroReading:
    """
    What the holdings of today did in the past year when macroeconomic series moved, beyond the index mix.

    Parameters
    ----------
    data : AccountData
    weights : pd.Series
        Weight of each holding in the account (``plan.positions["weight"]``): what is left to one is cash, which
        does not move.
    shocks : pd.DataFrame, optional
        Shock of each day by series (:func:`~factorlab.risk.characteristics.macro_shocks`), such as ``rate`` and
        ``oil``. The currencies of the account's foreign markets are added from ``data.fx`` under the names of
        :data:`CURRENCY_SERIES`, unless ``shocks`` has a column of that name already. A series with a value on fewer
        than seven tenths of the window's days is left out.
    day : date-like
        Last day to use.
    window, return_bars, horizon : int
        As in :func:`~factorlab.risk.macro_reading.macro_reading`.

    Returns
    -------
    MacroReading
        Effects in the account's currency, as a share of the whole account.
    """
    w = pd.to_numeric(pd.Series(weights), errors="coerce").dropna()
    w = w[w > 0.0]
    if w.empty:
        raise ValueError("The account holds nothing.")
    invested = min(float(w.sum()), 1.0)
    assets, reference, currencies = account_returns(data, day, bars=int(window) + int(return_bars) + 20)
    series = currencies if shocks is None else pd.DataFrame(shocks).reindex(assets.index)
    if shocks is not None:
        for name in currencies.columns:
            if name not in series.columns:
                series[name] = currencies[name]
    # a series with a short or a broken history would cost the others their year: it is left out
    recent = series.iloc[-int(window):]
    series = series.loc[:, recent.notna().sum() >= _LEAST_HISTORY * min(int(window), len(recent))]
    if series.shape[1] == 0:
        raise ValueError("No macroeconomic series has a value on the days of the account.")
    known = [t for t in w.index if t in assets.columns and assets[t].iloc[-int(window):].notna().any()]
    covered = float(w.reindex(known).sum()) / float(w.sum())
    if covered < _LEAST_WEIGHT:
        raise ValueError(f"Only {covered:.0%} of the holdings have prices in the past year.")
    held = backcast_returns(w, assets, min_weight=_LEAST_WEIGHT) * invested
    return macro_reading(held, series, reference, window=window, return_bars=return_bars, horizon=horizon, as_of=day)


def _move_words(move: float, unit: str) -> str:
    return f"+{move:.2f} points" if unit == "points" else f"+{move * 100.0:.1f}%"


def macro_block(reading: MacroReading, currency: str = "EUR", labels: Optional[Mapping[str, Tuple[str, str]]] = None) -> Dict[str, Any]:
    """
    Words and table of a reading for the report of an account.

    Returns a mapping with ``text`` (one paragraph), ``table`` (one row per series: the usual move of a month, what
    the holdings did on such a move beyond the index mix, the margin of error, how much of it to expect and how often
    the direction of such a reading held) and ``caption``.
    """
    words = dict(MACRO_LABELS if labels is None else labels)
    home = {"EUR": "euro", "USD": "dollar", "GBP": "pound", "CHF": "franc"}.get(str(currency).upper(), str(currency).upper())
    rows = []
    clear = []
    for name, r in reading.table.iterrows():
        label, unit = words.get(str(name), (str(name).replace("_", " ").capitalize(), "percent"))
        label = label.format(home=home)
        t = float(r["t_stat"]) if np.isfinite(r["t_stat"]) else 0.0
        verdict = "clear" if abs(t) >= 3.0 else "likely" if abs(t) >= 2.0 else "weak" if abs(t) >= 1.0 else "none to speak of"
        rows.append({
            "series": label, "move": _move_words(float(r["typical_move"]), unit), "effect": float(r["effect"]) * 100.0,
            "error": float(r["effect_error"]) * 100.0, "expected": float(r["expected"]) * 100.0, "reading": verdict,
            "held": float(r["direction_held"]) * 100.0,
        })
        if abs(t) >= 2.0:
            clear.append(f"the {label if label.startswith('US') else label[0].lower() + label[1:]} ({'gains' if r['effect'] > 0 else 'loses'} when it rises)")
    table = pd.DataFrame(rows).set_index("series").rename_axis("")
    weeks = reading.observations / max(reading.return_bars, 1)
    text = (
        f"Read from what the holdings of today did from {pd.Timestamp(reading.start).date()} to {pd.Timestamp(reading.end).date()} "
        f"(about {weeks:.0f} separate weeks), in {home}, beyond what the index mix did. "
        + (f"The holdings lean on {' and on '.join(clear)}. " if clear else "No series shows a lean that stands out from chance. ")
        + f"Together the series account for {max(reading.share_explained, 0.0):.0%} of what the holdings did beyond the mix "
        "(series that have nothing to do with the holdings account for 4% by chance)."
    )
    caption = (
        "A month's usual move: one standard deviation of the series over 21 trading days, in the past year. The holdings did: their return on "
        "such a move up, as a share of the account, with the index mix and the other series unchanged; on a move down, the opposite. "
        "Expect: the part of such a reading that came back in the following six months, and Direction held: how often its sign did, on "
        "16,008 readings of lists of ten S&P 500 shares from 2016 to 2026. Sensitivities change, so this describes the holdings; it is not "
        "a forecast of rates, oil or currencies, and no pick or order depends on it."
    )
    return {"text": text, "table": table, "caption": caption, "reading": reading.to_dict()}
