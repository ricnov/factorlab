"""
A simulated equity market that stands in for Yahoo Finance.

Use it to run the examples, the daily signal report and the tests with no
network access, and to check that a research pipeline recovers a signal that
is known to be there. **It is not market data**: every number is drawn from
the model below, so nothing learned from it says anything about real stocks.

The model (daily, business days):

* a market factor whose volatility switches between a calm and a stressed
  regime, sector factors, and stock-specific noise;
* two *planted* sources of predictability, so that factor research has
  something real to find:

  - **value**: each stock's price drifts around a fundamental value and the
    gap closes slowly (half-life ``value_half_life`` days), so stocks that are
    cheap against book value outperform;
  - **momentum**: each stock has a slowly changing drift (half-life
    ``momentum_half_life`` days), so past winners keep winning for a while;

* open/high/low/volume consistent with the close, quarterly dividends,
  an occasional stock split, and quarterly fundamentals (book equity, net
  income, revenue, shares) tied to the fundamental value.

Every series is generated from a fixed start date with its own random stream,
so the history of a ticker does not change when the end date moves forward or
when other tickers are added. A run made tomorrow sees today's data plus one
new row, which is what a daily job needs.

:class:`SyntheticYahoo` exposes the two ``yfinance`` entry points the library
uses (``download`` and ``Ticker``) on top of the simulation.
"""
from __future__ import annotations

import datetime as _dt
import zlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = ["SyntheticMarket", "SyntheticYahoo", "simulate_equity_market", "SYNTHETIC_SECTORS", "SYNTHETIC_ETFS"]

DateLike = Union[str, pd.Timestamp, _dt.date]

#: Sectors a ticker is assigned to when no sector map is given.
SYNTHETIC_SECTORS: Tuple[str, ...] = (
    "Tech", "Financials", "HealthCare", "ConsDisc", "ConsStaples", "Industrials", "Energy", "Utilities",
)

#: ETFs the simulation knows how to build: name -> (market beta, annual tracking volatility, annual drift).
SYNTHETIC_ETFS: Dict[str, Tuple[float, float, float]] = {
    "SPY": (1.00, 0.000, 0.00),
    "IWM": (1.15, 0.070, -0.01),
    "VLUE": (1.00, 0.045, 0.00),
    "MTUM": (1.05, 0.060, 0.01),
    "QUAL": (0.95, 0.030, 0.00),
    "USMV": (0.70, 0.040, 0.00),
    "TLT": (-0.10, 0.130, -0.01),
}
_TBILL = "^IRX"
_EPOCH = pd.Timestamp("2015-01-01")
_TRADING_DAYS = 252.0


def _stream(seed: int, *keys: str) -> np.random.Generator:
    """An independent, reproducible random stream for one named series."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, *[zlib.crc32(k.encode("utf-8")) for k in keys]])


def _ar1(shocks: np.ndarray, phi: float, start: float = 0.0) -> np.ndarray:
    out = np.empty(len(shocks))
    level = start
    for i, shock in enumerate(shocks):
        level = phi * level + shock
        out[i] = level
    return out


@dataclass
class SyntheticMarket:
    """
    Output of :func:`simulate_equity_market`.

    Attributes
    ----------
    prices : pd.DataFrame
        Wide frame shaped like ``yfinance.download(..., auto_adjust=False, actions=True)``:
        columns ``(field, ticker)`` with fields Open, High, Low, Close, Adj Close, Volume,
        Dividends and Stock Splits. As on Yahoo, Close is restated for later splits.
    fundamentals : dict of pd.DataFrame
        Per stock, one row per fiscal quarter end with ``shares``, ``book_equity``,
        ``net_income`` and ``revenue`` (quarterly flows), plus ``filed``, the date the
        quarter became public.
    sectors : dict
        Ticker -> sector.
    truth : pd.DataFrame
        ``(date, ticker)`` panel of the planted expected daily return (``expected_return``)
        and its two parts (``value_gap``, ``momentum_drift``). Tests use it to check that a
        pipeline finds what was planted; a real market offers no such column.
    """

    prices: pd.DataFrame
    fundamentals: Dict[str, pd.DataFrame]
    sectors: Dict[str, str]
    truth: pd.DataFrame
    seed: int = 0
    params: Dict[str, float] = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.prices.index

    @property
    def tickers(self) -> List[str]:
        return list(self.fundamentals)


def _market_factor(seed: int, n: int, annual_return: float, calm_vol: float, stress_vol: float) -> Tuple[np.ndarray, np.ndarray]:
    """Daily market log returns with two volatility regimes, and the stress indicator."""
    draws = _stream(seed, "market").random((n, 2))
    normals = _stream(seed, "market", "normal").standard_normal(n)
    stress = np.zeros(n, dtype=bool)
    state = False
    for i in range(n):
        # Calm spells last about a year, stressed spells about six weeks.
        state = (draws[i, 0] > 1.0 / 30.0) if state else (draws[i, 0] < 1.0 / 250.0)
        stress[i] = state
    vol = np.where(stress, stress_vol, calm_vol) / np.sqrt(_TRADING_DAYS)
    drift = np.where(stress, -0.25, annual_return + 0.03) / _TRADING_DAYS
    return drift + vol * normals, stress


def simulate_equity_market(
    tickers: Sequence[str],
    start: DateLike = "2019-01-01",
    end: Optional[DateLike] = None,
    etfs: Iterable[str] = tuple(SYNTHETIC_ETFS),
    sectors: Optional[Mapping[str, str]] = None,
    seed: int = 0,
    value_half_life: float = 180.0,
    value_gap_vol: float = 0.10,
    momentum_half_life: float = 120.0,
    momentum_vol: float = 0.18,
    market_return: float = 0.07,
    split_tickers: Optional[Mapping[str, Tuple[str, float]]] = None,
    delist: Optional[Mapping[str, DateLike]] = None,
) -> SyntheticMarket:
    """
    Simulate daily prices and quarterly fundamentals for ``tickers`` and the style ETFs.

    Parameters
    ----------
    tickers : sequence of str
        Stocks to simulate. Each ticker's history depends only on ``seed`` and its own name.
    start, end : date-like
        First date returned and the exclusive end (default: tomorrow, so today is included).
    etfs : iterable of str
        ETFs to add, from :data:`SYNTHETIC_ETFS`. ``^IRX`` (the 13-week bill yield, in percent)
        is always included.
    sectors : mapping, optional
        Ticker -> sector. Unlisted tickers get a sector from their name.
    seed : int
        Seed of the whole simulation.
    value_half_life, value_gap_vol : float
        Half-life in days and long-run standard deviation of the gap between log price and
        log fundamental value. The gap closing is the planted value effect.
    momentum_half_life, momentum_vol : float
        Half-life in days and annualised standard deviation of each stock's slowly changing
        drift. This is the planted momentum effect.
    market_return : float
        Annual expected return of the market factor.
    split_tickers : mapping, optional
        Ticker -> (date, ratio) for stock splits. By default about one ticker in eight gets
        one split at a date drawn from its name.
    delist : mapping, optional
        Ticker -> last trading date. Prices are missing after it, as for a delisted stock.
    """
    tickers = list(dict.fromkeys(str(t) for t in tickers))
    start_ts = pd.Timestamp(start).normalize()
    end_ts = (pd.Timestamp(end) if end is not None else pd.Timestamp.today() + pd.Timedelta(days=1)).normalize()
    if end_ts <= start_ts:
        raise ValueError(f"end ({end_ts.date()}) must be after start ({start_ts.date()}).")
    calendar = pd.bdate_range(min(_EPOCH, start_ts), end_ts - pd.Timedelta(days=1), name="Date")
    n = len(calendar)
    if n < 2:
        raise ValueError("The simulation window holds fewer than two business days.")

    market, stress = _market_factor(seed, n, market_return, calm_vol=0.13, stress_vol=0.34)
    sector_names = sorted(set(SYNTHETIC_SECTORS) | set((sectors or {}).values()))
    sector_ret = {s: _stream(seed, "sector", s).standard_normal(n) * (0.09 / np.sqrt(_TRADING_DAYS)) for s in sector_names}

    phi_v = 0.5 ** (1.0 / value_half_life)
    phi_m = 0.5 ** (1.0 / momentum_half_life)
    sig_v = value_gap_vol * np.sqrt(1.0 - phi_v**2)
    sig_m = (momentum_vol / _TRADING_DAYS) * np.sqrt(1.0 - phi_m**2)

    columns: Dict[Tuple[str, str], np.ndarray] = {}
    fundamentals: Dict[str, pd.DataFrame] = {}
    truth_parts: List[pd.DataFrame] = []
    sector_of: Dict[str, str] = {}
    quarter_ends = pd.date_range(calendar[0], calendar[-1], freq="QE")

    for ticker in tickers:
        par = _stream(seed, "params", ticker).random(12)
        sector = (sectors or {}).get(ticker) or SYNTHETIC_SECTORS[zlib.crc32(ticker.encode()) % len(SYNTHETIC_SECTORS)]
        sector_of[ticker] = sector
        beta = 0.6 + 0.9 * par[0]
        idio_vol = (0.12 + 0.18 * par[1]) / np.sqrt(_TRADING_DAYS)
        div_yield = 0.0 if par[2] < 0.25 else 0.005 + 0.035 * par[2]
        price0 = 20.0 + 380.0 * par[3]
        shares0 = (0.2 + 9.8 * par[4] ** 2) * 1e9
        book_to_value = 0.30 + 0.25 * par[5]
        roe = 0.06 + 0.24 * par[6]
        margin = 0.05 + 0.25 * par[7]
        turnover = 0.002 + 0.008 * par[8]

        z = _stream(seed, "stock", ticker).standard_normal((n, 6))
        gap = _ar1(sig_v * z[:, 1], phi_v)                 # log price minus log fundamental value
        drift = _ar1(sig_m * z[:, 2], phi_m)               # slowly changing expected return
        fundamental = beta * market + 0.8 * sector_ret[sector] + idio_vol * z[:, 0]
        fundamental -= 0.5 * (idio_vol**2 + (0.8 * 0.09) ** 2 / _TRADING_DAYS)   # no free return from volatility
        fundamental[1:] += drift[:-1]
        log_ret = fundamental + np.diff(gap, prepend=0.0)
        log_px = np.log(price0) + np.cumsum(log_ret)
        close = np.exp(log_px)

        # What an investor who knew the model would expect for tomorrow's stock-specific return.
        expected = (phi_v - 1.0) * gap + drift

        # Open, high, low around the close.
        overnight = 0.35 * log_ret + 0.25 * idio_vol * z[:, 3]
        prev_close = np.concatenate([[close[0] * np.exp(-log_ret[0])], close[:-1]])
        open_ = prev_close * np.exp(overnight)
        day_vol = idio_vol * np.where(stress, 2.0, 1.0)
        high = np.maximum(open_, close) * np.exp(np.abs(z[:, 4]) * 0.45 * day_vol)
        low = np.minimum(open_, close) * np.exp(-np.abs(z[:, 5]) * 0.45 * day_vol)

        # Splits. Once a split has happened, Yahoo divides every earlier price by the ratio
        # (and multiplies earlier volume), so Close is continuous and the split day is flagged.
        splits = np.zeros(n)
        split_spec = (split_tickers or {}).get(ticker)
        if split_spec is None and split_tickers is None and par[9] < 0.125:
            split_spec = (_EPOCH + pd.Timedelta(days=1500 + int(2400 * par[10])), 2.0 if par[11] < 0.6 else 4.0)
        shares_adj = np.full(n, shares0)                   # share count on the download's split basis
        reported_shares = shares_adj.copy()                # share count as each report stated it
        if split_spec is not None:
            split_day, ratio = pd.Timestamp(split_spec[0]), float(split_spec[1])
            pos = int(calendar.searchsorted(split_day))
            if 0 < pos < n:
                splits[pos] = ratio
                shares_adj = np.full(n, shares0 * ratio)
                reported_shares = np.where(np.arange(n) < pos, shares0, shares0 * ratio)
                close, open_, high, low = close / ratio, open_ / ratio, high / ratio, low / ratio

        volume = shares_adj * turnover * np.exp(0.45 * z[:, 3] + 9.0 * np.abs(log_ret))

        # Quarterly dividends, then Yahoo's dividend adjustment for Adj Close.
        dividends = np.zeros(n)
        if div_yield > 0.0:
            month = 1 + int(par[10] * 3)
            pay_days = [d for d in pd.date_range(calendar[0], calendar[-1], freq="MS") if (d.month - month) % 3 == 0]
            for day in pay_days:
                pos = int(calendar.searchsorted(day + pd.Timedelta(days=9)))
                if 0 < pos < n:
                    dividends[pos] = close[pos - 1] * div_yield / 4.0
        factor = np.ones(n)
        paid = np.flatnonzero(dividends > 0)
        if len(paid):
            step = np.ones(n)
            step[paid - 1] = 1.0 - dividends[paid] / close[paid - 1]
            factor = np.cumprod(step[::-1])[::-1]
        adj_close = close * factor

        last_day = pd.Timestamp((delist or {}).get(ticker)) if ticker in (delist or {}) else None
        alive = np.ones(n, dtype=bool) if last_day is None else np.asarray(calendar <= last_day)
        for name, values in (("Open", open_), ("High", high), ("Low", low), ("Close", close), ("Adj Close", adj_close),
                             ("Volume", np.round(volume)), ("Dividends", dividends), ("Stock Splits", splits)):
            columns[(name, ticker)] = np.where(alive, values, np.nan)

        # Fundamentals: book value follows the fundamental value, flows follow book value.
        value_level = np.exp(log_px - gap) * shares0      # total fundamental value of the company
        q_pos = calendar.searchsorted(quarter_ends, side="right") - 1
        keep = q_pos >= 0
        q_idx, q_pos = quarter_ends[keep], q_pos[keep]
        noise = _stream(seed, "fundamentals", ticker).standard_normal((len(quarter_ends), 2))[keep]
        book = book_to_value * value_level[q_pos]
        fund = pd.DataFrame(
            {
                "shares": reported_shares[q_pos],
                "shares_restated": shares_adj[q_pos],
                "book_equity": book,
                "net_income": book * roe / 4.0 * (1.0 + 0.25 * noise[:, 0]),
                "revenue": book * roe / margin / 4.0 * (1.0 + 0.05 * noise[:, 1]),
                "filed": q_idx + pd.Timedelta(days=40),
            },
            index=pd.DatetimeIndex(q_idx, name="period_end"),
        )
        if last_day is not None:
            fund = fund[fund["filed"] <= last_day]
        fundamentals[ticker] = fund[fund.index >= start_ts - pd.Timedelta(days=800)]

        truth_parts.append(
            pd.DataFrame(
                {"expected_return": expected, "value_gap": gap, "momentum_drift": drift},
                index=pd.MultiIndex.from_product([calendar, [ticker]], names=["date", "ticker"]),
            )
        )

    for etf in etfs:
        if etf not in SYNTHETIC_ETFS:
            raise ValueError(f"Unknown synthetic ETF {etf!r}; available: {sorted(SYNTHETIC_ETFS)}.")
        beta, tracking, drift_ann = SYNTHETIC_ETFS[etf]
        noise = _stream(seed, "etf", etf).standard_normal(n) * tracking / np.sqrt(_TRADING_DAYS)
        ret = beta * market + noise + drift_ann / _TRADING_DAYS
        close = 100.0 * np.exp(np.cumsum(ret))
        prev = np.concatenate([[100.0], close[:-1]])
        wiggle = np.abs(_stream(seed, "etf", etf, "range").standard_normal((n, 2))) * 0.004
        columns[("Open", etf)] = prev * np.exp(0.3 * ret)
        columns[("High", etf)] = np.maximum(columns[("Open", etf)], close) * np.exp(wiggle[:, 0])
        columns[("Low", etf)] = np.minimum(columns[("Open", etf)], close) * np.exp(-wiggle[:, 1])
        columns[("Close", etf)] = close
        columns[("Adj Close", etf)] = close
        columns[("Volume", etf)] = np.round(5e7 * np.exp(6.0 * np.abs(ret)))
        columns[("Dividends", etf)] = np.zeros(n)
        columns[("Stock Splits", etf)] = np.zeros(n)

    # 13-week bill yield in percent, as Yahoo quotes ^IRX.
    bill = 3.5 + _ar1(_stream(seed, "tbill").standard_normal(n) * 0.02, 0.9995)
    bill = np.clip(bill, 0.05, 9.0)
    for name in ("Open", "High", "Low", "Close", "Adj Close"):
        columns[(name, _TBILL)] = bill
    for name in ("Volume", "Dividends", "Stock Splits"):
        columns[(name, _TBILL)] = np.zeros(n)

    prices = pd.DataFrame(columns, index=calendar)
    prices.columns = pd.MultiIndex.from_tuples(prices.columns, names=["Price", "Ticker"])
    window = calendar >= start_ts
    truth = pd.concat(truth_parts).sort_index() if truth_parts else pd.DataFrame(
        columns=["expected_return", "value_gap", "momentum_drift"]
    )
    if len(truth):
        truth = truth[truth.index.get_level_values("date") >= start_ts]
    return SyntheticMarket(
        prices=prices.loc[window].sort_index(axis=1),
        fundamentals=fundamentals,
        sectors=sector_of,
        truth=truth,
        seed=int(seed),
        params={
            "value_half_life": float(value_half_life), "value_gap_vol": float(value_gap_vol),
            "momentum_half_life": float(momentum_half_life), "momentum_vol": float(momentum_vol),
        },
    )


class _SyntheticTicker:
    """The four statement tables of ``yfinance.Ticker`` that the library reads."""

    _BALANCE = {"Ordinary Shares Number": "shares", "Stockholders Equity": "book_equity"}
    _INCOME = {"Net Income": "net_income", "Total Revenue": "revenue"}

    def __init__(self, fundamentals: Optional[pd.DataFrame], as_of: pd.Timestamp, history: str, restated: bool = False):
        if fundamentals is not None and restated:
            fundamentals = fundamentals.assign(shares=fundamentals["shares_restated"])
        self._fund = fundamentals
        self._as_of = as_of
        self._history = history

    def _table(self, rows: Mapping[str, str], annual: bool, flow: bool) -> pd.DataFrame:
        if self._fund is None or self._fund.empty:
            return pd.DataFrame()
        known = self._fund[self._fund["filed"] <= self._as_of]
        if known.empty:
            return pd.DataFrame()
        if annual:
            data = known[list(rows.values())]
            data = data.rolling(4, min_periods=4).sum() if flow else data
            data = data[data.index.month == 12].dropna()
        else:
            data = known[list(rows.values())]
        if self._history == "yahoo":
            # Yahoo serves only the last four fiscal years and the last five quarters.
            data = data.tail(4 if annual else 5)
        out = data.rename(columns={v: k for k, v in rows.items()}).T
        out = out[sorted(out.columns, reverse=True)]
        # Like Yahoo's tables: plain dates, newest first, no name and no frequency on the columns.
        out.columns = pd.DatetimeIndex(out.columns.to_numpy())
        return out

    @property
    def balance_sheet(self) -> pd.DataFrame:
        return self._table(self._BALANCE, annual=True, flow=False)

    @property
    def quarterly_balance_sheet(self) -> pd.DataFrame:
        return self._table(self._BALANCE, annual=False, flow=False)

    @property
    def income_stmt(self) -> pd.DataFrame:
        return self._table(self._INCOME, annual=True, flow=True)

    @property
    def quarterly_income_stmt(self) -> pd.DataFrame:
        return self._table(self._INCOME, annual=False, flow=False)


class SyntheticYahoo:
    """
    Stand-in for the ``yfinance`` module, backed by :func:`simulate_equity_market`.

    Pass it wherever the library accepts a ``yfinance``-like object
    (``fetch_yfinance_prices(..., yf=SyntheticYahoo())``, the examples' ``--offline`` switch).

    Parameters
    ----------
    seed : int
        Seed of the simulation.
    today : date-like, optional
        The simulation's "today": nothing after it exists, like a live feed. Defaults to
        the real current date. Tests move it forward to imitate consecutive daily runs.
    statement_history : {"full", "yahoo"}
        ``"yahoo"`` imitates the real service, which serves only the last four annual and
        five quarterly statements. ``"full"`` (default) returns every quarter.
    restate_shares : bool
        Share counts in the statements are as each report stated them (default), so they
        jump at a stock split. ``True`` restates them to the current split basis instead.
    unavailable : iterable of str
        Tickers that return no data at all, as Yahoo does for delisted companies.
    **simulation
        Passed to :func:`simulate_equity_market` (``sectors``, ``delist``, ...).
    """

    def __init__(
        self,
        seed: int = 0,
        today: Optional[DateLike] = None,
        statement_history: str = "full",
        restate_shares: bool = False,
        unavailable: Iterable[str] = (),
        **simulation,
    ):
        if statement_history not in ("full", "yahoo"):
            raise ValueError("statement_history must be 'full' or 'yahoo'.")
        self.seed = int(seed)
        self.restate_shares = bool(restate_shares)
        self.today = pd.Timestamp(today).normalize() if today is not None else None
        self.statement_history = statement_history
        self.unavailable = set(unavailable)
        self.simulation = dict(simulation)
        self.calls: List[dict] = []
        self._fundamentals: Dict[str, pd.DataFrame] = {}

    def _now(self) -> pd.Timestamp:
        return self.today if self.today is not None else pd.Timestamp.today().normalize()

    def _simulate(self, symbols: Sequence[str], start: DateLike, end: Optional[DateLike]) -> SyntheticMarket:
        last = self._now() + pd.Timedelta(days=1)
        end_ts = min(pd.Timestamp(end), last) if end is not None else last
        stocks = [s for s in symbols if s not in SYNTHETIC_ETFS and s != _TBILL and s not in self.unavailable]
        etfs = [s for s in symbols if s in SYNTHETIC_ETFS]
        return simulate_equity_market(stocks, start=start, end=end_ts, etfs=etfs, seed=self.seed, **self.simulation)

    def download(self, tickers, start=None, end=None, **kwargs) -> pd.DataFrame:
        """Same shape as ``yfinance.download(..., auto_adjust=False, actions=True)``."""
        symbols = [tickers] if isinstance(tickers, str) else list(tickers)
        self.calls.append({"tickers": symbols, "start": start, "end": end, **kwargs})
        start = start if start is not None else "2019-01-01"
        if pd.Timestamp(start) > self._now():
            return pd.DataFrame()
        market = self._simulate(symbols, start, end)
        self._fundamentals.update(market.fundamentals)
        wanted = [s for s in symbols if s not in self.unavailable]
        frame = market.prices.loc[:, market.prices.columns.get_level_values(1).isin(wanted)]
        if not kwargs.get("actions", True):
            frame = frame.drop(columns=["Dividends", "Stock Splits"], level=0)
        return frame.copy()

    def Ticker(self, symbol: str) -> _SyntheticTicker:  # noqa: N802 - mirrors yfinance
        if symbol in self.unavailable or symbol in SYNTHETIC_ETFS or symbol == _TBILL:
            return _SyntheticTicker(None, self._now(), self.statement_history)
        if symbol not in self._fundamentals:
            market = self._simulate([symbol], _EPOCH, None)
            self._fundamentals.update(market.fundamentals)
        return _SyntheticTicker(self._fundamentals.get(symbol), self._now(), self.statement_history, self.restate_shares)
