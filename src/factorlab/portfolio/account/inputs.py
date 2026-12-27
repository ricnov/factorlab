"""
From research data of several markets to the asset table and the risk model of one account, on any date.

The live run and the simulation call the same function, :func:`account_inputs`, with nothing later than the date
they ask for, so what the simulation tests is what the live run does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.analytics.performance_attribution import FactorDay
from factorlab.portfolio.account.funds import CORE_FUNDS, UCITS_FUNDS, IndexFund, fund_basis, look_through
from factorlab.portfolio.account.risk import AccountRisk, MarketFactors, Sleeve, build_account_risk
from factorlab.portfolio.account.taxes import ITALIAN_RATE, PurchaseTaxes, dividend_drag

__all__ = ["MarketData", "AccountData", "AccountInputs", "SAME_ISSUER", "account_inputs", "index_weights", "market_forecast", "dividends_per_share", "blend_alpha"]

#: Share classes and second listings of one company: the first is not bought when the second is in the table.
SAME_ISSUER: Mapping[str, str] = {
    "GOOG": "GOOGL",
    "FOX": "FOXA",
    "NWS": "NWSA",
    "UA": "UAA",
    "ASML": "ASML.AS",
}


@dataclass
class MarketData:
    """
    What the research pipeline knows about one market.

    Every frame has dates in the rows and tickers in the columns, in the currency of the market. ``alpha`` and
    ``covariance`` are functions of a date and may use only what was known on it.

    Parameters
    ----------
    key, currency : str
        ``us`` / ``USD``.
    close : pd.DataFrame
        Close prices without dividend adjustment.
    ret : pd.DataFrame
        Daily total returns.
    size : pd.DataFrame
        Market value, or another positive number to weight by, for the index of the market.
    member : pd.DataFrame
        True on the days a share belongs to the researched universe.
    alpha : callable
        Date -> expected return of each share above its market over the holding period.
    covariance : callable
        Date -> annual covariance matrix.
    half_spread : pd.DataFrame, optional
        Half the bid-ask spread as a share of the price.
    names, sectors, countries : mapping
        Labels of the shares.
    nasdaq100 : callable, optional
        Date -> tickers in the Nasdaq-100.
    index_members : callable, optional
        Date -> tickers in the index that the core fund and the sector funds follow, when the universe is wider: the
        S&P 500 of a universe that also has the rest of the Nasdaq-100. Only these make up the index of the market.
    sector_view : callable, optional
        Date -> expected return of each sector (index: the labels of ``sectors``) above the market over the holding
        period, from the sectors themselves. Used for top picks, to top up what the shares of a sector say.
    detail : callable, optional
        Date -> table with what speaks for each share, for the report (:func:`~factorlab.portfolio.account.picks.reasons`).
    fixed_members : bool
        True when ``member`` is the list of today for every past day. Such a list knows who did well.
    expected : sequence of str, optional
        Every share that should have a price today: a download that left some out is noticed by comparing with it.
    factors : callable, optional
        Date -> the factors behind the covariance matrix of that date (:class:`~factorlab.portfolio.account.risk.MarketFactors`,
        or a list with one per model when the matrix is an average of several).
        When every market has them the account's risk knows that industries and styles of two markets move together.
    factor_day : callable, optional
        Date -> what the risk model says about the returns of that day (:func:`~factorlab.analytics.factor_day`), None when
        it says nothing. With it the result of an account can be divided into industries, styles and the shares' own return
        (:func:`~factorlab.portfolio.account.attribution.attribute_account`).
    """

    key: str
    currency: str
    close: pd.DataFrame
    ret: pd.DataFrame
    size: pd.DataFrame
    member: pd.DataFrame
    alpha: Callable[[pd.Timestamp], pd.Series]
    covariance: Callable[[pd.Timestamp], pd.DataFrame]
    half_spread: Optional[pd.DataFrame] = None
    names: Mapping[str, str] = field(default_factory=dict)
    sectors: Mapping[str, str] = field(default_factory=dict)
    countries: Mapping[str, str] = field(default_factory=dict)
    nasdaq100: Optional[Callable[[pd.Timestamp], Iterable[str]]] = None
    index_members: Optional[Callable[[pd.Timestamp], Iterable[str]]] = None
    sector_view: Optional[Callable[[pd.Timestamp], pd.Series]] = None
    detail: Optional[Callable[[pd.Timestamp], pd.DataFrame]] = None
    fixed_members: bool = False
    expected: Sequence[str] = ()
    factors: Optional[Callable[[pd.Timestamp], Union[MarketFactors, Sequence[MarketFactors], None]]] = None
    factor_day: Optional[Callable[[pd.Timestamp], Optional[FactorDay]]] = None

    def __post_init__(self) -> None:
        self.dividends = dividends_per_share(self.close, self.ret)
        weights = self._index_size(self.size, self.member)
        total = weights.sum(axis=1)
        index = (weights * self.ret.reindex_like(weights)).sum(axis=1) / total.where(total > 0.0)
        self.index_ret = index.rename(self.key)

    def _index_size(self, size: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
        """Size at the close before of the members that have a return, by day."""
        prior = size.where(member.reindex_like(size).fillna(False).astype(bool)).shift(1)
        return prior.where(self.ret.reindex_like(prior).notna())

    def index_ret_weights(self, day: Any) -> pd.Series:
        """The weights behind ``index_ret`` on ``day``: they give it when multiplied by the returns of the day."""
        at = int(self.size.index.get_indexer([pd.Timestamp(day)])[0])
        if at < 1:
            return pd.Series(dtype=float)
        rows = self.size.index[at - 1 : at + 1]
        w = self._index_size(self.size.loc[rows], self.member.reindex(rows)).iloc[-1]
        return w.fillna(0.0) / float(w.sum()) if float(w.sum()) > 0.0 else pd.Series(dtype=float)


@dataclass
class AccountData:
    """
    Every series the account needs: its markets, the funds and the exchange rates.

    ``fund_close`` and ``fund_ret`` are in the account's currency. ``fx`` has one column per foreign currency with
    its units per unit of the account's currency (1.07 dollars per euro). ``mix`` is the reference: market -> weight.
    ``market_view`` (date -> market -> expected return over the holding period above the other markets) is used for
    top picks, where the markets compete.
    """

    markets: Sequence[MarketData]
    fund_close: pd.DataFrame
    fund_ret: pd.DataFrame
    fx: pd.DataFrame
    mix: Mapping[str, float]
    core: Mapping[str, str] = field(default_factory=lambda: dict(CORE_FUNDS))
    funds: Mapping[str, IndexFund] = field(default_factory=lambda: dict(UCITS_FUNDS))
    taxes: PurchaseTaxes = field(default_factory=PurchaseTaxes)
    currency: str = "EUR"
    fund_half_spread: float = 0.0004
    market_view: Optional[Callable[[pd.Timestamp], Mapping[str, float]]] = None

    def __post_init__(self) -> None:
        total = float(sum(float(self.mix.get(m.key, 0.0)) for m in self.markets))
        if total <= 0.0:
            raise ValueError("mix gives no weight to any of the markets.")
        for m in self.markets:
            if m.currency.upper() != self.currency.upper() and m.currency.upper() not in self.fx.columns:
                raise KeyError(f"fx has no column for {m.currency}.")
            if self.core.get(m.key) not in self.fund_close.columns:
                raise KeyError(f"No prices for the core fund {self.core.get(m.key)!r} of the market {m.key!r}.")

    def core_fund(self, market: str) -> IndexFund:
        """The index fund of a market, with usual costs when the menu does not describe it."""
        core = self.core[market]
        return self.funds.get(core) or IndexFund(core, core, market, "all", 0.001, 0.15, True)

    def calendar(self) -> pd.DatetimeIndex:
        """Every day on which at least one market has prices."""
        days = self.markets[0].close.index
        for m in self.markets[1:]:
            days = days.union(m.close.index)
        return pd.DatetimeIndex(days)


@dataclass
class AccountInputs:
    """
    Asset table, risk and exchange rates for :func:`~factorlab.portfolio.account.optimizer.optimize_account`.

    ``sectors`` is the part of each asset in each sector (1 for a share in its own, the weights inside a fund).
    """

    date: pd.Timestamp
    assets: pd.DataFrame
    risk: AccountRisk
    spot: Dict[str, float]
    info: Dict[str, Any] = field(default_factory=dict)
    sectors: pd.DataFrame = field(default_factory=pd.DataFrame)


def dividends_per_share(close: pd.DataFrame, ret: pd.DataFrame, min_yield: float = 0.0003) -> pd.DataFrame:
    """
    Cash dividends on their ex-dates, from closes without and total returns with dividends.

    ``close[d-1] * (1 + ret[d]) - close[d]``, ignoring differences below ``min_yield`` of the price (rounding of the
    adjusted closes) and missing prices.
    """
    c = close.astype(float)
    r = ret.reindex(index=c.index, columns=c.columns).astype(float)
    prev = c.ffill(limit=5).shift(1)
    cash = prev * (1.0 + r) - c
    return cash.where(cash > float(min_yield) * prev, 0.0).fillna(0.0)


def blend_alpha(
    forecasts: Mapping[float, pd.Series],
    decay: Mapping[float, float],
    holding_days: float,
) -> pd.Series:
    """
    Expected return over ``holding_days`` from forecasts for other horizons.

    A forecast for ``h`` days whose signal fades by ``decay[h]`` a day is worth ``(1 - exp(-d H)) / (1 - exp(-d h))``
    times as much over ``H`` days. Each forecast gives one such estimate of the same quantity; the result is their
    average.
    """
    parts = []
    for h, s in forecasts.items():
        d = max(float(decay.get(h, 0.0)), 1e-6)
        parts.append(s.astype(float) * (-np.expm1(-d * float(holding_days))) / (-np.expm1(-d * float(h))))
    if not parts:
        raise ValueError("blend_alpha needs at least one forecast.")
    return pd.concat(parts, axis=1).mean(axis=1)


def _last(frame: pd.DataFrame, date: pd.Timestamp, limit: int) -> Tuple[pd.Series, pd.Series]:
    """Last value of each column on or before ``date`` within ``limit`` rows, and the day it is from."""
    sub = frame.loc[:date].iloc[-int(limit):]
    if sub.empty:
        empty = pd.Series(np.nan, index=frame.columns)
        return empty, pd.Series(pd.NaT, index=frame.columns)
    values = sub.ffill().iloc[-1]
    days = sub.notna().to_numpy()
    pos = np.where(days.any(axis=0), days.shape[0] - 1 - np.argmax(days[::-1], axis=0), -1)
    stamps = pd.Series([sub.index[p] if p >= 0 else pd.NaT for p in pos], index=frame.columns)
    return values, stamps


def _split_forecast(
    alpha: pd.Series, bench: pd.Series, labels: Mapping[str, str], view: Optional[pd.Series], min_names: int = 3
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    A share's forecast in two steps: its sector against the market, and the share against its sector.

    The first step is what the forecasts of the shares in a sector add up to, topped up to ``view``, the forecast made
    for the sectors themselves. The signals of the shares contain the momentum of their sectors already, so only the
    part of the view that the sector averages do not show is added: a view added on top would count twice. A sector of
    fewer than ``min_names`` shares, or a share without a sector, has no average. The index has a forecast of zero.

    Returns ``(total, sector, share)``.
    """
    group = pd.Series([str(labels.get(t, "") or "") for t in alpha.index], index=alpha.index)
    w = bench.where(bench > 0.0)
    total = w.groupby(group).transform("sum")
    mean = ((w * alpha).groupby(group).transform("sum") / total.where(total > 0.0)).fillna(0.0)
    mean = mean.where((w.groupby(group).transform("count") >= int(min_names)) & (group != ""), 0.0)
    own, top = alpha - mean, mean
    if view is not None:
        wanted = group.map(view.astype(float).to_dict()).astype(float).fillna(0.0)
        pairs = pd.DataFrame({"mean": mean.groupby(group).first(), "view": wanted.groupby(group).first()})
        pairs = pairs[pairs["view"] != 0.0]
        x = pairs["view"] - pairs["view"].mean()
        there = float((x * pairs["mean"]).sum() / (x * x).sum()) if len(pairs) >= 3 and float((x * x).sum()) > 0.0 else 0.0
        top = mean + (1.0 - min(max(there, 0.0), 1.0)) * wanted
    # The index has no forecast of its own. In both parts together: a sector too small for an average is in the second one
    top = top - float((bench * (top + own)).sum())
    return top + own, top, own


def dividend_costs(
    m: MarketData, day: pd.Timestamp, px: pd.Series, bench: pd.Series, fund: IndexFund
) -> Tuple[pd.Series, float, pd.Series]:
    """
    Dividend yield of each share of ``bench.index``, that of the index, and what each share costs a year in dividend
    tax against holding ``fund``, from the dividends of the year before ``day``.
    """
    names = list(bench.index)
    tail = m.close.loc[:day].index[-252:]
    yields = (m.dividends.reindex(tail)[names].sum() / px.reindex(names)).clip(lower=0.0, upper=0.15).fillna(0.0)
    index_yield = float((bench * yields).sum())
    home = "United States" if m.currency.upper() == "USD" else ""
    drag = {t: dividend_drag(float(yields[t]), str(m.countries.get(t, home)), index_yield, fund.dividend_leak, fund.expense) for t in names}
    return yields, index_yield, pd.Series(drag, dtype=float).reindex(names)


def index_weights(
    m: MarketData, day: pd.Timestamp, names: Optional[Sequence[str]] = None, max_stale: int = 5
) -> pd.Series:
    """
    Weights of the shares in the index of a market on ``day``, by market value; zero for those outside it.

    ``names`` limits the table; without it every share with a price and a size is in it.
    """
    px, _ = _last(m.close, day, max_stale)
    size, _ = _last(m.size, day, max_stale)
    member = m.member.loc[:day].iloc[-1].reindex(px.index).fillna(False).astype(bool)
    if names is None:
        names = [str(t) for t in px.index if np.isfinite(px[t]) and px[t] > 0.0 and np.isfinite(size.get(t, np.nan))]
    in_index = [t for t in names if bool(member[t])]
    if m.index_members is not None:
        inner = {str(t) for t in m.index_members(day)}
        in_index = [t for t in in_index if t in inner] or in_index
    if len(in_index) < 2:
        raise ValueError(f"Fewer than two shares of {m.key} have a price, a size and a risk estimate on {day.date()}.")
    bench = size.reindex(in_index).astype(float)
    return (bench / float(bench.sum())).reindex(names).fillna(0.0)


def market_forecast(
    m: MarketData, day: pd.Timestamp, style: str = "core", tilt: float = 0.0, names: Optional[Sequence[str]] = None, max_stale: int = 5
) -> pd.DataFrame:
    """
    Forecasts of the shares of one market on ``day``: ``alpha`` above the index and its parts.

    Columns: ``member``, ``bench`` (weight in the index), ``alpha`` and its parts ``market`` (``tilt``), ``sector`` and
    ``share``. The index itself has a forecast of ``tilt``. ``names`` limits the table; without it every share with a
    price and a size is in it.
    """
    bench = index_weights(m, day, names, max_stale)
    names = list(bench.index)
    member = m.member.loc[:day].iloc[-1].reindex(names).fillna(False).astype(bool)
    alpha = m.alpha(day).reindex(names).astype(float).fillna(0.0)
    alpha = alpha - float((bench * alpha).sum())          # the index fund has no expected excess return
    sector, share = pd.Series(0.0, index=names), alpha
    if style == "picks":
        view = m.sector_view(day) if m.sector_view is not None else None
        alpha, sector, share = _split_forecast(alpha, bench, m.sectors, view)
    return pd.DataFrame(
        {"member": member, "bench": bench, "alpha": alpha + float(tilt), "market": float(tilt), "sector": sector, "share": share}
    )


def account_inputs(
    data: AccountData,
    date: Any,
    holding_days: float = 126.0,
    stocks: bool = True,
    funds: str = "all",
    keep: Iterable[str] = (),
    max_stale: int = 5,
    basis_window: int = 252,
    max_basis: float = 0.06,
    macro_window: int = 756,
    style: str = "core",
    max_volatility: float = 2.0,
    min_history: int = 120,
    link: bool = True,
) -> AccountInputs:
    """
    Asset table and account risk on ``date``.

    Parameters
    ----------
    stocks : bool
        False leaves only the funds in the table, for an account that holds nothing else.
    funds : str
        ``core`` (one fund per market) or ``all`` (also the funds on parts of a market).
    keep : iterable of str
        Assets held now: they stay in the table whatever the filters say, but are not bought when a filter drops
        them.
    max_stale : int
        A price older than this many trading days is no price.
    max_basis : float
        A fund whose return strays more than this (annual volatility) from the shares it is looked through to is not
        bought: its risk and forecast are not known well enough.
    style : str
        ``core``: index funds are the base of the account and every share has to beat them. ``picks``: single shares
        and funds on a part of a market compete for a few places, no broad index fund is bought, and the views on
        sectors and markets (``sector_view``, ``market_view``) enter the forecasts.
    max_volatility : float
        For ``picks``: a share that swings more than this many times as much as the middle share of its market is not
        bought. A forecast grows with the volatility of the share, so a list without this limit fills with the wildest
        shares, whatever the signals say.
    min_history : int
        A share with fewer daily returns than this in the past year, a new listing, is not bought: its forecast and its
        risk are not known yet.
    link : bool
        Join the markets through the factors of their risk models when every market has them (``MarketData.factors``);
        False joins them through their indices alone. ``info["linked"]`` says what was done.
    """
    if style not in ("core", "picks"):
        raise ValueError(f"style must be 'core' or 'picks', got {style!r}.")
    picks = style == "picks"
    day = pd.Timestamp(date).normalize()
    held = {str(t) for t in keep}
    spot = {self_ccy: float(v) for self_ccy, v in _last(data.fx, day, max_stale)[0].items() if np.isfinite(v)}
    home = data.currency.upper()
    fund_px, fund_day = _last(data.fund_close, day, max_stale)
    rows: List[Dict[str, Any]] = []
    sleeves: List[Sleeve] = []
    macro: Dict[str, pd.Series] = {}
    listed: set = set()
    info: Dict[str, Any] = {"fund_basis": {}, "no_risk": [], "stale": {}, "index_yield": {}, "sector_view": {}, "market_view": {}, "style": style, "wild": [], "young": []}
    parts: Dict[str, Dict[str, float]] = {}
    markets_view = {k: float(v) for k, v in dict(data.market_view(day) if picks and data.market_view is not None else {}).items()}
    info["market_view"] = markets_view
    years = float(holding_days) / 252.0

    for m in data.markets:
        fx = 1.0
        ccy = m.currency.upper()
        if ccy != home:
            if ccy not in spot:
                raise ValueError(f"No exchange rate for {ccy} on {day.date()}.")
            fx = 1.0 / spot[ccy]
        px, px_day = _last(m.close, day, max_stale)
        cov = m.covariance(day)
        cov = cov.loc[~cov.index.duplicated(), ~cov.columns.duplicated()]
        size, _ = _last(m.size, day, max_stale)
        member = m.member.loc[:day].iloc[-1].reindex(px.index).fillna(False).astype(bool)
        ok = px.notna() & (px > 0.0)
        names = [t for t in cov.index.astype(str) if t in px.index and bool(ok.get(t, False)) and np.isfinite(size.get(t, np.nan))]
        missing = [t for t in held if t in px.index and t not in names]
        info["no_risk"] += missing
        cov = cov.loc[names, names]
        tilt = markets_view.get(m.key, 0.0)
        told = market_forecast(m, day, style, 0.0, names, max_stale)
        bench, alpha, by_sector, by_share = told["bench"], told["alpha"], told["sector"], told["share"]
        if not stocks and funds != "all":
            alpha, by_sector, by_share = 0.0 * alpha, 0.0 * alpha, 0.0 * alpha
        if picks and m.sector_view is not None:
            info["sector_view"][m.key] = {str(k): float(v) for k, v in m.sector_view(day).items()}
        core = data.core[m.key]
        core_fund = data.core_fund(m.key)
        yields, index_yield, drags = dividend_costs(m, day, px, bench, core_fund)
        info["index_yield"][m.key] = index_yield
        spread = _last(m.half_spread, day, 21)[0].reindex(names) if m.half_spread is not None else pd.Series(np.nan, index=names)
        spread = spread.fillna(float(spread.median()) if spread.notna().any() else 0.0005)

        members_now = set(m.nasdaq100(day)) if m.nasdaq100 is not None else set()
        sleeve_funds: Dict[str, pd.Series] = {core: bench[bench > 0.0]}
        bases: Dict[str, float] = {}
        ret_eur = m.ret.loc[:day].iloc[-int(basis_window) - 25:]
        if ccy != home:
            q = data.fx[ccy].reindex(data.fx.index.union(ret_eur.index)).ffill().reindex(ret_eur.index)
            ret_eur = (1.0 + ret_eur).mul(q.shift(1) / q, axis=0) - 1.0
        everything = size.reindex(names).where(member.reindex(names)).fillna(0.0)
        core_proxy = (ret_eur.reindex(columns=names).fillna(0.0) @ bench).rename("p")
        core_ret = data.fund_ret[core].reindex(core_proxy.index) if core in data.fund_ret else None
        for ticker, fund in data.funds.items():
            if fund.market != m.key or ticker not in data.fund_close.columns or ticker == core:
                continue
            if funds != "all" and ticker not in held:
                continue
            if fund.core and ticker not in held:
                continue                                   # one market fund is enough
            inside = look_through(fund, everything if fund.rule == "nasdaq100" else bench, m.sectors, m.countries, members_now)
            if inside.empty or not np.isfinite(fund_px.get(ticker, np.nan)):
                continue
            proxy = (ret_eur.reindex(columns=inside.index).fillna(0.0) @ inside).rename("p")
            basis = np.nan
            if ticker in data.fund_ret:
                basis = fund_basis(data.fund_ret[ticker].reindex(proxy.index), proxy, core_ret, core_proxy, window=basis_window)
            info["fund_basis"][ticker] = basis
            sleeve_funds[ticker] = inside
            bases[ticker] = basis if np.isfinite(basis) else 0.10
        if core_ret is not None:
            info["fund_basis"][core] = fund_basis(core_ret, core_proxy, window=basis_window)

        core_cost = index_yield * core_fund.dividend_leak + core_fund.expense
        for ticker, inside in sleeve_funds.items():
            if not (np.isfinite(fund_px.get(ticker, np.nan)) and float(fund_px[ticker]) > 0.0):
                raise ValueError(f"No price for the fund {ticker} within {max_stale} trading days of {day.date()}.")
            fund = data.funds.get(ticker) or core_fund
            y = float((inside * yields.reindex(inside.index)).sum())
            basis = info["fund_basis"].get(ticker, np.nan)
            usable = ticker == core or (np.isfinite(basis) and basis <= float(max_basis) and not fund.core)
            broad = fund.rule == "all"
            top = 0.0 if broad else float((inside * by_sector.reindex(inside.index)).sum())
            own = 0.0 if broad else float((inside * by_share.reindex(inside.index)).sum())
            weights = inside.groupby([str(m.sectors.get(t, "") or "other") for t in inside.index]).sum()
            parts[ticker] = {str(k): float(v) for k, v in weights.items()}
            rows.append(
                {
                    "ticker": ticker, "name": fund.name, "market": m.key, "is_fund": True, "currency": home,
                    "price": float(fund_px[ticker]), "price_date": fund_day[ticker],
                    "alpha": tilt + (0.0 if broad else float((inside * alpha.reindex(inside.index)).sum())),
                    "alpha_market": tilt, "alpha_sector": top, "alpha_share": own, "tactical": picks and not broad,
                    "drag": y * fund.dividend_leak + fund.expense - core_cost
                    + (ITALIAN_RATE * y * (1.0 - fund.dividend_leak) if fund.distributing else 0.0),
                    "half_spread": float(data.fund_half_spread), "purchase_tax": 0.0, "can_buy": usable and not (picks and broad),
                    "dividend_yield": y, "sector": fund.rule.partition(":")[2] if fund.rule.startswith("sector:") else "", "country": "", "index_weight": np.nan, "rule": fund.rule,
                }
            )
        swing = pd.Series(np.sqrt(np.diag(cov.to_numpy(dtype=float))), index=names)
        wild = swing > float(max_volatility) * float(swing[bench > 0.0].median()) if picks else swing > np.inf
        info["wild"] += list(wild.index[wild])
        # Risk and forecasts of a share listed for some weeks rest on next to nothing
        days_known = m.ret.reindex(columns=names).loc[:day].iloc[-252:].notna().sum()
        young = days_known < int(min_history)
        info["young"] += list(young.index[young])
        if stocks or held:
            for t in names:
                if t not in held and not (stocks and member[t]):
                    continue
                country = str(m.countries.get(t, "United States" if ccy == "USD" else ""))
                double = SAME_ISSUER.get(t)
                has_double = double is not None and any(
                    double in other.close.columns and np.isfinite(_last(other.close[[double]], day, max_stale)[0].get(double, np.nan))
                    for other in data.markets
                )
                rows.append(
                    {
                        "ticker": t, "name": m.names.get(t, t), "market": m.key, "is_fund": False, "currency": ccy,
                        "price": float(px[t]) * fx, "price_date": px_day[t], "alpha": tilt + float(alpha[t]),
                        "alpha_market": tilt, "alpha_sector": float(by_sector[t]), "alpha_share": float(by_share[t]), "tactical": True,
                        "drag": float(drags[t]),
                        "half_spread": float(spread[t]), "purchase_tax": data.taxes.rate(t, day + pd.Timedelta(days=1)),
                        "can_buy": bool(stocks and member[t] and not has_double and not wild[t] and not young[t]),
                        "dividend_yield": float(yields[t]), "sector": str(m.sectors.get(t, "")), "country": country,
                        "index_weight": float(bench[t]), "rule": "",
                    }
                )
                parts[t] = {str(m.sectors.get(t, "") or "other"): 1.0}
        listed.update(px.index)
        behind = m.factors(day) if m.factors is not None and len(data.markets) > 1 else None
        models = [behind] if isinstance(behind, MarketFactors) else list(behind or [])
        if any(not set(names) <= set(f.exposures.index.astype(str)) for f in models):
            behind = None                                      # shares without exposures: join through the indices
        sleeves.append(
            Sleeve(m.key, ccy, float(data.mix.get(m.key, 0.0)), cov, bench, sleeve_funds, bases, behind)
        )
        macro[m.key] = m.index_ret.loc[:day].iloc[-int(macro_window):]
        if ccy != home and f"FX:{ccy}" not in macro:
            q = data.fx[ccy].loc[:day].iloc[-int(macro_window) - 1:].astype(float)
            macro[f"FX:{ccy}"] = (q.shift(1) / q - 1.0).iloc[1:]

    risk = build_account_risk(sleeves, pd.DataFrame(macro), account_currency=home, link=link)
    info["linked"] = risk.linked
    assets = pd.DataFrame(rows).set_index("ticker")
    assets = assets[~assets.index.duplicated(keep="first")]
    late = assets["price_date"].map(lambda d: int(np.busday_count(pd.Timestamp(d).date(), day.date())) if pd.notna(d) else 99)
    info["stale"] = {str(t): int(v) for t, v in late[late > 0].items()}
    info["years"] = years
    sectors = pd.DataFrame(parts).T.reindex(assets.index).fillna(0.0)
    return AccountInputs(date=day, assets=assets, risk=risk, spot=spot, info=info, sectors=sectors)
