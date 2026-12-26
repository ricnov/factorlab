"""
Short lists of top picks: which stocks to hold, and when to replace one.

A list of ``n`` stocks out of ``M`` pays for every replacement. Selling a pick as soon as it is no longer among the best
``n`` costs more than the forecasts earn; keeping it for ever earns nothing. This module answers how far a pick may fall
before it is replaced, what the list earns after costs if the forecasts are as good as they are taken to be, and builds
the list with that rule.

**The rule.** Let the score of a stock be a standard normal variable ``x`` whose correlation with its own value ``t``
years later is ``exp(-kappa t)`` (an Ornstein-Uhlenbeck process), and let holding it earn ``payoff * x`` a year above the
average stock. A pick enters when its score is at least ``b`` and leaves when it has fallen to ``a``. The time from ``b``
to ``a`` and back is known in closed form (first-passage times)::

    down = sqrt(2 pi) / kappa * int_a^b exp(u^2/2) (1 - Phi(u)) du        years in the list
    up   = sqrt(2 pi) / kappa * int_a^b exp(u^2/2) Phi(u) du              years outside it

and a pick collects ``payoff (b - a) / kappa`` while it is held, by the martingale ``x_t + kappa int x``. Give every place in
the list a price ``g`` a year, chosen so that ``n`` places are taken on average. Each stock then has a stopping problem of
its own, solved by smooth pasting: the price is the average score between the two thresholds,
``g = payoff * E[x | a < x < b]``, and::

    int_a^b [1 - exp((x^2 - a^2)/2) + G sqrt(2 pi) exp(x^2/2) (Phi(x) - Phi(a))] dx  =  cost * kappa / payoff,    G = g / payoff

Together with ``down / (down + up) = n / M`` these are two equations for ``a`` and ``b``. Only two numbers matter: the
share of the universe that is held, and the cost of a replacement against what a score earns during its life,
``cost * kappa / payoff``.

**The limit.** A list has exactly ``n`` names at all times. Asking for ``n`` only on average, and trading at any moment, leaves
more freedom, so ``net`` is an upper limit for every rule that uses these scores (the relaxation of Whittle 1988 for restless
bandits). In simulations with 500 stocks and 10 or 20 names the simple rule "replace a pick when a stock outside promises at
least ``advantage`` a year more" reaches 90% to 99% of it.

**Looks.** Someone who looks only once in a while finds a pick already below ``a`` and the next one already above ``b``. The
thresholds then belong closer together, each by 0.5826 standard deviations of what a score moves between two looks (the
correction of Chernoff and Petkau for optimal stopping in discrete time)::

    advantage = payoff [b - a - 2 * 0.5826 sqrt(1 - exp(-2 kappa * look))]

In simulations this is the best hurdle to within 1% of its return, for looks from every bar to every second half-life.

**Different costs.** Stocks of several markets do not cost the same to trade: a second currency or a tax on purchases can triple
the cost of a replacement. The hurdle of a swap is then the ``advantage`` that belongs to the cost of the stock that is bought. In
simulations with two markets this reaches 96% to 97% of the limit of the relaxation, and one hurdle for the average cost
46% to 95%: the list has to lean to the stocks that are cheap to trade, the more so the shorter the forecasts last.

A list that is held against a benchmark also carries risk, which :class:`TopPicksOptimizer` takes off the expected return
of each stock at the margin before it applies the rule.

References
----------
* Whittle, P. (1988). Restless Bandits: Activity Allocation in a Changing World. Journal of Applied Probability 25A.
* Dixit, A. (1989). Entry and Exit Decisions under Uncertainty. Journal of Political Economy 97(3).
* Chernoff, H. and Petkau, A. J. (1986). Numerical Solutions for Bayes Sequential Decision Problems. SIAM Journal on Scientific
  and Statistical Computing 7(1).
* Ding, Z. and Martin, R. D. (2017). The Fundamental Law of Active Management: Redux. Journal of Empirical Finance 43.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from warnings import warn

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import erfcx, ndtr, ndtri

from factorlab.portfolio.optimization.constrained_mvo import ConstrainedMeanVarianceOptimizer

__all__ = ["ReplacementBand", "replacement_band", "ic_per_bar", "plan_top_picks", "TopPicksOptimizer"]

_X, _W = np.polynomial.legendre.leggauss(160)
_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
_OVERSHOOT = 0.5826         # -zeta(1/2) / sqrt(2 pi): how far a random walk of unit steps is past a line when it is first seen there
_MAX_COST_RATIO = 8.0       # beyond this a score earns less in its life than its replacement costs by so much that nothing is ever replaced


def _clock(index: pd.Index) -> pd.DatetimeIndex:
    """The dates of the returns as instants without a time zone, so that those of different calls can be compared."""
    dates = pd.DatetimeIndex(pd.to_datetime(index))
    return dates if dates.tz is None else dates.tz_convert("UTC").tz_localize(None)


# ---------------------------------------------------------------------------------------------- the two thresholds
def _nodes(a: float, b: float) -> Tuple[np.ndarray, np.ndarray]:
    return 0.5 * (b - a) * _X + 0.5 * (a + b), 0.5 * (b - a) * _W


def _time_down(a: float, b: float) -> float:
    """Mean time from ``b`` down to ``a``, in units of ``1 / kappa``."""
    x, w = _nodes(a, b)
    return _SQRT_2PI * float(w @ (0.5 * erfcx(x / np.sqrt(2.0))))


def _time_up(a: float, b: float) -> float:
    x, w = _nodes(a, b)
    return _SQRT_2PI * float(w @ (0.5 * erfcx(-x / np.sqrt(2.0))))


def _mass(a: float, x: Any) -> Any:
    """``Phi(x) - Phi(a)`` without loss of digits in the upper tail."""
    return np.where(a > 0.0, ndtr(-a) - ndtr(-np.asarray(x)), ndtr(x) - ndtr(a))


def _place_price(a: float, b: float) -> float:
    return float((np.exp(-0.5 * a * a) - np.exp(-0.5 * b * b)) / (_SQRT_2PI * _mass(a, b)))


def _value_between(a: float, b: float) -> float:
    x, w = _nodes(a, b)
    return float(w @ (1.0 - np.exp(0.5 * (x * x - a * a)) + _place_price(a, b) * _SQRT_2PI * np.exp(0.5 * x * x) * _mass(a, x)))


def _lower(width: float, share: float) -> float:
    """The lower threshold at which stocks spend the given share of the time in the list."""
    def gap(a: float) -> float:
        down = _time_down(a, a + width)
        return float(np.log(down / (down + _time_up(a, a + width)) / share))

    return float(brentq(gap, -12.0 - width, 0.5 - ndtri(share), xtol=1e-12))


@dataclass(frozen=True)
class ReplacementBand:
    """
    When to replace a pick, and what the list earns, in the units of :func:`replacement_band`.

    ``enter`` and ``leave`` are scores in standard deviations, ``enter_rank`` and ``leave_rank`` the same as a share of the
    universe (0.4: the pick may fall to the 40th percentile from the top). ``advantage`` is the difference in expected
    return a year that a replacement needs. ``holding_period`` is in years, ``replacements`` a year and place.
    ``gross``, ``cost`` and ``net`` are the return of the list a year above the average stock when it is watched all the time;
    ``net`` is an upper limit for every rule that uses the same scores, however often it looks.
    """

    enter: float
    leave: float
    enter_rank: float
    leave_rank: float
    advantage: float
    holding_period: float
    replacements: float
    gross: float
    cost: float
    net: float
    cost_ratio: float

    def to_series(self) -> pd.Series:
        return pd.Series(asdict(self), dtype=float)


def replacement_band(
    n_names: float, n_assets: float, round_trip_cost: float, payoff: float, half_life: float, ann_factor: float = 252.0,
    look_every: float = 1.0,
) -> ReplacementBand:
    """
    How far a pick may fall before it is worth replacing.

    Parameters
    ----------
    n_names, n_assets : float
        Places in the list and stocks to choose from.
    round_trip_cost : float
        Cost of replacing one pick, as a share of its position: a sale and a purchase, fixed fees included.
    payoff : float
        Expected return a year, above the average stock, of one standard deviation of the score:
        ``ic_per_bar(...) * volatility_per_bar * ann_factor``, or the cross-sectional standard deviation of the expected
        returns themselves.
    half_life : float
        Bars after which the correlation of a score with its own past has fallen to one half.
    look_every : float
        Bars between two looks at the list. The rarer the looks, the lower the hurdle: there is no second chance next bar.

    Returns
    -------
    ReplacementBand
    """
    share = float(n_names) / float(n_assets)
    if not (np.isfinite(share) and 0.0 < share < 0.5):
        raise ValueError("n_names must be > 0 and less than half of n_assets.")
    if not (np.isfinite(round_trip_cost) and float(round_trip_cost) >= 0.0):
        raise ValueError("round_trip_cost must be finite and >= 0.")
    for name, value in (("payoff", payoff), ("half_life", half_life), ("ann_factor", ann_factor), ("look_every", look_every)):
        if not (np.isfinite(value) and float(value) > 0.0):
            raise ValueError(f"{name} must be finite and > 0.")
    fade = float(np.log(2.0)) / float(half_life)                    # of one bar
    kappa = fade * float(ann_factor)
    payoff = float(payoff) * fade / -float(np.expm1(-fade))         # a score earns `payoff` over its first bar and fades during it
    between = _OVERSHOOT * float(np.sqrt(-np.expm1(-2.0 * fade * float(look_every))))
    ratio = float(round_trip_cost) * kappa / float(payoff)
    used = min(ratio, _MAX_COST_RATIO)
    if used < 1e-9:        # free replacements: hold the best n at every moment
        b = float(-ndtri(share))
        best = float(np.exp(-0.5 * b * b) / _SQRT_2PI / share) * float(payoff)
        return ReplacementBand(b, b, share, share, 0.0, 0.0, np.inf, best, 0.0, best, ratio)

    def gap(width: float) -> float:
        a = _lower(width, share)
        return float(np.log(_value_between(a, a + width) / used))

    high = 1.0
    while gap(high) < 0.0:
        high *= 1.5
    low = high / 1.5
    while gap(low) > 0.0:
        low *= 0.5
    width = float(brentq(gap, low, high, xtol=1e-10))
    a = _lower(width, share)
    b = a + width
    down = _time_down(a, b)
    cycles = kappa / (down + _time_up(a, b)) / share       # replacements a year and place
    gross, cost = float(payoff) * width / kappa * cycles, float(round_trip_cost) * cycles
    if ratio > _MAX_COST_RATIO:
        gross = cost = cycles = 0.0
        down = np.inf
    between = min(between, 0.5 * width)
    b, a = b - between, a + between
    return ReplacementBand(
        b, a, float(ndtr(-b)), float(ndtr(-a)), float(payoff) * (b - a), down / kappa, cycles, gross, cost, gross - cost, ratio
    )


def ic_per_bar(ic: float, horizon: float, half_life: float) -> float:
    """
    Information coefficient of one bar that belongs to an ``ic`` measured over ``horizon`` bars.

    A score fades while the return is measured: ``ic * sqrt(horizon) = ic_1 * (1 + r + ... + r^(horizon-1))`` with
    ``r = 0.5 ** (1 / half_life)``. The optimizers of this library take the information coefficient of one bar.
    """
    if not (float(horizon) >= 1.0 and float(half_life) > 0.0):
        raise ValueError("horizon must be >= 1 and half_life > 0.")
    r = 0.5 ** (1.0 / float(half_life))
    return float(ic) * float(np.sqrt(horizon)) * (1.0 - r) / (1.0 - r ** float(horizon))


def plan_top_picks(
    n_assets: int,
    ic: float,
    half_life: float,
    volatility: float,
    capital: float,
    order_fee: float = 0.0,
    cost_rate: float = 0.0,
    names: Sequence[int] = (5, 10, 15, 20, 30, 40),
    horizon: float = 21,
    ic_volatility: float = 0.0,
    ic_error: float = 0.0,
    common_tracking_error: float = 0.0,
    years: Sequence[float] = (1, 3, 5),
    ann_factor: float = 252.0,
    look_every: float = 1.0,
) -> pd.DataFrame:
    """
    What a list of top picks can earn, by number of names: a plan before any backtest.

    Parameters
    ----------
    n_assets : int
        Stocks to choose from.
    ic : float
        Cross-sectional information coefficient over ``horizon`` bars.
    half_life : float
        Half-life of the scores in bars.
    volatility : float
        Volatility a year of the difference between a typical stock's return and the average stock's (large US companies: about
        0.28), without the shared part in ``common_tracking_error``.
    capital, order_fee, cost_rate : float
        Money in the list, flat fee of one order in the same currency, and the costs of one order in proportion to its value
        (spread, currency exchange, taxes).
    ic_volatility : float
        Standard deviation from period to period of the true information coefficient over ``horizon`` bars, without the part
        that is sampling noise (``1 / sqrt(n_assets)``). It is a risk that all picks share, so more names do not remove it.
    ic_error : float
        Standard error of ``ic``. The odds then allow for a skill that is not what it seems.
    common_tracking_error : float
        Tracking error a year against the average stock that comes from shared factors.
    names : sequence of int
        Numbers of names. Those that are half of ``n_assets`` or more are left out with a warning.
    years : sequence of float
        Horizons of the odds.
    look_every : float
        Bars between two looks (sets ``leave_rank``).

    Returns
    -------
    pd.DataFrame
        One row per number of names: ``round_trip_cost``, ``leave_rank`` (share of the universe), ``holding_months``,
        ``orders_per_year``, ``gross``, ``cost``, ``net`` (returns a year above the average stock), ``tracking_error``,
        ``growth`` (``net`` minus half the squared tracking error: the difference in compound growth), ``break_even_ic`` (the
        information coefficient at which ``growth`` is zero, so the list only keeps up with the average stock; infinite if not
        even a perfect forecast would do) and
        ``beats_<y>y``, the probability of being ahead of the average stock after ``y`` years.

    Notes
    -----
    ``net`` is the upper limit of :func:`replacement_band`; the rules of :class:`TopPicksOptimizer` stay a little below it.
    The odds take returns as normal. The comparison is with the equal-weighted universe: a capitalization-weighted index can
    do better or worse than that for years.
    """
    if not (float(capital) > 0.0 and float(order_fee) >= 0.0 and float(cost_rate) >= 0.0):
        raise ValueError("capital must be > 0, order_fee and cost_rate >= 0.")
    if not np.isfinite([capital, order_fee, cost_rate, ic, volatility, ic_volatility, ic_error, common_tracking_error]).all():
        raise ValueError("all inputs must be finite.")
    if not (float(ic) > 0.0 and float(volatility) > 0.0 and min(ic_volatility, ic_error, common_tracking_error) >= 0.0):
        raise ValueError("ic and volatility must be > 0; ic_volatility, ic_error and common_tracking_error >= 0.")
    per_ic = ic_per_bar(1.0, horizon, half_life) * float(volatility) * float(np.sqrt(ann_factor))

    def growth(skill: float, k: int, cost: float) -> Tuple[float, float, ReplacementBand]:
        z = replacement_band(k, n_assets, cost, skill * per_ic, half_life, ann_factor, look_every)
        score = z.gross / (skill * per_ic)          # average score of the picks
        te = float(np.sqrt(volatility ** 2 * (1.0 / k + (score * ic_volatility) ** 2) + common_tracking_error ** 2))
        return z.net - 0.5 * te ** 2, te, z

    fits = [k for k in names if 0 < 2 * k < n_assets]
    if len(fits) < len(list(names)):
        left = [k for k in names if k not in fits]
        if not fits:
            raise ValueError(f"names={left}: a list has at least one name and less than half of the {n_assets} assets.")
        warn(f"plan_top_picks leaves out names={left}: not less than half of the {n_assets} assets.", RuntimeWarning)
    rows: Dict[int, Dict[str, float]] = {}
    for k in fits:
        cost = 2.0 * (float(cost_rate) + float(order_fee) * float(k) / float(capital))
        g, te, z = growth(float(ic), k, cost)
        low, high = 0.5 * float(ic), float(ic)
        while high < 1.0 and growth(high, k, cost)[0] < 0.0:
            high = min(2.0 * high, 1.0)
        reachable = growth(high, k, cost)[0] >= 0.0
        while growth(low, k, cost)[0] > 0.0:
            low *= 0.5
        doubt = z.gross / float(ic) * float(ic_error)
        rows[int(k)] = {
            "round_trip_cost": cost, "leave_rank": z.leave_rank, "holding_months": 12.0 * z.holding_period,
            "orders_per_year": 2.0 * k * z.replacements, "gross": z.gross, "cost": z.cost, "net": z.net, "tracking_error": te, "growth": g,
            "break_even_ic": float(brentq(lambda v: growth(v, k, cost)[0], low, high, xtol=1e-7)) if reachable else np.inf,
            **{f"beats_{y:g}y": float(ndtr(g * np.sqrt(y) / np.sqrt(te ** 2 + y * doubt ** 2))) for y in years},
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("names")


# ------------------------------------------------------------------------------------------------- the list itself
class TopPicksOptimizer(ConstrainedMeanVarianceOptimizer):
    """
    A long-only list of ``n_names`` stocks with the highest expected return for the risk they add, replaced only when it pays.

    Every place in the list is worth the same share of the budget. Weights then drift with prices: nothing is traded to
    bring them back, except a pick that has grown above ``max_weight``, which is cut to an equal share. Money that comes free
    or is added first fills empty places, then brings the smallest picks back to an equal share, and only what is left goes to the
    pick with the best prospects. A pick is replaced when a stock outside promises at least ``advantage`` a year more, after what each of the two adds to the risk of
    the list::

        (alpha_i - alpha_j) - risk_aversion * ann_factor * [marginal risk of i - marginal risk of j]  >=  advantage

    Risk is the variance of the differences from the benchmark, as in :class:`ConstrainedMeanVarianceOptimizer`. That is not
    a pull towards the benchmark's stocks. With the variance of the whole list instead, the risk of the market would count
    and the return for bearing it would not, and the list would fill with stocks of low beta.

    Parameters
    ----------
    n_names : int
        Places in the list.
    half_life : float
        Bars after which the correlation of a score with its own past has fallen to one half. Sets ``advantage`` together with
        ``round_trip_cost``.
    round_trip_cost : float, mapping, pd.Series or pd.DataFrame
        Cost of buying and later selling a pick as a share of its position, fixed fees and purchase taxes included: one number, or
        by asset (also by ``(date, asset)`` or wide) when the markets of the universe differ. An asset without a cost takes the
        highest known one, with a warning.
    look_every : float
        Bars between two looks at the list, as in :func:`replacement_band`.
    advantage : float, optional
        Expected return a year that a replacement has to add. Default: :func:`replacement_band` with the spread of the
        expected returns on the day as ``payoff`` and the cost of the stock to be bought.
    risk_model, benchmark, ic, risk_estimator, ann_factor, window_size
        As in :class:`ConstrainedMeanVarianceOptimizer`. ``benchmark`` is ``"equal"`` by default: the average stock.
        ``ann_factor`` is the risk model's, or 252 without one.
    risk_aversion : float
        Weight of the active variance, as in :class:`ConstrainedMeanVarianceOptimizer`. ``0`` chooses by expected return alone.
    max_weight : float, optional
        A pick above this weight is cut back to an equal share. Default: one and a half times an equal share.
    budget : float
        Share of the account in the list. A list that is worth more than that by at least a fifth of a place is scaled down.
    groups, max_group_weight : optional
        Groups (sectors, countries) as in :class:`ConstrainedMeanVarianceOptimizer`: one grouping, or several by name
        (``{"sector": ..., "country": ...}``). And the largest weight of a group: one number, or one by name of the grouping. No
        purchase takes a group above it; a group that grows above it with prices is left alone.

    Attributes
    ----------
    diagnostics_ : dict
        ``swaps`` (one dictionary per replacement: ``sold``, ``bought``, ``gain`` a year, ``advantage``), ``bought`` and
        ``sold`` (all names, replacements included), ``trimmed``, ``scaled`` (True if the list was above the budget),
        ``fixed`` (names given to :meth:`hold_fixed`), ``band`` (:class:`ReplacementBand` or None) and ``advantage``
        (both for the median cost of the stocks with a score),
        ``n_names``, ``tracking_error`` and ``predicted_vol`` a year, ``expected_return`` a year above the average stock,
        ``turnover`` (one-way), ``cash``, ``benchmark_coverage``, ``without_score`` (picks), ``dropped_assets``, ``status``.

    Notes
    -----
    A stock without a score cannot be bought. For a pick that loses its score the last one counts, faded with ``half_life``, so a gap
    in the data is no reason to sell and a pick that is no longer scored goes in the end. The optimizer remembers the scores of its earlier calls;
    a pick that it has never seen with a score is kept (name such picks in the scores yourself if every call is made by a new
    process). A pick without a risk forecast is sold. When fewer than twice ``n_names`` stocks have a score nothing is replaced.
    ``BacktestEngine`` passes the picks that cannot be traded on a day (another exchange is closed) to :meth:`hold_fixed`, so that
    their places are not filled twice.

    A high ``ic`` makes the hurdle look small. Forecasts that are taken for better than they are bring more trades and more risk and no
    more growth. When in doubt take the lower value.
    """

    def __init__(
        self,
        n_names: int = 10,
        half_life: float = 63.0,
        round_trip_cost: Any = 0.005,
        look_every: float = 1.0,
        advantage: Optional[float] = None,
        risk_model: Any = None,
        benchmark: Any = "equal",
        risk_aversion: float = 1.0,
        ic: Optional[float] = None,
        max_weight: Optional[float] = None,
        groups: Any = None,
        max_group_weight: Any = None,
        budget: float = 1.0,
        risk_estimator: str = "ledoit_wolf",
        **kwargs: Any,
    ):
        unknown = sorted(set(kwargs) - {"window_size", "ann_factor", "risk_estimator_params"})
        if unknown:
            raise TypeError(f"TopPicksOptimizer does not take {unknown}. ConstrainedMeanVarianceOptimizer has limits of every kind and max_names.")
        if isinstance(n_names, bool) or int(n_names) != float(n_names) or int(n_names) < 1:
            raise ValueError("n_names must be a whole number >= 1.")
        for what, value in (("half_life", half_life), ("look_every", look_every), ("budget", budget)):
            if not (np.isfinite(value) and float(value) > 0.0):
                raise ValueError(f"{what} must be finite and > 0.")
        if np.isscalar(round_trip_cost) and not (np.isfinite(round_trip_cost) and float(round_trip_cost) >= 0.0):
            raise ValueError("round_trip_cost must be finite and >= 0.")
        if advantage is not None and not (np.isfinite(advantage) and float(advantage) >= 0.0):
            raise ValueError("advantage must be finite and >= 0.")
        if (groups is None) != (max_group_weight is None):
            raise ValueError("groups and max_group_weight go together.")
        if not (np.isfinite(risk_aversion) and float(risk_aversion) >= 0.0):
            raise ValueError("risk_aversion must be finite and >= 0.")
        place = float(budget) / int(n_names)
        limit = 1.5 * place if max_weight is None else float(max_weight)
        if not place - 1e-12 <= limit:
            raise ValueError(f"max_weight={limit:g} is less than an equal share of {place:g}.")
        caps = self._group_limits(groups, max_group_weight, place)
        if risk_model is None or not hasattr(risk_model, "ann_factor"):
            kwargs.setdefault("ann_factor", 252)            # stocks; the base class counts 365 bars a year
        super().__init__(
            risk_model=risk_model, benchmark=benchmark, risk_aversion=float(risk_aversion) or 1.0, ic=ic, max_weight=limit, min_weight=0.0,
            groups=groups, group_bounds=({"*": (None, caps[None])} if None in caps else {k: {"*": (None, v)} for k, v in caps.items()}) or None, relative=False,
            budget=budget, fully_invested=False, risk_estimator=risk_estimator, normalize_weights=False, **kwargs,
        )
        self.name = "TopPicksOptimizer"
        self.description = "A short long-only list of top picks, replaced only when a replacement earns more than it costs."
        self.risk_aversion = float(risk_aversion)       # 0 is allowed here: the list is then chosen by expected return alone
        self.n_names = int(n_names)
        self.half_life = float(half_life)
        self.look_every = float(look_every)
        self.round_trip_cost = float(round_trip_cost) if np.isscalar(round_trip_cost) else round_trip_cost
        self.advantage = None if advantage is None else float(advantage)
        self.max_group_weight = max_group_weight
        self._fixed: Optional[pd.Series] = None
        self._seen: Dict[Any, Tuple[pd.Timestamp, float, float]] = {}        # last expected return of each stock: date, value, average of that day
        self._seen_on: Optional[pd.Timestamp] = None

    @staticmethod
    def _group_limits(groups: Any, max_group_weight: Any, place: float) -> Dict[Any, float]:
        """The largest weight of a group by name of the grouping; under None when there is only one grouping."""
        if groups is None:
            return {}
        several = isinstance(groups, Mapping) and any(isinstance(v, (pd.Series, pd.DataFrame, Mapping)) for v in groups.values())
        by_name = isinstance(max_group_weight, Mapping)
        if by_name and not (several and set(max_group_weight) <= set(groups)):
            raise ValueError("max_group_weight by name needs groups with the same names, such as {'sector': ..., 'country': ...}.")
        caps = {k: float(v) for k, v in max_group_weight.items()} if by_name else dict.fromkeys(groups if several else [None], float(max_group_weight))
        for v in caps.values():
            if not v >= place - 1e-12:
                raise ValueError(f"max_group_weight={v:g} is less than one place of {place:g}.")
        return caps

    def hold_fixed(self, weights: Optional[pd.Series]) -> None:
        """
        Name the picks that cannot be traded at the next call of ``transform``, with their current weights.

        They keep their place, their weight counts in the budget and in the limit of their group, and nothing else is bought
        in their stead. Leave them, and the other stocks of a closed exchange, among the assets given to ``fit`` and without a score in the
        signals: only then do they count in the risk. ``BacktestEngine`` does all this on days when a pick has no price.
        """
        fixed = None if weights is None else weights.astype(float)
        self._fixed = None if fixed is None else fixed[fixed > 1e-9]

    def attribution(self) -> Any:
        """Not available: the list is chosen by a rule and not by an optimum with prices of its limits."""
        raise ValueError("TopPicksOptimizer has no attribution: see diagnostics_['swaps'].")

    def names_frontier(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Not available: see :func:`plan_top_picks`."""
        raise ValueError("TopPicksOptimizer has no names_frontier: see plan_top_picks.")

    def _enforce_box_bounds_if_needed(self, weights: pd.Series, target_budget: float) -> pd.Series:
        return weights

    def _refresh_post_transform_diagnostics(self, final_weights: pd.Series) -> None:
        return None

    # ------------------------------------------------------------------------------------------------------- solve
    def _compute_estimators(self, returns: pd.DataFrame) -> Dict[str, Any]:
        out = super()._compute_estimators(returns)
        out["dates"] = _clock(returns.index)
        return out

    def _compute_weights(self, estimators: Dict[str, Any], signals: Optional[pd.Series], current_weights: Optional[pd.Series]) -> pd.Series:
        fixed, self._fixed = self._fixed, None
        if signals is None:
            raise ValueError(f"{self.name} needs signals.")
        assets: List[Any] = list(estimators["assets"])
        inside = set(assets)
        n, as_of, year = len(assets), estimators["as_of"], float(self.ann_factor)
        scores = signals.reindex(assets).astype(float).to_numpy(dtype=float)
        known = np.isfinite(scores)
        alpha = np.where(known, scores, 0.0) * year
        if self.ic is not None:
            alpha = alpha * self.ic * self._score_volatility(estimators)
        alpha, faded = self._recall(alpha, known, assets, estimators["dates"])        # above the average stock
        recalled = np.isfinite(faded)
        before = pd.Series(dtype=float) if current_weights is None else current_weights.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if (before < -1e-12).any():
            raise ValueError(f"{self.name}: the list is long-only and a current weight is negative.")
        fixed = pd.Series(dtype=float) if fixed is None else fixed
        before = before.drop(fixed.index, errors="ignore")
        w = before.reindex(assets).fillna(0.0).to_numpy(dtype=float).copy()
        w[w < 1e-9] = 0.0
        stuck = np.array([a in fixed.index for a in assets], dtype=bool)        # cannot be traded: stays as it is
        w[stuck] = fixed.reindex([a for a, s in zip(assets, stuck) if s]).to_numpy(dtype=float)
        away = fixed[[a not in inside for a in fixed.index]]                    # the same, without a risk forecast today
        start = w.copy()
        dropped = [a for a in estimators["requested"] if a not in inside]
        lost = [a for a in before.index[before > 1e-9] if a not in inside]
        if lost:
            warn(f"{self.name}: {len(lost)} pick(s) without a risk forecast on {pd.Timestamp(as_of).date()} are sold: {[str(a) for a in lost[:8]]}.", RuntimeWarning)
        cov = estimators["cov_matrix_np"] * year
        bench, coverage = self._benchmark_weights(assets, as_of)
        if coverage < 0.5:
            warn(f"{self.name}: only {coverage:.0%} of the benchmark is among the assets; risk is measured against that part.", RuntimeWarning)
        diag = np.diag(cov)
        lam = float(self.risk_aversion)
        hurdle, gap, band = self._hurdle(alpha, known | (faded > 0.5), assets, as_of)
        extra = np.where(np.isfinite(hurdle), hurdle, 0.0)        # what a stock that is dear to trade has to promise on top
        groups = self._group_codes(assets, as_of, away)
        blank = (w > 0.0) & ~known & ~recalled                    # never seen with a score: no reason to sell
        gone, placed = np.zeros(n, dtype=bool), False
        place = self.budget / self.n_names
        places, budget = self.n_names - len(away), self.budget - float(away.sum())
        swaps: List[Dict[str, Any]] = []

        def slope(x: np.ndarray) -> np.ndarray:
            return alpha - 2.0 * lam * (cov @ (x - bench))

        def fits(add: Any, freed: Any = 0.0, out: Optional[int] = None) -> np.ndarray:
            """Stocks whose group stays within its limit when ``add`` is bought and ``freed`` of ``out`` sold."""
            ok = np.ones(n, dtype=bool)
            for code, outside, cap in groups:
                held = (np.bincount(code, weights=w, minlength=len(outside)) + outside)[code]
                if out is not None:
                    held = held - np.where(code == code[out], freed, 0.0)
                ok &= held + add <= cap + 1e-9
            return ok

        def fill() -> bool:
            """Money that is left over goes to empty places, the best stock first; not to one that was sold a moment ago."""
            added = False
            while True:
                empty = places - int((w > 0.0).sum())
                size = min((budget - float(w.sum())) / max(empty, 1), place)
                if empty <= 0 or size < 0.2 * place:
                    return added
                value = np.where((w > 0.0) | stuck | gone | ~known | ~fits(size), -np.inf, slope(w) - lam * size * diag - extra)
                i = int(np.argmax(value))
                if not np.isfinite(value[i]):
                    return added
                w[i], added = size, True

        def top_up() -> bool:
            """What is still left: to the picks below an equal share first, then to the best one with room."""
            added = False
            while budget - float(w.sum()) >= 0.2 * place:
                free, open_ = budget - float(w.sum()), (w > 0.0) & known & ~stuck & ~large
                size = np.minimum(free, place - w)
                use = open_ & (size >= 0.1 * place) & fits(size)
                if not use.any():
                    size = np.minimum(min(free, place), self.max_weight - w)
                    use = open_ & (size >= 0.2 * place - 1e-12) & fits(size)
                if not use.any():
                    break
                i = int(np.argmax(np.where(use, slope(w) - lam * size * diag, -np.inf)))
                w[i] += size[i]
                added = True
            return added

        # a pick that has grown too large
        large = (w > self.max_weight + 1e-12) & ~stuck
        w[large] = place
        # more names than places: the worst ones go
        while int((w > 0.0).sum()) > places and ((w > 0.0) & ~stuck).any():
            held = np.flatnonzero((w > 0.0) & ~stuck)
            s = slope(w)[held] + lam * diag[held] * w[held]
            w[held[int(np.argmin(s))]] = 0.0
        # more money in the list than the budget
        scaled = float(w.sum()) > budget + 0.2 * place
        if scaled:
            w = np.where(stuck, w, w * max(budget - float(w[stuck].sum()), 0.0) / max(float(w[~stuck].sum()), 1e-12))
        fill()
        # replacements, the best one first. Larger positions carry more risk, so look again after the money is placed; from then on
        # a stock that was sold stays out, or two stocks could take turns
        for turn in range(20 * self.n_names + 1):
            s = slope(w)
            free = max(budget - float(w.sum()), 0.0)
            best: Tuple[float, int, int, float, float] = (0.0, -1, -1, 0.0, 0.0)
            for j in np.flatnonzero((w > 0.0) & ~stuck & ~blank):
                x = w[j]
                size = place if x > 1.3 * place else min(max(x, place), x + free)
                gain = (s - s[j]) - lam * x * (diag + diag[j] - 2.0 * cov[j])
                over = np.where((w > 0.0) | stuck | ~known | (gone & placed) | ~fits(min(size, x), x, j), -np.inf, gain - hurdle)
                i = int(np.argmax(over))
                if over[i] > 1e-12 and x * over[i] > best[0]:
                    size = size if fits(size, x, j)[i] else min(size, x)          # a full group: no larger than what is sold
                    best = (x * float(over[i]), int(j), i, float(gain[i]), float(size))
            _, j, i, gained, size = best
            if j < 0:
                if fill() or top_up():
                    placed = True
                    continue
                break
            if turn == 20 * self.n_names:
                warn(f"{self.name}: stopped after {turn} replacements on {pd.Timestamp(as_of).date()}; others would still pass the hurdle.", RuntimeWarning)
                break
            w[j], w[i], gone[j] = 0.0, size, True
            self._record_swap(swaps, assets[j], assets[i], gained, float(hurdle[i]))

        owned = {a for a, x in zip(assets, start) if x > 0.0}
        swaps = [s for s in swaps if s["sold"] in owned]          # not a stock that came into an empty place a moment before
        active = w - bench
        moved = w - start
        self.diagnostics_ = {
            "status": "optimal", "as_of": as_of, "n_assets": n, "dropped_assets": dropped, "swaps": swaps, "band": band, "advantage": gap,
            "bought": [assets[i] for i in np.flatnonzero((start <= 0.0) & (w > 0.0))],
            "sold": [assets[i] for i in np.flatnonzero((start > 0.0) & (w <= 0.0))] + lost,
            "trimmed": [assets[i] for i in np.flatnonzero(large & (w > 0.0))], "scaled": scaled, "fixed": list(fixed.index),
            "without_score": [assets[i] for i in np.flatnonzero((w > 0.0) & ~known)],
            "n_names": int((w > 0.0).sum()) + len(away), "tracking_error": float(np.sqrt(max(active @ cov @ active, 0.0))),
            "predicted_vol": float(np.sqrt(max(w @ cov @ w, 0.0))), "expected_return": float(alpha @ w), "benchmark_coverage": coverage,
            "turnover": 0.5 * (float(np.abs(moved).sum()) + float(before.reindex(lost).sum())), "cash": budget - float(w.sum()),
        }
        return pd.Series(w, index=assets, dtype=float)

    @staticmethod
    def _record_swap(swaps: List[Dict[str, Any]], sold: Any, bought: Any, gain: float, advantage: float) -> None:
        """Add a replacement, or change an earlier one of the same call: only what is traded in the end is reported."""
        for old in swaps:
            if old["bought"] == sold:           # A for B, then B for C: A for C
                swaps.remove(old)
                return TopPicksOptimizer._record_swap(swaps, old["sold"], bought, old["gain"] + gain, advantage)
        for old in swaps:
            if old["sold"] == bought:           # A for B, then D for A: D for B
                swaps.remove(old)
                return TopPicksOptimizer._record_swap(swaps, sold, old["bought"], old["gain"] + gain, old["advantage"])
        if sold != bought:
            swaps.append({"sold": sold, "bought": bought, "gain": gain, "advantage": advantage})

    def _recall(self, alpha: np.ndarray, known: np.ndarray, assets: Sequence[Any], dates: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
        """
        Expected returns above the average stock, with the last known ones, faded, where there is none today.

        Second, how much of the last score is left (NaN: scored today, or never seen with a score). Scores are kept from one call to the next, and
        forgotten when the dates start again. The bars since a score are counted in ``dates``, those of the returns given to ``fit``; before
        the first of them the calendar has to do.
        """
        as_of, first = dates[-1], dates[0]
        if self._seen_on is not None and as_of < self._seen_on:
            self._seen = {}
        self._seen_on = as_of
        faded, value = np.full(len(assets), np.nan), alpha.copy()
        ages: Dict[pd.Timestamp, float] = {}
        for i in np.flatnonzero(~known):
            if assets[i] in self._seen:
                day, last, average = self._seen[assets[i]]
                if day not in ages:
                    earlier = max((first - day) / pd.Timedelta(days=1), 0.0) * float(self.ann_factor) / 365.25
                    ages[day] = earlier + int((dates > max(day, first)).sum())
                faded[i] = 0.5 ** (ages[day] / self.half_life)
                value[i] = average + faded[i] * (last - average)
        counted = known | (faded > 0.5)
        level = float(value[counted].mean()) if counted.any() else 0.0
        self._seen = {**self._seen, **{assets[i]: (as_of, float(alpha[i]), level) for i in np.flatnonzero(known)}}        # a new one: copies share the old
        return np.where(known | np.isfinite(faded), value - level, 0.0), faded

    def _hurdle(self, alpha: np.ndarray, known: np.ndarray, assets: Sequence[Any], as_of: Any) -> Tuple[np.ndarray, float, Optional[ReplacementBand]]:
        """The advantage a purchase of each stock needs, and the advantage and the band of the median cost."""
        n, m = len(alpha), int(known.sum())
        if self.advantage is not None:
            return np.full(n, self.advantage), self.advantage, None
        spread = float(np.std(alpha[known])) if m > 1 else 0.0
        if not spread > 0.0:            # no forecast tells two stocks apart: nothing is worth a replacement
            return np.full(n, np.inf), np.inf, None
        if self.n_names >= 0.5 * m:
            warn(f"{self.name}: n_names={self.n_names} is half or more of the {m} stocks with a score on {pd.Timestamp(as_of).date()}: no pick is replaced. Pass "
                 "advantage to set the hurdle yourself.", RuntimeWarning)
            return np.full(n, np.inf), np.inf, None

        def band(cost: float) -> ReplacementBand:
            return replacement_band(self.n_names, m, cost, spread, self.half_life, self.ann_factor, self.look_every)

        costs = self._round_trips(assets, as_of)
        middle = band(float(np.median(costs[known])))
        values = np.unique(costs)
        if len(values) <= 12:
            table = np.array([band(float(c)).advantage for c in values])
        else:                           # the advantage grows with a power of the cost between a third and a half: nearly straight between points in this scale
            points = np.linspace(np.cbrt(values[0]), np.cbrt(values[-1]), 12)
            table = np.interp(np.cbrt(values), points, [band(float(p ** 3)).advantage for p in points])
        return table[np.searchsorted(values, costs)], middle.advantage, middle

    def _round_trips(self, assets: Sequence[Any], as_of: Any) -> np.ndarray:
        if isinstance(self.round_trip_cost, float):
            return np.full(len(assets), self.round_trip_cost)
        costs = self._by_asset(self.round_trip_cost, as_of, "round_trip_cost").astype(float).reindex(assets)
        costs = costs.where(np.isfinite(costs))
        if costs.isna().all():
            raise ValueError(f"{self.name}: round_trip_cost knows none of the assets on {pd.Timestamp(as_of).date()}.")
        if (costs < 0.0).any():
            raise ValueError(f"{self.name}: round_trip_cost must be >= 0.")
        if costs.isna().any():
            missing = [str(a) for a in costs.index[costs.isna()][:8]]
            warn(f"{self.name}: {int(costs.isna().sum())} asset(s) without a round_trip_cost take the highest one: {missing}.", RuntimeWarning)
        return costs.fillna(float(costs.max())).to_numpy(dtype=float)

    def _group_codes(self, assets: Sequence[Any], as_of: Any, away: pd.Series) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """For each grouping: group number of each asset, the weight of the picks in ``away`` by group number, and the limit."""
        out: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for name, cap in self._group_limits(self.groups, self.max_group_weight, self.budget / self.n_names).items():
            what = "groups" if name is None else f"groups[{name!r}]"
            labels = self._by_asset(self.groups if name is None else self.groups[name], as_of, what).reindex([*assets, *away.index])
            if labels.isna().all():
                raise ValueError(f"{self.name}: {what} knows none of the assets on {pd.Timestamp(as_of).date()}.")
            if labels.isna().any():
                missing = [str(a) for a in labels.index[labels.isna()][:8]]
                warn(f"{self.name}: {int(labels.isna().sum())} stock(s) without a group in {what} share one of their own: {missing}.", RuntimeWarning)
            codes = pd.factorize(labels.astype(object).where(labels.notna(), "(no group)"))[0]
            n = len(assets)
            out.append((codes[:n], np.bincount(codes[n:], weights=away.to_numpy(dtype=float), minlength=int(codes.max()) + 1), cap))
        return out
