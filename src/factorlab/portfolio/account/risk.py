"""
Risk of a whole account in its own currency: shares of several markets, index funds and cash together.

Each market keeps the covariance matrix of its own risk model, in its own currency. What the account adds is how
the markets move together and what the exchange rate does. There are two ways to do that.

*Linked factors*, when every market comes with the factors of its risk model (:class:`MarketFactors`): the factor
covariances of the markets and the exchange rates are joined into one matrix
(:func:`~factorlab.risk.linking.link_factor_covariances`), so that US and European semiconductor makers, or the winners
of both markets, share the risk that they have shared in the past.

*Two indices*, otherwise. Then the index of each market and the exchange rate of each foreign currency are all that
the markets have in common, and the own parts of two markets are taken as independent::

    return of share i, in euro  =  beta_i x index of its market  +  own part  +  currency return

In both cases nothing is lost within a market: a portfolio of shares of one market has the risk its model gives it.
Lists of last year's winners from both markets carried 1.4 times the active variance that the second way forecasts
and 1.2 times that of the first (125 months, 2016 to 2026).

An index fund is looked through to the shares it holds, so a fund and the shares that make it up have the same
risk, and buying a share while selling the fund leaves exactly the difference between the two.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.risk.linking import _by_day, _common_history, link_factor_covariances

__all__ = ["MarketFactors", "Sleeve", "AccountRisk", "macro_covariance", "build_account_risk"]


_LINK_MIN_DAYS = 252     # days of factor returns every market needs before the markets are linked


@dataclass
class MarketFactors:
    """
    The factors behind a market's covariance matrix, as of one date.

    ``exposures`` is shares x factors, ``covariance`` the annual factor covariance matrix, ``returns`` the daily factor
    returns up to the date, all in the currency of the market. ``weight`` counts when the covariance matrix is an average
    of several models: the weight of this one.
    """

    exposures: pd.DataFrame
    covariance: pd.DataFrame
    returns: pd.DataFrame
    weight: float = 1.0


@dataclass
class Sleeve:
    """
    One market of the account.

    Parameters
    ----------
    key : str
        Name of the market ("us", "eurozone").
    currency : str
        Currency its shares are quoted in.
    weight : float
        Share of the account the investor wants in this market (the reference the account is measured against).
    covariance : pd.DataFrame
        Annual covariance matrix of its shares, in its currency.
    benchmark : pd.Series
        Weights of the reference portfolio of this market over the same shares; scaled to sum to one.
    funds : mapping
        Index fund -> weights of the shares it holds. Shares the covariance matrix does not know are dropped and
        the rest scaled up.
    fund_basis : mapping
        Index fund -> annual volatility of its return around that of those shares, added as risk of its own. Leave
        out the fund that is the reference of the market.
    factors : MarketFactors or a list of them, optional
        The factors of the market's risk model. When every market has them, the markets are joined through all of
        their factors and not only through the two indices. When ``covariance`` is the average of several models, one per
        model: the first of one market is joined with the first of the other, and so on, and the results are averaged. A
        market with one model is joined with each model of the other.
    """

    key: str
    currency: str
    weight: float
    covariance: pd.DataFrame
    benchmark: pd.Series
    funds: Mapping[str, pd.Series] = field(default_factory=dict)
    fund_basis: Mapping[str, float] = field(default_factory=dict)
    factors: Union[MarketFactors, Sequence[MarketFactors], None] = None

    def models(self) -> List[MarketFactors]:
        """The factors of each model behind the covariance matrix."""
        if self.factors is None:
            return []
        return [self.factors] if isinstance(self.factors, MarketFactors) else list(self.factors)


@dataclass
class AccountRisk:
    """
    Annual risk of everything the account can hold, against its reference portfolio.

    ``covariance`` covers shares and funds, ``benchmark_cov`` is the covariance of each with the reference
    portfolio, ``benchmark_var`` the variance of the reference portfolio. ``beta`` is the beta of each asset to
    the index of its market and ``fx`` the names of the currency factors. ``linked`` says whether the markets were
    joined through all of their factors.
    """

    covariance: pd.DataFrame
    benchmark_cov: pd.Series
    benchmark_var: float
    beta: pd.Series
    macro: pd.DataFrame
    loadings: pd.DataFrame
    linked: bool = False

    def tracking_error(self, weights: pd.Series) -> float:
        """Annual tracking error of these account weights (cash is what is missing to one)."""
        w = weights.reindex(self.covariance.index).fillna(0.0).to_numpy(dtype=float)
        c = self.covariance.to_numpy(dtype=float)
        g = self.benchmark_cov.to_numpy(dtype=float)
        return float(np.sqrt(max(w @ c @ w - 2.0 * (w @ g) + float(self.benchmark_var), 0.0)))

    def volatility(self, weights: pd.Series) -> float:
        """Annual volatility of these account weights, in the account's currency."""
        w = weights.reindex(self.covariance.index).fillna(0.0).to_numpy(dtype=float)
        return float(np.sqrt(max(w @ self.covariance.to_numpy(dtype=float) @ w, 0.0)))

    def split(self, weights: pd.Series) -> Dict[str, float]:
        """
        Share of the account's variance from each market index, each currency and the shares' own part.

        The covariance between two sources is divided equally between them, so the numbers add up to one. With linked
        factors the own part holds what industries and styles of two markets have in common.
        """
        w = weights.reindex(self.covariance.index).fillna(0.0)
        x = self.loadings.T @ w
        m = self.macro.to_numpy(dtype=float)
        contrib = x.to_numpy(dtype=float) * (m @ x.to_numpy(dtype=float))
        total = float(w.to_numpy(dtype=float) @ self.covariance.to_numpy(dtype=float) @ w.to_numpy(dtype=float))
        if total <= 1e-16:
            return {}
        out = {str(k): float(v) / total for k, v in zip(self.macro.index, contrib)}
        out["own"] = 1.0 - float(contrib.sum()) / total
        return out


def macro_covariance(
    returns: pd.DataFrame,
    volatilities: Optional[Mapping[str, float]] = None,
    horizon: int = 5,
    half_life: float = 252.0,
    ann_factor: float = 252.0,
) -> pd.DataFrame:
    """
    Annual covariance of market indices and currencies from daily returns.

    New York closes after Europe, so on daily returns the two markets look less related than they are; sums over
    ``horizon`` days repair most of that. Correlations are weighted exponentially with ``half_life`` days.
    ``volatilities`` (annual) replace the measured ones where a better forecast exists, such as the index
    volatility of a market's risk model.
    """
    clean = returns.astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="all")
    sums = clean.fillna(0.0).rolling(int(horizon)).sum().iloc[int(horizon) - 1:]
    if len(sums) < 20:
        raise ValueError(f"macro_covariance needs at least {int(horizon) + 19} days of returns, got {len(clean)}.")
    age = np.arange(len(sums) - 1, -1, -1, dtype=float)
    w = 0.5 ** (age / float(half_life))
    w = w / w.sum()
    x = sums.to_numpy(dtype=float)
    x = x - w @ x
    cov = (x * w[:, None]).T @ x * float(ann_factor) / float(horizon)
    vol = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(vol, vol)
    if volatilities:
        for i, name in enumerate(sums.columns):
            v = volatilities.get(str(name))
            if v is not None and np.isfinite(float(v)) and float(v) > 0.0:
                vol[i] = float(v)
    out = corr * np.outer(vol, vol)
    return pd.DataFrame(0.5 * (out + out.T), index=[str(c) for c in sums.columns], columns=[str(c) for c in sums.columns])


def _unit(weights: pd.Series, names: pd.Index) -> pd.Series:
    w = pd.to_numeric(weights, errors="coerce").reindex(names).fillna(0.0).clip(lower=0.0)
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("The weights have nothing in common with the shares of the covariance matrix.")
    return w / total


def _shared_days(sleeves: Sequence[Sleeve], currencies: pd.DataFrame) -> int:
    """Days on which all markets, and the exchange rates when there are any, have a return; 0 when one has no factors."""
    if any(not s.models() for s in sleeves):
        return 0
    parts = [_by_day(currencies, "the exchange rates")] if currencies.shape[1] else []
    return min(_common_history([*parts, *(_by_day(f.returns, k) for k, f in joint.items())])[1] for joint, _ in _model_sets(sleeves))


def _model_sets(sleeves: Sequence[Sleeve]) -> List[Tuple[Dict[str, MarketFactors], float]]:
    """The models that are joined with each other, by market, and the weight of each set."""
    each = {s.key: s.models() for s in sleeves}
    count = max(len(v) for v in each.values())
    weights = None
    for key, models in each.items():
        if len(models) not in (1, count):
            raise ValueError(f"{key} has {len(models)} risk models and another market has {count}; give one or {count}.")
        if len(models) == count:
            w = np.array([float(f.weight) for f in models])
            if not (np.isfinite(w).all() and (w > 0.0).all()):
                raise ValueError(f"The weights of the risk models of {key} must be positive.")
            if weights is not None and count > 1 and not np.allclose(weights, w / w.sum()):
                raise ValueError("The markets give their risk models different weights.")
            weights = w / w.sum()
    return [({k: v[min(m, len(v) - 1)] for k, v in each.items()}, float(weights[m])) for m in range(count)]


def _linked(
    sleeves: Sequence[Sleeve], macro_returns: pd.DataFrame, bench: Mapping[str, pd.Series], account_currency: str,
    horizon: int, half_life: float, ann_factor: float, strength: float,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], np.ndarray]]:
    """
    Covariance of the indices and currencies from the linked factors, and what the shares have in common beyond it.

    The second result maps (market, market) to a matrix over their shares: the covariance of the linked factors less
    ``beta M beta'``, the part that the loadings on the indices and currencies already hold. Between two markets it is
    industries and styles; within a foreign market it is the covariance of its shares with the exchange rate that
    their beta does not explain.
    """
    fx = sorted({f"FX:{s.currency.upper()}" for s in sleeves if s.currency.upper() != account_currency.upper()})
    names = [s.key for s in sleeves] + fx
    macro = np.zeros((len(names), len(names)))
    to_index = {s.key: np.zeros((len(s.covariance), len(names))) for s in sleeves}    # shares x indices and currencies
    between = {(s.key, o.key): np.zeros((len(s.covariance), len(o.covariance))) for s in sleeves for o in sleeves if s is not o}
    for models, weight in _model_sets(sleeves):
        covariances: Dict[str, Optional[pd.DataFrame]] = {k: f.covariance for k, f in models.items()}
        returns: Dict[str, pd.DataFrame] = {k: f.returns for k, f in models.items()}
        if fx:
            covariances["FX"] = None
            returns["FX"] = macro_returns[fx]
        joint = link_factor_covariances(
            covariances, returns, horizon=horizon, half_life=half_life, strength=strength, ann_factor=ann_factor
        )
        values = weight * joint.to_numpy()
        market = joint.index.get_level_values(0)
        exposures: Dict[str, np.ndarray] = {}
        index_load = np.zeros((len(names), len(joint)))
        for k, s in enumerate(sleeves):
            shares = s.covariance.index.astype(str)
            b = models[s.key].exposures
            b = b.set_axis(b.index.astype(str)).reindex(shares)[list(models[s.key].covariance.columns)]
            if b.isna().to_numpy().any():
                raise ValueError(f"The factor exposures of {s.key} lack {list(b.index[b.isna().any(axis=1)][:5])}.")
            full = np.zeros((len(shares), len(joint)))
            full[:, np.flatnonzero(market == s.key)] = b.to_numpy(dtype=float)
            exposures[s.key] = full
            index_load[k] = bench[s.key].to_numpy(dtype=float) @ full
        for k, name in enumerate(fx):
            index_load[len(sleeves) + k, joint.index.get_loc(("FX", name))] = 1.0
        macro += index_load @ values @ index_load.T
        for s in sleeves:
            to_index[s.key] += exposures[s.key] @ values @ index_load.T
        for s_key, o_key in between:
            between[(s_key, o_key)] += exposures[s_key] @ values @ exposures[o_key].T

    own_var: Dict[str, float] = {}
    for k, s in enumerate(sleeves):
        w = bench[s.key].to_numpy(dtype=float)
        own_var[s.key] = float(w @ s.covariance.to_numpy(dtype=float) @ w)      # with the specific risk of the index
        macro[k, k] = own_var[s.key]

    def beta(s: Sleeve) -> np.ndarray:
        return s.covariance.to_numpy(dtype=float) @ bench[s.key].to_numpy(dtype=float) / own_var[s.key]

    def currency(s: Sleeve) -> Optional[int]:
        name = f"FX:{s.currency.upper()}"
        return names.index(name) if name in names and s.currency.upper() != account_currency.upper() else None

    cross: Dict[Tuple[str, str], np.ndarray] = {}
    for i, s in enumerate(sleeves):
        beta_s, fx_s = beta(s), currency(s)
        for j, o in enumerate(sleeves):
            beta_o, fx_o = beta(o), currency(o)
            part = np.zeros((len(beta_s), len(beta_o)))
            if i != j:
                part += between[(s.key, o.key)] - np.outer(beta_s, beta_o) * macro[i, j]
            # the currency of one share against the local return of the other
            if fx_o is not None:
                part += (to_index[s.key][:, fx_o] - beta_s * macro[i, fx_o])[:, None]
            if fx_s is not None:
                part += (to_index[o.key][:, fx_s] - beta_o * macro[j, fx_s])[None, :]
            if i != j or fx_s is not None:
                cross[(s.key, o.key)] = part
    return pd.DataFrame(0.5 * (macro + macro.T), index=names, columns=names), cross


def build_account_risk(
    sleeves: Sequence[Sleeve],
    macro_returns: pd.DataFrame,
    account_currency: str = "EUR",
    horizon: int = 5,
    half_life: float = 252.0,
    ann_factor: float = 252.0,
    link: bool = True,
    link_strength: float = 1.0,
) -> AccountRisk:
    """
    Join the markets' covariance matrices into one for the account, in the account's currency.

    ``macro_returns`` has one column of daily returns per sleeve, named like the sleeve and in its currency, and
    for each foreign currency a column named ``"FX:USD"`` with the return of that currency in terms of the
    account's (positive when the dollar gains against the euro).

    With ``link`` the markets are joined through their factors when there is more than one market and every sleeve
    has them (``Sleeve.factors``), with a year of days on which all markets and exchange rates have a return.
    ``link_strength``, from 0 to 1, multiplies all that two markets share and what they share with the exchange rates,
    so 0 takes away the correlation of the indices too. ``link=False`` joins the markets through the indices alone.
    """
    if not sleeves:
        raise ValueError("The account needs at least one market.")
    total = float(sum(float(s.weight) for s in sleeves))
    if total <= 0.0:
        raise ValueError("The weights of the markets must add up to more than zero.")
    macro_names: List[str] = [s.key for s in sleeves]
    for s in sleeves:
        fx = f"FX:{s.currency.upper()}"
        if s.currency.upper() != account_currency.upper() and fx not in macro_names:
            macro_names.append(fx)
    missing = [m for m in macro_names if m not in macro_returns.columns]
    if missing:
        raise KeyError(f"macro_returns lacks the column(s) {missing}.")

    betas: Dict[str, pd.Series] = {}
    residuals: Dict[str, pd.DataFrame] = {}
    bench: Dict[str, pd.Series] = {}
    index_vol: Dict[str, float] = {}
    for s in sleeves:
        names = pd.Index(s.covariance.index.astype(str))
        c = s.covariance.to_numpy(dtype=float)
        c = 0.5 * (c + c.T)
        b = _unit(s.benchmark, names)
        cb = c @ b.to_numpy(dtype=float)
        var = float(b.to_numpy(dtype=float) @ cb)
        if not np.isfinite(var) or var <= 0.0:
            raise ValueError(f"The reference portfolio of {s.key} has no variance.")
        beta = cb / var
        betas[s.key] = pd.Series(beta, index=names)
        residuals[s.key] = pd.DataFrame(c - np.outer(beta, beta) * var, index=names, columns=names)
        bench[s.key] = b
        index_vol[s.key] = float(np.sqrt(var))

    joined = link and len(sleeves) > 1 and _shared_days(sleeves, macro_returns[macro_names[len(sleeves):]]) >= _LINK_MIN_DAYS
    cross: Dict[Tuple[str, str], np.ndarray] = {}
    if joined:
        macro, cross = _linked(sleeves, macro_returns, bench, account_currency, horizon, half_life, ann_factor, link_strength)
    else:
        macro = macro_covariance(
            macro_returns[macro_names], volatilities=index_vol, horizon=horizon, half_life=half_life, ann_factor=ann_factor
        )

    # One block per market: the shares, then its funds expressed in the shares they hold
    blocks: List[Tuple[Sleeve, pd.DataFrame, pd.DataFrame]] = []
    seen: set = set()
    for s in sleeves:
        names = betas[s.key].index
        look = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        fund_rows = {str(k): _unit(v, names) for k, v in s.funds.items()}
        if fund_rows:
            look = pd.concat([look, pd.DataFrame(fund_rows).T.reindex(columns=names)])
        clash = seen.intersection(look.index)
        if clash or look.index.has_duplicates:
            raise ValueError(f"Assets listed twice: {sorted(clash) or list(look.index[look.index.duplicated()])}.")
        seen.update(look.index)
        load = pd.DataFrame(0.0, index=look.index, columns=macro_names)
        load[s.key] = look.to_numpy(dtype=float) @ betas[s.key].to_numpy(dtype=float)
        if s.currency.upper() != account_currency.upper():
            load[f"FX:{s.currency.upper()}"] = 1.0
        blocks.append((s, look, load))

    loadings = pd.concat([b[2] for b in blocks])
    m = macro.loc[macro_names, macro_names].to_numpy(dtype=float)
    lmat = loadings.to_numpy(dtype=float)
    cov = lmat @ m @ lmat.T
    ref_load = np.zeros(len(macro_names))
    g_own = np.zeros(len(loadings))
    v_own = 0.0
    pos = 0
    for s, look, _load in blocks:
        n = len(look)
        lk = look.to_numpy(dtype=float)
        r = residuals[s.key].to_numpy(dtype=float)
        cov[pos: pos + n, pos: pos + n] += lk @ r @ lk.T
        for fund, vol in s.fund_basis.items():
            if str(fund) in look.index and np.isfinite(float(vol)):
                at = pos + int(look.index.get_loc(str(fund)))
                cov[at, at] += float(vol) ** 2
        w_s = float(s.weight) / total
        b = bench[s.key].to_numpy(dtype=float)
        rb = r @ b  # zero up to rounding: the index has no own part
        g_own[pos: pos + n] = w_s * (lk @ rb)
        v_own += w_s ** 2 * float(b @ rb)
        ref_load[macro_names.index(s.key)] += w_s
        if s.currency.upper() != account_currency.upper():
            ref_load[macro_names.index(f"FX:{s.currency.upper()}")] += w_s
        pos += n
    extra = np.zeros(len(loadings))
    v_extra = 0.0
    if joined:
        # What two markets, or a share and a currency, have in common beyond betas and indices
        starts = np.cumsum([0] + [len(b[1]) for b in blocks])
        for i, (s, look, _load) in enumerate(blocks):
            lk = look.to_numpy(dtype=float)
            here = slice(int(starts[i]), int(starts[i + 1]))
            for j, (o, other, _load_o) in enumerate(blocks):
                part = cross.get((s.key, o.key))
                if part is None:
                    continue
                there = slice(int(starts[j]), int(starts[j + 1]))
                own_i = lk @ part
                cov[here, there] += own_i @ other.to_numpy(dtype=float).T
                b_o = bench[o.key].to_numpy(dtype=float) * float(o.weight) / total
                extra[here] += own_i @ b_o
                v_extra += float((bench[s.key].to_numpy(dtype=float) * float(s.weight) / total) @ part @ b_o)
    benchmark_cov = pd.Series(lmat @ m @ ref_load + g_own + extra, index=loadings.index)
    benchmark_var = float(ref_load @ m @ ref_load + v_own + v_extra)
    beta_all = pd.concat(
        [pd.Series(b[2][b[0].key].to_numpy(dtype=float), index=b[2].index) for b in blocks]
    )
    return AccountRisk(
        covariance=pd.DataFrame(0.5 * (cov + cov.T), index=loadings.index, columns=loadings.index),
        benchmark_cov=benchmark_cov,
        benchmark_var=benchmark_var,
        beta=beta_all,
        macro=macro.loc[macro_names, macro_names],
        loadings=loadings,
        linked=joined,
    )
