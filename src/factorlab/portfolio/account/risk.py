"""
Risk of a whole account in its own currency: shares of several markets, index funds and cash together.

Each market keeps the covariance matrix of its own risk model, in its own currency. What the account adds is how
the markets move together and what the exchange rate does. Both enter through three kinds of series only: the
index of each market and the exchange rate of each foreign currency::

    return of share i, in euro  =  beta_i x index of its market  +  own part  +  currency return

The own parts of two markets are taken as independent. Within a market nothing is lost: the model's covariance
matrix is split into ``beta beta' var(index)`` and the rest, which the index portfolio itself does not carry.

An index fund is looked through to the shares it holds, so a fund and the shares that make it up have the same
risk, and buying a share while selling the fund leaves exactly the difference between the two.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["Sleeve", "AccountRisk", "macro_covariance", "build_account_risk"]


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
    """

    key: str
    currency: str
    weight: float
    covariance: pd.DataFrame
    benchmark: pd.Series
    funds: Mapping[str, pd.Series] = field(default_factory=dict)
    fund_basis: Mapping[str, float] = field(default_factory=dict)


@dataclass
class AccountRisk:
    """
    Annual risk of everything the account can hold, against its reference portfolio.

    ``covariance`` covers shares and funds, ``benchmark_cov`` is the covariance of each with the reference
    portfolio, ``benchmark_var`` the variance of the reference portfolio. ``beta`` is the beta of each asset to
    the index of its market and ``fx`` the names of the currency factors.
    """

    covariance: pd.DataFrame
    benchmark_cov: pd.Series
    benchmark_var: float
    beta: pd.Series
    macro: pd.DataFrame
    loadings: pd.DataFrame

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

        The covariance between two sources is divided equally between them, so the numbers add up to one.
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


def build_account_risk(
    sleeves: Sequence[Sleeve],
    macro_returns: pd.DataFrame,
    account_currency: str = "EUR",
    horizon: int = 5,
    half_life: float = 252.0,
    ann_factor: float = 252.0,
) -> AccountRisk:
    """
    Join the markets' covariance matrices into one for the account, in the account's currency.

    ``macro_returns`` has one column of daily returns per sleeve, named like the sleeve and in its currency, and
    for each foreign currency a column named ``"FX:USD"`` with the return of that currency in terms of the
    account's (positive when the dollar gains against the euro).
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
    benchmark_cov = pd.Series(lmat @ m @ ref_load + g_own, index=loadings.index)
    benchmark_var = float(ref_load @ m @ ref_load + v_own)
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
    )
