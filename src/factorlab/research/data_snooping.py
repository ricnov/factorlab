"""
Data-snooping controls that use the whole set of trials in FactorLab:
    src/factorlab/research/data_snooping.py

`factorlab.research.overfitting` answers "is the best trial significant after the search?" with
error-rate controls (Deflated Sharpe Ratio, Romano-Wolf, Benjamini-Yekutieli). This module adds four
tools that answer different questions about the same matrix of trials:

  - `rademacher_complexity`, `rademacher_antiserum`: how well the set of trials can fit pure noise, and
    a lower bound on the true performance of every trial that holds for all of them at once in finite
    samples (Paleologo 2025). Correlated trials are penalised less than independent ones without any
    estimate of an "effective number of trials".
  - `simultaneous_bounds`: the same kind of lower bound with the size the errors have, from the bootstrap
    distribution of the largest error (Chernozhukov, Chetverikov & Kato 2013). Not a finite-sample guarantee,
    but narrow enough to be used on Sharpe ratios.
  - `empirical_bayes_shrinkage`, `empirical_bayes_sharpe`: instead of pass or fail, the expected true
    performance of every trial after removing selection luck, from a prior fitted to the t-statistics
    of everything that was tried (Chen & Zimmermann 2020; Jensen, Kelly & Pedersen 2023; Chen & Dim 2023).
  - `storey_qvalues`, `easy_fdr_bound`: estimates of the false discovery rate (Storey 2002; Chen 2022),
    as opposed to procedures that control it under worst-case dependence.

References
----------
- Paleologo, G. A. (2025). The Elements of Quantitative Investing. Wiley. Section 8.3 (Rademacher
  Anti-Serum).
- Bartlett, P. L., & Mendelson, S. (2002). Rademacher and Gaussian Complexities: Risk Bounds and
  Structural Results. Journal of Machine Learning Research 3.
- Mohri, M., Rostamizadeh, A., & Talwalkar, A. (2018). Foundations of Machine Learning, 2nd ed.
  MIT Press. Theorem 3.3 (the bound used for bounded performance measures).
- Massart, P. (2000). Some Applications of Concentration Inequalities to Statistics. Annales de la
  Faculte des Sciences de Toulouse 9(2). (Finite-class lemma.)
- Chernozhukov, V., Chetverikov, D., & Kato, K. (2013). Gaussian Approximations and Multiplier Bootstrap for
  Maxima of Sums of High-Dimensional Random Vectors. Annals of Statistics 41(6).
- Chernozhukov, V., Chetverikov, D., & Kato, K. (2019). Inference on Causal and Structural Parameters Using Many
  Moment Inequalities. Review of Economic Studies 86(5). (Block multipliers for dependent data.)
- Zhang, X., & Cheng, G. (2018). Gaussian Approximation for High Dimensional Vector under Physical Dependence.
  Bernoulli 24(4A).
- Politis, D. N., & White, H. (2004). Automatic Block-Length Selection for the Dependent Bootstrap. Econometric
  Reviews 23(1), with the correction of Patton, Politis & White (2009), Econometric Reviews 28(4).
- Chen, A. Y., & Zimmermann, T. (2020). Publication Bias and the Cross-Section of Stock Returns.
  Review of Asset Pricing Studies 10(2).
- Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). Is There a Replication Crisis in Finance?
  Journal of Finance 78(5).
- Chen, A. Y., & Dim, C. (2023). High-Throughput Asset Pricing. arXiv:2311.10685.
- Chen, A. Y. (2022). Most Claimed Statistical Findings in Cross-Sectional Return Predictability Are
  Likely True. arXiv:2206.15365. (The "easy bound" on the false discovery rate.)
- Efron, B. (2011). Tweedie's Formula and Selection Bias. Journal of the American Statistical
  Association 106(496).
- Storey, J. D. (2002). A Direct Approach to False Discovery Rates. Journal of the Royal Statistical
  Society B 64(3).
- Storey, J. D., & Tibshirani, R. (2003). Statistical Significance for Genomewide Studies. PNAS 100(16).

The sub-Gaussian (Sharpe ratio) constants of the Rademacher bound were cross-checked against the
MIT-licensed `ml4t-diagnostic` package; no code was copied.
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

__all__ = [
    "rademacher_complexity",
    "rademacher_antiserum",
    "simultaneous_bounds",
    "empirical_bayes_shrinkage",
    "empirical_bayes_sharpe",
    "storey_qvalues",
    "easy_fdr_bound",
]


# ---------------------------------------------------------------------------------------------------
# Rademacher Anti-Serum
# ---------------------------------------------------------------------------------------------------
def rademacher_complexity(
    performance: Union[pd.DataFrame, np.ndarray],
    n_sims: int = 2000,
    random_state: int = 0,
) -> float:
    """
    Empirical Rademacher complexity of a set of trials,

        R_hat = E_s[ max_n (1 / T) * sum_t s_t * x[t, n] ],   s_t = +/-1 with equal probability,

    estimated with `n_sims` random sign vectors. `performance` is a T x N matrix with one row per period
    and one column per trial (standardized returns, or per-period information coefficients), without
    missing values.

    It measures how well the best trial can line up with pure noise: it is 0 for a single trial or for
    identical trials and at most max_n ||x_n|| * sqrt(2 log N) / T (Massart) for unrelated ones.
    """
    x = np.asarray(performance, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("performance must be a T x N matrix with T >= 2 and N >= 1.")
    if not np.isfinite(x).all():
        raise ValueError("performance contains missing or infinite values.")
    if int(n_sims) < 10:
        raise ValueError("n_sims must be >= 10.")
    t_obs, n_trials = x.shape
    rng = np.random.default_rng(int(random_state))
    total, done = 0.0, 0
    # antithetic pairs (s and -s) halve the Monte Carlo noise at no cost
    chunk = max(1, min(256, int(4e7 // max(t_obs * n_trials, 1)) or 1))
    half = (int(n_sims) + 1) // 2
    while done < half:
        m = min(chunk, half - done)
        signs = rng.integers(0, 2, size=(m, t_obs)).astype(float) * 2.0 - 1.0
        proj = signs @ x / t_obs
        total += float(proj.max(axis=1).sum() + (-proj).max(axis=1).sum())
        done += m
    return float(total / (2.0 * half))


def _in_time_order(performance: pd.DataFrame) -> pd.DataFrame:
    """Rows sorted by date where the index holds dates: blocks of neighbouring rows must be neighbouring days."""
    index = performance.index
    if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)):
        if not index.is_unique:
            raise ValueError("performance has more than one row for the same date.")
        if not index.is_monotonic_increasing:
            return performance.sort_index()
    return performance


def rademacher_antiserum(
    performance: pd.DataFrame,
    kind: str = "sharpe",
    delta: float = 0.05,
    bound: Optional[float] = None,
    n_sims: int = 2000,
    random_state: int = 0,
    ann_factor: Optional[float] = None,
    block: int = 1,
) -> pd.DataFrame:
    """
    Rademacher Anti-Serum (Paleologo 2025): lower bounds on the true performance of every trial that
    hold simultaneously with probability at least 1 - delta.

        true_n >= estimate_n - 2 * R_hat - estimation_error

    The data-snooping term 2 * R_hat is the price of having looked at all the trials; the estimation
    error is what a single trial would pay anyway.

    Parameters
    ----------
    performance : wide DataFrame, one row per period, one column per trial. Rows with any missing value
        are dropped (the bound needs every trial on the same periods).
    kind : {"sharpe", "bounded"}
        "sharpe": `performance` holds returns. Each column is divided by its standard deviation, so its
            mean is the per-period Sharpe ratio; estimation error
            3 * sqrt(2 log(2 / delta) / T) + sqrt(2 log(2 N / delta) / T) (sub-Gaussian case).
        "bounded": `performance` holds a per-period measure bounded by `bound` in absolute value, such
            as daily information coefficients; estimation error 3 * bound * sqrt(2 log(2 / delta) / T).
    bound : bound on |performance| for kind="bounded". Default: the largest absolute value in the data
        (recorded in `.attrs["bound_from_data"]`; a bound known in advance is the rigorous choice).
    ann_factor : if given with kind="sharpe", all columns are multiplied by sqrt(ann_factor).
    block : average the periods in blocks of this many before anything else (Paleologo 2025, section 8.3.1). The
        random signs assume periods that do not depend on each other. Information coefficients of overlapping
        holding periods do, and then the complexity comes out far too small: with 21-day returns measured every
        day, ``haircut_only`` is positive for some signal without any skill in nearly every sample. Use at least
        twice the holding period. A warning says when neighbouring periods are correlated and ``block`` is 1. The first
        periods are left out where they do not fill a block (``.attrs["n_left_out"]``).

    Returns
    -------
    DataFrame indexed by trial with columns `estimate`, `data_snooping` (2 R_hat), `estimation_error`,
    `lower_bound`, `haircut_only` (estimate minus the data-snooping term) and `significant`
    (lower_bound > 0). `.attrs` holds `complexity`, `massart_bound`, `n_obs`, `n_trials`, `delta`.

    Notes
    -----
    The guarantee assumes independent periods and is deliberately conservative: with daily returns the
    estimation error alone is about 0.39 * sqrt(1000 / T) per period for 200 trials, so few real
    strategies pass on Sharpe ratios. `haircut_only` (the estimate minus twice what the best trial can
    extract from noise) leaves the estimation error out, but it is not a lenient reading: for unrelated trials
    it asks for more than a plain Bonferroni bound. :func:`simultaneous_bounds` is the version to decide with.

    Two constants are printed in the book for bounded measures: 2 sqrt(log(2 / delta) / T) in its Procedure 8.1
    and 3 sqrt(2 log(2 / delta) / T) in its Theorem 8.3. The second is the one that is proved, and the one used here.
    """
    if kind not in {"sharpe", "bounded"}:
        raise ValueError("kind must be 'sharpe' or 'bounded'.")
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}.")
    if not isinstance(performance, pd.DataFrame) or performance.shape[1] < 1:
        raise ValueError("performance must be a wide DataFrame with one column per trial.")
    mat = _in_time_order(performance).astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    t_obs, n_trials = mat.shape
    if t_obs < 20:
        raise ValueError(f"Need at least 20 periods without missing values, got {t_obs}.")
    if t_obs < len(performance):
        warnings.warn(
            f"rademacher_antiserum dropped {len(performance) - t_obs} of {len(performance)} periods with missing values.",
            stacklevel=2,
        )
    block = int(block)
    if block < 1 or t_obs // block < 20:
        raise ValueError(f"block must be >= 1 and leave at least 20 blocks, got {block} for {t_obs} periods.")
    x = mat.to_numpy()
    if block == 1:
        c = x - x.mean(axis=0)
        lag1 = float(np.median((c[1:] * c[:-1]).sum(axis=0) / np.maximum((c ** 2).sum(axis=0), 1e-300)))
        if lag1 > 0.2:
            warnings.warn(
                f"The periods of these trials are not independent (median autocorrelation {lag1:.2f}): the complexity comes out "
                "too small. Pass block= at least twice the holding period.", stacklevel=2,
            )
    bound_from_data = False
    spread = 1.0
    if kind == "sharpe":
        sd = x.std(axis=0, ddof=1)
        if np.any(sd <= 1e-12):
            raise ValueError("Every trial needs a positive return variance.")
        x = x / sd
    left_out = t_obs % block
    if block > 1:
        t_obs //= block
        x = x[left_out:].reshape(t_obs, block, n_trials).mean(axis=1)
        spread = float(x.std(axis=0, ddof=1).max())                      # the average of a block varies less than a period
    if kind == "sharpe":
        scale = float(np.sqrt(ann_factor)) if ann_factor is not None else 1.0
        error = 3.0 * np.sqrt(2.0 * np.log(2.0 / delta) / t_obs) + np.sqrt(2.0 * np.log(2.0 * n_trials / delta) / t_obs)
        error *= spread
    else:
        max_abs = float(np.abs(x).max())
        if bound is None:
            bound, bound_from_data = max_abs, True
        elif float(bound) < max_abs:
            raise ValueError(f"bound={bound} is below the largest absolute value in the data ({max_abs:.6g}).")
        scale = 1.0
        error = 3.0 * float(bound) * np.sqrt(2.0 * np.log(2.0 / delta) / t_obs)

    complexity = rademacher_complexity(x, n_sims=n_sims, random_state=random_state)
    estimate = x.mean(axis=0)
    snooping = 2.0 * complexity
    out = pd.DataFrame(
        {
            "estimate": estimate * scale,
            "data_snooping": snooping * scale,
            "estimation_error": float(error) * scale,
            "lower_bound": (estimate - snooping - float(error)) * scale,
            "haircut_only": (estimate - snooping) * scale,
        },
        index=mat.columns,
    )
    out["significant"] = out["lower_bound"] > 0.0
    massart = float(np.sqrt((x ** 2).sum(axis=0).max()) * np.sqrt(2.0 * np.log(n_trials)) / t_obs) if n_trials > 1 else 0.0
    out.attrs.update(
        kind=kind,
        block=block,
        n_left_out=int(left_out),
        complexity=complexity * scale,
        massart_bound=massart * scale,
        n_obs=int(t_obs),
        n_trials=int(n_trials),
        delta=float(delta),
        bound=float(bound) if kind == "bounded" else None,
        bound_from_data=bound_from_data,
    )
    return out


# ---------------------------------------------------------------------------------------------------
# Simultaneous bounds from the distribution of the largest error
# ---------------------------------------------------------------------------------------------------
_MIN_BLOCKS = 40       # fewer blocks than this cannot carry the distribution of the largest error
_MIN_OWN_BLOCKS = 20   # and fewer than this cannot carry the standard error of one trial


def simultaneous_bounds(
    performance: pd.DataFrame,
    kind: str = "sharpe",
    delta: float = 0.05,
    block: Optional[int] = None,
    n_boot: int = 2000,
    random_state: int = 0,
    ann_factor: Optional[float] = None,
    min_periods: int = 250,
) -> pd.DataFrame:
    """
    Lower bounds on the true performance of every trial that hold for all trials at once, as the
    Rademacher Anti-Serum gives them, with the size the errors have instead of a worst-case constant.

        true_n >= estimate_n - q * std_error_n   for all n together, with probability 1 - delta

    ``q`` is the ``1 - delta`` quantile of the largest standardized error over the trials. It comes from
    the multiplier bootstrap for the maximum of many means (Chernozhukov, Chetverikov & Kato 2013, 2019;
    blocks of days as in Zhang & Cheng 2018): each block of days gets a random sign, the same for every
    trial, and the largest standardized sum of the signed, centred observations is one draw. Trials that
    move together share their errors, so ``q`` falls from about ``sqrt(2 log N)`` for unrelated trials
    towards 1.64 for copies of one trial, without an estimate of an "effective number of trials".

    Against :func:`rademacher_antiserum` three things change. (1) The Rademacher bound pays the search
    twice (``2 R_hat``) and adds a concentration term three times the error of a single trial; both hold for
    every sample size and any distribution within the assumptions, and both are far from what happens. The
    bounds here are asymptotic: they are right when there are enough blocks, not for every sample. (2) Every
    trial has its own standard error, so a volatile measure is not charged to a stable one. (3) Serial
    correlation is allowed (``block``), and so are trials that start on different days.

    Parameters
    ----------
    performance : wide DataFrame, one row per period, one column per trial. Missing values are allowed; a trial
        with fewer than ``min_periods`` values gets no bound, and neither does one with values in fewer than 20
        blocks (a warning names it): its standard error would be a guess, and it would pass for skill.
    kind : {"sharpe", "mean"}
        "sharpe": `performance` holds returns and the bound is on the Sharpe ratio per period. Its error counts
        that of the volatility and with it skewness and fat tails (the influence function
        ``z - SR (z^2 - 1) / 2``). "mean": the bound is on the mean (information coefficients, returns).
    block : length of the blocks in periods. Default: the block of Politis & White (2004) for the mean, the
        90th percentile over the trials, at least 1 and at most ``T / 40``. Overlapping holding periods need a
        block of at least their length. A warning says when the sample is too short for the block it needs.
    ann_factor : if given with kind="sharpe", all columns are multiplied by sqrt(ann_factor).

    Returns
    -------
    DataFrame indexed by trial with columns `estimate`, `std_error`, `lower_bound`, `lower_bound_alone` (what the
    trial would have if it were the only one), `p_value` (of "true performance is not above 0", corrected for all
    trials) and `significant` (`lower_bound` > 0). `.attrs` holds `critical_value` (q), `block`, `n_blocks`, `n_obs`,
    `n_trials` and `delta`; for trials of different length `critical_value` is that of the longest one.

    Notes
    -----
    The guarantee is about the trials in the table that get a bound. Trials that were run and not listed are not paid for. For a yes
    or no per trial at the same error rate, a step-down test (:func:`factorlab.research.sota.romano_wolf_stepdown`)
    finds a little more; it does not say how large the performance is.
    """
    if kind not in {"sharpe", "mean"}:
        raise ValueError("kind must be 'sharpe' or 'mean'.")
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must lie in (0, 1), got {delta}.")
    if not isinstance(performance, pd.DataFrame) or performance.shape[1] < 1:
        raise ValueError("performance must be a wide DataFrame with one column per trial.")
    if int(n_boot) < 200:
        raise ValueError("n_boot must be >= 200.")
    if ann_factor is not None and kind != "sharpe":
        raise ValueError("ann_factor applies to kind='sharpe' only.")
    x = _in_time_order(performance).astype(float).replace([np.inf, -np.inf], np.nan).dropna(how="all").to_numpy()
    present = np.isfinite(x)
    count = present.sum(axis=0)
    t_obs = x.shape[0]
    if t_obs < _MIN_BLOCKS:
        raise ValueError(f"Need at least {_MIN_BLOCKS} periods, got {t_obs}.")
    z0 = np.where(present, x, 0.0)
    safe = np.maximum(count, 1)
    mean = z0.sum(axis=0) / safe
    centred = np.where(present, x - mean, 0.0)
    sd = np.sqrt((centred ** 2).sum(axis=0) / np.maximum(count - 1, 1))
    level = np.max(np.abs(z0), axis=0, initial=0.0)
    ok = (count >= max(int(min_periods), 2)) & (sd > 1e-12 * np.maximum(level, 1e-300))
    if not ok.any():
        raise ValueError(f"No trial has {min_periods} periods and a positive variance.")
    def influence(ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        psi, estimate = centred[:, ok], mean[ok]
        if kind == "sharpe":
            z = psi / sd[ok]
            estimate = estimate / sd[ok]
            psi = np.where(present[:, ok], z - 0.5 * estimate * (z ** 2 - 1.0), 0.0)
        return psi, estimate

    psi, estimate = influence(ok)
    wanted: Optional[int] = None
    if block is None:
        step = max(1, psi.shape[1] // 50)
        lengths = [_politis_white_block(psi[present[:, ok][:, j], j]) for j in range(0, psi.shape[1], step)]
        wanted = max(int(np.ceil(np.quantile(lengths, 0.9))), 1)
        block = min(wanted, max(t_obs // _MIN_BLOCKS, 1))
        if block < wanted:
            warnings.warn(
                f"The serial correlation asks for blocks of {wanted} periods and {t_obs} periods allow {block}: the bounds are too narrow.",
                stacklevel=2,
            )
    block = int(block)
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}.")
    n_blocks = int(np.ceil(t_obs / block))
    if n_blocks < _MIN_BLOCKS:
        warnings.warn(
            f"Only {n_blocks} blocks of {block} periods: the bounds need about {_MIN_BLOCKS} to be reliable.", stacklevel=2
        )
    # a trial that started late has fewer blocks than the table, and its standard error is worth no more than they are
    own_blocks = (np.add.reduceat(present.astype(int), np.arange(0, t_obs, block), axis=0) > 0).sum(axis=0)
    short = ok & (own_blocks < min(_MIN_OWN_BLOCKS, n_blocks))
    if short.any():
        names = [str(c) for c in performance.columns[short][:5]]
        warnings.warn(
            f"{int(short.sum())} trial(s) have values in fewer than {_MIN_OWN_BLOCKS} blocks of {block} periods and get no bound, "
            f"for example {names}.", stacklevel=2,
        )
        ok = ok & ~short
        if not ok.any():
            raise ValueError(f"No trial has values in {_MIN_OWN_BLOCKS} blocks of {block} periods.")
        psi, estimate = influence(ok)
    n_ok, own = count[ok], own_blocks[ok].astype(float)
    starts = np.arange(0, t_obs, block)
    sums = np.add.reduceat(psi, starts, axis=0)                                       # blocks x trials
    var = (sums ** 2).sum(axis=0)
    if block > 1:
        # A block leaves out the covariances that cross its edge. Their share falls with 1 / block, so the difference between
        # blocks of this length and of half of it estimates what is missing; it is added where it is positive.
        var_half = (np.add.reduceat(psi, np.arange(0, t_obs, block // 2), axis=0) ** 2).sum(axis=0)
        var = var + np.maximum(var - var_half, 0.0) * (block // 2) / (block - block // 2)
    se = np.sqrt(var * own / np.maximum(own - 1.0, 1.0)) / n_ok
    scaled = sums / np.sqrt((sums ** 2).sum(axis=0))
    rng = np.random.default_rng(int(random_state))
    half = (int(n_boot) + 1) // 2
    draws: List[np.ndarray] = []
    chunk = max(1, min(256, int(2e7 // max(scaled.size, 1)) or 1))
    done = 0
    while done < half:
        m = min(chunk, half - done)
        signs = rng.integers(0, 2, size=(m, n_blocks)).astype(float) * 2.0 - 1.0
        proj = signs @ scaled
        draws += [proj.max(axis=1), (-proj).max(axis=1)]                              # a draw and its mirror image
        done += m
    # The draws treat the standard errors as known. They are estimates, and the largest error over many trials is often one
    # whose standard error came out too small, so the normal tail is replaced by that of Student's t. A variance from K
    # blocks has the noise of K - 1 degrees of freedom; 2 V(l) - V(l / 2) has 5 / 2 times that variance, so 0.4 K. Each
    # trial has the K of its own history: the level of the tail is common, the critical value is not.
    dof = np.maximum(own - 1.0, 1.0) if block == 1 else np.maximum(0.4 * own, 1.0)
    largest = np.sort(np.concatenate(draws))
    tail = float(norm.sf(np.quantile(largest, 1.0 - float(delta))))
    q = student_t.isf(tail, dof)
    scale = float(np.sqrt(ann_factor)) if ann_factor is not None else 1.0
    stat = norm.isf(np.clip(student_t.sf(estimate / se, dof), 1e-300, 1.0 - 1e-16))      # on the scale of the draws
    p = (1.0 + len(largest) - np.searchsorted(largest, stat, side="left")) / (1.0 + len(largest))
    out = pd.DataFrame(
        np.nan, index=performance.columns, columns=["estimate", "std_error", "lower_bound", "lower_bound_alone", "p_value"]
    )
    out.loc[ok] = np.column_stack(
        [estimate * scale, se * scale, (estimate - q * se) * scale, (estimate - student_t.isf(delta, dof) * se) * scale, p]
    )
    out["significant"] = out["lower_bound"] > 0.0
    out.attrs.update(
        kind=kind, critical_value=float(q[np.argmax(own)]), block=block, block_wanted=wanted, n_blocks=n_blocks, n_obs=int(t_obs), n_trials=int(ok.sum()), delta=float(delta)
    )
    return out


def _politis_white_block(x: np.ndarray) -> float:
    """Block length for the variance of a mean (Politis & White 2004, corrected 2009, circular blocks)."""
    n = len(x)
    e = x - x.mean()
    var = float(e @ e) / n
    if n < 20 or not var > 0.0:
        return 1.0
    k_n = max(5, int(np.ceil(np.log10(n))))
    m_max = int(np.ceil(np.sqrt(n))) + k_n
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(e, size)
    acov = np.fft.irfft(f * np.conj(f), size)[: m_max + 1] / n
    rho = acov / var
    band = 2.0 * np.sqrt(np.log10(n) / n)
    small = np.abs(rho[1:]) < band
    m_hat = next((m for m in range(0, m_max - k_n + 1) if small[m: m + k_n].all()), None)
    if m_hat is None:
        hits = np.flatnonzero(~small)
        m_hat = int(hits[-1]) + 1 if len(hits) else 0
    if m_hat == 0:
        return 1.0
    m = min(2 * m_hat, m_max)
    k = np.arange(1, m + 1)
    lam = np.minimum(1.0, 2.0 * (1.0 - k / m))
    g = 2.0 * float(np.sum(lam * k * acov[1: m + 1]))
    d = (4.0 / 3.0) * (acov[0] + 2.0 * float(np.sum(lam * acov[1: m + 1]))) ** 2
    if d <= 0.0:
        return 1.0
    return float(np.clip((2.0 * g ** 2 / d) ** (1.0 / 3.0) * n ** (1.0 / 3.0), 1.0, np.ceil(min(3.0 * np.sqrt(n), n / 3.0))))


# ---------------------------------------------------------------------------------------------------
# Empirical-Bayes shrinkage of t-statistics
# ---------------------------------------------------------------------------------------------------
def _fit_normal_mixture(t: np.ndarray, max_iter: int = 500, tol: float = 1e-9) -> Dict[str, Any]:
    """
    Maximum likelihood fit of t ~ w * N(m1, v1) + (1 - w) * N(m2, v2) with v1, v2 >= 1 by EM.

    The variance floor is the model: each t-statistic is its true value plus unit-variance noise, so no
    group of t-statistics can be less dispersed than the noise. Several deterministic starts are tried
    and the best likelihood kept.
    """
    n = t.size
    best: Optional[Dict[str, Any]] = None
    order = np.sort(t)
    starts = []
    for share in (0.5, 0.8, 0.9, 0.2):
        cut = order[min(n - 2, max(1, int(share * n)))]
        lo, hi = t[t <= cut], t[t > cut]
        if lo.size >= 2 and hi.size >= 2:
            starts.append((lo.size / n, lo.mean(), max(lo.var(), 1.0), hi.mean(), max(hi.var(), 1.0)))
    # a spike of nulls at zero plus a wide component
    starts.append((0.7, 0.0, 1.0, float(t.mean()), max(float(t.var()) * 2.0, 1.5)))
    for w, m1, v1, m2, v2 in starts:
        ll_old = -np.inf
        for _ in range(int(max_iter)):
            d1 = w * norm.pdf(t, m1, np.sqrt(v1))
            d2 = (1.0 - w) * norm.pdf(t, m2, np.sqrt(v2))
            tot = np.maximum(d1 + d2, 1e-300)
            ll = float(np.log(tot).sum())
            r1 = d1 / tot
            n1 = float(r1.sum())
            n2 = n - n1
            if n1 < 1e-8 or n2 < 1e-8:
                break
            w = float(np.clip(n1 / n, 1e-6, 1.0 - 1e-6))
            m1 = float((r1 * t).sum() / n1)
            m2 = float(((1.0 - r1) * t).sum() / n2)
            v1 = max(float((r1 * (t - m1) ** 2).sum() / n1), 1.0)
            v2 = max(float(((1.0 - r1) * (t - m2) ** 2).sum() / n2), 1.0)
            if ll - ll_old < tol * (1.0 + abs(ll)):
                break
            ll_old = ll
        d1 = w * norm.pdf(t, m1, np.sqrt(v1))
        d2 = (1.0 - w) * norm.pdf(t, m2, np.sqrt(v2))
        ll = float(np.log(np.maximum(d1 + d2, 1e-300)).sum())
        if best is None or ll > best["loglik"]:
            best = {"weight": w, "mean_1": m1, "var_1": v1, "mean_2": m2, "var_2": v2, "loglik": ll}
    assert best is not None
    return best


def empirical_bayes_shrinkage(
    t_stats: Union[pd.Series, np.ndarray],
    prior: str = "normal",
    prior_mean: str = "zero",
) -> pd.DataFrame:
    """
    Expected true t-statistic of every trial given the t-statistics of all trials.

    Model: t_i = mu_i + noise, noise ~ N(0, 1), with mu_i drawn from a prior that is estimated from the
    cross-section of t-statistics. The best observed t-statistics are partly luck; the posterior mean
    removes the expected luck.

    Parameters
    ----------
    t_stats : one t-statistic per trial (of the mean return, ideally robust to serial correlation).
    prior : {"normal", "mixture"}
        "normal": mu ~ N(m, s^2). The posterior mean is m + (1 - 1 / Var[t]) * (t - m): one number, the
            shrinkage factor, estimated from the dispersion of the t-statistics. Robust with few trials.
        "mixture": mu ~ w * N(m1, s1^2) + (1 - w) * N(m2, s2^2), fitted by maximum likelihood (Chen &
            Dim 2023). It can keep a small group of strong trials almost unshrunk while shrinking the
            rest hard. Needs a few hundred trials; raises below 50.
    prior_mean : {"zero", "estimate"}, for prior="normal"
        "zero": the average tried strategy has no edge; Var[t] is the mean of t^2. Use it when trials
            have a natural direction (a wrong-way strategy is simply a bad one) and also when every
            trial was signed to have a positive in-sample mean: signing leaves the mean of t^2 as it is.
        "estimate": m is the average t-statistic. For trials in their natural direction that share a
            premium (long-only strategies that all earn the market's, say). Not for signed trials, and
            neither is the mixture: the average of |t| is 0.8 for pure noise, and a prior mean fitted
            to signed t-statistics hands that 0.8 to every trial as if it were an edge.

    Returns
    -------
    DataFrame indexed like `t_stats` with `t_stat`, `posterior_mean`, `posterior_std`, `shrinkage`
    (posterior_mean / t_stat: between 0 and 1 with a zero-mean normal prior; with an estimated prior mean or
    the mixture it is only a ratio and can leave that range, so read `shrinkage_factor` in `.attrs` there)
    and `prob_nonpositive` (posterior probability that the true value is <= 0).
    `.attrs` holds the fitted prior and `shrinkage_factor`: the share of the average excess t-statistic
    expected to survive out of sample (0 = everything is noise).

    A prior mean that is estimated is known only to its standard error, and `posterior_std` and
    `prob_nonpositive` carry that error: when the t-statistics are no more dispersed than noise every
    trial gets the estimated mean with the standard error of that mean, not a certainty decided by its
    sign. With the zero-mean prior the same case gives a posterior of exactly zero for every trial.

    The t-statistics are treated as independent draws. Correlated trials make the estimate of their
    dispersion noisier, and because the shrinkage factor is cut off at zero a noisier estimate is on
    average a higher one: for 200 trials without any edge the factor averages 0.03 when they are
    independent, 0.12 at a pairwise correlation of 0.6 and 0.15 at 0.9, and it exceeds one half in 0%,
    10% and 15% of such sets. For a ledger of close variants read the factor as an upper estimate.
    """
    if prior not in {"normal", "mixture"}:
        raise ValueError("prior must be 'normal' or 'mixture'.")
    if prior_mean not in {"zero", "estimate"}:
        raise ValueError("prior_mean must be 'zero' or 'estimate'.")
    series = pd.Series(t_stats).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    t = series.to_numpy()
    n = t.size
    if n < 5:
        raise ValueError(f"Need at least 5 trials, got {n}.")

    if prior == "normal":
        if prior_mean == "zero":
            m, var_t = 0.0, float(np.mean(t ** 2))
        else:
            m, var_t = float(t.mean()), float(t.var(ddof=1))
        factor = float(max(1.0 - 1.0 / var_t, 0.0)) if var_t > 0.0 else 0.0
        post_mean = m + factor * (t - m) + 0.0  # "+ 0.0" turns -0.0 into 0.0
        # An estimated prior mean enters the posterior mean with weight (1 - factor) and is itself known
        # only to its standard error; Var[t] is at least the noise variance of 1 under the model.
        mean_var = (1.0 - factor) ** 2 * max(var_t, 1.0) / n if prior_mean == "estimate" else 0.0
        post_std = np.full(n, np.sqrt(factor + mean_var))
        attrs: Dict[str, Any] = {"prior": "normal", "prior_mean": m, "prior_var": max(var_t - 1.0, 0.0), "var_t": var_t}
        with np.errstate(divide="ignore", invalid="ignore"):
            prob_np = np.where(post_std > 0.0, norm.cdf(-post_mean / np.where(post_std > 0.0, post_std, 1.0)), (post_mean <= 0.0) * 1.0)
    else:
        if n < 50:
            raise ValueError(f"The mixture prior needs at least 50 trials, got {n}; use prior='normal'.")
        fit = _fit_normal_mixture(t)
        w = np.array([fit["weight"], 1.0 - fit["weight"]])
        means = np.array([fit["mean_1"], fit["mean_2"]])
        var_marg = np.array([fit["var_1"], fit["var_2"]])
        s2 = var_marg - 1.0
        dens = w[None, :] * norm.pdf(t[:, None], means[None, :], np.sqrt(var_marg)[None, :])
        resp = dens / np.maximum(dens.sum(axis=1, keepdims=True), 1e-300)
        comp_mean = means[None, :] + (s2 / var_marg)[None, :] * (t[:, None] - means[None, :])
        # Posterior variance within a component, plus the error of its fitted mean: the mean has weight
        # 1 / var_marg in the posterior mean and variance var_marg / (trials in the component), so a
        # component at the variance floor is not a point at a mean that is only estimated.
        comp_var = s2 / var_marg + 1.0 / (var_marg * np.maximum(n * w, 1.0))
        post_mean = (resp * comp_mean).sum(axis=1)
        post_var = (resp * (comp_var[None, :] + comp_mean ** 2)).sum(axis=1) - post_mean ** 2
        post_std = np.sqrt(np.maximum(post_var, 0.0))
        comp_prob = norm.cdf(-comp_mean / np.sqrt(comp_var)[None, :])
        prob_np = (resp * comp_prob).sum(axis=1)
        prior_mean_fit = float((w * means).sum())
        centred = t - prior_mean_fit
        denom = float((centred ** 2).sum())
        factor = float(((post_mean - prior_mean_fit) * centred).sum() / denom) if denom > 0.0 else 0.0
        attrs = {"prior": "mixture", **fit, "prior_mean": prior_mean_fit}

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(t) > 1e-12, post_mean / np.where(np.abs(t) > 1e-12, t, 1.0), np.nan)
    out = pd.DataFrame(
        {"t_stat": t, "posterior_mean": post_mean, "posterior_std": post_std, "shrinkage": ratio, "prob_nonpositive": prob_np},
        index=series.index,
    )
    out.attrs.update(attrs, shrinkage_factor=factor, n_trials=int(n))
    return out


def _hac_t_stat(r: np.ndarray, lags: Optional[int]) -> Dict[str, float]:
    """Mean, Newey-West standard error of the mean and t-statistic of one return series."""
    t_obs = r.size
    mu = float(r.mean())
    d = r - mu
    n_lags = int(lags) if lags is not None else int(np.floor(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    n_lags = max(0, min(n_lags, t_obs - 2))
    lrv = float(d @ d) / t_obs
    for j in range(1, n_lags + 1):
        lrv += 2.0 * (1.0 - j / (n_lags + 1.0)) * float(d[j:] @ d[:-j]) / t_obs
    # a negative or tiny long-run variance estimate falls back to the plain variance
    plain = float(d @ d) / t_obs
    if lrv <= 1e-3 * plain:
        lrv = plain
    se = float(np.sqrt(lrv / t_obs))
    return {"mean": mu, "std_error": se, "t_stat": mu / se if se > 0.0 else np.nan, "std": float(r.std(ddof=1))}


def empirical_bayes_sharpe(
    returns_matrix: pd.DataFrame,
    ann_factor: float = 252,
    prior: str = "normal",
    prior_mean: str = "zero",
    lags: Optional[int] = None,
    min_periods: int = 60,
) -> pd.DataFrame:
    """
    Expected out-of-sample Sharpe ratio of every trial after removing selection luck.

    For each column of `returns_matrix` (one trial per column) the t-statistic of the mean return is
    computed with a Newey-West standard error, the t-statistics are shrunk with
    `empirical_bayes_shrinkage`, and the shrunk t-statistic is converted back:
    shrunk mean = posterior t * standard error, shrunk Sharpe = shrunk mean / volatility.

    Returns
    -------
    DataFrame indexed by trial with `n_obs`, `sharpe`, `t_stat`, `shrunk_t_stat`, `shrunk_sharpe`
    (annualized), `shrinkage` and `prob_nonpositive`, sorted by `shrunk_sharpe` (ties by `sharpe`).
    `.attrs` as in `empirical_bayes_shrinkage`. Trials with fewer than `min_periods` observations are
    left out. A `shrinkage_factor` of 0 means the t-statistics are no more dispersed than noise alone
    would make them: the data give no reason to expect any trial to earn its in-sample Sharpe ratio.
    """
    if not isinstance(returns_matrix, pd.DataFrame) or returns_matrix.shape[1] < 1:
        raise ValueError("returns_matrix must be a wide DataFrame with one column per trial.")
    mat = returns_matrix.sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
    rows: Dict[Any, Dict[str, float]] = {}
    for col in mat.columns:
        r = mat[col].dropna().to_numpy()
        if r.size < int(min_periods) or r.std() <= 1e-12:
            continue
        stats = _hac_t_stat(r, lags)
        stats["n_obs"] = float(r.size)
        rows[col] = stats
    if len(rows) < 5:
        raise ValueError(f"Need at least 5 trials with {min_periods} observations, got {len(rows)}.")
    base = pd.DataFrame.from_dict(rows, orient="index")
    eb = empirical_bayes_shrinkage(base["t_stat"], prior=prior, prior_mean=prior_mean)
    ann = float(np.sqrt(ann_factor))
    out = pd.DataFrame(
        {
            "n_obs": base["n_obs"].astype(int),
            "sharpe": base["mean"] / base["std"] * ann,
            "t_stat": base["t_stat"],
            "shrunk_t_stat": eb["posterior_mean"],
            "shrunk_sharpe": eb["posterior_mean"] * base["std_error"] / base["std"] * ann,
            "shrinkage": eb["shrinkage"],
            "prob_nonpositive": eb["prob_nonpositive"],
        }
    ).sort_values(["shrunk_sharpe", "sharpe"], ascending=False, kind="stable")
    out.attrs.update(eb.attrs)
    return out


# ---------------------------------------------------------------------------------------------------
# False discovery rate estimates
# ---------------------------------------------------------------------------------------------------
def storey_qvalues(p_values: Union[pd.Series, np.ndarray], lam: float = 0.5) -> pd.Series:
    """
    Storey (2002) q-values: the estimated false discovery rate when every trial with a p-value at most
    this one is called a discovery.

    The share of true nulls is estimated from the p-values above `lam`, which true nulls fill uniformly:
    pi0 = #{p > lam} / (m * (1 - lam)), capped at 1. The q-values are the Benjamini-Hochberg adjusted
    p-values multiplied by pi0, so they are never larger and the gain is largest when many trials are true.

    This estimates the rate under weak dependence between trials; it is not a guarantee under arbitrary
    dependence (use `benjamini_yekutieli` for that). `.attrs["pi0"]` holds the estimated share of nulls.
    """
    if not (0.0 <= float(lam) < 1.0):
        raise ValueError(f"lam must lie in [0, 1), got {lam}.")
    series = pd.Series(p_values).astype(float)
    valid = series.dropna()
    p = valid.to_numpy()
    if p.size < 1:
        raise ValueError("No p-values.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p-values must lie in [0, 1].")
    m = p.size
    pi0 = float(min(1.0, np.sum(p > lam) / (m * (1.0 - float(lam))))) if lam > 0.0 else 1.0
    if pi0 <= 0.0:
        pi0 = 1.0 / m  # no p-value above lam: keep the estimate strictly positive
    order = np.argsort(p, kind="mergesort")
    ranked = pi0 * m * p[order] / np.arange(1, m + 1)
    q_sorted = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    q = np.empty(m)
    q[order] = q_sorted
    out = pd.Series(np.nan, index=series.index, name="q_value")
    out.loc[valid.index] = q
    out.attrs["pi0"] = pi0
    return out


def easy_fdr_bound(t_stats: Union[pd.Series, np.ndarray], threshold: float = 2.0) -> float:
    """
    Upper bound on the false discovery rate among trials with |t| above `threshold` (the "easy bound"
    of Chen 2022): the probability that a null trial exceeds the threshold, divided by the share of trials
    that did,

        FDR(|t| > h) <= P(|Z| > h) / share(|t_i| > h),    capped at 1.

    It needs the t-statistics of everything that was tried, not only of what was kept. Returns NaN when
    no trial exceeds the threshold.
    """
    t = pd.Series(t_stats).astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if t.size < 1:
        raise ValueError("No t-statistics.")
    if float(threshold) <= 0.0:
        raise ValueError("threshold must be positive.")
    share = float(np.mean(np.abs(t) > float(threshold)))
    if share <= 0.0:
        return float("nan")
    return float(min(1.0, 2.0 * norm.sf(float(threshold)) / share))
