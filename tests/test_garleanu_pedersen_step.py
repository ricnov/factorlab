"""GarleanuPedersenOptimizer when the portfolio is rebuilt every few bars and not every bar."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from factorlab.portfolio.optimization import GarleanuPedersenOptimizer

PHI = np.array([0.35, 0.12, 0.04])
GAMMA, KAPPA, RHO = 2.5, 6.0, 0.99


def _utility(step, rate, multipliers):
    """Expected alpha less risk and trading penalty per bar of w <- (1 - a) w + a sum(m_k mu_k) / (2 gamma), held ``step`` bars.

    One asset with variance 1; three independent sleeves of expected returns with variance 1 and decays PHI. Exact stationary moments.
    """
    keep, persistence = 1.0 - rate, (1.0 - PHI) ** step
    load = rate * np.asarray(multipliers) / (2.0 * GAMMA)
    cross = load / (1.0 - keep * persistence)
    held = (1.0 - persistence) / (step * PHI)
    second = (np.sum(load ** 2) + 2.0 * keep * np.sum(load * persistence * cross)) / (1.0 - keep ** 2)
    traded = 2.0 * second - 2.0 * (keep * second + np.sum(load * persistence * cross))
    return float(np.sum(cross * held) - GAMMA * second - KAPPA * traded / step)


def _best(step):
    fits = [
        minimize(lambda x: -_utility(step, 1.0 / (1.0 + np.exp(-x[0])), x[1:]), np.r_[start, 0.5, 0.5, 0.5], method="Nelder-Mead",
                 options=dict(maxiter=8000, maxfev=8000, xatol=1e-8, fatol=1e-12))
        for start in (-1.0, 2.0)
    ]
    return -min(f.fun for f in fits)


@pytest.mark.parametrize("step", [1, 5, 21])
def test_the_policy_per_step_is_the_best_policy(step):
    opt = GarleanuPedersenOptimizer(risk_aversion=GAMMA, tcost_aversion=KAPPA, discount_factor=RHO, bars_per_step=step)
    mult = [GarleanuPedersenOptimizer.step_multiplier(p, GAMMA, KAPPA, RHO, step) for p in PHI]
    best = _best(step)
    assert _utility(step, opt.trade_rate_, mult) > 0.999 * best
    if step == 21:                                            # what the rules per bar give when a trade happens once a month
        rate = GarleanuPedersenOptimizer.compute_optimal_trade_rate(GAMMA, KAPPA, RHO)
        naive = [GarleanuPedersenOptimizer.compute_persistence_multiplier(p, GAMMA, KAPPA, RHO, rate) for p in PHI]
        assert _utility(step, rate, naive) < 0.6 * best


def test_one_bar_per_step_changes_nothing():
    opt = GarleanuPedersenOptimizer(risk_aversion=GAMMA, tcost_aversion=KAPPA, discount_factor=RHO)
    rate = GarleanuPedersenOptimizer.compute_optimal_trade_rate(GAMMA, KAPPA, RHO)
    assert opt.trade_rate_ == rate
    for p in PHI:
        assert opt._sleeve_multiplier(p) == GarleanuPedersenOptimizer.compute_persistence_multiplier(p, GAMMA, KAPPA, RHO, rate)


def test_signals_that_are_averages_over_the_step_keep_their_size():
    today = GarleanuPedersenOptimizer.step_multiplier(0.12, GAMMA, KAPPA, RHO, 21)
    average = GarleanuPedersenOptimizer.step_multiplier(0.12, GAMMA, KAPPA, RHO, 21, signal_horizon=21)
    assert average > 0.9 and today == pytest.approx(average * (1 - 0.88 ** 21) / (21 * 0.12))


def test_the_optimizer_uses_the_step_in_its_weights():
    rng = np.random.default_rng(2)
    assets = list("ABCDEF")
    rets = pd.DataFrame(rng.normal(0.0, 0.01, (200, 6)), columns=assets, index=pd.bdate_range("2024-01-02", periods=200))
    signals = pd.DataFrame({"fast": [3, -1, 0, 0, -1, -1], "slow": [-1, 3, 0, 0, -1, -1]}, index=assets, dtype=float) * 1e-3
    prev = pd.Series(1 / 6, index=assets)
    kw = dict(risk_aversion=5.0, tcost_aversion=20.0, ic=None, sleeve_decays={"fast": 0.35, "slow": 0.04}, max_weight=0.6)
    daily = GarleanuPedersenOptimizer(**kw).fit(rets)
    monthly = GarleanuPedersenOptimizer(bars_per_step=21, **kw).fit(rets)
    w_daily, w_monthly = daily.transform(signals, current_weights=prev), monthly.transform(signals, current_weights=prev)
    assert monthly.trade_rate_ > daily.trade_rate_
    assert monthly.sleeve_multipliers_["fast"] / monthly.sleeve_multipliers_["slow"] < 0.5 * daily.sleeve_multipliers_["fast"] / daily.sleeve_multipliers_["slow"]
    assert w_monthly["B"] > w_monthly["A"]
    np.testing.assert_allclose(w_monthly, (1 - monthly.trade_rate_) * prev + monthly.trade_rate_ * monthly.aim_weights_, atol=1e-6)
    assert np.isclose(w_daily.sum(), 1.0, atol=1e-6)


@pytest.mark.parametrize("bad", [dict(bars_per_step=0.5), dict(bars_per_step=np.nan), dict(signal_horizon=0.0)])
def test_bad_steps_are_refused(bad):
    with pytest.raises(ValueError, match="bars_per_step|signal_horizon"):
        GarleanuPedersenOptimizer(**bad)
