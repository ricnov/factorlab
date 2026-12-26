"""Tests for BacktestEngine execution realism: delisting, universe, lag, fills, limits, failures, refits."""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.portfolio.cost_models import FixedCommissionModel, PerTradeCommissionModel, SpreadCostModel
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.portfolio.optimization.inverse_vol import InverseVolatility
from factorlab.strategy.strategy import Strategy


class PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


def _panel(n=60, tickers=("A", "B"), drift=0.001, seed=None):
    dates = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(seed) if seed is not None else None
    frames = []
    for k, t in enumerate(tickers):
        r = np.full(n, drift) if rng is None else rng.normal(drift, 0.01, n)
        close = 100.0 * np.cumprod(1.0 + r)
        frames.append(pd.DataFrame({"date": dates, "ticker": t, "close": close, "open": close / (1.0 + r) * 1.0}))
    df = pd.concat(frames).set_index(["date", "ticker"]).sort_index()
    df["ret"] = df["close"].groupby(level=1).pct_change()
    df["signal"] = 1.0
    return df


def _engine(df, optimizer=None, rebal_freq="d", cost_model=None, **kw):
    opt = optimizer or EqualWeighted()
    opt.window_size = getattr(opt, "window_size", 5) if optimizer is not None else 5
    strat = Strategy("t", PassThrough(), opt, cost_model=cost_model, rebal_freq=rebal_freq)
    return BacktestEngine(strat, df, verbose=False, ann_factor=252, initial_capital=kw.pop("initial_capital", 1_000_000.0), **kw)


def _delist(df, ticker="B", start=20):
    df = df.copy()
    dates = df.index.get_level_values(0).unique()
    mask = (df.index.get_level_values(1) == ticker) & (df.index.get_level_values(0) >= dates[start])
    df.loc[mask, ["close", "open", "ret"]] = np.nan
    return df


def test_frozen_position_is_reported_and_warned_by_default():
    df = _delist(_panel())
    eng = _engine(df, rebal_freq="month_end")
    with pytest.warns(RuntimeWarning, match="max_stale_bars"):
        res = eng.run_backtest()
    assert res["weights"]["B"].iloc[-1] > 0.4
    assert res["frozen_weight"].iloc[-1] > 0.4
    assert res["delistings"].empty


def test_delisted_position_is_written_off_at_delisting_return():
    df = _delist(_panel(drift=0.0))
    eng = _engine(df, rebal_freq="month_end", max_stale_bars=3, delisting_return=-0.30)
    res = eng.run_backtest()
    dl = res["delistings"]
    assert list(dl["asset"]) == ["B"]
    assert np.isclose(dl["weight"].iloc[0], 0.5, atol=1e-6)
    # Flat prices, 50% weight written off at -30% => exactly -15% on the write-off bar and nothing else
    assert np.isclose(res["returns"].loc[dl["date"].iloc[0]], -0.15, atol=1e-9)
    assert np.isclose(res["account_value"].iloc[-1], 850_000.0, rtol=1e-9)
    assert (res["weights"]["B"].loc[dl["date"].iloc[0] :] == 0.0).all()
    assert np.allclose(res["returns"], res["account_value"].pct_change().dropna().reindex(res["returns"].index).fillna(res["returns"]))


def test_tradable_column_forces_exit_and_blocks_entry():
    df = _panel()
    dates = df.index.get_level_values(0).unique()
    df["tradable"] = True
    df.loc[(df.index.get_level_values(1) == "B") & (df.index.get_level_values(0) >= dates[30]), "tradable"] = False
    res = _engine(df).run_backtest()
    w = res["target_weights"]
    assert np.isclose(w["B"].loc[dates[30]], 0.5)
    assert (w["B"].loc[dates[31] :] == 0.0).all()
    assert np.allclose(w["A"].loc[dates[31] :], 1.0)


def test_signal_lag_delays_the_trade_by_exactly_n_bars():
    df = _panel(n=40)
    dates = df.index.get_level_values(0).unique()
    df["signal"] = np.nan
    df.loc[df.index.get_level_values(0) >= dates[20], "signal"] = 1.0
    first = {}
    for lag in (0, 1, 3):
        tw = _engine(df, signal_lag=lag).run_backtest()["target_weights"]
        first[lag] = tw.index[(tw.abs().sum(axis=1) > 0).to_numpy()][0]
    assert first[0] == dates[21] and first[1] == dates[22] and first[3] == dates[24]


def test_next_open_fill_earns_only_open_to_close_on_entry_bar():
    df = _panel(n=30, tickers=("A",), drift=0.0)
    dates = df.index.get_level_values(0).unique()
    # Bar 10 gaps +10% overnight and then falls 2% intraday
    idx = (dates[10], "A")
    prev_close = df.loc[(dates[9], "A"), "close"]
    df.loc[idx, "open"] = prev_close * 1.10
    df.loc[idx, "close"] = prev_close * 1.10 * 0.98
    later = df.index.get_level_values(0) > dates[10]
    df.loc[later, ["open", "close"]] = prev_close * 1.10 * 0.98
    df["ret"] = df["close"].groupby(level=1).pct_change()
    df["signal"] = np.nan
    df.loc[df.index.get_level_values(0) >= dates[9], "signal"] = 1.0

    r_close = _engine(df, fill="close").run_backtest()["returns"]
    r_open = _engine(df, fill="next_open").run_backtest()["returns"]
    assert np.isclose(r_close.loc[dates[10]], 1.10 * 0.98 - 1.0)  # same-close fill captures the gap
    assert np.isclose(r_open.loc[dates[10]], -0.02)  # next-open fill does not


def test_next_open_matches_close_to_close_once_invested():
    df = _panel(n=50, seed=3)
    a = _engine(df, fill="close", rebal_freq="month_end").run_backtest()["returns"]
    b = _engine(df, fill="next_open", rebal_freq="month_end").run_backtest()["returns"]
    # After the first bar the buy-and-hold portfolio earns the same close-to-close return either way
    assert np.allclose(a.iloc[25:35], b.iloc[25:35], atol=1e-3)


def test_next_open_requires_open_column():
    df = _panel().drop(columns=["open"])
    with pytest.raises(ValueError, match="open"):
        _engine(df, fill="next_open").run_backtest()


def test_participation_cap_limits_the_trade_and_reports_unfilled():
    df = _panel(tickers=("A", "B"))
    df["adv"] = 1_000_000.0
    eng = _engine(df, rebal_freq="month_end", max_participation=0.10, initial_capital=1_000_000.0)
    res = eng.run_backtest()
    first = res["target_weights"].iloc[0]
    assert np.allclose(first, 0.10, atol=1e-9)  # 10% of $1m ADV on a $1m book
    assert np.isclose(res["unfilled_turnover"].iloc[0], 0.80, atol=1e-9)
    with pytest.raises(ValueError, match="adv"):
        _engine(_panel(), max_participation=0.1).run_backtest()


def test_min_trade_notional_skips_small_rebalancing_trades():
    df = _panel(seed=1)
    base = _engine(df, initial_capital=5_000.0).run_backtest()
    lim = _engine(df, initial_capital=5_000.0, min_trade_notional=200.0).run_backtest()
    assert lim["turnover"].iloc[1:].sum() < 0.2 * base["turnover"].iloc[1:].sum()
    assert np.isclose(lim["turnover"].iloc[0], 1.0)


def test_purchases_wait_for_a_sale_that_is_cut_short():
    eng = _engine(_panel().assign(adv=1e6), max_participation=0.10)
    adv = np.array([1e6, 1e9, 1e9, 1e9])            # at most a tenth of the account of A a day
    held = np.array([0.5, 0.5, 0.0, 0.0])
    w, unfilled = eng._apply_trade_limits(np.array([0.0, 0.6, 0.3, 0.1]), held, adv, 1e6)
    assert np.allclose(w, [0.4, 0.52, 0.06, 0.02]) and np.isclose(w.sum(), 1.0)       # 0.1 of money for purchases of 0.5: a fifth of each
    assert np.isclose(unfilled, 0.4 + 0.4)
    # money that is there already pays for purchases
    w, _ = eng._apply_trade_limits(np.array([0.0, 0.6, 0.3, 0.1]), np.array([0.5, 0.2, 0.0, 0.0]), adv, 1e6)
    assert np.allclose(w, [0.4, 0.4, 0.15, 0.05]) and np.isclose(w.sum(), 1.0)              # 0.4 for purchases of 0.8: half of each
    # nothing is cut when the sales go through, nor for a portfolio that is meant to grow
    for target, start in (([0.45, 0.35, 0.1, 0.1], held), ([0.6, 0.6, 0.3, 0.1], [0.5, 0.1, 0.0, 0.0])):
        w, unfilled = eng._apply_trade_limits(np.array(target), np.array(start), adv, 1e6)
        assert np.array_equal(w, np.array(start) + (np.array(target) - np.array(start))) and unfilled == 0.0
    # with short positions a new short is a hedge, not something to pay for: each trade is limited by itself
    w, unfilled = eng._apply_trade_limits(np.array([0.0, 0.5, -0.5, 0.0]), np.array([0.5, 0.0, 0.0, 0.0]), adv, 1e6)
    assert np.allclose(w, [0.4, 0.5, -0.5, 0.0]) and np.isclose(unfilled, 0.4)
    # the smallest purchases are left out until the others are worth an order: 0.1 for the 0.3 of C alone
    eng = _engine(_panel().assign(adv=1e6), max_participation=0.10, min_trade_notional=30_000.0)
    w, unfilled = eng._apply_trade_limits(np.array([0.0, 0.6, 0.3, 0.1]), held, adv, 1e6)
    assert np.allclose(w, [0.4, 0.5, 0.1, 0.0]) and np.isclose(unfilled, 0.4 + 0.1 + 0.2 + 0.1)
    # ... and two of three equal ones go through in full rather than none
    eng = _engine(_panel(), min_trade_notional=30_000.0)
    w, unfilled = eng._apply_trade_limits(np.array([0.895, 0.035, 0.035, 0.035]), np.array([0.92, 0.0, 0.0, 0.0]), None, 1e6)
    assert np.allclose(w, [0.92, 0.035, 0.035, 0.0]) and np.isclose(unfilled, 0.025 + 0.035)
    # money for exactly two smallest orders is enough for two, whatever the rounding
    w, _ = eng._apply_trade_limits(np.array([0.12, 0.8, 0.04, 0.04]), np.array([0.18, 0.82, 0.0, 0.0]), None, 1e6)
    assert np.allclose(w, [0.12, 0.82, 0.03, 0.03])


@pytest.mark.parametrize("long_short", [False, True])
@pytest.mark.parametrize("smallest", [0.0, 20_000.0, 60_000.0])
@pytest.mark.parametrize("part", [None, 0.05, 0.3])
def test_trade_limits_keep_their_promises_in_random_portfolios(part, smallest, long_short):
    eng = _engine(_panel().assign(adv=1e6), max_participation=part, min_trade_notional=smallest)
    rng = np.random.default_rng(7)
    binding = 0
    for _ in range(300):
        n = rng.integers(2, 15)
        target, held = (rng.random((2, n)) + 0.01) * (rng.random((2, n)) < 0.6) * (rng.choice([-1.0, 1.0], (2, n)) if long_short else 1.0)
        target, held = (w / max(np.abs(w).sum(), 1e-3) * rng.choice([0.7, 1.0, 1.3]) for w in (target, held))
        adv = np.exp(rng.normal(14.0, 1.5, n))
        w, unfilled = eng._apply_trade_limits(target, held, adv, 1e6)
        alone = target - held                                          # each trade under the two limits, taken by itself
        if part is not None:
            alone = np.clip(alone, -part * adv / 1e6, part * adv / 1e6)
        alone = np.where(np.abs(alone) * 1e6 < smallest, 0.0, alone)
        trade = w - held
        assert np.isclose(unfilled, np.abs(target - w).sum())
        most = max(target.sum(), held.sum())
        if (target < 0.0).any() or (held < 0.0).any() or (held + alone).sum() <= most + 1e-9:
            assert np.allclose(trade, alone, atol=1e-12)
            continue
        binding += 1
        assert w.sum() <= most + 1e-9 and np.allclose(trade[alone <= 0.0], alone[alone <= 0.0], atol=1e-12)
        assert (trade[alone > 0.0] >= -1e-12).all() and (trade <= alone + 1e-12).all()
        assert ((np.abs(trade) < 1e-12) | (np.abs(trade) * 1e6 >= smallest - 1e-3)).all()
        left = most - w.sum()                                          # idle money buys nothing more that is worth an order
        assert left <= 1e-9 or left * 1e6 < smallest
    if not long_short:
        assert (binding >= 10) if part is not None or smallest > 0.0 else binding == 0     # the rule had something to do


@pytest.mark.parametrize("limit", [{"max_participation": 0.05}, {"min_trade_notional": 40_000.0}, {}])
def test_long_only_portfolio_never_holds_more_than_its_money_under_trade_limits(limit):
    names = tuple("ABCDEFGHIJKL")
    df = _panel(n=150, tickers=names, seed=3)
    rng = np.random.default_rng(4)
    df["adv"] = np.exp(rng.normal(np.log(1.5e6), 1.0, len(df)))
    score = pd.Series(rng.standard_normal(len(df)), df.index).unstack().ewm(halflife=10).mean()
    picks = (score.rank(axis=1) > 7) | (np.arange(150) < 6)[:, None]
    df["signal"] = score.abs().where(picks).stack(future_stack=True).reindex(df.index)               # positive: no short positions
    res = _engine(df, rebal_freq=5, **limit).run_backtest()
    assert (res["target_weights"] >= 0.0).all(axis=None)
    held = res["target_weights"].sum(axis=1)
    assert held.max() <= 1.0 + 1e-9 and held.iloc[30:].mean() > 0.6
    assert (res["unfilled_turnover"].sum() > 0.0) == bool(limit)


def test_per_trade_commission_dominates_small_accounts():
    cur = pd.Series(0.0, index=list("ABCDEFGHIJ"))
    tgt = pd.Series(0.1, index=cur.index)
    px = pd.Series(50.0, index=cur.index)
    m = PerTradeCommissionModel(min_fee=1.0, rate=0.0005)
    assert np.isclose(m.compute_cost(cur, tgt, px, 5_000.0), 10.0)  # minimum binds: 20 bp of the account
    assert np.isclose(m.compute_cost(cur, tgt, px, 1_000_000.0), 500.0)  # rate binds: 5 bp
    assert m.compute_cost(cur, cur, px, 5_000.0) == 0.0
    ps = PerTradeCommissionModel(min_fee=0.35, per_share=0.0035, max_fee_rate=0.01)
    assert np.isclose(ps.compute_cost(cur, tgt, px, 100_000.0), 10 * 0.70)


class _Boom(EqualWeighted):
    def fit(self, returns, **kwargs):
        if len(getattr(self, "_calls", [])) >= 2:
            raise RuntimeError("solver exploded")
        self._calls = getattr(self, "_calls", []) + [1]
        return super().fit(returns)


def test_rebalance_failures_are_recorded_and_warned():
    eng = _engine(_panel(n=30), optimizer=_Boom())
    eng.config.optimizer.window_size = 5
    with pytest.warns(RuntimeWarning, match="rebalances failed"):
        res = eng.run_backtest()
    fails = res["rebalance_failures"]
    assert len(fails) == eng.n_rebalances_ - 2
    assert "solver exploded" in fails.iloc[0]


def test_strict_mode_raises_on_rebalance_failure():
    eng = _engine(_panel(n=30), optimizer=_Boom(), strict=True)
    eng.config.optimizer.window_size = 5
    with pytest.raises(RuntimeError, match="solver exploded"):
        eng.run_backtest()


def test_spread_model_warns_once_when_traded_assets_lack_data():
    cur = pd.Series(0.0, index=["A", "B"])
    tgt = pd.Series(0.5, index=["A", "B"])
    m = SpreadCostModel(spreads=pd.Series({"A": 0.002}))
    with pytest.warns(RuntimeWarning, match="no spread data"):
        m.compute_cost(cur, tgt, None, 1e6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.compute_cost(cur, tgt, None, 1e6)
        SpreadCostModel(default_spread=0.001).compute_cost(cur, tgt, None, 1e6)


def test_vol_target_respects_max_leverage():
    df = _panel(n=80, seed=5, drift=0.0)
    rets = df["ret"].unstack().dropna()
    free = InverseVolatility(window_size=30, vol_target=5.0, ann_factor=252)
    capped = InverseVolatility(window_size=30, vol_target=5.0, ann_factor=252, max_leverage=2.0)
    sig = pd.Series(1.0, index=rets.columns)
    w_free = free.fit(rets).transform(sig)
    w_cap = capped.fit(rets).transform(sig)
    assert w_free.abs().sum() > 2.0
    assert np.isclose(w_cap.abs().sum(), 2.0)


class _MeanSignal(BaseTransform):
    """Learned transform: signal = sign of the mean return seen in fit(). Declares itself stateful."""

    is_stateful = True

    def __init__(self):
        super().__init__(name="MeanSignal")
        self.fit_ends = []

    def fit(self, X, y=None):
        self.mu_ = X["ret"].groupby(level=1).mean()
        self.fit_ends.append(X.index.get_level_values(0).max())
        self._is_fitted = True
        return self

    def transform(self, X):
        out = X.copy()
        out["signal"] = np.sign(self.mu_.reindex(out.index.get_level_values(1)).to_numpy())
        return out


def test_declared_stateful_transform_is_never_fitted_on_future_data():
    df = _panel(n=60, seed=7).drop(columns=["signal"])
    pipe = _MeanSignal()
    opt = EqualWeighted()
    opt.window_size = 10
    eng = BacktestEngine(Strategy("wf", pipe, opt), df, verbose=False, refit_every=10)
    eng.run_backtest()
    dates = df.index.get_level_values(0).unique()
    assert len(eng.refit_dates_) == 5
    for refit_date, fit_end in zip(eng.refit_dates_, pipe.fit_ends):
        assert fit_end < refit_date
    # Rolling fit window
    pipe2 = _MeanSignal()
    eng2 = BacktestEngine(Strategy("wf", pipe2, opt), df, verbose=False, refit_every=10, fit_window=10)
    eng2.run_backtest()
    assert pipe2.fit_ends[-1] == dates[49]

    # Walk-forward signals do not change when data after the block is altered
    df_mut = df.copy()
    late = df_mut.index.get_level_values(0) > dates[39]
    df_mut.loc[late, "ret"] = -df_mut.loc[late, "ret"]
    e_a = BacktestEngine(Strategy("wf", _MeanSignal(), opt), df, verbose=False, refit_every=10)
    e_b = BacktestEngine(Strategy("wf", _MeanSignal(), opt), df_mut, verbose=False, refit_every=10)
    e_a.run_backtest(); e_b.run_backtest()
    early = e_a.signals.index <= dates[39]
    pd.testing.assert_frame_equal(e_a.signals.loc[early], e_b.signals.loc[early])


@pytest.mark.parametrize("bad", [dict(signal_lag=-1), dict(fill="vwap"), dict(max_stale_bars=-1), dict(delisting_return=-1.5),
                                 dict(max_participation=0.0), dict(min_trade_notional=-1.0), dict(refit_every=0), dict(fit_window=1)])
def test_engine_rejects_invalid_realism_parameters(bad):
    with pytest.raises(ValueError):
        _engine(_panel(n=20), **bad)
