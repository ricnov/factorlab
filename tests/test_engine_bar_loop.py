"""
Regression tests for the NumPy bar loop in BacktestEngine and the array-based cost models.

`GOLDEN` holds fingerprints produced by the previous pandas bar loop (commit 2a72dc8) on small
deterministic panels; those of `weekly_next_open_limits` were made again when purchases began to wait
for sales that a trade limit cuts short. The inputs come from integer hashing, so they are identical on
every platform and NumPy version. If you change engine behaviour on purpose, regenerate the fingerprints with

    python tests/test_engine_bar_loop.py

and paste the printed dictionary over `GOLDEN`.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from factorlab.backtesting.engine import BacktestEngine
from factorlab.core.base_transform import BaseTransform
from factorlab.execution.rebalancer import Rebalancer
from factorlab.portfolio.cost_models import FixedCommissionModel, PerTradeCommissionModel, SpreadCostModel
from factorlab.portfolio.cost_models.base import aligned_weight_arrays, clip_values, skipna_sum
from factorlab.portfolio.cost_models.funding import FundingCostModel
from factorlab.portfolio.cost_models.market_impact import CompositeCostModel, SquareRootImpactModel
from factorlab.portfolio.optimization.base import PortfolioOptimizerBase
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.portfolio.optimization.inverse_vol import InverseVolatility
from factorlab.portfolio.optimization.signal_weighted import SignalWeighted
from factorlab.strategy.strategy import Strategy


# ---------------------------------------------------------------------------------------------------
# Deterministic inputs
# ---------------------------------------------------------------------------------------------------
class PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


def _uniform(shape, salt):
    """Uniform(0, 1) numbers from integer hashing: exact arithmetic, so identical everywhere."""
    n = int(np.prod(shape))
    k = np.arange(1, n + 1, dtype=np.uint64) + np.uint64(salt * 1_000_003)
    m = np.uint64(2**32)
    h = (k * np.uint64(2654435761)) % m
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(2246822519)) % m
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(3266489917)) % m
    h ^= h >> np.uint64(16)
    return (h.astype(np.float64) / 2.0**32).reshape(shape)


def _panel(n_dates=180, n_assets=10, salt=1, calendar=False, delisted=(7, 8), late=(2,), missing=0.02):
    dates = pd.date_range("2021-01-01", periods=n_dates) if calendar else pd.bdate_range("2021-01-04", periods=n_dates)
    tickers = [f"T{k:02d}" for k in range(n_assets)]
    shape = (n_dates, n_assets)
    rets = (_uniform(shape, salt) - 0.5) * 0.06 + 0.0003
    close = 50.0 * np.cumprod(1.0 + rets, axis=0)
    prev_close = np.vstack([np.full((1, n_assets), 50.0), close[:-1]])
    open_ = prev_close * (1.0 + (_uniform(shape, salt + 1) - 0.5) * 0.02)
    signal = (_uniform(shape, salt + 2) - 0.5) * 2.0
    adv = 1e5 * (1.0 + 9.0 * _uniform(shape, salt + 3))
    spread = 0.0002 + 0.002 * _uniform(shape, salt + 4)

    alive = np.ones(shape, dtype=bool)
    for j, k in enumerate(delisted):
        alive[n_dates // 2 + 15 * j :, k] = False
    for j, k in enumerate(late):
        alive[: 40 + 10 * j, k] = False
    gaps = _uniform(shape, salt + 5) < missing
    close = np.where(alive & ~gaps, close, np.nan)
    open_ = np.where(alive & ~gaps, open_, np.nan)
    signal = np.where(alive & (_uniform(shape, salt + 6) >= missing), signal, np.nan)

    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    df = pd.DataFrame({"close": close.ravel(), "open": open_.ravel(), "signal": signal.ravel(), "adv": adv.ravel()}, index=idx)
    df["ret"] = df["close"].groupby(level=1).pct_change(fill_method=None)
    df["tradable"] = (alive & (_uniform(shape, salt + 7) > 0.03)).ravel()
    return df, pd.DataFrame(spread, index=dates, columns=tickers)


class _FlakyOptimizer(PortfolioOptimizerBase):
    """Signal-proportional weights that fail on every 5th rebalance and warn on every 7th."""

    def __init__(self, window_size=15, leverage=1.0):
        super().__init__(window_size=window_size)
        self.name = "Flaky"
        self.gear = leverage
        self.calls = 0

    def fit(self, returns, **kwargs):
        self.calls += 1
        self._is_fitted = True
        return self

    def _compute_estimators(self, returns):
        return {}

    def _compute_weights(self, estimators, signals, current_weights):
        raise NotImplementedError

    def transform(self, signals=None, current_weights=None):
        if self.calls % 5 == 0:
            raise RuntimeError(f"no solution on call {self.calls}")
        if self.calls % 7 == 0:
            warnings.warn("solver was inaccurate", UserWarning)
        sig = signals.astype(float).fillna(0.0).abs()
        out = self.gear * sig / max(float(sig.sum()), 1e-9)
        return out.iloc[::-1] if self.calls % 3 == 0 else out


def _engine(df, optimizer, cost_model=None, rebal_freq="d", **kw):
    kw.setdefault("ann_factor", 252)
    return BacktestEngine(Strategy("golden", PassThrough(), optimizer, cost_model=cost_model, rebal_freq=rebal_freq), df, verbose=False, **kw)


def _scenarios():
    out = {}

    def monthly_equal_weight():
        df, _ = _panel(salt=1)
        return _engine(df, EqualWeighted(window_size=20), FixedCommissionModel(0.0005), "month_end")

    def weekly_next_open_limits():
        df, sp = _panel(salt=11)
        costs = [SpreadCostModel(spreads=sp), PerTradeCommissionModel(min_fee=1.0, rate=0.0002, per_share=0.005)]
        return _engine(
            df, SignalWeighted(window_size=20), costs, "w", initial_capital=20_000.0, signal_lag=1, fill="next_open",
            max_stale_bars=3, delisting_return=-0.30, max_participation=0.02, min_trade_notional=25.0,
        )

    def daily_inverse_vol_short_borrow():
        df, _ = _panel(salt=21)
        costs = [FixedCommissionModel(0.0003), FundingCostModel(rates=0.03 / 252, mode="short_borrow")]
        return _engine(df, InverseVolatility(window_size=30), costs, "d")

    def frozen_quarter_end():
        df, _ = _panel(salt=31, delisted=(3, 4, 5))
        return _engine(df, EqualWeighted(window_size=10), FixedCommissionModel(0.001), "quarter_end", fill="next_open")

    def impact_every_third_bar():
        df, sp = _panel(salt=41)
        dates, tickers = sp.index, sp.columns
        vol = pd.DataFrame(0.01 + 0.02 * _uniform(sp.shape, 45), index=dates, columns=tickers)
        adv = pd.DataFrame(1e5 * (1.0 + 9.0 * _uniform(sp.shape, 46)), index=dates, columns=tickers)
        vol.iloc[:, 3] = np.nan
        costs = CompositeCostModel([
            SquareRootImpactModel(volatilities=vol, adv=adv, permanent_impact_coeff=0.1, max_participation=0.05),
            SpreadCostModel(spreads=sp.iloc[:, :8]),
        ])
        return _engine(df, SignalWeighted(window_size=25, vol_target=0.15, ann_factor=252, max_leverage=2.0), costs, 3,
                       initial_capital=500_000.0)

    def perpetual_funding_column():
        df, _ = _panel(salt=51, calendar=True)
        df["funding_rate"] = (_uniform((len(df),), 55) - 0.5) * 0.002
        return _engine(df, SignalWeighted(window_size=20), FixedCommissionModel(0.0004), "friday", ann_factor=365)

    def optimizer_failures():
        df, sp = _panel(salt=61)
        return _engine(df, _FlakyOptimizer(15), SpreadCostModel(spreads=sp), "d", max_stale_bars=2)

    def levered_wipeout():
        df, _ = _panel(salt=71, delisted=(), late=(), missing=0.0)
        dates = df.index.get_level_values(0).unique()
        df.loc[df.index.get_level_values(0) == dates[100], "ret"] = -0.45
        return _engine(df, _FlakyOptimizer(15, leverage=3.0), FixedCommissionModel(0.001), "w")

    for f in (monthly_equal_weight, weekly_next_open_limits, daily_inverse_vol_short_borrow, frozen_quarter_end,
              impact_every_third_bar, perpetual_funding_column, optimizer_failures, levered_wipeout):
        out[f.__name__] = f
    return out


def _fingerprint(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = engine.run_backtest()
    ramp = np.arange(1, len(res["returns"]) + 1, dtype=float)
    return {
        "bars": int(len(res["returns"])),
        "rebalances": int(engine.n_rebalances_),
        "failures": int(len(res["rebalance_failures"])),
        "optimizer_warnings": int(len(res["optimizer_warnings"])),
        "delistings": int(len(res["delistings"])),
        "final_value": float(res["account_value"].iloc[-1]),
        "mid_value": float(res["account_value"].iloc[len(res["account_value"]) // 2]),
        "returns_ramp": float((res["returns"].to_numpy() * ramp).sum()),
        "gross_returns_ramp": float((res["gross_returns"].to_numpy() * ramp).sum()),
        "costs": float(res["t-costs"].sum()),
        "turnover": float(res["turnover"].sum()),
        "unfilled": float(res["unfilled_turnover"].sum()),
        "frozen": float(res["frozen_weight"].sum()),
        "funding": float(res["funding_pnl"].sum()),
        "abs_weights": float(res["weights"].abs().sum().sum()),
        "abs_target_weights": float(res["target_weights"].abs().sum().sum()),
        "delisted_weight": float(res["delistings"]["weight"].abs().sum()),
    }


GOLDEN = {'monthly_equal_weight': {'bars': 160,
                          'rebalances': 8,
                          'failures': 0,
                          'optimizer_warnings': 0,
                          'delistings': 0,
                          'final_value': 1002465.064998725,
                          'mid_value': 988445.4540341924,
                          'returns_ramp': -3.0797945965211664,
                          'gross_returns_ramp': -2.7505862829544405,
                          'costs': 5007.276828707688,
                          'turnover': 9.798745574991962,
                          'unfilled': 0.0,
                          'frozen': 23.992394439248848,
                          'funding': 0.0,
                          'abs_weights': 159.35466517435196,
                          'abs_target_weights': 159.27263462042896,
                          'delisted_weight': 0.0},
 'weekly_next_open_limits': {'bars': 160,
                             'rebalances': 32,
                             'failures': 0,
                             'optimizer_warnings': 0,
                             'delistings': 2,
                             'final_value': 19386.499526478503,
                             'mid_value': 19976.174427518734,
                             'returns_ramp': -3.3972536552369337,
                             'gross_returns_ramp': -0.4428662303288253,
                             'costs': 744.0250869669408,
                             'turnover': 38.92298103320555,
                             'unfilled': 1.5576095664275034,
                             'frozen': 3.7225536853442107,
                             'funding': 0.0,
                             'abs_weights': 152.9663312263571,
                             'abs_target_weights': 153.23408571841142,
                             'delisted_weight': 0.21655541555615646},
 'daily_inverse_vol_short_borrow': {'bars': 150,
                                    'rebalances': 150,
                                    'failures': 0,
                                    'optimizer_warnings': 0,
                                    'delistings': 0,
                                    'final_value': 912059.1625733665,
                                    'mid_value': 979055.9493504392,
                                    'returns_ramp': -8.268668946462512,
                                    'gross_returns_ramp': -3.814081509018309,
                                    'costs': 57482.90376567862,
                                    'turnover': 198.14496169044997,
                                    'unfilled': 0.0,
                                    'frozen': 7.902513163665275,
                                    'funding': -8690.115619175043,
                                    'abs_weights': 150.04909026857845,
                                    'abs_target_weights': 149.99999999999997,
                                    'delisted_weight': 0.0},
 'frozen_quarter_end': {'bars': 170,
                        'rebalances': 3,
                        'failures': 0,
                        'optimizer_warnings': 0,
                        'delistings': 0,
                        'final_value': 1013788.491429687,
                        'mid_value': 1021667.2003399043,
                        'returns_ramp': 2.4285906976120453,
                        'gross_returns_ramp': 2.5678552928760445,
                        'costs': 2924.429522795684,
                        'turnover': 2.9048241875323697,
                        'unfilled': 0.0,
                        'frozen': 30.388246941114346,
                        'funding': 0.0,
                        'abs_weights': 170.41029914283394,
                        'abs_target_weights': 170.40659754396174,
                        'delisted_weight': 0.0},
 'impact_every_third_bar': {'bars': 155,
                            'rebalances': 52,
                            'failures': 0,
                            'optimizer_warnings': 0,
                            'delistings': 0,
                            'final_value': 383037.57814698655,
                            'mid_value': 416698.3103361821,
                            'returns_ramp': -17.809027125174644,
                            'gross_returns_ramp': -0.8001737913653915,
                            'costs': 103263.92974931149,
                            'turnover': 84.4710232425124,
                            'unfilled': 0.0,
                            'frozen': 18.83231187175305,
                            'funding': 0.0,
                            'abs_weights': 210.33693954316644,
                            'abs_target_weights': 210.2905934412772,
                            'delisted_weight': 0.0},
 'perpetual_funding_column': {'bars': 160,
                              'rebalances': 24,
                              'failures': 0,
                              'optimizer_warnings': 0,
                              'delistings': 0,
                              'final_value': 870244.7795033355,
                              'mid_value': 955662.4432844796,
                              'returns_ramp': -11.515431604237072,
                              'gross_returns_ramp': -10.541401015852081,
                              'costs': 11969.26381403303,
                              'turnover': 31.794233625150724,
                              'unfilled': 0.0,
                              'frozen': 3.9438464324734137,
                              'funding': -1653.334438838046,
                              'abs_weights': 161.16856585670928,
                              'abs_target_weights': 160.88392586286503,
                              'delisted_weight': 0.0},
 'optimizer_failures': {'bars': 165,
                        'rebalances': 165,
                        'failures': 33,
                        'optimizer_warnings': 19,
                        'delistings': 2,
                        'final_value': 924100.4283731899,
                        'mid_value': 913234.6434552494,
                        'returns_ramp': 0.8652774010835529,
                        'gross_returns_ramp': 6.149727775433603,
                        'costs': 57306.708595782846,
                        'turnover': 101.41066211946742,
                        'unfilled': 0.0,
                        'frozen': 2.904047891014575,
                        'funding': 0.0,
                        'abs_weights': 164.73844927063843,
                        'abs_target_weights': 164.86970510115043,
                        'delisted_weight': 0.1815714063047481},
 'levered_wipeout': {'bars': 165,
                     'rebalances': 18,
                     'failures': 3,
                     'optimizer_warnings': 2,
                     'delistings': 0,
                     'final_value': 0.0,
                     'mid_value': 921880.5227529629,
                     'returns_ramp': -95.88887783963578,
                     'gross_returns_ramp': -124.91508667580256,
                     'costs': 30495.156998072296,
                     'turnover': 30.717990462586734,
                     'unfilled': 0.0,
                     'frozen': 0.0,
                     'funding': 0.0,
                     'abs_weights': 255.46428900236654,
                     'abs_target_weights': 258.2384067391915,
                     'delisted_weight': 0.0}}


@pytest.mark.parametrize("name", sorted(_scenarios()))
def test_bar_loop_reproduces_the_pandas_engine(name):
    got = _fingerprint(_scenarios()[name]())
    want = GOLDEN[name]
    assert set(got) == set(want)
    for key, expected in want.items():
        if isinstance(expected, int):
            assert got[key] == expected, key
        else:
            assert got[key] == pytest.approx(expected, rel=1e-9, abs=1e-9), key


def test_golden_scenarios_exercise_every_branch():
    """Guards the fingerprints themselves: together they must hit failures, write-offs, limits, funding and a wipeout."""
    assert GOLDEN["optimizer_failures"]["failures"] > 0 and GOLDEN["optimizer_failures"]["optimizer_warnings"] > 0
    assert GOLDEN["weekly_next_open_limits"]["delistings"] > 0 and GOLDEN["weekly_next_open_limits"]["unfilled"] > 0
    assert GOLDEN["frozen_quarter_end"]["frozen"] > 0
    assert GOLDEN["perpetual_funding_column"]["funding"] != 0.0 and GOLDEN["daily_inverse_vol_short_borrow"]["funding"] < 0.0
    assert GOLDEN["levered_wipeout"]["final_value"] == 0.0


# ---------------------------------------------------------------------------------------------------
# Engine internals against their pandas definitions
# ---------------------------------------------------------------------------------------------------
def test_engine_publishes_state_as_pandas_objects():
    eng = _scenarios()["weekly_next_open_limits"]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = eng.run_backtest()
    assert isinstance(eng.current_weights, pd.Series) and eng.current_weights.index.equals(eng.assets)
    assert np.array_equal(eng.current_weights.to_numpy(), res["weights"].iloc[-1].to_numpy())
    assert eng.market_value == res["account_value"].iloc[-1]
    assert eng.weights.shape == (len(eng.dates), len(eng.assets)) and eng.weights.iloc[0].isna().all()
    assert np.allclose(res["returns"], res["account_value"].pct_change().dropna())
    assert np.allclose(eng.gross_exposure, res["weights"].abs().sum(axis=1))


def test_strict_failure_leaves_the_partial_run_inspectable():
    df, _ = _panel(salt=61)
    eng = _engine(df, _FlakyOptimizer(15), None, "d", strict=True)
    with pytest.raises(RuntimeError, match="no solution on call 5"):
        eng.run_backtest()
    done = eng.account_value.dropna()
    assert len(done) == 5 and eng.results == {}  # the starting value plus four completed bars
    assert eng.market_value == done.iloc[-1]
    assert isinstance(eng.current_weights, pd.Series)
    assert np.array_equal(eng.current_weights.to_numpy(), eng.weights.dropna(how="all").iloc[-1].to_numpy())


def test_trade_limits_match_series_clip_even_with_bad_adv():
    df, _ = _panel(salt=81)
    eng = _engine(df, EqualWeighted(window_size=5), max_participation=0.05, min_trade_notional=40.0)
    assets = pd.Index([f"A{k}" for k in range(8)])
    current = pd.Series([0.10, 0.20, 0.00, -0.10, 0.05, 0.00, 0.30, 0.02], index=assets)
    target = pd.Series([0.30, 0.00, 0.25, 0.10, 0.05001, 0.40, 0.31, -0.20], index=assets)
    adv = pd.Series([1e5, 2e4, np.nan, 5e4, 1e6, 0.0, -3e4, 8e4], index=assets)
    mv = 250_000.0

    delta = target - current
    max_dw = (0.05 * adv / mv).where(adv.notna(), np.inf)
    ref = delta.clip(lower=-max_dw, upper=max_dw)
    ref = ref.where(~((ref.abs() * mv) < 40.0), 0.0)

    got, unfilled = eng._apply_trade_limits(target.to_numpy(), current.to_numpy(), adv.to_numpy(), mv)
    assert np.array_equal(got, (current + ref).to_numpy())
    assert unfilled == float((delta - ref).abs().sum())
    assert got[2] == target.iloc[2]  # no ADV data: trade is not capped
    assert got[5] == current.iloc[5]  # zero ADV: nothing can trade


def test_stale_streak_and_weekend_cache_match_their_slow_definitions():
    # Missing-price streaks: the engine's vectorised form against a per-column groupby
    df, _ = _panel(salt=91, delisted=(1, 2), missing=0.15)
    eng = _engine(df, EqualWeighted(window_size=5), None, "month_end", max_stale_bars=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = eng.run_backtest()
    px_na = eng.prices.isna()
    grp = (~px_na).cumsum()
    streak = pd.DataFrame({c: px_na[c].astype(int).groupby(grp[c]).cumsum() for c in px_na.columns})
    for _, row in res["delistings"].iterrows():
        prev_date = eng.dates[eng.dates.get_loc(row["date"]) - 1]
        assert streak.loc[prev_date, row["asset"]] > 4
    assert len(res["delistings"]) > 0

    # Month-end scheduling: one Rebalancer alternating between two calendars must not reuse a stale cache
    class _Cfg:
        rebal_freq = "month_end"
        optimizer = EqualWeighted(window_size=5)

    bdays = pd.bdate_range("2022-01-03", periods=260)
    alldays = pd.date_range("2022-01-01", periods=365)
    reb = Rebalancer(_Cfg())
    for dates in (bdays, alldays, bdays, pd.Index(list(alldays), dtype=object)):
        hits = [d for d in dates if reb.is_rebalance_day(d, dates)]
        fresh = [d for d in dates if Rebalancer(_Cfg()).is_rebalance_day(d, dates)]
        assert hits == fresh
        month_ends = pd.Series(dates, index=dates).groupby([dates.map(lambda d: d.year), dates.map(lambda d: d.month)]).max()
        assert set(hits) == set(pd.to_datetime(month_ends.to_numpy()))


# ---------------------------------------------------------------------------------------------------
# Cost models and optimizer helpers against the pandas expressions they replaced
# ---------------------------------------------------------------------------------------------------
def _weights(n=12, salt=5, dirty=True):
    assets = pd.Index([f"A{k:02d}" for k in range(n)])
    cw = pd.Series((_uniform((n,), salt) - 0.5) * 0.4, index=assets)
    tw = pd.Series((_uniform((n,), salt + 1) - 0.5) * 0.4, index=assets)
    tw.iloc[3] = cw.iloc[3]
    if dirty:
        cw.iloc[0], tw.iloc[1], tw.iloc[2] = np.nan, np.inf, -np.inf
    px = pd.Series(20.0 + 80.0 * _uniform((n,), salt + 2), index=assets, name=pd.Timestamp("2024-03-01"))
    px.iloc[4], px.iloc[5], px.iloc[6] = np.nan, 0.0, -2.0
    return cw, tw, px


def _clean(s):
    return s.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)


@pytest.mark.parametrize("misaligned", [False, True])
def test_cost_models_match_their_pandas_formulas(misaligned):
    cw, tw, px = _weights()
    if misaligned:
        tw = tw.iloc[::-1].iloc[:-2]
        tw.loc["ZZ"] = 0.07
    aligned = pd.concat([cw, tw], axis=1)
    idx = aligned.index
    pv = 37_500.0

    # FixedCommissionModel keeps infinities (as before), the other models drop them
    raw = aligned.fillna(0)
    with np.errstate(all="ignore"):
        ref = (raw.iloc[:, 1] - raw.iloc[:, 0]).abs().sum() * 0.001 * pv
        got = FixedCommissionModel(0.001).compute_cost(cw, tw, px, pv)
    assert got == ref or (np.isnan(got) and np.isnan(ref))

    turnover = (_clean(aligned.iloc[:, 1]) - _clean(aligned.iloc[:, 0])).abs()
    notional = turnover * pv
    p = px.reindex(idx).astype(float)
    shares = (notional / p.where(p > 0.0)).fillna(0.0)
    fee = np.minimum(np.maximum(np.maximum(0.0002 * notional, 0.005 * shares), 1.0), 0.01 * notional)
    model = PerTradeCommissionModel(min_fee=1.0, rate=0.0002, per_share=0.005, max_fee_rate=0.01)
    assert model.compute_cost(cw, tw, px, pv) == float(fee[notional > 1e-8].sum())

    spreads = pd.Series(0.0005 + 0.004 * _uniform((len(cw),), 9), index=cw.index)
    spreads.iloc[2], spreads.iloc[7] = np.inf, np.nan
    sp_ref = spreads.reindex(idx).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.001).clip(lower=0.0008, upper=0.003)
    model = SpreadCostModel(spreads=spreads, default_spread=0.001, commission_rate=0.0001, min_spread=0.0008, max_spread=0.003)
    with pytest.warns(RuntimeWarning, match="no spread data"):
        got = model.compute_cost(cw, tw, px, pv)
    assert got == float((turnover * (0.5 * sp_ref + 0.0001)).sum() * pv)

    w = _clean(tw)
    rates = pd.Series((_uniform((len(cw),), 10) - 0.3) * 0.001, index=cw.index)
    r = rates.reindex(w.index).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0002)
    assert FundingCostModel(rates=rates, default_rate=0.0002).compute_cost(tw, tw, px, pv) == float((w * r).sum() * pv)
    borrow = FundingCostModel(rates=rates, mode="short_borrow", default_rate=0.0002).compute_cost(tw, tw, px, pv)
    assert borrow == float(((-w).clip(lower=0.0) * r.clip(lower=0.0)).sum() * pv)

    vol = pd.Series(0.01 + 0.02 * _uniform((len(cw),), 11), index=cw.index)
    adv = pd.Series(1e4 * (1.0 + 9.0 * _uniform((len(cw),), 12)), index=cw.index)
    vol.iloc[5], adv.iloc[8] = np.nan, np.inf
    vol_ref = vol.reindex(idx).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.02).clip(lower=0.0)
    adv_ref = adv.reindex(idx).astype(float).replace([np.inf, -np.inf], np.nan).fillna(1e7).clip(lower=1.0)
    part = (notional / adv_ref).clip(upper=0.02)
    impact_ref = float((notional * (0.5 * vol_ref * np.power(part, 0.5) + 0.5 * 0.1 * vol_ref * part)).sum())
    model = SquareRootImpactModel(volatilities=vol, adv=adv, permanent_impact_coeff=0.1, max_participation=0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert model.compute_cost(cw, tw, px, pv) == impact_ref


def test_alignment_helpers_follow_pandas_semantics():
    cw, tw, _ = _weights()
    same = aligned_weight_arrays(cw, pd.Series(tw.to_numpy(), index=pd.Index(list(tw.index))))
    ref = pd.concat([cw, tw], axis=1).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    assert same[0].equals(ref.index)
    assert np.array_equal(same[1], ref.iloc[:, 0].to_numpy()) and np.array_equal(same[2], ref.iloc[:, 1].to_numpy())

    shuffled = tw.iloc[::-1].iloc[:-3]
    idx, old, new = aligned_weight_arrays(cw, shuffled, drop_inf=False)
    ref = pd.concat([cw, shuffled], axis=1).fillna(0)
    assert idx.equals(ref.index)
    assert np.array_equal(old, ref.iloc[:, 0].to_numpy()) and np.array_equal(new, ref.iloc[:, 1].to_numpy())

    v = pd.Series([-2.0, -0.5, 0.0, np.nan, 0.7, 3.0, np.inf])
    for lo, hi in ((0.0, None), (None, 1.0), (-1.0, 1.0)):
        assert np.array_equal(clip_values(v.to_numpy(), lower=lo, upper=hi), v.clip(lower=lo, upper=hi).to_numpy(), equal_nan=True)

    for values in ([0.1, np.nan, 0.3], [np.nan, np.nan], [], [np.inf, -np.inf, 1.0], [1e16, 1.0, -1e16]):
        with np.errstate(invalid="ignore"):
            got, want = skipna_sum(np.array(values, dtype=float)), float(pd.Series(values, dtype=float).sum())
        assert got == want or (np.isnan(got) and np.isnan(want))


def test_simple_optimizers_match_the_pandas_cleaning_chain():
    assets = [f"A{k}" for k in range(6)]
    dates = pd.bdate_range("2024-01-01", periods=8)
    rets = pd.DataFrame((_uniform((8, 6), 3) - 0.5) * 0.05, index=dates, columns=pd.Index(assets, name="ticker"))
    rets["A1"] = np.nan
    rets["A2"] = np.inf
    rets.iloc[:5, 3] = np.nan
    expected_assets = rets.astype(float).replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all").columns.tolist()
    assert expected_assets == ["A0", "A3", "A4", "A5"]

    for signals in (
        pd.Series([0.5, 1.0, -1.0, np.inf, np.nan, -0.25], index=rets.columns, name=dates[-1]),
        pd.Series([-0.25, 0.5, 9.0], index=["A5", "A0", "ZZ"]),
    ):
        ref_sig = signals.reindex(expected_assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        got_sig = PortfolioOptimizerBase._signals_on(signals, expected_assets)
        pd.testing.assert_series_equal(got_sig, ref_sig, check_exact=True)

        for opt in (EqualWeighted(window_size=8), SignalWeighted(window_size=8)):
            opt.fit(rets)
            assert opt.estimators["assets"] == expected_assets and opt.estimators["cov_matrix"] is None
            raw = ref_sig / len(expected_assets) if isinstance(opt, EqualWeighted) else ref_sig / ref_sig.abs().sum()
            pd.testing.assert_series_equal(opt.transform(signals), raw / raw.abs().sum(), check_exact=True, check_names=False)

    dirty = pd.Series([0.2, np.nan, np.inf, -np.inf, -0.1], index=list("abcde"), name="w", dtype=object)
    pd.testing.assert_series_equal(
        PortfolioOptimizerBase._finite_or_zero(dirty), dirty.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )


if __name__ == "__main__":
    import pprint

    pprint.pprint({name: _fingerprint(make()) for name, make in _scenarios().items()}, sort_dicts=False, width=110)
