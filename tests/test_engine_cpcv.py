"""Tests for strategy-level Combinatorial Purged Cross-Validation (BacktestEngine.run_cpcv)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from factorlab.backtesting import BacktestEngine, CPCVResult
from factorlab.backtesting.cpcv import PrecomputedPipeline, label_horizon, max_rebalance_gap
from factorlab.core.base_transform import BaseTransform
from factorlab.core.pipeline import Pipeline
from factorlab.learning.sklearn_wrapper import SKLearnWrapper
from factorlab.portfolio.cost_models import FixedCommissionModel
from factorlab.portfolio.optimization.equal_weighted import EqualWeighted
from factorlab.research import TrialRegistry
from factorlab.strategy.strategy import Strategy
from factorlab.targets import ForwardReturns, TripleBarrierLabels

# Every fit() of the learned test transforms appends the frame it was given (deep copies share this list)
_FIT_LOG = []


class _MeanSignal(BaseTransform):
    """Learned transform: signal = sign of each asset's mean return over the rows seen in fit()."""

    is_stateful = True

    def __init__(self, tag="mean"):
        super().__init__(name="MeanSignal")
        self.tag = tag

    def fit(self, X, y=None):
        _FIT_LOG.append((self.tag, X.copy()))
        self.mu_ = X["ret"].groupby(level=1).mean()
        self._is_fitted = True
        return self

    def transform(self, X):
        out = X.copy()
        out["signal"] = np.sign(self.mu_.reindex(out.index.get_level_values(1)).to_numpy())
        return out


class _RollMean(BaseTransform):
    """Causal 5-bar rolling mean of `ret` per asset. Learns nothing."""

    is_stateful = False

    def __init__(self, window_size=5):
        super().__init__(name="RollMean")
        self.window_size = window_size

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        out = X.copy()
        wide = out["ret"].unstack().sort_index().rolling(self.window_size).mean()
        out["mom"] = wide.stack(future_stack=True).reindex(out.index)
        return out


class _PassThrough(BaseTransform):
    is_stateful = False

    def __init__(self):
        super().__init__(name="PassThrough")

    def fit(self, X, y=None):
        self._is_fitted = True
        return self

    def transform(self, X):
        return X


def _panel(n=120, n_assets=4, beta=0.0, n_feat=0, seed=0, vol=0.01):
    """Returns at t are `beta * vol * f0[t-1] + noise`; the other features are pure noise."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n)
    tickers = [f"A{i:02d}" for i in range(n_assets)]
    feats = rng.normal(size=(n, n_assets, max(n_feat, 1)))
    ret = rng.normal(0.0, vol, size=(n, n_assets))
    ret[1:] += beta * vol * feats[:-1, :, 0]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    df = pd.DataFrame({"close": (100.0 * np.cumprod(1.0 + ret, axis=0)).ravel(), "ret": ret.ravel()}, index=idx)
    for k in range(n_feat):
        df[f"f{k}"] = feats[:, :, k].ravel()
    return df


def _engine(df, pipe, window=10, rebal_freq="d", cost_model=None, **kw):
    opt = EqualWeighted()
    opt.window_size = window
    strat = Strategy(kw.pop("name", "cv"), pipe, opt, cost_model=cost_model, rebal_freq=rebal_freq)
    return BacktestEngine(strat, df, verbose=False, ann_factor=252, **kw)


def _ml_pipe(model, n_feat, horizon=1):
    feats = [f"f{k}" for k in range(n_feat)]
    return Pipeline(
        [
            ("target", ForwardReturns(input_col="close", horizon=horizon, ret_type="simple", output_col="fwd")),
            ("model", SKLearnWrapper(model, feats, "fwd", output_col="signal", horizon=horizon)),
        ]
    )


def _dates(df):
    return df.index.get_level_values(0).unique().sort_values()


def test_cpcv_builds_complete_out_of_sample_paths():
    df = _panel()
    eng = _engine(df, _MeanSignal())
    res = eng.run_cpcv(n_splits=6, n_test_splits=2)
    dates = _dates(df)

    assert isinstance(res, CPCVResult) and eng.cpcv_ is res
    assert res.config["n_fits"] == 15 and res.config["n_paths"] == 5 and res.n_paths == 5
    assert res.config["fitted"] is True
    # Every path is a full backtest over the same trading dates as run_backtest()
    assert res.paths.index.equals(dates[10:]) and res.paths.notna().all().all()
    for frame in (res.gross_paths, res.turnover, res.costs):
        assert frame.shape == res.paths.shape
    # Each path takes every group once, each (split, group) pair is used by exactly one path
    pairs = [pair for path in res.assignments.values() for pair in path]
    assert len(pairs) == len(set(pairs)) == 30
    for path in res.assignments.values():
        assert [g for _, g in path] == list(range(6))
        for split_id, gid in path:
            assert gid in res.splits.loc[split_id, "test_groups"]
    assert list(res.splits["n_test"]) == [40] * 15
    assert (res.splits["n_train"] + res.splits["n_test"] + res.splits["n_excluded"] == len(dates)).all()
    assert res.groups.value_counts().sort_index().tolist() == [20] * 6
    assert set(res.path_stats.columns) >= {"sharpe", "gross_sharpe", "ann_return", "ann_vol", "max_drawdown", "psr"}
    assert np.isclose(res.summary()["sharpe_mean"], res.sharpe.mean())
    assert "5 path(s) from 15 fit(s)" in repr(res)
    # run_backtest() state is left alone
    assert eng.results == {} and eng.trial_id_ is None


def test_cpcv_never_fits_on_test_purged_or_embargoed_dates():
    df = _panel(n=180)
    dates = _dates(df)
    _FIT_LOG.clear()
    res = _engine(df, _MeanSignal(), rebal_freq="w", signal_lag=1).run_cpcv(n_splits=6, n_test_splits=2, embargo_pct=0.02)
    purge, embargo = res.config["purge_bars"], res.config["embargo_bars"]
    assert purge == 1 + 1 + 4 and embargo == 4  # label horizon 1 + signal lag 1 + (weekly holding period 5 - 1)
    assert len(_FIT_LOG) == 15

    for split_id, (_, fit_frame) in enumerate(_FIT_LOG):
        fit_pos = set(dates.get_indexer(fit_frame.index.get_level_values(0).unique()))
        train_dates, test_dates = res.split_dates(split_id)
        assert fit_pos == set(dates.get_indexer(train_dates))
        assert fit_pos.isdisjoint(dates.get_indexer(test_dates))
        for gid in res.splits.loc[split_id, "test_groups"]:
            pos = np.flatnonzero(res.groups.to_numpy() == gid)
            blocked = set(range(pos[0] - purge, pos[-1] + purge + embargo + 1))
            assert fit_pos.isdisjoint(blocked)
        # Outside the blocked zones nothing else is thrown away
        assert len(fit_pos) == res.splits.loc[split_id, "n_train"] > 0.5 * 120


def test_signals_of_a_group_do_not_depend_on_that_groups_data():
    df = _panel(n=120, seed=3)
    dates = _dates(df)
    base = _engine(df, _MeanSignal()).run_cpcv(keep_results=True)
    gid = 2
    in_group = np.isin(df.index.get_level_values(0), base.groups.index[base.groups == gid])
    df_mut = df.copy()
    # A drift inside the group that flips the sign of the mean return for every model trained on it
    df_mut.loc[in_group, "ret"] = np.where(df.loc[in_group, "ret"].groupby(level=1).transform("mean") > 0, -0.5, 0.5)
    mut = _engine(df_mut, _MeanSignal()).run_cpcv(keep_results=True)

    group_dates = dates[base.groups.to_numpy() == gid]
    changed_elsewhere = False
    for pid in base.path_results:
        s0, s1 = base.path_results[pid]["signals"], mut.path_results[pid]["signals"]
        pd.testing.assert_frame_equal(s0.loc[group_dates], s1.loc[group_dates])
        changed_elsewhere |= not s0.drop(group_dates).equals(s1.drop(group_dates))
    assert changed_elsewhere  # the mutation does reach the models that trained on the group


def test_cpcv_removes_in_sample_optimism_of_an_overfit_model():
    n_feat = 6
    df = _panel(n=260, n_assets=8, beta=0.0, n_feat=n_feat, seed=11)
    pipe = _ml_pipe(KNeighborsRegressor(n_neighbors=1), n_feat)

    # In sample a 1-nearest-neighbour model returns the label itself
    in_sample = pipe.fit(df).transform(df)
    eng_is = _engine(df, PrecomputedPipeline(in_sample), window=20)
    eng_is.run_backtest()
    assert eng_is.get_summary()["sharpe_ratio"] > 10.0

    res = _engine(df, _ml_pipe(KNeighborsRegressor(n_neighbors=1), n_feat), window=20).run_cpcv()
    assert res.sharpe.abs().max() < 3.0 and abs(res.summary()["sharpe_mean"]) < 2.0


def test_cpcv_finds_a_planted_signal_on_every_path():
    n_feat = 4
    df = _panel(n=260, n_assets=8, beta=0.15, n_feat=n_feat, seed=5)
    res = _engine(df, _ml_pipe(Ridge(alpha=1.0), n_feat), window=20).run_cpcv()
    assert (res.sharpe > 2.0).all() and res.summary()["share_sharpe_le_0"] == 0.0
    assert (res.path_stats["psr"] > 0.95).all()


def test_default_purge_covers_label_horizon_signal_lag_and_holding_period():
    df = _panel(n=200, n_feat=2)
    dates = _dates(df)
    eng = _engine(df, _ml_pipe(Ridge(), 2, horizon=5), rebal_freq="w", signal_lag=1)
    assert label_horizon(eng.config.data_pipeline) == 5
    assert max_rebalance_gap(eng.config, dates) == 5
    res = eng.run_cpcv(n_splits=5, n_test_splits=2)
    assert res.config["purge_bars"] == 5 + 1 + 4
    assert res.config["label_horizon"] == 5 and res.config["rebalance_gap"] == 5 and res.config["signal_lag"] == 1
    assert _engine(df, _ml_pipe(Ridge(), 2, horizon=5)).run_cpcv(n_splits=4, purge_bars=3).config["purge_bars"] == 3

    # Label horizons are also read from target steps when the learner does not declare one
    assert label_horizon(Pipeline([("t", ForwardReturns(horizon=7)), ("m", _MeanSignal())])) == 7
    assert label_horizon(Pipeline([("t", TripleBarrierLabels(max_holding=12)), ("m", _MeanSignal())])) == 12
    assert label_horizon(_MeanSignal()) == 0
    month_end = _engine(_panel(n=130), _MeanSignal(), rebal_freq="month_end")
    assert 20 <= max_rebalance_gap(month_end.config, _dates(month_end.data)) <= 23


def test_stateless_leading_steps_are_computed_on_the_full_sample():
    df = _panel(n=120, seed=2)
    full = _RollMean().fit(df).transform(df)
    _FIT_LOG.clear()
    pipe = Pipeline([("mom", _RollMean()), ("learn", _MeanSignal())])
    _engine(df, pipe).run_cpcv(n_splits=4, n_test_splits=2)
    assert len(_FIT_LOG) == 6
    for _, fit_frame in _FIT_LOG:
        # Rolling features next to a removed test group are the full-sample values, not windows across the gap
        pd.testing.assert_series_equal(fit_frame["mom"], full["mom"].reindex(fit_frame.index))

    sandwiched = Pipeline([("first", _MeanSignal("first")), ("mom", _RollMean()), ("second", _MeanSignal("second"))])
    with pytest.warns(RuntimeWarning, match="between fitted pipeline steps"):
        _engine(df, sandwiched).run_cpcv(n_splits=4, n_test_splits=2)


def test_pipeline_without_fitted_steps_returns_the_single_backtest_path():
    df = _panel()
    df["signal"] = 1.0
    reg = TrialRegistry()
    eng = _engine(df, _PassThrough(), registry=reg)
    with pytest.warns(RuntimeWarning, match="no fitted steps"):
        res = eng.run_cpcv()
    assert res.n_paths == 1 and res.config["fitted"] is False and res.config["n_fits"] == 0
    pd.testing.assert_series_equal(res.paths[0], eng.results["returns"], check_names=False)
    # Logged once, as the plain backtest it is
    assert len(reg) == 1 and res.trial_ids == [eng.trial_id_]
    eng.run_backtest()
    assert len(reg) == 1 and reg.log_cpcv(res) == eng.trial_id_ and reg.trials.loc[eng.trial_id_, "tags"] == []
    quiet = TrialRegistry()
    with pytest.warns(RuntimeWarning, match="no fitted steps"):
        assert _engine(df, _PassThrough(), registry=quiet).run_cpcv(log=None).trial_ids == [] and len(quiet) == 0
    with pytest.raises(ValueError, match="no train/test splits"):
        res.split_dates(0)


def test_cpcv_logs_one_trial_per_configuration_to_the_registry():
    df = _panel(n=120, n_feat=3, beta=0.1, seed=4)
    reg = TrialRegistry()

    def run(alpha, **kw):
        eng = _engine(df, _ml_pipe(Ridge(alpha=alpha), 3), registry=reg, trial_params={"alpha": alpha}, name="ridge")
        return eng.run_cpcv(**{"n_splits": 4, "n_test_splits": 2, **kw})

    res = run(1.0)
    assert len(reg) == 1 and len(res.trial_ids) == 1
    tid = res.trial_ids[0]
    # The logged series is one real path: the one with the median Sharpe ratio
    rep = res.representative_path
    assert res.sharpe[rep] == res.sharpe.median()
    pd.testing.assert_series_equal(reg.returns_matrix()[tid], res.paths[rep], check_names=False, check_freq=False)
    row = reg.trials.loc[tid]
    assert row["name"] == "ridge" and row["tags"] == ["cpcv"]
    assert row["params"]["alpha"] == 1.0 and row["params"]["cpcv"]["n_splits"] == 4
    assert "refit_every" not in row["params"]["backtest"]["engine"]
    # Random per-object ids of Target / Feature steps must not make every re-run a new trial
    assert "target_id" not in str(row["params"]) and "feature_id" not in str(row["params"])
    assert np.isclose(row["sharpe"], res.sharpe[rep])

    assert run(1.0).trial_ids == [tid] and len(reg) == 1 and reg.trials.loc[tid, "runs"] == 2  # same configuration
    assert run(50.0).trial_ids != [tid] and len(reg) == 2  # another model setting
    assert run(1.0, n_splits=5).trial_ids != [tid] and len(reg) == 3  # another cross-validation setting
    assert run(1.0, log=None).trial_ids == [] and len(reg) == 3

    table = reg.summary(n_boot=50)
    assert {"sharpe", "psr", "dsr"} <= set(table.columns) and len(table) == 3
    assert table.attrs["n_trials"] == 3

    every = run(1.0, log="all")
    assert len(every.trial_ids) == 3 and len(reg) == 6
    assert reg.trials.loc[every.trial_ids[0], "name"] == "ridge [path 0]"
    with pytest.raises(ValueError, match="which"):
        reg.log_cpcv(res, which="mean")
    with pytest.raises(ValueError, match="CPCVResult"):
        reg.log_cpcv(object())

    # Manual logging without an engine registry gives the same trial
    plain = _engine(df, _ml_pipe(Ridge(alpha=1.0), 3), name="ridge").run_cpcv(n_splits=4, n_test_splits=2)
    assert plain.trial_ids == [] and reg.log_cpcv(plain, params={"alpha": 1.0}) == tid


def test_path_simulations_use_the_engine_execution_options():
    df = _panel(n=140, n_feat=2, beta=0.1, seed=8)
    cost = FixedCommissionModel(rate=0.001)
    eng = _engine(df, _ml_pipe(Ridge(), 2), cost_model=cost, signal_lag=1, min_trade_notional=100.0, initial_capital=50_000.0)
    res = eng.run_cpcv(n_splits=4, n_test_splits=2, keep_results=True)
    assert (res.costs.sum() > 0).all() and (res.paths.sum() < res.gross_paths.sum()).all()
    assert (res.path_stats["sharpe"] < res.path_stats["gross_sharpe"]).all()

    # A path equals an ordinary engine run on its stitched signals with the same options
    pid = res.representative_path
    sig = res.path_results[pid]["signals"]
    frame = df.copy()
    frame["signal"] = sig.stack(future_stack=True).reindex(frame.index)
    ref = _engine(frame, PrecomputedPipeline(frame), cost_model=FixedCommissionModel(rate=0.001), signal_lag=1,
                  min_trade_notional=100.0, initial_capital=50_000.0)
    pd.testing.assert_series_equal(ref.run_backtest()["returns"], res.paths[pid], check_names=False)
    assert set(res.path_results[pid]) >= {"weights", "target_weights", "account_value", "signals"}


def test_parallel_cpcv_matches_sequential():
    df = _panel(n=120, n_feat=2, beta=0.1, seed=6)
    seq = _engine(df, _ml_pipe(Ridge(), 2)).run_cpcv(n_splits=4, n_test_splits=2)
    par = _engine(df, _ml_pipe(Ridge(), 2)).run_cpcv(n_splits=4, n_test_splits=2, n_jobs=2)
    pd.testing.assert_frame_equal(seq.paths, par.paths)
    pd.testing.assert_frame_equal(seq.path_stats, par.path_stats)


class _FailsOnce(EqualWeighted):
    def fit(self, returns, **kwargs):
        self._calls = getattr(self, "_calls", 0) + 1
        if self._calls == 3:
            raise RuntimeError("solver exploded")
        return super().fit(returns)


def test_path_warnings_are_reported_once_and_strict_mode_raises():
    df = _panel(n=100)

    def engine(**kw):
        opt = _FailsOnce()
        opt.window_size = 10
        return BacktestEngine(Strategy("cv", _MeanSignal(), opt), df, verbose=False, ann_factor=252, **kw)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = engine().run_cpcv(n_splits=4, n_test_splits=2)
    msgs = [str(w.message) for w in caught if "rebalances failed" in str(w.message)]
    # Every path starts from a fresh copy of the optimizer, so each one fails the same way
    assert len(msgs) == 1 and msgs[0].startswith("run_cpcv (3 of 3 paths)")
    assert res.n_paths == 3
    with pytest.raises(RuntimeError, match="solver exploded"):
        engine(strict=True).run_cpcv(n_splits=4, n_test_splits=2)


class _SingleAssetMean(BaseTransform):
    is_stateful = True

    def __init__(self):
        super().__init__(name="SingleAssetMean")

    def fit(self, X, y=None):
        self.mu_ = float(X["ret"].mean())
        self._is_fitted = True
        return self

    def transform(self, X):
        out = X.copy()
        out["signal"] = np.sign(self.mu_) if self.mu_ != 0.0 else 1.0
        return out


def test_cpcv_runs_on_a_single_asset_frame():
    df = _panel(n=100, n_assets=1, seed=9).droplevel(1)
    res = _engine(df, _SingleAssetMean()).run_cpcv(n_splits=4, n_test_splits=2)
    assert res.paths.shape == (90, 3) and res.paths.notna().all().all()


class _BrokenFit(_MeanSignal):
    def fit(self, X, y=None):
        raise KeyError("missing column")


def test_cpcv_rejects_invalid_settings_and_reports_failed_fits():
    df = _panel(n=100)
    eng = _engine(df, _MeanSignal())
    for bad in (dict(n_splits=4, n_test_splits=4), dict(n_splits=1), dict(embargo_pct=0.6), dict(log="mean"),
                dict(purge_bars=-1), dict(n_jobs=0)):
        with pytest.raises(ValueError):
            eng.run_cpcv(**bad)
    with pytest.raises(ValueError, match="training dates left"):
        eng.run_cpcv(n_splits=3, n_test_splits=2, purge_bars=40)
    with pytest.warns(RuntimeWarning, match="more than half of the training data"):
        eng.run_cpcv(n_splits=5, n_test_splits=2, purge_bars=12, embargo_pct=0.0)
    with pytest.raises(RuntimeError, match="failed on split 0"):
        _engine(df, _BrokenFit()).run_cpcv(n_splits=4, n_test_splits=2)
    with pytest.raises(ValueError, match="Insufficient history"):
        _engine(_panel(n=8), _MeanSignal()).run_cpcv(n_splits=4)


def test_fingerprint_ignores_random_ids_of_factor_and_target_steps():
    from factorlab.factors.library.trend import PriceMomentum
    from factorlab.research import describe_backtest

    def fingerprint():
        pipe = Pipeline([("mom", PriceMomentum(window_size=5)), ("target", ForwardReturns(horizon=1))])
        return describe_backtest(_engine(_panel(n=30), pipe))

    first, second = fingerprint(), fingerprint()  # new objects, same configuration
    assert first == second
    assert "feature_id" not in str(first) and "target_id" not in str(first) and "transform_id" not in str(first)
    assert first["pipeline"][0][1]["window_size"] == 5
