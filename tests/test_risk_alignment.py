"""
Tests of factorlab.risk.alignment: the part of a forecast outside the risk factors, the test of the risk it
hides, and the wrapper that adds that risk to the covariance.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
from factorlab.risk import (
    ALIGNMENT_FACTOR,
    AlphaAlignedRiskModel,
    FactorRiskModel,
    alignment_test,
    evaluate_risk_model,
    simulate_factor_panel,
    unspanned_signal,
)

MODEL = dict(industry_col="industry", weight_col="mkt_cap")


@pytest.fixture(scope="module")
def s():
    panel, truth = simulate_factor_panel(n_dates=520, n_assets=100, n_industries=4, n_styles=3, seed=5, style_vol=0.004, ic=0.05)
    return SimpleNamespace(
        panel=panel,
        ret=panel["ret"].unstack(),
        full=FactorRiskModel(style_factors=["style0", "style1", "style2"], **MODEL).fit(panel),
        part=FactorRiskModel(style_factors=["style0", "style1"], **MODEL).fit(panel),     # style2 is left out
        missing=panel["style2"].unstack(),
        noise=panel["signal"].unstack(),
        groups=truth["industry"],
    )


def _pieces(model, date):
    B, F, d = model.factor_structure(date, None, on_missing="drop")
    return B, F, d, B.to_numpy(), F.to_numpy(), d.to_numpy()


# ---------------------------------------------------------------------------------------------------
# The projection
# ---------------------------------------------------------------------------------------------------
def test_unspanned_signal_is_the_weighted_regression_residual(s):
    date = s.ret.index[300]
    B, _, d, b, _, dv = _pieces(s.part, date)
    a = s.missing.loc[date].reindex(B.index)
    got, share = unspanned_signal(a, B, d)
    w = 1.0 / dv
    expected = a.to_numpy() - b @ np.linalg.lstsq(b * np.sqrt(w)[:, None], a.to_numpy() * np.sqrt(w), rcond=None)[0]
    np.testing.assert_allclose(got.to_numpy(), expected, atol=1e-10)
    np.testing.assert_allclose(b.T @ (got.to_numpy() / dv), 0.0, atol=1e-6 * float(np.abs(got / dv).sum()))
    assert share == pytest.approx(float((expected ** 2 / dv).sum() / (a.to_numpy() ** 2 / dv).sum()), rel=1e-9)
    # a combination of the factors has nothing left, a missing value counts as zero
    spanned, none = unspanned_signal(B @ np.arange(1.0, B.shape[1] + 1.0), B, d)
    assert none == pytest.approx(0.0, abs=1e-12) and np.allclose(spanned, 0.0)
    holes = a.copy()
    holes.iloc[:5] = np.nan
    pd.testing.assert_series_equal(unspanned_signal(holes, B, d)[0], unspanned_signal(holes.fillna(0.0), B, d)[0])


# ---------------------------------------------------------------------------------------------------
# The diagnostic
# ---------------------------------------------------------------------------------------------------
def test_a_signal_with_hidden_common_risk_is_found_and_others_are_not(s):
    signals = {"missing": s.missing, "noise": s.noise}
    part = alignment_test(s.part, signals, n_placebo=19)
    full = alignment_test(s.full, signals, n_placebo=19)
    assert part.loc["missing", "ratio"] > 1.8 and part.loc["missing", "low"] > 1.5
    assert part.loc["missing", "p_value"] == pytest.approx(0.05)          # above all 19 copies
    assert part.loc["missing", "placebo_max"] < 1.15
    for table, name in ((part, "noise"), (full, "missing"), (full, "noise")):
        assert 0.9 < table.loc[name, "ratio"] < 1.12
        assert table.loc[name, "ratio"] < 1.05 * table.loc[name, "placebo_max"]
    np.testing.assert_allclose(part["extra_variance"], part["ratio"] ** 2 - 1.0)
    assert part.loc["missing", "unspanned_share"] > 10.0 * full.loc["missing", "unspanned_share"]
    assert list(part.attrs["returns"].columns) == ["missing", "noise"]


def test_specific_and_total_returns_give_the_same_test(s):
    a = alignment_test(s.part, s.missing, n_placebo=3)
    b = alignment_test(s.part, s.missing, returns=s.ret, n_placebo=3)
    pd.testing.assert_frame_equal(a, b, rtol=1e-6)


# ---------------------------------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scores", [True, False])
def test_the_covariance_is_the_formula_of_the_docstring(s, scores):
    date = s.ret.index[400]
    B, F, d, b, f, dv = _pieces(s.part, date)
    base = s.part.covariance(date).to_numpy()
    a = s.missing.loc[date].reindex(B.index).to_numpy()
    if scores:
        a = a * np.sqrt(np.diag(base))
    m = np.linalg.pinv((b / dv[:, None]).T @ b)
    perp = a - b @ (m @ (b.T @ (a / dv)))
    for mode in ("alpha", "orthogonal"):
        model = AlphaAlignedRiskModel(s.part, s.missing, scores=scores, mode=mode)
        assert model.extra_variance_.loc[date] > 1.0
        k = 0.05 if mode == "orthogonal" else model.extra_variance_.loc[date]    # small enough for the exact formula
        model.extra_variance_.loc[date] = k
        if mode == "alpha":
            extra = np.outer(perp, perp) / float(perp @ (perp / dv))
        else:
            extra = np.diag(dv) - b @ m @ b.T
        got = model.covariance(date).to_numpy()
        np.testing.assert_allclose(got, base + k * extra, rtol=1e-7, atol=1e-12)
        # both charge the unspanned portfolio 1 + kappa times what the model charges it, and never less than the model
        x = perp / dv
        assert x @ got @ x == pytest.approx((1.0 + k) * (x @ base @ x), rel=1e-6)
        assert np.linalg.eigvalsh(got - base).min() > -1e-10 * np.trace(base)


def test_factor_risk_below_the_extra_variance_stops_at_zero(s):
    """A factor with next to no variance cannot give back kappa: the forecast stays above the exact formula."""
    date = s.ret.index[400]
    inner = s.part

    class Calm:
        dates_, assets_, ann_factor = inner.dates_, inner.assets_, inner.ann_factor
        specific_returns_ = inner.specific_returns_
        first_date = staticmethod(inner.first_date)

        @staticmethod
        def factor_structure(date, assets=None, on_missing="raise"):
            B, F, d = inner.factor_structure(date, assets, on_missing)
            return B, F * 1e-6, d

    model = AlphaAlignedRiskModel(Calm(), s.missing)
    B, F, d = model.factor_structure(date)
    assert np.linalg.eigvalsh(F.to_numpy()).min() > -1e-15
    b, dv = B.to_numpy(), inner.factor_structure(date)[2].to_numpy()
    base = b @ (inner.factor_covariance(date).to_numpy() * 1e-6) @ b.T + np.diag(dv)
    assert np.linalg.eigvalsh(model.covariance(date).to_numpy() - base).min() > -1e-10 * np.trace(base)


def test_optimized_portfolios_are_calibrated_again(s):
    """Realised over predicted risk of the portfolio the optimizer picks, day by day after the first year."""
    models = {
        "base": s.part,
        "alpha": AlphaAlignedRiskModel(s.part, s.missing, mode="alpha"),
        "orthogonal": AlphaAlignedRiskModel(s.part, s.missing),
    }
    ratio = {}
    for name, model in models.items():
        out = []
        for t in range(260, len(s.ret) - 1, 3):
            cov = model.covariance(s.ret.index[t], None, on_missing="drop")
            sd = np.sqrt(np.diag(s.part.covariance(s.ret.index[t], None, on_missing="drop")))
            x = np.linalg.solve(cov.to_numpy(), s.missing.iloc[t].reindex(cov.index).to_numpy() * sd)
            r = s.ret.iloc[t + 1].reindex(cov.index).to_numpy()
            out.append(float(x @ r) / np.sqrt(float(x @ cov.to_numpy() @ x)))
        ratio[name] = float(np.sqrt(np.mean(np.square(out))))
    assert ratio["base"] > 1.6
    assert 0.8 < ratio["alpha"] < 1.2 and 0.8 < ratio["orthogonal"] < 1.2


def test_a_complete_model_is_left_nearly_alone(s):
    model = AlphaAlignedRiskModel(s.full, s.noise)
    assert model.extra_variance_.iloc[-100:].max() < 0.25 < 2.0 < AlphaAlignedRiskModel(s.part, s.missing).extra_variance_.iloc[-1]
    before = evaluate_risk_model(s.full, s.ret, start=s.ret.index[300])
    after = evaluate_risk_model(model, s.ret, start=s.ret.index[300])
    assert set(after.index) <= set(before.index) and len(after) >= 3


def test_nothing_after_the_date_changes_the_forecast(s):
    cut = 380
    date = s.ret.index[cut]
    signals, returns = s.missing.copy(), s.ret.copy()
    signals.iloc[cut + 1:] = 99.0 * np.random.default_rng(0).standard_normal(signals.iloc[cut + 1:].shape)
    returns.iloc[cut + 1:] = 0.5
    for mode in ("alpha", "orthogonal"):
        a = AlphaAlignedRiskModel(s.part, s.missing, mode=mode, returns=s.ret)
        b = AlphaAlignedRiskModel(s.part, signals, mode=mode, returns=returns)
        pd.testing.assert_series_equal(a.extra_variance_.iloc[: cut + 1], b.extra_variance_.iloc[: cut + 1])
        pd.testing.assert_frame_equal(a.covariance(date), b.covariance(date))


def test_sparse_signals_hold_their_last_row_and_early_dates_use_the_model(s):
    monthly = s.missing.iloc[100::21]
    model = AlphaAlignedRiskModel(s.part, monthly, min_periods=40, mode="alpha")
    filled = AlphaAlignedRiskModel(s.part, monthly.reindex(s.missing.index).ffill(), min_periods=40, mode="alpha")
    pd.testing.assert_series_equal(model.extra_variance_, filled.extra_variance_)
    early = s.ret.index[max(int(s.part.dates_.get_loc(s.part.first_date())), 110)]
    pd.testing.assert_frame_equal(model.covariance(early), s.part.covariance(early))
    assert model.first_date() == s.part.first_date()
    before = s.missing.iloc[300:]                      # a date without any signal yet
    pd.testing.assert_frame_equal(
        AlphaAlignedRiskModel(s.part, before, mode="alpha").covariance(s.ret.index[290]), s.part.covariance(s.ret.index[290])
    )


def test_it_takes_the_place_of_the_model_in_the_optimizer(s):
    date = s.ret.index[450]
    window = s.ret.loc[:date].iloc[-5:]
    kwargs = dict(ic=0.05, benchmark="equal", tracking_error=0.04, max_weight=0.06, risk_aversion=1e-3, fully_invested=True)
    truth = np.cov(s.ret.iloc[260:].to_numpy(), rowvar=False)
    risk = {}
    for name, model in {
        "base": s.part,
        "alpha": AlphaAlignedRiskModel(s.part, s.missing, mode="alpha"),
        "orthogonal": AlphaAlignedRiskModel(s.part, s.missing),
    }.items():
        opt = ConstrainedMeanVarianceOptimizer(risk_model=model, **kwargs)
        w = opt.fit(window).transform(s.missing.loc[date])
        assert opt.diagnostics_["tracking_error"] == pytest.approx(0.04, rel=1e-3)
        x = w.reindex(s.ret.columns).fillna(0.0).to_numpy() - 1.0 / len(w)
        risk[name] = float(np.sqrt(x @ truth @ x * 252))
    assert risk["base"] > 0.055                                       # the model says 4%
    assert risk["alpha"] < 0.9 * risk["base"] and risk["orthogonal"] < 0.9 * risk["base"]
    # the extra column can be bounded like any other factor
    capped = ConstrainedMeanVarianceOptimizer(
        risk_model=AlphaAlignedRiskModel(s.part, s.missing, mode="alpha"), factor_bounds={ALIGNMENT_FACTOR: (None, 0.0)}, **kwargs
    )
    capped.fit(window).transform(s.missing.loc[date])
    assert capped.diagnostics_["factor_exposures"][ALIGNMENT_FACTOR] < 1e-6


def test_the_extra_variance_does_not_make_the_forecasts_larger(s):
    """``ic * volatility * score`` keeps the volatilities of the wrapped model, and the correction makes the portfolio smaller."""
    date = s.ret.index[450]
    window, score = s.ret.loc[:date].iloc[-5:], s.missing.loc[date]
    models = {
        "base": s.part,
        "alpha": AlphaAlignedRiskModel(s.part, s.missing, mode="alpha"),
        "orthogonal": AlphaAlignedRiskModel(s.part, s.missing),
    }
    assert models["orthogonal"].extra_variance_.loc[date] > 1.0
    vol = models["orthogonal"].score_volatility(date, on_missing="drop")
    B, F, d = s.part.factor_structure(date, None, on_missing="drop")
    np.testing.assert_allclose(vol["total"] ** 2, np.diag(s.part.covariance(date, None, on_missing="drop")), rtol=1e-10)
    np.testing.assert_allclose(vol["specific"] ** 2, d, rtol=1e-10)
    prev = pd.Series(1.0 / len(B), B.index)
    alphas, active, turnover = {}, {}, {}
    for name, model in models.items():
        costly = ConstrainedMeanVarianceOptimizer(
            risk_model=model, ic=0.03, benchmark="equal", fully_invested=True, risk_aversion=5.0, max_weight=0.1, buy_cost=0.01, sell_cost=0.01,
            holding_period=21, alpha_uncertainty=0.2,
        )
        w = costly.fit(window).transform(score, prev)
        alphas[name], turnover[name] = costly._solution["alpha"], costly.diagnostics_["turnover"]
        free = ConstrainedMeanVarianceOptimizer(
            risk_model=model, ic=0.03, benchmark="equal", fully_invested=True, risk_aversion=5.0, min_weight=-50.0, max_weight=50.0
        )
        active[name] = free.fit(window).transform(score) - 1.0 / len(w)
    np.testing.assert_allclose(alphas["alpha"], alphas["base"], rtol=1e-12)
    np.testing.assert_allclose(alphas["orthogonal"], alphas["base"], rtol=1e-12)
    assert turnover["orthogonal"] <= turnover["base"] + 1e-6 and turnover["alpha"] <= turnover["base"] + 1e-6
    # without limits the two modes choose nearly the same portfolio, smaller than the model's own
    size = {k: float(v.abs().sum()) for k, v in active.items()}
    assert size["orthogonal"] == pytest.approx(size["alpha"], rel=0.1) and size["orthogonal"] < 0.7 * size["base"]
    assert np.corrcoef(active["orthogonal"], active["alpha"])[0, 1] > 0.98


@pytest.mark.parametrize("inner", ["alpha", "orthogonal"])
@pytest.mark.parametrize("outer", ["alpha", "orthogonal"])
def test_a_wrapper_around_a_wrapper(s, inner, outer):
    date = s.ret.index[450]
    one = AlphaAlignedRiskModel(s.part, s.missing, mode=inner)
    two = AlphaAlignedRiskModel(one, s.noise, mode=outer)
    before, after = one.covariance(date), two.covariance(date)
    assert np.linalg.eigvalsh((after - before).to_numpy()).min() > -1e-10 * np.trace(before)
    B = two.factor_structure(date)[0]
    assert B.columns.is_unique and [c for c in B.columns if str(c).startswith(ALIGNMENT_FACTOR)] == [
        ALIGNMENT_FACTOR, f"{ALIGNMENT_FACTOR}_2"][: (inner == "alpha") + (outer == "alpha")]
    pd.testing.assert_frame_equal(two.score_volatility(date), one.score_volatility(date))


def test_the_last_portfolio_is_formed_on_the_end_date(s):
    d = s.ret.index
    returns = alignment_test(s.part, s.missing, start=d[200], end=d[300], n_placebo=1).attrs["returns"]
    held = returns["signal"].dropna().index
    assert (held[0], held[-1]) == (d[201], d[301])                         # returns are dated on the day they are earned
    last = alignment_test(s.part, s.missing, start=d[-80], end=d[-1], n_placebo=1).attrs["returns"]["signal"].dropna()
    assert last.index[-1] == d[-1]


def test_wrong_arguments_are_refused(s):
    with pytest.raises(TypeError, match="fitted FactorRiskModel"):
        alignment_test(object(), s.missing)
    with pytest.raises(TypeError, match="wide DataFrame"):
        AlphaAlignedRiskModel(s.part, s.missing.iloc[0])
    with pytest.raises(ValueError, match="mode"):
        AlphaAlignedRiskModel(s.part, s.missing, mode="both")
    with pytest.raises(ValueError, match="half_life"):
        AlphaAlignedRiskModel(s.part, s.missing, half_life=0)
    with pytest.raises(ValueError, match="at least 60"):
        alignment_test(s.part, s.missing, start=s.ret.index[-30])
    with pytest.raises(ValueError, match="duplicated"):
        alignment_test(s.part, pd.concat([s.missing, s.missing]))
    with pytest.raises(ValueError, match="asset labels"):                  # it would correct nothing
        AlphaAlignedRiskModel(s.part, s.missing.rename(columns=lambda c: f"{c} US"))
    inner = s.part                                                         # the interface the docstring asks for is enough

    class Plain:
        dates_, specific_returns_, ann_factor = inner.dates_, inner.specific_returns_, inner.ann_factor
        first_date, factor_structure = staticmethod(inner.first_date), staticmethod(inner.factor_structure)

    pd.testing.assert_series_equal(AlphaAlignedRiskModel(Plain(), s.missing).extra_variance_, AlphaAlignedRiskModel(inner, s.missing).extra_variance_)
    with pytest.warns(RuntimeWarning, match="changes nothing"):
        AlphaAlignedRiskModel(s.part, s.missing.iloc[-50:])
    long = s.missing.stack()
    long.index = long.index.set_names(["date", "asset"])
    pd.testing.assert_series_equal(
        AlphaAlignedRiskModel(s.part, long).extra_variance_, AlphaAlignedRiskModel(s.part, s.missing).extra_variance_
    )
