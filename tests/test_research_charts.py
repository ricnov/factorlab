"""The research charts render headless on realistic inputs and refuse inputs they cannot draw honestly."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import factorlab.visualization as viz
from factorlab.visualization import research as charts


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2023-01-02", periods=520)
    data = rng.normal(0.0004, 0.01, (len(dates), 4))
    return pd.DataFrame(data, index=dates, columns=["Momentum", "Value", "Low risk", "SPY"])


def _rendered(fig) -> None:
    """Drawing is where a layout or data problem shows up."""
    fig.canvas.draw()
    assert fig.get_axes()


def test_every_chart_is_exported():
    for name in charts.__all__:
        if name.startswith("plot_"):
            assert getattr(viz, name) is getattr(charts, name)
            assert name in viz.__all__


def test_drawdown_one_and_many_series(returns):
    fig, ax = charts.plot_drawdown(returns)
    _rendered(fig)
    assert len(ax.get_lines()) >= returns.shape[1]
    assert ax.get_ylim()[1] == 0.0 and ax.get_ylim()[0] < 0.0

    fig, ax = charts.plot_drawdown(returns["Momentum"])
    _rendered(fig)
    worst = float(((1 + returns["Momentum"]).cumprod() / (1 + returns["Momentum"]).cumprod().cummax() - 1).min())
    assert any(f"{worst:.1%}" in text.get_text() for text in ax.texts)


def test_more_series_than_colours_is_refused(returns):
    wide = pd.concat([returns, returns.add_suffix(" B"), returns.add_suffix(" C")], axis=1)
    assert wide.shape[1] > len(charts.PALETTE)
    with pytest.raises(ValueError, match="colours that stay distinguishable"):
        charts.plot_drawdown(wide)
    with pytest.raises(ValueError, match="colours that stay distinguishable"):
        charts.plot_rolling_sharpe(wide)


def test_rolling_sharpe_matches_a_direct_calculation(returns):
    fig, ax = charts.plot_rolling_sharpe(returns[["Momentum", "SPY"]], window=126)
    _rendered(fig)
    line = ax.get_lines()[0]
    expected = (returns["Momentum"].rolling(126).mean() / returns["Momentum"].rolling(126).std() * np.sqrt(252)).dropna()
    assert np.allclose(np.asarray(line.get_ydata(), dtype=float)[-5:], expected.to_numpy()[-5:])


def test_return_distribution_marks_var_and_expected_shortfall(returns):
    fig, ax = charts.plot_return_distribution(returns["Momentum"], alpha=0.05)
    _rendered(fig)
    var = float(returns["Momentum"].quantile(0.05))
    labels = " ".join(text.get_text() for text in ax.texts)
    assert f"{var:.2%}" in labels and "Expected shortfall" in labels
    with pytest.raises(ValueError, match="no values"):
        charts.plot_return_distribution(pd.Series([np.nan, np.nan]))


def test_ic_series_and_decay():
    rng = np.random.default_rng(1)
    ic = pd.Series(rng.normal(0.03, 0.12, 400), index=pd.bdate_range("2024-01-01", periods=400), name="mom_126_21")
    fig, axes = charts.plot_ic_series(ic)
    _rendered(fig)
    assert len(axes) == 2

    decay = pd.DataFrame(
        {"mean_ic": [0.01, 0.02, 0.03], "lower": [-0.01, 0.0, 0.01], "upper": [0.03, 0.04, 0.05]}, index=[1, 5, 21]
    )
    fig, ax = charts.plot_ic_decay(decay)
    _rendered(fig)
    assert [int(t) for t in ax.get_xticks()] == [1, 5, 21]
    low, high = ax.get_ylim()
    assert low < -0.01 and high > 0.05  # the band is fully inside the plot

    fig, ax = charts.plot_ic_decay(pd.DataFrame({"a": [0.01, 0.02], "b": [0.0, 0.01]}, index=[1, 5]))
    _rendered(fig)


def test_quantile_returns(returns):
    quantiles = pd.DataFrame({f"Q{i + 1}": returns["SPY"] * (0.8 + 0.1 * i) for i in range(5)})
    fig, axes = charts.plot_quantile_returns(quantiles)
    _rendered(fig)
    assert len(axes) == 2
    with pytest.raises(ValueError, match="at least two"):
        charts.plot_quantile_returns(quantiles[["Q1"]])
    with pytest.raises(ValueError, match="At most"):
        charts.plot_quantile_returns(pd.concat([quantiles, quantiles.add_suffix("b"), quantiles.add_suffix("c")], axis=1))


def test_factor_evidence_highlights_only_the_flagged_factors():
    table = pd.DataFrame(
        {"t_stat": [4.1, 2.3, -0.4, -2.6, np.nan], "significant": [True, False, False, False, False]},
        index=["momentum", "value", "carry", "reversal", "empty"],
    )
    fig, ax = charts.plot_factor_evidence(table)
    _rendered(fig)
    bars = [patch for patch in ax.patches if patch.get_width() != 0]
    assert len(bars) == 4  # the factor without a statistic is left out
    highlighted = [patch for patch in bars if matplotlib.colors.to_hex(patch.get_facecolor()) == charts.PALETTE[0]]
    assert len(highlighted) == 1 and highlighted[0].get_width() == pytest.approx(4.1)
    # A factor above the single-test line but not flagged stays grey: the flag, not the line, decides.
    assert "1 of 4" in fig.texts[1].get_text()
    with pytest.raises(ValueError, match="no 't_stat' column"):
        charts.plot_factor_evidence(table.rename(columns={"t_stat": "t"}))

    fig, ax = charts.plot_factor_evidence(table.drop(columns="significant"), threshold=None)
    _rendered(fig)


def test_signal_heatmap_and_changes():
    rng = np.random.default_rng(2)
    names = [f"S{i:02d}" for i in range(15)]
    scores = pd.DataFrame(rng.normal(0, 1, (15, 4)), index=names, columns=["momentum", "value", "quality", "composite"])
    fig, ax = charts.plot_signal_heatmap(scores, sort_by="composite")
    _rendered(fig)
    order = [label.get_text() for label in ax.get_yticklabels()]
    assert order[0] == scores["composite"].idxmax()
    with pytest.raises(ValueError, match="empty"):
        charts.plot_signal_heatmap(scores.iloc[:0])

    previous, current = scores["composite"], scores["composite"] + rng.normal(0, 0.5, 15)
    fig, ax = charts.plot_signal_changes(previous, current, top=5)
    _rendered(fig)
    assert len(ax.get_yticklabels()) == 5
    with pytest.raises(ValueError, match="share no asset"):
        charts.plot_signal_changes(previous, current.rename(index=lambda name: name + "x"))


def test_weights_history_folds_small_holdings_into_other(returns):
    rng = np.random.default_rng(3)
    weights = pd.DataFrame(rng.random((120, 12)), index=returns.index[:120], columns=[f"S{i:02d}" for i in range(12)])
    weights = weights.div(weights.sum(axis=1), axis=0)
    fig, ax = charts.plot_weights_history(weights, top=7)
    _rendered(fig)
    labels = [text.get_text() for text in fig.legends[0].get_texts()] if fig.legends else [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Other" in labels and len(labels) == 8

    long_short = weights.copy()
    long_short.iloc[:, 6:] *= -1
    fig, ax = charts.plot_weights_history(long_short)
    _rendered(fig)
    assert ax.get_ylim()[0] < 0 < ax.get_ylim()[1]
    with pytest.raises(ValueError, match="empty"):
        charts.plot_weights_history(weights.iloc[:0])


def test_risk_contributions_and_correlation(returns):
    contributions = pd.Series([0.4, 0.3, 0.2, 0.1], index=list("ABCD"))
    fig, ax = charts.plot_risk_contributions(contributions)
    _rendered(fig)
    assert any("40.0%" in text.get_text() for text in ax.texts)
    with pytest.raises(ValueError, match="sums to zero"):
        charts.plot_risk_contributions(pd.Series([0.0, 0.0], index=["A", "B"]))

    corr = returns.corr()
    fig, ax = charts.plot_correlation_matrix(corr)
    _rendered(fig)
    assert sorted(label.get_text() for label in ax.get_yticklabels()) == sorted(corr.index)
    fig, ax = charts.plot_correlation_matrix(corr, cluster=False)
    assert [label.get_text() for label in ax.get_yticklabels()] == list(corr.index)
    with pytest.raises(ValueError, match="square"):
        charts.plot_correlation_matrix(corr.iloc[:, :2])


def test_regime_timeline_and_tearsheet(returns):
    price = (1 + returns["SPY"]).cumprod()
    vol = returns["SPY"].rolling(21).std() * np.sqrt(252)
    stress = vol > vol.quantile(0.85)
    fig, axes = charts.plot_regime_timeline(price, stress, indicator=vol, threshold=float(vol.quantile(0.85)))
    _rendered(fig)
    assert len(axes) == 2
    fig, axes = charts.plot_regime_timeline(price, stress)
    _rendered(fig)

    fig, axes = charts.plot_strategy_tearsheet(returns["Momentum"], benchmark=returns["SPY"])
    _rendered(fig)
    assert len(fig.get_axes()) >= 4
    fig, axes = charts.plot_strategy_tearsheet(returns["Momentum"])
    _rendered(fig)
    with pytest.raises(ValueError, match="non-empty Series"):
        charts.plot_strategy_tearsheet(pd.Series(dtype=float))
