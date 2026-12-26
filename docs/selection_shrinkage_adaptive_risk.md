# Sharpe ratio inference, selection controls, adaptive covariance and portfolio shrinkage

Seven additions of December 2026, each built from a recent paper or practitioner reference, with what they show on real S&P 500 data. They answer four questions that the library could not answer before:

1. How sure can I be of one Sharpe ratio when returns are skewed, fat-tailed and serially correlated, and when it was the best of many trials? (`factorlab.research.sharpe_statistics`)
2. Of the many factors I tried, how much of what I see is selection? (`factorlab.research.data_snooping`)
3. Which covariance estimator gives the portfolio with the least realised risk once the portfolio is long-only, capped and pays costs? (`factorlab.risk.minimum_variance`, `factorlab.risk.dynamic`)
4. Does shrinking the portfolio, and not only the covariance matrix, help out of sample? (`factorlab.portfolio.optimization.epo`, `factorlab.research.portfolio_shrinkage`)

A fifth addition is a new free data source with five factors (`factorlab.data.sources.finra`, `factorlab.factors.library.equity.shorting`). They were tested on real data afterwards and none holds: `docs/short_selling_factors.md`.

All figures on real data below come from the point-in-time S&P 500 panel of `examples/equity_factor_zoo_real_prices.py` and `examples/factor_risk_model_real_prices.py` (prices from Yahoo, Tiingo and Massive, fundamentals from the SEC), 2016 to 11 December 2026. The remaining survivorship of that panel is described in `docs/equity_factor_zoo.md`.

## 1. Sharpe ratio inference

`sharpe_inference(returns)` reports one Sharpe ratio with everything needed to judge it. The standard error follows López de Prado, Lipton and Zoonekynd (2026):

    Var[SR] = (a - b * skew * SR + c * (kurtosis - 1) / 4 * SR^2) / T
    a = (1 + rho) / (1 - rho)
    b = 1 + rho / (1 - rho) + rho^2 / (1 - rho^2)
    c = (1 + rho^2) / (1 - rho^2)

with `rho` the first-order autocorrelation of the returns. With `rho = 0` it is the formula of Mertens (2002) behind the probabilistic Sharpe ratio; with normal returns as well it is Lo's `(1 + SR^2 / 2) / T`. The three coefficients were derived again from the long-run covariance of the returns and their squares under an AR(1) and agree with a simulation to within 1 to 3%.

```python
from factorlab.research import sharpe_inference, sharpe_inference_table, TrialRegistry

report = sharpe_inference(strategy_returns, benchmark_sr=0.0, alternative_sr=0.5, prior_h1=0.1,
                          n_trials=120, avg_correlation=0.04, ann_factor=252)
report[["sharpe", "std_error", "psr", "dsr", "critical_sharpe", "min_track_record", "power", "planned_fdr", "observed_fdr"]]

# every trial of a registry, each as the best of all trials logged, with their average correlation
registry.sharpe_inference()
```

| Output | Meaning |
| :--- | :--- |
| `std_error`, `std_error_iid_normal` | Standard error of the annualized Sharpe ratio with and without the three corrections |
| `psr` | Probability that the true Sharpe ratio is above `benchmark_sr` |
| `dsr` | The same for the best of `n_trials` trials with average correlation `avg_correlation`: the probability that the best of that many trials without skill would have shown less, read from the exact distribution of the maximum of correlated normals |
| `critical_sharpe` | Smallest Sharpe ratio that passes the test at level `alpha` |
| `min_track_record` | Observations needed for the observed Sharpe ratio to pass, with deflation |
| `power` | Probability of passing when the true Sharpe ratio is `alternative_sr` |
| `planned_fdr` | Share of passes that are false when a share `prior_h1` of ideas is real |
| `observed_fdr` | The same given the Sharpe ratio actually observed |

The scalar functions (`sharpe_variance`, `sharpe_psr`, `sharpe_critical_value`, `sharpe_min_track_record`, `sharpe_power`, `planned_fdr`, `observed_fdr`, `fdr_critical_sharpe`, `max_normal_cdf`, `max_normal_quantile`, `max_normal_moments`) take per-period Sharpe ratios and the raw kurtosis (3 for a normal).

Two points about the deflation, both found by testing the test on simulated trials without skill:

- **The distribution of the maximum, not its first two moments.** The Deflated Sharpe Ratio of Bailey and López de Prado (2014) treats the best of `K` trials as a normal variable with the mean and variance of the maximum. The maximum is skewed to the right, so that approximation understates the upper tail: for 100 independent trials a p-value it reports as 0.010 is 0.022, and its 5% test rejects 6.3% of the time. `sharpe_psr` integrates the exact distribution (`max_normal_cdf`), and the critical value and the minimum track record use its exact quantile.
- **The number of trials and their correlation, not an "effective number".** Correlated trials have a lower expected maximum than independent ones, and a more variable one, because the factor they share moves all of them together. An effective number of independent trials reproduces the first and not the second: for 50 trials with a pairwise correlation of 0.7 a test at 5% built that way rejects 12% of the time. Pass `n_trials` as the count of trials run and `avg_correlation` as their average pairwise correlation, which is what `TrialRegistry.sharpe_inference()` does.

**On 120 catalogue factors of the S&P 500** (long-short returns net of costs, 2,752 days; the factor returns are those of the run of 23 December 2026, before `trend_factor` was redefined on 25 December, which changes one of the 120 series and none of the conclusions of `docs/equity_factor_zoo.md`):

- The corrections are small for daily factor returns. The median first-order autocorrelation is 0.018 and the median kurtosis 10.4; the corrected standard error is 1.8% above the textbook one at the median and 18% above it at most. Skewness and kurtosis matter little because the Sharpe ratios themselves are small.
- Power is the binding problem. With eleven years of daily data a factor needs an annual Sharpe ratio of 0.51 to pass a 5% test on its own and 1.03 as the best of the 120 (average pairwise correlation 0.04). A factor with a true Sharpe ratio of 0.5 passes the single test 49% of the time. If one idea in ten is real, 48% of single-test passes are false.
- Two factors pass the single test net of costs (five before costs). None passes after deflation: the best of 120 such factors without any skill is expected to show a Sharpe ratio of 0.76, the best one here (`rd_to_market`) shows 0.77, and its deflated p-value is 0.39.

## 2. Selection controls

Four views of the same question, all in `factorlab.research.data_snooping`, with shortcuts on `TrialRegistry` (`rademacher()`, `simultaneous_bounds()`, `shrunk_sharpe()`).

**Rademacher bounds** (`rademacher_antiserum`, after Paleologo 2025). The Rademacher complexity of a set of strategies is how well the best of them fits random signs: `R = E[max_n mean_t(eps_t x_tn)]`. It measures the room for selection directly from the return matrix, so correlated trials count for less without any estimate of the number of independent trials. With probability `1 - delta`, for every strategy at once,

    true Sharpe >= estimate - 2 R - 3 sqrt(2 log(2 / delta) / T) - sqrt(2 log(2 N / delta) / T)

(`kind="sharpe"`), and a version for bounded quantities such as information coefficients (`kind="bounded"`: `estimate - 2 R - 3 a sqrt(2 log(2 / delta) / T)` for values in `[-a, a]`, the standard uniform bound of Mohri, Rostamizadeh and Talwalkar 2018, theorem 3.3, rescaled). The table separates the data-snooping haircut `2 R` from the estimation error, because the first is informative even when the full bound is not.

The theorem needs independent periods. Information coefficients of overlapping 21-day returns are not, and the haircut is then too small: `rademacher_antiserum(..., block=42)` averages the periods in blocks first (twice the holding period or more), and without `block` it warns when neighbouring periods are correlated.

**Simultaneous bounds** (`simultaneous_bounds`). The Rademacher bound holds for every sample and is far wider than the errors are: it charges the search twice and adds a term three times the error of one trial. `simultaneous_bounds` answers the same question, a lower bound for all trials at once, from the bootstrap distribution of the largest standardized error over the trials (Chernozhukov, Chetverikov and Kato 2013), in blocks of days:

    true Sharpe_n >= estimate_n - q x standard error_n        for all n together, with probability 1 - delta

`q` falls from about `sqrt(2 log N)` for unrelated trials to 1.64 for copies of one. It is right when the sample is long enough, not for every sample, so it was measured: 21 simulated settings with 100 to 5,000 trials, 750 to 5,000 days, pairwise correlations of 0.04 to 0.64, normal, fat-tailed and skewed returns, with and without serial correlation, a fifth of the trials with a true Sharpe ratio. All bounds held together in 94% to 98% of the samples (target 95%, 60 to 500 samples a setting). With 500 trials, ten years and a true annual Sharpe ratio of 1.6 it finds 83% to 96% of the good trials (44% to 61% when returns have a serial correlation of 0.3); at 0.8 it finds 12% to 25%. The Rademacher bound found none in any setting. Trials may start late: with half of them present for the last 260 to 1,200 of 2,500 days, some bound was too high in 4% to 6% of the samples (target 5%, 200 samples a setting), because a trial with values in fewer than 20 blocks gets no bound and the others pay for the length of their own history. Three years of daily values of 21-day returns are too short (11% instead of 5% at 600 days); a warning says so.

**Empirical-Bayes shrinkage** (`empirical_bayes_shrinkage`, `empirical_bayes_sharpe`, after Chen and Zimmermann 2020). If the true t-statistics of the trials are drawn from a normal distribution, the expected true value given the observed one is `m + (1 - 1 / Var[t]) (t - m)`. The shrinkage factor `1 - 1 / Var[t]` is the share of an observed t-statistic expected to survive out of sample, read from the dispersion of all trials: when the t-statistics are no more dispersed than noise (`Var[t] <= 1`) it is zero. `prior="mixture"` fits two normal components by EM for a zoo with a mass of nulls and a tail of real effects.

Three cautions. The default prior has mean zero, and it is the one to use also when every trial was signed to have a positive in-sample mean: signing leaves the mean of `t^2` as it is, while the average of `|t|` is 0.8 for pure noise, and a prior mean fitted to signed t-statistics (`prior_mean="estimate"`, or the mixture) hands that 0.8 to every trial as if it were an edge. `prior_mean="estimate"` is for trials in their natural direction that share a premium; the posterior then carries the standard error of the estimated mean, so that a set without dispersion gives every trial the average with its standard error and not a certainty. And the shrinkage factor is cut off at zero, so a noisy estimate of the dispersion is on average a high one: for 200 trials without any edge it averages 0.03 when they are independent and 0.15 at a pairwise correlation of 0.9. For a ledger of close variants read it as an upper estimate.

**False discovery estimates** (`storey_qvalues`, `easy_fdr_bound`). Storey's q-values estimate the share of true nulls from the p-values instead of assuming it is one. `easy_fdr_bound(t, 2.0)` is the bound of Chen (2022): the false discovery rate among `|t| > 2` is at most `0.05 / share of |t| > 2`.

```python
from factorlab.research import rademacher_antiserum, simultaneous_bounds, empirical_bayes_sharpe, storey_qvalues, easy_fdr_bound

ras = rademacher_antiserum(returns_matrix, kind="sharpe", ann_factor=252)   # one row per trial
bounds = simultaneous_bounds(returns_matrix, ann_factor=252)                  # estimate, std_error, lower_bound, p_value per trial
ras.attrs["complexity"], ras[["estimate", "data_snooping", "estimation_error", "lower_bound", "significant"]]
eb = empirical_bayes_sharpe(returns_matrix)                                   # sorted by shrunk Sharpe ratio
eb.attrs["shrinkage_factor"]
```

**On the same 120 factors:**

- The variance of the Newey-West t-statistics across the 120 factors is 0.80 net of costs and 0.75 before costs, below the value of 1 that pure noise gives. The shrinkage factor is therefore zero: the catalogue as a whole shows no dispersion beyond noise in this sample, and the expected true Sharpe ratio of every factor, including the best, is zero under this model. The mixture prior collapses to a single component. This is a statement about the set, and it does not exclude one or two real effects among 120.
- Storey's estimate of the share of true nulls is 1.00 net and 0.98 before costs. No q-value is below 0.20. 2.5% of the t-statistics exceed 2 in absolute value, half of what noise alone gives, so the easy bound is 1.
- The Rademacher complexity is 0.70 in units of annual Sharpe ratio (the bound of Massart's lemma for 120 independent trials is 0.94). The haircut for selection alone is 1.39, against a best net Sharpe ratio of 0.77 (`rd_to_market`), so no factor passes even before the estimation error of 3.71 is charged. At daily frequency over eleven years this bound cannot be passed by anything with a Sharpe ratio below about 5: it is useful as a measure of the room for selection, and as a test only for many trials at lower frequency or for information coefficients.

- `simultaneous_bounds` on the long-short portfolios of 120 factors in both directions (240 trials, June 2014 to December 2026, before costs) gives no positive bound. The best, `rd_to_market` with a Sharpe ratio of 0.75, has a bound of -0.13 and a corrected p-value of 0.20; its Rademacher bound is -4.3.
- The same factors as pure portfolios beside a risk model (no exposure to its industries and styles, 115 trials, sign as published) gave the first positive bounds: `rd_cash_self_funding`, Sharpe ratio 1.10 and bound 0.17, and `cross_industry_network_lead`, 0.93 and 0.00. Neither survived the follow-up, whose rules were written down first. With one day of delay and 5 basis points for each dollar traded the first falls to 0.5, the second to -3.0 (it is short-term reversal under another name). Published counterparts of the first (cash profitability and research capital to assets, hedged with six common factors) do hold elsewhere: 6.4% a year before costs in the US from 1975 to May 2014 (t 6.1) and 5.8% in developed markets outside the US from 1993 to 2025 (t 8.6). In the S&P 500 a long-only tilt towards it earned 1.4% a year over the index (t 1.3).

All of them agree with the Romano-Wolf and Benjamini-Yekutieli results of `evaluate_factor_zoo`.

## 3. The minimum-variance test of covariance estimators

The usual contest between covariance estimators is the unconstrained minimum-variance portfolio. It rewards an estimator for the leverage it allows (hundreds of long and short positions that cancel almost exactly), which no real portfolio uses. Dom, Howard, Jansen and Lohre (2025) show that once the portfolio is long-only, capped and charged for trading, most of the difference between static estimators disappears, while estimators that follow changes in volatility and correlation keep an advantage. `factorlab.risk.minimum_variance_test` (module `factorlab.risk.minimum_variance`) runs that test on any set of risk models:

```python
from factorlab.risk import FactorRiskModel, RollingCovariance, FactorCovarianceOverlay, minimum_variance_test

model = FactorRiskModel(style_factors=styles, industry_col="industry", weight_col="mkt_cap").fit(panel)
out = minimum_variance_test(
    {"sample": RollingCovariance(returns, "covariance", window=504),
     "ledoit_wolf": RollingCovariance(returns, "ledoit_wolf", window=504),
     "factor_model": model,
     "factor_overlay": FactorCovarianceOverlay(model)},
    returns, start="2015-12-31", step=21, costs=costs, universe=eligible,
    comparisons=[("ledoit_wolf", "sample"), ("factor_model", "ledoit_wolf"), ("factor_overlay", "factor_model")],
)
out["summary"], out["tests"], out["spread"]
```

Three portfolios are built from every model on every rebalance date and held with drifting weights until the next one: `"unc"` (fully invested, no other constraint), `"lo"` (long-only) and `"con"` (long-only, weights capped at `max(1%, 5 / N)`, with the trading cost of the rebalance in the objective). `variance_difference_test` is the test of Ledoit and Wolf (2011) for the difference of two variances, and the p-values are Holm-adjusted across the comparisons of one portfolio. `comparisons` names the pairs to test, each estimator against the simpler one it extends, as in the paper.

**The test and volatility clustering.** The statistic is the difference of the two log variances, and its standard error comes from the long-run covariance of the returns and their squares. Squared daily returns are autocorrelated for months, not days: a Newey-West estimate with a handful of lags sees a small part of that, and when the two portfolios load differently on the factor whose volatility clusters the standard error is too small. Measured on simulated portfolios with equal variances, betas of 0.60 and 0.80 on a GARCH market factor and 1,500 days, the delta-method test at 5% rejects 17% of the time, and 49% of the time for two independent GARCH series. The default is therefore the studentized circular block bootstrap of the same paper with a long block, `3 sqrt(T)` days (117 days for 1,500 observations, 158 for the sample below), which rejects 3% to 8% of the time across those cases. The price is power: a variance 10% higher is detected in 40% of the cases against 51%. A block length chosen from the correlogram (Politis and White 2004) was tried and rejected: it picks a block of one day for portfolio pairs like these and is as liberal as the plain test. `method="hac"` gives the delta-method version.

### Result on the S&P 500

Point-in-time members with two years of prices (about 490 stocks per date), 132 monthly rebalances from 31 December 2015 to 11 December 2026 (2,752 daily returns), a 504-day window for the rolling estimators, one-way costs per stock from the cost model of the factor zoo example (median 2.75 basis points), cost aversion 0.001. Volatility is annual and after costs; turnover is one-way per rebalance (half the sum of the absolute weight changes).

| Model | Unconstrained: volatility | turnover | Long-only: volatility | turnover | positions | Capped with costs: volatility | turnover |
|---|---|---|---|---|---|---|---|
| Sample covariance | 84.2% | 4763% | 12.96% | 15% | 39 | 13.71% | 8% |
| Ledoit-Wolf linear shrinkage | 13.49% | 162% | 12.94% | 14% | 44 | 13.71% | 8% |
| Non-linear shrinkage | 12.34% | 187% | 12.89% | 13% | 50 | 13.71% | 8% |
| Exponentially weighted, half-life 126 days | 86.9% | 4858% | 12.08% | 21% | 39 | 13.44% | 11% |
| Factor model (plain, `market_vol=None`) | 12.76% | 76% | 13.05% | 36% | 76 | 13.71% | 23% |
| Factor model, GARCH market factor, one-month horizon | 12.44% | 73% | 13.01% | 38% | 87 | 13.85% | 25% |
| Factor model with `FactorCovarianceOverlay` (default predictors) | 12.04% | 91% | 12.50% | 37% | 78 | 13.42% | 23% |
| Factor model with `FactorCovarianceOverlay(half_lives="stocks")` | 12.16% | 100% | 12.49% | 39% | 78 | 13.38% | 24% |

The spread between the best and the worst model is 74 points of volatility in the unconstrained portfolio, 1.0 point long-only and 0.5 points in the capped portfolio.

| Comparison | Unconstrained | Long-only | Capped with costs |
|---|---|---|---|
| Ledoit-Wolf against sample | -97.4% (0.0002; 0.001) | -0.4% (0.25; 1.00) | 0.0% (0.07; 0.28) |
| Non-linear against Ledoit-Wolf | -16.4% (0.03; 0.15) | -0.8% (0.47; 1.00) | 0.0% (0.99; 1.00) |
| Exponentially weighted against sample | +6.6% (0.48; 1.00) | -13.1% (0.007; 0.048) | -4.0% (0.003; 0.021) |
| Factor model against Ledoit-Wolf | -10.5% (0.40; 1.00) | +1.7% (0.75; 1.00) | 0.0% (0.98; 1.00) |
| GARCH market factor against plain factor model | -4.8% (0.32; 1.00) | -0.6% (0.81; 1.00) | +2.0% (0.22; 0.67) |
| Overlay against plain factor model | -10.9% (0.29; 1.00) | -8.3% (0.21; 1.00) | -4.2% (0.028; 0.14) |
| Overlay with fast predictors against plain factor model | -9.1% (0.26; 1.00) | -8.3% (0.16; 0.98) | -4.7% (0.009; 0.052) |

Each cell is the change of realised variance against the reference, with the bootstrap p-value (4,999 draws, block of 158 days) before and after Holm's adjustment over the seven comparisons of the column.

What this says:

- The paper's result holds on this universe. Shrinkage is worth everything in the unconstrained portfolio (with 490 stocks and 504 days the sample covariance is almost singular and its portfolio is 75 times levered) and nothing once the portfolio is long-only: the three static estimators are within 0.07 points of volatility of each other, and the plain factor model is no better than the sample covariance.
- What helps a real portfolio is adapting to the market, and the evidence is firm for one estimator and suggestive for the other. A plain exponentially weighted covariance lowers the variance of the long-only portfolio by 13% and of the capped one by 4%, significant after Holm's adjustment (0.048 and 0.021) and without February to June 2020 (-10.0%, p 0.0002; -3.1%, p 0.015). The adaptive factor covariance of section 4 lowers the variance of the factor model's portfolio by 8% long-only and by 4% capped, but only the capped result stands out from noise, and only before the adjustment (p 0.21 and 0.028; Holm 1.00 and 0.14). Without February to June 2020 the overlay's reductions are 4.5% (p 0.050) and 2.8% (p 0.012): the gain is not one crisis, and it is not established at the 5% level either once seven comparisons are allowed for. An earlier version of this table showed p < 0.001 for both; those came from the delta-method test, which the simulations above show to be liberal for exactly this kind of pair.
- Among the adaptive estimators, long-only, the exponentially weighted covariance of the stocks is at least as good as the overlay (12.08% against 12.50%, p 0.36) and both are equal in the capped portfolio (p 0.87). It is useless without constraints (87% volatility), where the overlay has the lowest volatility of the eight. The overlay is the one that works in all three portfolios, and the one that also gives a factor decomposition.
- The GARCH forecast of the market factor, the default of the risk model, does not change the risk of minimum-variance portfolios in either direction. That is expected: it moves the level of every stock's risk together and leaves the ranking of stocks almost unchanged. Its gain is in the level of the forecast (section 4, and the factor risk model section of the README).
- The factor model's portfolios trade two to three times more than those of the rolling estimators (23% against 8% a month, one way, in the capped portfolio), because its volatilities follow the market with a short memory. At these costs the drag is 0.17% a year against 0.06%, small next to the differences in risk, but it grows with the cost per trade: for a small account the cost aversion deserves a grid of its own.

## 4. Adaptive covariance forecasts

`factorlab.risk.dynamic` holds the predictors of Johansson, Ogut, Pelger, Schmelzer and Boyd (2023):

- `IteratedEWMA(returns, vol_half_life=63, corr_half_life=125)`: volatilities from an exponentially weighted average of squared returns, correlations from an exponentially weighted average of the returns standardized by those volatilities, with a longer half-life.
- `CombinedIEWMA(returns, half_lives="stocks")`: several such predictors with different half-lives, combined every day with weights that maximise the likelihood of the last ten days of returns. The weights (`weights_`) move to the fast predictors when the market changes; `effective_half_life()` summarises them.
- `FactorCovarianceOverlay(model)`: for a large universe. The exposures and specific variances of a fitted `FactorRiskModel` are kept and its factor covariance is replaced by a combined forecast of its factor returns. It has `covariance`, `factor_covariance` and `factor_structure`, so it goes wherever the model goes: `evaluate_risk_model`, `compare_risk_models`, `minimum_variance_test`, `ConstrainedMeanVarianceOptimizer`.
- `log_likelihood_regret(models, returns)`: the paper's score, the average Gaussian log-likelihood of each period less that of the period's own sample covariance.

```python
from factorlab.risk import CombinedIEWMA, FactorCovarianceOverlay, log_likelihood_regret

forecaster = CombinedIEWMA(factor_returns, half_lives="industries")       # a few dozen columns
forecaster.covariance("2026-12-11"), forecaster.weights_.tail()
overlay = FactorCovarianceOverlay(fitted_model)                            # 500 stocks through the factor model
overlay.covariance("2026-12-11", assets)
```

Missing returns are not zeros: a column without a return keeps its estimates, and a young column enters with correlations shrunk towards zero, so the matrix is positive semidefinite whatever the pattern of missing values. The forecasters store one matrix per date and are meant for a panel of modest width (factor returns, funds, a few dozen stocks); 500 stocks go through the overlay. Two additions are this library's and not the paper's: `constrained_groups` leaves one industry out of the likelihood, because the industry factor returns of a model with a market factor satisfy a linear constraint that otherwise sends all weight to the fastest predictor, and `sampling_error` takes the estimation noise of the factor returns out of the forecast, as the model does for its own covariance.

### On the S&P 500

The overlay on the plain factor model (market, industries and eight styles), same panel and dates as in section 3:

- **What the weights do.** On average 41% of the weight is on the fastest predictor (half-lives of 21 and 63 days) and 20% on the slowest (500 and 1000 days). The effective half-life of the mixture has a median of 262 days, lies between 86 and 676 days on 80% of the days, and fell to 63 days in the crash of early 2020.
- **Composition of portfolios (section 3).** The minimum-variance portfolios built with the overlay had 8% less variance long-only and 4% less with the cap and costs than those built with the model's own factor covariance, with the same turnover. With a test that keeps its size under volatility clustering the first is not distinguishable from noise (p 0.21) and the second is at the 5% level on its own (p 0.028) and not after allowing for the seven comparisons (0.14).
- **Level of the forecast.** `compare_risk_models` at a one-day horizon on 551 weekly forecast dates, QLIKE loss against the plain model with its Diebold-Mariano t-statistic: the overlay is not significantly better for the equal-weight portfolio (-0.034, t -1.4) or the cap-weight portfolio (-0.049, t -1.7). The GARCH forecast of the market factor is (-0.112, t -2.1; -0.147, t -2.0; -0.190, t -2.4 for the minimum-variance portfolio). The two do different things: the GARCH forecast gets the level of market risk right, the overlay the relative risks and correlations. The overlay replaces the factor covariance whole, so the model's GARCH forecast is not in it; combining the two is an open item.
- **The correction for sampling error.** With `sampling_error=True` (the default when the model's own correction is on) the overlay under-predicts the risk of the eigenfactors of lowest risk by 17% (bias statistic 1.18) and that of its minimum-variance portfolio by 12%; with `sampling_error=False` the figures are 0.94 and 1.03, and the eigenfactors of highest risk go from 1.04 to 0.94. The realised risk of the portfolios is the same either way (variance ratio of the two long-only portfolios 1.006, p 0.33; capped 0.998, p 0.10; unconstrained 0.992, p 0.64). So the choice does not matter for building a portfolio, and `sampling_error=False` is the safer one when the forecast itself is used, for example as a risk limit on a hedged portfolio.
- **Fast predictors.** `half_lives="stocks"` (10/21 to 250/500 days) gives portfolios with the same risk as the default set (long-only p 0.96).

## 5. Shrinking the portfolio

A mean-variance optimizer puts its largest positions where the covariance estimate sees the least risk, and those are the directions it estimates worst. Two modules choose the shrinkage for the out-of-sample performance of the portfolio.

**Enhanced Portfolio Optimization** (`factorlab.portfolio.optimization.epo`, Pedersen, Babu and Levine 2021). `epo_covariance(cov, w)` multiplies every correlation by `1 - w`; `epo_weights(signal, cov, w, anchor=...)` gives the simple and the anchored solution; `EnhancedPortfolioOptimizer` (factory key `"epo"`) does the same inside `fit` / `transform` with the bounds of `MeanVarianceOptimizer`, and equals it at `shrinkage=0`. `select_epo_shrinkage(signals, returns)` chooses `w` at each date from the realised Sharpe ratios of a grid up to that date, as the authors do, and returns the out-of-sample returns of every grid value so that each can be logged as a trial. The default `shrinkage=0.75` is the authors' value, not a result of this library.

**Universal Portfolio Shrinkage** (`factorlab.research.portfolio_shrinkage`, Kelly, Malamud, Pourmohammadi and Trojani 2026). `upsa_weights(returns)` is a non-negative mixture of ridge portfolios `(S + z I)^-1 m` over a grid of penalties, chosen to maximise the leave-one-out mean-variance utility; `ridge_loo_returns` gives the leave-one-out returns of every penalty in closed form from one decomposition. `avg_upsa_mixture` averages the mixture over time (Ruelloux, Bongiorno and Challet 2025). `three_fund_rule` combines the sample mean-variance portfolio, equal weight and cash with estimated coefficients (Lassance, Vanderveken and Vrins 2024). `walk_forward_portfolios(factor_returns, window=120)` runs them next to equal weight, Markowitz and a single ridge on one causal schedule.

```python
from factorlab.portfolio.optimization import PortfolioOptimizer, select_epo_shrinkage
from factorlab.research import walk_forward_portfolios

optimizer = PortfolioOptimizer.create_optimizer("epo", shrinkage=0.5, anchor="inverse_volatility")
selection = select_epo_shrinkage(signals, returns, cov_window=60, vol_target=0.02)   # .shrinkage, .returns, .grid_returns
out_of_sample = walk_forward_portfolios(gross_factor_returns, window=504, step=21)  # one column per method
```

**On the 120 catalogue factors** (daily returns before costs, 504-day window, monthly rebalance, out of sample 2018 to 2026):

| Method | Sharpe ratio | Difference from equal weight (standard error) |
| :--- | ---: | ---: |
| Equal weight | 0.07 | |
| Markowitz | 0.27 | 0.20 (0.44) |
| Ridge, one penalty by leave-one-out | 0.04 | -0.03 (0.43) |
| UPSA | 0.12 | 0.05 (0.43) |
| UPSA, mixture averaged over time | 0.28 | 0.21 (0.43) |
| Three-fund rule | 0.45 | 0.38 (0.46) |

No method differs from equal weight by as much as one standard error (Ledoit-Wolf test of the Sharpe ratio difference). With monthly returns and a 60-month window, where there are twice as many factors as months, the order changes (Markowitz 0.38, equal weight 0.30, UPSA 0.10), again within noise. The EPO shrinkage chosen from a factor-momentum signal on the same monthly returns stayed at zero in 43 of 49 months, and the Sharpe ratio falls steadily with the shrinkage (0.32 at 0, 0.13 at 0.5, -0.07 at 0.99). These factors have no premium to harvest in this sample (section 2), so there is nothing for a better combination to find; the methods are tested, in simulations with a planted premium, in `tests/test_portfolio_shrinkage.py` and `tests/test_epo_optimizer.py`, where UPSA and a ridge chosen by leave-one-out are close to each other and well above Markowitz.

**A trap.** Pass returns before costs to `walk_forward_portfolios`. Every method except equal weight may hold a factor short, and the short side of a return that is net of the factor's own trading costs earns those costs back, which no trade does. On the net-of-cost returns of the same factors the optimized combinations show Sharpe ratios of 0.60 to 0.64 and "significant" differences from equal weight (p = 0.03 to 0.05): that is this artefact and nothing else.

## 6. Short selling data and factors

`FinraClient` reads FINRA's two free files, without a key: the daily short-sale volume file (from 1 August 2018; off-exchange trades only) and the twice-monthly short interest file (from the settlement date 29 December 2017). `finra_short_panel(panel.index)` puts both on the rows of a `(date, ticker)` panel as they were known: the daily file on its own date (FINRA posts it by 6 p.m. Eastern, so it is for trading the next day), short interest from the 8th business day after settlement (FINRA publishes on the 7th, after the close; a shorter lag is refused).

Five catalogue factors use these columns, all with a negative sign fixed before any test (theme `shorting`): `short_volume_ratio`, `abnormal_short_volume` (new), `short_interest_ratio`, `days_to_cover` and `short_interest_change` (new). FINRA counts shares as they traded; the factors restate them with the panel's `split_factor`, so a split does not look like a jump in short interest. Panels without the FINRA columns are unaffected: the catalogue computes a factor only when its inputs are present.

The factors were run on the S&P 500 on 26 December 2026 with data from FINRA's official API. None holds; the test, its rules and its limits are in `docs/short_selling_factors.md`.

What to know:

- **Terms of use.** FINRA's website terms restrict automated and bulk use and use with predictive analytics. `FinraClient` was written and tested on thirteen sample files. For a history use `FinraApiClient`, which reads FINRA's query API with a free credential.
- **Tickers.** Both files name a security by the symbol of the file's date. A panel that labels a company's whole history with its latest ticker gets no data before a ticker change (31 of the 497 index members of 1 August 2018) and, for a reused ticker, another security's numbers. `finra_short_panel(..., follow_symbols=True)` follows the symbol changes.
- **Revisions.** FINRA keeps only the corrected version of a short interest file, so a revised value is not what was first published.
- **Papers.** The definitions follow the standard ones (Diether, Lee and Werner 2009; Boehmer, Jones and Zhang 2008; Asquith, Pathak and Ritter 2005; Hong, Li, Ni, Scheinkman and Yan 2015); the papers' own windows could not be read and the 5- and 21-day windows are this library's choice.

## 7. What was checked against the sources

| Method | Source read | Check |
| :--- | :--- | :--- |
| Sharpe variance with serial correlation | Formula of the 2026 paper; MIT code `jsharpe` | Coefficients derived again and simulated; the equicorrelated maximum uses `sqrt(1 - c)`, a deliberate deviation from the code, confirmed by simulation |
| Rademacher bounds | Paleologo (2025), chapter 8 and its appendix; Mohri et al.; MIT code of `ml4t-diagnostic` | Both bounds agree with theorem 8.3 and equation 8.13. The procedure printed in the book has a smaller constant for the estimation error than the theorem it rests on; the proved one is used |
| Simultaneous bounds | Chernozhukov et al. (2013, 2019), Zhang and Cheng (2018): abstracts and statements | Coverage and power in 21 simulated settings |
| Empirical Bayes, easy bound | Chen and Zimmermann (2020), Chen (2022), Chen and Dim (2023) abstracts and formulas | Simulated populations with known truth |
| Minimum-variance test | Accepted manuscript of Dom et al. (2025): equation 3, the penalty grid, the test, table 3 | Closed forms, KKT conditions, test size and power |
| CM-IEWMA | Paper (arXiv 2305.19484); Apache-2.0 code `cov_pred_finance` read, not copied | Weights against CVXPY; explicit sums on a tiny panel |
| EPO | Paper, equations 17 to 22 | Equality with `MeanVarianceOptimizer` at zero shrinkage; the paper's simulation |
| UPSA | Authors' MIT code `universal-upsa` and its README; the paper's text could not be opened | Leave-one-out returns against refits to 1e-12; first-order conditions |
| Three-fund rule | R. Vanderveken's doctoral thesis, which reproduces the article | Monte Carlo utility against theory |
| FINRA files | Thirteen downloaded files, FINRA's pages and schedule | Layouts, calendar against the 2026-2027 schedule, a split |

## References

- Asquith, P., Pathak, P. A. & Ritter, J. R. (2005). Short interest, institutional ownership, and stock returns. *Journal of Financial Economics*, 78(2), 243-276.
- Boehmer, E., Jones, C. M. & Zhang, X. (2008). Which shorts are informed? *Journal of Finance*, 63(2), 491-527.
- Chernozhukov, V., Chetverikov, D. & Kato, K. (2013). Gaussian approximations and multiplier bootstrap for maxima of sums of high-dimensional random vectors. *Annals of Statistics*, 41(6), 2786-2819.
- Chernozhukov, V., Chetverikov, D. & Kato, K. (2019). Inference on causal and structural parameters using many moment inequalities. *Review of Economic Studies*, 86(5), 1867-1900.
- Chen, A. Y. (2022). Most claimed statistical findings in cross-sectional return predictability are likely true. arXiv:2206.15365.
- Chen, A. Y. & Dim, C. (2023). High-throughput asset pricing. arXiv:2311.10685.
- Chen, A. Y. & Zimmermann, T. (2020). Publication bias and the cross-section of stock returns. *Review of Asset Pricing Studies*, 10(2), 249-289.
- Diether, K. B., Lee, K.-H. & Werner, I. M. (2009). Short-sale strategies and return predictability. *Review of Financial Studies*, 22(2), 575-607.
- Dom, M. S., Howard, C., Jansen, M. & Lohre, H. (2025). Beyond GMV: the relevance of covariance matrix estimation for risk-based portfolio construction. *Quantitative Finance*, 25(3), 403-419.
- Engle, R. (2002). Dynamic conditional correlation. *Journal of Business & Economic Statistics*, 20(3), 339-350.
- Hong, H., Li, W., Ni, S. X., Scheinkman, J. A. & Yan, P. (2015). Days to cover and stock returns. NBER Working Paper 21166.
- Johansson, K., Ogut, M. G., Pelger, M., Schmelzer, T. & Boyd, S. (2023). A simple method for predicting covariance matrices of financial returns. *Foundations and Trends in Econometrics*, 12(4), 324-407.
- Kan, R. & Wang, X. (2023). Optimal portfolio choice with unknown benchmark efficiency. *Management Science*, doi 10.1287/mnsc.2021.01767.
- Kan, R. & Zhou, G. (2007). Optimal portfolio choice with parameter uncertainty. *Journal of Financial and Quantitative Analysis*, 42(3), 621-656.
- Kelly, B., Malamud, S., Pourmohammadi, M. & Trojani, F. (2026). Universal portfolio shrinkage. *Review of Financial Studies*, doi 10.1093/rfs/hhag084.
- Lassance, N., Vanderveken, R. & Vrins, F. (2024). On the combination of naive and mean-variance portfolio strategies. *Journal of Business & Economic Statistics*, 42(3), 875-889.
- Ledoit, O. & Wolf, M. (2011). Robust performances hypothesis testing with the variance. *Wilmott*, 2011(55), 86-89.
- López de Prado, M., Lipton, A. & Zoonekynd, V. (2026). Sharpe ratio inference: a new standard for decision making and reporting. *Journal of Portfolio Management*, 52(6), 6-50.
- Mohri, M., Rostamizadeh, A. & Talwalkar, A. (2018). *Foundations of Machine Learning* (2nd ed.). MIT Press.
- Paleologo, G. (2025). *The Elements of Quantitative Investing*. Wiley.
- Pedersen, L. H., Babu, A. & Levine, A. (2021). Enhanced portfolio optimization. *Financial Analysts Journal*, 77(2), 124-151.
- Ruelloux, P., Bongiorno, C. & Challet, D. (2025). Noise-proofing universal portfolio shrinkage. arXiv:2511.10478.
- Storey, J. D. (2002). A direct approach to false discovery rates. *Journal of the Royal Statistical Society: Series B*, 64(3), 479-498.
- Tu, J. & Zhou, G. (2011). Markowitz meets Talmud: a combination of sophisticated and naive diversification strategies. *Journal of Financial Economics*, 99(1), 204-215.
- Zhang, X. & Cheng, G. (2018). Gaussian approximation for high dimensional vector under physical dependence. *Bernoulli*, 24(4A).
