# How sure is a forecast, and what did the model learn

Two additions of December 2026 for the step between a fitted return model and a position. Each answers a question the library could not answer before:

1. How large is the error of a stock's expected-return forecast, and what should a portfolio do about it? (`factorlab.learning.forecast_uncertainty`)
2. What does a ridge model with many random features do with the past, and is it more than a simple rule? (`factorlab.learning.complexity_audit`)

All figures on real data come from the point-in-time S&P 500 panel of `examples/factor_risk_model_real_prices.py` (prices from Yahoo, Tiingo and Massive, fundamentals from the SEC; January 2013 to 11 December 2026, 3,487 days with a 21-day forward return, 1.7 million stock-days). The remaining survivorship of that panel is described in `docs/equity_factor_zoo.md`. The eight characteristics used are the style exposures of the risk model (size, beta, residual volatility, momentum, reversal, liquidity, book to price, earnings yield), standardized within each day.

## 1. Standard errors of panel forecasts

A forecast `x_i' theta_hat` from a pooled regression of returns on characteristics is as uncertain as `theta_hat`. The stocks of one day share their surprises, so the panel holds far less information than its number of rows suggests: the error of `theta_hat` shrinks with the number of days, not of stock-days. Liao, Ma, Neuhierl and Schilling (2025) give the standard error that respects this for any machine-learning forecast, a sandwich in which the scores are summed within each day before they are squared (their equation 2.11):

    SE(x' theta_hat)^2 = h' [ sum_t s_t s_t' ] h,     s_t = X_t' e_t,     h = (X'X)^-1 x.

It is the covariance of Driscoll and Kraay (1998) for panels with cross-sectional dependence. `panel_forecast_uncertainty` computes it and adds three things a daily user needs: lags for targets that overlap (a 21-day forward return observed every day), residuals from fits that leave each day out (the cluster jackknife recommended by MacKinnon, Nielsen and Webb 2023, which removes the downward bias of the plain formula when days are few against features), and a ridge penalty in the convention of `walk_forward_combination`.

```python
from factorlab.learning import panel_forecast_uncertainty, significant_forecasts, uncertainty_averse_weights

fit = panel_forecast_uncertainty(features, forward_returns, horizon=21, fill_value=0.0)   # rows (date, asset)
latest = features.loc[[today]]
table = fit.table(latest)                    # forecast, forecast_se, t_stat for every stock
fit.error_covariance(latest)                 # forecast errors are shared: rank at most the number of features
fit.portfolio_standard_error(weights, latest)
```

`horizon` sets the number of lags (`horizon - 1`, equal weights as in Hansen and Hodrick 1980); `kernel="bartlett"` gives Newey-West weights, which are too small when the lags only just cover the overlap. `fit.diagnostics["independent_dates"]` is the number of days divided by the horizon: below about 30, use a Student t quantile with that many degrees of freedom instead of 1.96.

**In simulation** (returns with a shock common to the stocks of a day, loaded through a characteristic; share of 95% intervals that contain the true expected return):

| | Date-clustered, with lags | Date-clustered, no lags | Newey-West weights, same lags | Rows taken as independent |
| :--- | ---: | ---: | ---: | ---: |
| One-day target, 120 days, 60 stocks | 96% | 96% | | 85% |
| 5-day target every day, 250 days, 40 stocks | 94% | 63% | 89% | |
| 21-day target every day, 500 days, 40 stocks | 93% | 37% | 89% | |

**On the S&P 500**, the coefficients of the eight characteristics for the 21-day return in excess of the universe (per unit of standardized characteristic):

| Characteristic | Coefficient | Standard error, date-clustered with lags | Without lags | Rows independent | t | t with rows independent |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| size | 0.08% | 0.075% | 0.017% | 0.007% | 1.1 | 11.1 |
| beta | 0.20% | 0.173% | 0.038% | 0.007% | 1.2 | 29.1 |
| residual volatility | -0.11% | 0.126% | 0.028% | 0.010% | -0.8 | -10.8 |
| momentum | 0.03% | 0.147% | 0.034% | 0.007% | 0.2 | 4.3 |
| reversal | -0.07% | 0.095% | 0.027% | 0.006% | -0.7 | -10.9 |
| liquidity | 0.16% | 0.084% | 0.020% | 0.010% | 1.9 | 16.2 |
| book to price | 0.04% | 0.101% | 0.022% | 0.007% | 0.4 | 5.3 |
| earnings yield | -0.07% | 0.102% | 0.023% | 0.009% | -0.7 | -8.2 |

- A regression that takes its 1.7 million rows as independent finds every characteristic significant, beta with a t-statistic of 29. With the dependence within a day and the overlap of the 21-day returns allowed for, none reaches 2.
- **Which of the two is right can be checked without knowing the truth.** Split the sample in two by alternating blocks of days, fit each half, and compare: if the standard errors are right and the coefficients do not change over time, the squared difference of the two estimates, in units of its predicted variance, averages 1 per coefficient.

| Block length | Date-clustered with lags | Without lags | Rows independent |
| ---: | ---: | ---: | ---: |
| 63 days | 1.2 | 19.6 | 532 |
| 126 days | 0.7 | 11.8 | 108 |
| 252 days | 1.7 | 29.4 | 233 |

The date-clustered standard errors with lags are of the right size. Without the lags the two halves disagree 12 to 29 times more than predicted, and with rows taken as independent 108 to 532 times: those standard errors are too small by a factor of 10 to 23.

- **On the last day of the panel** the forecasts differ across stocks by 0.27% (standard deviation), and the median standard error of a forecast is 0.23%. Two stocks in 500 have a forecast more than 1.96 standard errors from zero (0.4%); with rows taken as independent it would be 90%. No stock passes a false discovery rate of 10%.

## 2. Using the standard errors

**In the optimizers.** `ConstrainedMeanVarianceOptimizer` and `GarleanuPedersenOptimizer` already take `alpha_se` and subtract `alpha_uncertainty * ||alpha_se * w||` from the objective (the worst case over an ellipsoid around the forecasts); `fit.standard_errors(latest)` is that input, in the unit of the target.

**A portfolio that assumes the worst inside each interval.** `uncertainty_averse_weights` solves `max_w min_mu mu'w - risk_aversion * w'Sw` with `mu_i` anywhere in `alpha_i +- q_i`, `q_i` the half-width of the interval at the chosen `confidence`. Liao et al. show that this is a lasso problem,

    min_w  risk_aversion * w'Sw - alpha'w + sum_i q_i |w_i|,

so a stock is held only when its expected return, after the hedging the other positions provide, exceeds its own margin of error; otherwise its weight is exactly zero. Long-only it is mean-variance on the lower end of each interval. The solver finds a first solution (coordinate descent up to 40 stocks, an interior-point solve above), then fixes the set of stocks held and solves the weights exactly on it, correcting the set until every optimality condition holds: a third of a second for 500 stocks. On 1,080 random problems (with and without a budget, long-only, with weight caps) its objective is never more than 1e-9 above a reference solver's and every optimality condition holds to 1e-9; the 17 exceptions are budgets that the caps make unreachable, which raise an error, and caps set within 1e-9 of that point, where the budget is met to the tolerance of the first solve.

```python
weights = uncertainty_averse_weights(table["forecast"], table["forecast_se"], covariance * 21,
                                     risk_aversion=2.5, confidence=0.5, budget=1.0, long_only=True, max_weight=0.05)
weights.attrs["zero_share"], weights.attrs["converged"]

picks = significant_forecasts(table["forecast"], table["forecast_se"], level=0.10, method="by")   # t, p, q, selected
```

**Selection by false discovery rate.** `significant_forecasts` keeps the stocks whose forecast is significantly positive (or negative, or either) after a Benjamini-Hochberg or Benjamini-Yekutieli correction. The second is valid under any dependence, and forecasts are strongly dependent: their errors share the error of the coefficients.

**Walk-forward on the S&P 500** (129 dates 21 days apart, February 2016 to November 2026; the regression is refitted at each date on the days whose 21-day return was already known; covariance from the factor risk model; 5 basis points per unit traded; long-only portfolios capped at 5% a stock):

| Portfolio | Annual return | Volatility | Sharpe ratio | Largest drawdown | Stocks held |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Equal weights | 13.4% | 18.3% | 0.78 | -40% | 499 |
| Minimum variance (no forecast) | 10.3% | 12.7% | 0.83 | -27% | 76 |
| 50 highest forecasts | 14.3% | 27.6% | 0.62 | -42% | 50 |
| 50 highest lower bounds | 14.1% | 25.5% | 0.64 | -38% | 50 |
| Mean-variance on the forecasts | 8.8% | 15.6% | 0.62 | -33% | 38 |
| Worst case at 50% confidence | 8.2% | 15.5% | 0.59 | -32% | 40 |
| Worst case at 75% confidence | 8.2% | 15.7% | 0.58 | -33% | 39 |
| Long-short mean-variance, 10% volatility target | -2.6% | 11.2% | -0.18 | -42% | 499 |
| Long-short worst case at 50% | -1.1% | 10.3% | -0.06 | -32% | 68 |
| Long-short worst case at 75% | -0.8% | 10.2% | -0.03 | -27% | 24 |

- **The standard errors said so beforehand.** On none of the 129 dates does a single stock pass the selection at a false discovery rate of 10%; on average 1.2% of the forecasts are more than 1.96 standard errors from zero, fewer than the 5% chance alone gives. A user who had looked at `table["t_stat"]` would not have traded these forecasts.
- **And the portfolios agree.** Everything built on the forecasts does worse than equal weights or minimum variance. No difference is significant (p-values of the Sharpe ratio differences from 0.15 to 0.77), which is the same statement: eight style characteristics do not forecast the 21-day returns of S&P 500 stocks in this decade.
- **What the worst-case portfolio does when forecasts are noise.** Long-short, it leaves 86% of the stocks at zero at 50% confidence and 95% at 75%, where plain mean-variance trades all 499; it loses less (-0.06 and -0.03 against -0.18), with a smaller drawdown and 29% to 44% less turnover. Long-only with a budget it has to be invested somewhere, and it makes no difference.

**Limits.** The standard error measures the sampling error of the fitted coefficients around their own limit. It does not include the bias of that limit (a ridge penalty shrinks on purpose; a linear model may miss the truth), and the paper's theory excludes models with more parameters than observations. It is not the error of the forecast against the realised return. The portfolio takes a box around the forecasts, each stock on its own, although the errors are shared (`error_loadings` gives the factor form for an optimizer that wants the ellipsoid). The walk-forward above uses eight characteristics; a richer model may forecast something, and the same table will say whether it does.

## 3. What did a complex model learn

A ridge forecast, however many features it has, is a weighted sum of the training targets, `f(x) = w(x)'y` with `w(x)' = phi(x)'(Phi'Phi + lambda I)^-1 Phi'`. The weights do not depend on the targets at all: they say which past observations the model treats as similar to the present. Nagel (2025) uses this to take apart the finding of Kelly, Malamud and Zhou (2024) that a market-timing model with 12,000 random Fourier features fitted on 12 months beats simple ones. With so short a window the weights are positive, largest on the latest months and smaller when the predictors were volatile, because random Fourier features approximate a Gaussian kernel of the distance between predictor vectors and persistent predictors are closest to their own recent past. The strategy is a volatility-timed momentum rule (his equation 14, one line), which earns the model's abnormal return with a higher t-statistic; on artificial returns with reversal instead of momentum the model builds the same weights and loses money.

```python
from factorlab.learning import (complexity_audit, forecast_weight_profile, rff_effective_parameters,
                                rff_forecast_weights, volatility_timed_momentum)

weights = rff_forecast_weights(model, train, query)          # model: a fitted RandomFourierFeaturesRidge
profile = forecast_weight_profile(weights)                   # by lag, own stock against others, observations that carry a forecast
rff_effective_parameters(model, train)                       # parameters the penalty leaves free

audit = complexity_audit(market_returns, predictors, window=12, own_return_predictor="lagged_return")
audit["weights_by_lag"], audit["spanning"], audit["placebo"], audit["verdict"]
```

`complexity_audit` runs a random-feature ridge timing model walk-forward on one return series, regresses its strategy on the market and on the volatility-timed momentum strategy (`spanning`), and repeats the exercise on returns with an added reversal component (`add_reversal`, his equation 15).

**On simulated data built to have the mechanism** (persistent predictors with changing volatility that say nothing about returns; returns with a first-order autocorrelation of 0.1): the model puts 0.42 of its weight on the latest return and next to nothing beyond the third, the sum of its weights has a correlation of 0.67 with the inverse of the predictors' variance, its alpha against the market has a t-statistic of 2.0, and on the reversal data it keeps the same weights (correlation 0.999) and loses in every draw (t -2.8).

**The random-feature model of the daily example** (`examples/daily_alpha_forecast_and_portfolio.py`: 128 features, `shrinkage=2.0`, a window of 252 days) on the 500 stocks, fitted on 126,756 stock-days:

| Setting | Effective parameters | Observations that carry a forecast | Weight on the stock's own past (0.19% if all rows weighed the same) | Dispersion of the forecasts across stocks |
| :--- | ---: | ---: | ---: | ---: |
| 128 features, `shrinkage=2.0` (the example) | 0.5 | 126,285 | 0.21% | 0.01% |
| 128 features, `shrinkage=0.001` | 98.5 | 76,029 | 0.64% | 1.1% |
| 1,024 features, `shrinkage=0.00001` | 893.7 | 63,678 | 1.07% | 3.7% |

- **It is not a complex model.** With `shrinkage=2.0` the penalty is some 250 times the size of the features' own cross-products, and half a parameter is left of 128. This does not depend on the data: the effective parameters cannot exceed the trace of the features' cross-products over the penalty, which is 0.5 whatever the universe. With so strong a penalty the forecast is the mean of the training targets plus a kernel-weighted sum of their deviations, `f(x) = mean(y) + sum_j k(x, x_j) (y_j - mean(y)) / (2 n)`: a smooth non-linear function whose shape is set by the three kernel widths, and whose values differ across stocks by one basis point before they are standardized. Nagel's objection (more features than observations, a short window) does not apply to it; what applies is that nothing in it is fitted beyond that average, so it cannot be said to have learned a non-linear relation.
- **No hidden momentum.** A stock's forecast rests on its own past observations hardly more than on anyone else's, and the weights are spread evenly over the 252 days of the window.
- **Out of sample it adds nothing to a linear regression, and neither forecasts.** Walk-forward over 3,213 days (2014 to 2026, refitted every 42 days, both forecasts standardized within each day, date-clustered standard errors with 20 lags): a one-standard-deviation higher forecast is followed by a 21-day return of -0.10% for the linear model (t -0.7) and -0.03% for the random-feature model (t -0.2); next to the linear forecast the random-feature one has a t-statistic of 0.3 in the example's setting and 0.7 with the lighter penalty. The two forecasts have a correlation of 0.59.

**Limits.** The audit of a timing model is written for one return series and random Fourier features of the predictors; `ridge_forecast_weights` and `forecast_weight_profile` apply to any ridge model whose features you can compute. The panel's own index with ten predictors built from it (134 months) was tried and says nothing either way: those predictors are not persistent enough for the kernel to see the recent past as similar, and the model's weights are near zero. The Goyal-Welch predictors of the paper are not in the library.

## What was checked against the sources

- **Forecast standard errors.** Sections 1 and 2 of Liao, Ma, Neuhierl and Schilling (arXiv 2503.00549, version 1) were read in the text: the setting, the error structure, equation 2.11, theorems 1 and 2, the statement that the theory excludes over-parameterised models, and the warning on bootstraps across stocks. Section 3 (the worst-case portfolio as a lasso problem, the one-asset closed form, the selection by false discovery rate) and the empirical tables were read through a machine summary of the paper, not in its text. The one-asset closed form is reproduced by a test, and the lasso form follows from minimising `mu'w` over a box, which is elementary. The lags, the leave-one-date-out residuals and the solver are this library's additions; the paper's k-step bootstrap for neural networks is not implemented.
- **The split-sample check** is this library's own. It assumes coefficients that are constant over time: where they drift, the two halves disagree for that reason too, and the ratio reads above 1 with correct standard errors.
- **Complexity audit.** Sections I to III of Nagel (Becker Friedman Institute working paper 2025-104) were read in the text: equations 1 to 3 (the weights), 4 to 10 (the kernel limit), 14 (the benchmark) and 15 (the reversal data, `theta = 0.2, 0.2`, innovations N(0, 0.01)), and tables I to III. Equation 14 as printed starts its sum at the return being forecast; the implementation starts at the last return known. The appendices were not read. The paper's own data (Goyal-Welch predictors, CRSP index) were not used, so its numbers are not reproduced here.
- **The other references** (Driscoll and Kraay, Hansen and Hodrick, Kelly, Malamud and Zhou, MacKinnon, Nielsen and Webb) were checked as bibliographic records only; what this guide takes from them is the standard result each is known for.

## References

- Driscoll, J. C. and Kraay, A. C. (1998). Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data. *Review of Economics and Statistics* 80(4), 549-560.
- Hansen, L. P. and Hodrick, R. J. (1980). Forward Exchange Rates as Optimal Predictors of Future Spot Rates: An Econometric Analysis. *Journal of Political Economy* 88(5), 829-853.
- Kelly, B., Malamud, S. and Zhou, K. (2024). The Virtue of Complexity in Return Prediction. *Journal of Finance* 79(1), 459-503.
- Liao, Y., Ma, X., Neuhierl, A. and Schilling, L. (2025). The Uncertainty of Machine Learning Predictions in Asset Pricing. arXiv:2503.00549.
- MacKinnon, J. G., Nielsen, M. Ø. and Webb, M. D. (2023). Cluster-Robust Inference: A Guide to Empirical Practice. *Journal of Econometrics* 232(2), 272-299.
- Nagel, S. (2025). Seemingly Virtuous Complexity in Return Prediction. Becker Friedman Institute Working Paper 2025-104.
