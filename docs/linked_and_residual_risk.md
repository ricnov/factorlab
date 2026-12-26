# Risk between markets, inside industries, and after a shock

Three extensions of `FactorRiskModel`, each for one place where its forecasts are measurably wrong, and what was tried and left out. The ideas come from Paleologo (2025); the tests are on the S&P 500 (point-in-time members) and on the Eurozone members of the STOXX Europe 600, with every rule written down before its result. QLIKE is the loss of a variance forecast, lower is better; a difference of -0.03 is about what a variance that is wrong by a quarter costs.

| Where the model is wrong | Extension | On by default |
| :--- | :--- | :--- |
| US and Eurozone stocks of one industry or one style move together, and two separate models do not know it | `link_factor_covariances` | in the private account (`account_inputs(link=True)`) |
| Ten stocks of one narrow industry move together more than 12 broad industries explain | `ResidualFactorOverlay` | no |
| After a shock the volatility forecast for the next month stays at the level of today | `FactorRiskModel(regime_persistence=...)` | no |

## 1. Two markets, one account

Every market has its own risk model, fitted on its own trading days. An account that holds stocks of both was forecast with the correlation of the two market indices and the exchange rate only: a US semiconductor maker and a European one were independent beyond their markets.

`link_factor_covariances` fills in the covariance between the factors of one market and those of the other, from sums of five daily returns because Frankfurt closes before New York. The block is turned so that a portfolio inside one market keeps exactly the risk its own model gives it.

```python
from factorlab.risk import link_factor_covariances

joint = link_factor_covariances(                      # rows and columns: (market, factor)
    {"us": us_model.factor_covariance(day), "euro_area": ea_model.factor_covariance(day)},
    {"us": us_model.factor_returns_.loc[:day], "euro_area": ea_model.factor_returns_.loc[:day]},   # nothing later
)
```

Lists of ten stocks, five in each market, against the two indices, 125 months from 2016 to 2026:

| Lists | Correlation of the two halves of the list | Forecast before | Forecast linked | QLIKE, linked minus before |
| :--- | ---: | ---: | ---: | ---: |
| Same industry | 0.22 | 0.03 | 0.17 | -0.032 (se 0.009) |
| Last year's winners | 0.22 | 0.00 | 0.21 | -0.056 (se 0.012) |
| Low volatility | | | | +0.005 (se 0.006) |
| Random | | | | -0.003 (se 0.001) |

An optimizer that knows the link chooses a better spread list: with 40 US and 40 Eurozone candidates of the highest momentum, active volatility was 18.4% a year instead of 19.4% (variance -35 squared points, se 10.5), at the same return (-0.1% a year, se 0.9%). Results have the same sign in both halves of the period. For 6% of the Eurozone member months no price was found; most of these are companies that no longer trade.

The private account uses this automatically when both markets come with a factor model (`info["linked"]` says so); `account_inputs(link=False)` gives the old risk back.

## 2. Ten stocks of one narrow industry

What a narrow industry shares is left in the specific returns of a model with broad industries, and the model takes specific returns as independent. For ten random stocks of one two-digit SIC group the specific part of the variance was 1.70 times the forecast; for the ten most correlated stocks of the index more than twice.

`ResidualFactorOverlay` adds the first principal components of the standardized specific returns to a fitted model as factors. The specific variance of every single stock stays what it was; only its split into a common and an own part is new, and every optimizer takes the result like the model itself.

```python
from factorlab.risk import ResidualFactorOverlay

overlay = ResidualFactorOverlay(model, n_factors=10)
overlay.factor_structure(day, names)
```

| Realised over predicted specific variance | 12 industries | + 10 components | 24 industries | + 10 components |
| :--- | ---: | ---: | ---: | ---: |
| Ten stocks of one two-digit SIC group | 1.70 | 1.18 | 1.28 | 1.10 |
| The ten most correlated stocks | 2.36 | 1.14 | 1.91 | 1.09 |

Finer industries do most of the work and should come first (`fold_thin_groups` keeps the thin ones together). For random lists and for momentum lists the components change nothing, and the minimum-variance portfolio gains little (13.2% to 13.0% volatility with 24 industries, t -1.6). It is an option for judging and building concentrated lists, not a new default.

## 3. A multiplier that returns to normal

The volatility regime adjustment multiplies all variances by the recent ratio of realised to predicted. Its forecast for the next month is the ratio of today, although such ratios fade. With `regime_persistence` the multiplier returns to one at that rate per bar, and `horizon` averages the path:

```python
model = FactorRiskModel(..., regime_persistence=0.95, regime_gain=0.1, horizon=21)
```

With both numbers chosen every year on the past only (0.90 or 0.95, and 0.10 or 0.15), 2016 to 2026, against today's rule with the GARCH market factor on: lists of 20 against the average stock -0.024 one day ahead and -0.019 at 21 days (t -3.5 both, both halves), minimum-variance portfolio -0.025 and -0.026 (t -2.9 and -2.0). Portfolios of factors gain at one day and not reliably at 21 (second half +0.009), the total risk of a long-only list, which is mostly the market factor's own forecast, does not change. The realised volatility of the minimum-variance portfolio is the same: the forecast improves, the portfolio does not.

## 4. Tried and left out

| Idea | Result |
| :--- | :--- |
| Principal components of the specific returns by thresholding instead (sparse residual correlations) | As good for broad lists, and it does not fit the form the optimizers need |
| A learned forecast of the correlation of each pair of stocks from its past and shared industry codes | The most accurate for single pairs, no better for lists or portfolios |
| Worst past months of the factors, replayed on today's exposures, as a limit on the loss | No better than the normal line of the model's own volatility (126 months); without rescaling to today's volatility much worse |
| Specific risk from the day's range (open, high, low, close) as well as from the close | One day ahead -0.014 (t -2.2), but a short memory of the closing returns gives most of it (difference -0.003, t -1.0); at 21 days nothing |
| Common disagreement of eight forecasting models as common forecast risk in the optimizer | The coefficient is far too large to be a forecast error and shows up for untrained models as well |
| The recent return of momentum as a signal for when short-term reversal pays | t 2.3 on 1926 to 2015 where 3 was asked for, nothing after a delay of one day |

## References

- Burns, P., Engle, R. F. & Mezrich, J. (1998). Correlations and volatilities of asynchronous data. *Journal of Derivatives*, 5(4), 7-18.
- Fan, J., Liao, Y. & Mincheva, M. (2013). Large covariance estimation by thresholding principal orthogonal complements. *Journal of the Royal Statistical Society: Series B*, 75(4), 603-680.
- Paleologo, G. A. (2025). *The Elements of Quantitative Investing*. Wiley. Sections 4.4, 6.3, 6.4 and 6.6.
