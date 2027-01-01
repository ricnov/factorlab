# What rates, oil and the dollar do to a list of shares

The risk model says how far a list can stray from its index and divides that distance into industries,
styles and the shares' own risk. It has no word for the question people ask when the news are about bond
yields or the oil price: *what do my holdings do when the ten-year yield rises, that the market does not
do?* `factorlab.risk.macro_reading` answers it from the past year of today's weights, in units that can
be checked against the news, and says how much such an answer has been worth.

The account page of the daily script (`--account fineco`) shows it for the holdings after the orders of
the day. No pick and no order depends on it.

## In Python

```python
from factorlab.data.sources import FredClient
from factorlab.risk import backcast_returns, macro_reading
from factorlab.risk.characteristics import macro_shocks

levels = FredClient().macro_levels(start="2025-06-01")        # rate (10-year Treasury), oil, dollar
shocks = macro_shocks(levels, returns.index)                    # change of the yield, log returns of the prices

held = backcast_returns(weights, returns)                       # what today's weights did on every past day
reading = macro_reading(held, shocks, market=index_returns)     # one year, weekly sums, the market held
print(reading.table)
```

| Column | Meaning |
| :--- | :--- |
| `slope` | Return per unit of the shock: per percentage point of a yield, per unit of log return of a price |
| `std_error`, `t_stat` | Margin of error of the slope and the slope in units of it |
| `typical_move` | One standard deviation of the series over a month (`horizon=21` bars), in the window |
| `effect`, `effect_error` | Return of the list on such a move up, with the market and the other series unchanged |
| `trust`, `expected` | Share of such a reading that came back in the following six months, and `effect * trust` |
| `direction_held` | How often the direction of such a reading held in the following six months |

`backcast_returns` leaves a share without a return out of that day and scales the rest up, as long as
nine tenths of the weights have one, so a share listed eight months ago does not cost the list its history.

The regression is the one behind `macro_sensitivities`: returns and shocks summed over five bars (series
of different markets are not quoted at the same hour), over the last 252 bars, with the market's return
held. Without the market a reading mostly repeats the list's beta, because every macro series moves with
the equity market. The series are read together, so each effect is "with the others unchanged"; two
series that move together (two yields) share what they have in common arbitrarily and get wide margins.

## On the account page

`account_macro_reading(data, weights, shocks, day)` does the same for an account: returns in the
account's currency, the index mix as the market (the indices at their own closes, since the index funds
of the mix close in Milan hours before New York), cash as a holding that does not move, and the
currencies of the account's foreign markets added from its own exchange rates. The daily script reads
the ten-year Treasury yield and the oil price from FRED, which needs no key.

| When this rises | A month's usual move | The holdings did | Give or take | Expect | Lean | Direction held |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| US 10-year yield | +0.21 points | -0.62% | 0.24% | -0.34% | likely | 77 in 100 |
| Oil price | +9.5% | +0.10% | 0.21% | +0.06% | none to speak of | 57 in 100 |
| Dollar against the euro | +1.4% | +0.31% | 0.19% | +0.17% | weak | 68 in 100 |

(An illustration of the layout, not a result.) The first row reads: in a month the yield usually moves
by about a fifth of a point; on such a rise the holdings lost 0.62% of the account more than the index
mix, give or take 0.24%; of readings this clear, a bit more than half came back, so expect about -0.34%;
and the direction of such a reading held in 77 of 100 cases. On a fall of the yield, the opposite.

If FRED does not answer, the holdings are read against the currencies alone and a note on the page says
so. If the reading fails altogether, the section is left out and the orders are written as usual.

## How far to trust it

An estimate from one year of returns is mostly noise for a diversified list, so the reading was put to
the test before it went on a page. S&P 500, with the members of each past day: every month from January
2016 to mid-2026, thirty random lists of ten shares, one list of ten from each sector and the ten
highest and lowest shares on five styles (momentum, beta, size, book to price, residual volatility).
Each list was read on the year before against the ten-year Treasury yield, the oil price and the dollar
index, and read again on the six months after, with the same shares. 16,008 readings.

| Size of the reading, in margins of error | Readings | Share that came back | Direction held |
| :--- | ---: | ---: | ---: |
| below 1 | 8,322 | not measurable, the readings are tiny | 56% |
| 1 to 2 | 4,790 | 0.56 | 67% |
| 2 to 3 | 1,879 | 0.54 | 77% |
| 3 to 4 | 602 | 0.55 | 81% |
| above 4 | 415 | 0.77 | 92% |

- **A bit more than half of a reading comes back.** Over all readings the following six months gave
  0.62 of the reading (standard error 0.05 over the months). By series: yield 0.62, oil 0.67, dollar 0.50.
  Random lists 0.54, lists of one sector 0.61. From 2021 on the share was lower (0.46 to 0.64 by size of
  the reading) than before (0.60 to 0.75).
- **That is what one year of noise costs, no more.** The readings were 1.6 times as dispersed, in margins
  of error, as readings against series that have nothing to do with the returns (next point), which puts
  64% of their variance down to real differences between lists and 36% to the noise of the estimate. An
  estimate of that quality comes back at 0.64 of its size if the true sensitivity does not change at all.
  It came back at 0.62: over six months the sensitivities of a list changed little, and the reason to
  expect less than the reading is the noise of one year, which a longer window would trade against an
  older picture of the shares.
- **Lists of five and of twenty shares gave the same table** (0.51 to 0.74 and 0.56 to 0.72 from one
  margin of error on; direction held 55% to 95% and 57% to 92%).
- **One reading in five stands out.** 19% of the readings were more than 1.96 margins of error from
  zero, against 4.4% for the same series moved in time by more than two years, which have nothing to do
  with the returns they were set against. The three series accounted for 12% of what a list did beyond
  the market, the moved series for 4%.
- **The usual size is small.** Half of the readings were below 0.4% of the list for a month's usual move
  of the series, a tenth above 1.3%.

`TRUST_BY_T` holds the table the `trust` and `direction_held` columns are read from (0.55 below four
margins of error, 0.70 above; 57%, 68%, 77%, 83% and 92%, the three list sizes taken together). Pass `trust=None` for a single share or for
anything else the table was not measured on.

## The margin of error

Sums of five bars overlap, so their errors are correlated over four bars. The textbook remedies
(Hansen and Hodrick's, or Newey and West's) were too narrow on this problem: of the readings against the
moved series, 8.9% were more than 1.96 margins from zero where 5% are allowed, and the t-statistics had a
standard deviation of 1.16. One year of weekly sums is about fifty separate observations for five
coefficients, and a fitted residual is smaller than the error it stands for, the more so the more its
bar weighs in the fit. MacKinnon and White's correction (HC3) divides each residual by one less its
leverage. Here a bar shares its data with four neighbours, so it is given five times its own leverage.
With that the moved series gave 4.4% (lists of ten), 4.3% (five) and 5.8% (twenty), and a standard
deviation of 0.96 to 1.01.

## What it does not know

- The table was measured on lists of US shares against the S&P 500, in dollars. An account in euro over
  two markets, with funds, was not measured: the page uses the same table as the best there is.
- It describes the holdings. It does not forecast yields, oil or currencies, and a lean is not a reason
  to trade: the risk model already counts most of it as industry and style risk.
- The window is one year. A list whose shares changed their business, or a market that changed its mind
  about what yields mean, is read on what it did before.
- FRED's oil price comes about a week late; the bars after its last quote are left out.
- Sensitivities of single shares are far noisier than those of lists, and as styles of a risk model
  they must beat a placebo (README, "Factors a Model Lacks").

## References

- Chen, N.-F., Roll, R., & Ross, S. A. (1986). Economic Forces and the Stock Market. *Journal of Business* 59(3), 383-403.
- Hansen, L. P., & Hodrick, R. J. (1980). Forward Exchange Rates as Optimal Predictors of Future Spot Rates. *Journal of Political Economy* 88(5), 829-853.
- Newey, W. K., & West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3), 703-708.
- MacKinnon, J. G., & White, H. (1985). Some Heteroskedasticity-Consistent Covariance Matrix Estimators with Improved Finite Sample Properties. *Journal of Econometrics* 29(3), 305-325.
