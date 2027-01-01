# A short list of stocks to buy

An investor who only buys, holds ten or twenty stocks and pays 0.2% to 0.5% a trade cannot use a long-short study as it is. `factorlab.research.top_picks` has the three parts that change: a rule that hardly trades, a forecast that lasts as long as the position, and a comparison that tells good stocks from risky ones.

What came out on the members of the S&P 500 from February 2016 to December 2026, with 132 factors and models trained on past data only (standard errors in brackets):

- **Sell late. This is the solid part.** Keeping a stock until it falls into the lower half of the ranking, instead of renewing the list every month, is worth 4% to 7% a year when a trade costs 0.5% (1.3% to 2.2%). Nearly all of it is saved costs, so at 0.05% a trade nothing can be seen.
- **Teach the model a longer horizon, with market and beta taken out: promising, not proven.** The average of three such models (one, three and six months) earned 5.2% (3.4%) and 4.7% (3.2%) a year above the average member after costs, for lists of 10 and 20 stocks. The usual model, trained on return ranks one month ahead, earned 1.3% (2.6%) and 0.5% (2.5%) with the same selling rule. The difference is +3.9% (2.3%) and +4.3% (2.0%), but most of it is other industries and styles: against stocks with the same exposures it is +0.9% (1.9%) and +1.1% (1.3%).
- **No list here shows skill in picking stocks.** The long horizons beat neither the average member nor the index by two standard errors, and not a list of the stocks with the highest beta, which needs no model and earned 17.1% (6.4%) and 12.0% (5.4%) a year above the average member thanks to a few semiconductor companies.
- **These numbers come out of a search** over 17 labels, two kinds of models and five selling limits on the same ten years. After a correction for that number no difference between models is significant.

How far a stock should be allowed to fall, given what a trade costs and how fast the scores fade, is worked out in [replacing top picks](replacing_top_picks.md), with an optimizer that applies it.

This is research, not advice.

## 1. How to use it

```python
from factorlab.research import buy_only_list, compare_picks, multi_horizon_scores
from factorlab.risk import FactorRiskModel

risk = FactorRiskModel(style_factors=styles, industry_col="industry", weight_col="mkt_cap", universe_col="in_universe").fit(panel)
members = panel["in_universe"]

score = multi_horizon_scores(factors, panel["ret"], risk, horizons=(21, 63, 126), universe=members)       # past data only

picks = buy_only_list(score, panel["ret"], n=20, exit_share=0.5, review_every=5, cost_bps=20, universe=members)
picks.weights.iloc[-1]      # what the list holds today
picks.trades.tail()         # the last purchases and sales, with the rank of the stock on the day

test = compare_picks({"usual": old_score, "long horizons": score}, panel["ret"], risk, n=(10, 20), cost_bps=20,
                     universe=members, benchmark=index_return)
test.table                  # returns above the average stock, above stocks of the same risk, above the index, by score and size
test.against                # every score against the first, with standard errors
```

**The rule** (`buy_only_list`). The list is read every `review_every` days and traded `lag` days later. A stock is sold when it ranks below `exit_share` of the members or has left the index. A stock without a price or a score on the day is left alone. The money buys the best stocks not yet held, in equal parts, and nothing else is touched. The cost is paid on every purchase and on every sale. This is the buy/hold spread that Novy-Marx and Velikov (2019) find to be the most effective of the simple ways to save trading costs, taken to the size of a list.

**The forecast** (`multi_horizon_scores`). For each horizon the label is the forward return with market and beta taken out, in units of the stock's own risk (`hedged_labels`, see `hedged_learning.md`). The model is fitted on it with `walk_forward_combination`, which leaves out the days whose outcome was not known yet. The scores of the horizons are standardized, averaged, and averaged again over the last 21 days. Any scikit-learn regressor can take the place of the ridge regression (`estimator=`). Blitz, Hanauer, Hoogteijling and Howard (2023) find on US stocks that since 2004 models trained on one month lose their profit to turnover, while those trained on three to twelve months, with an efficient portfolio construction, keep more of it. They also find that the longer horizons lean on slow styles such as value and quality, which fits what is found here.

**The comparison** (`compare_picks`).

- `active_net` is the return above the average member in equal amounts, after costs. `above_benchmark` is the same against an index you pass.
- `style` is what stocks of the same beta and specific volatility earned above the average on those days, and `selection` the rest. The return of a stock with given exposures comes from a regression across the members on every day, without the stock itself. Daniel, Grinblatt, Titman and Wermers (1997) made such benchmarks from groups of similar stocks. A list of extremes sits at the edge of its groups, which is why a regression is used here.
- `specific_net` compares with stocks that have the same exposures to every factor of the risk model, industries included. What is left is the choice of single stocks.
- `test.against` has the differences between scores for all three measures.
- `control: highest beta` and `control: highest specific risk` are lists that need no model. They show how much a few lucky names can earn in a sample, also in `selection`. A score that does not beat them has not shown that it finds good stocks.
- The result of ten names is mostly luck. The members are split twelve times into two random halves, a list is held in each half, and the 24 lists are averaged. This makes the result depend less on ten names. It adds no years, and the stocks that dominate a market are in the halves of every score: `five_best` and `names` show how much of the selection came from five stocks. A list drawn from half of the members is not quite the list of the best of all; `n_splits=0` runs that one.

## 2. Four scores on the S&P 500

```bash
python examples/top_picks_real_prices.py                      # builds the panel (15 minutes when cold)
python examples/top_picks_real_prices.py --panel panel.pkl    # a panel saved before
python examples/top_picks_real_prices.py --offline            # simulated market, no network, half a minute
```

The same ridge regression on the same 132 factors, taught four things:

- *return rank, 1 month*: the rank of the stock's return over the next 21 days, what most studies train on;
- *hedged, 1 month*: that return with market and beta taken out, in units of the stock's own risk;
- *hedged, 1 to 6 months*: the average of three such models for 21, 63 and 126 days, averaged over the last 21 days;
- *top fifth, 1 month*: 1 for the fifth of the stocks with the best hedged returns of the month, 0 for the others.

Members on each day, departed companies included; models refitted every month on past data; lists read every five days, traded a day later, sold below the better half; 0.2% a trade; 11 February 2016 to 11 December 2026, 2,725 days. All numbers are returns a year after costs, except "of which risk", with standard errors in brackets:

| Score | Stocks | above the average | above the index | of which risk | same beta and volatility | first half | second half | same industry and styles | beta | traded a year |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| return rank, 1 month | 10 | +1.3% (2.6%) | +0.2% (2.1%) | -1.5% | +2.8% (2.2%) | +4.7% | +0.9% | +1.1% (1.3%) | 0.98 | 1.9x |
| return rank, 1 month | 20 | +0.5% (2.5%) | -0.7% (2.0%) | -1.3% | +1.8% (2.1%) | +2.9% | +0.7% | +1.0% (1.1%) | 0.99 | 2.3x |
| hedged, 1 month | 10 | +3.7% (3.0%) | +2.5% (2.2%) | -0.3% | +4.0% (2.8%) | +5.6% | +2.4% | +1.3% (1.5%) | 0.97 | 1.1x |
| hedged, 1 month | 20 | +2.7% (2.9%) | +1.5% (1.9%) | -0.8% | +3.4% (2.6%) | +4.2% | +2.7% | +1.1% (1.2%) | 0.94 | 1.4x |
| hedged, 1 to 6 months | 10 | +5.2% (3.4%) | +4.0% (2.2%) | -1.1% | +6.3% (3.0%) | +5.8% | +6.8% | +2.0% (1.9%) | 0.89 | 0.4x |
| hedged, 1 to 6 months | 20 | +4.7% (3.2%) | +3.6% (1.9%) | -1.1% | +5.9% (2.7%) | +5.7% | +6.0% | +2.1% (1.3%) | 0.90 | 0.5x |
| top fifth, 1 month | 10 | +16.9% (6.3%) | +15.7% (5.3%) | +2.5% | +14.4% (5.3%) | +11.9% | +17.0% | +9.3% (3.3%) | 1.23 | 0.2x |
| top fifth, 1 month | 20 | +13.3% (5.4%) | +12.1% (4.6%) | +2.8% | +10.5% (4.2%) | +7.0% | +14.1% | +7.2% (2.6%) | 1.24 | 0.2x |
| *control: highest beta* | 10 | +17.1% (6.4%) | +15.9% (6.1%) | +5.8% | +11.3% (4.2%) | +6.7% | +15.9% | +9.5% (3.0%) | 1.43 | 0.2x |
| *control: highest beta* | 20 | +12.0% (5.4%) | +10.8% (5.3%) | +6.2% | +5.8% (2.7%) | +0.6% | +11.0% | +5.6% (1.9%) | 1.44 | 0.2x |
| *control: highest specific risk* | 10 | +9.9% (5.2%) | +8.7% (5.2%) | +2.2% | +7.7% (3.5%) | +5.6% | +9.9% | +7.7% (2.9%) | 1.27 | 0.2x |
| *control: highest specific risk* | 20 | +5.6% (4.6%) | +4.4% (4.6%) | +1.7% | +3.9% (2.7%) | +1.1% | +6.7% | +4.5% (2.0%) | 1.24 | 0.2x |

"Of which risk" is what stocks of the same beta and volatility earned above the average member; the two halves are those of the column before them and meet in July 2021.

- **The long horizons against the usual model**: +3.9% (2.3%) and +4.3% (2.0%) a year. The lead is positive in both halves of the sample, but in the first it is within the noise (+1.6% (2.8%) and +2.9% (2.6%)). By point estimates about half comes from the hedged label and half from the longer horizons; neither step is significant alone.
- **Against the controls they do not win**: -11.8% (6.2%) and -7.3% (5.3%) a year against the list sorted on beta. What can be said for them is a beta of 0.9 instead of 1.4 and a smaller deepest fall (below).
- **Against stocks of the same industry and styles** 2.0% (1.9%) and 2.1% (1.3%) a year are left, nearly all of it in the second half of the sample.
- **They hold on to their stocks**: a position lasts 4.4 and 3.8 years, one of the usual model 1.1 and 0.9 years (all time held over the number of sales).
- **Five stocks matter a great deal.** For the long horizons they are Eli Lilly, Seagate, Broadcom, Netflix and MSCI (ten stocks), which brought 5.6% a year of the 6.4% of selection before costs.
- **The model of the winners earns what the list sorted on beta earns**, because both hold NVIDIA, AMD and Micron. Beta and volatility themselves explain only 2.5% of its 16.9%; most of the rest is a few companies. So a large `selection` is no proof of skill either. A plain sort on beta shows 11.4% of it.

**What it was like to hold.** The mean return a year, the volatility, the deepest fall, the deepest fall behind the average member and the time from the start of that fall to the day it was made up:

| | return | volatility | deepest fall | behind the average member | from, until |
| :--- | ---: | ---: | ---: | ---: | :--- |
| the average member | 14.5% | 18% | -40% | | |
| the index | 15.7% | 18% | -34% | -19% | March 2020, July 2024 |
| long horizons, 24 lists of 10 | 19.7% | 20% | -32% | -25% | May 2020, February 2024 |
| long horizons, 24 lists of 20 | 19.2% | 20% | -33% | -23% | May 2020, January 2024 |
| long horizons, one list of 20 on all members | 19.1% | 21% | -32% | -26% | May 2020, June 2024 |
| highest beta, 24 lists of 20 | 26.5% | 33% | -43% | -38% | June 2026, not yet |

The one list of twenty is what an investor would have held: +4.6% (3.6%) above the average member, tracking error 13%, -10% in 2016, -9% in 2022 against the average member. Falling behind for two years and needing two more to make it up is part of holding such a list.

## 3. What the model is taught

The same data and rule, other labels. Return above the average member after costs, and above stocks with the same exposures to all factors of the risk model, for lists of 10 and 20:

| Label | Horizon | above the average, 10 | 20 | same exposures, 10 | 20 | traded a year |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| return rank | 1 month | +1.1% | +0.3% | +1.7% | +0.7% | 1.9x to 2.2x |
| return rank | 3 months | -0.2% | -0.2% | -0.2% | -0.2% | 1.1x to 1.3x |
| return rank | 6 months | +4.1% | +2.3% | +2.6% | +1.3% | 0.7x to 0.8x |
| return rank | 1, 3 and 6 months | +2.0% | +0.6% | +0.6% | -0.1% | 0.8x to 1.0x |
| hedged | 3 months | +5.3% | +3.2% | +2.5% | +0.8% | 0.5x to 0.7x |
| hedged | 6 months | +4.4% | +3.9% | +2.2% | +1.5% | 0.4x to 0.5x |
| hedged | 3 and 6 months | +3.8% | +3.6% | +1.8% | +1.2% | 0.5x |
| hedged | 1, 3 and 6 months | +5.1% | +3.9% | +2.2% | +1.4% | 0.5x to 0.6x |
| hedged | the same, averaged over 21 days | +5.0% | +4.7% | +2.1% | +1.5% | 0.4x to 0.5x |
| hedged, industries too | the same | +1.9% | +2.3% | +1.1% | +1.9% | 0.6x |
| hedged, all risk factors | the same | +1.8% | +1.4% | +2.1% | +1.7% | 1.4x to 1.5x |
| hedged, not divided by own risk | 1 month | +2.4% | +2.5% | 0.0% | +0.3% | 1.1x to 1.3x |
| the same, returns below the middle set equal | 1 month | +1.0% | +3.1% | -1.0% | +0.9% | 1.2x to 1.4x |
| top fifth, in units of own risk | 1 month | +6.9% | +3.8% | +3.9% | +1.6% | 1.4x to 1.8x |
| top tenth, in units of own risk | 1 month | +9.4% | +5.1% | +5.8% | +2.5% | 1.0x to 1.3x |
| top fifth | 1 month | +13.2% | +12.2% | +7.1% | +7.2% | 0.2x |
| top tenth | 1 month | +12.5% | +9.1% | +8.8% | +6.1% | 0.2x |
| *control: highest beta* |  | +15.8% | +11.5% | +9.8% | +5.9% | 0.2x |
| *control: highest specific risk* |  | +8.6% | +4.3% | +7.7% | +4.3% | 0.2x |

Costs are 0.2% of every trade. The days (from 9 March 2016) and the random halves are others than in section 2, which moves the rows of the longer horizons by a few tenths of a percent and those of the winners by up to 4%. The standard errors are 2.5% to 3.5% for the first two columns and 1% to 2% for the next two; for the rows of the winners and the controls they are 4% to 6% and 2% to 3%.

- **The hedged label and the longer horizon together** are ahead of the usual model by about 3% to 4% a year in every version (standard errors 2.1% to 2.4%). With return ranks the longer horizons help only at six months, and the average of the three does not. The average is not the best row; it is there so that nobody has to choose a horizon.
- **Boosted trees look the same.** Trained on the hedged label over the three horizons they earned +6.6% and +5.5%, their own usual version +1.7% and +1.0% (difference +4.8% (3.3%) and +4.5% (2.8%)). They pick from the same stocks in the same years and their lists move with those of the ridge regression (correlation of the returns above the average member 0.8 to 0.9), so this is not a second confirmation. Between the two kinds of models no difference can be seen, and mixing them gives no more than each alone. (Days from 11 January 2017.)
- **Taking more out of the label does not help.** With industries or all factors hedged the model finds less, and what is left after matching all exposures is the same.
- **Teaching the model the winners is a trap.** A label that is 1 for the best fifth of the month and 0 for the rest finds the stocks that move most. Wolff and Echterling (2024) train classifiers on whether a stock beats the median, which should pull less to the extremes; it was not tried here.

These 17 labels were compared on the same ten years, so the best of them looks better than it is.

## 4. When to sell

Five limits were tried: the share of the ranking a stock may fall to before it is sold. The first column renews the list every month. Return above the average member after costs, by the cost of a trade:

| List | A trade costs | monthly renewal | best tenth | best quarter | better half | best three quarters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| *long horizons, 10 stocks: years held* | | 0.3 | 0.7 | 2.1 | 4.3 | 8.7 |
| long horizons, 10 stocks | 0.05% | +4.3% | +3.7% | +4.6% | +5.1% | +1.8% |
| long horizons, 10 stocks | 0.2% | +3.2% | +3.2% | +4.5% | +5.0% | +1.7% |
| long horizons, 10 stocks | 0.5% | +1.1% | +2.3% | +4.2% | +4.9% | +1.7% |
| *long horizons, 20 stocks: years held* | | 0.3 | 0.4 | 1.5 | 3.8 | 8.3 |
| long horizons, 20 stocks | 0.05% | +3.2% | +2.9% | +3.2% | +4.8% | +2.9% |
| long horizons, 20 stocks | 0.2% | +2.3% | +2.1% | +3.0% | +4.7% | +2.9% |
| long horizons, 20 stocks | 0.5% | +0.5% | +0.4% | +2.6% | +4.6% | +2.8% |
| *usual model, 10 stocks: years held* | | 0.1 | 0.1 | 0.4 | 1.1 | 2.4 |
| usual model, 10 stocks | 0.05% | +0.3% | +1.7% | +0.8% | +1.3% | +0.3% |
| usual model, 10 stocks | 0.2% | -2.0% | -0.6% | 0.0% | +1.1% | +0.2% |
| usual model, 10 stocks | 0.5% | -6.4% | -5.1% | -1.6% | +0.5% | -0.1% |
| *usual model, 20 stocks: years held* | | 0.2 | 0.1 | 0.3 | 0.9 | 2.3 |
| usual model, 20 stocks | 0.05% | +0.5% | +0.9% | +0.1% | +0.6% | +1.3% |
| usual model, 20 stocks | 0.2% | -1.4% | -2.8% | -1.0% | +0.3% | +1.2% |
| usual model, 20 stocks | 0.5% | -5.4% | -10.1% | -3.1% | -0.4% | +0.9% |

- At 0.5% a trade the better half beats the monthly renewal by +6.9% (1.8%) and +5.0% (1.3%) a year for the usual model, and by +3.8% (2.2%) and +4.1% (1.7%) for the long horizons. A list that is renewed every month trades 6 to 15 times its value a year, so most of this is arithmetic.
- At 0.05% a trade the differences are +0.1% to +1.6% (standard errors 1.3% to 2.2%), within the noise.
- The exact limit is not established. One half is the best of the five in three of the four lists at 0.2% and 0.5%, for the usual model with 20 stocks it is three quarters, and a quarter already brings most of the gain. One half was chosen on these years.

## 5. The French portfolios

The long bench of `hedged_learning.md` (section 4 there: 195 portfolios of US stocks from the double sorts of the Ken French library, 30 features, a ridge regression) stands in for stocks. The portfolios are diversified, so there is less to find. It was looked at in the same study, so it is a second set of data and not an untouched test. The same rule, 0.2% a trade, October 1967 to October 2026, return above the average portfolio after costs:

| Label | Horizon | until 1999, 10 | 20 | since 2000, 10 | 20 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| return rank | 1 month | +13.8% | +11.6% | +0.6% | +0.2% |
| hedged | 1 month | +14.1% | +11.7% | +0.9% | 0.0% |
| hedged | 3 months | +14.3% | +12.1% | +1.6% | +1.2% |
| hedged | 6 months | +14.3% | +12.1% | +1.4% | +1.2% |
| hedged | 1 year | +14.3% | +12.2% | +1.6% | +1.3% |
| hedged | 1, 3 and 6 months, averaged | +14.3% | +12.2% | +1.4% | +1.1% |
| return rank | 1, 3 and 6 months, averaged | +14.2% | +12.0% | +1.4% | +1.0% |
| top fifth | 1 month | +14.2% | +11.9% | +1.5% | +1.2% |
| *control: highest beta* |  | +4.2% | +3.3% | -0.5% | -0.3% |
| *control: highest specific risk* |  | +2.0% | +2.4% | +0.4% | 0.0% |

- Since 2000 the longer horizons are ahead of the one-month model by 0.8% to 1.1% a year (standard errors 0.3% to 0.6%), and by about the same before 2016, in the years that do not overlap with the S&P 500 sample (+0.9% (0.6%) and +1.0% (0.4%)). For lists of ten about half of this is saved costs, for lists of twenty most of it.
- Here the hedged label adds nothing to the longer horizon, as in the long-short study of `hedged_learning.md`. What the two samples agree on is that the longer horizons trade less and are not worse before costs. That they forecast better is not shown.
- Before 2000 every model finds the same portfolios and earns the same. A lead of 12% to 14% a year at one fixed cost says more about the prices and trading costs of small stocks at the time than about models.
- Compared with the same exposures to all factors of the risk model, every model's list since 2000 is below zero after costs, the longer horizons by 0.2% to 0.6% a year.

No script of the repository reproduces this section.

## 6. What this means for a list of your own

1. Trade little. This is the one result that does not depend on the sample.
2. Forecast further ahead than a month. It costs nothing, trades less, and a published study on many more stocks points the same way. Do not expect the 5% of the table: against stocks of the same kind it was 2%, with a standard error as large.
3. Look at the list next to the `control` rows and next to the index. A list of ten large American stocks that beat the average stock in these years may be a bet on semiconductors.
4. Expect a list of ten to stray: the tracking error of a single list is 15% a year, so about one year in six falls behind the average stock by that much or more, and ten years do not tell a true advantage of 2% a year from none.
5. Few stocks make the difference. Bessembinder (2018) shows that the best 4% of listed companies account for the whole net gain of the US stock market over Treasury bills since 1926, and takes this as a reason why poorly diversified portfolios mostly lag. A list of ten will more often miss the few winners than hold them. Letting winners grow keeps those it finds; it does not find them.

## 7. Limits

- One market with members known on every day, the S&P 500. Nasdaq and Eurozone stocks and funds are not tested here (stocks of several exchanges need `allow_closed_bars` in `multi_horizon_scores`, because their holidays differ). For the Eurozone there is no free list of past members, and a test on today's members flatters every rule.
- The index is made from the market values of the members in the panel and is not a fund. It did better than the average member in these years.
- Costs are one number per trade. A commission in percent, a currency exchange and a purchase tax can be passed per stock and day (`cost_bps` as a series), a minimum commission in money cannot. Returns are in dollars and before taxes on dividends and gains. A rule that sells late also pays the tax on gains later.
- Weights drift: a winner may grow to a large part of the list. In one list of twenty on all members the largest position was 13% on average and 29% at most, and the five largest together 41% on average and 61% on the last day. The optimizers of the library cap positions and control risk; `buy_only_list` does not.

## References

- Bessembinder, H. (2018). Do stocks outperform Treasury bills? *Journal of Financial Economics* 129(3), 440-457.
- Blitz, D., Hanauer, M. X., Hoogteijling, T. and Howard, C. (2023). The term structure of machine learning alpha. *Journal of Financial Data Science*.
- Daniel, K., Grinblatt, M., Titman, S. and Wermers, R. (1997). Measuring mutual fund performance with characteristic-based benchmarks. *Journal of Finance* 52(3), 1035-1058.
- Novy-Marx, R. and Velikov, M. (2019). Comparing cost-mitigation techniques. *Financial Analysts Journal* 75(1), 85-102.
- Wolff, D. and Echterling, F. (2024). Stock picking with machine learning. *Journal of Forecasting* 43(1), 81-102.
