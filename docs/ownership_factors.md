# Factors from insiders, fund holdings and the text of annual reports

None of the catalogue's 137 factors held on the S&P 500 from 2016 to 2026 after costs and multiple testing, and nearly all of them are transformations of prices, volumes and accounts. This guide tests ten factors on information the library had never used: what insiders do with their own shares, what investment managers report to the SEC, and what companies write about their business. All of it is free and public.

**Result: none of the ten passes.** The factors, their signs, the holding periods and the pass marks were written down on 26 December 2026 before any return was computed.

- **`abnormal_fund_ownership` comes closest**: buy the stocks that hedge-fund-like managers hold more of than they used to, sell those they hold less of. It earned 3.3% a year after costs, Sharpe ratio 0.68, with an alpha against the market and eight styles at t = 3.0. Among the eight factors tried in its window, luck alone gives a result this good about one time in 16 (p = 0.06; the pass mark was 0.04). Across the 147 factors tried on these stocks so far, luck alone would give a best Sharpe ratio of 0.80.
- The other nine are further away. Insiders' purchases and sales, broken selling habits and the breadth of ownership earn 1% to 2% a year with t-statistics below 1. The size of a position in the managers' books and the returns of companies with a similar business lose money.
- With 1.03 as the smallest true Sharpe ratio that this test finds with 80% certainty, "does not pass" means "not shown here".

## 1. The factors

| Factor | Definition | Hold | After |
| :--- | :--- | ---: | :--- |
| `insider_opportunistic_trading` | purchases less sales of officers and directors over a quarter, over market value; without insiders who trade every year in the same month and without plans fixed in advance | 21 days | Cohen, Malloy and Pomorski (2012) |
| `insider_silence` | insiders who sold in the same month two years running and did not this year, less the same for purchases | 21 days | Hong and Li (2019) |
| `abnormal_fund_ownership` | share of the company held by focused managers, less its mean of the four quarters before | 63 days | Chen, Da and Huang (2019) |
| `fund_conviction` | size of the position against the average position of the same manager, mean over the focused managers that hold it | 63 days | Antón, Cohen and Polk (2021) |
| `ownership_breadth_change` | change of the number of managers that hold the stock | 63 days | Chen, Hong and Stein (2002) |
| `net_arbitrage_trading` | `abnormal_fund_ownership` less abnormal short interest | 63 days | Chen, Da and Huang (2019) |
| `informed_agreement` | NEW: mean rank of what funds, short sellers and insiders do | 63 days | factorlab |
| `asymmetric_residual_reversal` | last month's returns not explained by industry and seven characteristics, falls at 0.4 of their size, without earnings days (sign: minus) | 5 days | Baldi-Lanfranchi, Collin-Dufresne and Daniel (2026) |
| `text_peer_momentum` | returns of the 20 companies whose annual report describes the most similar business, less the own industry's | 21 days | Hoberg and Phillips (2018) |
| `unshared_peer_momentum` | NEW: the same, with less weight on peers that have the same owners | 21 days | factorlab |

The first eight are in the catalogue (theme `ownership`, the reversal in `reversal`), so they can be computed on any panel that has the columns. The two text factors are not: they need 10,000 annual reports and earned less than nothing.

FOCUSED managers stand in for hedge funds, of which there is no free list: managers with 10 to 200 stocks that trade at least 20% of their book in an average quarter. How the data is loaded and dated: `docs/free_data_layer.md`, section "Insiders and investment managers".

## 2. The test

`examples/ownership_factors_real_prices.py`, on the point-in-time members of the S&P 500, prices to 11 December 2026:

- Buy the best fifth, sell the worst, equally weighted (rank weights for the two insider factors, which have many equal values), one day after the value is known. Costs per stock as in `docs/equity_factor_zoo.md`; the short side pays 30 basis points a year.
- Window A, from January 2016: the eight factors that need no short interest. Window B, from April 2019: the two that do.
- A factor passes if its net return is positive, its Romano-Wolf p-value is at most 4% among the eight of window A (1% among all ten in window B; together 5%), and its alpha against the market and eight known styles has a t-statistic of at least 2.

| Factor | Window | Gross | Net | Sharpe | t | Alpha t | IC (t) | Turnover | p | Verdict |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `insider_opportunistic_trading` | A | 2.4% | 1.7% | 0.24 | 0.9 | 1.1 | 0.009 (1.4) | 14x | 0.65 | not shown |
| `insider_silence` | A | 2.4% | 1.7% | 0.29 | 0.9 | 0.2 | 0.016 (2.5) | 13x | 0.61 | not shown |
| `abnormal_fund_ownership` | A | 3.9% | 3.3% | 0.68 | 2.4 | 3.0 | 0.024 (3.7) | 12x | 0.06 | not shown |
| `fund_conviction` | A | -1.3% | -1.9% | -0.23 | -0.8 | -2.2 | 0.006 (0.5) | 11x | 0.95 | not shown |
| `ownership_breadth_change` | A | 2.1% | 1.3% | 0.10 | 0.4 | 0.7 | 0.012 (0.7) | 15x | 0.79 | not shown |
| `asymmetric_residual_reversal` | A | 3.0% | 0.3% | 0.03 | 0.1 | -0.1 | 0.007 (1.8) | 77x | 0.86 | not shown |
| `text_peer_momentum` | A | -1.8% | -3.0% | -0.28 | -1.0 | -0.7 | -0.008 (-1.1) | 30x | 0.95 | not shown |
| `unshared_peer_momentum` | A | -1.6% | -2.8% | -0.27 | -1.0 | -0.7 | -0.008 (-1.1) | 30x | 0.95 | not shown |
| `net_arbitrage_trading` | B | 2.1% | 1.3% | 0.21 | 0.6 | 1.2 | 0.014 (1.7) | 13x | 0.81 | not shown |
| `informed_agreement` | B | 3.0% | 2.3% | 0.49 | 1.4 | 1.8 | 0.024 (3.5) | 14x | 0.41 | not shown |

Returns are per year. `IC` is the mean daily rank correlation of the value with the return that follows.

### Net Sharpe ratio by period

| Factor | 2016 to Feb 2020 | Covid crash | May 2020 to 2021 | 2022 | 2023 to Mar 2025 | Tariff shock | From Jun 2025 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `insider_opportunistic_trading` | 0.23 | 0.11 | 0.44 | 0.40 | 0.14 | -0.34 | 0.17 |
| `insider_silence` | 0.66 | 4.09 | 0.09 | -0.96 | 0.64 | 3.51 | -0.30 |
| `abnormal_fund_ownership` | 0.89 | -0.47 | 0.17 | 1.56 | 0.31 | -1.22 | 1.15 |
| `fund_conviction` | -0.50 | 0.75 | -0.71 | -0.76 | 0.77 | 3.45 | -0.42 |
| `ownership_breadth_change` | 0.08 | 2.75 | -0.53 | -0.09 | 0.73 | 5.84 | -0.24 |
| `asymmetric_residual_reversal` | 0.65 | 0.32 | 0.46 | -0.04 | -0.13 | -1.94 | -0.80 |
| `text_peer_momentum` | -0.22 | 0.37 | -1.23 | 0.00 | -0.51 | -0.82 | 0.25 |
| `unshared_peer_momentum` | -0.18 | 0.37 | -1.22 | -0.03 | -0.52 | -0.80 | 0.24 |
| `net_arbitrage_trading` | 1.20 | -0.39 | -0.71 | 1.90 | 0.41 | 0.03 | 0.08 |
| `informed_agreement` | 0.72 | 1.06 | -0.73 | 2.92 | 0.68 | -1.14 | 0.20 |

The Covid crash and the tariff shock last about two months each, so their Sharpe ratios are rough.

### For an investor who only buys

Return a year above the equally weighted members:

| Factor | Buy the best fifth, after costs | Leave out the worst fifth, before costs |
| :--- | ---: | ---: |
| `insider_opportunistic_trading` | +0.6% (t 0.3) | +0.6% (t 1.9) |
| `insider_silence` | +1.4% (t 1.0) | +0.2% (t 0.7) |
| `abnormal_fund_ownership` | +1.6% (t 1.7) | +0.5% (t 2.2) |
| `fund_conviction` | -0.8% (t -0.7) | -0.2% (t -0.5) |
| `ownership_breadth_change` | +2.5% (t 1.2) | -0.2% (t -0.4) |
| `asymmetric_residual_reversal` | +1.1% (t 0.8) | +0.2% (t 0.4) |
| `text_peer_momentum` | -2.0% (t -1.2) | 0.0% (t -0.1) |
| `unshared_peer_momentum` | -1.9% (t -1.2) | 0.0% (t -0.1) |
| `net_arbitrage_trading` | +1.3% (t 1.1) | +0.1% (t 0.4) |
| `informed_agreement` | +1.2% (t 1.3) | +0.4% (t 1.7) |

No line reaches t = 2 after costs. Avoiding the fifth that the focused managers have sold was worth 0.5% a year before costs.

## 3. A closer look at `abnormal_fund_ownership`

These checks were made after the result was known. They describe it and can't change the verdict. Returns are per year and before costs.

| Long-short portfolio | Return | Sharpe |
| :--- | ---: | ---: |
| Focused managers (the factor) | 3.9% | 0.82 |
| All managers that file Form 13F | 0.4% | 0.07 |
| The managers that are not focused | -2.5% | -0.45 |
| The factor known a quarter later than it was | 4.0% | 0.86 |
| Change relative to the usual holding, in place of the difference | 3.9% | 0.85 |

- **It matters who buys.** The same measure on everybody else (index houses, banks, wealth managers) loses money. Chen, Da and Huang also find that other institutions trade the other way. This is the main reason to keep an eye on the factor.
- **It is slow.** With values a quarter older it earns the same, so the 45 days until the reports are public cost nothing here.
- **By calendar year** the net return ranges from -2.3% (2021) to +7.1% (2018 and 2022); two years of eleven are negative.
- **A second program**, written without the library's factor and backtest code, gives the same return before costs (3.95%).

What would settle it is time: the rule is fixed since 26 December 2026, and every quarter from now on is a test nobody has looked at.

## 4. Notes on the others

- **Insiders.** The largest US companies show few purchases: on an average day since 2016, 53% of the members had net insider sales in the last quarter, 38% nothing and 9% net purchases. Cohen, Malloy and Pomorski report 1.8% a month with equal weights and 0.8% with value weights, before costs, so more among smaller companies than these.
- **Position size.** Measured against the stock's weight in the market, as in one version of the paper, the factor was company size with the sign changed (rank correlation -0.89). The definition was changed to the manager's own average position before any return was computed.
- **Residual reversal.** The portfolio is turned over 77 times a year: 3.0% before costs becomes 0.3% after.
- **Similar companies.** The peers found in the text make sense (Nvidia: AMD, Qualcomm, Intel, Marvell; Delta: American, Alaska, Southwest, United), and their returns say nothing about the future in this sample. Two similar companies rarely have the same focused owners (median overlap 2%), so `unshared_peer_momentum` is nearly the same factor (correlation 0.998) and its idea remains untested.

## 5. Risk factors

In preparation.

## 6. Corrections and limits

- **Market values after spin-offs.** Yahoo lists spin-offs as share splits, and the panel's market values were wrong for a few months after 87 of them. The first run used those values; the tables here use the corrected ones. The first run gave the same ten verdicts (`abnormal_fund_ownership`: 3.1%, Sharpe ratio 0.64, p = 0.08).
- **CUSIPs.** Two of 732 tickers have no CUSIP and no fund data. The factors have a value on at least 98% of the member rows from 2016 on (the two factors with short interest: 95% in 2019).
- **Insider forms are typed by hand.** 887 of 386,000 trades had a price more than a factor of two away from that day's close and were left out.
- **One index, 10.9 years.** One standard error of a yearly Sharpe ratio is 0.30 in window A and 0.36 in window B. The test says nothing about smaller companies.
- **Focused managers are not hedge funds.** Citadel and Millennium hold too many stocks to be in the group, Berkshire trades too little.

## 7. Run it again

```bash
export SEC_USER_AGENT="Your Name you@example.com"  FINRA_API_CLIENT_ID=...  FINRA_API_CLIENT_SECRET=...
python examples/ownership_factors_real_prices.py                                    # builds the panel, downloads 4.5 GB once
python examples/ownership_factors_real_prices.py --panel panel.pkl --save result.pkl      # a panel saved before
python examples/ownership_factors_real_prices.py --offline                          # simulated market, no network
```

The example runs the eight factors of the catalogue; the p-values above are those of all ten.

