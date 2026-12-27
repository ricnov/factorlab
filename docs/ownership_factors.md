# Factors from insiders, fund holdings and the text of annual reports

None of the catalogue's 137 factors held on the S&P 500 from 2016 to 2026 after costs and multiple testing, and nearly all of them are transformations of prices, volumes and accounts. This guide tests ten factors on information the library had never used: what insiders do with their own shares, what investment managers report to the SEC, and what companies write about their business. All of it is free and public.

**Result: none of the ten passes.** The factors, their signs, the holding periods and the pass marks were written down on 26 December 2026 before any return was computed.

- **`abnormal_fund_ownership` comes closest**: buy the stocks that hedge-fund-like managers hold more of than they used to, sell those they hold less of. It earned 3.2% a year after costs, Sharpe ratio 0.65, with an alpha against the market and eight styles at t = 2.8. Among the eight factors tried in its window, luck alone gives a result this good about one time in 14 (p = 0.07; the pass mark was 0.04). **From 2000 to 2014 it lost 0.5% to 0.9% a year** (section 3). Across the 147 factors tried on these stocks so far, luck alone would give a best Sharpe ratio of 0.80.
- The other nine are further away. Insiders' purchases and sales, broken selling habits and the breadth of ownership earn 1% to 2% a year with t-statistics of at most 1. The size of a position in the managers' books and the returns of companies with a similar business lose money.
- For risk, one of four new exposures passes a test of its own: stocks crowded among these managers move together, by more than the risk model knew (section 5).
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
| `insider_opportunistic_trading` | A | 2.6% | 1.9% | 0.28 | 1.0 | 1.3 | 0.009 (1.5) | 14x | 0.63 | not shown |
| `insider_silence` | A | 2.1% | 1.4% | 0.23 | 0.7 | 0.0 | 0.016 (2.5) | 13x | 0.63 | not shown |
| `abnormal_fund_ownership` | A | 3.9% | 3.2% | 0.65 | 2.3 | 2.8 | 0.025 (4.2) | 12x | 0.07 | not shown |
| `fund_conviction` | A | -0.8% | -1.5% | -0.18 | -0.6 | -1.9 | 0.005 (0.4) | 11x | 0.91 | not shown |
| `ownership_breadth_change` | A | 1.8% | 1.0% | 0.07 | 0.3 | 0.4 | 0.013 (0.7) | 15x | 0.82 | not shown |
| `asymmetric_residual_reversal` | A | 2.9% | 0.2% | 0.02 | 0.1 | -0.1 | 0.007 (1.8) | 77x | 0.86 | not shown |
| `text_peer_momentum` | A | -1.8% | -3.0% | -0.28 | -1.0 | -0.7 | -0.008 (-1.1) | 30x | 0.91 | not shown |
| `unshared_peer_momentum` | A | -1.6% | -2.8% | -0.27 | -1.0 | -0.7 | -0.008 (-1.1) | 30x | 0.91 | not shown |
| `net_arbitrage_trading` | B | 2.4% | 1.6% | 0.26 | 0.7 | 1.3 | 0.016 (1.8) | 13x | 0.78 | not shown |
| `informed_agreement` | B | 3.1% | 2.3% | 0.51 | 1.4 | 1.9 | 0.027 (3.8) | 14x | 0.37 | not shown |

Returns are per year. `IC` is the mean daily rank correlation of the value with the return that follows. The SEC's insider files end on 30 September 2026, so the two insider factors are judged up to 2 November only.

### Net Sharpe ratio by period

| Factor | 2016 to Feb 2020 | Covid crash | May 2020 to 2021 | 2022 | 2023 to Mar 2025 | Tariff shock | From Jun 2025 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `insider_opportunistic_trading` | 0.26 | 0.07 | 0.46 | 0.35 | 0.28 | -0.33 | 0.21 |
| `insider_silence` | 0.66 | 4.10 | 0.09 | -0.98 | 0.53 | 3.51 | -0.55 |
| `abnormal_fund_ownership` | 0.82 | -0.46 | -0.38 | 1.71 | 0.30 | -1.66 | 1.46 |
| `fund_conviction` | -0.30 | 1.02 | -0.81 | -0.74 | 0.88 | 3.36 | -0.46 |
| `ownership_breadth_change` | -0.01 | 2.69 | -0.48 | -0.09 | 0.69 | 5.79 | -0.23 |
| `asymmetric_residual_reversal` | 0.65 | 0.32 | 0.45 | -0.04 | -0.13 | -1.94 | -0.80 |
| `text_peer_momentum` | -0.22 | 0.37 | -1.23 | 0.00 | -0.51 | -0.82 | 0.25 |
| `unshared_peer_momentum` | -0.18 | 0.37 | -1.22 | -0.03 | -0.52 | -0.80 | 0.24 |
| `net_arbitrage_trading` | 0.78 | 0.13 | -0.83 | 2.17 | 0.50 | 0.30 | 0.31 |
| `informed_agreement` | 0.98 | 1.10 | -0.95 | 3.27 | 0.61 | -1.16 | 0.36 |

The Covid crash and the tariff shock last about two months each, so their Sharpe ratios are rough.

### For an investor who only buys

Return a year above the equally weighted members:

| Factor | Buy the best fifth, after costs | Leave out the worst fifth, before costs |
| :--- | ---: | ---: |
| `insider_opportunistic_trading` | +0.6% (t 0.3) | +0.6% (t 2.0) |
| `insider_silence` | +1.4% (t 1.0) | +0.1% (t 0.6) |
| `abnormal_fund_ownership` | +1.7% (t 1.9) | +0.5% (t 1.9) |
| `fund_conviction` | -0.4% (t -0.4) | -0.2% (t -0.5) |
| `ownership_breadth_change` | +2.4% (t 1.1) | -0.2% (t -0.5) |
| `asymmetric_residual_reversal` | +1.1% (t 0.8) | +0.2% (t 0.4) |
| `text_peer_momentum` | -2.0% (t -1.2) | 0.0% (t -0.1) |
| `unshared_peer_momentum` | -1.9% (t -1.2) | 0.0% (t -0.1) |
| `net_arbitrage_trading` | +1.3% (t 1.1) | +0.2% (t 0.6) |
| `informed_agreement` | +1.7% (t 1.9) | +0.5% (t 1.9) |

No line reaches t = 2 after costs. The best fifth by `abnormal_fund_ownership` comes closest.

## 3. A closer look at `abnormal_fund_ownership`

These checks were made after the result was known. They describe it and can't change the verdict. Returns are per year and before costs.

| Long-short portfolio | Return | Sharpe |
| :--- | ---: | ---: |
| Focused managers (the factor) | 3.9% | 0.80 |
| All managers that file Form 13F | 1.7% | 0.32 |
| The managers that are not focused | -0.2% | -0.04 |
| The factor known a quarter later than it was | 3.9% | 0.83 |
| Change relative to the usual holding, in place of the difference | 4.4% | 0.97 |

- **It matters who buys.** The same measure on everybody else (index houses, banks, wealth managers) earns nothing. This is the main reason to keep an eye on the factor.
- **It is slow.** With values a quarter older it earns the same, so the 45 days until the reports are public cost nothing here.
- **By calendar year** the net return ranges from -4.5% (2021) to +7.5% (2022); 2021 and 2023 are negative and 2020 is zero.
- **A second program**, written without the library's factor and backtest code, gives the same return before costs (3.9%).

**It did not work before 2015.** The same measure was tested on 27 December 2026 on years nobody here had looked at, with the rule, the
main figure and the limits written down before the first result. It failed.

| A year, before costs | Oct 2000 to Dec 2014, 57 quarters | 2015 to 2026, measured the same way |
| :--- | ---: | ---: |
| Focused managers, ranking of the S&P 500, no bet on the market | **-0.9% (t -1.1)** | +2.2% (t 2.3) |
| the same with the mistakes repaired that a second reader found afterwards | -0.7% (t -0.8) | |
| the same by a second program from another copy of the reports | -0.5% (t -0.6) | +3.0% (t 2.5, to 2020) |
| Best fifth less all members, after costs (second program: -0.5%) | +0.5% (t 0.4) | +0.4% (t 0.6) |
| Managers that are not focused | -4.6% (t -3.1) | -1.5% (t -1.3) |

- **The limit was set beforehand**: *clearly weaker* if the upper end of the 95% range (one side) lies below 1.1% a year, half of what the same
  measurement shows for 2015 to 2026. It lies at +0.4%, +0.8% and +1.0% in the three versions.
- **How it was measured.** Fund reports of 1999 to 2013 as filed with the SEC (171,000, from the public copy of
  [Mory Elsaify](https://elsaifym.github.io/EDGAR-Parsing)), later ones from the SEC's tables. Prices are what the managers themselves report (value over shares). The
  members of the index are what the managers that copy it hold, so Enron and Lehman are in. No licensed data. Quarterly and without ordinary
  dividends, so it is cruder than the test above: where the true prices and share counts give +3.0% for 2015 to 2026, it shows +2.2%.
- **What it cannot say.** Whether it works among smaller companies. Chen, Da and Huang found a gain among all listed companies, in a sample that overlaps with these years.
- **A lead, seen afterwards and not tested**: what focused managers buy did better than what all others buy in both periods, by 3% to 4% a year (t 2 each).
  From 2000 to 2014 that came from the others: what they bought did badly. The best fifth by the difference of the two earns 0.7% a year after costs (t 1.2),
  too little to act on.

## 4. Notes on the others

- **Insiders.** The largest US companies show few purchases: on an average day since 2016, 53% of the members had net insider sales in the last quarter, 38% nothing and 9% net purchases. Cohen, Malloy and Pomorski report 1.8% a month with equal weights and 0.8% with value weights, before costs, so more among smaller companies than these.
- **Position size.** Measured against the stock's weight in the market, as in one version of the paper, the factor was company size with the sign changed (rank correlation -0.89). The definition was changed to the manager's own average position before any return was computed.
- **Residual reversal.** The portfolio is turned over 77 times a year: 2.9% before costs becomes 0.2% after.
- **Similar companies.** The peers found in the text make sense (Nvidia: AMD, Qualcomm, Intel, Marvell; Delta: American, Alaska, Southwest, United), and their returns say nothing about the future in this sample. Two similar companies rarely have the same focused owners (median overlap 2%), so `unshared_peer_momentum` is nearly the same factor (correlation 0.998) and its idea remains untested.

## 5. Risk factors

A trait can matter for risk without earning anything: stocks that share it move together, and a risk model that doesn't know it promises too little risk. Four traits were added, one at a time, to the library's model (12 industries, 18 styles) on the S&P 500, with forecasts for the next day.

| Exposure | Definition |
| :--- | :--- |
| `fund_crowding` | log of the days of trading that the focused managers' holdings amount to (Brown, Howard and Lundblad 2022) |
| `ai_infrastructure` | log of 1 + words per 10,000 in the annual report that name the goods of the data-centre build-out (14 terms: data center, GPU, liquid cooling, switchgear and others) |
| `china_exposure` | log of 1 + words per 10,000 that name China or its large cities, after the word counts of Hoberg and Moon (2017) |
| `short_interest` | log of short interest over shares outstanding |

The test looks at the portfolio that is long the fifth of the stocks with the most of the trait and short the fifth with the least. Its *bias* is realised risk over predicted risk: 1.00 is right, 1.25 is 25% more risk than promised. A trait is worth adding when its factor return is significant on more days, and its portfolio's forecast gains more, than for EVERY placebo, and other portfolios are not forecast worse. The gain is measured by QLIKE, the usual loss for forecasts of volatility. The placebos are 20 shuffled copies (each stock gets the values of another one of the same industry and size) and, for the two word lists, 20 lists of random words that are as frequent.

| Exposure | From | Bias without | Bias with | Days with \|t\| > 2 | Best placebo | Gain (QLIKE) | Best placebo | Verdict |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `fund_crowding` | 2016 | 1.24 | 1.08 | 16% | 8% | 0.083 (t 5.7) | 0.014 | **passes** |
| `ai_infrastructure` | 2016 | 1.26 | 1.13 | 26% | 17% | 0.096 (t 6.9) | 0.097 | does not pass |
| `china_exposure` | 2016 | 1.29 | 1.11 | 23% | 18% | 0.137 (t 7.9) | 0.156 | does not pass |
| `short_interest` | 2021 | 1.07 | 1.02 | 17% | 12% | 0.003 (t 0.4) | 0.006 | does not pass |

- **Crowding passes.** The crowded stocks carry a common risk the model lacked. The gain shows in both halves of the period. It matters for portfolios that lean towards crowded stocks: random portfolios and the minimum-variance portfolio hardly change. The exposure is `factorlab.risk.fund_crowding`; it is an option and not one of the model's default styles.
- **It is these managers.** The same exposure built from the holdings of ALL OTHER managers needs no factor: the model forecasts its portfolio well without one (bias 1.07) and no better with one, and next to it `fund_crowding` keeps its whole gain (0.081, t 5.7). The model already has the turnover of a stock as `liquidity`, so what `fund_crowding` adds is the share of the company that focused managers hold.
- **The word lists find real common risk, but lists of random words find as much.** One of 20 random lists gains more than the AI list and three of 20 gain more than the China list, though none is significant on as many days. Companies whose reports use the same words move together whatever the words are, so what the model lacks is a finer description of the business than 12 industries, not a factor for AI or China. An exposure built from the similarity of whole reports would be the thing to try.
- **Short interest is in the model already.** Its portfolio was forecast well without it (bias 1.07), because the short sellers' favourites are small and heavily traded (rank correlation with `liquidity` 0.70, with `size` -0.62).

```python
from factorlab.risk import FactorRiskModel, fund_crowding

panel = panel.join(fund_ownership_panel(panel.index, fund_ownership_table(books)))      # docs/free_data_layer.md
panel = panel.join(fund_crowding(panel))
model = FactorRiskModel(style_factors=styles + ["fund_crowding"], **settings).fit(panel)
```

## 6. Corrections and limits

- **Four runs, one verdict.** The definitions never changed, the data was repaired three times after a result was known. None of the ten passed in any run:

  | Run | `abnormal_fund_ownership`, net | Sharpe | p |
  | :--- | ---: | ---: | ---: |
  | First | 3.1% | 0.64 | 0.08 |
  | Market values corrected after 87 spin-offs, which Yahoo lists as share splits | 3.3% | 0.68 | 0.06 |
  | Mistakes in the SEC's reports repaired after an independent review | 3.1% | 0.64 | 0.08 |
  | Doubtful positions settled by the manager's earlier report, more old share counts found, after a second review (the tables here) | 3.2% | 0.65 | 0.07 |

- **Mistakes in the reports.** Form 13F is typed by hand: 73,622 positions had a number of shares that contradicts their value (one manager "held" 43% of Nike). The manager's report of the quarter before settles 26,501 of them, for instance when the shares were counted after a split that came after the quarter's end; the others are left out, and so are 268 whole reports. 3,235 corrected reports filed in time replace the first ones. For 194 stocks and quarters the number of shares outstanding doesn't fit what the managers report, after a merger paid in shares or where it covers one of several share classes: 121 use the number known at the reporting deadline, 73 are missing (22 of them News Corp, six GameStop, whose lent shares were reported twice).
- **CUSIPs.** Two of 732 tickers have no CUSIP and no fund data. The factors have a value on about 98% of the member rows from 2016 on (the two factors with short interest: 95% in 2019). The insider columns end on 1 October 2026, with the SEC's latest file.
- **Insider forms are typed by hand.** About 900 trades had a price more than a factor of two away from that day's close and were left out, 2,408 lines were the same trade on the forms of several related owners, and about 21,500 trades since 2013 name their trading plan only in the remarks. First Republic and Signature Bank have no form in the SEC's files, so their insiders are missing.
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

