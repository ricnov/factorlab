# Picking stocks to buy: small US companies, the Eurozone, country funds

The factor tests of this project so far stand on the S&P 500, where most research says that mispricing is rarest, and most of them trade both sides. A private investor buys and does not sell short, and can buy a lot more than those 500 stocks. This guide tests eleven rules for that investor: eight on all US companies outside the S&P 500, dead ones included, two in the Eurozone and one on country funds. A twelfth test takes the one lead that the S&P 500 had given, research spending against market value, to markets and years that this project had never used.

**Results**

- **None of the eight US rules beats holding every stock of the group**, after costs. The best earns 1.1% a year more, and luck alone gives that two times out of three (section 2).
- **Published short positions in the Eurozone help nobody who pays costs** (section 3).
- **Country momentum passes its test, but only for the two months it was written down for** (section 4). It is not a rule to act on.
- **Research spending against market value passes the test written down for it** (section 5): among companies that report research, those with a high ratio earned 4.6% a year more than those with a low one in the developed markets outside the United States, long-short and before costs, and 3.1% since the idea was published. In the United States the gap since publication is about as large but not beyond luck, and in the euro area there is no sign of it since 2016. For someone who only buys, 0.5% to 1.5% a year in large US companies is a fair guess.
- **The decade is part of the answer.** Of 153 published factors, 54% had a t-statistic above 2 in the United States up to 2004, and 1% since 2016, fewer than luck would give (section 6).

All rules, signs, holding periods and pass marks were written down on 26 December 2026 before the first return of each part was computed, repairs of the data were listed as they happened, an independent review of the programs came before the US results, and an independent recomputation after them (section 1).

## 1. How the US test works

- **Members.** Each month: common stock of companies that file 10-K or 10-Q reports, a price of at least 5 dollars, a market value of at least 300 million dollars, and at least 20 managers holding it in the latest public Form 13F quarter. The main group leaves out the members of the S&P 500 of that day: 1,777 to 1,997 stocks a month.
- **Prices of dead companies** come from the SEC's fails-to-deliver files (`company_prices`, see `docs/free_data_layer.md`), splits and dividends from Massive, prices of living companies from Yahoo where both sources agree. Every fall of more than 50% on a fails price was looked up. 48 spin-offs and liquidation payouts, 18 of them such falls, were taken out by hand, because no free list has them.
- **Check of the group.** Its equally weighted return has a correlation of 0.992 with the iShares Russell 2000 fund and the same mean (10.8% a year). The equally weighted S&P 500 members have one of 0.999 with the equally weighted S&P 500 fund. Value, momentum and size made from the same tables have correlations of 0.89, 0.91 and 0.84 with Ken French's factors.
- **Timing.** A signal uses what was public on the last session of a month. The stock is bought at the first price after it and held three months, in three overlapping thirds. January 2015 to November 2026.
- **Yardstick.** The best fifth, equally weighted, less the whole group, equally weighted. The list pays 0.15%, 0.20% or 0.40% for every purchase and sale (above 10 billion dollars, 2 to 10, below 2); the group pays nothing, because an index fund hardly does.
- **Second calculation.** Programs written from the tables alone, without a look at the first ones, give the same numbers: at most 0.13 points a year apart in the main group, monthly correlations of 0.998 and more. They found wrong returns in seven stock-months of the group and missing dividends for about 150 companies that later disappeared. Repairing both moves no difference by more than 0.03 points a year, so the table below was left as it was. The library's `company_prices` was improved after these tests: with it 1 in 800 monthly returns above 5 dollars changes by more than 2 points, and their mean by 0.001 points.
- **Pass mark.** A Romano-Wolf p-value of at most 5% among the eight, and an alpha to market, size, value and momentum with a t-statistic of at least 2.

## 2. Eight rules outside the S&P 500: none passes

| Rule | What it buys | Before costs | After costs | t | 2015 to 2020 | 2021 to 2026 | p |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abnormal_fund_ownership` | stocks that focused managers hold more of than in the year before | +2.4% | +1.1% | 1.0 | +2.5% | -0.2% | 0.67 |
| `informed_buyers` (new) | insiders, funds and managers with good records agree | +2.5% | +1.1% | 1.0 | +1.5% | +0.6% | 0.66 |
| `rd_to_market` | research spending over market value, companies that report it | +1.9% | +0.9% | 0.2 | +4.6% | -2.8% | 0.98 |
| `five_themes` | cheap, profitable, slowly growing, rising, calm: equal weights | +1.4% | +0.6% | 0.3 | -3.5% | +4.6% | 0.98 |
| `conservative_formula` | calm half; there, momentum and payout (Blitz and van Vliet) | +1.0% | +0.2% | 0.1 | -2.8% | +3.0% | 0.98 |
| `manager_record` | stocks held by managers whose earlier picks did well | +1.1% | +0.0% | 0.0 | +3.0% | -2.9% | 0.98 |
| `fair_value_gap` | cheap against the value that boosted trees give its accounts (Bartram and Grinblatt) | +0.5% | -0.8% | -0.5 | -3.0% | +1.4% | 0.98 |
| `insider_net_buyers` | more officers and directors bought than sold | +0.3% | -1.3% | -1.8 | -1.3% | -1.3% | 0.98 |

Per year, over the equally weighted group. The Nasdaq stocks among them and a list of the best 30 say the same: no difference above 2% a year, no t-statistic above 1.

- **`abnormal_fund_ownership` had its second chance here.** It came closest in the study on the S&P 500 (`docs/ownership_factors.md`), and no stock of this group was in that study on the same day. Before costs it is there again (2.4% a year, t 2.2), but a sixth of the list changes every month and that takes half of it.
- **What the test can see.** A true advantage of 3.7% a year would be found with 80% certainty for `abnormal_fund_ownership`, 5% to 9% for most others and 13% for `rd_to_market`, whose list is mostly drug and technology companies. A smaller one can be there and stay unseen: for most of these rules "not shown" does not mean "no effect".
- **Trading less does not change the verdict.** Looked at afterwards: a list that sells a stock only when it has left the better half of the ranking earns up to 1% a year more than the quarterly one (4.8% over the group for `rd_to_market`, t 1.2), and still none of the eight is beyond luck.
- **On the S&P 500** the same programs give 1.4% a year after costs for `abnormal_fund_ownership` (t 2.3) and 5.0% for `rd_to_market` (t 1.9). Both were found on these stocks and years, so this is no new evidence. Of the 5.0% about a third comes from 2026 alone (25.5% ahead until November); 2015 to 2025 average 3.1%, with 6.5% behind in the worst year.

## 3. Eurozone: published short positions

Short positions of 0.5% of a company and more must be published in the EU. The registers of France, Germany, Italy and Finland keep the companies that left the market; members are the STOXX Europe 600 companies of these countries by month, 2016 to 2026.

| Rule | Before costs | After costs | t | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Hold the stocks without a published position rather than those with one | +1.9% | +0.0% | 0.0 | not shown |
| Buy after short sellers have closed at least half of their positions quietly (new) | -2.2% | -4.9% | -2.1 | fails |

For a buyer the first rule means leaving the shorted stocks out: +0.5% a year before costs, -0.2% after. Only the few stocks with 3% and more sold short stood out: 7.7% a year behind the others, t 1.7. That is a hint, not a result.

## 4. Country funds: five of forty by momentum

At the end of June and December, buy the five iShares single-country funds with the best six months, hold them for six months (after Estrada 2026). From 1997, wound-up funds included, this earned 4.5% a year more than all funds together after costs (t 2.5, p 0.008) and passes the pass mark of 5%. The checks made afterwards say not to use it:

- The other five pairs of months give 0.6% to 2.4%. The average of all six is 2.1% (t 1.6).
- Windows of nine and twelve months lose money.
- Against one fund on the world index, the five funds have earned nothing extra since 2008 (0.3% a year, t 0.1).

The funds of the test are listed in New York. A private investor in the EU can usually not buy them, because they have no key information document in the form that EU law asks for, and would need UCITS funds instead.

## 5. Research spending against market value: a lead with support from abroad

`rd_to_market` was the one factor of 65 that was significant when looked at alone on the S&P 500, 2016 to 2026 (`docs/equity_factor_zoo.md`), so it could have been luck. The JKP Global Factor Data has the same idea, `rd_me`, for the whole world. Written down before the data was loaded: the lead counts as confirmed if the mean is positive with a t-statistic of at least 2 both in the United States before 2016 and in the developed markets outside the United States.

| Market | Years | Return a year | t | Alpha to five factors and momentum |
| :--- | :--- | ---: | ---: | ---: |
| United States | 1951 to 2015 | 4.7% | 3.5 | 5.9% (t 4.1), from 1963 |
| United States | 2002 to 2025 | 3.5% | 1.6 | |
| Developed markets without the United States | 1986 to 2025 | 4.6% | 3.6 | 4.8% (t 4.3), from 1990 |
| Developed markets without the United States | 2002 to 2025 | 3.1% | 2.3 | |
| Developed markets without the United States | 2016 to 2025 | 3.6% | 1.9 | |
| World without the United States | 2016 to 2025 | 4.6% | 3.3 | 3.9% (t 3.9) |
| Germany, France, Italy | 2016 to 2025 | 0.1%, -2.4%, 5.1% | 0.0, -0.7, 1.0 | |

Best third less worst third of the companies that report research, weighted by capped market value, renewed monthly, before costs. **Both conditions are met.** How far that carries:

- **Only the half outside the United States is clean.** The idea was published in December 2001 from the US years 1975 to 1995, and the US history before 2016 also holds the technology bubble. The US years 2002 to 2015 alone give 2.4% (t 0.8).
- **A second US data set is weaker.** Open Source Asset Pricing has the same signal in four constructions: 0.9% to 3.1% a year from 2002 to 2025, t between 0.2 and 1.7.
- **The world without the United States is no third sample.** It moves with the developed markets (correlation 0.92 since 2016) and leans on Asia.
- **What counts is a low price for the research.** Companies that spend much compared with their SALES earned nothing extra (0.7% a year in the United States and 0.6% elsewhere since 2002). Companies that report no research are on neither side.
- **Who only buys gets less.** The better third earned 3.2% a year more than the US market from 2002 to 2025 (t 1.8), and 1.4% after allowing for its higher market risk. It was 13.7% behind in 2002 and 9.8% in 2022.
- **Outside the S&P 500 the list did not work in 2015 to 2026** (section 2). It is mostly drug and biotech companies there. Without them it is 4.3% ahead of the group (t 1.4, looked at afterwards).
- **In the euro area there is no sign of it since 2016**, and too few companies to rule it out: eight to ten countries together give 0.2% a year, with a 95% range from -3.9% to 4.4%, after 4.4% from 2005 to 2015.
- **It is a bet on industries.** On the S&P 500 about 60% of the lead is the choice of industries and of companies that report research at all, the rest is the choice inside them (2.0% a year, t 1.1).

The literature is divided. Hou, Hsu, Wang, Watanabe and Xu (2022) find the premium in 21 countries, also among large companies. Li (2011) finds it only in companies short of money, and Goyal and Wahal (2023) find nothing left once cash profitability is taken into account.

## 6. Why so little holds since 2016

The same data shows that the problem is the period and the market, not this project's factors. Share of the 153 published factors with a t-statistic above 2:

| | up to 2004 | 2005 to 2015 | 2016 to 2025 |
| :--- | ---: | ---: | ---: |
| United States | 54% | 10% | 1% |
| Developed markets without the United States | | 36% | 16% |
| World without the United States | | 38% | 22% |

If none of the factors worked any more, about 2% would be above 2 by luck. In the United States that is where the last ten years are. Which factors do well is not random, though: the ranking of the 153 in the United States up to 2004 has a rank correlation of 0.5 with their ranking in the developed markets outside since 2016. So the evidence of long histories and many markets says more about a factor than ten more years of the S&P 500 can.

## 7. What this means for a list of stocks to buy

- None of these rules, taken alone, is a reason to expect more than the average stock of the group.
- Research spending against market value is the best supported of them. For large US companies a small weight in a mix of signals is what the evidence carries, not a list of its own: 0.5% to 1.5% a year after costs is our guess, with a yearly distance of about 7% from the market. At 1.5% a year the list still trails after ten years one time in four. For the Eurozone it gives no reason to buy.
- A new idea needs evidence from more than the S&P 500 since 2016, because almost nothing worked there and what did may be luck.

## References

- Bartram, S. M., and Grinblatt, M. (2021). Global market inefficiencies. *Journal of Financial Economics* 139(1), 234-259.
- Blitz, D., and van Vliet, P. (2018). The conservative formula: quantitative investing made easy. *Journal of Portfolio Management* 44(7), 24-38.
- Chan, L. K. C., Lakonishok, J., and Sougiannis, T. (2001). The stock market valuation of research and development expenditures. *Journal of Finance* 56(6), 2431-2456.
- Chen, Y., Da, Z., and Huang, D. (2019). Arbitrage trading: the long and the short of it. *Review of Financial Studies* 32(4), 1608-1646.
- Cohen, L., Malloy, C., and Pomorski, L. (2012). Decoding inside information. *Journal of Finance* 67(3), 1009-1043.
- Cohen, R. B., Coval, J. D., and Pastor, L. (2005). Judging fund managers by the company they keep. *Journal of Finance* 60(3), 1057-1096.
- Estrada, J. (2026). The lazy man's momentum strategy. *Financial Economics Letters* 5(1). https://blog.iese.edu/jestrada/files/2026/03/FEL-05010050.pdf
- Goyal, A., and Wahal, S. (2023). R&D, expected profitability, and expected returns. Working paper. https://doi.org/10.2139/ssrn.4339765
- Hou, K., Hsu, P.-H., Wang, S., Watanabe, A., and Xu, Y. (2022). Corporate R&D and stock returns: international evidence. *Journal of Financial and Quantitative Analysis* 57(4), 1377-1408.
- Jensen, T. I., Kelly, B., and Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance* 78(5), 2465-2518. Data: https://jkpfactors.com
- Li, D. (2011). Financial constraints, R&D investment, and stock returns. *Review of Financial Studies* 24(9), 2974-3007.
- Romano, J. P., and Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica* 73(4), 1237-1282.
