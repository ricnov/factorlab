# Picking stocks to buy: small US companies, the Eurozone, country funds, forced sales

The factor tests of this project so far stand on the S&P 500, where most research says that mispricing is rarest, and most of them trade both sides. A private investor buys and does not sell short, and can buy a lot more than those 500 stocks. This guide tests eleven rules for that investor: eight on all US companies outside the S&P 500, dead ones included, two in the Eurozone and one on country funds. A twelfth test takes the one lead that the S&P 500 had given, research spending against market value, to markets and years that this project had never used. Seven more, six of them written down a day later and one added after a first result, look at events in which other holders sell whatever the price (spin-offs, stocks that drop out of the largest companies or of an index, the year's losers in December) or in which an activist investor buys.

**Results**

- **None of the eight US rules beats holding every stock of the group**, after costs. The best earns 1.1% a year more, and luck alone gives that two times out of three (section 2).
- **Published short positions in the Eurozone help nobody who pays costs** (section 3).
- **Country momentum passes its test, but only for the two months it was written down for** (section 4). It is not a rule to act on.
- **Research spending against market value passes the test written down for it** (section 5): among companies that report research, those with a high ratio earned 4.6% a year more than those with a low one in the developed markets outside the United States, long-short and before costs, and 3.1% since the idea was published. In the United States the gap since publication is about as large but not beyond luck, and in the euro area there is no sign of it since 2016. For someone who only buys, 0.5% to 1.5% a year in large US companies is a fair guess.
- **Buying what others have to sell is not shown to pay either** (section 7). Spin-offs come out 7.8% a year ahead of stocks of their size, which can be luck (t 1.0), and 0.9% behind without the best five of 181.
- **The decade is part of the answer.** Of 153 published factors, 54% had a t-statistic above 2 in the United States up to 2004, and 1% since 2016, fewer than luck would give (section 6).

All rules, signs, holding periods and pass marks were written down before the first return of each part was computed (sections 1 to 6 on 26 December 2026, section 7 on 27 December), with one exception: a second version of the activist test in section 7 was added after the first had failed, and is marked there. Repairs of the data were listed as they happened. An independent review of the programs came before the US results of section 2, and an independent recomputation after the results of sections 2 and 7.

## 1. How the US test works

- **Members.** Each month: common stock of companies that file 10-K or 10-Q reports, a price of at least 5 dollars, a market value of at least 300 million dollars, and at least 20 managers holding it in the latest public Form 13F quarter. The main group leaves out the members of the S&P 500 of that day: 1,777 to 1,997 stocks a month.
- **Prices of dead companies** come from the SEC's fails-to-deliver files (`company_prices`, see `docs/free_data_layer.md`), splits and dividends from Massive, prices of living companies from Yahoo where both sources agree. Every fall of more than 50% on a fails price was looked up. 48 spin-offs and liquidation payouts, 18 of them such falls, were taken out by hand, because no free list has them.
- **Check of the group.** Its equally weighted return has a correlation of 0.992 with the iShares Russell 2000 fund and the same mean (10.8% a year). The equally weighted S&P 500 members have one of 0.999 with the equally weighted S&P 500 fund. Value, momentum and size made from the same tables have correlations of 0.89, 0.91 and 0.84 with Ken French's factors.
- **Timing.** A signal uses what was public on the last session of a month. The stock is bought at the first price after it and held three months, in three overlapping thirds. January 2015 to November 2026.
- **Yardstick.** The best fifth, equally weighted, less the whole group, equally weighted. The list pays 0.15%, 0.20% or 0.40% for every purchase and sale (above 10 billion dollars, 2 to 10, below 2); the group pays nothing, because an index fund hardly does.
- **Second calculation.** Programs written from the tables alone, without a look at the first ones, give the same numbers: at most 0.13 points a year apart in the main group, monthly correlations of 0.998 and more. They found wrong returns in seven stock-months of the group and missing dividends for about 150 companies that later disappeared. Repairing both moves no difference by more than 0.03 points a year, so the table below was left as it was. The library's `company_prices` was improved after these tests: with it 1 in 760 monthly returns above 5 dollars changes by more than 2 points, and their mean by 0.002 points.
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

- **`abnormal_fund_ownership` had its second chance here.** It came closest in the study on the S&P 500 (`docs/ownership_factors.md`), and no stock of this group was in that study on the same day. Before costs it is there again (2.4% a year, t 2.2), but a sixth of the list changes every month and that takes half of it. In the S&P 500 of 2000 to 2014 it was not there ([section 3](ownership_factors.md)).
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

## 7. Buying what others have to sell: seven tests, none passes

Some holders sell without looking at the price: they got shares of a spin-off that they never chose, their index dropped the stock, or they want a tax loss before the year ends. Whoever buys from them may be paid for it, and a rule that trades a few times a year suits a small account. The published evidence is strong for the years before 2000 and weak or absent after 2010 for most of these events, so the expectation written down beforehand was "small or nothing".

**US lists**, January 2015 to November 2026: all US companies with a price of at least 5 dollars and a market value of at least 300 million dollars, S&P 500 members and dead companies included. Each stock is measured against the average stock of its size (five size groups, equal weights). Costs and pass mark are those of section 1, here among five lists.

- *Focused managers* are fund managers whose own reports look like those of a hedge fund (`docs/ownership_factors.md`). A *Schedule 13D* is the notice that a holder of more than 5% must file when it wants to influence a company.
- *The largest 1,000* is our own list, drawn every April: a company enters at rank 900 or better and leaves below rank 1,100.

| List | A stock is held while | Held on average | Ahead of its size group, a year, after costs | t | Without its best stock | Without the best five | Median stock, first 12 months, before costs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spin_off` | it was handed to the shareholders of a listed parent 1 to 24 months ago | 24 | +7.8% | 1.0 | +3.3% | -0.9% | +0.1% |
| `cap_dropout` | it left the largest 1,000 companies within 24 months | 70 | +0.8% | 0.3 | +0.3% | -1.1% | -3.1% |
| `activist_stake` | a focused manager filed a first Schedule 13D within 12 months | 30 | -10.4% | -2.0 | -11.9% | -14.5% | -9.1% |
| the same, priced for a year before the filing (added after the result) | | 23 | -7.1% | -2.6 | -8.4% | -10.8% | -4.1% |
| `adopted_orphans` (new) | it is a spin-off, a drop-out, a stock removed from the S&P 500 or new after a bankruptcy, and focused managers hold more of it than of the median stock | 69 | +3.2% | 0.7 | -0.1% | -1.8% | -5.2% |

The smallest Romano-Wolf p-value is 52%, and no alpha to market, size, value and momentum has a t-statistic above 0.2.

- **More than half of the spin-off result is one stock, and the rest is four others.** Sandisk, handed out by Western Digital in February 2025, grew to as much as 46% of the list. The list was 6% a year behind until 2020 and 21% ahead after it. Of the 157 spin-offs with a full year of prices, half beat stocks of their size in the first twelve months and half did not; over the 24 months for which the rule holds them the median one was 12.4% behind.
- **Holding a spin-off for 12 months instead of 24** gives 19.5% a year (t 1.8), and 4.7% (t 0.9) without the best five; holding it for 36 months gives 4.2% (t 0.7). Neither period was in the written rules, so the 12 months are a question for the next years, not a rule. The parents, as a control, were 0.8% a year ahead after costs over 24 months and 5.4% over 12 (t 1.0).
- **Following activists was far worse than holding other stocks of the same size.** The list rose 1% a year while those stocks rose 11%. All of the gap comes from 2021 on (22% a year behind, 60% in 2021 alone); until 2020 the list was 1% a year ahead. The filings are not all campaigns: a fifth concern companies listed for less than a year, some of them owned by the fund before, and almost a quarter of the list are drug companies. Leaving out either group does not turn the sign.
- **A quality screen does not rescue the drop-outs.** Those with a profit and a positive cash flow were 0.9% a year ahead of stocks of their size (t 0.3), the others 1.7% (t 0.4).
- **Two groups were only described, not tested.** Stocks that the S&P 500's committee removed, takeovers left out, were 5% a year behind over 24 months (t -0.9), the median one 20% behind after two years. New shares after a bankruptcy (37 cases) were 15.5% ahead on average after a year before costs, 2% behind at the median and 15% behind without the best five; held as a list after costs, 1.7% a year ahead (t 0.1).
- **What the test can see:** a true advantage of 9% a year for `cap_dropout`, 13% for `adopted_orphans` and 22% for `spin_off`. A smaller one can be there and stay unseen.

The spin-off list has three gaps. It leaves out spin-offs that were not registered on the usual SEC form, 10-12B (with 21 of them added: 7.1% instead of 7.8%). Two that belong in it, Washington Prime and New Senior, are missing (with them: 7.7%). About half were bought later than the rule says, because their market value is known only from their first report; bought on time, the result is the same.

The last two tests pay 0.30% for every order and had to reach a p-value of at most 2.5%.

**Losers of the year, bought at the last close of December and sold at the end of January** (p 34%). Ken French's US portfolios by size and return, worst fifth less the average of the five, in the three larger size groups: 1.0% per January from 2001 to 2026, 0.4% after costs (t 0.4). January 2001 alone gave 20.8%; without it the rule loses 0.35% after costs. Since 2013 it is -0.1% before costs, in Europe since 2001 -0.3%.

**Stocks that leave the STOXX Europe 600** (p 17%), 2016 to 2026, bought at the next month's end and held for a year, against the members from the same country that belong to the smallest third of the index: 3.4% a year ahead after costs (t 0.8), 1.3% without ThyssenKrupp and -0.3% without Soitec as well. The median leaver was 4.8% behind after a year. Of 151 departures 43 have no price: 31 were taken over, under a bid or held by a controlling owner, but twelve kept trading normally and are missing here. The plan was the whole Eurozone; the lists cover France, Germany, Italy and Finland.

A second set of programs, written from the rules before the first ones were opened, gave the same return for every list within 0.9 points a year. It found, among smaller things, a special dividend counted twice, one activist's filings missed because of its two numbers at the SEC, eight departures from the STOXX list that never happened, and six wrong or missing parents. The numbers here are the repaired ones. No repair moved a tested list by more than 0.6 points a year; the parents' twelve-month number rose by 1.0.

Published studies point the same way: averages carried by a few winners or by very small companies, and little left in recent years. McConnell, Sibley and Xu (2015) find spin-offs of 2001 to 2012 17% ahead after 22 months with a median of -0.1%. Arnott and Henslee (2024), whose firm offers an index of deleted stocks, find them 5% a year ahead in the five years after the deletion since 1991, in a simulation without costs, but not ahead of the S&P 500 over the last ten years; Arnott and Wu (2026) see no systematic rebound in recent deletions. deHaan, Larcker and McClure (2019) find gains after an activist's filing only in the smallest fifth of the targets. Jiang, Wang and Yang (2023) find that the gains after a bankruptcy went to zero after 2010. Haug and Hirschey (2006) call the January effect one of small companies. For leavers of the STOXX Europe 600 we found no study in a scientific journal; two university theses on this index exist (LUT and Aalto), which we could not open.

## 8. What this means for a list of stocks to buy

- None of these rules, taken alone, is a reason to expect more than the average stock of the group.
- Research spending against market value is the best supported of them. For large US companies a small weight in a mix of signals is what the evidence carries, not a list of its own: 0.5% to 1.5% a year after costs is our guess, with a yearly distance of about 7% from the market. At 1.5% a year the list still trails after ten years one time in four. For the Eurozone it gives no reason to buy.
- An average over events says little to someone who holds a few of them. In every list of section 7 that came out ahead, a handful of stocks makes the lead, and the typical stock did no better than other stocks of its size, or worse.
- A new idea needs evidence from more than the S&P 500 since 2016, because almost nothing worked there and what did may be luck.

## References

- Arnott, R., and Henslee, F. (2024). Nixed: the upside of getting dumped. Research Affiliates. https://www.advisorperspectives.com/commentaries/2024/08/13/nixed-upside-getting-dumped
- Arnott, R., and Wu, L. (2026). *The active side of indexing*. CFA Institute Research Foundation. https://rpc.cfainstitute.org/sites/default/files/docs/research-reports/rf_arnott-wu_active-indexing_online.pdf
- Bartram, S. M., and Grinblatt, M. (2021). Global market inefficiencies. *Journal of Financial Economics* 139(1), 234-259.
- Blitz, D., and van Vliet, P. (2018). The conservative formula: quantitative investing made easy. *Journal of Portfolio Management* 44(7), 24-38.
- Chan, L. K. C., Lakonishok, J., and Sougiannis, T. (2001). The stock market valuation of research and development expenditures. *Journal of Finance* 56(6), 2431-2456.
- Chen, Y., Da, Z., and Huang, D. (2019). Arbitrage trading: the long and the short of it. *Review of Financial Studies* 32(4), 1608-1646.
- Cohen, L., Malloy, C., and Pomorski, L. (2012). Decoding inside information. *Journal of Finance* 67(3), 1009-1043.
- Cohen, R. B., Coval, J. D., and Pastor, L. (2005). Judging fund managers by the company they keep. *Journal of Finance* 60(3), 1057-1096.
- deHaan, E., Larcker, D., and McClure, C. (2019). Long-term economic consequences of hedge fund activist interventions. *Review of Accounting Studies* 24(2), 536-569.
- Estrada, J. (2026). The lazy man's momentum strategy. *Financial Economics Letters* 5(1). https://blog.iese.edu/jestrada/files/2026/03/FEL-05010050.pdf
- Goyal, A., and Wahal, S. (2023). R&D, expected profitability, and expected returns. Working paper. https://doi.org/10.2139/ssrn.4339765
- Haug, M., and Hirschey, M. (2006). The January effect. *Financial Analysts Journal* 62(5), 78-88.
- Hou, K., Hsu, P.-H., Wang, S., Watanabe, A., and Xu, Y. (2022). Corporate R&D and stock returns: international evidence. *Journal of Financial and Quantitative Analysis* 57(4), 1377-1408.
- Jensen, T. I., Kelly, B., and Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance* 78(5), 2465-2518. Data: https://jkpfactors.com
- Jiang, W., Wang, W., and Yang, Y. (2023). The disappeared outperformance of post-reorg equity. *Journal of Alternative Investments* 25(3), 118-137. Read in the authors' summary: https://sites.duke.edu/thefinregblog/2021/09/17/has-post-reorg-equity-outperformed-in-the-last-three-decades/
- Li, D. (2011). Financial constraints, R&D investment, and stock returns. *Review of Financial Studies* 24(9), 2974-3007.
- McConnell, J. J., Sibley, S. E., and Xu, W. (2015). The stock price performance of spin-off subsidiaries, their parents, and the spin-off ETF, 2001-2013. *Journal of Portfolio Management* 42(1), 143-152.
- Romano, J. P., and Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica* 73(4), 1237-1282.
