# Short selling factors on FINRA data

Do stocks that are heavily sold short do worse afterwards, by enough to trade on, among the largest US companies? The catalogue has five factors on FINRA's short selling data. This guide says what they gave on the S&P 500, how the test was set up, and what the data can and cannot show.

**Result: no factor holds.** The sign, the holding period and the pass mark of each factor were fixed before any result was seen.

- `days_to_cover` (short interest over daily volume) is the best of the three short interest factors: 4.6% a year after costs, Sharpe ratio 0.46. With three factors tried, chance alone gives a result this good about one time in five (p = 0.19), and the part that the market and eight known styles don't explain is 1.8% a year with a t-statistic of 1.0.
- `short_interest_ratio` (short interest over shares outstanding) and `short_interest_change` earned nothing: -1.0% and -1.9% a year after costs.
- The two daily short volume factors have one year of data. They lost 5% to 6% in it, which says nothing either way: the 95% range of the Sharpe ratio runs from -2.5 to +1.5 for the first and from -2.9 to +1.5 for the second.

The window is short. A factor needs a true Sharpe ratio of about 1.0 to be found with 80% certainty in it, so "does not hold" means "not shown here".

Source of the data: FINRA (consolidated short interest and Reg SHO daily short sale volume). Prices are from Yahoo, Tiingo and Massive.

## 1. The factors

All five carry a negative sign: heavily shorted stocks are expected to do worse.

| Factor | Definition | Hold | History |
| :--- | :--- | ---: | :--- |
| `short_interest_ratio` | shares held short / shares outstanding | 21 days | from February 2018 |
| `days_to_cover` | shares held short / average daily volume | 21 days | from February 2018 |
| `short_interest_change` | change of the first over the last reports | 21 days | from February 2018 |
| `short_volume_ratio` | shares sold short / all shares, off-exchange trades | 5 days | one rolling year |
| `abnormal_short_volume` | the previous one against its own past | 5 days | one rolling year |

Exact windows and references are in the docstring of `factorlab.factors.library.equity.shorting`. How to load the data: `docs/free_data_layer.md`.

## 2. The test

`examples/short_selling_factors_real_prices.py`, on the point-in-time members of the S&P 500 from 1 February 2018 to 11 December 2026 (8.8 years):

- Buy the least shorted fifth, sell the most shorted fifth, equally weighted, one day after the data is known. Short interest counts as known on the 8th business day after its settlement date.
- Costs per stock as in the factor zoo (`docs/equity_factor_zoo.md`), and 30 basis points a year to borrow the shares sold short.
- A short interest factor holds if it earns money after costs, its Romano-Wolf p-value among the three is at most 5%, and its alpha against the market and eight styles has a t-statistic of at least 2.
- The two volume factors are described and not judged.

### Main test

| Factor | Gross | Net | Sharpe | t | Alpha t | IC (t) | Turnover | p, three tried | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `short_interest_ratio` | -0.2% | -1.0% | -0.09 | -0.3 | 0.8 | 0.016 (1.6) | 14.7x | 0.81 | not shown |
| `days_to_cover` | 5.6% | 4.6% | 0.46 | 1.5 | 1.0 | 0.018 (2.6) | 21.4x | 0.19 | not shown |
| `short_interest_change` | -0.4% | -1.9% | -0.44 | -1.5 | -1.4 | -0.002 (-0.6) | 38.2x | 0.93 | not shown |

Returns are per year. The rank correlation (IC) of `days_to_cover` with later returns is different from zero, but small, and it was not the pass mark.

Hong, Li, Ni, Scheinkman and Yan (2015, NBER Working Paper 21166) report 1.2% a month for a long-short strategy on days to cover, and find it a better predictor than the short interest ratio. The order is the same here; the size is not: 5.6% a year before costs is 0.5% a month.

### Net Sharpe ratio by period

| Factor | Feb 2018 to Feb 2020 | Covid crash | May 2020 to 2021 | 2022 | 2023 to Mar 2025 | Tariff shock | From Jun 2025 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_interest_ratio` | 0.26 | 0.79 | -0.90 | 0.81 | 0.38 | 0.44 | -0.85 |
| `days_to_cover` | 0.18 | 0.52 | 0.28 | 1.02 | 0.50 | 4.11 | 0.37 |
| `short_interest_change` | -0.55 | -2.86 | -0.38 | -0.66 | -0.41 | -0.07 | 0.25 |

`days_to_cover` is positive in all seven periods. By calendar year it ranges from -6.3% (2018, from February) to +15.5% (2025). The Covid crash and the tariff shock last about two months each, so their Sharpe ratios are rough.

### Does the answer depend on one choice?

| Net return a year (Sharpe ratio) | `short_interest_ratio` | `days_to_cover` | `short_interest_change` |
| :--- | ---: | ---: | ---: |
| Main test | -1.0% (-0.09) | 4.6% (0.46) | -1.9% (-0.44) |
| Report used on the Monday after its publication | -1.1% (-0.09) | 4.5% (0.45) | -1.8% (-0.42) |
| Tickers matched by their letters alone | -1.2% (-0.11) | 4.4% (0.44) | -2.3% (-0.53) |

A second program, written without the library's factor and backtest code, gives the same returns before costs: -0.3%, 5.7% and -0.5% a year.

### For an investor who only buys

Return a year above the equally weighted members:

| Factor | Buy the least shorted fifth, after costs | Leave out the most shorted fifth, before costs |
| :--- | ---: | ---: |
| `short_interest_ratio` | +0.1% (t 0.0) | -0.1% (t -0.2) |
| `days_to_cover` | +3.0% (t 1.7) | +0.6% (t 1.5) |
| `short_interest_change` | -0.6% (t -0.6) | -0.1% (t -0.4) |

Neither use passes the usual bar of t = 2. Leaving out the most shorted fifth, the cheap way to use this data in a portfolio that only buys, was worth 0.6% a year at best.

## 3. A closer look at `days_to_cover`

These checks were made after the result was known. They describe it and can't change the verdict. All figures are before costs.

- **Large companies.** Stocks with few days to cover are heavily traded, and mostly large: the median company of the bought fifth is larger than 63% of the index, that of the sold fifth than 33%. In these years large companies beat small ones. With the market and the gap between the capitalization-weighted and the equally weighted index taken out, 5.7% a year becomes 2.2% (t 0.9).
- **A few winners.** Without the five stocks that helped most (Nvidia, Micron, AMD, United Airlines, Apple) the return falls from 5.7% to 4.4%, and without the ten best to 3.6%. Leaving out winners always lowers a return, so this shows no more than that the result doesn't rest on one stock.
- **A few days.** Without its ten best days of 2,228 it is 2.0% a year.
- **Borrow fees.** The test charges 0.3% a year. At a fee of about 4.9% a year on the sold stocks nothing would be left. The real fees are not in the free data; the most shorted stocks are the ones for which they are likely to be above the average.

## 4. Corrections made before the first result

Joining FINRA's data to a price panel has traps that would have changed the numbers without an error message. All were fixed before any factor return was looked at.

- **Symbols.** FINRA uses the symbol of the day. `trace_finra_symbols` found 53 changes from the reports themselves, and the former symbols of ten companies are given by hand in the example.
- **The wrong company.** Under `DOC`, FINRA has Physicians Realty until February 2024, while the panel's `DOC` is Healthpeak. `check_finra_symbols` finds such cases by comparing FINRA's average daily volume with the panel's. In the final run 699 symbols were compared, the median ratio is 1.00 and none fails.
- **Failed banks.** Silicon Valley Bank, First Republic and others trade on over the counter under other symbols. The trace also starts from each company's last day in the index, which brings them back.
- **Spin-offs.** Yahoo lists a spin-off as a split and scales the earlier volume by it, for example 1.25 for GE Vernova. FINRA's share counts don't move. The factors now take spin-offs out of the split factor and the volume; the rule agrees with FINRA's own split flag on 137 of 140 events since 2018.

Short interest is there for 99.97% of the member rows since February 2018.

## 5. Limits

- **One index.** The test covers the largest US companies and says nothing about smaller ones, whose shares are harder to borrow.
- **8.8 years.** One standard error of a yearly Sharpe ratio is 0.34.
- **One year of daily volume.** FINRA's API holds a rolling year. A store updated at least once a year grows; judging a Sharpe ratio of 1 takes about eight years of it.
- **Revised reports.** FINRA keeps only the corrected version of a report, so some values are not what was first published.
- **Shares outstanding after a spin-off.** The panel restates the last filed share count with Yahoo's split factor, which counts a spin-off as a split. Until the next filing `short_interest_ratio` is then too low by that ratio (General Electric in April 2024: 25%). About 40 events since 2018.
- **Survivorship.** What remains of it in the panel is described in `docs/equity_factor_zoo.md`.
- **More trials.** The catalogue's 132 other factors were tested before on the same stocks and none held. The p-values here count only the three short interest factors, so they are on the generous side.

## 6. Run it again

```bash
export FINRA_API_CLIENT_ID=...  FINRA_API_CLIENT_SECRET=...
python examples/short_selling_factors_real_prices.py                              # builds the price panel, asks FINRA
python examples/short_selling_factors_real_prices.py --panel panel.pkl --save result.pkl      # a panel saved before
python examples/short_selling_factors_real_prices.py --panel panel.pkl --finra-store DIR      # a copied store, no request
python examples/short_selling_factors_real_prices.py --offline                    # simulated market, no network
```

The client keeps every answer of FINRA in its store and asks for it once. FINRA's terms allow non-commercial use with FINRA named as the source. Don't commit the data.
