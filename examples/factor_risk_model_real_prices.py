"""
The factor risk model on real prices: S&P 500 with point-in-time membership
    examples/factor_risk_model_real_prices.py

`examples/factor_risk_model_calibration.py` checks the risk model on a simulated market, where the true
covariance is known but the factors are the very ones the model is given. This example asks the open
question: is the model calibrated on real stocks, with factors that only approximate what drives them?

1. Panel. Every company that was in the S&P 500 since 2013 (Wikipedia's change log), with prices from
   Yahoo Finance and, for the stocks Yahoo no longer has, from Tiingo (`fetch_delisting_aware_prices`);
   share counts, book equity and earnings as filed with the SEC (`EdgarClient`, point in time);
   12 Fama-French industries from the SIC code; eight style characteristics (`style_characteristics`:
   size, beta, residual volatility, momentum, reversal, liquidity, book-to-price, earnings yield).
   The survivorship that remains is measured and printed, never assumed away.
   `--industries ff49` (or ff17, ff30, ff38, ff48) gives the risk model a finer Fama-French scheme, with
   the industries of fewer than `--min-names` stocks (10) folded into the rest of their sector
   (`fold_thin_groups`); `--styles wide` adds non-linear size and beta, leverage, growth, dividend yield,
   long-term reversal and profitability, and the three styles of December 2026 read from the accounts
   (earnings quality, earnings variability, investment quality): eighteen styles, where the runs recorded
   in the README before that month had fifteen. The results below are the default run; README section 5.7
   measures both options on this panel.

2. Scorecard. One-day-ahead covariance forecasts from the last trading day of 2015 onwards, scored with
   `evaluate_risk_model(periods=...)`: the `FactorRiskModel` with three half-lives of its volatility regime
   adjustment, the default model without the GARCH forecast of the market factor's volatility
   (`market_vol=None`, the default until December 2026: the row `factor model, own market variance`), and
   the sample, Ledoit-Wolf and QIS covariances of a rolling 504-day window. A bias statistic of 1 means
   predicted and realised risk agree; above 1 the risk was under-predicted. The statistic is shown by
   period, because a figure pooled over a crash and the calm after it averages two opposite errors. The
   same pass scores 100 portfolios optimized on random alphas and the bias statistics of rolling windows of
   a year of forecasts, which section 4 prints.

3. Backtest. A plain composite signal (momentum, earnings yield, low residual volatility) is traded
   weekly against the capitalization-weighted index by `ConstrainedMeanVarianceOptimizer` with a 3%
   tracking-error limit, industries within 3% and names within 1% of the benchmark and a 10% turnover cap.
   The signal is not the point (it earns nothing after 2016). The question is whether the realised
   tracking error matches the limit and the model's forecast for the weights that were held.

4. Tests of the USE4 notes (Menchero, Orr and Wang 2011, appendix A). The rolling bias statistics of every
   forecast and their mean absolute deviation from 1 (MRAD), next to the value a perfect forecast would
   show (`calibrated_bias`), and the portfolios optimized on random alphas. Then, for the factor model at
   its default settings: every factor on its pure factor portfolio and the pairs of industries
   (`evaluate_factor_forecasts`), specific risk by decile of predicted specific volatility and for stocks
   with a short history (`evaluate_specific_risk`), and predicted against realised betas, next to the
   historical betas of one and two years (`evaluate_predicted_beta`). The market factor and the betas are
   also scored for the model without the GARCH forecast, and the forecast's latest estimates are printed. With
   `--horizon 21` the forecasts are monthly, a window holds 12 of them, the setting of the notes, and the
   GARCH forecast is made for the 21 days (`horizon=21`). `--skip-use4` leaves the three tests of the
   factor model out.

5. Parameter sets (`--parameters`). The parameter values of the USE4 notes against the library's defaults:
   Newey-West lags on factor volatilities, factor correlations and specific volatilities, the longer half-lives
   of USE4S and USE4L, and the model without the GARCH forecast of the market factor (`PARAMETER_SETS`). First
   the serial correlation of the factor and specific returns, as the multiple that five Newey-West lags would
   put on a variance (`serial_multiples`), because serial correlation is what the lags are there to pick up.
   Then every set is scored on the same dates and portfolios as the defaults, for one day and for 21 days from
   every date (`parameter_sets`). `compare_risk_models(baseline=...)` tests the difference in QLIKE date by
   date, with a variance that allows for the overlap of the 21-day forecasts, and compares the realised
   variance of each model's own minimum-variance portfolio. Calm and stress dates are scored apart
   (`calm_and_stress`).

6. Short histories (`--short-histories`). What the model says about a stock it has hardly seen. Since 2016 only
   33 stocks have been in the index with less than a year of prices behind them, most of them spin-offs: too few
   to judge a forecast. So every stock is listed late, four times: its rows before a random date are taken out,
   its characteristics are computed again from what is left (`listed_late`) and the model is fitted on the
   shortened panel (`short_histories`). The forecasts are scored by the number of returns the stock has had: its
   specific risk, and its total risk against its own return. Three models (`SHORT_HISTORY_SETS`): the library's
   rule until December 2026, where the typical variance of the size decile stands in for a short history; the
   defaults, with the structural specific risk of the USE4 notes and the factor risk of the exposures a young
   stock does not have yet; and the defaults with fitted values for missing exposures
   (`missing_exposures="fit"`). The 33 stocks that really were young are scored next to them, on the complete
   panel.

7. Factors the model does not have yet (`--new-factors`). Three styles from the accounts (`ACCOUNT_STYLES`:
   earnings quality, earnings variability, investment quality) and the sensitivities of each stock to the
   ten-year Treasury yield, the oil price and the dollar (`macro_sensitivities`, with the series from FRED),
   each group added to the styles of the run and both together (`new_factors`). The test of a candidate is its
   tilt: the portfolio long the fifth of the stocks with the highest values and short the lowest fifth
   (`tilt_portfolios`), scored under the model without the candidate and under the model with it on the same
   days (`compare_risk_models(baseline=...)`). A sensitivity is estimated from past returns, and a sort on
   past co-movement finds common movements whatever it is estimated on, so the run carries a placebo: the
   sensitivities to `N_PLACEBO` series of random numbers, built in the same way, as candidates and as a model
   of their own. `--placebo-draws N` scores N such models, which gives the range a gain has to leave before it
   says anything about the macro series. `--styles wide` is the setting to run it with: the model before is
   then the one with the fifteen styles that are not candidates. Every model is also asked what its residuals
   still share, with the mosaic permutation test of Spector, Barber, Hastie, Kahn & Candès (2024)
   (`mosaic_residuals`, `mosaic_permutation_test`; `--shuffles N` sets the number of shuffled copies and 0
   leaves the test out): an exact test of the model's claim that what the factors leave is specific to each
   stock, on all the dates and year by year.

Run:  python examples/factor_risk_model_real_prices.py              (sections 1 to 4; about 30 minutes the first time)
      python examples/factor_risk_model_real_prices.py --offline    (the same code on a simulated market, 1 minute)
      python examples/factor_risk_model_real_prices.py --industries ff49 --styles wide
                                                                    (finer industries, eighteen styles)
      python examples/factor_risk_model_real_prices.py --parameters --skip-backtest --skip-use4
                                                                    (section 5; about 15 minutes more than section 2)
      python examples/factor_risk_model_real_prices.py --short-histories --skip-backtest --skip-use4
                                                                    (section 6; about 8 minutes more than section 2)
      python examples/factor_risk_model_real_prices.py --new-factors --styles wide --placebo-draws 11
                                                                    (section 7, with --skip-backtest --skip-use4
                                                                    as above; about 15 minutes more than section 2)
      python examples/factor_risk_model_real_prices.py --help

Keys and network. Yahoo, Wikipedia and data.sec.gov need no account. `TIINGO_API_KEY` (free) adds the
delisted stocks: 50 requests an hour, so the first complete run takes about four hours of allowance and
continues from the cache each time (`--tiingo-requests N` caps one run). `MASSIVE_API_KEY` (free) is used
for its ticker reference, which maps the tickers of departed companies to their SEC number; without it
departed companies get no share count and drop out of the tests. The SEC asks automated clients to name
themselves: set `SEC_USER_AGENT` to your own name and e-mail address. Section 7 reads three series from FRED:
with `FRED_API_KEY` (free) through its API, without it from the CSV endpoint, which some cloud networks cannot
reach; if FRED does not answer, the section runs with the account styles alone. Everything downloaded is cached
under `FACTORLAB_CACHE_DIR` (default `~/.cache/factorlab`, about 3 GB, most of it SEC filings data), and
the assembled panel next to it. Vendor data stays there: do not commit it.

Result of the run of 18 December 2026, with the two library defaults of that month: the market factor's GARCH
forecast and the structural specific risk for short histories (prices to 11 December 2026; about 15 minutes on
four cores once the panel is cached, about as long again for section 5 and 8 minutes for section 6). The rows
`factor model, own market variance` are the model without that forecast (`market_vol=None`); the rule for short
histories of earlier versions (`specific_structural=False`) is the first model of section 6. Section 1 is the
panel as it was assembled on 13 December 2026: every departed ticker has been through the company-name check at
Tiingo; none was left unfetched. Sections 1 to 4 were repeated on 26 December 2026 after the market values had been
corrected for spin-offs that Yahoo lists as splits and for share counts filed after a split; sections 5 to 7 are from
the runs before. No bias statistic moved by more than 0.01, and the tracking error rose by 0.1 to 0.2 points in the
50 days of the Covid crash. Section 7 repeated with one placebo draw moves no tilt bias by more than 0.01.

    1. Survivorship since 04 January 2016
       724 companies were in the index, 221 have left it. 24 of those have no price at all and 35 lack some of their member
       days.
       Member-days with a price: 99.03% (worst day 94.2%); with price, capitalization and industry: 98.81%.
       Missing: 13,466 of 1,385,352 member-days.
       year         2016   2017   2018   2019   2020   2021   2022   2023   2024   2025   2026
       priced      96.2%  97.6%  98.4%  99.1%  99.4%  99.4%  99.7%  99.8%  99.8%  99.9% 100.0%
       usable      96.2%  97.4%  98.2%  98.6%  99.0%  99.0%  99.2%  99.7%  99.8%  99.9% 100.0%
       Largest gaps (member-days): ANSS 2031, DISCA 1578, INFO 1195, STI 990, APC 906, NFX 785, CA 717, MON 611, DAY 585, CSRA
       566
       another company under the ticker at every source: LSI
       partial prices: BRCM, CVC, DAY, DELL, DISCA, DOW, HAR, HOT, LLTC, PCP, Q, SNDK, UA

    2. Scorecard: 2752 forecast dates. Bias statistic: 1.00 is calibrated, above 1 the risk was under-predicted.
       Forecast dates per period: 2016-Feb 2020 1040, Covid crash 50, May 2020-2021 422, 2022 251,
       2023-Mar 2025 562, Tariff shock 42, Jun 2025 on 385

       Bias statistic, random long-short portfolios
                                               all  2016-Feb 2020  Covid crash  May 2020-2021    2022  2023-Mar 2025  Tariff shock  Jun 2025 on
       factor model, regime 42d               1.06           1.08         1.48           0.94    1.04           1.06          0.99         1.06
       factor model, regime 21d               1.06           1.08         1.33           0.97    1.03           1.06          0.98         1.06
       factor model, regime 10d               1.06           1.09         1.20           0.99    1.03           1.06          0.99         1.07
       factor model, own market variance      1.06           1.08         1.39           0.96    1.04           1.06          1.01         1.05
       sample covariance                      1.07           1.04         2.36           0.91    1.00           1.01          1.16         1.13
       Ledoit-Wolf                            1.06           1.03         2.30           0.89    0.99           1.00          1.15         1.12
       QIS shrinkage                          1.06           1.03         2.34           0.90    0.99           1.00          1.15         1.12

       Bias statistic, capitalization-weighted index
                                               all  2016-Feb 2020  Covid crash  May 2020-2021    2022  2023-Mar 2025  Tariff shock  Jun 2025 on
       factor model, regime 42d               1.03           0.98         1.42           1.05    1.16           0.99          1.34         1.00
       factor model, regime 21d               1.03           0.98         1.42           1.05    1.16           0.99          1.34         1.00
       factor model, regime 10d               1.03           0.98         1.42           1.05    1.16           0.99          1.34         1.00
       factor model, own market variance      0.96           0.95         2.04           0.71    1.14           0.89          1.68         0.83
       sample covariance                      1.07           1.03         3.53           0.59    1.29           0.77          2.57         0.78
       Ledoit-Wolf                            1.09           1.06         3.64           0.61    1.31           0.78          2.65         0.81
       QIS shrinkage                          1.09           1.06         3.59           0.60    1.32           0.79          2.65         0.80

       Bias statistic, minimum-variance portfolio
                                               all  2016-Feb 2020  Covid crash  May 2020-2021    2022  2023-Mar 2025  Tariff shock  Jun 2025 on
       factor model, regime 42d               1.01           0.95         2.01           1.05    1.10           0.97          1.21         0.90
       factor model, regime 21d               1.01           0.95         1.87           1.06    1.10           0.97          1.17         0.90
       factor model, regime 10d               1.00           0.95         1.74           1.06    1.10           0.97          1.14         0.89
       factor model, own market variance      0.97           0.95         2.25           0.88    1.05           0.91          1.44         0.79
       sample covariance                    126.92          46.83       220.86          79.75   96.57         108.55        157.60       264.09
       Ledoit-Wolf                            2.78           2.65         8.46           1.91    2.92           2.79          3.70         2.07
       QIS shrinkage                          2.05           1.68         6.93           1.59    2.01           1.62          3.30         2.38

       QLIKE loss, random long-short portfolios (lower is better)
                                               all  2016-Feb 2020  Covid crash  May 2020-2021    2022  2023-Mar 2025  Tariff shock  Jun 2025 on
       factor model, regime 42d              1.428          1.414        2.102          1.427   1.381          1.404         1.517        1.437
       factor model, regime 21d              1.417          1.407        1.881          1.408   1.372          1.401         1.521        1.436
       factor model, regime 10d              1.404          1.397        1.688          1.385   1.360          1.394         1.529        1.433
       factor model, own market variance     1.421          1.408        2.024          1.412   1.374          1.401         1.543        1.434
       sample covariance                     1.501          1.440        4.585          1.489   1.381          1.409         1.617        1.474
       Ledoit-Wolf                           1.496          1.439        4.353          1.497   1.381          1.409         1.615        1.469
       QIS shrinkage                         1.498          1.438        4.498          1.493   1.380          1.409         1.613        1.468

       QLIKE loss, capitalization-weighted index (lower is better)
                                               all  2016-Feb 2020  Covid crash  May 2020-2021    2022  2023-Mar 2025  Tariff shock  Jun 2025 on
       factor model, regime 42d              1.623          1.744        1.561          1.443   1.434          1.567         2.663        1.592
       factor model, regime 21d              1.623          1.744        1.560          1.444   1.434          1.567         2.664        1.592
       factor model, regime 10d              1.623          1.744        1.559          1.444   1.434          1.567         2.667        1.590
       factor model, own market variance     1.804          1.900        3.753          1.717   1.361          1.591         3.605        1.792
       sample covariance                     2.152          2.137       10.244          1.944   1.554          1.800         6.387        1.807
       Ledoit-Wolf                           2.166          2.149       10.967          1.912   1.575          1.793         6.705        1.784
       QIS shrinkage                         2.161          2.145       10.625          1.929   1.580          1.788         6.722        1.789

       Whole test period: realised and predicted volatility of the minimum-variance portfolio, Mahalanobis
       distance (1 is ideal), and the share of calendar quarters with a bias statistic between 0.8 and 1.2 (Q).
                                            min-var realised  min-var predicted  Mahalanobis  Q long-short  Q index  Q min-var
       factor model, regime 42d                        0.120              0.111        1.093         0.932    0.818      0.818
       factor model, regime 21d                        0.120              0.112        1.091         0.955    0.818      0.818
       factor model, regime 10d                        0.119              0.114        1.091         0.977    0.795      0.818
       factor model, own market variance               0.122              0.128        1.091         0.955    0.455      0.568
       sample covariance                               0.744              0.010      146.124         0.818    0.227      0.000
       Ledoit-Wolf                                     0.129              0.049        2.770         0.818    0.227      0.000
       QIS shrinkage                                   0.121              0.061        1.367         0.818    0.227      0.068

    3. Backtest: tracking-error limit 3%, industries within 3% and names within 1% of the benchmark, turnover cap
    10% per rebalance.

       regime 42d: 571 rebalances (0 with relaxed limits, 0 failed), 12 holdings written off, information ratio -0.10, 85s
                             days  predicted TE  realised TE   bias
       all                   2751         2.95%        2.99%   1.01
       2016-Feb 2020         1039         2.86%        2.82%   0.99
       Covid crash             50         3.32%        4.17%   1.22
       May 2020-2021          422         3.01%        3.17%   1.05
       2022                   251         2.99%        2.87%   0.96
       2023-Mar 2025          562         2.98%        3.07%   1.03
       Tariff shock            42         2.97%        3.24%   1.12
       Jun 2025 on            385         3.00%        2.87%   0.96

       regime 21d: 571 rebalances (0 with relaxed limits, 0 failed), 12 holdings written off, information ratio -0.06, 92s
                             days  predicted TE  realised TE   bias
       all                   2751         2.94%        3.00%   1.02
       2016-Feb 2020         1039         2.84%        2.82%   0.99
       Covid crash             50         3.28%        3.85%   1.13
       May 2020-2021          422         3.02%        3.30%   1.09
       2022                   251         2.99%        2.87%   0.96
       2023-Mar 2025          562         2.98%        3.07%   1.02
       Tariff shock            42         2.96%        3.24%   1.13
       Jun 2025 on            385         3.00%        2.88%   0.96

       regime 10d: 571 rebalances (0 with relaxed limits, 0 failed), 13 holdings written off, information ratio -0.06, 91s
                             days  predicted TE  realised TE   bias
       all                   2751         2.94%        3.00%   1.02
       2016-Feb 2020         1039         2.82%        2.82%   1.00
       Covid crash             50         3.24%        3.30%   0.98
       May 2020-2021          422         3.03%        3.32%   1.10
       2022                   251         2.99%        2.90%   0.97
       2023-Mar 2025          562         2.98%        3.09%   1.03
       Tariff shock            42         2.94%        3.36%   1.20
       Jun 2025 on            385         3.00%        2.90%   0.97

    4. Tests of the USE4 notes. Rolling bias statistics over 252 forecasts: with a perfect forecast of normal
       returns their mean absolute deviation from 1 (MRAD) is 0.036 and 90% of them lie between 0.93 and 1.07.

       MRAD by test portfolio
                                             index  long-short  eigen low  optimized  min-var
       factor model, regime 42d              0.079       0.084      0.093      0.071    0.081
       factor model, regime 21d              0.079       0.080      0.093      0.065    0.077
       factor model, regime 10d              0.079       0.079      0.094      0.062    0.073
       factor model, own market variance     0.144       0.081      0.093      0.065    0.120
       sample covariance                     0.336       0.125        nan    100.117  100.267
       Ledoit-Wolf                           0.347       0.122        nan      1.118    1.715
       QIS shrinkage                         0.345       0.123        nan      0.511    0.960

       Lowest rolling bias statistic
                                             index  long-short  eigen low  optimized  min-var
       factor model, regime 42d              0.740       0.880      0.992      0.857    0.798
       factor model, regime 21d              0.740       0.919      0.997      0.893    0.791
       factor model, regime 10d              0.740       0.951      0.998      0.926    0.787
       factor model, own market variance     0.608       0.911      0.997      0.893    0.701
       sample covariance                     0.448       0.763        nan     22.327   22.266
       Ledoit-Wolf                           0.459       0.747        nan      1.289    1.479
       QIS shrinkage                         0.453       0.755        nan      1.074    1.240

       Highest rolling bias statistic
                                             index  long-short  eigen low  optimized  min-var
       factor model, regime 42d              1.190       1.191      1.216      1.186    1.328
       factor model, regime 21d              1.191       1.169      1.199      1.153    1.296
       factor model, regime 10d              1.192       1.145      1.194      1.117    1.260
       factor model, own market variance     1.267       1.182      1.198      1.153    1.324
       sample covariance                     1.750       1.424        nan    304.440  314.765
       Ledoit-Wolf                           1.801       1.393        nan      2.605    4.476
       QIS shrinkage                         1.779       1.409        nan      3.453    3.536

       Bias statistic, portfolios optimized on random alphas (minimum risk for a unit of alpha)
                                               all  2016-Feb 2020  Covid crash  May 2020-2021    2022  2023-Mar 2025  Tariff shock  Jun 2025 on
       factor model, regime 42d               1.02           1.04         1.59           0.91    1.02           1.04          0.96         0.98
       factor model, regime 21d               1.02           1.04         1.41           0.93    1.01           1.04          0.95         0.99
       factor model, regime 10d               1.02           1.04         1.24           0.95    1.01           1.04          0.96         0.99
       factor model, own market variance      1.02           1.04         1.41           0.93    1.01           1.04          0.95         0.99
       sample covariance                    125.83          52.10       168.32          77.44  101.79         113.45        142.93       259.57
       Ledoit-Wolf                            2.16           2.23         3.63           1.46    2.12           2.50          1.88         1.82
       QIS shrinkage                          1.68           1.21         2.92           1.23    1.37           1.44          1.62         2.96

       Factors of the model at its default settings, each on its pure factor portfolio (2752 dates)
                          portfolios  mean bias  mean |bias - 1|    MRAD
       market                      1      1.032            0.032   0.079
       market, own var.            1      0.960            0.040   0.143
       industry                   12      1.026            0.026   0.053
       style                       8      1.033            0.037   0.068
       all factors                21      1.029            0.031   0.060
       industry pairs             66      1.022            0.023   0.054
       Furthest from 1: residual_volatility 1.07, beta 1.06, Telcm 1.05, Durbl 1.05, liquidity 1.05
       GARCH of the market factor, latest of 156 estimates: alpha 0.170, beta 0.795, persistence 0.965, long-run volatility 16.9% a year.

       Specific risk by decile of predicted specific volatility (1: the calmest stocks). The robust statistic
       uses the median absolute standardized return, which a few extreme returns do not move.
                           1      2      3      4      5      6      7      8      9     10     all
       bias             0.99   1.06   1.06   1.08   1.04   1.07   1.06   1.07   1.07   1.11    1.06
       robust bias      0.77   0.79   0.79   0.78   0.77   0.77   0.76   0.76   0.77   0.80    0.78
       Bias by number of returns a stock has had:
       [0, 60) 1.07 (1,456 stock-days), [60, 252) 1.02 (5,111 stock-days), [252, inf) 1.06 (1,362,250 stock-days)

       Predicted against realised betas to the capitalization-weighted universe, 43 windows of 63 bars. Slope of
       realised on predicted betas: 1 is right, above 1 the predicted betas are too close together. The weighted
       columns weight each window by the variance of the benchmark, as a covariance does.
                                             slope  weighted slope  rank corr.   error  weighted error  predicted spread  realised spread
       factor model                          1.230           1.006       0.709   0.282           0.293             0.305            0.522
       factor model, own market variance     1.218           0.998       0.708   0.283           0.294             0.309            0.522
       historical, 252 days                  0.972           0.792       0.726   0.269           0.314             0.399            0.522
       historical, 504 days                  1.063           0.836       0.709   0.283           0.317             0.351            0.522

Section 5 (`--parameters`), same run:

    5. Parameter sets against the library defaults, on the same dates and portfolios. A cell is the QLIKE of the set
       less the QLIKE of the defaults, with the t-statistic of that difference in brackets (Diebold and Mariano 1995,
       Newey-West variance): negative is better, and beyond about 2 the difference is unlikely to be chance. Calm:
       forecasts whose whole horizon lies outside the stress periods; stress: forecasts made inside them.

       Serial correlation of the returns that are scored, as the multiple 5 Newey-West lags would put on a variance
       (1: none; the standard error for one factor is 0.05):
       market 0.91, 12 industry factors 1.02 on average (0.92 to 1.14), 8 style factors 1.02 on average (0.92 to 1.18),
       specific returns of all stocks together 0.990. Furthest from 1: book_to_price 1.18, reversal 1.15, BusEq 1.14, Enrgy 1.12

       Forecasts for 1 day, made every day: all 2,752, calm 2,660, stress 92

       QLIKE difference to the defaults (t-statistic)
                                          index                                           long-short
                                          all             calm            stress          all             calm            stress
       library defaults                   QLIKE 1.626     QLIKE 1.611     QLIKE 2.064     QLIKE 1.417     QLIKE 1.407     QLIKE 1.717
       own market variance                +0.182 (+4.4)   +0.132 (+4.3)   +1.625 (+2.6)   +0.004 (+1.9)   +0.001 (+1.6)   +0.088 (+2.2)
       correlation half-life 504          -0.000 (-2.8)   -0.000 (-2.4)   -0.001 (-2.0)   +0.000 (+1.3)   +0.000 (+1.5)   +0.001 (+0.4)
       lags 5 and 2, factors              +0.016 (+2.0)   +0.015 (+1.8)   +0.044 (+0.5)   +0.000 (+0.1)   +0.001 (+2.6)   -0.031 (-1.3)
       own market variance, lags 5 and 2  +0.136 (+3.5)   +0.088 (+3.4)   +1.515 (+2.4)   +0.004 (+3.4)   +0.002 (+3.2)   +0.061 (+2.5)
       lags 5, specific                   -0.000 (-0.9)   -0.000 (-0.6)   -0.001 (-1.2)   +0.000 (+1.0)   +0.001 (+1.8)   -0.008 (-2.1)
       USE4S                              +0.014 (+1.9)   +0.014 (+1.7)   +0.040 (+0.5)   +0.011 (+4.4)   +0.009 (+4.9)   +0.060 (+1.7)
       USE4L                              +0.020 (+2.9)   +0.019 (+2.7)   +0.061 (+1.2)   +0.039 (+3.4)   +0.025 (+4.8)   +0.452 (+2.2)

       The same for the portfolios optimized on random alphas, and the realised variance of each model's own
       minimum-variance portfolio against the defaults' (negative: a better precision matrix)
                                          optimized                                       minimum-variance
                                          all             calm            stress          all             calm            stress
       library defaults                   QLIKE 1.421     QLIKE 1.409     QLIKE 1.784     vol 11.98%      vol 10.30%      vol 35.03%
       own market variance                +0.000 (+1.0)   +0.000 (+0.9)   +0.001 (+0.6)   +3.3% (+0.9)    +0.6% (+0.3)    +10.1% (+0.9)
       correlation half-life 504          +0.001 (+0.8)   +0.001 (+0.7)   +0.002 (+0.6)   -1.3% (-0.6)    +1.0% (+2.1)    -7.1% (-0.9)
       lags 5 and 2, factors              +0.002 (+1.7)   +0.002 (+1.4)   +0.010 (+1.7)   +5.6% (+1.8)    +4.2% (+2.5)    +9.0% (+0.6)
       own market variance, lags 5 and 2  +0.002 (+2.1)   +0.002 (+1.7)   +0.014 (+2.1)   +7.9% (+1.2)    +1.0% (+0.5)    +24.9% (+1.0)
       lags 5, specific                   +0.005 (+2.0)   +0.004 (+1.7)   +0.030 (+1.8)   -0.7% (-0.7)    +0.3% (+1.7)    -3.1% (-1.0)
       USE4S                              +0.019 (+2.8)   +0.011 (+3.6)   +0.240 (+1.9)   +4.1% (+1.0)    +5.5% (+3.1)    +0.6% (+0.0)
       USE4L                              +0.048 (+2.0)   +0.015 (+2.7)   +0.985 (+2.1)   +4.7% (+2.0)    +3.0% (+1.8)    +9.0% (+0.8)

       Bias statistic
                                          index                   long-short              optimized               minimum-variance
                                          all     calm    stress  all     calm    stress  all     calm    stress  all     calm    stress
       library defaults                   1.03    1.01    1.38    1.06    1.05    1.19    1.02    1.01    1.23    1.01    0.98    1.59
       own market variance                0.96    0.91    1.88    1.06    1.05    1.24    1.02    1.01    1.23    0.97    0.92    1.92
       correlation half-life 504          1.03    1.01    1.38    1.06    1.05    1.19    1.02    1.01    1.23    1.01    0.99    1.54
       lags 5 and 2, factors              1.10    1.08    1.49    1.06    1.05    1.17    1.02    1.01    1.23    1.05    1.02    1.61
       own market variance, lags 5 and 2  1.00    0.96    1.92    1.06    1.05    1.22    1.02    1.01    1.23    0.97    0.92    1.91
       lags 5, specific                   1.03    1.01    1.38    1.07    1.06    1.19    1.05    1.04    1.26    1.01    0.98    1.58
       USE4S                              1.10    1.08    1.49    1.06    1.06    1.26    1.05    1.03    1.38    1.06    1.03    1.66
       USE4L                              1.11    1.09    1.48    1.08    1.06    1.54    1.05    1.02    1.74    1.06    1.01    2.09

       Forecasts for 21 days, made every day: all 2,732, calm 2,600, stress 92

       QLIKE difference to the defaults (t-statistic)
                                          index                                           long-short
                                          all             calm            stress          all             calm            stress
       library defaults                   QLIKE 1.290     QLIKE 1.056     QLIKE 3.188     QLIKE 1.414     QLIKE 1.367     QLIKE 1.971
       own market variance                +0.108 (+2.8)   +0.107 (+2.9)   +0.554 (+3.1)   +0.002 (+2.2)   +0.001 (+1.8)   +0.035 (+2.2)
       correlation half-life 504          +0.000 (+0.3)   +0.000 (+2.0)   -0.002 (-0.8)   +0.000 (+0.8)   +0.000 (+1.1)   -0.001 (-0.3)
       lags 5 and 2, factors              +0.012 (+0.4)   -0.017 (-1.5)   +0.206 (+0.9)   +0.002 (+1.2)   +0.002 (+1.7)   +0.012 (+0.6)
       own market variance, lags 5 and 2  +0.091 (+2.4)   +0.067 (+1.9)   +0.592 (+2.2)   +0.004 (+2.0)   +0.003 (+1.8)   +0.051 (+3.3)
       lags 5, specific                   +0.000 (+1.7)   +0.000 (+1.5)   +0.000 (+2.6)   +0.000 (+0.5)   +0.000 (+0.5)   -0.003 (-0.8)
       USE4S                              +0.012 (+0.4)   -0.017 (-1.6)   +0.204 (+0.8)   +0.002 (+0.4)   -0.003 (-0.8)   +0.054 (+0.8)
       USE4L                              +0.010 (+0.4)   -0.016 (-1.6)   +0.208 (+0.9)   -0.007 (-0.8)   -0.010 (-1.4)   +0.027 (+0.2)

       The same for the portfolios optimized on random alphas, and the realised variance of each model's own
       minimum-variance portfolio against the defaults' (negative: a better precision matrix)
                                          optimized                                       minimum-variance
                                          all             calm            stress          all             calm            stress
       library defaults                   QLIKE 1.398     QLIKE 1.364     QLIKE 1.811     vol 13.31%      vol 10.54%      vol 39.51%
       own market variance                -0.000 (-2.0)   -0.000 (-2.0)   -0.001 (-1.0)   +2.6% (+1.0)    +4.3% (+1.2)    +0.3% (+0.0)
       correlation half-life 504          -0.000 (-0.5)   -0.000 (-0.3)   -0.003 (-0.7)   -1.8% (-0.9)    +0.2% (+0.1)    -3.9% (-1.4)
       lags 5 and 2, factors              -0.002 (-1.4)   -0.002 (-1.5)   -0.008 (-1.5)   -6.2% (-1.0)    -0.1% (-0.0)    -18.6% (-1.3)
       own market variance, lags 5 and 2  -0.001 (-1.1)   -0.002 (-1.3)   -0.006 (-1.0)   -3.4% (-0.6)    +1.3% (+0.3)    -11.5% (-0.7)
       lags 5, specific                   +0.002 (+0.6)   +0.002 (+0.5)   +0.004 (+0.2)   -0.4% (-0.4)    +0.7% (+1.3)    -1.8% (-0.7)
       USE4S                              -0.002 (-0.3)   -0.007 (-1.8)   +0.043 (+0.4)   -6.8% (-1.0)    -0.1% (-0.0)    -17.0% (-1.1)
       USE4L                              -0.020 (-2.3)   -0.020 (-2.4)   +0.005 (+0.0)   -7.5% (-1.0)    -2.2% (-0.6)    -14.9% (-0.8)

       Bias statistic
                                          index                   long-short              optimized               minimum-variance
                                          all     calm    stress  all     calm    stress  all     calm    stress  all     calm    stress
       library defaults                   1.01    0.84    1.88    1.06    1.03    1.06    1.03    1.01    0.99    1.21    0.94    2.93
       own market variance                0.98    0.80    1.96    1.05    1.03    1.08    1.03    1.01    0.99    1.20    0.94    2.94
       correlation half-life 504          1.01    0.84    1.87    1.06    1.03    1.06    1.03    1.01    0.99    1.19    0.94    2.82
       lags 5 and 2, factors              1.07    0.90    1.98    1.06    1.03    1.06    1.03    1.01    1.00    1.17    0.94    2.67
       own market variance, lags 5 and 2  1.03    0.85    2.03    1.06    1.03    1.07    1.03    1.01    1.00    1.16    0.93    2.66
       lags 5, specific                   1.01    0.84    1.88    1.06    1.04    1.06    1.05    1.03    1.02    1.20    0.94    2.90
       USE4S                              1.07    0.90    1.98    1.06    1.03    1.12    1.04    1.02    1.08    1.17    0.95    2.71
       USE4L                              1.08    0.91    1.97    1.05    1.02    1.26    1.02    1.00    1.19    1.15    0.92    2.84

Section 6 (`--short-histories`), same run:

    6. Short histories. Each of the 697 stocks with 756 rows and more is listed late 4 times, in 20 runs: it loses the
       start of its history up to a random date, its characteristics are computed again from what is left and the
       models are fitted on the shortened panel (2,000 late listings with a forecast that is scored).
       Columns: the returns the stock had had when the forecast was made.
       A cell: the bias statistic, then the QLIKE less that of the 'size-decile median' with the t-statistic of the
       difference (by date, Newey-West); negative is better. Cells with fewer than 50 stock-days are left empty.

       Specific risk of the stocks listed late (fitted exposures: other exposures, so specific returns of its
       own and no difference in loss here)
                             0-4                  5-19                 20-59                60-119               120-251
       stock-days            8,639                26,042               70,574               108,358              251,330
       size-decile median    1.23                 1.13                 1.12                 1.09                 1.03
       library defaults      1.03 -0.127 (-3.7)   0.99 -0.049 (-3.9)   1.05 -0.042 (-6.0)   1.06 -0.020 (-4.3)   1.03 -0.001 (-6.7)
       fitted exposures      1.04                 0.99                 1.05                 1.06                 1.04

       Total risk of the same stocks: the factor risk of their exposures plus their specific risk, against their returns
                             0-4                  5-19                 20-59                60-119               120-251
       stock-days            8,639                26,042               70,574               108,358              251,330
       size-decile median    1.13                 1.07                 1.07                 1.04                 1.01
       library defaults      1.01 -0.055 (-3.4)   0.99 -0.025 (-3.9)   1.03 -0.020 (-6.2)   1.03 -0.005 (-3.5)   1.01 -0.001 (-6.5)
       fitted exposures      1.02 -0.065 (-3.7)   1.00 -0.031 (-4.3)   1.04 -0.022 (-7.0)   1.04 -0.011 (-3.9)   1.02 -0.002 (-2.8)

       Squared specific returns of the stocks listed late over those of the same stock-days with the whole history
       (above 1: risk of factors the stock has no exposure to yet is left in its specific returns)
                             0-4                  5-19                 20-59                60-119               120-251
       size-decile median    1.29                 1.26                 1.18                 1.16                 1.02
       fitted exposures      1.20                 1.18                 1.12                 1.12                 1.02
       What 'fitted exposures' gives a stock for a characteristic it has no value for: mean squared distance to the
       exposure the stock has with its whole history, as a share of the distance of zero:
       beta 0.71, residual_volatility 0.73, momentum 0.74, reversal 0.85, liquidity 0.50

       The 33 stocks that entered the panel after the first forecast, scored on the complete panel

       Specific risk
                             0-4                  5-19                 20-59                60-119               120-251
       stock-days            73                   395                  1,094                1,525                2,912
       size-decile median    2.77                 1.49                 0.95                 0.92                 1.15
       library defaults      2.22 -2.344 (-2.1)   1.30 -0.249 (-3.7)   0.92 -0.011 (-1.0)   0.95 +0.002 (+0.2)   1.14 -0.008 (-0.9)
       fitted exposures      2.26                 1.33                 0.92                 0.95                 1.14

       Total risk
                             0-4                  5-19                 20-59                60-119               120-251
       stock-days            73                   395                  1,094                1,525                2,912
       size-decile median    2.41                 1.37                 0.95                 0.97                 1.08
       library defaults      2.03 -1.408 (-2.2)   1.23 -0.170 (-3.1)   0.93 +0.001 (+0.1)   0.99 +0.006 (+1.0)   1.08 -0.002 (-0.6)
       fitted exposures      2.02 -1.442 (-2.2)   1.24 -0.157 (-2.9)   0.94 +0.006 (+0.8)   0.99 +0.013 (+1.8)   1.08 -0.008 (-0.7)

       Stocks with 252 returns and more, specific risk on the complete panel (1,365,098 stock-days): bias statistic
       size-decile median 1.040, library defaults 1.040 (QLIKE -0.00000, t -0.0), fitted exposures 1.040 (QLIKE -0.00013, t -2.4)

Section 7 (`--new-factors --styles wide --placebo-draws 11`), run of 25 December 2026 on the same panel and the
same defaults (about 20 minutes on four cores for its fifteen models):

    7. New factors: 2,752 forecast dates (first half 1,376, second half 1,376).
       The model 'styles before' has 15 style factors. The others add:
         + accounts          earnings_quality, earnings_variability, investment_quality
         + macro             rate_sensitivity, oil_sensitivity, dollar_sensitivity
         + accounts, macro   earnings_quality, earnings_variability, investment_quality, rate_sensitivity, oil_sensitivity, dollar_sensitivity
         + placebo           placebo1_sensitivity, placebo2_sensitivity, placebo3_sensitivity
       A sensitivity is the slope of a stock's 5-bar returns on the shock of a series over 252 bars, the market's
       return held fixed. The placebo series are random numbers: what their sensitivities show is owed to the method.

       Portfolios long the fifth of the stocks highest on a characteristic and short the lowest fifth, rebuilt every
       month. Bias statistic under each model; in brackets the t-statistic of its QLIKE less that of 'styles before'
       on the same days (negative: a better forecast).
                                 styles before      + accounts         + macro            + accounts, macro  + placebo
       earnings_quality          1.12               1.04 (-2.3)        1.11 (-0.5)        1.04 (-2.3)        1.13 (+2.8)
       earnings_variability      1.12               1.06 (-3.5)        1.11 (-0.4)        1.05 (-2.6)        1.13 (+1.8)
       investment_quality        1.25               1.14 (-6.6)        1.24 (-1.7)        1.14 (-6.2)        1.27 (+3.5)
       rate_sensitivity          1.37               1.38 (+3.0)        1.04 (-6.7)        1.04 (-6.6)        1.39 (+3.1)
       oil_sensitivity           1.36               1.36 (+2.0)        1.03 (-4.6)        1.03 (-4.6)        1.34 (-2.0)
       dollar_sensitivity        1.35               1.35 (-0.2)        1.05 (-6.8)        1.05 (-6.8)        1.35 (-0.3)
       placebo1_sensitivity      1.29               1.29 (-0.6)        1.22 (-6.7)        1.22 (-6.8)        1.11 (-6.6)
       placebo2_sensitivity      1.29               1.29 (-0.4)        1.20 (-6.8)        1.20 (-6.8)        1.13 (-5.9)
       placebo3_sensitivity      1.32               1.33 (+3.1)        1.18 (-5.4)        1.18 (-5.3)        1.12 (-5.5)

       The usual portfolios, read the same way
                                 styles before      + accounts         + macro            + accounts, macro  + placebo
       index                     1.03               1.03 (+1.8)        1.03 (+0.7)        1.03 (+1.4)        1.03 (-0.4)
       long-short                1.06               1.06 (-1.8)        1.06 (-6.1)        1.05 (-6.5)        1.06 (+0.7)
       optimized                 1.02               1.02 (-1.8)        1.02 (-0.2)        1.02 (+0.6)        1.02 (-1.4)
       eigen low                 1.11               1.11 (-1.7)        1.13 (-1.8)        1.12 (-0.6)        1.12 (-1.5)
       min-variance              1.01               1.01 (-0.0)        1.02 (-1.9)        1.01 (-1.3)        1.01 (-1.5)

       Each model's own minimum-variance portfolio: realised volatility, and for the others the realised variance against
       that of 'styles before' with the t-statistic of the difference (negative: a better precision matrix)
                                 styles before            + accounts               + macro                  + accounts, macro        + placebo
       all                       11.83%                   11.83% -0.0% (-0.1)      11.47% -6.0% (-2.1)      11.49% -5.7% (-2.1)      11.59% -4.1% (-1.5)
       first half                12.77%                   12.78% +0.2% (+0.2)      12.17% -9.2% (-1.9)      12.23% -8.3% (-1.8)      12.36% -6.4% (-1.4)
       second half               10.82%                   10.80% -0.3% (-0.4)      10.74% -1.5% (-1.1)      10.70% -2.2% (-1.3)      10.77% -0.9% (-1.2)
       Mahalanobis mean          1.086                    1.082                    1.083                    1.080                    1.084

       The placebo drawn 11 times, 3 other series of random numbers each time: the realised variance of
       the minimum-variance portfolio against that of 'styles before' runs from -4.1% to +0.6% (mean -1.9%),
       and the t-statistic of the QLIKE of the long-short portfolios from -0.4 to +2.7.
       '+ macro': -6.0% and -6.1.
       '+ accounts, macro': -5.7% and -6.5.

       What the specific returns still share: the mosaic permutation test (3 groups of stocks, tiles of 2
       days, the exposures of the close before a tile held through it). The share of the variance of each model's
       residuals on their first principal component, and its mean over 200 copies with the dates of every tile
       shuffled. Excess: the first over the second, less one; p: the share of the copies that reach the model's
       figure, which is exact if the specific returns are independent across stocks.
                                 styles before      + accounts         + macro            + accounts, macro  + placebo
       first component           1.82%              1.76%              1.36%              1.34%              1.64%
       shuffled copies           1.36%              1.31%              1.19%              1.17%              1.24%
       excess                    +33.8% (p 0.005)   +33.9% (p 0.005)   +15.0% (p 0.005)   +14.9% (p 0.005)   +32.0% (p 0.005)
       by year                   +25.1%, 10 of 10   +24.5%, 9 of 10    +17.5%, 9 of 10    +16.8%, 9 of 10    +23.1%, 9 of 10
       (by year: mean excess over windows of 252 days that do not overlap, and the windows with p of 0.05 or less)
       The placebo's excess over its 11 draws: +27.6% to +32.8% (mean +30.8%). '+ macro' is below every draw in 6 of 10 years.

       The added factors, each in the first model that has it: share of the days its return is significant (|t| > 2),
       in the whole test and in each half; annual volatility of the factor; correlation of the exposures a month apart;
       variance inflation factor (how much of the exposure the other factors already give); share of stocks with a value
                                 model              |t| > 2  first   second  vol     stability  VIF    coverage
       earnings_quality          + accounts         20.1%    14.4%   25.7%   2.0%    0.95       1.7    98.9%
       earnings_variability      + accounts         17.4%    14.2%   20.5%   2.3%    0.99       2.4    97.6%
       investment_quality        + accounts         14.2%    12.6%   15.8%   1.6%    0.95       1.5    99.3%
       rate_sensitivity          + macro            34.5%    34.8%   34.2%   4.2%    0.96       4.0    99.7%
       oil_sensitivity           + macro            27.7%    23.9%   31.5%   3.6%    0.95       3.1    99.7%
       dollar_sensitivity        + macro            28.2%    25.9%   30.4%   3.2%    0.94       2.7    99.7%
       placebo1_sensitivity      + placebo          23.2%    20.6%   25.8%   2.1%    0.91       1.6    99.7%
       placebo2_sensitivity      + placebo          23.9%    19.0%   28.7%   2.2%    0.91       1.5    99.7%
       placebo3_sensitivity      + placebo          25.8%    23.0%   28.5%   2.3%    0.91       1.5    99.7%
       Factors of 'styles before' that are significant on a different share of the days in '+ accounts, macro': growth 24%
       to 17%, leverage 32% to 25%, beta 62% to 56%, book_to_price 25% to 20%, size 45% to 41%, long_term_reversal 32% to
       29%, earnings_yield 22% to 19%, reversal 44% to 42%, momentum 57% to 55%, dividend_yield 28% to 26%

What it shows, in short (the full reading is in README section 7.5):

- The factor model is calibrated in calm markets on every test; the minimum-variance portfolio comes out
  at 0.95. The rolling covariances are not: with 490 stocks and 504 days they under-predict the risk of the
  portfolio optimized on them by a factor 1.6 to 2.9, and the sample covariance is unusable.
- No forecast is calibrated through a crash; the default model comes closest. In the Covid crash the index
  reads 1.42, against 2.04 for the model with its own market variance and 3.6 for the rolling windows, and in
  the twenty months after it 1.05, against 0.71 and 0.6. A figure pooled over eleven years can be the average
  of such errors (0.96 for the model with its own market variance), so the scorecard is read by period.
- The market factor's GARCH forecast, the default since this run. The yearly windows of the index run from
  0.74 to 1.19 instead of 0.61 to 1.27 (MRAD 0.079 instead of 0.144), and its QLIKE is lower in six of the
  seven periods (1.63 against 1.81 overall; 2022 is the exception). The minimum-variance portfolio reads
  1.01 instead of 0.97 with an MRAD of 0.077 instead of 0.119, and realises 12.0% instead of 12.2%. Random
  long-short portfolios change only in the Covid crash (1.33 instead of 1.39) and the style factor `beta`
  reads 1.06 instead of 1.03; optimized portfolios, the other factors and predicted betas stay within 0.01.
  With `--horizon 21` (131 monthly forecasts) the index reads 0.95 instead of 0.91 with a QLIKE of 1.08
  instead of 1.16, and the minimum-variance portfolio shows no difference. Where the forecast is the slower
  one, a jump in volatility after a history without volatility clustering, is measured in
  `examples/factor_risk_model_calibration.py` (README sections 5.7 and 7.4).
- `regime_half_life` moves the long-short and minimum-variance rows and no longer the index. 21 or 10 days
  instead of 42 gives a lower or an equal QLIKE for long-short portfolios in every period but the tariff
  shock, where the three are within 0.012. In the backtest 21 days brings the Covid crash from 4.2% to 3.9%
  against the 3% limit and costs 0.1 points in the twenty months after it. 21 is the library default since
  the run of 13 December 2026; it was 42 before.
- The eigenfactor adjustment, on by default, moves only the minimum-variance rows. Measured on 13 and 14
  December 2026 with the model's own market variance: 1.00 without it in the calm years, 0.95 with it. With
  three years of history behind the first forecast there is little bias left to remove; it earns its place
  while a model is young (README section 5.7).
- 24 of the 221 companies that left the index since 2016 have no price at any free source: 20 takeovers or
  mergers and 4 dropped after their value collapsed (DO, ESV, FTR, MNK).
- Section 4. The industries and styles stay close to 1 in every yearly window (MRAD 0.053 and 0.068), and
  with its own forecast so does the market factor (0.079; 0.143 without it). Hedged and optimized portfolios
  are forecast about as well as fat tails allow (MRAD 0.065 to 0.080 against 0.05 to 0.06 for a perfect
  forecast); on the QIS and Ledoit-Wolf covariances the optimized portfolios read 1.7 and 2.2.
- Section 5. The returns of these stocks have little serial correlation, and none of the parameter values of
  the USE4 notes is a gain over the library's defaults at one day. Taking the market factor's forecast away
  costs the index 0.182 of QLIKE at one day (t 4.4) and 0.108 over 21 days, scored from every date (t 2.8).
  Lags on the factors cost the index 0.016 beside that forecast (t 2.0), where without it they gained 0.046;
  the half-lives of USE4S and USE4L are worse at one day for long-short and optimized portfolios. Over 21
  days nothing else is distinguishable from the defaults: the minimum-variance portfolios of the lagged and
  slower models realise 6% to 8% less variance (t -1.0), the direction to expect for a monthly horizon and
  not an amount eleven years can confirm.
- Section 6. A stock the model has hardly seen was given too little risk. With the typical variance of its size
  decile as the stand-in, the bias statistic of its specific risk is 1.23 in its first five returns and 1.13 in
  the next fifteen, and that of its total risk 1.13 and 1.07. Two causes of about the same size: the median of a
  size decile is a low stand-in for variances that are skewed to the right (the stocks with a year of returns
  read 1.16 against it and 1.06 against their own forecasts), and the stock has no exposure yet to the styles
  that need returns, so what those factors do to it stays in its specific returns, which are 1.29 times as large
  squared as with its whole history. The structural specific risk, a default since December 2026, is scaled to
  the mean of the stocks it is fitted on and counts the factor part in: it reads 1.03 and 0.99 (total risk 1.01
  and 0.99), with a lower QLIKE at every length of history up to 120 returns (t -3.7 to -6.0). Fitted exposures
  take a third of the factor part out of the specific returns; they are a little better still for the stocks
  listed late and no better for the 33 that really were young, so they stay an option. The first five days
  of those 33, spin-offs for the most part, are under-predicted by any of the three (2.2 to 2.8).
- Section 7. The fifteen-style model under-predicts the risk of a portfolio sorted on asset growth and share
  issuance by 25% and on accruals or the variability of earnings by 12%; with the three account styles the
  figures are 14%, 4% and 6% (t -6.6, -2.3, -3.5) and nothing else moves, so they are in the library's default
  set. A sort on a sensitivity to anything finds risk the model lacks, random numbers included (1.29 to 1.32),
  which is why the placebo is there. The sensitivities to rates, oil and the dollar go beyond it: their own
  tilts come back from 1.35 to 1.37 to within 5%, they take a third of the placebo tilts' excess where placebo
  styles take none of theirs, and random long-short portfolios are forecast better (t -6.1; -0.4 to +2.7 over
  eleven placebo models). The minimum-variance portfolio realises 6.0% less variance with them (t -2.1),
  nearly all of it before mid-2021; a placebo model gives -4.1% to +0.6%, so the macro series do more than
  every draw by a margin that eleven years do not settle. They are a function of the library
  (`macro_sensitivities`), not a default. The mosaic permutation test refuses every model (p = 0.005, the
  lowest 200 copies give, and in nine or ten years of ten): the specific returns are not independent. The
  first component of the residuals stands 34% above its shuffled copies before, 15% with the three
  sensitivities, 28% to 33% with a placebo and 34% with the account styles, so the sensitivities take away
  more than half of what the test sees and a placebo a tenth.
- Specific risk is 6% too low on average and a fifth too high on an ordinary day (robust statistic 0.78): the
  few days with company news make up the difference.
- The model's betas are right where the variance is (weighted slope 1.01) and too close together in a typical
  quarter (slope 1.23), because the betas of stocks move closer together on the days the market moves most.
  The historical betas of a year are the reverse (0.79 and 0.97), and the errors of the two are close.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import pickle
import sys
import textwrap
import time
import warnings
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from factorlab.backtesting import BacktestEngine
from factorlab.backtesting.cpcv import PrecomputedPipeline
from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer
from factorlab.risk import (FactorRiskModel, RollingCovariance, calibrated_bias, compare_risk_models,
                            evaluate_factor_forecasts, evaluate_predicted_beta, evaluate_risk_model,
                            evaluate_specific_risk, fold_thin_groups, mosaic_permutation_test, mosaic_residuals,
                            simulate_factor_panel, tilt_portfolios)
from factorlab.risk.characteristics import (CORE_STYLES, STYLE_CHARACTERISTICS, macro_sensitivities, macro_shocks,
                                            style_characteristics)
from factorlab.strategy.strategy import Strategy

ANN = 252
START = "2013-01-01"                       # first price: three years before the first forecast
FIRST_FORECAST = "2015-12-31"              # the first return scored is the one of 4 January 2016
WINDOW = 504                               # bars of the rolling covariances
HALF_LIVES = (42.0, 21.0, 10.0)            # regime_half_life of the factor model; 21 is the library default
# The default model without the GARCH forecast of the market factor's volatility (`market_vol=None`): the market
# factor keeps the exponentially weighted variance of every other factor, as it did by default until December 2026
OWN_MARKET = "factor model, own market variance"
ROLLING = {"sample covariance": "covariance", "Ledoit-Wolf": "ledoit_wolf", "QIS shrinkage": "qis_covariance"}
TESTS = {"random_long_short": "random long-short portfolios", "cap_weight": "capitalization-weighted index",
         "min_variance": "minimum-variance portfolio"}
# Section 4: test portfolios of the rolling bias statistics, and the settings of the other tests of the USE4 notes
ROLLING_TESTS = {"cap_weight": "index", "random_long_short": "long-short", "eigenfactors_low": "eigen low",
                 "optimized": "optimized", "min_variance": "min-var"}
N_OPTIMIZED = 100                          # portfolios optimized on random alphas
BETA_HORIZON = 63                          # bars over which a realised beta is measured
SHORT_HISTORY = (0, 60, 252, np.inf)       # specific risk by number of returns a stock has had
# Section 5: parameter sets, each a set of changes to the library's defaults. USE4S and USE4L are the values of the
# USE4 notes (tables 4.1 and 5.1): factor volatility half-life 84 or 252 days with 5 Newey-West lags, correlation
# half-life 504 with 2 lags, volatility regime adjustment half-life 42 or 168, specific volatility half-life 84 or
# 252 with 5 lags whose autocorrelations are measured over a half-life of 252.
DEFAULTS = "library defaults"
PARAMETER_SETS: Dict[str, Dict[str, Any]] = {
    "own market variance": {"market_vol": None},
    "correlation half-life 504": {"corr_half_life": 504.0},
    "lags 5 and 2, factors": {"nw_lags": 5, "corr_nw_lags": 2, "specific_nw_lags": 0},
    "own market variance, lags 5 and 2": {"market_vol": None, "nw_lags": 5, "corr_nw_lags": 2, "specific_nw_lags": 0},
    "lags 5, specific": {"specific_nw_lags": 5, "specific_nw_half_life": 252.0},
    "USE4S": {"vol_half_life": 84.0, "nw_lags": 5, "corr_half_life": 504.0, "corr_nw_lags": 2, "regime_half_life": 42.0,
              "specific_half_life": 84.0, "specific_nw_lags": 5, "specific_nw_half_life": 252.0},
    "USE4L": {"vol_half_life": 252.0, "nw_lags": 5, "corr_half_life": 504.0, "corr_nw_lags": 2, "regime_half_life": 168.0,
              "specific_half_life": 252.0, "specific_nw_lags": 5, "specific_nw_half_life": 252.0},
}
PARAMETER_HORIZONS = (1, 21)               # one day, and the one month USE4 is built for
SERIAL_LAGS = 5                            # lags over which section 5 measures serial correlation (USE4's for volatilities)
PARAMETER_TESTS = {"cap_weight": "index", "random_long_short": "long-short", "optimized": "optimized"}
STRESS = ("Covid crash", "Tariff shock")   # the periods of PERIODS that count as stress in section 5
# Section 6: what the model says about a stock it has hardly seen. `SIZE_DECILE` is the library's rule until
# December 2026 (`specific_structural=False`): the typical variance of the stock's size decile stands in for its
# own, which is used alone from 60 returns on.
SIZE_DECILE = "size-decile median"
SHORT_HISTORY_SETS: Dict[str, Dict[str, Any]] = {
    SIZE_DECILE: {"specific_structural": False},
    DEFAULTS: {},
    "fitted exposures": {"missing_exposures": "fit"},
}
HISTORY_BINS = (0, 5, 20, 60, 120, 252)    # returns a stock has had when the forecast is made
LATE_GROUPS = 5                            # every stock is listed late in one of them,
LATE_REPEATS = 4                           # that many times, each time at another random date
# Section 7: factors a model does not have yet. `BEFORE` is the model with the styles of the run less the three read
# from the accounts in December 2026; the other models add those, the sensitivities to macro series, both, and
# sensitivities to series of random numbers built the same way (the placebo).
BEFORE = "styles before"
ACCOUNT_STYLES = ("earnings_quality", "earnings_variability", "investment_quality")
WITH_ACCOUNTS, WITH_MACRO, WITH_BOTH, WITH_PLACEBO = "+ accounts", "+ macro", "+ accounts, macro", "+ placebo"
N_PLACEBO = 3                              # series of random numbers, as many as there are macro series
SHUFFLES = 200                             # shuffled copies of the mosaic permutation test
MOSAIC_BATCH = 2                           # days in a tile of the mosaic test, which holds the exposures through it
SENSITIVITY_WINDOW, SENSITIVITY_BARS = 252, 5      # the regression behind a sensitivity: bars, and bars per return
NEW_FACTOR_TESTS = {"cap_weight": "index", "random_long_short": "long-short", "optimized": "optimized",
                    "eigenfactors_low": "eigen low", "min_variance": "min-variance"}
# Periods of the scorecard, by forecast date (both ends included). The two stress windows are short on purpose.
PERIODS = {
    "2016-Feb 2020": ("2015-12-31", "2020-02-19"),
    "Covid crash": ("2020-02-20", "2020-04-30"),
    "May 2020-2021": ("2020-05-01", "2021-12-31"),
    "2022": ("2022-01-03", "2022-12-30"),
    "2023-Mar 2025": ("2023-01-03", "2025-03-31"),
    "Tariff shock": ("2025-04-01", "2025-05-30"),
    "Jun 2025 on": ("2025-06-02", None),
}
TE_LIMIT, GROUP_LIMIT, ACTIVE_LIMIT, TURNOVER_CAP, IC = 0.03, 0.03, 0.01, 0.10, 0.05

# ---- what the data sources get wrong, found while building this panel (December 2026) ---------------------------
# Companies that changed ticker and still trade: Wikipedia's change log has the old symbol.
RENAMED = {"ADS": "BFH", "FBHS": "FBIN", "GPS": "GAP", "HFC": "DINO", "WLTW": "WTW", "DWDP": "DD", "ARNC": "HWM"}
# Ticker at Tiingo when it differs (First Republic), and a company the name check wrongly rejects (Aimco).
PRICE_ALIASES = {"FRC": "FRCB", "AIV": "AIV"}
# SEC number (CIK) of departed companies that Massive's reference files under a later holder of the ticker, or not
# at all. Each was checked against the company name data.sec.gov returns for it.
MANUAL_CIK = {
    "FRX": "0000038074", "LLL": "0001056239", "XL": "0000875159", "BBBY": "0000886158", "CMCSK": "0001166691",
    "OGN": "0001821825", "ENDP": "0001593034", "DISCK": "0001437107", "DISCA": "0001437107", "AET": "0001122304",
    "BCR": "0000009892", "RTN": "0001047122", "CVC": "0001053112", "ALXN": "0000899866", "LVLT": "0000794323",
    "PETM": "0000863157", "SNI": "0001430602", "YHOO": "0001011006",
}
# Companies that re-registered with the SEC under a new number (holding-company reorganizations, mergers): the
# filings before the change are under the old one. Without them Exxon, Disney or BlackRock have no share count.
PREDECESSOR_CIKS = {
    "XOM": ["0000034088"], "DIS": ["0001001039"], "BLK": ["0001364742"], "CI": ["0000701221"],
    "AVGO": ["0001649338", "0001441634"], "MDT": ["0000064670"], "WBA": ["0000104207"], "APA": ["0000006769"],
    "XRX": ["0000108772"], "VTRS": ["0001623613", "0000069499"], "DINO": ["0000048039"], "ICE": ["0001174746"],
    "FTI": ["0001135152"],
}
# No SIC code at the SEC: Altaba (the former Yahoo) is filed as an investment company, First Republic and
# Signature Bank filed with the FDIC.
SIC_OVERRIDES = {"YHOO": 7370.0, "FRC": 6022.0, "SBNY": 6022.0}
FUNDAMENTALS = ["shares_outstanding", "weighted_shares", "book_equity", "net_income", "total_assets", "revenue",
                "operating_cash_flow"]
# Industries of the risk model (`--industries`): the 12 sectors the panel is built with, or a finer Fama-French
# scheme, whose thin industries are folded (`--min-names`). The column the model then reads:
INDUSTRY_SCHEMES = ("ff12", "ff17", "ff30", "ff38", "ff48", "ff49")
RISK_INDUSTRY = "risk_industry"
FOLD_BELOW = 10
GENERIC_AGENT = "python-factorlab"


def say(*parts: Any) -> None:
    print(*parts, flush=True)


# ====================================================================================================================
# 1. The panel
# ====================================================================================================================
def undo_double_adjustment(prices: pd.DataFrame, tolerance: float = 0.05) -> Tuple[pd.DataFrame, List[tuple]]:
    """
    Repair total-return prices where a spin-off was adjusted twice.

    Yahoo records some spin-offs both as a split and as a dividend. `close` is divided by the split ratio,
    and `adj_close` then takes the dividend off as well, against a price the split has already reduced
    (Danaher and Fortive, 5 July 2016: +61% instead of +3.6%). On a split day where the return of
    `adj_close` and the return of `close` plus dividend differ by more than `tolerance`, the earlier
    `adj_close` values are rescaled so that the day shows the return of the split-adjusted price. Returns
    the repaired panel and the list of `(date, ticker, return before, return after)`.
    """
    need = {"close", "adj_close", "dividends", "splits"}
    if not need <= set(prices.columns):
        return prices, []
    close, adj = prices["close"].unstack(), prices["adj_close"].unstack()
    paid, split = prices["dividends"].unstack().fillna(0.0), prices["splits"].unstack().fillna(0.0)
    r_adj, r_px = adj / adj.shift(1) - 1.0, close / close.shift(1) - 1.0
    r_div = (close + paid) / close.shift(1) - 1.0
    flagged = (((r_adj - r_div).abs() > tolerance) & (split != 0.0)).stack()
    fixes: List[Tuple[Any, str, float, float]] = []
    for when, ticker in flagged[flagged].index:
        before, after = float(r_adj.loc[when, ticker]), float(r_px.loc[when, ticker])
        adj.loc[adj.index < when, ticker] *= (1.0 + before) / (1.0 + after)
        fixes.append((when, ticker, before, after))
    if fixes:
        prices = prices.copy()
        prices["adj_close"] = adj.stack(future_stack=True).reindex(prices.index).to_numpy()
    return prices, fixes


def clean_share_counts(shares: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """
    Undo unit errors in share counts and drop values far from a stock's usual level.

    `shares` is dates x tickers on one split basis, so a company's count moves slowly. A value within a
    factor 3 of the ticker's median times 1000 or a million (or one over them) was filed in thousands or
    millions and is rescaled; what is still more than a factor 6 from the median is dropped, such as the one
    share of a company that exists for a merger. Returns the cleaned frame and the number of values rescaled
    and dropped.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(shares.where(shares > 0.0))
    typical = logs.median(axis=0)
    off = logs - typical
    power = (off / np.log(1000.0)).round()
    unit = (power != 0) & (power.abs() <= 2) & ((off - power * np.log(1000.0)).abs() < np.log(3.0))
    logs = logs.where(~unit, logs - power * np.log(1000.0))
    far = (logs - typical).abs() > np.log(6.0)
    return np.exp(logs.where(~far)), int(unit.sum().sum()), int(far.sum().sum())


def on_split_basis(reported: pd.DataFrame, split_events: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Share counts as reported on each date -> today's split basis (multiplied by every later split ratio).

    `split_events` come from `share_split_events`: their `share_ratio` is what one share became, which is 1 for
    the spin-offs that Yahoo lists among the splits.
    """
    out = reported.reindex(reported.index.union(days)).sort_index().ffill().reindex(days)
    for ticker, events in split_events[split_events["ticker"].isin(out.columns)].groupby("ticker"):
        for when, ratio in zip(pd.to_datetime(events["date"]), events["share_ratio"]):
            out.loc[days < when, ticker] *= float(ratio)
    return out


def split_share_classes(cap: pd.Series, company: pd.Series, member: pd.Series) -> pd.Series:
    """
    Divide a company's capitalization between its share classes in the index.

    `cap`, `company` (one id per company, e.g. the CIK) and `member` are aligned on `(date, ticker)`.
    Alphabet is in the index as GOOG and GOOGL and each row carries the whole company; the two would count
    twice in a benchmark. Only member rows share: a renamed company can appear under two tickers of which
    one is a member at a time, and the other must not halve it.
    """
    counted = cap.notna() & member.astype(bool) & company.notna()
    n = counted.groupby([cap.index.get_level_values(0), company]).transform("sum")
    several = counted & (n > 1)
    out = cap.copy()
    out[several] = cap[several] / n[several]
    return out


def match_ciks(
    tickers: Iterable[str],
    wikipedia: pd.Series,
    last_price: pd.Series,
    member_end: pd.Series,
    end: Any,
    active: Optional[pd.DataFrame] = None,
    delisted: Optional[pd.DataFrame] = None,
    manual: Optional[Mapping[str, str]] = None,
    symbols: Optional[Mapping[str, str]] = None,
    max_days: int = 45,
) -> pd.DataFrame:
    """
    SEC number (CIK) for each ticker that has prices.

    Today's index members take the CIK in Wikipedia's constituents table. A departed company that still
    trades takes it from Massive's list of active tickers. A delisted one takes the entry of Massive's
    delisted list whose last trading day is within `max_days` of the stock's last price or of the day it
    left the index: a ticker is reused, and the date is what tells the companies apart. `manual` wins over
    Massive. Returns a frame indexed by ticker with `cik` (None when not found) and `how`.
    """
    end = pd.Timestamp(end)
    manual, symbols = dict(manual or {}), dict(symbols or {})
    live = None if active is None else active[active["cik"].notna()].drop_duplicates("ticker").set_index("ticker")["cik"]
    dead = None if delisted is None else delisted[delisted["cik"].notna()]
    rows = []
    for ticker in tickers:
        row: Dict[str, Any] = {"ticker": ticker, "cik": None, "how": "not found"}
        seen = last_price.get(ticker)
        dotted = ticker.replace("-", ".")
        if ticker in wikipedia.index and pd.notna(wikipedia[ticker]):
            row.update(cik=f"{int(wikipedia[ticker]):010d}", how="wikipedia")
        elif pd.isna(seen):
            row.update(how="no price")
        elif ticker in manual:
            row.update(cik=manual[ticker], how="manual")
        elif live is not None and dotted in live.index and (end - seen).days < 10:
            row.update(cik=str(live[dotted]).zfill(10), how="massive active")
        elif dead is not None:
            found = dead[dead["ticker"].isin([dotted, ticker, symbols.get(ticker, ticker)])]
            dated = found[found["delisted"].notna()]
            if len(dated):
                anchors = [d for d in (seen, member_end.get(ticker)) if pd.notna(d)]
                gap = pd.concat([(dated["delisted"] - d).abs().dt.days for d in anchors], axis=1).min(axis=1)
                if gap.min() <= max_days:
                    row.update(cik=str(dated.loc[gap.idxmin(), "cik"]).zfill(10), how="massive delisted")
            elif len(found) == 1:
                row.update(cik=str(found.iloc[0]["cik"]).zfill(10), how="massive delisted, undated")
        rows.append(row)
    return pd.DataFrame(rows, columns=["ticker", "cik", "how"]).set_index("ticker")


def membership(intervals: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Dates x ids, True while the id is in the index (`intervals`: `PointInTimeUniverse.to_frame()`)."""
    ids = sorted(intervals["id"].unique())
    member = pd.DataFrame(False, index=days, columns=ids)
    for _, row in intervals.iterrows():
        until = row["end"] if pd.notna(row["end"]) else days[-1] + pd.Timedelta(days=1)
        member.loc[(days >= row["start"]) & (days < until), row["id"]] = True
    return member


def survivorship(panel: pd.DataFrame, intervals: pd.DataFrame, since: Any) -> Dict[str, Any]:
    """
    How much of the index is missing from the panel since `since`.

    "Priced" is a member-day with a price, "usable" one that also has a capitalization and an industry
    (what the risk model needs). `by_year` has the yearly means, `missing` the member-days without a
    price per ticker.
    """
    days = panel.index.get_level_values(0).unique().sort_values()
    member = membership(intervals, days).loc[pd.Timestamp(since):]
    ids = member.columns
    priced = panel["close"].unstack().reindex(index=member.index, columns=ids).notna()
    usable = (panel["mkt_cap"].notna() & panel["industry"].notna()).unstack()
    usable = usable.reindex(index=member.index, columns=ids).fillna(False).astype(bool)
    ever = member.any(axis=0)
    departed = ever & ~member.iloc[-1]
    has_price = (member & priced).any(axis=0)
    share_priced = (member & priced).sum(axis=1) / member.sum(axis=1)
    share_usable = (member & usable).sum(axis=1) / member.sum(axis=1)
    lost = (member & ~priced).sum(axis=0)
    by_year = pd.DataFrame({"members": member.sum(axis=1), "priced": share_priced, "usable": share_usable})
    return {
        "since": pd.Timestamp(since), "ever_members": int(ever.sum()), "departed": int(departed.sum()),
        "departed_without_price": int((departed & ~has_price).sum()),
        "departed_partly_priced": int((departed & has_price & (lost > 0)).sum()),
        "member_days": int(member.sum().sum()), "member_days_missing": int(lost.sum()),
        "priced": float(1.0 - lost.sum() / member.sum().sum()), "priced_worst_day": float(share_priced.min()),
        "usable": float((member & usable).sum().sum() / member.sum().sum()),
        "by_year": by_year.groupby(by_year.index.year).mean(), "missing": lost[lost > 0].sort_values(ascending=False),
    }


def _by_ticker(by_cik: pd.DataFrame, cik_of: pd.Series) -> pd.DataFrame:
    """`(date, CIK)` rows -> `(date, ticker)` rows; a company with two share classes appears under both."""
    pairs = pd.DataFrame({"ticker": cik_of.index.to_numpy(), "cik": cik_of.to_numpy()})
    flat = by_cik.reset_index().rename(columns={"ticker": "cik"})
    return flat.merge(pairs, on="cik").drop(columns="cik").set_index(["date", "ticker"]).sort_index()


def _yahoo_share_counts(tickers: Sequence[str], start: Any, end: Any) -> pd.DataFrame:
    """Yahoo's history of shares outstanding (dates x tickers, as reported; it starts around 2015)."""
    import yfinance as yf

    columns = {}
    for ticker in tickers:
        series = None
        for _ in range(3):
            try:
                series = yf.Ticker(ticker).get_shares_full(start=f"{pd.Timestamp(start):%Y-%m-%d}",
                                                           end=f"{pd.Timestamp(end):%Y-%m-%d}")
                break
            except Exception:                      # noqa: BLE001 (Yahoo fails in many ways; the fallback is optional)
                time.sleep(1.0)
        if series is not None and len(series):
            series = series[~series.index.duplicated(keep="last")]
            index = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
            columns[ticker] = pd.Series(series.to_numpy(dtype=float), index=index).groupby(level=0).last()
        time.sleep(0.2)
    return pd.DataFrame(columns)


def build_panel(start: str = START, end: Optional[str] = None, max_tiingo_requests: Optional[int] = None,
                refresh: bool = False, fundamentals: Optional[Sequence[str]] = None,
                fiscal_period_of: Sequence[str] = (),
                store_name: str = "sp500_risk_panel") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Download and assemble the S&P 500 research panel. Returns `(panel, info)`.

    `panel` is indexed by `(date, ticker)` with total-return `close`, `ret`, `mkt_cap`, `in_universe`,
    `industry`, the fundamentals and the style characteristics. `info` records where every figure came
    from: price source per ticker, tickers without prices, repairs made, and the index membership intervals.
    The result is cached once a day; `refresh=True` rebuilds it. `fundamentals` adds fields of the SEC filings
    to the five the risk model needs (any name `EdgarClient.fundamentals` knows), and `fiscal_period_of` keeps,
    for the fields it lists, the end of the fiscal period each value belongs to (column `<field>_fiscal_period`:
    it changes on the day a new quarter becomes known). Give such a panel its own `store_name` so that it is
    cached apart from this example's.
    """
    from factorlab.data.share_basis import filed_share_counts, share_split_events
    from factorlab.data.sources import (EdgarClient, MassiveClient, build_equity_panel, fetch_delisting_aware_prices,
                                        fetch_sp500_universe)
    from factorlab.data.sources._http import default_cache_dir

    last = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    store = default_cache_dir() / "examples" / f"{store_name}_{start}_{last:%Y-%m-%d}.pkl"
    fields = list(dict.fromkeys([*FUNDAMENTALS, *(fundamentals or [])]))
    if store.exists() and not refresh:
        with open(store, "rb") as handle:
            stored = pickle.load(handle)
        if stored[1].get("counts_read_by") == "filing date":   # else from a version with errors in `mkt_cap` around splits
            return stored
    started = time.time()

    # ---- members and prices
    universe = fetch_sp500_universe(start=start, aliases=RENAMED)
    ids = universe.ever_members(start=start, end=last)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # massive=False: its free plan has two years of prices, and each ticker costs a slow request
        prices = fetch_delisting_aware_prices(ids, start, last, universe=universe, massive=False, on_bias="ignore",
                                              aliases=PRICE_ALIASES, max_tiingo_requests=max_tiingo_requests)
    info: Dict[str, Any] = {key: (dict(value) if hasattr(value, "items") else list(value))
                            for key, value in prices.attrs.items()
                            if key in ("price_sources", "source_counts", "missing_tickers", "recycled_tickers",
                                       "name_mismatches", "ticker_aliases", "not_fetched", "partial_tickers")}
    info["counts_read_by"] = "filing date"
    splits = pd.DataFrame(prices.attrs.get("split_events"))
    splits.columns = ["date", "ticker", "ratio"][: splits.shape[1]]
    prices.attrs = {}
    prices, info["double_adjustments"] = undo_double_adjustment(prices)
    prices.attrs["split_events"] = splits
    days = prices.index.get_level_values(0).unique().sort_values()
    say(f"   prices: {info['source_counts']}, {len(days)} days ({time.time() - started:.0f}s)")

    # ---- SEC number of every priced company
    flat = prices["close"].reset_index()
    intervals = universe.to_frame()
    active = delisted = None
    if os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY"):
        massive = MassiveClient(max_age_days=30.0)
        delisted, active = massive.tickers(active=False), massive.tickers(active=True)
    else:
        say("   no MASSIVE_API_KEY: departed companies outside MANUAL_CIK get no share count")
    ciks = match_ciks(ids, universe.metadata["cik"].dropna(), flat.groupby("ticker")["date"].max(),
                      intervals.groupby("id")["end"].max(), last, active=active, delisted=delisted,
                      manual=MANUAL_CIK, symbols=info.get("ticker_aliases"))
    info["cik"] = ciks
    cik_of = ciks.loc[ciks["cik"].notna() & (ciks["how"] != "no price"), "cik"]
    cik_of = cik_of[cik_of.index.isin(set(flat["ticker"]))]

    # ---- fundamentals and industry codes, by SEC number
    edgar = EdgarClient(user_agent=os.environ.get("SEC_USER_AGENT") or GENERIC_AGENT, requests_per_second=5.0,
                        max_age_days=30.0)
    kept = [f for f in fiscal_period_of if f in fields]
    counts = ["shares_outstanding", "weighted_shares"]
    wanted = dict(fields=fields, period_end_for=list(dict.fromkeys([*counts, *kept])), filed_for=counts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        companies = sorted(set(cik_of))
        profiles = edgar.company_profiles(companies)
        filed = edgar.fundamentals(companies, days, **wanted)
        info["no_xbrl"] = sorted(cik_of.index[cik_of.isin(list(filed.attrs.get("no_xbrl", [])))])
        filed.attrs = {}
        fundamentals = _by_ticker(filed, cik_of)
        earlier = []
        for ticker, old in PREDECESSOR_CIKS.items():
            if ticker not in cik_of.index:
                continue
            for cik in old:                          # the first number listed is the most recent predecessor
                piece = edgar.fundamentals([cik], days, **wanted)
                piece.attrs = {}
                if len(piece):
                    earlier.append(_by_ticker(piece, pd.Series({ticker: cik})))
        for piece in earlier:
            fundamentals = fundamentals.combine_first(piece.reindex(columns=fundamentals.columns))
    # `build_equity_panel` drops the `_period_end` and `_filed` columns once the capitalization is computed
    for name in kept:
        if f"{name}_period_end" in fundamentals.columns:
            fundamentals[f"{name}_fiscal_period"] = fundamentals[f"{name}_period_end"]
            if name not in ("shares_outstanding", "weighted_shares"):
                fundamentals = fundamentals.drop(columns=f"{name}_period_end")
    sic = profiles["sic"].reindex(cik_of.to_numpy()).set_axis(cik_of.index)
    for ticker, code in SIC_OVERRIDES.items():
        if ticker in sic.index and pd.isna(sic[ticker]):
            sic[ticker] = code
    say(f"   SEC: {len(companies)} companies, {int(sic.notna().sum())} of {len(sic)} tickers with a SIC code "
        f"({time.time() - started:.0f}s)")

    # Yahoo lists spin-offs among the splits: what each entry did to the share count, checked with the filings
    fundamentals = fundamentals.sort_index()
    splits = share_split_events(splits, counts=filed_share_counts(fundamentals))
    prices.attrs["split_events"] = splits
    info["spin_offs"] = [(r.date, r.ticker, r.ratio, r.share_ratio) for r in splits.itertuples(index=False)
                         if abs(r.ratio / r.share_ratio - 1.0) > 1e-9]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel = build_equity_panel(prices, fundamentals=fundamentals, universe=universe, sic=sic,
                                   industry_scheme="ff12", on_bias="ignore")
    panel.attrs = {}

    # ---- capitalization: price x cleaned share count, both restated for share splits and for nothing else
    names = panel.index.get_level_values(1).unique().sort_values()
    split_price = (panel["close_unadj"] / panel["share_factor"]).rename("price")
    price = split_price.unstack().reindex(index=days, columns=names)
    member = panel["in_universe"].astype(bool).unstack().reindex(index=days, columns=names).fillna(False).astype(bool)
    raw = (panel["mkt_cap"] / split_price).unstack().reindex(index=days, columns=names)
    filed_shares, rescaled, dropped = clean_share_counts(raw)
    filed_shares = filed_shares.ffill(limit=300).where(price.notna())
    info["share_counts"] = {"rescaled": rescaled, "dropped": dropped, "yahoo_whole_history": [], "yahoo_gaps": []}

    # Yahoo's share counts for stocks that still trade and have member-days without a capitalization: companies with
    # several share classes (Visa, Berkshire), or whose history sits with a predecessor not listed above.
    recent = flat.groupby("ticker")["date"].max().reindex(names) >= last - pd.Timedelta(days=10)
    short = (member & price.notna() & filed_shares.isna()).sum(axis=0)
    ask = [t for t in names if short[t] >= 21 and recent[t] and info["price_sources"].get(t) == "yahoo"]
    shares = filed_shares.copy()
    if ask:
        reported = _yahoo_share_counts(ask, pd.Timestamp(start) - pd.Timedelta(days=200), last + pd.Timedelta(days=1))
        if len(reported.columns):
            yahoo = on_split_basis(reported, splits, days).rolling(126, min_periods=1).median()
            yahoo = clean_share_counts(yahoo)[0].ffill().bfill()         # before Yahoo's first value: that value
            for ticker in yahoo.columns:
                both = filed_shares[ticker].notna() & yahoo[ticker].notna()
                ratio = np.nan
                if both.sum() > 20:
                    ratio = float(np.exp(np.log(filed_shares[ticker][both] / yahoo[ticker][both]).median()))
                if np.isfinite(ratio) and not 0.5 < ratio < 2.0:
                    # the SEC figure counts something else (one share class): Yahoo for the whole history
                    shares[ticker] = yahoo[ticker].where(price[ticker].notna())
                    info["share_counts"]["yahoo_whole_history"].append(ticker)
                else:
                    gap = shares[ticker].isna() & yahoo[ticker].notna() & price[ticker].notna()
                    shares.loc[gap, ticker] = yahoo.loc[gap, ticker]
                    info["share_counts"]["yahoo_gaps"].append(ticker)
    panel["mkt_cap"] = (price * shares).stack(future_stack=True).reindex(panel.index)
    panel["cik"] = cik_of.reindex(panel.index.get_level_values(1)).to_numpy()
    panel["mkt_cap"] = split_share_classes(panel["mkt_cap"], panel["cik"], panel["in_universe"])

    # ---- style characteristics and returns
    panel = panel.join(style_characteristics(panel, universe_col="in_universe"))
    total = panel["close"].unstack()
    panel["ret"] = (total / total.shift(1) - 1.0).stack(future_stack=True).reindex(panel.index)
    info["membership"] = intervals
    info["built"] = pd.Timestamp.now()
    say(f"   panel: {len(panel):,} rows, {len(names)} tickers ({time.time() - started:.0f}s)")
    store.parent.mkdir(parents=True, exist_ok=True)
    with open(store, "wb") as handle:
        pickle.dump((panel, info), handle)
    return panel, info


def simulated_panel(n_dates: int = 700, n_assets: int = 80, seed: int = 1,
                    window: int = 252, n_fine: int = 0, n_macro: int = 0,
                    truth: Optional[Dict[str, Any]] = None) -> Tuple[pd.DataFrame, List[str], dict]:
    """A simulated market for `--offline`: volatility doubles for a quarter of the test period. With `n_fine`
    the six industries split into that many finer ones of unequal size (column `subindustry`), each with a
    factor of its own. With `n_macro` that many macroeconomic series move the stocks, each by a sensitivity the
    panel has no column for (section 7); a dict given as `truth` receives what the simulator knows, the series
    among it (`"macro_shocks"`)."""
    test = n_dates - window
    panel, known = simulate_factor_panel(n_dates=n_dates, n_assets=n_assets, n_industries=6, n_styles=3, seed=seed,
                                         regime=(window + 2 * test // 5, test // 4, 2.0), t_dof=5, ic=IC,
                                         n_subindustries=n_fine, n_macro=n_macro, macro_vol=0.006, macro_market_corr=0.3)
    if truth is not None:
        truth.update(known)
    dates = panel.index.get_level_values(0).unique()
    shock = np.flatnonzero(known["vol_scale"].to_numpy() > 1.0)
    periods = {"calm": (dates[window], dates[shock[0] - 2]), "shock": (dates[shock[0] - 1], dates[shock[-1] - 1]),
               "after": (dates[shock[-1]], None)}
    return panel, [c for c in panel.columns if c.startswith("style")], periods


# ====================================================================================================================
# 2. The scorecard
# ====================================================================================================================
def wide_inputs(panel: pd.DataFrame, window: int) -> Dict[str, pd.DataFrame]:
    """Dates x tickers frames the tests need. `eligible`: index members with a capitalization, an industry and a
    full window of returns, so that the rolling covariances and the factor model are scored on the same stocks."""
    returns, caps = panel["ret"].unstack(), panel["mkt_cap"].unstack()
    usable = caps.notna() & panel["industry"].unstack().reindex_like(returns).notna()
    if "in_universe" in panel.columns:
        usable &= panel["in_universe"].astype(bool).unstack().reindex_like(returns).fillna(False).astype(bool)
    full = returns.notna().rolling(window).sum() >= window
    return {"returns": returns, "caps": caps, "usable": usable, "eligible": usable & full}


def factor_settings(panel: pd.DataFrame, styles: Sequence[str]) -> Dict[str, Any]:
    """Arguments of the factor model: the industries of `risk_industries` when the panel has them, else `industry`."""
    return dict(style_factors=list(styles), industry_col=RISK_INDUSTRY if RISK_INDUSTRY in panel.columns else "industry",
                weight_col="mkt_cap", return_col="ret",
                universe_col="in_universe" if "in_universe" in panel.columns else None)


def risk_industries(panel: pd.DataFrame, fine: Optional[pd.Series] = None, min_names: int = FOLD_BELOW) -> pd.Series:
    """
    Industries for the risk model: the labels `fine` (default: the panel's `industry`), with those that have
    fewer than `min_names` stocks folded, point in time (`fold_thin_groups`). Thin industries of one sector
    (the panel's `industry`) are pooled inside that sector. `min_names=0` leaves the labels as they are.
    """
    labels = panel["industry"] if fine is None else fine.reindex(panel.index)
    labels = labels.where(panel["industry"].notna())            # the tests need both; keep the two aligned
    if not min_names:
        return labels.rename(RISK_INDUSTRY)
    work = panel[["industry"]].assign(**{RISK_INDUSTRY: labels})
    if "in_universe" in panel.columns:
        work["in_universe"] = panel["in_universe"]
    return fold_thin_groups(work, RISK_INDUSTRY, parent_col=None if fine is None else "industry", min_names=int(min_names),
                            universe_col="in_universe" if "in_universe" in work.columns else None)


def style_columns(panel: pd.DataFrame, which: str = "core") -> Tuple[List[str], List[str]]:
    """Style columns of the panel for `--styles core` or `wide`, and the ones of that set the panel lacks."""
    wanted = CORE_STYLES if which == "core" else STYLE_CHARACTERISTICS
    return [c for c in wanted if c in panel.columns], [c for c in wanted if c not in panel.columns]


def fine_industries(sic: pd.Series, scheme: str) -> pd.Series:
    """Fama-French industries of a finer scheme (`ff49`, ...) from SIC codes; downloads the definitions once."""
    from factorlab.data.sources import KenFrenchLibrary, sic_to_industry

    return sic_to_industry(sic, definitions=KenFrenchLibrary().industry_definitions(int(scheme[2:])))


def quarters(first: Any, last: Any) -> Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]:
    return {f"Q:{q}": (q.start_time, q.end_time.normalize()) for q in pd.period_range(first, last, freq="Q")}


def bias_window(n_forecasts: int, horizon: int = 1) -> int:
    """Forecasts per rolling bias statistic: a year of them (the 12 months of the USE4 notes when the horizon is
    a month), fewer when the test is shorter than three years."""
    year = max(12, int(round(ANN / horizon)))
    return year if n_forecasts >= 3 * year else max(12, n_forecasts // 3)


_SHARED: Dict[str, Any] = {}          # inputs of the worker processes (inherited on fork, never pickled)


def _score(name: str) -> Tuple[str, pd.DataFrame, Dict[str, Any]]:
    s = _SHARED
    kind, spec = s["specs"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "factor":
            model = FactorRiskModel(**s["settings"], **spec).fit(s["panel"])
        else:
            model = RollingCovariance(s["wide"]["returns"], spec, window=s["window"])
        table = evaluate_risk_model(model, s["wide"]["returns"], start=s["first"], end=s["last"], step=s["horizon"],
                                    horizon=s["horizon"], universe=s["wide"]["eligible"], caps=s["wide"]["caps"],
                                    n_random=s["n_random"], periods=s["periods"], rolling=s["bias_window"],
                                    n_optimized=s["n_optimized"])
    extra = dict(table.attrs["periods"])
    table.attrs = {}
    return name, table, extra


def _run(function: Any, names: Sequence[str], processes: int) -> list:
    if processes > 1 and len(names) > 1 and "fork" in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context("fork").Pool(min(processes, len(names))) as pool:
            return pool.map(function, names)
    return [function(name) for name in names]


def scorecard(panel: pd.DataFrame, styles: Sequence[str], periods: Mapping[str, Any], window: int = WINDOW,
              first: Any = None, last: Any = None, half_lives: Sequence[float] = HALF_LIVES,
              rolling: Mapping[str, str] = ROLLING, horizon: int = 1, n_random: int = 100,
              processes: int = 1, n_optimized: int = N_OPTIMIZED, own_market: bool = True) -> pd.DataFrame:
    """
    Score the factor model (one per `regime_half_life`, each with the GARCH forecast of the market factor made
    for the `horizon`; with `own_market` also the default model without that forecast, `OWN_MARKET`) and the
    rolling covariances, by period.

    Returns a frame indexed by `(model, period, test)`; the period `"all"` is the whole test. Quarters are
    scored too (periods `"Q:2020Q1"`, ...). `.attrs["precision"]` has the Mahalanobis statistics and
    `.attrs["n_dates"]` the forecast dates per period. The columns `mrad`, `rolling_bias_min` and
    `rolling_bias_max` summarize the bias statistics of rolling windows of `.attrs["bias_window"]` forecasts
    (`bias_window`), and the test `optimized` holds `n_optimized` portfolios optimized on random alphas.
    """
    wide = wide_inputs(panel, window)
    dates = wide["returns"].index
    first = pd.Timestamp(first) if first is not None else dates[window]
    last = pd.Timestamp(last) if last is not None else dates[-1 - horizon]
    width = bias_window(len(range(int(dates.searchsorted(first)), int(dates.searchsorted(last)) + 1, horizon)), horizon)
    specs: Dict[str, Tuple[str, Any]] = {
        f"factor model, regime {h:g}d": ("factor", {"regime_half_life": float(h), "horizon": horizon}) for h in half_lives
    }
    if own_market:
        specs[OWN_MARKET] = ("factor", {"market_vol": None})
    specs.update({name: ("rolling", estimator) for name, estimator in rolling.items()})
    _SHARED.update(panel=panel, wide=wide, specs=specs, settings=factor_settings(panel, styles), window=window,
                   first=first, last=last, horizon=horizon, n_random=n_random, bias_window=width,
                   n_optimized=n_optimized, periods={**dict(periods), **quarters(first, last)})
    try:
        done = _run(_score, list(specs), processes)
    finally:
        _SHARED.clear()
    card = pd.concat({name: table for name, table, _ in done}, names=["model"])
    card.attrs["precision"] = pd.DataFrame({(name, period): {"Mahalanobis mean": values["mahalanobis_mean"]}
                                            for name, _, extra in done for period, values in extra.items()}).T
    card.attrs["n_dates"] = {period: values["n_dates"] for period, values in done[0][2].items()}
    card.attrs["bias_window"] = width
    return card


def by_period(card: pd.DataFrame, test: str, column: str, periods: Sequence[str]) -> pd.DataFrame:
    """Models x periods table of one column of the scorecard for one test portfolio."""
    table = card[column].xs(test, level="test").unstack("period")
    return table.reindex(index=card.index.get_level_values("model").unique(), columns=["all", *periods])


def quarters_in_band(card: pd.DataFrame, test: str, low: float = 0.8, high: float = 1.2) -> pd.Series:
    """Share of calendar quarters whose bias statistic lies between `low` and `high`, per model."""
    bias = card["bias"].xs(test, level="test").unstack("period")
    bias = bias[[c for c in bias.columns if str(c).startswith("Q:")]]
    share = ((bias > low) & (bias < high)).sum(axis=1) / bias.notna().sum(axis=1)
    return share.reindex(card.index.get_level_values("model").unique())


# ====================================================================================================================
# 3. The backtest
# ====================================================================================================================
def _zscore(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    x = frame.where(mask)
    x = x.clip(lower=x.quantile(0.02, axis=1), upper=x.quantile(0.98, axis=1), axis=0)
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)


def composite_signal(panel: pd.DataFrame, usable: pd.DataFrame) -> pd.Series:
    """Equal-weighted z-scores of 12-1 momentum, earnings yield and low residual volatility among usable members."""
    parts = [_zscore(panel["momentum"].unstack(), usable), _zscore(panel["earnings_yield"].unstack(), usable),
             -_zscore(panel["residual_volatility"].unstack(), usable)]
    total = _zscore(sum(part.fillna(0.0) for part in parts), usable).where(usable)
    return total.stack(future_stack=True).reindex(panel.index)


def backtest(panel: pd.DataFrame, styles: Sequence[str], half_life: float, first_trade: Any,
             rebal_freq: str = "w", window: int = WINDOW) -> Dict[str, Any]:
    """
    Trade `signal` against the capitalization-weighted benchmark of usable members with a tracking-error limit.

    Returns `daily` (per day: active return, the model's tracking-error forecast for the weights held,
    benchmark and portfolio return, turnover, holdings) and the counts of rebalances, relaxed limits and
    failures. A stock that stops trading while held is written off at its last price (`delisting_return=0`):
    almost every departure here is a takeover, where the last price is close to what the holder received.
    """
    wide = wide_inputs(panel, window)
    returns, usable = wide["returns"], wide["usable"]
    data = panel[["close", "ret", "industry", "mkt_cap"]].copy()
    data["signal"] = panel["signal"] if "signal" in panel.columns else composite_signal(panel, usable)
    data["tradable"] = usable.stack(future_stack=True).reindex(data.index).fillna(False).astype(bool)
    benchmark = wide["caps"].where(usable)
    benchmark = benchmark.div(benchmark.sum(axis=1), axis=0).fillna(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = FactorRiskModel(**factor_settings(panel, styles), regime_half_life=half_life).fit(panel)
    dates = returns.index
    optimizer = ConstrainedMeanVarianceOptimizer(
        risk_model=model, benchmark=benchmark, tracking_error=TE_LIMIT, groups=panel["industry"],
        group_bounds={"*": (-GROUP_LIMIT, GROUP_LIMIT)}, max_active_weight=ACTIVE_LIMIT, max_turnover=TURNOVER_CAP,
        ic=IC, fully_invested=True, risk_aversion=1.0, window_size=int(dates.searchsorted(pd.Timestamp(first_trade))),
    )
    strategy = Strategy("active", PrecomputedPipeline(data), optimizer, rebal_freq=rebal_freq)
    engine = BacktestEngine(strategy, data, verbose=False, ann_factor=ANN, max_stale_bars=3, delisting_return=0.0)
    started = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = engine.run_backtest()

    held = result["target_weights"]                     # the weights that earn the return of each row's date
    rows = []
    for day in held.index[1:]:                          # the first day only builds the portfolio
        before = dates[dates.get_loc(day) - 1]
        r, b = returns.loc[day], benchmark.loc[before]
        traded = r.notna()
        active = held.loc[day] - b
        active = active[active != 0.0]
        B, F, d = model.factor_structure(before, list(active.index), on_missing="drop")
        a = active.reindex(B.index).to_numpy()
        tilt = B.to_numpy().T @ a
        variance = float(tilt @ F.to_numpy() @ tilt + np.sum(a * a * d.to_numpy()))
        rows.append({"date": day, "forecast_date": before, "predicted_te": np.sqrt(variance * ANN),
                     "holdings": int((held.loc[day] > 1e-6).sum()),
                     "benchmark_return": float((b[traded] * r[traded]).sum() / b[traded].sum())})
    daily = pd.DataFrame(rows).set_index("date")
    daily["portfolio_return"] = result["returns"].reindex(daily.index)
    daily["active_return"] = daily["portfolio_return"] - daily["benchmark_return"]
    daily["turnover"] = result["turnover"].reindex(daily.index) / 2.0
    return {"daily": daily, "rebalances": engine.n_rebalances_, "relaxed": len(result["optimizer_warnings"]),
            "failed": len(result["rebalance_failures"]), "written_off": len(result["delistings"]),
            "delistings": result["delistings"], "seconds": time.time() - started}


def tracking_error_table(daily: pd.DataFrame, periods: Mapping[str, Any]) -> pd.DataFrame:
    """Realised against predicted tracking error by period (`periods` are forecast dates, as in the scorecard)."""
    made = daily["forecast_date"]                       # a forecast made on day t is scored on the return of the next bar
    rows = {}
    for name, (first, last) in {"all": (None, None), **dict(periods)}.items():
        inside = pd.Series(True, index=daily.index)
        if first is not None:
            inside &= made >= pd.Timestamp(first)
        if last is not None:
            inside &= made <= pd.Timestamp(last)
        part = daily[inside]
        if len(part) < 2:
            continue
        z = part["active_return"] / (part["predicted_te"] / np.sqrt(ANN))
        rows[name] = {"days": len(part), "predicted TE": float(np.sqrt((part["predicted_te"] ** 2).mean())),
                      "realised TE": float(part["active_return"].std() * np.sqrt(ANN)), "bias": float(z.std()),
                      "turnover per year": float(part["turnover"].mean() * ANN), "holdings": float(part["holdings"].mean())}
    return pd.DataFrame(rows).T


_BACKTEST: Dict[str, Any] = {}


def _backtest(name: str) -> Tuple[str, Dict[str, Any]]:
    b = _BACKTEST
    return name, backtest(b["panel"], b["styles"], b["half_lives"][name], b["first_trade"], b["rebal_freq"], b["window"])


# ====================================================================================================================
# 4. The tests of the USE4 notes
# ====================================================================================================================
def use4_tests(panel: pd.DataFrame, styles: Sequence[str], window: int = WINDOW, first: Any = None, last: Any = None,
               horizon: int = 1, beta_horizon: int = BETA_HORIZON) -> Dict[str, Any]:
    """
    The tests of the USE4 methodology notes that need the factor model itself, at its default settings:

    - `factors`: `evaluate_factor_forecasts`, every factor on its pure factor portfolio and the industry pairs
      (the market factor's GARCH forecast is made for the `horizon`), and `factors_own`, the same for the model
      whose market factor keeps the model's own variance (`market_vol=None`);
    - `specific`: `evaluate_specific_risk` by decile of predicted specific volatility, and `short_history` by
      the number of returns a stock has had (`SHORT_HISTORY`);
    - `betas`: `evaluate_predicted_beta` to the capitalization-weighted universe over `beta_horizon` bars, for
      both models, against the historical betas of the rolling window.

    The rolling bias statistics of the test portfolios come from the scorecard (`scorecard`), which scores
    every model with them.
    """
    wide = wide_inputs(panel, window)
    returns, dates = wide["returns"], wide["returns"].index
    first = pd.Timestamp(first) if first is not None else dates[window]
    last = pd.Timestamp(last) if last is not None else dates[-1 - horizon]
    forecasts = range(int(dates.searchsorted(first)), int(dates.searchsorted(last)) + 1, horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = FactorRiskModel(**factor_settings(panel, styles), horizon=horizon).fit(panel)
        own = FactorRiskModel(**factor_settings(panel, styles), market_vol=None).fit(panel)
        scoring = dict(start=first, end=last, step=horizon, horizon=horizon, rolling=bias_window(len(forecasts), horizon))
        factors = evaluate_factor_forecasts(model, returns, **scoring)
        factors_own = evaluate_factor_forecasts(own, returns, **scoring)
        scored = dict(start=dates[forecasts[0] + 1], end=dates[min(forecasts[-1] + horizon, len(dates) - 1)],
                      universe=wide["usable"])
        specific = evaluate_specific_risk(model, rolling=bias_window(len(forecasts) * horizon), **scored)
        history = model.specific_returns_.notna().cumsum()
        short = evaluate_specific_risk(model, by=history, bins=SHORT_HISTORY, **scored)
        rivals: Dict[str, Any] = {"factor model": model, OWN_MARKET: own}
        for span in sorted({min(window, ANN), window}):            # the betas of a plain covariance, one and two years
            rivals[f"historical, {span} days"] = RollingCovariance(returns, "covariance", window=span)
        try:
            betas = evaluate_predicted_beta(rivals, returns, caps=wide["caps"], universe=wide["eligible"], start=first,
                                            end=last, horizon=beta_horizon)
        except ValueError:                          # a test period shorter than one window
            betas = None
    return {"factors": factors, "factors_own": factors_own, "specific": specific, "short_history": short,
            "betas": betas, "beta_horizon": beta_horizon, "garch_parameters": model.market_vol_.parameters_}


# ====================================================================================================================
# 5. Parameter sets
# ====================================================================================================================
def calm_and_stress(periods: Mapping[str, Any], stress: Sequence[str], dates: pd.DatetimeIndex,
                    horizon: int = 1) -> Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]]:
    """
    Two groups of forecast dates for a test over `horizon` bars. `stress`: the forecasts made inside the periods
    named so. `calm`: the forecasts whose whole horizon lies outside them, so the `horizon - 1` dates before a
    stress period belong to neither: their returns run into it, and a forecast is not wrong for missing a crash
    that had not begun.
    """
    inside = np.zeros(len(dates), dtype=bool)
    spans: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    for name in stress:
        value = periods[name]
        for first, last in (value if isinstance(value, list) else [value]):
            a = 0 if first is None else int(dates.searchsorted(pd.Timestamp(first), side="left"))
            b = len(dates) if last is None else int(dates.searchsorted(pd.Timestamp(last), side="right"))
            if b > a:
                inside[a:b] = True
                spans.append((dates[a], dates[b - 1]))
    near = inside.copy()
    for k in range(1, horizon):                                 # forecast dates whose horizon reaches into a stress period
        near[:-k] |= inside[k:]
    calm: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    edges = np.flatnonzero(np.diff(np.concatenate([[True], near, [True]]).astype(int)))
    for a, b in zip(edges[::2], edges[1::2]):
        calm.append((dates[a], dates[b - 1]))
    return {"calm": calm, "stress": spans}


def serial_multiples(returns: pd.DataFrame, lags: int = SERIAL_LAGS, half_life: float = 84.0, pooled: bool = False) -> pd.DataFrame:
    """
    What `lags` Newey-West lags would add to a variance, measured over the whole sample:
    `1 + 2 * sum((1 - l / (lags + 1)) * rho_l)`, with `rho_l` the autocorrelation at lag `l`. 1 means no serial
    correlation; above 1 the returns trend, and the risk of holding for several days is higher than the risk of
    one day suggests; below 1 they revert. Each return is first divided by the volatility of the days before it
    (exponentially weighted, `half_life`), so that a crash does not decide the answer.

    One row per column of `returns`, or one row for all columns together with `pooled` (the specific returns of
    many stocks). `standard_error` is that of the multiple when the returns are independent: a multiple within
    two of them of 1 is no evidence of serial correlation.
    """
    scale = np.sqrt(returns.pow(2).ewm(halflife=half_life, min_periods=20).mean().shift(1))
    z = (returns / scale).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    z = z - np.nanmean(z, axis=0)
    weights = np.array([1.0 - l / (lags + 1.0) for l in range(1, lags + 1)])
    axis = None if pooled else 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)            # columns without returns
        variance = np.nanmean(z ** 2, axis=axis)
        rho = np.stack([np.nanmean(z[l:] * z[:-l], axis=axis) / variance for l in range(1, lags + 1)])
    n_obs = np.isfinite(z).sum(axis=axis)
    return pd.DataFrame({"multiple": 1.0 + 2.0 * (weights @ rho), "rho_1": rho[0], "n_obs": n_obs,
                         "standard_error": 2.0 * np.sqrt((weights ** 2).sum() / np.maximum(n_obs, 1))},
                        index=["all"] if pooled else returns.columns)


def _score_set(name: str) -> Tuple[str, Dict[int, Tuple[pd.DataFrame, Dict[str, Any]]], Optional[pd.DataFrame]]:
    s = _SHARED
    spec = dict(s["sets"][name])
    scored: Dict[int, Tuple[pd.DataFrame, Dict[str, Any]]] = {}
    model, serial = None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for horizon in s["horizons"]:
            if spec.get("market_vol", "auto") is not None:
                spec["horizon"] = horizon                       # a GARCH forecast is made for the horizon it is scored on
                model = None
            if model is None:
                model = FactorRiskModel(**{**s["settings"], **spec}).fit(s["panel"])
            table = evaluate_risk_model(model, s["wide"]["returns"], start=s["first"], end=s["last"][horizon], step=1,
                                        horizon=horizon, universe=s["wide"]["eligible"], caps=s["wide"]["caps"],
                                        n_random=s["n_random"], n_optimized=s["n_optimized"], eigenfactors=False,
                                        periods=s["periods"][horizon], by_date=True)
            attrs = dict(table.attrs)
            table.attrs = {}
            scored[horizon] = (table, attrs)
        if name == DEFAULTS:
            # is there serial correlation for the lags to pick up? Measured on the returns that are scored
            factors = serial_multiples(model.factor_returns_.loc[s["first"]:])
            factors["group"] = [group for factor in factors.index for group, members in model.factor_groups_.items()
                                if factor in members]
            specific = serial_multiples(model.specific_returns_.loc[s["first"]:], pooled=True).rename(index={"all": "specific returns"})
            serial = pd.concat([factors, specific.assign(group="specific")])
    return name, scored, serial


def parameter_sets(panel: pd.DataFrame, styles: Sequence[str], periods: Mapping[str, Any], stress: Sequence[str] = STRESS,
                   sets: Mapping[str, Mapping[str, Any]] = PARAMETER_SETS, horizons: Sequence[int] = PARAMETER_HORIZONS,
                   window: int = WINDOW, first: Any = None, n_random: int = 100, n_optimized: int = N_OPTIMIZED,
                   processes: int = 1) -> pd.DataFrame:
    """
    Test changes of the model's parameters against the library's defaults, date by date.

    Each entry of `sets` is a set of arguments of `FactorRiskModel` that replace the defaults. Every model is
    scored on the same dates and the same portfolios at each of `horizons`, from every date (a horizon of 21 bars
    gives 21 times the forecasts of a test that starts once a month, and they overlap), and compared with the
    defaults by `compare_risk_models(baseline=...)`: `qlike_diff` is the model's QLIKE less the defaults' and
    `qlike_t` the t-statistic of that difference, which allows for the overlap. A model with the GARCH forecast of
    the market factor (every one that does not set `market_vol=None`) is fitted once per horizon, with the
    forecast made for it.

    Returns a frame indexed by `(horizon, model, period, test)`. The periods are `"all"`, `"calm"` and `"stress"`
    (`calm_and_stress`; `stress` names the periods of `periods` that count as stress). `.attrs["precision"]`,
    indexed by `(horizon, model, period)`, compares the realised variance of each model's own minimum-variance
    portfolio with the defaults' (`min_variance_var_ratio`, `min_variance_var_t`), `.attrs["n_dates"]` has the
    forecast dates per horizon and period, and `.attrs["serial"]` the serial correlation of the default model's
    factor and specific returns (`serial_multiples`), which is what Newey-West lags are there to pick up.
    """
    if DEFAULTS in sets:
        raise ValueError(f"{DEFAULTS!r} is the name of the baseline: call the set something else.")
    wide = wide_inputs(panel, window)
    dates = wide["returns"].index
    first = pd.Timestamp(first) if first is not None else dates[window]
    groups = {int(h): calm_and_stress(periods, [name for name in stress if name in periods], dates, int(h)) for h in horizons}
    _SHARED.update(panel=panel, wide=wide, sets={DEFAULTS: {}, **{name: dict(spec) for name, spec in sets.items()}},
                   settings=factor_settings(panel, styles), horizons=[int(h) for h in horizons], first=first,
                   last={int(h): dates[-1 - int(h)] for h in horizons}, n_random=n_random, n_optimized=n_optimized,
                   periods=groups)
    try:
        finished = _run(_score_set, list(_SHARED["sets"]), processes)
    finally:
        _SHARED.clear()
    done = {name: scored for name, scored, _ in finished}
    serial = next(table for name, _, table in finished if name == DEFAULTS)
    tables, precision, n_dates = {}, {}, {}
    for horizon, group in groups.items():
        cards = {}
        for name, scored in done.items():
            table, attrs = scored[horizon]
            table.attrs = attrs
            cards[name] = table
        compared = compare_risk_models(cards, baseline=DEFAULTS, periods=group)
        precision[horizon] = compared.attrs["precision"]
        compared.attrs = {}                                     # tables that carry a table cannot be concatenated
        tables[horizon] = compared
        n_dates[horizon] = {period: int(values["n_dates"]) for period, values in cards[DEFAULTS].attrs["periods"].items()}
    out = pd.concat(tables, names=["horizon"])
    out.attrs = {"precision": pd.concat(precision, names=["horizon"]), "n_dates": n_dates, "baseline": DEFAULTS,
                 "serial": serial}
    return out


# ====================================================================================================================
# 6. Short histories
# ====================================================================================================================
def late_listings(panel: pd.DataFrame, groups: int = LATE_GROUPS, edge: int = ANN, seed: int = 11) -> pd.DataFrame:
    """
    A late listing for every stock with at least three times `edge` rows, drawn at random: the group it is listed
    late in (`group`, 0 to `groups - 1`) and the number of its first rows that are cut then (`cut`: at least
    `edge`, and at least `edge` rows are left).
    """
    rows = panel.groupby(level=1).size()
    rows = rows[rows >= 3 * edge].sort_index()
    rng = np.random.default_rng(seed)
    group = np.empty(len(rows), dtype=int)
    group[rng.permutation(len(rows))] = np.arange(len(rows)) % groups
    cut = rng.integers(edge, rows.to_numpy() - edge + 1)
    return pd.DataFrame({"group": group, "cut": cut}, index=rows.index)


def listed_late(panel: pd.DataFrame, cut: pd.Series, styles: Sequence[str], hide: int = 60) -> pd.DataFrame:
    """
    The panel as it would be had the stocks in `cut` listed late: the first `cut[stock]` rows of each are taken
    out and its characteristics are computed again from the rows that are left (`style_characteristics`), so a
    beta, a momentum or a liquidity has no value until the shorter history gives one. Style columns that are not
    characteristics of the library (those of the simulated market) cannot be computed again: they are hidden for
    the first `hide` rows after the listing.
    """
    position = panel.groupby(level=1).cumcount().to_numpy()
    first = cut.reindex(panel.index.get_level_values(1)).to_numpy(dtype=float)       # NaN: not listed late
    keep = ~(position < first)
    short = panel[keep].copy()
    position, first = position[keep], first[keep]
    late = np.isfinite(first)
    known = [name for name in styles if name in STYLE_CHARACTERISTICS]
    if known:
        fresh = style_characteristics(short, styles=known, universe_col="in_universe" if "in_universe" in short.columns else None)
        for name in known:
            short[name] = np.where(late, fresh[name].to_numpy(dtype=float), short[name].to_numpy(dtype=float))
    other = [name for name in styles if name not in STYLE_CHARACTERISTICS]
    if other and hide > 0:
        short.loc[late & (position - first < hide), other] = np.nan
    return short


def paired_difference(difference: np.ndarray, count: np.ndarray, lags: int = 10) -> Tuple[float, float]:
    """
    Mean difference in loss per stock-day and its t-statistic. `difference` and `count` hold, date by date, the
    sum of the differences over the stocks scored that day and their number. The standard error is that of the
    ratio of the two sums, with a Newey-West variance over `lags` dates: stocks hit by the same day, and forecasts
    that differ for weeks on end, are not independent evidence.
    """
    total = float(count.sum())
    if total <= 0.0:
        return np.nan, np.nan
    mean = float(difference.sum()) / total
    u = difference - mean * count
    variance = float(u @ u)
    for k in range(1, min(lags, len(u) - 1) + 1):
        variance += 2.0 * (1.0 - k / (lags + 1.0)) * float(u[k:] @ u[:-k])
    return mean, (mean * total / float(np.sqrt(variance)) if variance > 0.0 else np.nan)


def _losses(next_return: np.ndarray, variance: np.ndarray, where: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """QLIKE and squared standardized return of the stock-days `where` the next return and the forecast exist."""
    ok = where & np.isfinite(next_return) & np.isfinite(variance) & (variance > 0.0)
    safe = np.where(ok, variance, 1.0)
    z2 = np.where(ok, next_return, 0.0) ** 2 / safe
    return z2 + np.where(ok, np.log(safe), 0.0), z2, ok


def _next(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    out[:-1] = values[1:]
    return out


def _young_forecasts(model: FactorRiskModel, columns: Sequence[Any], dates: pd.DatetimeIndex, start: int,
                     limit: int) -> Dict[str, np.ndarray]:
    """What a model says about the stocks `columns` from the date at position `start`, while they have had fewer
    than `limit` specific returns: `specific` and `total` variances (dates x stocks), the specific return of the
    next bar, the number of returns so far and the exposures to the style factors (dates x stocks x styles)."""
    residual = model.specific_returns_.reindex(index=dates, columns=columns)
    specific = model.specific_variances().reindex(index=dates, columns=columns).to_numpy(dtype=float)
    age = residual.notna().cumsum().to_numpy()
    styles = list(model.factor_groups_["style"])
    total = np.full(specific.shape, np.nan)
    exposures = np.full(specific.shape + (len(styles),), np.nan, dtype=np.float32)
    names = pd.Index(columns)
    for t in range(start, len(dates)):
        now = np.flatnonzero(np.isfinite(specific[t]) & (age[t] < limit))
        if len(now) == 0:
            continue
        B = model.exposures(dates[t], list(names[now]), on_missing="drop")
        at = names.get_indexer(B.index)
        exposures[t, at] = B[styles].to_numpy(dtype=float)
        try:
            F = model.factor_covariance(dates[t]).to_numpy(dtype=float)
        except ValueError:                          # before the model's first factor covariance
            continue
        b = B.to_numpy(dtype=float)
        total[t, at] = np.einsum("ik,kl,il->i", b, F, b) + specific[t, at]
    return {"specific": specific, "total": total, "next_specific": _next(residual.to_numpy(dtype=float)), "age": age,
            "exposures": exposures}


def _wide(values: pd.Series, dates: pd.DatetimeIndex, columns: Sequence[Any]) -> pd.DataFrame:
    if len(values) == 0 or len(columns) == 0:
        return pd.DataFrame(np.nan, index=dates, columns=list(columns))
    return values.unstack().reindex(index=dates, columns=list(columns))


def _late_group(job: int) -> Tuple[int, Dict[str, Any]]:
    """Fit the sets on the panel with one group of stocks listed late (job `-1`: on the complete panel; else group
    `job % groups` of the draw `job // groups`) and score what they forecast for the stocks with a short history.
    Sums by date, for `short_histories` to pool."""
    s = _SHARED
    whole, dates, bins, sets, styles = s["whole"], s["dates"], s["bins"], s["sets"], s["styles"]
    baseline, limit, start = next(iter(sets)), int(bins[-1]), int(dates.searchsorted(s["first"]))
    labels = [f"{low}-{high - 1}" for low, high in zip(bins[:-1], bins[1:])]
    complete = job < 0
    listings = None if complete else s["listings"][job // s["groups"]]
    columns = [] if complete else list(listings.index[listings["group"] == job % s["groups"]])
    scored = np.zeros(len(dates), dtype=bool)
    scored[start:] = True
    out: Dict[str, Any] = {"sums": {}, "explained": {}, "distance": {}, "mature": {}, "own_target": [], "stocks": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if complete:
            # no stock is listed late: the young ones are those that entered the panel after the first forecast
            panel = s["panel"]
            seen = whole.specific_returns_.reindex(index=dates).notna().to_numpy(dtype=bool)
            columns = list(whole.assets_[seen.any(axis=0) & ~seen[: start + 1].any(axis=0)])
        else:
            panel = listed_late(s["panel"], listings.loc[columns, "cut"], styles, s["hide"])
        mine = panel[panel.index.get_level_values(1).isin(columns)]
        here = _wide(pd.Series(1.0, index=mine.index), dates, columns).notna().to_numpy(dtype=bool)
        member = here
        if "in_universe" in mine.columns:
            member = _wide(mine["in_universe"].astype(float), dates, columns).fillna(0.0).to_numpy(dtype=float) > 0.0
        next_return = _next(_wide(mine["ret"], dates, columns).to_numpy(dtype=float))
        where = member & scored[:, None]
        everyone = None
        if complete and "in_universe" in panel.columns:
            everyone = (panel["in_universe"].astype(float).unstack().reindex(index=dates, columns=whole.assets_)
                        .fillna(0.0).to_numpy() > 0.0)
        done: Dict[str, Dict[str, np.ndarray]] = {}
        for name, spec in sets.items():
            fitted = whole if complete and not spec else FactorRiskModel(**{**s["settings"], **spec}).fit(panel)
            done[name] = _young_forecasts(fitted, columns, dates, start, limit)
            if complete:
                # every stock with a full history: for those nothing should change
                residual = fitted.specific_returns_.reindex(index=dates, columns=whole.assets_)
                variance = fitted.specific_variances().reindex(index=dates, columns=whole.assets_).to_numpy(dtype=float)
                old = (residual.notna().cumsum().to_numpy() >= limit) & scored[:, None]
                if everyone is not None:
                    old &= everyone
                q, z2, ok = _losses(_next(residual.to_numpy(dtype=float)), variance, old)
                out["mature"][name] = {"q": q.sum(axis=1), "z2": z2.sum(axis=1), "n": ok.sum(axis=1)}
            del fitted
        age = done[baseline]["age"]
        for risk in ("specific", "total"):
            target = {name: (f["next_specific"] if risk == "specific" else next_return) for name, f in done.items()}
            q0, _, ok0 = _losses(target[baseline], done[baseline][risk], where)
            if risk == "specific":
                out["stocks"] = int((ok0 & (age < limit)).any(axis=0).sum())
            for name, f in done.items():
                q, z2, ok = _losses(target[name], f[risk], where)
                # a difference in loss needs one target: a model with other exposures has specific returns of its own
                same = risk == "total" or np.array_equal(target[name], target[baseline], equal_nan=True)
                if not same:
                    out["own_target"].append(name)
                for label, low, high in zip(labels, bins[:-1], bins[1:]):
                    m = ok & ok0 & (age >= low) & (age < high)
                    out["sums"][(risk, name, label)] = {
                        "d": np.where(m, q - q0, 0.0).sum(axis=1) if same else None, "n": m.sum(axis=1),
                        "z2": float(np.where(m, z2, 0.0).sum()), "q": float(np.where(m, q, 0.0).sum())}
        if not complete:
            # the same stock-days with the whole history: specific returns and exposures on the complete panel
            truth = _young_forecasts(whole, columns, dates, start, np.iinfo(np.int32).max)
            missing = np.stack([_wide(mine[c], dates, columns).isna().to_numpy(dtype=bool) for c in styles], axis=2)
            missing &= (here & where)[:, :, None]
            for name, f in done.items():
                both = where & np.isfinite(f["next_specific"]) & np.isfinite(truth["next_specific"])
                for label, low, high in zip(labels, bins[:-1], bins[1:]):
                    m = both & (age >= low) & (age < high)
                    out["explained"][(name, label)] = (float((np.where(m, f["next_specific"], 0.0) ** 2).sum()),
                                                       float((np.where(m, truth["next_specific"], 0.0) ** 2).sum()))
                gap = f["exposures"].astype(float) - truth["exposures"].astype(float)
                m = missing & np.isfinite(gap)
                out["distance"][name] = ((np.where(m, gap, 0.0) ** 2).sum(axis=(0, 1)),
                                         (np.where(m, truth["exposures"].astype(float), 0.0) ** 2).sum(axis=(0, 1)),
                                         m.sum(axis=(0, 1)))
    return job, out


def short_histories(panel: pd.DataFrame, styles: Sequence[str], first: Any = None,
                    sets: Mapping[str, Mapping[str, Any]] = SHORT_HISTORY_SETS, bins: Sequence[int] = HISTORY_BINS,
                    groups: int = LATE_GROUPS, repeats: int = LATE_REPEATS, edge: int = ANN, hide: int = 60, seed: int = 11,
                    lags: int = 10, processes: int = 1) -> pd.DataFrame:
    """
    What the model forecasts for a stock it has hardly seen, tested on stocks whose history is known.

    An index has few new listings, so every stock with three times `edge` rows is listed late (`late_listings`,
    `listed_late`): in each of `groups` runs a group of stocks loses the start of its history up to a random date,
    and each entry of `sets` (arguments of `FactorRiskModel` that replace the defaults; the first one is the
    baseline) is fitted on the shortened panel. That is done `repeats` times, with other groups and dates each
    time, because the first returns of some hundred listings are few stock-days and depend on the dates drawn.
    The forecasts from `first` on for the stock-days of the estimation universe are scored by the number of
    specific returns the stock has had, in the groups `bins`, against the next bar: the stock's specific variance
    against its specific return (`specific`), and the factor risk of its exposures plus its specific variance
    against its return (`total`). One more run, on the complete panel, scores the stocks that entered the panel
    after `first` on their own (`new listings`).

    Returns a frame indexed by `(sample, risk, model, returns)` with `n_obs` (stock-days), `bias`, `qlike` and,
    against the baseline on the same stock-days, `qlike_diff` and `qlike_t` (`paired_difference` with `lags`).
    A set that changes the exposures has specific returns of its own, and no difference in loss for the specific
    risk: only the total risk is one target for all. `n_obs` counts a stock-day once for every draw it is scored
    in. `.attrs`: `explained`, by model and number of returns, the
    squared specific returns of the stocks listed late over those of the same stock-days with the whole history
    (above 1: risk of the factors is left in them); `distance`, by model and style, the mean squared distance of
    the exposure the model uses for a missing characteristic to the exposure the stock has with its whole
    history, as a share of that of zero; `mature`, the specific risk of the stocks with a full history, which
    should not change; `n_stocks`: the stocks that can be listed late (`eligible`), the late listings with a
    scored stock-day over all draws (`listed late`) and the stocks new on their own (`new listings`);
    `own_target`, the sets with specific returns of their own.
    """
    bins = [int(b) for b in bins]
    groups, repeats = int(groups), int(repeats)
    if groups < 1 or repeats < 1 or len(bins) < 2:
        raise ValueError("short_histories needs at least one group of late listings, one draw of them and two bin edges.")
    dates = panel.index.get_level_values(0).unique().sort_values()
    first = pd.Timestamp(first) if first is not None else dates[edge]
    listings = [late_listings(panel, groups, edge, seed + draw) for draw in range(repeats)]
    settings = factor_settings(panel, styles)
    baseline = next(iter(sets))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole = FactorRiskModel(**settings).fit(panel)          # the complete panel: every stock with its whole history
    _SHARED.update(panel=panel, styles=list(styles), settings=settings, sets={name: dict(spec) for name, spec in sets.items()},
                   listings=listings, groups=groups, whole=whole, dates=dates, first=first, bins=bins, hide=hide)
    try:
        finished = dict(_run(_late_group, [-1, *range(groups * repeats)], processes))
    finally:
        _SHARED.clear()
    labels = [f"{low}-{high - 1}" for low, high in zip(bins[:-1], bins[1:])]
    late = [finished[job] for job in range(groups * repeats)]
    rows: Dict[tuple, Dict[str, float]] = {}
    for sample, runs in (("listed late", late), ("new listings", [finished[-1]])):
        for risk in ("specific", "total"):
            for name in sets:
                for label in labels:
                    parts = [run["sums"][(risk, name, label)] for run in runs]
                    n = sum(part["n"] for part in parts)
                    total = float(n.sum())
                    if total == 0.0:
                        continue
                    row = {"n_obs": total, "bias": float(np.sqrt(sum(part["z2"] for part in parts) / total)),
                           "qlike": sum(part["q"] for part in parts) / total, "qlike_diff": np.nan, "qlike_t": np.nan}
                    if name != baseline and all(part["d"] is not None for part in parts):
                        row["qlike_diff"], row["qlike_t"] = paired_difference(sum(part["d"] for part in parts), n, lags)
                    rows[(sample, risk, name, label)] = row
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["n_obs", "bias", "qlike", "qlike_diff", "qlike_t"])
    out.index = pd.MultiIndex.from_tuples(list(rows), names=["sample", "risk", "model", "returns"])

    explained = pd.DataFrame(np.nan, index=list(sets), columns=labels)
    distance = pd.DataFrame(np.nan, index=list(sets), columns=list(styles))
    for name in sets:
        for label in labels:
            short, full = (sum(run["explained"][(name, label)][k] for run in late) for k in (0, 1))
            if full > 0.0:
                explained.loc[name, label] = short / full
        gap, size, count = (sum(run["distance"][name][k] for run in late) for k in (0, 1, 2))
        distance.loc[name] = np.where((count > 0) & (size > 0.0), gap / np.where(size > 0.0, size, 1.0), np.nan)
    mature = pd.DataFrame(np.nan, index=list(sets), columns=["n_obs", "bias", "qlike_diff", "qlike_t"])
    reference = finished[-1]["mature"][baseline]
    for name in sets:
        mine = finished[-1]["mature"][name]
        n = float(mine["n"].sum())
        if n > 0.0:
            mature.loc[name, ["n_obs", "bias"]] = n, float(np.sqrt(mine["z2"].sum() / n))
        if name != baseline and np.array_equal(mine["n"], reference["n"]):
            mature.loc[name, ["qlike_diff", "qlike_t"]] = paired_difference(mine["q"] - reference["q"], mine["n"].astype(float), lags)
    out.attrs = {"baseline": baseline, "groups": groups, "repeats": repeats, "edge": int(edge), "bins": bins,
                 "n_stocks": {"eligible": int(len(listings[0])), "listed late": int(sum(run["stocks"] for run in late)),
                              "new listings": int(finished[-1]["stocks"])},
                 "explained": explained, "distance": distance.dropna(axis=1, how="all"), "mature": mature,
                 "own_target": [name for name in sets if name in late[0]["own_target"]]}
    return out


# ====================================================================================================================
# 7. New factors
# ====================================================================================================================
def us_macro_shocks(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily shocks of the ten-year Treasury yield, of the oil price and of the dollar on the dates of the panel
    (FRED; with `FRED_API_KEY` in the environment through its API, which some networks reach when they do not reach
    the CSV download)."""
    from factorlab.data.sources import FredClient

    levels = FredClient().macro_levels(start=dates[0] - pd.Timedelta(days=10), end=dates[-1])
    return macro_shocks(levels, dates)


def placebo_shocks(dates: pd.DatetimeIndex, n: int = N_PLACEBO, seed: int = 7) -> pd.DataFrame:
    """Series of random numbers on the dates of the panel: what a sensitivity finds when there is nothing to find."""
    values = np.random.default_rng(seed).normal(size=(len(dates), int(n)))
    return pd.DataFrame(values, index=dates, columns=[f"placebo{k + 1}" for k in range(int(n))])


def _score_new(name: str) -> Tuple[str, pd.DataFrame, Dict[str, Any], pd.DataFrame, Optional[Dict[str, Any]]]:
    s = _SHARED
    added = s["sets"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = FactorRiskModel(**{**s["settings"], "style_factors": s["base"] + added}).fit(s["panel"])
        table = evaluate_risk_model(model, s["wide"]["returns"], start=s["first"], universe=s["wide"]["eligible"],
                                    caps=s["wide"]["caps"], portfolios=s["tilts"], n_random=s["n_random"],
                                    n_optimized=s["n_optimized"], periods=s["periods"], by_date=True)
        diagnostics = model.exposure_diagnostics(step=21, start=s["first"])
    attrs = dict(table.attrs)
    table.attrs = {}
    # what the specific returns still share: the mosaic permutation test, on all the dates and by year
    mosaic: Optional[Dict[str, Any]] = None
    if s["shuffles"]:
        try:
            days = s["wide"]["returns"].index                       # the returns after the first forecast date
            residuals = mosaic_residuals(s["wide"]["returns"], model, universe=s["wide"]["eligible"],
                                         start=days[min(days.searchsorted(s["first"], side="right"), len(days) - 1)],
                                         batch=MOSAIC_BATCH, n_groups=s["groups"], seed=0)
            mosaic = {"all": mosaic_permutation_test(residuals, "top_eigenvalue", n_permutations=s["shuffles"]).iloc[0]}
            if len(residuals) >= 2 * ANN:
                mosaic["windows"] = mosaic_permutation_test(residuals, "top_eigenvalue", n_permutations=s["shuffles"],
                                                            window=ANN)
                mosaic["windows"].attrs = {}                            # tables in attrs do not survive pd.concat
        except ValueError as error:                                     # too few stocks in a group for this many factors
            mosaic = {"error": str(error)}
    # the factors: how often each is significant on a day, how much it moves in a year, how stable its exposures are
    styles = s["base"] + added
    t_stats = model.t_stats_.loc[s["first"]:, styles]
    factors = pd.DataFrame(index=pd.Index(styles, name="factor"))
    for period, (start, end) in {"all": (None, None), **s["periods"]}.items():
        part = t_stats.loc[start:end]
        factors[f"significant, {period}" if period != "all" else "significant"] = (part.abs() > 2.0).sum() / part.notna().sum()
    factors["volatility"] = model.factor_returns_.loc[s["first"]:, styles].std() * np.sqrt(ANN)
    factors = factors.join(diagnostics[["coverage", "stability", "vif"]])
    return name, table, attrs, factors, mosaic


def new_factors(panel: pd.DataFrame, styles: Sequence[str], shocks: Optional[pd.DataFrame] = None,
                first: Any = None, window: int = WINDOW, n_placebo: int = N_PLACEBO, placebo_draws: int = 1,
                seed: int = 7, sensitivity_window: int = SENSITIVITY_WINDOW, return_bars: int = SENSITIVITY_BARS,
                n_random: int = 100, n_optimized: int = N_OPTIMIZED, processes: int = 1,
                shuffles: int = SHUFFLES) -> pd.DataFrame:
    """
    Test characteristics the model does not have yet: do they carry risk it lacks, and is the model better with them?

    Two kinds of candidate. The styles read from the accounts that `styles` names (`ACCOUNT_STYLES`), and the
    sensitivities of each stock to the series of `shocks` (`macro_sensitivities`: the slope of a year of weekly
    returns on the shock, the market's return held fixed). For each, the portfolio long the fifth of the stocks
    with the highest values and short the lowest fifth, rebuilt every month (`tilt_portfolios`), is scored under
    the model without the candidates (`BEFORE`) and under the models with them, next to the usual portfolios.

    A sensitivity is estimated from past returns, and any sort on past co-movement gathers stocks that move
    together for a reason the model lacks. So `n_placebo` series of random numbers go through the same steps: their
    tilts say how much of a sensitivity's result is owed to the method, and a model with the placebo sensitivities
    as styles says whether a gain is more than what any estimated exposure would bring. One draw of random series
    is one answer to that, and it varies: `placebo_draws` repeats it with other series, each draw the styles of a
    model of its own (`"+ placebo, draw 2"`, ...; only the first draw has tilt portfolios).

    Returns the table of `compare_risk_models(baseline=BEFORE)`, indexed by `(model, period, test)`: the periods
    are `"all"` and the two halves of the test, the tests are the usual ones and one per candidate (the name of its
    column). `qlike_diff` and `qlike_t` compare each model with `BEFORE` date by date. `.attrs["precision"]` has
    the minimum-variance portfolios (`min_variance_var_ratio`, `min_variance_var_t`) and the Mahalanobis
    statistic, `.attrs["factors"]`, indexed by `(model, factor)`, the share of days each style factor is
    significant (`|t| > 2`), its annual volatility and the coverage, stability and variance inflation factor of
    its exposures, `.attrs["sets"]` the columns each model adds, `.attrs["candidates"]` the candidates by kind and
    `.attrs["placebo_models"]` the names of the placebo models, one per draw. Models whose columns the panel lacks
    are left out.

    Each model is also asked what its specific returns still share, with the mosaic permutation test
    (`mosaic_residuals`, `mosaic_permutation_test`, `shuffles` shuffled copies; 0 leaves it out). The test holds the
    exposures of a model through a tile, so the tiles are two days long: the exposures are then one day old on every
    second day and never older, where longer tiles would count what the exposures move by against the model. The
    statistic is the share of the variance of the residuals on their first principal component, and `excess` how
    far it is above its mean over the copies. A copy of a tile of two days is the tile itself half of the time, so
    the copies keep half of what the tiles share and the excess reads about half of the distance to independent
    specific returns; the p-value is exact. Every model is tested on the same split of the stocks into groups, the
    one the model before would get, so that the figures compare.
    `.attrs["mosaic"]` has one row per model (`statistic`, `null_mean`, `excess`, `p_value`, ...) and, when the test
    spans two years and more, `.attrs["mosaic_windows"]` the same by window of a year, indexed by `(model, date)`.
    When a group has too few stocks for the factors of one of the models, no model is tested and
    `.attrs["mosaic_error"]` says why.
    """
    styles = list(styles)
    accounts = [name for name in styles if name in ACCOUNT_STYLES]
    base = [name for name in styles if name not in ACCOUNT_STYLES]
    wide = wide_inputs(panel, window)
    dates = wide["returns"].index
    first = pd.Timestamp(first) if first is not None else dates[window]
    universe = "in_universe" if "in_universe" in panel.columns else None
    series = {} if shocks is None else {"macro": shocks, "placebo": placebo_shocks(dates, n_placebo, seed)}
    data, kinds = panel, {"accounts": accounts, "macro": [], "placebo": []}
    for kind, frame in series.items():
        if frame.shape[1] == 0:
            continue
        sensitivities = macro_sensitivities(panel, frame, return_col="ret", universe_col=universe,
                                            window=sensitivity_window, return_bars=return_bars)
        kinds[kind] = list(sensitivities.columns)
        data = data.join(sensitivities)
    candidates = [name for names in kinds.values() for name in names]
    if not candidates:
        raise ValueError("Nothing to test: the panel has none of the account styles and there are no shocks.")
    sets = {BEFORE: [], WITH_ACCOUNTS: kinds["accounts"], WITH_MACRO: kinds["macro"],
            WITH_BOTH: kinds["accounts"] + kinds["macro"] if kinds["accounts"] and kinds["macro"] else [],
            WITH_PLACEBO: kinds["placebo"]}
    sets = {name: added for name, added in sets.items() if added or name == BEFORE}
    placebo_models = [WITH_PLACEBO] if kinds["placebo"] else []
    for draw in range(2, int(placebo_draws) + 1 if kinds["placebo"] else 0):
        again = placebo_shocks(dates, n_placebo, seed + draw - 1).add_prefix(f"draw{draw}_")
        sensitivities = macro_sensitivities(panel, again, return_col="ret", universe_col=universe,
                                            window=sensitivity_window, return_bars=return_bars)
        data = data.join(sensitivities)
        sets[f"{WITH_PLACEBO}, draw {draw}"] = list(sensitivities.columns)
        placebo_models.append(f"{WITH_PLACEBO}, draw {draw}")
    added = [name for names in sets.values() for name in names]
    tilts = {name: tilt_portfolios(data[name], universe=wide["eligible"], start=first) for name in candidates}
    scored = dates[(dates >= first) & (dates <= dates[-2])]
    middle = scored[len(scored) // 2]
    halves = {"first half": (scored[0], scored[scored.searchsorted(middle) - 1]), "second half": (middle, None)}
    settings = factor_settings(data, base)
    keep = list(dict.fromkeys(["ret", "mkt_cap", settings["industry_col"], *([universe] if universe else []), *base, *added]))
    # groups of the mosaic test: about five stocks per factor of the model before, and the same split for every model
    n_stocks = int(wide["eligible"].loc[first:].sum(axis=1).median())
    groups = max(2, n_stocks // (5 * (int(data[settings["industry_col"]].nunique()) + len(base))))
    _SHARED.update(panel=data[keep], wide=wide, sets=sets, base=base, settings=settings, tilts=tilts, first=first,
                   periods=halves, n_random=n_random, n_optimized=n_optimized, shuffles=int(shuffles), groups=groups)
    try:
        finished = _run(_score_new, list(sets), processes)
    finally:
        _SHARED.clear()
    cards = {}
    for name, table, attrs, _, _ in finished:
        table.attrs = attrs
        cards[name] = table
    out = compare_risk_models(cards, baseline=BEFORE, periods=halves)
    out.attrs = {"precision": out.attrs["precision"], "baseline": BEFORE, "sets": sets, "candidates": kinds,
                 "placebo_models": placebo_models,
                 "factors": pd.concat({name: factors for name, _, _, factors, _ in finished}, names=["model"]),
                 "n_dates": {period: int(values["n_dates"]) for period, values in cards[BEFORE].attrs["periods"].items()},
                 "sensitivity": (int(sensitivity_window), int(return_bars))}
    tested = {name: mosaic for name, _, _, _, mosaic in finished if mosaic is not None}
    failed = {name: mosaic["error"] for name, mosaic in tested.items() if "error" in mosaic}
    if failed:                                  # one model cannot be tested: no figure would compare, so none is given
        out.attrs["mosaic_error"] = failed
    elif tested:
        out.attrs["mosaic"] = pd.DataFrame({name: mosaic["all"] for name, mosaic in tested.items()}).T.rename_axis("model")
        out.attrs["mosaic_setup"] = {"groups": groups, "shuffles": int(shuffles), "batch": MOSAIC_BATCH,
                                     "window": ANN // MOSAIC_BATCH * MOSAIC_BATCH}
        if all("windows" in mosaic for mosaic in tested.values()):
            out.attrs["mosaic_windows"] = pd.concat({name: mosaic["windows"] for name, mosaic in tested.items()}, names=["model"])
    return out


# ====================================================================================================================
# Printing and the command line
# ====================================================================================================================
def print_survivorship(report: Dict[str, Any], info: Mapping[str, Any]) -> None:
    say(f"\n1. Survivorship since {report['since']:%d %B %Y}")
    say(f"   {report['ever_members']} companies were in the index, {report['departed']} have left it. "
        f"{report['departed_without_price']} of those have no price at all and "
        f"{report['departed_partly_priced']} lack some of their member days.")
    say(f"   Member-days with a price: {report['priced']:.2%} (worst day {report['priced_worst_day']:.1%}); "
        f"with price, capitalization and industry: {report['usable']:.2%}.")
    say(f"   Missing: {report['member_days_missing']:,} of {report['member_days']:,} member-days.")
    table = report["by_year"]
    say("   year      " + "".join(f"{year:>7d}" for year in table.index))
    say("   priced    " + "".join(f"{value:>7.1%}" for value in table["priced"]))
    say("   usable    " + "".join(f"{value:>7.1%}" for value in table["usable"]))
    worst = report["missing"].head(10)
    say("   Largest gaps (member-days): " + ", ".join(f"{ticker} {int(n)}" for ticker, n in worst.items()))
    for key, label in (("name_mismatches", "another company under the ticker at every source"),
                       ("not_fetched", "not fetched yet (Tiingo allowance)"), ("partial_tickers", "partial prices")):
        if info.get(key):
            say(f"   {label}: {', '.join(sorted(info[key]))}")


def print_grid(title: str, table: pd.DataFrame, fmt: str = "{:.2f}") -> None:
    width = max(len(str(name)) for name in table.index) + 2
    cells = [max(len(str(column)), 6) + 2 for column in table.columns]
    say(f"\n   {title}")
    say("   " + " " * width + "".join(f"{str(column):>{cell}s}" for column, cell in zip(table.columns, cells)))
    for name, row in table.iterrows():
        say("   " + f"{name:<{width}s}" + "".join(f"{fmt.format(value):>{cell}s}" for value, cell in zip(row, cells)))


def print_scorecard(card: pd.DataFrame, periods: Sequence[str]) -> None:
    n = card.attrs["n_dates"]
    say(f"\n2. Scorecard: {n['all']} forecast dates. Bias statistic: 1.00 is calibrated, above 1 the risk was under-predicted.")
    counts = [f"{period} {n[period]}" for period in periods if period in n]
    say("   Forecast dates per period: " + ", ".join(counts[:4]) + ("," if len(counts) > 4 else ""))
    if len(counts) > 4:
        say("   " + ", ".join(counts[4:]))
    for test, label in TESTS.items():
        print_grid(f"Bias statistic, {label}", by_period(card, test, "bias", periods))
    for test in ("random_long_short", "cap_weight"):
        print_grid(f"QLIKE loss, {TESTS[test]} (lower is better)", by_period(card, test, "qlike", periods), "{:.3f}")
    whole = pd.DataFrame({
        "min-var realised": by_period(card, "min_variance", "realized_vol", [])["all"],
        "min-var predicted": by_period(card, "min_variance", "predicted_vol", [])["all"],
        "Mahalanobis": card.attrs["precision"].xs("all", level=1)["Mahalanobis mean"],
        "Q long-short": quarters_in_band(card, "random_long_short"),
        "Q index": quarters_in_band(card, "cap_weight"),
        "Q min-var": quarters_in_band(card, "min_variance"),
    })
    print_grid("Whole test period: realised and predicted volatility of the minimum-variance portfolio, Mahalanobis\n"
               "   distance (1 is ideal), and the share of calendar quarters with a bias statistic between 0.8 and 1.2 (Q).",
               whole, "{:.3f}")


def print_backtests(runs: Mapping[str, Dict[str, Any]], periods: Mapping[str, Any]) -> None:
    say(f"\n3. Backtest: tracking-error limit {TE_LIMIT:.0%}, industries within {GROUP_LIMIT:.0%} and names within "
        f"{ACTIVE_LIMIT:.0%} of the benchmark, turnover cap {TURNOVER_CAP:.0%} per rebalance.")
    for name, run in runs.items():
        table = tracking_error_table(run["daily"], periods)
        daily = run["daily"]
        ir = daily["active_return"].mean() / daily["active_return"].std() * np.sqrt(ANN)
        say(f"\n   {name}: {run['rebalances']} rebalances ({run['relaxed']} with relaxed limits, {run['failed']} failed), "
            f"{run['written_off']} holdings written off, information ratio {ir:+.2f}, {run['seconds']:.0f}s")
        say("   " + " " * 20 + f"{'days':>6s}{'predicted TE':>14s}{'realised TE':>13s}{'bias':>7s}")
        for period, row in table.iterrows():
            say("   " + f"{period:<20s}{int(row['days']):>6d}{row['predicted TE']:>14.2%}{row['realised TE']:>13.2%}"
                f"{row['bias']:>7.2f}")


def print_use4_tests(card: pd.DataFrame, tests: Mapping[str, Any], periods: Sequence[str]) -> None:
    width = card.attrs["bias_window"]
    normal = calibrated_bias(width)
    models = card.index.get_level_values("model").unique()
    say(f"\n4. Tests of the USE4 notes. Rolling bias statistics over {width} forecasts: with a perfect forecast of normal")
    say(f"   returns their mean absolute deviation from 1 (MRAD) is {normal['mrad']:.3f} and 90% of them lie between "
        f"{normal['p05']:.2f} and {normal['p95']:.2f}.")
    whole = card.xs("all", level="period")
    for column, title in (("mrad", "MRAD by test portfolio"), ("rolling_bias_min", "Lowest rolling bias statistic"),
                          ("rolling_bias_max", "Highest rolling bias statistic")):
        grid = whole[column].unstack("test").reindex(index=models, columns=list(ROLLING_TESTS)).rename(columns=ROLLING_TESTS)
        print_grid(title, grid, "{:.3f}")
    print_grid("Bias statistic, portfolios optimized on random alphas (minimum risk for a unit of alpha)",
               by_period(card, "optimized", "bias", periods))

    factors = tests["factors"]
    say("\n   Factors of the model at its default settings, each on its pure factor portfolio "
        f"({factors.attrs['n_dates']} dates)")
    say("   " + f"{'':<18s}{'portfolios':>11s}{'mean bias':>11s}{'mean |bias - 1|':>17s}{'MRAD':>8s}")
    for name, row in factors.attrs["groups"].iterrows():
        say("   " + f"{name:<18s}{int(row['n_portfolios']):>11d}{row['bias']:>11.3f}{row['bias_abs_dev']:>17.3f}"
            f"{row['mrad']:>8.3f}")
        if name == "market" and "factors_own" in tests:
            own = tests["factors_own"].loc["market"]
            say("   " + f"{'market, own var.':<18s}{1:>11d}{own['bias']:>11.3f}{abs(own['bias'] - 1.0):>17.3f}{own['mrad']:>8.3f}")
    furthest = (factors["bias"] - 1.0).abs().sort_values(ascending=False).index[:5]
    say("   Furthest from 1: " + ", ".join(f"{name} {factors.loc[name, 'bias']:.2f}" for name in furthest))
    garch = tests.get("garch_parameters")
    if garch is not None and len(garch):
        latest = garch.iloc[-1]
        say(f"   GARCH of the market factor, latest of {len(garch)} estimates: alpha {latest['alpha']:.3f}, beta "
            f"{latest['beta']:.3f}, persistence {latest['persistence']:.3f}, long-run volatility "
            f"{np.sqrt(latest['long_run_variance'] * ANN):.1%} a year.")

    specific, short = tests["specific"], tests["short_history"]
    deciles = specific.drop(index="all")
    say("\n   Specific risk by decile of predicted specific volatility (1: the calmest stocks). The robust statistic")
    say("   uses the median absolute standardized return, which a few extreme returns do not move.")
    say("   " + f"{'':<14s}" + "".join(f"{str(g):>7s}" for g in deciles.index) + f"{'all':>8s}")
    for column, label in (("bias", "bias"), ("bias_robust", "robust bias")):
        cells = "".join(f"{v:>7.2f}" for v in deciles[column])
        say("   " + f"{label:<14s}" + cells + f"{specific.loc['all', column]:>8.2f}")
    say("   Bias by number of returns a stock has had:")
    say("   " + ", ".join(f"{label} {row['bias']:.2f} ({int(row['n_obs']):,} stock-days)"
                          for label, row in short.drop(index="all").iterrows() if row["n_obs"] > 0))

    betas = tests["betas"]
    if betas is None:
        say(f"\n   Predicted betas: the test period is shorter than one window of {tests['beta_horizon']} bars.")
        return
    grid = betas[["slope", "slope_weighted", "rank_correlation", "error", "error_weighted", "predicted_spread",
                  "realised_spread"]]
    print_grid("Predicted against realised betas to the capitalization-weighted universe, "
               f"{int(betas['n_dates'].iloc[0])} windows of {tests['beta_horizon']} bars. Slope of\n"
               "   realised on predicted betas: 1 is right, above 1 the predicted betas are too close together. The weighted\n"
               "   columns weight each window by the variance of the benchmark, as a covariance does.",
               grid.rename(columns={"slope_weighted": "weighted slope", "rank_correlation": "rank corr.",
                                    "error_weighted": "weighted error", "predicted_spread": "predicted spread",
                                    "realised_spread": "realised spread"}), "{:.3f}")


def print_parameter_sets(result: pd.DataFrame) -> None:
    precision, baseline = result.attrs["precision"], result.attrs["baseline"]
    say(f"\n5. Parameter sets against the {baseline}, on the same dates and portfolios. A cell is the QLIKE of the set")
    say("   less the QLIKE of the defaults, with the t-statistic of that difference in brackets (Diebold and Mariano 1995,")
    say("   Newey-West variance): negative is better, and beyond about 2 the difference is unlikely to be chance. Calm:")
    say("   forecasts whose whole horizon lies outside the stress periods; stress: forecasts made inside them.")
    labels = {**PARAMETER_TESTS, "min_variance": "minimum-variance"}
    serial = result.attrs["serial"]
    factors = serial[serial["group"] != "specific"]
    say(f"\n   Serial correlation of the returns that are scored, as the multiple {SERIAL_LAGS} Newey-West lags would put on a variance")
    say(f"   (1: none; the standard error for one factor is {factors['standard_error'].median():.2f}):")
    parts = []
    for group, rows in factors.groupby("group", sort=False):
        values = rows["multiple"]
        parts.append(f"{group} {values.iloc[0]:.2f}" if len(values) == 1 else
                     f"{len(values)} {group} factors {values.mean():.2f} on average ({values.min():.2f} to {values.max():.2f})")
    say("   " + ", ".join(parts) + ",")
    furthest = (factors["multiple"] - 1.0).abs().sort_values(ascending=False).index[:4]
    say(f"   specific returns of all stocks together {serial.loc['specific returns', 'multiple']:.3f}. Furthest from 1: "
        + ", ".join(f"{name} {factors.loc[name, 'multiple']:.2f}" for name in furthest))

    def block(title: str, models: Sequence[str], tests: Sequence[str], periods: Sequence[str], cell: Any, width: int) -> None:
        names = max(28, max(len(model) for model in models) + 2)
        say(f"\n   {title}")
        say(("   " + " " * names + "".join(f"{labels[test]:<{width * len(periods)}s}" for test in tests)).rstrip())
        say(("   " + " " * names + "".join(f"{period:<{width}s}" for _ in tests for period in periods)).rstrip())
        for model in models:
            cells = "".join(f"{cell(model, test, period):<{width}s}" for test in tests for period in periods)
            say(("   " + f"{model:<{names}s}" + cells).rstrip())

    for horizon in result.index.get_level_values("horizon").unique():
        part, prec = result.xs(horizon, level="horizon"), precision.xs(horizon, level="horizon")
        counts = result.attrs["n_dates"][horizon]
        periods = [period for period in ("all", "calm", "stress") if period in counts]
        models = list(part.index.get_level_values("model").unique())

        def difference(model: str, test: str, period: str) -> str:
            if test == "min_variance":
                row = prec.loc[(model, period)]
                if model == baseline:
                    return f"vol {row['min_variance_realized_vol']:.2%}"
                mean, t = 100.0 * (row["min_variance_var_ratio"] - 1.0), row["min_variance_var_t"]
                return f"{mean:+.1f}% ({t:+.1f})" if np.isfinite(t) else (f"{mean:+.1f}%" if np.isfinite(mean) else "")
            if (model, period, test) not in part.index:
                return ""
            row = part.loc[(model, period, test)]
            if model == baseline:
                return f"QLIKE {row['qlike']:.3f}"
            return f"{row['qlike_diff']:+.3f} ({row['qlike_t']:+.1f})" if np.isfinite(row["qlike_t"]) else ""

        def bias(model: str, test: str, period: str) -> str:
            return f"{part.loc[(model, period, test), 'bias']:.2f}" if (model, period, test) in part.index else ""

        say(f"\n   Forecasts for {horizon} day{'s' if horizon > 1 else ''}, made every day: "
            + ", ".join(f"{period} {counts[period]:,}" for period in periods))
        block("QLIKE difference to the defaults (t-statistic)", models, ["cap_weight", "random_long_short"], periods, difference, 16)
        block("The same for the portfolios optimized on random alphas, and the realised variance of each model's own\n"
              "   minimum-variance portfolio against the defaults' (negative: a better precision matrix)",
              models, ["optimized", "min_variance"], periods, difference, 16)
        block("Bias statistic", models, [*PARAMETER_TESTS, "min_variance"], periods, bias, 8)


def print_short_histories(result: pd.DataFrame) -> None:
    a = result.attrs
    baseline, counts, bins = a["baseline"], a["n_stocks"], a["bins"]
    models = list(a["mature"].index)
    labels = [f"{low}-{high - 1}" for low, high in zip(bins[:-1], bins[1:])]
    width = 21
    times = "once" if a["repeats"] == 1 else f"{a['repeats']} times"
    say(f"\n6. Short histories. Each of the {counts['eligible']} stocks with {3 * a['edge']} rows and more is listed late {times}, "
        f"in {a['groups'] * a['repeats']} runs: it loses the")
    say("   start of its history up to a random date, its characteristics are computed again from what is left and the")
    say(f"   models are fitted on the shortened panel ({counts['listed late']:,} late listings with a forecast that is scored).")
    say("   Columns: the returns the stock had had when the forecast was made.")
    say(f"   A cell: the bias statistic, then the QLIKE less that of the '{baseline}' with the t-statistic of the")
    say("   difference (by date, Newey-West); negative is better. Cells with fewer than 50 stock-days are left empty.")

    def line(name: str, cells: Iterable[str]) -> None:
        say(("   " + f"{name:<22s}" + "".join(f"{cell:<{width}s}" for cell in cells)).rstrip())

    def block(title: str, sample: str, risk: str) -> None:
        part = result.xs((sample, risk), level=("sample", "risk"))
        say(f"\n   {title}")
        line("", labels)
        n_obs = part.xs(baseline, level="model")["n_obs"].reindex(labels)
        line("stock-days", (f"{int(n):,}" if np.isfinite(n) else "" for n in n_obs))
        for model in models:
            cells = []
            for label in labels:
                if (model, label) not in part.index or part.loc[(model, label), "n_obs"] < 50:
                    cells.append("")
                    continue
                row = part.loc[(model, label)]
                cells.append(f"{row['bias']:.2f}" + (f" {row['qlike_diff']:+.3f} ({row['qlike_t']:+.1f})"
                                                     if np.isfinite(row["qlike_t"]) else ""))
            line(model, cells)

    own = list(a["own_target"])
    block("Specific risk of the stocks listed late" + (f" ({', '.join(own)}: other exposures, so specific returns of its\n"
          "   own and no difference in loss here)" if own else ""), "listed late", "specific")
    block("Total risk of the same stocks: the factor risk of their exposures plus their specific risk, against their returns",
          "listed late", "total")
    say("\n   Squared specific returns of the stocks listed late over those of the same stock-days with the whole history")
    say("   (above 1: risk of factors the stock has no exposure to yet is left in its specific returns)")
    line("", labels)
    for model in [baseline, *own]:
        line(model, (f"{value:.2f}" if np.isfinite(value) else "" for value in a["explained"].loc[model].reindex(labels)))
    for model in own:
        row = a["distance"].loc[model].dropna()
        if len(row):
            say(f"   What '{model}' gives a stock for a characteristic it has no value for: mean squared distance to the")
            say("   exposure the stock has with its whole history, as a share of the distance of zero:")
            say("   " + ", ".join(f"{name} {value:.2f}" for name, value in row.items()))
    if "new listings" in result.index.get_level_values("sample"):
        say(f"\n   The {counts['new listings']} stocks that entered the panel after the first forecast, scored on the complete panel")
        block("Specific risk", "new listings", "specific")
        block("Total risk", "new listings", "total")
    mature = a["mature"]
    say(f"\n   Stocks with {bins[-1]} returns and more, specific risk on the complete panel "
        f"({int(mature.loc[baseline, 'n_obs']):,} stock-days): bias statistic")
    say("   " + ", ".join(f"{model} {row['bias']:.3f}" + (f" (QLIKE {row['qlike_diff']:+.5f}, t {row['qlike_t']:+.1f})"
                                                           if np.isfinite(row["qlike_t"]) else "")
                          for model, row in mature.iterrows()))


def print_new_factors(result: pd.DataFrame) -> None:
    attrs = result.attrs
    baseline, sets, kinds, factors, precision = attrs["baseline"], attrs["sets"], attrs["candidates"], attrs["factors"], attrs["precision"]
    draws = attrs["placebo_models"]
    models = [name for name in sets if name not in draws[1:]]          # the further draws get a line, not a column
    counts = attrs["n_dates"]
    bars, per_return = attrs["sensitivity"]
    n_base = len(factors.xs(baseline, level="model"))
    say(f"\n7. New factors: {counts['all']:,} forecast dates ({', '.join(f'{k} {v:,}' for k, v in counts.items() if k != 'all')}).")
    say(f"   The model '{baseline}' has {n_base} style factors. The others add:")
    for name in models[1:]:
        say(f"     {name:<20s}" + ", ".join(sets[name]))
    if kinds["macro"] or kinds["placebo"]:
        say(f"   A sensitivity is the slope of a stock's {per_return}-bar returns on the shock of a series over {bars} bars, the market's")
        say("   return held fixed. The placebo series are random numbers: what their sensitivities show is owed to the method.")
    width = max(18, max(len(name) for name in models) + 2)

    def row(label: str, cells: Sequence[str], width: int = width) -> None:
        say(("   " + f"{label:<26s}" + "".join(f"{cell:<{width}s}" for cell in cells)).rstrip())

    def cell(model: str, test: str, period: str = "all") -> str:
        if (model, period, test) not in result.index:
            return ""
        line = result.loc[(model, period, test)]
        t = line.get("qlike_t", np.nan)
        return f"{line['bias']:.2f}" + (f" ({t:+.1f})" if model != baseline and np.isfinite(t) else "")

    say("\n   Portfolios long the fifth of the stocks highest on a characteristic and short the lowest fifth, rebuilt every")
    say(f"   month. Bias statistic under each model; in brackets the t-statistic of its QLIKE less that of '{baseline}'")
    say("   on the same days (negative: a better forecast).")
    row("", models)
    for kind in ("accounts", "macro", "placebo"):
        for name in kinds[kind]:
            row(name, [cell(model, name) for model in models])
    say("\n   The usual portfolios, read the same way")
    row("", models)
    for test, label in NEW_FACTOR_TESTS.items():
        if (baseline, "all", test) in result.index:
            row(label, [cell(model, test) for model in models])
    say(f"\n   Each model's own minimum-variance portfolio: realised volatility, and for the others the realised variance against")
    say(f"   that of '{baseline}' with the t-statistic of the difference (negative: a better precision matrix)")
    row("", models, width + 6)
    for period in ("all", *[name for name in counts if name != "all"]):
        cells = []
        for model in models:
            line = precision.loc[(model, period)]
            text = f"{line['min_variance_realized_vol']:.2%}"
            if model != baseline and np.isfinite(line["min_variance_var_t"]):
                text += f" {100.0 * (line['min_variance_var_ratio'] - 1.0):+.1f}% ({line['min_variance_var_t']:+.1f})"
            cells.append(text)
        row(period, cells, width + 6)
    row("Mahalanobis mean", [f"{precision.loc[(model, 'all'), 'mahalanobis_mean']:.3f}" for model in models], width + 6)
    if len(draws) > 1:
        variance = pd.Series({name: 100.0 * (precision.loc[(name, "all"), "min_variance_var_ratio"] - 1.0) for name in draws})
        t_stat = pd.Series({name: result.loc[(name, "all", "random_long_short"), "qlike_t"] for name in draws})
        say(f"\n   The placebo drawn {len(draws)} times, {len(sets[draws[0]])} other series of random numbers each time: the realised variance of")
        say(f"   the minimum-variance portfolio against that of '{baseline}' runs from {variance.min():+.1f}% to {variance.max():+.1f}%"
            f" (mean {variance.mean():+.1f}%),")
        say(f"   and the t-statistic of the QLIKE of the long-short portfolios from {t_stat.min():+.1f} to {t_stat.max():+.1f}.")
        for name in (WITH_MACRO, WITH_BOTH):
            if name in sets:
                say(f"   '{name}': {100.0 * (precision.loc[(name, 'all'), 'min_variance_var_ratio'] - 1.0):+.1f}% and "
                    f"{result.loc[(name, 'all', 'random_long_short'), 'qlike_t']:+.1f}.")

    if "mosaic" in attrs:
        mosaic, setup = attrs["mosaic"], attrs["mosaic_setup"]
        say(f"\n   What the specific returns still share: the mosaic permutation test ({setup['groups']} groups of stocks, tiles of "
            f"{setup['batch']}")
        say("   days, the exposures of the close before a tile held through it). The share of the variance of each model's")
        say(f"   residuals on their first principal component, and its mean over {setup['shuffles']} copies with the dates of every tile")
        say("   shuffled. Excess: the first over the second, less one; p: the share of the copies that reach the model's")
        say("   figure, which is exact if the specific returns are independent across stocks.")
        row("", models)
        row("first component", [f"{mosaic.loc[model, 'statistic']:.2%}" for model in models])
        row("shuffled copies", [f"{mosaic.loc[model, 'null_mean']:.2%}" for model in models])
        row("excess", [f"{mosaic.loc[model, 'excess']:+.1%} (p {mosaic.loc[model, 'p_value']:.3f})" for model in models])
        if "mosaic_windows" in attrs:
            windows = attrs["mosaic_windows"]
            cells = []
            for model in models:
                part = windows.xs(model, level="model")
                cells.append(f"{part['excess'].mean():+.1%}, {int((part['p_value'] <= 0.05).sum())} of {len(part)}")
            row("by year", cells)
            say(f"   (by year: mean excess over windows of {setup['window']} days that do not overlap, and the windows with p of "
                "0.05 or less)")
        if len(draws) > 1:
            excess = mosaic.loc[draws, "excess"]
            line = f"   The placebo's excess over its {len(draws)} draws: {excess.min():+.1%} to {excess.max():+.1%} (mean {excess.mean():+.1%})."
            if "mosaic_windows" in attrs:
                by_year = attrs["mosaic_windows"]["excess"].unstack("model")
                for name in (WITH_MACRO,):
                    if name in by_year:
                        below = int((by_year[name] < by_year[draws].min(axis=1)).sum())
                        line += f" '{name}' is below every draw in {below} of {len(by_year)} years."
            say(line)
    elif "mosaic_error" in attrs:
        model, error = next(iter(attrs["mosaic_error"].items()))
        say(f"\n   The mosaic permutation test of the residuals was left out: '{model}' cannot be tested.")
        say(textwrap.fill(error, width=118, initial_indent="   ", subsequent_indent="   "))

    say("\n   The added factors, each in the first model that has it: share of the days its return is significant (|t| > 2),")
    say("   in the whole test and in each half; annual volatility of the factor; correlation of the exposures a month apart;")
    say("   variance inflation factor (how much of the exposure the other factors already give); share of stocks with a value")
    say("   " + f"{'':<26s}{'model':<{width}s}{'|t| > 2':<9s}{'first':<8s}{'second':<8s}{'vol':<8s}{'stability':<11s}{'VIF':<7s}{'coverage'}")
    halves = [column for column in factors.columns if column.startswith("significant, ")]
    seen: set = set()
    for model in models[1:]:
        for name in sets[model]:
            if name in seen:
                continue
            seen.add(name)
            line = factors.loc[(model, name)]
            say("   " + f"{name:<26s}{model:<{width}s}{line['significant']:<9.1%}"
                + "".join(f"{line[column]:<8.1%}" for column in halves)
                + f"{line['volatility']:<8.1%}{line['stability']:<11.2f}{line['vif']:<7.1f}{line['coverage']:.1%}")
    fullest = max(models[1:], key=lambda name: (name not in draws, len(sets[name])))
    before, after = factors.xs(baseline, level="model")["significant"], factors.xs(fullest, level="model")["significant"]
    change = (after.reindex(before.index) - before).sort_values()
    moved = change[change.abs() > 0.02]
    if len(moved):
        text = (f"Factors of '{baseline}' that are significant on a different share of the days in '{fullest}': "
                + ", ".join(f"{name} {before[name]:.0%} to {after[name]:.0%}" for name in moved.index))
        say(textwrap.fill(text, width=118, initial_indent="   ", subsequent_indent="   "))
    else:
        say(f"   No factor of '{baseline}' is significant on a share of the days that differs by 2 points in '{fullest}'.")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="run on a simulated market (no network, about a minute)")
    parser.add_argument("--start", default=START, help="first price date (default %(default)s)")
    parser.add_argument("--end", default=None, help="last price date (default today)")
    parser.add_argument("--first-forecast", default=FIRST_FORECAST, help="first forecast date (default %(default)s)")
    parser.add_argument("--window", type=int, default=None, help="bars of the rolling covariances (default 504; 252 offline)")
    parser.add_argument("--horizon", type=int, default=1,
                        help="forecast horizon in bars; forecasts are then scored every HORIZON bars")
    parser.add_argument("--tiingo-requests", type=int, default=None, help="cap on Tiingo requests in this run (0: cache only)")
    parser.add_argument("--refresh", action="store_true", help="rebuild the panel even if today's copy is cached")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-use4", action="store_true",
                        help="skip section 4: the factor, specific-risk and beta tests of the USE4 notes")
    parser.add_argument("--parameters", action="store_true",
                        help="run section 5: the parameter values of the USE4 notes, and the market factor without its GARCH "
                             "forecast, against the library's defaults, for one day and one month (about 15 minutes more "
                             "on real prices)")
    parser.add_argument("--short-histories", action="store_true",
                        help="run section 6: the forecasts for stocks the model has hardly seen, with every stock listed "
                             "late four times (about 8 minutes more on real prices)")
    parser.add_argument("--new-factors", action="store_true",
                        help="run section 7: the styles read from the accounts in December 2026 and the sensitivities to "
                             "the Treasury yield, the oil price and the dollar, tested as additions to the model next to a "
                             "placebo (about 10 minutes more on real prices; use it with --styles wide)")
    parser.add_argument("--placebo-draws", type=int, default=1,
                        help="section 7: times the placebo is drawn, each with other series of random numbers "
                             "(default %(default)s; a draw adds a model, about a minute on real prices)")
    parser.add_argument("--shuffles", type=int, default=SHUFFLES,
                        help="section 7: shuffled copies of the mosaic permutation test of each model's residuals "
                             "(default %(default)s; 0 leaves the test out)")
    parser.add_argument("--save", default=None, metavar="FILE",
                        help="pickle the scorecard, the survivorship report and the daily backtest frames to FILE")
    parser.add_argument("--backtest-half-lives", type=float, nargs="*", default=None,
                        help="regime half-lives to backtest (default: all)")
    parser.add_argument("--processes", type=int, default=min(4, os.cpu_count() or 1),
                        help="worker processes (default %(default)s)")
    parser.add_argument("--industries", default="ff12", choices=INDUSTRY_SCHEMES,
                        help="industries of the risk model: the 12 Fama-French sectors or a finer Fama-French scheme "
                             "(default %(default)s; offline, a finer scheme splits the six simulated industries into 18)")
    parser.add_argument("--min-names", type=int, default=None,
                        help=f"fold industries with fewer stocks into their sector (default: {FOLD_BELOW} with a finer scheme, "
                             "no folding with ff12; 0 never folds)")
    parser.add_argument("--styles", default="core", choices=("core", "wide"),
                        help="style factors: the eight core ones, or the wide set, which adds non-linear size and beta, "
                             "leverage, growth, dividend yield, long-term reversal, profitability, earnings quality, "
                             "earnings variability and investment quality (default %(default)s; the simulated market has "
                             "its own)")
    parser.add_argument("--n-dates", type=int, default=700, help="offline: days simulated")
    parser.add_argument("--n-assets", type=int, default=80, help="offline: stocks simulated")
    parser.add_argument("--seed", type=int, default=1, help="offline: seed")
    args = parser.parse_args(argv)
    started = time.time()
    out: Dict[str, Any] = {}

    finer = args.industries != "ff12"
    min_names = args.min_names if args.min_names is not None else (FOLD_BELOW if finer else 0)
    if args.offline:
        window = args.window or 252
        truth: Dict[str, Any] = {}
        panel, styles, periods = simulated_panel(args.n_dates, args.n_assets, args.seed, window, n_fine=18 if finer else 0,
                                                 n_macro=2 if args.new_factors else 0, truth=truth)
        dates = panel.index.get_level_values(0).unique()
        first = dates[window]
        fine = panel["subindustry"] if finer else None
        say(f"Simulated market: {args.n_dates} days, {args.n_assets} stocks, volatility doubles in the period 'shock'."
            + (" Two macro series move the stocks, each by a sensitivity the panel has no column for." if args.new_factors else ""))
    else:
        window = args.window or WINDOW
        say("Building the S&P 500 panel (cached once a day)")
        panel, info = build_panel(args.start, args.end, args.tiingo_requests, args.refresh)
        styles, absent = style_columns(panel, args.styles)
        if absent:
            say(f"   not in the cached panel: {absent} (run with --refresh to rebuild it)")
        periods, first = PERIODS, pd.Timestamp(args.first_forecast)
        dates = panel.index.get_level_values(0).unique()
        report = survivorship(panel, info["membership"], dates[dates.searchsorted(first) + 1])
        print_survivorship(report, info)
        out.update(info=info, survivorship=report)
        fine = fine_industries(panel["sic"], args.industries) if finer else None
    if finer or min_names:
        panel[RISK_INDUSTRY] = risk_industries(panel, fine, min_names)
        member = panel["in_universe"].astype(bool) if "in_universe" in panel.columns else pd.Series(True, index=panel.index)
        per_day = panel.loc[member, RISK_INDUSTRY].groupby(level=0).nunique()
        low, high = int(per_day.min()), int(per_day.max())
        say(f"\nRisk model industries: {args.industries}" + (f", folded below {min_names} stocks" if min_names else "")
            + f": {low if low == high else f'{low} to {high}'} industry factors a day; {len(styles)} style factors.")

    card = scorecard(panel, styles, periods, window=window, first=first, horizon=args.horizon, processes=args.processes)
    print_scorecard(card, list(periods))
    out.update(panel=panel, scorecard=card)

    if not args.skip_backtest:
        wanted = args.backtest_half_lives if args.backtest_half_lives is not None else list(HALF_LIVES)
        names = {f"regime {h:g}d": float(h) for h in wanted}
        _BACKTEST.update(panel=panel, styles=styles, half_lives=names, window=window,
                         first_trade=dates[dates.searchsorted(first) + 1], rebal_freq="d" if args.offline else "w")
        try:
            out["backtests"] = dict(_run(_backtest, list(names), args.processes))
        finally:
            _BACKTEST.clear()
        print_backtests(out["backtests"], periods)
    if not args.skip_use4:
        out["use4_tests"] = use4_tests(panel, styles, window=window, first=first, horizon=args.horizon)
        print_use4_tests(card, out["use4_tests"], list(periods))
    if args.parameters:
        stress = [name for name in periods if name in STRESS or name == "shock"]
        out["parameter_sets"] = parameter_sets(panel, styles, periods, stress, window=window, first=first,
                                               processes=args.processes)
        print_parameter_sets(out["parameter_sets"])
    if args.short_histories:
        out["short_histories"] = short_histories(panel, styles, first=first, edge=window // 2 if args.offline else ANN,
                                                 repeats=1 if args.offline else LATE_REPEATS, processes=args.processes)
        print_short_histories(out["short_histories"])
    if args.new_factors:
        if args.offline:
            shocks: Optional[pd.DataFrame] = truth["macro_shocks"]
        else:
            from factorlab.data.sources import DataSourceError

            try:
                shocks = us_macro_shocks(dates)
            except DataSourceError as error:
                shocks = None
                say(f"\n   FRED did not answer ({error}); section 7 runs without the macro sensitivities and the placebo.")
        out["new_factors"] = new_factors(panel, styles, shocks, first=first, window=window, processes=args.processes,
                                         placebo_draws=args.placebo_draws, shuffles=args.shuffles,
                                         sensitivity_window=window // 2 if args.offline else SENSITIVITY_WINDOW)
        print_new_factors(out["new_factors"])
    if args.save:
        with open(args.save, "wb") as handle:
            pickle.dump({key: value for key, value in out.items() if key not in ("panel", "info")}, handle)
    say(f"\nDone in {time.time() - started:.0f}s")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
