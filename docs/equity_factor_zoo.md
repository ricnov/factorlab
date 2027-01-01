# Equity factors: the library, the test, the result

This guide covers three things added in December 2026:

1. `factorlab.factors.library.equity`: 132 equity factors with their direction and holding period fixed in a catalogue (8 textbook styles, 88 published SOTA factors, and 36 novel FactorLab factors).
2. `factorlab.research.factor_zoo` and `factorlab.research.factor_combination`: a test that says which factors survive trading costs and the fact that many were tried, and six ways to combine factors without looking ahead (including `cost_aware_ridge_combination` and `random_feature_ridge_combination`).
3. What the test says on the S&P 500 from 2016 to 2026 (`examples/equity_factor_zoo_real_prices.py`).

The short version of the empirical benchmark recorded on 14 December 2026 (on the initial 59-factor + 6-combination vintage): **none of the 65 candidates held** after costs and a correction for the number of trials, while one published factor, research spending over market value (`rd_to_market`), was significant when looked at alone. The test was run again on 23 December 2026 with the 132 factors and 8 combinations of this release: **none of the 140 candidates held**, and `rd_to_market` and one factor added since, `overnight_intraday_vol_ratio`, were significant when looked at alone. The details and the limits of that statement are in the last section.

## 1. The factor library

The other families of the factor library work asset by asset on any market. Equity factors mostly need a cross-section (industry averages, peer groups) or point-in-time fundamentals, so they are computed on dense `dates x assets` arrays, all 132 in about a minute and a half on 2.25 million rows (two threads).

```python
from factorlab.factors.library.equity import compute_equity_factors, equity_factor_table

equity_factor_table()[["theme", "origin", "sign", "holding_bars", "reference"]]   # the catalogue
factors = compute_equity_factors(panel, universe_col="in_universe", return_col="ret")
one = compute_equity_factors(panel, names=["rd_to_market"], oriented=True)           # high = expected to do well
```

`panel` is indexed by `(date, asset)` with a total-return `close` and whatever columns the chosen factors read; `available_equity_factors(panel)` lists the ones a panel can feed. A value on a row uses data up to that row's date, which `tests/test_equity_factor_library.py` checks for every factor by changing the future and comparing the past. `EquityCharacteristic(method="momentum")` is the same computation as a pipeline step.

The catalogue fixes two things **before** any test: the direction (`sign`, from the paper that proposed the factor) and the holding period (`speed`: 5, 21 or 63 bars). A factor is tested once, with those.

| Factor | Theme | Origin | Direction | Hold | Source |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `size` | size | style | -1 | 63 | Banz (1981) |
| `market_beta` | risk | style | -1 | 63 | Frazzini and Pedersen (2014) |
| `idiosyncratic_volatility` | risk | style | -1 | 63 | Ang, Hodrick, Xing and Zhang (2006) |
| `momentum` | momentum | style | +1 | 21 | Jegadeesh and Titman (1993) |
| `short_term_reversal` | reversal | style | -1 | 5 | Jegadeesh (1990) |
| `share_turnover` | volume | style | -1 | 63 | Datar, Naik and Radcliffe (1998) |
| `book_to_price` | value | style | +1 | 63 | Fama and French (1992) |
| `earnings_yield` | value | style | +1 | 63 | Basu (1977) |
| `intermediate_momentum` | momentum | published | +1 | 21 | Novy-Marx (2012) |
| `residual_momentum` | momentum | published | +1 | 21 | Blitz, Huij and Martens (2011) |
| `industry_momentum` | momentum | published | +1 | 21 | Moskowitz and Grinblatt (1999) |
| `industry_momentum_1m` | momentum | published | +1 | 5 | Blitz, Hanauer, Honarvar, Huisman and van Vliet (2023) |
| `industry_relative_reversal` | reversal | published | -1 | 5 | Da, Liu and Schaumburg (2014) |
| `seasonality` | seasonality | published | +1 | 21 | Heston and Sadka (2008) |
| `turnover_momentum` | momentum | published | +1 | 21 | Medhat and Schmeling (2022) |
| `intraday_momentum` | momentum | published | +1 | 21 | Barardehi, Bogousslavsky and Muravyev (2023) |
| `overnight_momentum` | momentum | published | -1 | 21 | Aboody, Even-Tov, Lehavy and Trueman (2018) |
| `tug_of_war` | reversal | published | +1 | 21 | Akbas, Boehmer, Jiang and Koch (2022) |
| `left_tail` | risk | published | +1 | 21 | Atilgan, Bali, Demirtas and Gunaydin (2020) |
| `market_correlation` | risk | published | -1 | 63 | Asness, Frazzini, Gormsen and Pedersen (2020) |
| `abnormal_volume` | volume | published | +1 | 5 | Gervais, Kaniel and Mingelgrin (2001) |
| `volume_variability` | volume | published | -1 | 63 | Chordia, Subrahmanyam and Anshuman (2001) |
| `capital_gains_overhang` | momentum | published | +1 | 21 | Grinblatt and Han (2005) |
| `pairs_return_divergence` | peers | published | +1 | 21 | Chen, Chen, Chen and Li (2019) |
| `similar_stock_momentum` | peers | published | +1 | 21 | He, Wang and Yu (2023) |
| `frog_in_the_pan` | momentum | published | +1 | 21 | Da, Gurun and Warachka (2014) |
| `high_52_week` | momentum | published | +1 | 63 | George and Hwang (2004) |
| `realized_semibeta` | risk | published | -1 | 63 | Bollerslev, Patton and Quaedvlieg (2022) |
| `signed_jump_asymmetry` | risk | published | -1 | 21 | Bollerslev, Li and Zhao (2020) |
| `illiquidity_shock` | volume | published | +1 | 21 | Bali, Peng, Shen and Tang (2014) |
| `salience_theory` | risk | published | -1 | 21 | Cosemans and Frehen (2021) |
| `overnight_reversal_1m` | reversal | published | -1 | 5 | Lou, Polk and Skouras (2019) |
| `max_daily_return` | risk | published | -1 | 5 | Bali, Cakici and Whitelaw (2011) |
| `coskewness` | risk | published | -1 | 63 | Harvey and Siddique (2000) |
| `relative_downside_beta` | risk | published | +1 | 63 | Ang, Chen and Xing (2006) |
| `amihud_illiquidity` | volume | published | +1 | 63 | Amihud (2002) |
| `echo_momentum` | momentum | published | +1 | 21 | Novy-Marx (2012); Goyal and Wahal (2015) |
| `idiosyncratic_skewness` | risk | published | -1 | 63 | Boyer, Mitton and Vorkink (2010); Bali, Engle and Murray (2016) |
| `price_delay` | risk | published | +1 | 63 | Hou and Moskowitz (2005) |
| `high_low_spread` | volume | published | +1 | 63 | Corwin and Schultz (2012) |
| `trend_factor` | momentum | published | +1 | 21 | after Han, Zhou and Zhu (2016): a regression on every bar, not one a month |
| `volatility_of_volatility` | risk | published | -1 | 63 | Baltussen, van Bekkum and van der Grient (2018) |
| `long_term_reversal` | reversal | published | -1 | 63 | De Bondt and Thaler (1985) |
| `gross_profitability` | profitability | published | +1 | 63 | Novy-Marx (2013) |
| `operating_profitability` | profitability | published | +1 | 63 | Ball, Gerakos, Linnainmaa and Nikolaev (2015) |
| `cash_operating_profitability` | profitability | published | +1 | 63 | Ball, Gerakos, Linnainmaa and Nikolaev (2016) |
| `return_on_equity` | profitability | published | +1 | 63 | Hou, Xue and Zhang (2015) |
| `profit_growth` | profitability | published | +1 | 63 | Jensen, Kelly and Pedersen (2023) |
| `quality` | quality | published | +1 | 63 | Asness, Frazzini and Pedersen (2019) |
| `piotroski_f` | quality | published | +1 | 63 | Piotroski (2000) |
| `ohlson_o_score` | quality | published | -1 | 63 | Ohlson (1980); Dichev (1998) |
| `asset_growth` | investment | published | -1 | 63 | Cooper, Gulen and Schill (2008) |
| `sales_growth` | investment | published | -1 | 63 | Lakonishok, Shleifer and Vishny (1994) |
| `capex_growth` | investment | published | -1 | 63 | Titman, Wei and Xie (2004); Anderson and Garcia-Feijoo (2006) |
| `net_operating_assets` | investment | published | -1 | 63 | Hirshleifer, Hou, Teoh and Zhang (2004) |
| `accruals` | accruals | published | -1 | 63 | Sloan (1996) |
| `net_stock_issuance` | issuance | published | -1 | 63 | Pontiff and Woodgate (2008) |
| `net_payout_yield` | issuance | published | +1 | 63 | Boudoukh, Michaely, Richardson and Roberts (2007) |
| `net_external_financing` | issuance | published | -1 | 63 | Bradshaw, Richardson and Sloan (2006) |
| `cash_flow_yield` | value | published | +1 | 63 | Lakonishok, Shleifer and Vishny (1994) |
| `free_cash_flow_yield` | value | published | +1 | 63 | Lakonishok, Shleifer and Vishny (1994) |
| `sales_to_price` | value | published | +1 | 63 | Barbee, Mukherji and Raines (1996) |
| `ebitda_to_ev` | value | published | +1 | 63 | Loughran and Wellman (2011) |
| `intangible_value` | value | published | +1 | 63 | Eisfeldt, Kim and Papanikolaou (2022) |
| `rd_to_market` | value | published | +1 | 63 | Chan, Lakonishok and Sougiannis (2001) |
| `operating_leverage` | profitability | published | +1 | 63 | Novy-Marx (2011) |
| `earnings_surprise` | earnings | published | +1 | 21 | Bernard and Thomas (1989) |
| `revenue_surprise` | earnings | published | +1 | 21 | Jegadeesh and Livnat (2006) |
| `beneish_m_score` | accruals | published | -1 | 63 | Beneish (1999); Beneish, Lee and Nichols (2013) |
| `cash_flow_volatility` | quality | published | -1 | 63 | Huang (2009) |
| `asset_turnover_change` | profitability | published | +1 | 63 | Soliman (2008) |
| `tangibility` | quality | published | +1 | 63 | Hahn and Lee (2009) |
| `organizational_capital` | intangibles | published | +1 | 63 | Eisfeldt and Papanikolaou (2013) |
| `dividend_yield` | value | published | +1 | 63 | Litzenberger and Ramaswamy (1979); Naranjo, Nimalendran and Ryngaert (1998) |
| `cash_to_assets` | quality | published | +1 | 63 | Palazzo (2012) |
| `earnings_announcement_return` | earnings | published | +1 | 21 | Brandt, Kishore, Santa-Clara and Venkatachalam (2008) |
| `earnings_announcement_premium` | seasonality | published | +1 | 5 | Frazzini and Lamont (2007) |
| `dividend_month` | seasonality | published | +1 | 21 | Hartzmark and Solomon (2013) |
| `peer_intraday_momentum` | peers | published | +1 | 5 | Wang (2025, *JFQA*) |
| `big_firm_industry_lead` | peers | published | +1 | 5 | Hou (2007, *RFS*) |
| `recency_of_52_week_high` | momentum | published | +1 | 21 | Bhootra and Hur (2013, *JBF*) |
| `day_night_beta_spread` | risk | published | +1 | 63 | Hendershott, Livdan and Rosch (2020, *JFE*) |
| `tail_risk_beta` | risk | published | +1 | 63 | after Kelly and Jiang (2014, *RFS*): one year of daily bars, not ten years of months |
| `abdi_ranaldo_spread` | volume | published | +1 | 63 | Abdi and Ranaldo (2017, *RFS*) |
| `mohanram_g_score` | quality | published | +1 | 63 | after Mohanram (2005, *RAST*): variability over two years, SG&A for advertising |
| `expected_investment_growth` | investment | published | +1 | 63 | Hou, Mo, Xue and Zhang (2021, *Review of Finance*) |
| `chs_distress_risk` | risk | published | -1 | 21 | after Campbell, Hilscher and Szilagyi (2008, *JF*): trailing-year profit, six of the eight variables |
| `equity_duration` | value | published | -1 | 63 | Dechow, Sloan and Soliman (2004, *RAST*); Gormsen and Lazarus (2023, *JF*) |
| `composite_debt_issuance` | issuance | published | -1 | 63 | Spiess and Affleck-Graves (1999); Lyandres, Sun and Zhang (2008, *RFS*) |
| `working_capital_accruals` | accruals | published | -1 | 63 | Sloan (1996, *TAR*); Richardson, Sloan, Soliman and Tuna (2005, *JAE*) |
| `overnight_intraday_vol_ratio` | risk | published | +1 | 63 | Bogousslavsky (2021, *JFE*); Hendershott, Livdan and Rosch (2020, *JFE*) |
| `abnormal_intraday_persistence` | momentum | published | +1 | 21 | Lou, Polk and Skouras (2019, *JFE*) |
| `downside_tail_corr` | risk | published | +1 | 63 | after Ang and Chen (2002, *JFE*); Hong, Tu and Zhou (2007, *RFS*): excess over the full-sample correlation, not over the normal value |
| `inventory_productivity` | profitability | published | +1 | 63 | Alan, Gao and Gaur (2014, *Management Science*) |
| `gross_margin_growth` | profitability | published | +1 | 63 | Abarbanell and Bushee (1997, *JAR*); Piotroski (2000, *JAR*) |
| `retained_earnings_to_market` | value | published | +1 | 63 | Ball, Gerakos, Linnainmaa and Nikolaev (2020, *JFE*) |
| `volume_weighted_momentum` | momentum | new | +1 | 21 | factorlab |
| `residual_peer_lead` | peers | new | +1 | 5 | factorlab |
| `smart_money_accumulation` | volume | new | +1 | 21 | factorlab (2026) |
| `cross_industry_network_lead` | peers | new | +1 | 5 | factorlab (2026) |
| `intraday_range_efficiency` | momentum | new | +1 | 21 | factorlab (2026) |
| `downside_liquidity_resilience` | volume | new | +1 | 21 | factorlab (2026) |
| `volatility_compressed_breakout` | momentum | new | +1 | 5 | factorlab (2026) |
| `cash_conversion_momentum` | accruals | new | +1 | 63 | factorlab (2026) |
| `margin_turnover_acceleration` | profitability | new | +1 | 63 | factorlab (2026) |
| `stakeholder_payout_yield` | issuance | new | +1 | 63 | factorlab (2026) |
| `rd_cash_self_funding` | quality | new | +1 | 63 | factorlab (2026) |
| `operating_cash_roic_momentum` | profitability | new | +1 | 63 | factorlab (2026) |
| `balance_sheet_runway_delta` | quality | new | +1 | 63 | factorlab (2026) |
| `confirmed_momentum` | momentum | new | +1 | 21 | factorlab (2026), after Novy-Marx (2015) |
| `low_volume_reversal` | reversal | new | -1 | 5 | factorlab (2026), after Llorente, Michaely, Saar and Wang (2002) |
| `drawdown_recovery` | momentum | new | +1 | 21 | factorlab (2026), after Grinblatt and Han (2005) |
| `crowding_adjusted_momentum` | momentum | new | +1 | 21 | factorlab (2026), after Lou and Polk (2022) |
| `cash_backed_value` | value | new | +1 | 63 | factorlab (2026), after Sloan (1996) |
| `earnings_stability_ratio` | quality | new | +1 | 63 | factorlab (2026) |
| `earnings_reaction_intraday` | earnings | new | +1 | 21 | factorlab |
| `earnings_reaction_gap` | earnings | new | +1 | 21 | factorlab |
| `filing_tag_change` | filings | new | -1 | 63 | factorlab, after Cohen, Malloy and Nguyen (2020) |
| `filing_restatement_share` | filings | new | -1 | 63 | factorlab |
| `filing_delay_change` | filings | new | -1 | 63 | factorlab |
| `filing_benford_deviation` | filings | new | -1 | 63 | factorlab, after Amiram, Bozanic and Rouen (2015) |
| `sec_red_flags` | filings | new | -1 | 63 | factorlab |
| `salience_filtered_momentum` | momentum | new | +1 | 21 | factorlab (2026), after Cosemans and Frehen (2021) |
| `panic_hedged_momentum` | momentum | new | +1 | 21 | factorlab (2026), after Daniel and Moskowitz (2016) |
| `peer_overnight_intraday_divergence` | peers | new | -1 | 5 | factorlab (2026), after Wang (2025) |
| `delayed_information_drift` | momentum | new | +1 | 21 | factorlab (2026), after Hou and Moskowitz (2005) |
| `clientele_confirmed_value` | value | new | +1 | 21 | factorlab (2026), after Lou, Polk and Skouras (2019) |
| `margin_stability_moat` | quality | new | +1 | 63 | factorlab (2026), after Novy-Marx (2013) |
| `self_funded_growth_efficiency` | investment | new | +1 | 63 | factorlab (2026), after Cooper, Gulen and Schill (2008) |
| `post_earnings_conviction_drift` | earnings | new | +1 | 21 | factorlab (2026), after Brandt et al. (2008) |
| `liquidity_confirmed_breakout` | momentum | new | +1 | 21 | factorlab (2026), after Bhootra and Hur (2013) and Abdi and Ranaldo (2017) |
| `elastic_inventory_momentum` | profitability | new | +1 | 63 | factorlab (2026), after Alan, Gao and Gaur (2014) |

### The thirty-six new factors

They are hypotheses, written down with their direction before the first test.

- `volume_weighted_momentum`: twelve-month momentum with each day's return weighted by that day's traded value, minus plain momentum. A return made on heavy volume should carry information and persist; one made on thin volume should fade.
- `residual_peer_lead`: the recent return of the stocks a company moves with *after* its industry is taken out, minus its own. News that reached the peers first.
- `smart_money_accumulation`: volume-confirmed intraday accumulation minus retail overnight gap chasing over 63 sessions (`(sum(clip(DV_t / mean(DV_{t-63..t-1}), 0.25, 4.0) * r_intraday) - 0.5 * sum(r_overnight)) / (sqrt(63) * vol_63)`). Institutional execution concentrates during continuous trading hours on elevated relative dollar volume, whereas retail attention chases opening gaps.
- `cross_industry_network_lead`: positive-correlation-weighted 10-day return of each stock's 10 most correlated individual peers *outside* its own industry (estimated on trailing 252-day returns every 21 bars) minus `0.5 * own_10d_return`, capturing supply-chain and cross-industry diffusion before a stock's own industry adjusts.
- `intraday_range_efficiency`: signed 21-bar open-to-close cumulative log return divided by cumulative high-to-low intraday log range (`sum(log(C/O)) / sum(log(H/L))`, dividend/split-adjustment consistent across O/H/L/C). Clean daytime advances near session highs with minimal intraday whipsaw indicate persistent institutional demand.
- `downside_liquidity_resilience`: asymmetric 63-bar Kyle's-lambda price-impact log ratio `log(mean(|r|/DV | r > 0) / mean(|r|/DV | r < 0))`. Stocks where down days absorb heavy volume per unit move while up days lift easily on thin supply exhibit patient limit-buy accumulation.
- `volatility_compressed_breakout`: relative position in the 63-bar high-low channel multiplied by strictly positive Parkinson range-volatility compression `clip(sigma_PK(126) / sigma_PK(21), 0.25, 3.0)`, rewarding breakouts emerging from multi-month volatility contraction over high-volatility exhaustion spikes.
- `cash_conversion_momentum`: year-over-year acceleration in earnings cash conversion, `Delta((operating_cash_flow - net_income) / total_assets)`, isolating working-capital inflection points where accounting earnings begin converting into realized cash.
- `margin_turnover_acceleration`: equal-weighted cross-sectional z-score composite of 1-year operating margin expansion `Delta(OperatingProfit / Revenue)` and 1-year asset turnover expansion `Delta(Revenue / Assets)` (financials excluded), identifying simultaneous pricing power and asset efficiency gains.
- `stakeholder_payout_yield`: total claim-holder cash return yield combining trailing 252-bar corporate-action dividend yield (or `dividends_paid / mkt_cap`) minus 1-year split-adjusted log share issuance minus 1-year net debt expansion `Delta(Debt - Cash) / mkt_cap`, designed to work uniformly across US quarterly and European semi-annual IFRS reporters.
- `rd_cash_self_funding`: internally cash-funded R&D and organic surplus FCF over total assets `(min(RD, max(OCF, 0)) + 0.5 * max(OCF - CapEx - min(RD, max(OCF, 0)), 0)) / TotalAssets` (financials excluded), separating self-financing R&D compounders from dilutive cash-burning issuers.
- `operating_cash_roic_momentum`: equal-weighted cross-sectional z-score composite of Cash Return on Invested Capital `(OCF - maint_reinv) / max(BookEquity + Debt - Cash, 0.25 * Assets)` and its 1-year expansion `Delta(CashROIC)` (financials excluded).
- `balance_sheet_runway_delta`: equal-weighted cross-sectional z-score composite of 1-year net-cash-to-assets expansion `Delta((Cash - Debt) / Assets)` and 1-year current-ratio (or equity-ratio) expansion (financials excluded).
- `confirmed_momentum`: monotone signed conjunction `min(max(r_p, 0), max(r_f, 0)) - min(max(-r_p, 0), max(-r_f, 0))` of centred cross-sectional 12-1 month price-momentum rank `r_p` and 1-year ROA expansion rank `r_f = rank(Delta(NI / TA))` (after Novy-Marx 2015), scoring positive only when price trends are backed by improving profitability and zero when price and fundamentals disagree.
- `low_volume_reversal`: 5-bar volatility-standardized log return divided by `sqrt(clip(DV_5 / DV_63_prior, 0.25, 4.0))` with direction `-1` (after Llorente, Michaely, Saar and Wang 2002), distinguishing uninformed thin-volume price dislocations that mean-revert from heavy-volume informed moves.
- `drawdown_recovery`: recovered share `(dd_t - worst_126) / max(-worst_126, 0.10)` of a stock's deepest recent 252-day drawdown (after Grinblatt and Han 2005), capturing absorption of disposition-effect overhang once a deep sell-off begins to turn.
- `crowding_adjusted_momentum`: cross-sectional 12-1 month momentum z-score multiplied by `(1 - 2u)` where `u` is the percentile rank of 126-day share-turnover growth over its prior 252-day baseline (after Lou and Polk 2022), staying long uncrowded trends while flipping away from crowded arbitrage trades.
- `cash_backed_value`: cross-sectional z-score of conservative cash-backed earnings yield `min(NI, OCF) / MarketCap` minus `0.5 * z(|NI - OCF| / TotalAssets)` (after Sloan 1996), filtering accrual-inflated value traps out of earnings yield.
- `earnings_stability_ratio`: profitability Sharpe ratio `mean(NI / TA) / max(std(NI / TA), 0.005)` across up to 12 trailing quarterly point-in-time snapshots, rewarding durable compounding moats over volatile cyclical earnings.
- `earnings_reaction_intraday` and `earnings_reaction_gap`: the reaction day of an earnings release split in two. Most releases come out while the market is closed, so the opening gap is the first reading; the open-to-close return is the second opinion, formed after the call.
- `filing_tag_change`, `filing_restatement_share`, `filing_delay_change`, `filing_benford_deviation`: "Lazy Prices" (Cohen, Malloy and Nguyen 2020) asked whether a change in the *text* of an annual report predicts returns. Since 2009 every figure is also filed as a tagged XBRL fact, so the same question can be asked of the *numbers* without downloading a document: how much the set of reported concepts changed against the same report a year before, how many earlier figures were restated, whether the report came later than last year, and how far the first digits of the amounts are from Benford's law.
- `sec_red_flags`: filings that signal trouble in the last year: 8-K items 2.05 (restructuring), 2.06 (impairment), 3.01 (delisting notice), 4.01 (auditor change), 4.02 (statements not to be relied on) and notices of late reports.
- `salience_filtered_momentum`: monotone signed conjunction of 12-1 month momentum rank and `-rank(salience_theory)` (after Cosemans and Frehen 2021 and Da, Gurun and Warachka 2014), isolating quiet compounders whose advances arrived without salient market-relative outlier spikes.
- `panic_hedged_momentum`: crash-convexity-hedged momentum interacting standardized 12-1 month momentum `z_m` with `(1 - 2 u_up)` (where `u_up` is the percentile rank of upside `realized_semibeta`) plus a causal bear-market short-squeeze shield on high-semibeta losers (after Daniel and Moskowitz 2016).
- `peer_overnight_intraday_divergence`: 10-bar sector-wide retail overnight hype minus daytime institutional distribution `0.5 * (night_own + night_peers) - 0.5 * (day_own + day_peers)` with `sign = -1` (after Lou, Polk and Skouras 2019 and Wang 2025).
- `delayed_information_drift`: 63-to-5 bar return drift amplified by Hou-Moskowitz `price_delay` rank and low `market_correlation` rank, capturing slow multi-month news diffusion in neglected low-synchronicity stocks.
- `clientele_confirmed_value`: monotone signed conjunction of `intangible_value` rank and 63-bar daytime-minus-half-overnight institutional flow rank, filtering out cheap stocks undergoing daytime institutional liquidation.
- `margin_stability_moat`: equal-weighted cross-sectional z-score composite of low 12-quarter gross-margin dispersion `-log(std(GP / Sales) + 0.005)` and 1-year gross-margin expansion `Delta(GP / Sales)` (financials excluded).
- `self_funded_growth_efficiency`: capital-light organic scale efficiency `0.5 * (z(sales_growth) - z(asset_growth)) + 0.5 * z(OCF / TA)` (financials excluded), rewarding top-line growth that outpaces balance-sheet expansion and converts into operating cash flow.
- `post_earnings_conviction_drift`: post-release institutional follow-through on sessions `t+1 .. t+3` (`known_after=3`, disjoint from reaction-day gap/intraday), summing market-adjusted daytime returns weighted by `sqrt(clip(DV / DV_usual, 0.5, 4.0))`.
- `liquidity_confirmed_breakout`: 52-week-high proximity and recency amplified by trailing 21-vs-126-day Abdi-Ranaldo effective spread compression and dollar-volume expansion (after George and Hwang 2004, Bhootra and Hur 2013, and Abdi and Ranaldo 2017), isolating breakouts backed by improving market-maker liquidity.
- `elastic_inventory_momentum`: demand-pulled inventory velocity confirmed by gross-margin expansion `0.5 * (z_inv + z_gm) + 0.5 * conj(z_inv, z_gm)` (financials excluded, after Alan, Gao and Gaur 2014 and Abarbanell and Bushee 1997), distinguishing genuine customer sell-through from margin-destroying clearance sales.

### Earnings dates and filing columns from the SEC, free

```python
from factorlab.data.sources import EdgarClient
from factorlab.factors.library.equity import sec_filing_panel

client = EdgarClient()                                    # SEC_USER_AGENT, or user_agent="..."
client.filings("0000320193", forms=["8-K"], start="2024-01-01")   # what was filed, and when it became public
columns = sec_filing_panel(client, {"AAPL": "0000320193", "XOM": ["0000034088", "0001999999"]}, sessions)
panel = panel.join(columns)
```

`EdgarClient.filings` returns every filing of a company with its acceptance time in US Eastern time. An 8-K with item 2.02 is an earnings release, which gives a free, point-in-time earnings calendar: a release accepted before 16:00 can be traded that day, a later one on the next session (`earnings_announcement_flags`). `sec_filing_panel` builds the six columns the catalogue reads (`SEC_PANEL_COLUMNS`) for a whole universe; a company the SEC has nothing for gets missing values, not zeros.

`EXTENDED_CONCEPTS` adds 17 fundamentals to the 19 of `DEFAULT_CONCEPTS` (inventory, receivables, payables, net property, goodwill, intangibles, short-term debt, deferred revenue, retained earnings, interest expense, income tax, depreciation, buybacks, stock issued, debt issued and repaid, stock compensation). They are available by name in `EdgarClient.fundamentals(fields=[...])`; the default set does not change.

### Three things company-tagged statements get wrong

Fundamentals from the SEC are tagged by the companies themselves, not standardized by a vendor. Three consequences were found by checking factor values of known companies and are handled in the library:

- **Incomplete cost lines.** A health insurer tags as cost of revenue the cost of its products, not its medical claims; a freight broker leaves out purchased transportation. Revenue minus that cost is then most of the revenue. `gross_profitability` is left missing where the costs that appear nowhere exceed half of revenue, and `operating_profitability` is computed from the reported operating income (plus depreciation and research), which is what the vendor-based definition of the paper amounts to; the line-by-line form is used only where no operating income is reported. On the S&P 500 the two forms differ by more than a quarter of revenue on 4.6% of non-financial stock-days.
- **Financial companies.** Gross profit, operating profit and operating leverage are left missing for SIC codes 6000 to 6999 (or an industry called `Money` or `Financials`), as in the papers that proposed them.
- **Lines that drop out.** An optional line (long-term debt, the current portion of debt, property and equipment) is absent from the data when the company stops using the tag the library reads or when its last value is older than the staleness limit. In a level a missing line counts as zero. In a change over the year that reading made the debt of a company with unchanged figures fall by nine tenths and return a year later. Net borrowing from the cash-flow statement tells which reading is right (65,000 stock-days of the S&P 500 on which one of the two debt lines is missing at one end of the year): where long-term debt vanishes, counting it as zero is off by 7.1% of assets at the median and correlates -0.33 with net borrowing; where it appears for the first time, zero before is right (correlation 0.77). The factors of change over a year therefore read the two ends together. A line that is reported, or has been missing for at most two years, stands at its last report. A line missing for longer is left out of both ends, so it is neither read as repaid nor kept in the level at an amount last seen years ago. A line that stands now and did not a year ago was zero then. The median error is 1.8% of assets, against 2.2% with zeros and 1.25% where nothing is missing. Because of the limit a value reads the last three years of the panel only (756 bars): a panel that starts later gives the same values from three years after its start, which is what lets the daily run and the research panel agree. The rule has three limits. A line that was repaid in full and then left out of the filings is not read as repaid; a line reported at zero is. On the first bar past the two years the factor steps to its reading without the line, with no filing behind the step. And a line that returns after more than two years (one closing hole in six of long-term debt, one in four of the current portion) reads as raised on the bars whose year ago falls where it was left out, from three years after it vanished to a year after its return.

## 2. The test

```python
from factorlab.research import TrialRegistry, evaluate_factor_zoo

registry = TrialRegistry("research/trials")              # keep one per research project
result = evaluate_factor_zoo(
    factors, panel["ret"], universe=panel["in_universe"], cost_bps=costs, borrow_bps=30.0,
    start="2016-01-04", periods={"calm": ("2016-01-04", "2020-02-19"), "crash": ("2020-02-20", "2020-04-30")},
    controls=["size", "market_beta", "momentum", "book_to_price"], market=market_return, registry=registry)
result.table          # one row per factor, best net Sharpe ratio first
result.by_period      # net Sharpe ratio in each period
result.holding()      # the names with the verdict "holds"
```

What it does, for every column of `factors`:

1. **Trades it.** Top fifth minus bottom fifth of the universe, equally weighted (rank weights for scores with many ties), positions taken `lag=1` bar after the factor is observed and held for the catalogue's holding period in overlapping cohorts. Costs are charged on every trade, per stock and day when `cost_bps` is a Series, and a borrow fee on the short side. Days before a factor has values count as a return of zero, so every factor is judged on the same dates.
2. **Logs it** to the `TrialRegistry`, with its parameters. Running the same thing again is not a new trial; a changed definition or holding period is.
3. **Judges it against everything in the registry.** The one-sided p-values come from a stationary block bootstrap of all trials together (`romano_wolf_stepdown`). `q_bhy` is the Benjamini-Yekutieli false discovery rate, valid under any dependence between the trials; `p_romano_wolf` controls the chance of a single false positive; `dsr` is the deflated Sharpe ratio.
4. **Asks what it adds.** `alpha_t` is the t-statistic of the intercept when the factor's net return is regressed on the market and on the gross returns of the `controls` (the textbook styles).

| Verdict | Meaning |
| :--- | :--- |
| `holds` | net return positive, `q_bhy` at or below `fdr` (10%), and `alpha_t` of at least 2 |
| `holds, explained by the controls` | the same without the alpha |
| `significant alone, not after correction` | net t-statistic of at least 2, which one test in twenty reaches by luck |
| `positive, not significant` | net return above zero |
| `fails` | net return at or below zero |

**The size of the bootstrap matters.** A bootstrap p-value cannot be smaller than `1 / (n_boot + 1)`, and the q-value of the best factor is that p-value times `m (1 + 1/2 + ... + 1/m)`. With 60 trials and 500 draws the smallest possible q-value is 0.56: no factor could ever be reported as holding, however strong. `evaluate_factor_zoo` sizes the bootstrap from the number of trials (`bootstrap_draws`) and warns when a value given by hand makes the verdict unreachable.

## 3. Combinations

`factorlab.research.factor_combination`. Each function returns a factor like any other, so a combination goes through the same test as its parts and counts as a trial.

| Function | What it does | Estimated |
| :--- | :--- | :--- |
| `equal_weight_composite` | average of the factors' ranks, each in its expected direction | nothing |
| `factor_momentum_composite` | each factor signed by its own long-short return over the past year (Ehsani and Linnainmaa 2022) | the signs, from past returns |
| `walk_forward_combination` | ridge regression of the future return rank on the factor ranks, or any scikit-learn regressor, refitted through time | the model, on days whose outcome was fully known before the refit |
| `cost_aware_ridge_combination` | pooled ridge regression of the future return rank on the factor ranks with three additions: a penalty on the change of the scores weighted by the trading cost, shrinkage towards the published signs, and a tilt towards the principal components of the factors that did well. It solves `(G_t + lambda_t I + tau_tc Omega_{Delta Z, t}) beta_t = (1 - a_p - a_m) m_t + a_p G_t (b_+ s) + a_m G_t beta_{pc, t}` across all `T x N` stock-days. It was called `cost_aware_sdf_combination` (that name still works), but it regresses ranks: a factor with seven times the volatility gets a relative weight of about 0.7, where the stochastic discount factor of Kozak, Nagel and Santosh (2020) gives 0.025 | Gram `G_t`, the trade matrix `Omega_{Delta Z, t}`, the prior `b_+` and the principal-component momentum `beta_{pc, t}`, from running sums |
| `random_feature_ridge_combination` | the same regression on random Fourier features (`cos`, `sin`) of the factor ranks, after Didisheim, Ke, Kelly and Malamud (2024). It was called `nonlinear_rff_sdf_combination` (that name still works). One draw of features is noisy (scores of two seeds are 0.61 to 0.75 rank-correlated at 132 factors); `n_draws` averages several. With 132 factors the score is 0.975 rank-correlated with its linear part | the Gram matrix of the features and their trade matrix, from running sums |
| `principal_portfolios` | Kelly, Malamud and Pedersen (2023): the whole matrix of which signal predicts which asset, traded through its singular vectors | the prediction matrix, on a rolling window of the past |

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from factorlab.research import (cost_aware_ridge_combination, principal_portfolios,
                                random_feature_ridge_combination, walk_forward_combination)

ridge, weights = walk_forward_combination(factors, panel["ret"], horizon=21, universe=panel["in_universe"],
                                          min_train=504, refit_every=21, return_weights=True)
cost_ridge, cost_w = cost_aware_ridge_combination(factors, panel["ret"], horizon=21, cost_bps=one_way_bps,
                                                  signs=signs, universe=panel["in_universe"],
                                                  min_train=504, refit_every=21, lag=1, return_weights=True)
rff_ridge = random_feature_ridge_combination(factors, panel["ret"], horizon=21, cost_bps=one_way_bps,
                                             n_rff=64, n_draws=5, universe=panel["in_universe"],
                                             min_train=504, refit_every=21, lag=1)
trees = walk_forward_combination(factors, panel["ret"], horizon=21, refit_every=252, train_step=5,
                                 estimator=HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05))
positions = principal_portfolios(industry_momentum, industry_returns, horizon=21, window=756)   # dates x industries
```

`walk_forward_combination(..., target=labels)` trains on a label of your own instead of the return rank. `hedged_labels` makes one with market and beta taken out, and `evaluate_factor_zoo(..., risk_model=model)` tests every factor through a hedged portfolio at constant forecast risk instead of the quintile spread; with `holding_bars=1, trade_rate=0.05` either portfolio trades a share of the gap every day instead of holding cohorts. [Teach the model what the portfolio earns](hedged_learning.md) shows what each of the two is worth.

At a refit on day `t` the model sees only days `d` with `d + horizon + embargo <= t`. The tests change the future and compare the past for every method, and check the ridge against least squares on exactly the days it is allowed to use.

## 4. The S&P 500, 2016 to 2026

```bash
python examples/equity_factor_zoo_real_prices.py              # first run downloads for about 15 minutes
python examples/equity_factor_zoo_real_prices.py --offline    # simulated market with one planted effect
```

The run of 14 December 2026 (prices to 11 December 2026):

| Setting | Value |
| :--- | :--- |
| Universe | S&P 500 members on each day, departed companies included (732 tickers, about 490 a day) |
| Test window | 4 January 2016 to 11 December 2026: 2,752 days, 10.9 years; prices from 2013 feed the look-back windows |
| Portfolio | top fifth minus bottom fifth, equal weights, traded one bar after the factor is seen |
| One-way cost | commission 1 bp plus half a spread: median 2.7 bp, 5.0 bp at the 95th percentile; short side pays 30 bp a year |
| Trials in the registry | 78 (65 candidates, 13 logged twice, see "Checks"), about 36 effectively independent |
| Best Sharpe ratio expected from that many trials with no skill | 0.64 |
| Sharpe ratio needed for a t-statistic of 3 in 10.9 years | 0.91 |

### Verdicts

| Verdict | Candidates | Of which |
| :--- | ---: | :--- |
| holds | 0 | |
| holds, explained by the controls | 0 | |
| significant alone, not after correction | 1 | `rd_to_market` |
| positive, not significant | 19 | 14 published, 4 new, 1 style |
| fails (net return at or below zero) | 45 | 27 published, 11 new, 7 style |

The median candidate has a Sharpe ratio of -0.03 before costs and -0.11 after. That is the result of Chen and Welch (2026) on a different sample: after 2005 and outside the smallest companies, the median published anomaly earns about nothing.

### The twenty with a positive net return

Returns in percent a year. "Alpha t" is against the market and the eight styles. "Break-even" is the one-way cost at which the net return is zero.

| Candidate | Origin | Gross | Net | Net Sharpe | t | Alpha t | Turnover a year | Break-even (bp) | Romano-Wolf p | Positive periods |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rd_to_market` | published | 9.9 | 9.3 | 0.77 | 2.7 | 2.1 | 8.0x | 123 | 0.16 | 6/7 |
| `net_operating_assets` | published | 4.0 | 3.4 | 0.37 | 1.2 | 1.6 | 8.3x | 48 | 0.97 | 6/7 |
| `accruals` | published | 3.2 | 2.5 | 0.33 | 1.2 | 1.0 | 10.2x | 31 | 0.99 | 5/7 |
| `net_payout_yield` | published | 4.8 | 4.2 | 0.31 | 1.1 | 2.8 | 9.7x | 50 | 0.99 | 5/7 |
| `combo_boosted_trees` | new | 4.3 | 3.2 | 0.26 | 0.9 | 0.7 | 26.4x | 16 | 1.00 | 5/7 |
| `cash_operating_profitability` | published | 3.3 | 2.7 | 0.23 | 0.8 | 0.6 | 9.3x | 36 | 1.00 | 4/7 |
| `cash_flow_yield` | published | 4.0 | 3.3 | 0.21 | 0.7 | 2.9 | 10.2x | 39 | 1.00 | 5/7 |
| `industry_relative_reversal` | published | 5.6 | 2.7 | 0.18 | 0.7 | -1.9 | 80.8x | 7 | 1.00 | 3/7 |
| `operating_profitability` | published | 2.8 | 2.2 | 0.18 | 0.6 | 0.2 | 8.9x | 32 | 1.00 | 4/7 |
| `combo_post2005_survivors` | new | 2.7 | 1.9 | 0.17 | 0.6 | 0.3 | 15.6x | 17 | 1.00 | 4/7 |
| `sales_to_price` | published | 2.9 | 2.3 | 0.15 | 0.5 | 2.0 | 8.9x | 32 | 1.00 | 3/7 |
| `short_term_reversal` | style | 5.6 | 2.7 | 0.15 | 0.6 | -0.2 | 82.0x | 7 | 1.00 | 4/7 |
| `quality` | published | 2.1 | 1.5 | 0.15 | 0.5 | -0.1 | 9.7x | 22 | 1.00 | 6/7 |
| `operating_leverage` | published | 1.7 | 1.1 | 0.13 | 0.4 | 0.6 | 7.8x | 21 | 1.00 | 3/7 |
| `net_stock_issuance` | published | 1.8 | 1.2 | 0.12 | 0.4 | 1.4 | 9.5x | 19 | 1.00 | 4/7 |
| `pairs_return_divergence` | published | 2.7 | 1.1 | 0.11 | 0.4 | -0.5 | 40.1x | 7 | 1.00 | 3/7 |
| `residual_peer_lead` | new | 6.0 | 0.7 | 0.10 | 0.3 | -0.5 | 159.6x | 4 | 1.00 | 3/7 |
| `net_external_financing` | published | 1.2 | 0.6 | 0.09 | 0.3 | 0.4 | 9.4x | 13 | 1.00 | 5/7 |
| `free_cash_flow_yield` | published | 1.4 | 0.7 | 0.06 | 0.2 | 1.2 | 9.7x | 14 | 1.00 | 4/7 |
| `volume_weighted_momentum` | new | 1.1 | 0.3 | 0.03 | 0.1 | -0.1 | 15.5x | 7 | 1.00 | 3/7 |

Every Benjamini-Yekutieli q-value is 1.00. The example prints all 65 rows.

### What the numbers say

- **Research spending over market value** is the only candidate above the Sharpe ratio that luck alone explains (0.77 against 0.64), with a deflated Sharpe ratio of 0.66 and a positive return in six of seven periods (not in 2022). It needs R&D to be reported, which 196 of about 500 members do, so each side holds about 40 names. It is also among the few anomalies Chen and Welch found alive after 2005. One survivor among 65 at these odds is a lead to follow forward, not a discovery.
- **Momentum, value, size, low risk**: nothing. Twelve-month momentum lost 1.1% a year before costs, book-to-price 0.3%. Low beta and low volatility lost 4% to 9% a year, because a long-short portfolio with equal dollars on each side is short the market's beta in a decade when the market rose.
- **Fast signals do not pay their way.** One-week reversal earns 5.6% a year before costs and 2.7% after, turning its book over 82 times; its break-even cost is 7 bp per trade.
- **The nine new factors**: two have a positive net return (`residual_peer_lead` 0.7% a year, `volume_weighted_momentum` 0.3%). `residual_peer_lead` does predict next week's return (rank correlation 0.011, t-statistic 4.3), but the 6.0% it earns before costs needs 160 turnovers a year. The four filing measures, the red-flag count and the two halves of the earnings reaction are flat or negative. In companies this large and this closely followed, how the tagged numbers of a report change carries no information the price does not already have.
- **The combinations**: boosted trees come fifth (Sharpe 0.26), the literature's eight survivors tenth (0.17). The equal-weight average of the 42 published factors, the ridge regression, factor momentum and the principal portfolios of industry momentum all lose money. Averaging 42 signals whose median return is zero gives zero; learning weights from eleven years in which no weight was stable gives noise. Factor momentum agreed with a factor's published direction on 54% of the factor-days, a coin flip.

### Net Sharpe ratio by period

| Candidate | 2016-Feb 2020 | Covid crash | May 2020-2021 | 2022 | 2023-Mar 2025 | Tariff shock | Jun 2025 on |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rd_to_market` | 0.64 | 0.89 | 1.75 | -0.49 | 0.32 | 0.59 | 1.64 |
| `net_operating_assets` | 0.18 | -2.10 | 0.80 | 0.94 | 0.33 | 4.08 | 0.09 |
| `accruals` | 0.22 | 0.86 | 0.61 | 0.96 | -0.04 | -0.96 | 0.25 |
| `net_payout_yield` | 0.18 | -2.13 | 0.73 | 1.30 | 0.41 | -3.82 | 0.31 |
| `combo_boosted_trees` | 0.53 | 2.76 | 0.56 | -1.08 | 0.06 | 3.75 | -0.01 |
| `cash_operating_profitability` | 0.41 | 3.04 | -0.05 | -0.69 | 0.84 | 1.63 | -0.51 |
| `operating_profitability` | 0.46 | 3.41 | -0.04 | -0.76 | 0.56 | 1.46 | -0.70 |
| `sales_to_price` | -0.17 | -2.19 | 0.45 | 1.54 | -0.25 | -4.36 | 0.76 |
| `short_term_reversal` | 0.75 | -0.73 | 0.35 | 0.19 | -0.15 | 0.06 | -0.12 |

The Covid crash (49 days) and the tariff shock of April and May 2025 (42 days) are short: a Sharpe ratio of 3 there is a few percent. The pattern is the familiar one: profitability pays in a crash and value loses, 2022 is the reverse.

### The run of 23 December 2026: 132 factors and 8 combinations

The catalogue grew from 59 to 132 factors and the combinations from 6 to 8 after the run above. This is the same test on the same prices and the same window with every candidate of this release (a registry of its own). It was repeated twice on 25 December: after `trend_factor` was redefined (a regression on every bar, section 1), and after eight statement factors of change over a year were corrected for lines that drop out of the data (section 1). It was repeated once more on 26 December, after the market values had been corrected for the spin-offs that Yahoo lists as share splits (`docs/free_data_layer.md`). The fifth run, the same day, also corrects the share counts that were filed after a split and had been multiplied by it a second time (eight companies, `docs/free_data_layer.md`). The figures below are those of the fifth run. The same factors are significant alone and the twelve best are the same in all five runs. The first repeat moved `trend_factor` and the combinations that read it. The second moved none of the eight corrected factors by more than 0.03 in net Sharpe ratio (`stakeholder_payout_yield` from 0.26 to 0.28, `beneish_m_score` from 0.26 to 0.23) and boosted trees from 0.22 to 0.19. The third moved no factor by more than 0.01 except two that are built on share issuance and had read a spin-off as a buyback for a year: `net_stock_issuance` goes from 0.12 to 0.07 and `stakeholder_payout_yield` from 0.28 to 0.25. `clientele_confirmed_value` goes from +0.01% to -0.03% a year, so 43 candidates and no longer 44 are positive without being significant. Of the combinations, `principal_industry_momentum` moves from -0.55 to -0.44 and boosted trees from 0.19 to 0.23. The fourth repeat changes no verdict. It moves no factor by more than 0.01 except `industry_momentum_1m` (by 0.03) and `stakeholder_payout_yield` (from 0.25 to 0.23), and boosted trees go from 0.23 to 0.18.

| Setting | Value |
| :--- | :--- |
| Trials in the registry | 140 (132 factors, 8 combinations), about 64 effectively independent |
| Best Sharpe ratio expected from that many trials with no skill | 0.71 |
| Probability of backtest overfitting | 0.24 |
| Time and memory | 28 minutes with two threads (factors 97 seconds, combinations 5 minutes, test 21 minutes), peak 9.8 GB |

| Verdict | Candidates | Of which |
| :--- | ---: | :--- |
| holds | 0 | |
| holds, explained by the controls | 0 | |
| significant alone, not after correction | 2 | `rd_to_market`, `overnight_intraday_vol_ratio` |
| positive, not significant | 43 | 31 published, 11 new, 1 style |
| fails (net return at or below zero) | 95 | 55 published, 33 new, 7 style |

The median candidate has a Sharpe ratio of -0.01 before costs and -0.10 after. The twelve with the highest net Sharpe ratio:

| Candidate | Origin | Gross | Net | Net Sharpe | t | Alpha t | Turnover a year | Break-even (bp) | Romano-Wolf p | Positive periods |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rd_to_market` | published | 9.8 | 9.3 | 0.77 | 2.7 | 2.1 | 8.0x | 123 | 0.25 | 6/7 |
| `overnight_intraday_vol_ratio` | published | 8.4 | 7.7 | 0.65 | 2.3 | 2.9 | 13.6x | 62 | 0.55 | 6/7 |
| `tangibility` | published | 4.4 | 3.8 | 0.45 | 1.5 | 1.4 | 8.5x | 52 | 0.96 | 4/7 |
| `net_operating_assets` | published | 4.0 | 3.4 | 0.37 | 1.2 | 1.6 | 8.3x | 48 | 1.00 | 6/7 |
| `cash_to_assets` | published | 5.2 | 4.6 | 0.36 | 1.3 | 0.2 | 9.2x | 57 | 1.00 | 6/7 |
| `day_night_beta_spread` | published | 6.2 | 5.5 | 0.35 | 1.2 | 1.7 | 10.9x | 57 | 1.00 | 5/7 |
| `rd_cash_self_funding` | new | 5.0 | 4.4 | 0.34 | 1.2 | 1.1 | 9.3x | 54 | 1.00 | 5/7 |
| `accruals` | published | 3.2 | 2.5 | 0.33 | 1.2 | 1.0 | 10.2x | 31 | 1.00 | 5/7 |
| `cash_conversion_momentum` | new | 2.6 | 1.9 | 0.33 | 1.1 | 1.3 | 11.4x | 23 | 1.00 | 4/7 |
| `abdi_ranaldo_spread` | published | 6.0 | 5.3 | 0.31 | 1.1 | -0.5 | 13.8x | 44 | 1.00 | 5/7 |
| `coskewness` | published | 3.2 | 2.6 | 0.28 | 1.0 | 1.5 | 11.8x | 28 | 1.00 | 4/7 |
| `net_payout_yield` | published | 4.4 | 3.8 | 0.28 | 1.0 | 2.6 | 9.7x | 46 | 1.00 | 5/7 |

By the date a candidate entered the library:

| Group | Candidates | Median Sharpe before costs | Median net Sharpe | Positive net return | Best (net Sharpe) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Factors of the run of 14 December | 59 | -0.03 | -0.11 | 18 | `rd_to_market` (0.77) |
| Factors added on 15 December | 26 | 0.01 | -0.13 | 9 | `rd_cash_self_funding` (0.34) |
| Factors added on 21 and 22 December | 47 | 0.01 | -0.08 | 15 | `overnight_intraday_vol_ratio` (0.65) |

The eight combinations:

| Combination | Gross | Net | Net Sharpe | t | Alpha t | Turnover a year | Rank of 140 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `combo_boosted_trees` | 3.4 | 2.3 | 0.18 | 0.6 | 0.1 | 25.7x | 19 |
| `combo_post2005_survivors` | 2.5 | 1.7 | 0.15 | 0.5 | 0.1 | 15.6x | 25 |
| `combo_equal_weight` | 1.7 | 0.7 | 0.06 | 0.2 | 2.2 | 21.6x | 40 |
| `combo_ridge` | -0.6 | -1.7 | -0.14 | -0.5 | -1.7 | 26.2x | 80 |
| `combo_cost_aware_sdf` | -2.3 | -3.4 | -0.24 | -0.9 | -2.1 | 24.6x | 103 |
| `combo_nonlinear_rff_sdf` | -2.7 | -3.7 | -0.26 | -1.0 | -2.9 | 23.1x | 107 |
| `combo_factor_momentum` | -5.2 | -6.3 | -0.34 | -1.2 | -1.0 | 27.0x | 121 |
| `principal_industry_momentum` | -1.2 | -2.5 | -0.42 | -1.4 | -1.7 | 32.7x | 130 |

- **`rd_to_market` is where it was** (9.3% a year net, Sharpe ratio 0.77). Its Romano-Wolf p-value goes from 0.16 to 0.25 because it now stands among 140 candidates, and its deflated Sharpe ratio from 0.66 to 0.57.
- **One of the 73 factors added since comes close**: `overnight_intraday_vol_ratio` (volatility of overnight returns over volatility of intraday returns) earns 7.7% a year net with a Sharpe ratio of 0.65, a t-statistic of 2.3, a positive return in six of seven periods and an alpha t-statistic of 2.9 against the market and the eight styles. That is below the 0.71 that luck explains among 140 trials (deflated Sharpe ratio 0.42): a second lead to follow forward, not a discovery.
- **The rest of the 73**: 23 have a positive net return and none is significant. The two bid-ask spread estimators (`abdi_ranaldo_spread`, `high_low_spread`) earn 5.3% and 3.4% a year, but their alpha against the styles is negative (t of -0.5 and -1.6): among stocks this liquid a spread estimated from daily bars ranks volatility (rank correlation 0.98 in a simulation with one true spread for all stocks). `chs_distress_risk` and `organizational_capital` are among the fifteen worst, and `trend_factor` is the second worst of the 140: it loses 8.5% a year before costs (net Sharpe ratio -0.61, alpha t-statistic -2.7) and has no positive period out of seven. With the former definition, whose values depended on the first date of the panel, it stood at -0.38.
- **The two combiners added with this release lose money before costs.** `combo_cost_aware_sdf` and `combo_nonlinear_rff_sdf` lose 2.3% and 2.7% a year gross and 3.4% and 3.7% net (ranks 103 and 107 of 140), below the ridge regression they extend (-1.7% net). The average rank of the 88 published factors, which estimates nothing, earns 0.7% (Sharpe ratio 0.06). With 132 inputs instead of 59, boosted trees go from a Sharpe ratio of 0.26 to 0.18. More inputs did not help the fitted combinations in this sample. Nor are the differences between them reliable: the new definition of one input out of 132, `trend_factor`, moved boosted trees from 0.11 to 0.22 and the ridge regression from -0.21 to -0.15 between the first two runs, and the correction of eight statement factors, which moved none of them by more than 0.03, took boosted trees to 0.19. The two corrections of the market values, which moved none of the twelve best factors by more than 0.01, took them to 0.23 and then to 0.18.
- **Factor momentum** agreed with a factor's published direction on 53% of the factor-days (54% in the first run).

| Candidate | 2016-Feb 2020 | Covid crash | May 2020-2021 | 2022 | 2023-Mar 2025 | Tariff shock | Jun 2025 on |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rd_to_market` | 0.63 | 0.88 | 1.72 | -0.49 | 0.32 | 0.59 | 1.64 |
| `overnight_intraday_vol_ratio` | 0.34 | -0.22 | 1.11 | 0.03 | 0.91 | 2.70 | 0.81 |
| `tangibility` | 0.09 | -0.76 | 1.11 | 0.73 | -0.01 | -0.08 | 1.08 |
| `combo_equal_weight` | -0.43 | 1.36 | -0.46 | 0.99 | 0.35 | -1.93 | 0.42 |
| `combo_boosted_trees` | -0.01 | 1.70 | 0.91 | -1.13 | 0.59 | 4.84 | -0.29 |
| `combo_ridge` | -0.03 | -1.88 | -0.04 | -1.50 | 0.28 | 3.48 | -0.40 |
| `combo_cost_aware_sdf` | -0.16 | -0.32 | -0.25 | -1.37 | 0.03 | 2.98 | -0.34 |
| `combo_nonlinear_rff_sdf` | -0.20 | 0.77 | -0.44 | -1.81 | 0.47 | 3.25 | -0.32 |
| `trend_factor` | -0.21 | -3.34 | -0.90 | -0.73 | -0.34 | -1.85 | -0.50 |

### Checks on the test itself

- **Against Ken French's factors** (daily long-short returns, January 2016 to October 2026): momentum 0.92, book-to-price against HML 0.82, one-week reversal against his short-term reversal 0.83, size 0.64, asset growth against CMA 0.58. Profitability correlates 0.2 to 0.4 with his large-company robust-minus-weak portfolios, which sort on profit over book equity and include banks.
- **A planted effect is found.** `--offline` simulates a market in which gross profit over assets earns a premium: the three profitability factors and the fitted combinations hold, the filing factors do not (`tests/test_equity_factor_zoo_example.py`). On pure noise the test reports nothing (`tests/test_factor_zoo.py`).
- **A data error was found after the first run and fixed.** The comparison with Ken French showed profitability out of line. Health insurers and a freight broker ranked as the most profitable companies of the index because their cost of revenue is tagged incompletely (section 1). Six factors and the combinations built on them were corrected and run again; both versions are in the registry, which is why it holds 78 trials for 65 candidates. No verdict changed.
- **The spread model is an assumption.** Spread estimators on daily bars cannot resolve spreads of one or two basis points: EDGE returns zero on 43% of S&P 500 stock-days and more than 49 bp on a quarter of them. The cost used is half a cent on the share price, or 1% of daily volatility if larger, plus 1 bp of commission. If every trade cost 10 bp, 15 of the 65 would still have a positive net return (20 do with the model) and `rd_to_market` would earn 8.8% a year.

### What the test cannot tell

- **Eleven years is short.** A factor with a true Sharpe ratio of 0.5 has a t-statistic of 1.7 in this window. "Does not hold" means "not shown here".
- **Large companies only.** Anomalies are weakest in the 500 most followed companies. The free data that makes this universe point in time (Wikipedia's change log, Tiingo for departed tickers) does not exist for small companies.
- **Dollar-neutral, not beta-neutral.** Low-risk factors are penalized by construction in a rising market. Their alpha against the market (the `alpha_t` column) is the fairer reading: 0.6 for both.
- **Small accounts.** With a few thousand dollars, a portfolio of 200 names is not feasible: minimum commissions alone would cost tens of basis points per trade. The costs here fit an account of roughly $100,000 to $1 million.
