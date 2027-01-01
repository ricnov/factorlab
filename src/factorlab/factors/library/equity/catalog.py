"""
The catalogue of equity factors: what each one is, where it comes from, and how it is meant to be traded.

The direction of the premium (``sign``) and the trading speed (``speed``) are fixed here, before any test, from
the paper that proposed the factor or, for the new ones, from the hypothesis in their docstring. A test that
tried both directions and kept the better one would have twice the trials it admits to.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from factorlab.factors.library.equity import events, fundamental, ownership, price, shorting
from factorlab.factors.library.equity._wide import PanelView

__all__ = ["EquityFactorSpec", "EQUITY_FACTORS", "HOLDING_BARS", "equity_factor_table"]

#: Bars a position is held, by trading speed: a week, a month, a quarter.
HOLDING_BARS: Dict[str, int] = {"fast": 5, "medium": 21, "slow": 63}


@dataclass(frozen=True)
class EquityFactorSpec:
    """
    One equity factor.

    Attributes
    ----------
    name : str
        Key in :data:`EQUITY_FACTORS` and default output column.
    function : callable
        ``function(view) -> dates x assets array`` of the raw characteristic.
    theme : str
        Family, for reading results side by side.
    origin : {"style", "published", "new"}
        "style": the textbook characteristics that risk models control for. "published": a factor from the
        literature. "new": designed in factorlab; no published evidence.
    sign : int
        +1 when a high value should be followed by a high return, -1 for the opposite.
    speed : {"fast", "medium", "slow"}
        How quickly the information decays; sets the holding period (:data:`HOLDING_BARS`).
    inputs : tuple of str
        Panel columns needed besides the price.
    reference : str
        Source of the definition and of the sign.
    discrete : bool
        True for scores and indicators with many ties: trade them by rank weights, not by quantiles.
    """

    name: str
    function: Callable[..., np.ndarray]
    theme: str
    origin: str
    sign: int
    speed: str
    inputs: Tuple[str, ...]
    reference: str
    discrete: bool = False

    @property
    def holding_bars(self) -> int:
        return HOLDING_BARS[self.speed]

    @property
    def description(self) -> str:
        function = self.function.func if isinstance(self.function, partial) else self.function
        return " ".join((function.__doc__ or "").split())


def _column(name: str, note: str = "") -> Callable[[PanelView], np.ndarray]:
    def read(v: PanelView) -> np.ndarray:
        return v.wide(name)
    doc = f"The panel column ``{name}`` as it stands (see :mod:`factorlab.factors.library.equity.filings`)."
    read.__doc__ = f"NEW (factorlab). {doc} {note}" if note else doc
    return read


#: The hypothesis behind the sign of ``sec_voluntary_8k_delta``, which its papers do not give.
_VOLUNTARY_8K_NOTE = (
    "The change in the number of voluntary 8-Ks (items 7.01 and 8.01) between two half-years. Sign +1: a company that "
    "tells more of its own accord is taken to have good news and to lower the uncertainty about itself. The sign came "
    "with the factor, before any test of it in this library, and was not chosen from a result; no paper was found that "
    "tests it, so its trial counts as one of a new idea."
)

_CAP = ("mkt_cap",)
_IND = ("industry",)
_OHLC = ("open",)
_VOL = ("dollar_volume", "mkt_cap")
_ANN = ("earnings_announcement",)
_FUNDS = ("fund_ownership", "fund_ownership_usual")


def _specs() -> Dict[str, EquityFactorSpec]:
    s = EquityFactorSpec
    f, p, e, sh, ow = fundamental, price, events, shorting, ownership
    items = [
        # ---- the usual styles: the controls every other factor is measured against
        s("size", p.size, "size", "style", -1, "slow", _CAP, "Banz (1981)"),
        s("market_beta", p.market_beta, "risk", "style", -1, "slow", (), "Frazzini and Pedersen (2014)"),
        s("idiosyncratic_volatility", p.idiosyncratic_volatility, "risk", "style", -1, "slow", (),
          "Ang, Hodrick, Xing and Zhang (2006)"),
        s("momentum", p.momentum, "momentum", "style", +1, "medium", (), "Jegadeesh and Titman (1993)"),
        s("short_term_reversal", p.short_term_reversal, "reversal", "style", -1, "fast", (), "Jegadeesh (1990)"),
        s("share_turnover", p.share_turnover, "volume", "style", -1, "slow", _VOL, "Datar, Naik and Radcliffe (1998)"),
        s("book_to_price", f.book_to_price, "value", "style", +1, "slow", ("book_equity", "mkt_cap"), "Fama and French (1992)"),
        s("earnings_yield", f.earnings_yield, "value", "style", +1, "slow", ("net_income", "mkt_cap"), "Basu (1977)"),
        # ---- prices and volumes, published
        s("intermediate_momentum", p.intermediate_momentum, "momentum", "published", +1, "medium", (), "Novy-Marx (2012)"),
        s("residual_momentum", p.residual_momentum, "momentum", "published", +1, "medium", (), "Blitz, Huij and Martens (2011)"),
        s("industry_momentum", p.industry_momentum, "momentum", "published", +1, "medium", _IND, "Moskowitz and Grinblatt (1999)"),
        s("industry_momentum_1m", partial(p.industry_momentum, window=21), "momentum", "published", +1, "fast", _IND,
          "Blitz, Hanauer, Honarvar, Huisman and van Vliet (2023)"),
        s("industry_relative_reversal", p.industry_relative_return, "reversal", "published", -1, "fast", _IND,
          "Da, Liu and Schaumburg (2014)"),
        s("seasonality", p.seasonality, "seasonality", "published", +1, "medium", (), "Heston and Sadka (2008)"),
        s("turnover_momentum", p.turnover_momentum, "momentum", "published", +1, "medium", _VOL, "Medhat and Schmeling (2022)"),
        s("intraday_momentum", p.intraday_momentum, "momentum", "published", +1, "medium", _OHLC,
          "Barardehi, Bogousslavsky and Muravyev (2023)"),
        s("overnight_momentum", p.overnight_momentum, "momentum", "published", -1, "medium", _OHLC,
          "Aboody, Even-Tov, Lehavy and Trueman (2018)"),
        s("tug_of_war", p.tug_of_war, "reversal", "published", +1, "medium", _OHLC, "Akbas, Boehmer, Jiang and Koch (2022)"),
        s("left_tail", p.left_tail, "risk", "published", +1, "medium", (), "Atilgan, Bali, Demirtas and Gunaydin (2020)"),
        s("market_correlation", p.market_correlation, "risk", "published", -1, "slow", (),
          "Asness, Frazzini, Gormsen and Pedersen (2020)"),
        s("abnormal_volume", p.abnormal_volume, "volume", "published", +1, "fast", ("dollar_volume",),
          "Gervais, Kaniel and Mingelgrin (2001)"),
        s("volume_variability", p.volume_variability, "volume", "published", -1, "slow", ("dollar_volume",),
          "Chordia, Subrahmanyam and Anshuman (2001)"),
        s("capital_gains_overhang", p.capital_gains_overhang, "momentum", "published", +1, "medium", _VOL, "Grinblatt and Han (2005)"),
        s("pairs_return_divergence", p.pairs_return_divergence, "peers", "published", +1, "medium", (), "Chen, Chen, Chen and Li (2019)"),
        s("similar_stock_momentum", p.similar_stock_momentum, "peers", "published", +1, "medium", _CAP, "He, Wang and Yu (2023)"),
        s("frog_in_the_pan", p.frog_in_the_pan, "momentum", "published", +1, "medium", (), "Da, Gurun and Warachka (2014)"),
        s("high_52_week", p.high_52_week, "momentum", "published", +1, "slow", (), "George and Hwang (2004)"),
        s("realized_semibeta", p.realized_semibeta, "risk", "published", -1, "slow", (),
          "Bollerslev, Patton and Quaedvlieg (2022)"),
        s("signed_jump_asymmetry", p.signed_jump_asymmetry, "risk", "published", -1, "medium", (),
          "Bollerslev, Li and Zhao (2020)"),
        s("illiquidity_shock", p.illiquidity_shock, "volume", "published", +1, "medium", ("dollar_volume",),
          "Bali, Peng, Shen and Tang (2014)"),
        s("salience_theory", p.salience_theory, "risk", "published", -1, "medium", (), "Cosemans and Frehen (2021)"),
        s("overnight_reversal_1m", p.overnight_reversal_1m, "reversal", "published", -1, "fast", _OHLC,
          "Lou, Polk and Skouras (2019)"),
        s("max_daily_return", p.max_daily_return, "risk", "published", -1, "fast", (),
          "Bali, Cakici and Whitelaw (2011)"),
        s("coskewness", p.coskewness, "risk", "published", -1, "slow", (),
          "Harvey and Siddique (2000)"),
        s("relative_downside_beta", p.relative_downside_beta, "risk", "published", +1, "slow", (),
          "Ang, Chen and Xing (2006)"),
        s("amihud_illiquidity", p.amihud_illiquidity, "volume", "published", +1, "slow", ("dollar_volume",),
          "Amihud (2002)"),
        s("echo_momentum", p.echo_momentum, "momentum", "published", +1, "medium", (),
          "Novy-Marx (2012); Goyal and Wahal (2015)"),
        # ---- prices and volumes, published (wave 3)
        s("idiosyncratic_skewness", p.idiosyncratic_skewness, "risk", "published", -1, "slow", (),
          "Boyer, Mitton and Vorkink (2010); Bali, Engle and Murray (2016)"),
        s("price_delay", p.price_delay, "risk", "published", +1, "slow", (), "Hou and Moskowitz (2005)"),
        s("high_low_spread", p.high_low_spread, "volume", "published", +1, "slow", ("high", "low"),
          "Corwin and Schultz (2012)"),
        s("trend_factor", p.trend_factor, "momentum", "published", +1, "medium", (),
          "after Han, Zhou and Zhu (2016): a regression on every bar, not one a month"),
        s("volatility_of_volatility", p.volatility_of_volatility, "risk", "published", -1, "slow", (),
          "Baltussen, van Bekkum and van der Grient (2018)"),
        s("long_term_reversal", p.long_term_reversal, "reversal", "published", -1, "slow", (),
          "De Bondt and Thaler (1985)"),
        # ---- prices and volumes, published (wave 4)
        s("peer_intraday_momentum", p.peer_intraday_momentum, "peers", "published", +1, "fast",
          ("industry", "open"), "Wang (2025)"),
        s("big_firm_industry_lead", p.big_firm_industry_lead, "peers", "published", +1, "fast",
          ("industry", "mkt_cap"), "Hou (2007)"),
        s("recency_of_52_week_high", p.recency_of_52_week_high, "momentum", "published", +1, "medium", (),
          "Bhootra and Hur (2013)"),
        s("day_night_beta_spread", p.day_night_beta_spread, "risk", "published", +1, "slow", _OHLC,
          "Hendershott, Livdan and Rosch (2020)"),
        s("tail_risk_beta", p.tail_risk_beta, "risk", "published", +1, "slow", (),
          "after Kelly and Jiang (2014): one year of daily bars, not ten years of months"),
        s("abdi_ranaldo_spread", p.abdi_ranaldo_spread, "volume", "published", +1, "slow", ("high", "low"),
          "Abdi and Ranaldo (2017)"),
        # ---- prices and volumes, published (wave 5)
        s("overnight_intraday_vol_ratio", p.overnight_intraday_vol_ratio, "risk", "published", +1, "slow",
          ("open", "high", "low"), "Bogousslavsky (2021); Hendershott, Livdan and Rosch (2020)"),
        s("abnormal_intraday_persistence", p.abnormal_intraday_persistence, "momentum", "published", +1, "medium",
          _OHLC, "Lou, Polk and Skouras (2019)"),
        s("downside_tail_corr", p.downside_tail_corr, "risk", "published", +1, "slow", (),
          "after Ang and Chen (2002); Hong, Tu and Zhou (2007): excess over the full-sample correlation, not over the normal value"),
        # ---- financial statements, published
        s("gross_profitability", f.gross_profitability, "profitability", "published", +1, "slow", ("revenue", "total_assets"),
          "Novy-Marx (2013)"),
        s("operating_profitability", f.operating_profitability, "profitability", "published", +1, "slow", ("revenue", "total_assets"),
          "Ball, Gerakos, Linnainmaa and Nikolaev (2015)"),
        s("cash_operating_profitability", f.cash_operating_profitability, "profitability", "published", +1, "slow",
          ("revenue", "total_assets"), "Ball, Gerakos, Linnainmaa and Nikolaev (2016)"),
        s("return_on_equity", f.return_on_equity, "profitability", "published", +1, "slow", ("net_income", "book_equity"),
          "Hou, Xue and Zhang (2015)"),
        s("profit_growth", f.profit_growth, "profitability", "published", +1, "slow", ("revenue", "total_assets"),
          "Jensen, Kelly and Pedersen (2023)"),
        s("quality", f.quality, "quality", "published", +1, "slow", ("revenue", "total_assets", "net_income", "book_equity"),
          "Asness, Frazzini and Pedersen (2019)"),
        s("piotroski_f", f.piotroski_f, "quality", "published", +1, "slow",
          ("net_income", "operating_cash_flow", "total_assets", "mkt_cap"), "Piotroski (2000)", True),
        s("ohlson_o_score", f.ohlson_o_score, "quality", "published", -1, "slow",
          ("total_assets", "book_equity", "net_income", "operating_cash_flow"), "Ohlson (1980); Dichev (1998)"),
        s("asset_growth", f.asset_growth, "investment", "published", -1, "slow", ("total_assets",), "Cooper, Gulen and Schill (2008)"),
        s("sales_growth", f.sales_growth, "investment", "published", -1, "slow", ("revenue",),
          "Lakonishok, Shleifer and Vishny (1994)"),
        s("capex_growth", f.capex_growth, "investment", "published", -1, "slow", ("capex", "total_assets"),
          "Titman, Wei and Xie (2004); Anderson and Garcia-Feijoo (2006)"),
        s("net_operating_assets", f.net_operating_assets, "investment", "published", -1, "slow", ("book_equity", "total_assets"),
          "Hirshleifer, Hou, Teoh and Zhang (2004)"),
        s("accruals", f.accruals, "accruals", "published", -1, "slow", ("net_income", "operating_cash_flow", "total_assets"),
          "Sloan (1996)"),
        s("net_stock_issuance", f.net_stock_issuance, "issuance", "published", -1, "slow", _CAP, "Pontiff and Woodgate (2008)"),
        s("net_payout_yield", f.net_payout_yield, "issuance", "published", +1, "slow", _CAP,
          "Boudoukh, Michaely, Richardson and Roberts (2007)"),
        s("net_external_financing", f.net_external_financing, "issuance", "published", -1, "slow", ("total_assets",),
          "Bradshaw, Richardson and Sloan (2006)"),
        s("cash_flow_yield", f.cash_flow_yield, "value", "published", +1, "slow", ("operating_cash_flow", "mkt_cap"),
          "Lakonishok, Shleifer and Vishny (1994)"),
        s("free_cash_flow_yield", f.free_cash_flow_yield, "value", "published", +1, "slow", ("operating_cash_flow", "mkt_cap"),
          "Lakonishok, Shleifer and Vishny (1994)"),
        s("sales_to_price", f.sales_to_price, "value", "published", +1, "slow", ("revenue", "mkt_cap"),
          "Barbee, Mukherji and Raines (1996)"),
        s("ebitda_to_ev", f.ebitda_to_ev, "value", "published", +1, "slow", ("operating_income", "mkt_cap"),
          "Loughran and Wellman (2011)"),
        s("intangible_value", f.intangible_value, "value", "published", +1, "slow", ("book_equity", "sga_expense", "mkt_cap"),
          "Eisfeldt, Kim and Papanikolaou (2022)"),
        s("rd_to_market", f.rd_to_market, "value", "published", +1, "slow", ("rd_expense", "mkt_cap"),
          "Chan, Lakonishok and Sougiannis (2001)"),
        s("operating_leverage", f.operating_leverage, "profitability", "published", +1, "slow", ("revenue", "total_assets"),
          "Novy-Marx (2011)"),
        s("earnings_surprise", f.earnings_surprise, "earnings", "published", +1, "medium", ("net_income", "net_income_fiscal_period"),
          "Bernard and Thomas (1989)"),
        s("revenue_surprise", f.revenue_surprise, "earnings", "published", +1, "medium", ("revenue", "revenue_fiscal_period"),
          "Jegadeesh and Livnat (2006)"),
        # ---- financial statements, published (wave 3)
        s("beneish_m_score", f.beneish_m_score, "accruals", "published", -1, "slow",
          ("total_assets", "revenue", "net_income", "operating_cash_flow"), "Beneish (1999); Beneish, Lee and Nichols (2013)"),
        s("cash_flow_volatility", f.cash_flow_volatility, "quality", "published", -1, "slow",
          ("operating_cash_flow", "revenue"), "Huang (2009)"),
        s("asset_turnover_change", f.asset_turnover_change, "profitability", "published", +1, "slow",
          ("revenue", "book_equity"), "Soliman (2008)"),
        s("tangibility", f.tangibility, "quality", "published", +1, "slow", ("cash", "total_assets"), "Hahn and Lee (2009)"),
        s("organizational_capital", f.organizational_capital, "intangibles", "published", +1, "slow",
          ("sga_expense", "total_assets"), "Eisfeldt and Papanikolaou (2013)"),
        s("dividend_yield", f.dividend_yield, "value", "published", +1, "slow", ("dividends", "close_unadj"),
          "Litzenberger and Ramaswamy (1979); Naranjo, Nimalendran and Ryngaert (1998)"),
        s("cash_to_assets", f.cash_to_assets, "quality", "published", +1, "slow", ("cash", "total_assets"), "Palazzo (2012)"),
        # ---- financial statements, published (wave 4)
        s("mohanram_g_score", f.mohanram_g_score, "quality", "published", +1, "slow",
          ("net_income", "operating_cash_flow", "total_assets", "revenue"),
          "after Mohanram (2005): variability over two years, SG&A for advertising", True),
        s("expected_investment_growth", f.expected_investment_growth, "investment", "published", +1, "slow",
          ("revenue", "total_assets", "net_income", "book_equity", "mkt_cap"), "Hou, Mo, Xue and Zhang (2021)"),
        s("chs_distress_risk", f.chs_distress_risk, "risk", "published", -1, "medium",
          ("total_assets", "book_equity", "net_income", "cash", "mkt_cap"),
          "after Campbell, Hilscher and Szilagyi (2008): trailing-year profit, six of the eight variables"),
        s("equity_duration", f.equity_duration, "value", "published", -1, "slow",
          ("book_equity", "net_income", "revenue", "mkt_cap"), "Dechow, Sloan and Soliman (2004); Gormsen and Lazarus (2023)"),
        s("composite_debt_issuance", f.composite_debt_issuance, "issuance", "published", -1, "slow",
          ("long_term_debt",), "Lyandres, Sun and Zhang (2008)"),
        s("working_capital_accruals", f.working_capital_accruals, "accruals", "published", -1, "slow",
          ("total_assets",), "Sloan (1996); Richardson, Sloan, Soliman and Tuna (2005)"),
        # ---- financial statements, published (wave 5)
        s("inventory_productivity", f.inventory_productivity, "profitability", "published", +1, "slow",
          ("revenue", "inventory"), "Alan, Gao and Gaur (2014)"),
        s("gross_margin_growth", f.gross_margin_growth, "profitability", "published", +1, "slow",
          ("revenue", "total_assets"), "Abarbanell and Bushee (1997); Piotroski (2000)"),
        s("retained_earnings_to_market", f.retained_earnings_to_market, "value", "published", +1, "slow",
          ("book_equity", "net_income", "mkt_cap"), "Ball, Gerakos, Linnainmaa and Nikolaev (2020)"),
        # ---- dated events, published
        s("earnings_announcement_return", e.earnings_announcement_return, "earnings", "published", +1, "medium", _ANN,
          "Brandt, Kishore, Santa-Clara and Venkatachalam (2008)"),
        s("earnings_announcement_premium", e.earnings_announcement_premium, "seasonality", "published", +1, "fast", _ANN,
          "Frazzini and Lamont (2007)", True),
        s("dividend_month", e.dividend_month, "seasonality", "published", +1, "medium", ("dividends",),
          "Hartzmark and Solomon (2013)", True),
        # ---- new in factorlab: no published evidence, the docstring states the hypothesis
        s("volume_weighted_momentum", p.volume_weighted_momentum, "momentum", "new", +1, "medium", ("dollar_volume",), "factorlab"),
        s("residual_peer_lead", p.residual_peer_lead, "peers", "new", +1, "fast", _IND, "factorlab"),
        s("smart_money_accumulation", p.smart_money_accumulation, "volume", "new", +1, "medium",
          ("open", "dollar_volume"), "factorlab (2026)"),
        s("cross_industry_network_lead", p.cross_industry_network_lead, "peers", "new", +1, "fast", _IND,
          "factorlab (2026)"),
        s("intraday_range_efficiency", p.intraday_range_efficiency, "momentum", "new", +1, "medium",
          ("open", "high", "low"), "factorlab (2026)"),
        s("downside_liquidity_resilience", p.downside_liquidity_resilience, "volume", "new", +1, "medium",
          ("dollar_volume",), "factorlab (2026)"),
        s("volatility_compressed_breakout", p.volatility_compressed_breakout, "momentum", "new", +1, "fast",
          ("high", "low"), "factorlab (2026)"),
        s("cash_conversion_momentum", f.cash_conversion_momentum, "accruals", "new", +1, "slow",
          ("operating_cash_flow", "net_income", "total_assets"), "factorlab (2026)"),
        s("margin_turnover_acceleration", f.margin_turnover_acceleration, "profitability", "new", +1, "slow",
          ("revenue", "total_assets"), "factorlab (2026)"),
        s("stakeholder_payout_yield", f.stakeholder_payout_yield, "issuance", "new", +1, "slow",
          ("mkt_cap", "total_assets"), "factorlab (2026)"),
        s("rd_cash_self_funding", f.rd_cash_self_funding, "quality", "new", +1, "slow",
          ("operating_cash_flow", "total_assets"), "factorlab (2026)"),
        s("operating_cash_roic_momentum", f.operating_cash_roic_momentum, "profitability", "new", +1, "slow",
          ("operating_cash_flow", "total_assets", "book_equity"), "factorlab (2026)"),
        s("balance_sheet_runway_delta", f.balance_sheet_runway_delta, "quality", "new", +1, "slow",
          ("total_assets", "book_equity"), "factorlab (2026)"),
        # ---- new in factorlab (wave 3)
        s("confirmed_momentum", p.confirmed_momentum, "momentum", "new", +1, "medium", ("net_income", "total_assets"),
          "factorlab (2026), after Novy-Marx (2015)"),
        s("low_volume_reversal", p.low_volume_reversal, "reversal", "new", -1, "fast", ("dollar_volume",),
          "factorlab (2026), after Llorente, Michaely, Saar and Wang (2002)"),
        s("drawdown_recovery", p.drawdown_recovery, "momentum", "new", +1, "medium", (),
          "factorlab (2026), after Grinblatt and Han (2005)"),
        s("crowding_adjusted_momentum", p.crowding_adjusted_momentum, "momentum", "new", +1, "medium", _VOL,
          "factorlab (2026), after Lou and Polk (2022)"),
        s("cash_backed_value", f.cash_backed_value, "value", "new", +1, "slow",
          ("net_income", "operating_cash_flow", "total_assets", "mkt_cap"), "factorlab (2026), after Sloan (1996)"),
        s("earnings_stability_ratio", f.earnings_stability_ratio, "quality", "new", +1, "slow", ("net_income", "total_assets"),
          "factorlab (2026)"),
        s("earnings_reaction_intraday", e.earnings_reaction_intraday, "earnings", "new", +1, "medium", _ANN + _OHLC, "factorlab"),
        s("earnings_reaction_gap", e.earnings_reaction_gap, "earnings", "new", +1, "medium", _ANN + _OHLC, "factorlab"),
        s("filing_tag_change", _column("filing_tag_change"), "filings", "new", -1, "slow", ("filing_tag_change",),
          "factorlab, after Cohen, Malloy and Nguyen (2020)"),
        s("filing_restatement_share", _column("filing_restatement_share"), "filings", "new", -1, "slow",
          ("filing_restatement_share",), "factorlab"),
        s("filing_delay_change", _column("filing_delay_change"), "filings", "new", -1, "slow", ("filing_delay_change",), "factorlab"),
        s("filing_benford_deviation", _column("filing_benford_deviation"), "filings", "new", -1, "slow",
          ("filing_benford_deviation",), "factorlab, after Amiram, Bozanic and Rouen (2015)"),
        s("sec_red_flags", _column("sec_red_flags"), "filings", "new", -1, "slow", ("sec_red_flags",), "factorlab", True),
        # ---- new in factorlab (wave 4)
        s("salience_filtered_momentum", p.salience_filtered_momentum, "momentum", "new", +1, "medium", (),
          "factorlab (2026), after Cosemans and Frehen (2021)"),
        s("panic_hedged_momentum", p.panic_hedged_momentum, "momentum", "new", +1, "medium", (),
          "factorlab (2026), after Daniel and Moskowitz (2016)"),
        s("peer_overnight_intraday_divergence", p.peer_overnight_intraday_divergence, "peers", "new", -1, "fast",
          ("industry", "open"), "factorlab (2026), after Wang (2025)"),
        s("delayed_information_drift", p.delayed_information_drift, "momentum", "new", +1, "medium", (),
          "factorlab (2026), after Hou and Moskowitz (2005)"),
        s("clientele_confirmed_value", f.clientele_confirmed_value, "value", "new", +1, "medium",
          ("book_equity", "sga_expense", "mkt_cap", "open"), "factorlab (2026), after Lou, Polk and Skouras (2019)"),
        s("margin_stability_moat", f.margin_stability_moat, "quality", "new", +1, "slow",
          ("revenue", "total_assets"), "factorlab (2026), after Novy-Marx (2013)"),
        s("self_funded_growth_efficiency", f.self_funded_growth_efficiency, "investment", "new", +1, "slow",
          ("revenue", "total_assets", "operating_cash_flow"), "factorlab (2026), after Cooper, Gulen and Schill (2008)"),
        s("post_earnings_conviction_drift", e.post_earnings_conviction_drift, "earnings", "new", +1, "medium",
          ("earnings_announcement", "open", "dollar_volume"), "factorlab (2026), after Brandt et al. (2008)"),
        # ---- new in factorlab (wave 5)
        s("liquidity_confirmed_breakout", p.liquidity_confirmed_breakout, "momentum", "new", +1, "medium",
          ("dollar_volume", "high", "low"), "factorlab (2026), after Bhootra and Hur (2013) and Abdi and Ranaldo (2017)"),
        s("elastic_inventory_momentum", f.elastic_inventory_momentum, "profitability", "new", +1, "slow",
          ("revenue", "inventory"), "factorlab (2026), after Alan, Gao and Gaur (2014)"),
        s("asymmetric_residual_reversal", p.asymmetric_residual_reversal, "reversal", "published", -1, "fast",
          ("industry", "mkt_cap", "dollar_volume"), "Baldi-Lanfranchi, Collin-Dufresne and Daniel (2026)"),
        # ---- financial statements & dated filings (wave 6): published, and two that are new after a published measure
        s("knowledge_capital_yield", f.knowledge_capital_yield, "intangibles", "published", +1, "slow",
          ("sga_expense", "total_assets", "mkt_cap"), "Peters and Taylor (2017); Eisfeldt, Kim and Papanikolaou (2022)"),
        s("intangible_roe", f.intangible_roe, "profitability", "published", +1, "slow",
          ("net_income", "book_equity", "sga_expense", "total_assets"), "Lev and Srivastava (2019); Peters and Taylor (2017)"),
        # Peters and Taylor (2017) relate investment to total q; they do not test this rate as a predictor of returns.
        s("total_q_investment", f.total_q_investment, "investment", "new", -1, "slow",
          ("sga_expense", "total_assets"), "factorlab (2026), after Peters and Taylor (2017)"),
        s("sec_8k_catalyst_drift", e.sec_8k_catalyst_drift, "filings", "published", +1, "medium",
          ("sec_catalyst_8k",), "Lerman and Livnat (2010)"),
        # The two papers study why managers disclose voluntarily; neither tests the change as a predictor of returns.
        s("sec_voluntary_8k_delta", _column("sec_voluntary_8k_delta", _VOLUNTARY_8K_NOTE), "filings", "new", +1, "slow",
          ("sec_voluntary_8k_delta",), "factorlab (2026), after Guay, Samuels and Taylor (2016) and Noh, So and Weber (2019)", True),
        # ---- new in factorlab (wave 6: subspace RMT lead-lag and credit impulse)
        s("bbp_intraday_network_lead", p.bbp_intraday_network_lead, "peers", "new", +1, "fast",
          _OHLC, "factorlab (2026), after Benaych-Georges, Bouchaud and Potters (2023) and Lou, Polk and Skouras (2019)"),
        s("credit_impulse_lead", f.credit_impulse_lead, "quality", "new", +1, "fast",
          ("total_assets", "book_equity", "operating_cash_flow", "mkt_cap"),
          "factorlab (2026), after Friewald, Wagner and Zechner (2014)"),
        # ---- short selling (FINRA files, from 2018, and SEC Fails-to-Deliver, from 2004)
        s("short_volume_ratio", sh.short_volume_ratio, "shorting", "published", -1, "fast",
          ("short_volume", "short_total_volume"), "Diether, Lee and Werner (2009); Boehmer, Jones and Zhang (2008)"),
        s("abnormal_short_volume", sh.abnormal_short_volume, "shorting", "new", -1, "fast",
          ("short_volume", "short_total_volume"), "factorlab (2026), after Diether, Lee and Werner (2009)"),
        s("short_interest_ratio", sh.short_interest_ratio, "shorting", "published", -1, "medium",
          ("short_interest", "mkt_cap"), "Asquith, Pathak and Ritter (2005)"),
        s("days_to_cover", sh.days_to_cover, "shorting", "published", -1, "medium",
          ("short_interest", "volume"), "Hong, Li, Ni, Scheinkman and Yan (2015)"),
        s("short_interest_change", sh.short_interest_change, "shorting", "new", -1, "medium",
          ("short_interest", "short_interest_settlement", "mkt_cap"), "factorlab (2026)"),
        s("fails_to_deliver_ratio", sh.fails_to_deliver_ratio, "shorting", "published", -1, "fast",
          ("ftd_shares", "mkt_cap"), "Fotak, Raman and Yadav (2014); Evans, Geczy, Musto and Reed (2009)"),
        s("abnormal_fails_to_deliver", sh.abnormal_fails_to_deliver, "shorting", "new", -1, "fast",
          ("ftd_shares", "mkt_cap"), "factorlab (2026), after Evans, Geczy, Musto and Reed (2009)"),
        # ---- who owns and trades the stock (SEC Forms 4 and 13F: see factorlab.data.sources.sec_insiders and sec_13f)
        s("insider_opportunistic_trading", ow.insider_opportunistic_trading, "ownership", "published", +1, "medium",
          ("insider_buys", "insider_sales"), "Cohen, Malloy and Pomorski (2012)", True),
        s("insider_silence", ow.insider_silence, "ownership", "published", +1, "medium",
          ("insider_silent_sellers", "insider_silent_buyers"), "Hong and Li (2019)", True),
        s("abnormal_fund_ownership", ow.abnormal_fund_ownership, "ownership", "published", +1, "slow", _FUNDS,
          "Chen, Da and Huang (2019)"),
        s("fund_conviction", ow.fund_conviction, "ownership", "published", +1, "slow", ("fund_conviction",),
          "Anton, Cohen and Polk (2021)"),
        s("ownership_breadth_change", ow.ownership_breadth_change, "ownership", "published", +1, "slow",
          ("ownership_breadth_change",), "Chen, Hong and Stein (2002)"),
        s("net_arbitrage_trading", ow.net_arbitrage_trading, "ownership", "published", +1, "slow",
          _FUNDS + ("short_interest", "mkt_cap"), "Chen, Da and Huang (2019)"),
        s("informed_agreement", ow.informed_agreement, "ownership", "new", +1, "slow",
          _FUNDS + ("short_interest", "mkt_cap", "insider_buys", "insider_sales"),
          "factorlab (2026), after Chen, Da and Huang (2019) and Cohen, Malloy and Pomorski (2012)"),
        s("emb_peer_intraday_lead", ow.emb_peer_intraday_lead, "ownership", "new", +1, "medium",
          ("asset_emb_1", "asset_emb_2", "open"),
          "factorlab (2026), after Gabaix, Koijen, Richmond and Yogo (2025) and Lou, Polk and Skouras (2019)"),
        s("emb_implied_valuation_gap", ow.emb_implied_valuation_gap, "ownership", "published", +1, "slow",
          ("asset_emb_1", "asset_emb_2", "book_equity", "mkt_cap"),
          "Gabaix, Koijen, Richmond and Yogo (2025)"),
    ]
    return {item.name: item for item in items}


#: Every equity factor by name.
EQUITY_FACTORS: Dict[str, EquityFactorSpec] = _specs()


def equity_factor_table() -> pd.DataFrame:
    """The catalogue as a table: theme, origin, sign, speed, holding period, inputs, reference and description."""
    rows = [
        {"factor": spec.name, "theme": spec.theme, "origin": spec.origin, "sign": spec.sign, "speed": spec.speed,
         "holding_bars": spec.holding_bars, "discrete": spec.discrete, "inputs": ", ".join(spec.inputs),
         "reference": spec.reference, "description": spec.description}
        for spec in EQUITY_FACTORS.values()
    ]
    return pd.DataFrame(rows).set_index("factor")
