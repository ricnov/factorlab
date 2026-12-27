"""
A private account in one currency at a broker with fees per order: costs, taxes, risk and the orders worth placing.

``broker`` holds the price lists (FinecoBank), ``taxes`` the Italian taxes on trading, dividends and gains, ``risk``
joins the risk models of several markets into one for the account, ``funds`` lists index funds that can be bought in
euro, ``optimizer`` chooses whole numbers of shares of stocks and index funds after all of that, ``inputs`` prepares
its data for any date, ``simulation`` runs the same rules over the past and ``daily`` puts one day together: checks,
orders, ideas, paper account. ``picks`` ranks shares and funds of all markets by expected return after costs and
turns the ranking into orders, ``switching`` says when a pick gives way to a better one, ``views`` adds what is expected
of whole sectors. ``holdings`` reads what is held, ``prices`` gets funds and exchange rates, ``sessions`` knows when the
exchanges trade, ``report`` writes the page and the order sheet. ``attribution`` divides a result into markets, currency,
industries, styles, the choice of the shares and costs, and ``diary`` follows the real account from one holdings file to
the next.
"""
from factorlab.portfolio.account.attribution import AccountAttribution, attribute_account, attribute_lists, pair_days
from factorlab.portfolio.account.broker import FINECO_PLANS, BrokerFees, OrderFee, fee_group_of, fineco_fees
from factorlab.portfolio.account.daily import AccountDay, PaperAccount, check_data, plan_day, run_state
from factorlab.portfolio.account.diary import AccountDiary
from factorlab.portfolio.account.funds import CORE_FUNDS, UCITS_FUNDS, IndexFund, fund_basis, fund_table, look_through
from factorlab.portfolio.account.holdings import Holdings, read_holdings, split_suspects
from factorlab.portfolio.account.inputs import AccountData, AccountInputs, MarketData, account_inputs, blend_alpha, index_weights, market_forecast
from factorlab.portfolio.account.optimizer import AccountPlan, optimize_account, order_costs
from factorlab.portfolio.account.picks import decide, index_rules, pick_table, picks_record, reasons, top_list
from factorlab.portfolio.account.prices import fetch_account_prices, fetch_closes, simulated_account_prices
from factorlab.portfolio.account.report import account_html, order_sheet, orders_markdown, write_text_atomic
from factorlab.portfolio.account.risk import AccountRisk, MarketFactors, Sleeve, build_account_risk, macro_covariance
from factorlab.portfolio.account.sessions import (
    complete_through,
    last_completed_session,
    last_started_session,
    limit_price,
    price_tick,
    sessions_between,
)
from factorlab.portfolio.account.simulation import AccountBook, AccountSimulation, compare_accounts, simulate_account
from factorlab.portfolio.account.switching import SwitchRule, forecast_half_life
from factorlab.portfolio.account.taxes import GainsTax, PurchaseTaxes, dividend_drag, dividend_tax
from factorlab.portfolio.account.views import group_returns, sector_view

__all__ = [
    "FINECO_PLANS",
    "BrokerFees",
    "OrderFee",
    "fee_group_of",
    "fineco_fees",
    "CORE_FUNDS",
    "UCITS_FUNDS",
    "IndexFund",
    "fund_basis",
    "fund_table",
    "look_through",
    "AccountData",
    "AccountInputs",
    "MarketData",
    "account_inputs",
    "blend_alpha",
    "AccountPlan",
    "optimize_account",
    "order_costs",
    "AccountRisk",
    "MarketFactors",
    "Sleeve",
    "build_account_risk",
    "macro_covariance",
    "AccountSimulation",
    "compare_accounts",
    "simulate_account",
    "GainsTax",
    "PurchaseTaxes",
    "dividend_drag",
    "dividend_tax",
    "AccountDay",
    "PaperAccount",
    "check_data",
    "plan_day",
    "run_state",
    "Holdings",
    "read_holdings",
    "split_suspects",
    "fetch_account_prices",
    "fetch_closes",
    "simulated_account_prices",
    "account_html",
    "pick_table",
    "top_list",
    "picks_record",
    "decide",
    "index_rules",
    "reasons",
    "group_returns",
    "sector_view",
    "index_weights",
    "market_forecast",
    "order_sheet",
    "orders_markdown",
    "write_text_atomic",
    "complete_through",
    "last_completed_session",
    "last_started_session",
    "limit_price",
    "price_tick",
    "sessions_between",
    "AccountBook",
    "SwitchRule",
    "forecast_half_life",
    "AccountAttribution",
    "AccountDiary",
    "attribute_account",
    "attribute_lists",
    "pair_days",
]
