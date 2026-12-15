import numpy as np
import pandas as pd

_ONE_DAY = pd.Timedelta(days=1)
_ONE_BDAY = pd.tseries.offsets.BDay(1)


class Rebalancer:
    """
    Manages the policy for portfolio rebalancing.

    This class encapsulates:
    1. The logic for determining if a rebalance is due (scheduling).
    2. The process of fitting the optimizer on historical data.
    3. The calculation of target weights based on signals.
    4. The computation of transaction costs.
    """

    def __init__(self, config):
        """
        Initializes the Rebalancer with the strategy configuration.
        """
        self.config = config
        self.freq_map = {
            'monday': 0,
            'tuesday': 1,
            'wednesday': 2,
            'thursday': 3,
            'friday': 4,
            'saturday': 5,
            'sunday': 6,
        }
        self._weekend_cache = None

    def _has_weekend_bar(self, dates: pd.Index, start: int, stop: int) -> bool:
        """True if any of `dates[start:stop]` falls on a weekend (the day-of-week array is cached per index)."""
        if isinstance(dates, pd.DatetimeIndex):
            cache = self._weekend_cache
            if cache is None or cache[0] is not dates:
                cache = self._weekend_cache = (dates, np.asarray(dates.day_of_week) >= 5)
            return bool(cache[1][start:stop].any())
        return any(pd.Timestamp(d).day_of_week >= 5 for d in dates[start:stop])

    def is_rebalance_day(self, date_t: pd.Timestamp, dates: pd.Index) -> bool:
        """Determines if a rebalance should occur on the given date based on config."""
        freq = getattr(self.config, 'rebal_freq', 'daily')

        if freq is None:
            return True

        opt_win = int(getattr(self.config.optimizer, 'window_size', 1))
        start_pos = min(max(opt_win, 0), len(dates) - 1)
        current_index = dates.get_loc(date_t)
        if isinstance(current_index, slice):
            current_index = current_index.start

        if isinstance(freq, (int, float)) and not isinstance(freq, bool):
            freq_int = int(freq)
            if freq_int <= 0 or freq_int != freq:
                raise ValueError(f"Numeric rebal_freq must be a positive integer, got {freq!r}.")
            return (current_index - start_pos) % freq_int == 0

        if isinstance(freq, str):
            f = freq.strip().lower()
            if f in {'daily', '1d', 'd'}:
                return True

            if f in {'weekly', '1w', 'w'}:
                if current_index <= start_pos:
                    return True
                prev_date = dates[current_index - 1]
                return prev_date.isocalendar()[:2] != date_t.isocalendar()[:2]

            if f in self.freq_map:
                target_dow = self.freq_map[f]
                if date_t.day_of_week == target_dow:
                    return True
                # Holiday fallback: if a market holiday skipped target_dow between prev_date and date_t
                if current_index > 0:
                    prev_date = dates[current_index - 1]
                    gap_days = (date_t.normalize() - prev_date.normalize()).days
                    if 1 < gap_days <= 7:
                        for offset in range(1, gap_days):
                            if (prev_date + pd.Timedelta(days=offset)).day_of_week == target_dow:
                                return True
                return False

            if f == '15th':
                if date_t.day < 15:
                    return False
                if current_index == 0:
                    return True
                prev_date = dates[current_index - 1]
                return prev_date.month != date_t.month or prev_date.day < 15

            if f in {'month_start', 'ms'}:
                if current_index == 0:
                    return date_t.day <= 7
                prev_date = dates[current_index - 1]
                return prev_date.month != date_t.month

            if f in {'month_end', 'monthly', 'm', 'me', '1m'}:
                trail_start = max(0, current_index - 13)
                has_weekends = self._has_weekend_bar(dates, trail_start, current_index + 1)
                step = _ONE_DAY if has_weekends else _ONE_BDAY
                expected_next = date_t + step
                if date_t.month != expected_next.month:
                    return True
                # Causal holiday catch-up: if the prior bar belonged to the previous month and did NOT trigger month_end
                if current_index > 0:
                    prev_date = dates[current_index - 1]
                    if prev_date.month != date_t.month and (prev_date + step).month == prev_date.month:
                        return True
                return False

            if f in {'quarter_end', 'quarterly', 'q', 'qe', '1q'}:
                trail_start = max(0, current_index - 13)
                has_weekends = self._has_weekend_bar(dates, trail_start, current_index + 1)
                step = _ONE_DAY if has_weekends else _ONE_BDAY
                expected_next = date_t + step
                if (date_t.month in (3, 6, 9, 12)) and (date_t.month != expected_next.month):
                    return True
                if current_index > 0:
                    prev_date = dates[current_index - 1]
                    if (
                        prev_date.month in (3, 6, 9, 12)
                        and prev_date.month != date_t.month
                        and (prev_date + step).month == prev_date.month
                    ):
                        return True
                return False

            if f in {'year_start', 'ys'}:
                if current_index == 0:
                    return date_t.month == 1 and date_t.day <= 7
                prev_date = dates[current_index - 1]
                return prev_date.year != date_t.year

            if f in {'year_end', 'yearly', 'annual', 'y', 'ye', '1y'}:
                trail_start = max(0, current_index - 13)
                has_weekends = self._has_weekend_bar(dates, trail_start, current_index + 1)
                step = _ONE_DAY if has_weekends else _ONE_BDAY
                expected_next = date_t + step
                if (date_t.month == 12) and (date_t.year != expected_next.year):
                    return True
                if current_index > 0:
                    prev_date = dates[current_index - 1]
                    if (
                        prev_date.month == 12
                        and prev_date.year != date_t.year
                        and (prev_date + step).year == prev_date.year
                    ):
                        return True
                return False

            raise ValueError(f"Unsupported rebalancing frequency: {freq!r}.")

        raise ValueError(f"Unsupported rebalancing frequency type: {freq!r}.")

    @staticmethod
    def _iter_cost_models(cost_model):
        from factorlab.portfolio.cost_models.funding import FundingCostModel
        from factorlab.portfolio.cost_models.market_impact import CompositeCostModel

        if cost_model is None or isinstance(cost_model, FundingCostModel):
            return []
        if isinstance(cost_model, CompositeCostModel):
            out = []
            for sub in cost_model.models:
                out.extend(Rebalancer._iter_cost_models(sub))
            return out
        if isinstance(cost_model, (list, tuple)):
            out = []
            for sub in cost_model:
                out.extend(Rebalancer._iter_cost_models(sub))
            return out
        return [cost_model]

    def rebalance(self,
                  lookback_returns: pd.DataFrame,
                  signal_series: pd.Series,
                  current_weights: pd.Series,
                  prices: pd.Series,
                  market_value: float,
                  date: pd.Timestamp = None) -> tuple[pd.Series, float]:
        """
        Performs the full rebalancing step: optimization and cost calculation.
        """
        import numpy as np

        # 1. Fit the Optimizer (Risk Estimation)
        self.config.optimizer.fit(lookback_returns)

        # 2. Compute Target Weights across the full universe (including exiting held assets -> 0.0)
        raw_tw = self.config.optimizer.transform(signal_series, current_weights)
        all_assets = lookback_returns.columns.union(current_weights.index, sort=False)
        target_weights = raw_tw.reindex(all_assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        curr_aligned = current_weights.reindex(all_assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        px_aligned = prices.reindex(all_assets) if isinstance(prices, pd.Series) else prices

        eff_date = date
        if eff_date is None and isinstance(prices, pd.Series) and isinstance(prices.name, pd.Timestamp):
            eff_date = prices.name

        # 3. Compute Execution Transaction Costs (excluding per-bar FundingCostModel)
        exec_models = self._iter_cost_models(getattr(self.config, 'cost_model', None))
        transaction_cost = 0.0
        for m in exec_models:
            if eff_date is not None and hasattr(m, "update_market_state"):
                m.update_market_state(date=eff_date)
            c_val = float(
                m.compute_cost(
                    current_weights=curr_aligned,
                    target_weights=target_weights,
                    prices=px_aligned,
                    portfolio_value=market_value,
                )
            )
            if np.isfinite(c_val):
                transaction_cost += c_val

        return target_weights, float(transaction_cost)
