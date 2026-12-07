import pandas as pd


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
                if current_index >= len(dates) - 1:
                    has_weekends = any(pd.Timestamp(d).day_of_week >= 5 for d in dates[-min(len(dates), 14):])
                    next_date = date_t + (pd.Timedelta(days=1) if has_weekends else pd.tseries.offsets.BDay(1))
                else:
                    next_date = dates[current_index + 1]
                return date_t.month != next_date.month

            if f in {'quarter_end', 'quarterly', 'q', 'qe', '1q'}:
                if current_index >= len(dates) - 1:
                    has_weekends = any(pd.Timestamp(d).day_of_week >= 5 for d in dates[-min(len(dates), 14):])
                    next_date = date_t + (pd.Timedelta(days=1) if has_weekends else pd.tseries.offsets.BDay(1))
                else:
                    next_date = dates[current_index + 1]
                return (date_t.month in (3, 6, 9, 12)) and (date_t.month != next_date.month)

            raise ValueError(f"Unsupported rebalancing frequency: {freq!r}.")

        raise ValueError(f"Unsupported rebalancing frequency type: {freq!r}.")

    @staticmethod
    def _iter_cost_models(cost_model):
        if cost_model is None:
            return []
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
                  market_value: float) -> tuple[pd.Series, float]:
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

        # 3. Compute Transaction Costs across single, list, or None cost_model configurations
        transaction_cost = float(
            sum(
                float(
                    m.compute_cost(
                        current_weights=curr_aligned,
                        target_weights=target_weights,
                        prices=px_aligned,
                        portfolio_value=market_value,
                    )
                )
                for m in self._iter_cost_models(getattr(self.config, 'cost_model', None))
            )
        )

        return target_weights, transaction_cost
