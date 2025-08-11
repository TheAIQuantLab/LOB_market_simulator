# src/trader.py
import random
import numpy as np
from src.agent import Agent
from src.expected_value_market import ExpectedValueMarket


class Trader(Agent):
    def __init__(self, name: str, trading_prob: float, expected_value_market: ExpectedValueMarket,
                 direction_std: float, trade_size_mean: float, trade_size_std: float,
                 initial_cash: float = 1_000_000.0) -> None:
        super().__init__(agent_id=name, initial_cash=initial_cash)
        self.trading_prob = trading_prob
        self.expected_value_market = expected_value_market
        self.direction_std = direction_std
        self.trade_size_mean = trade_size_mean
        self.trade_size_std = trade_size_std
        self.wealth = self.cash # Alias for backward compatibility

    def trade(self, mid_price: float, tick_size: float):
        """
        Decide whether to place a market order. Returns (direction, size, price) or None.
        direction: 1 => BUY, -1 => SELL
        """
        if random.random() >= self.trading_prob:
            return None

        trader_mu = self.expected_value_market.mu - mid_price
        direction_signal = np.random.normal(trader_mu, self.direction_std)
        direction = 1 if direction_signal > 0 else -1
        price = mid_price + direction_signal
        price = np.round(price / tick_size) * tick_size  # Round to nearest tick size
        trade_size = int(max(1, np.random.lognormal(self.trade_size_mean, self.trade_size_std)))
        return (direction, trade_size, price)

    def process_fill(self, trade: dict) -> None:
        """
        Update wealth/inventory when this trader is the aggressor.
        (Matches original behaviour: traders only update when aggressor_agent == name.)
        """
        if trade.get('aggressor_agent') == self.agent_id:
            filled_side = trade.get('aggressor_side')
            self._apply_fill(filled_side, trade['price'], trade['size'])
            self.wealth = self.cash # Keep wealth consistent