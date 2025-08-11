"""
Trader: market order-only trader using expected value signal.
"""

import random
import numpy as np
from .agent import Agent
from .expected_value_market import ExpectedValueMarket


class Trader(Agent):
    def __init__(self, name: str, trading_prob: float, expected_value_market: ExpectedValueMarket,
                 direction_std: float, trade_size_mean: float, trade_size_std: float,
                 initial_cash: float = 1_000_000.0):
        super().__init__(agent_id=name, initial_cash=initial_cash)
        self.trading_prob = float(trading_prob)
        self.expected_value_market = expected_value_market
        self.direction_std = float(direction_std)
        self.trade_size_mean = float(trade_size_mean)
        self.trade_size_std = float(trade_size_std)
        # keep wealth alias for backward compatibility with older code that used .wealth
        self.wealth = self.cash

    def trade(self, mid_price: float, tick_size: float):
        """
        Decide whether to place a market order. Returns (direction, size) or None.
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

    def process_fill(self, trade: dict):
        """
        Update wealth/inventory when this trader is the aggressor.
        (Matches original behaviour: traders only update when aggressor_agent == name.)
        """
        if trade.get('aggressor_agent') == self.agent_id:
            filled_side = trade.get('aggressor_side')
            if filled_side == 'BUY':
                self.wealth -= trade['price'] * trade['size']
                self.inventory += trade['size']
            else:
                self.wealth += trade['price'] * trade['size']
                self.inventory -= trade['size']
            # keep cash consistent (original trader didn't track cash separately, but we update wealth)
            self.cash = self.wealth