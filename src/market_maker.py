"""
Market maker module implementing Avellaneda-Stoikov quoting and order management.
"""

import numpy as np
from .agent import Agent
from .order import Order
from .market import Market
from .market import OrderRequest


class MarketMaker(Agent):
    def __init__(self, agent_id: str, initial_cash: float, initial_price: float,
                 risk_aversion: float, vol: float, liquidity: float, latency = 1,
                 tick_size: float = 5.0, debug_mode: bool = False):
        super().__init__(agent_id=agent_id, initial_cash=initial_cash)
        self.gamma = float(risk_aversion)
        self.sigma = float(vol)
        self.k = float(liquidity)
        self.s = float(initial_price)  # reference mid price
        self.tick_size = float(tick_size)
        self.debug_mode = bool(debug_mode)
        self.open_orders = {}  # order_id -> Order
        self.latency = latency

    def update_state(self, market_data, current_fv: float = None):
        """Update internal mid reference; fall back to provided fundamental value if mid is None."""
        best_bid, best_ask, mid = market_data
        self.s = mid if mid is not None else (self.s if current_fv is None else current_fv)

    def get_current_pl(self, current_price: float = None):
        """Mark-to-market P/L: fallback to self.s when current_price is None."""
        price = current_price if current_price is not None else self.s
        return self.cash + self.inventory * price

    def strategy(self, v_opt: int = 10, levels: int = 10, gamma: float = 0.1, k: float = 0.05, spread=1, last_iteration_trades: list = None):
        """
        Return desired quotes dict { (side, price): volume }.
        """
        # iterate through last_iteration_trades to get price*vol of asks and bids
        prefered_price = 0
        if last_iteration_trades is not None and len(last_iteration_trades) > 0:
            total_volume = 0
            total_value = 0
            for bid_trades, ask_trades in last_iteration_trades:
                for price, volume in bid_trades.items():
                    total_value += volume * price
                    total_volume += volume
                for price, volume in ask_trades.items():
                    total_value += volume * price
                    total_volume += volume
            prefered_price = total_value / total_volume if total_volume > 0 else self.s
        else:
            prefered_price = self.s

        inventory_skew = self.inventory * gamma

        reference_price = prefered_price - inventory_skew

        volume_skew_ask = 1 + np.tanh(k * self.inventory)
        volume_skew_bid = 1 - np.tanh(k * self.inventory)

        price_levels = np.arange(levels)
    
        # volumes are v_opt*level**0.25
        desired = {}
        for level in price_levels:
            volume = v_opt * (level + 1) ** 0.25
            ask_price = self._round_tick(reference_price + spread/2 + level * self.tick_size - 1e-6)
            bid_price = self._round_tick(reference_price - spread/2 - level * self.tick_size + 1e-6)

            desired[('SELL', ask_price)] = int(volume * volume_skew_ask)
            desired[('BUY', bid_price)] = int(volume * volume_skew_bid)

        return desired

    def _round_tick(self, x: float):
        return np.round(x / self.tick_size) * self.tick_size

    def manage_orders(self, market: Market, v_opt: int = 10, last_iteration_trades: list = None):
        """
        Synchronize internal desired quote book with market orders.
        """
        if self.debug_mode:
            print(f"--- {self.agent_id} manage @ t={market.time} ---")

        target = self.strategy(v_opt=v_opt, last_iteration_trades=last_iteration_trades)
        remaining = dict(target)

        to_cancel = []
        for oid, order in list(self.open_orders.items()):
            key = (order.side, float(order.price))
            desired_size = remaining.get(key)

            if desired_size is not None:
                if desired_size == order.size:
                    # perfect match
                    remaining.pop(key, None)
                elif desired_size < order.size:
                    # need to reduce order size
                    reduce_size = order.size - desired_size
                    market.add_modify_request_with_latency(order.order_id, reduce_size, self.latency)
                    order.size = desired_size
                    remaining.pop(key, None)
                else: # desired_size > order.size
                    # need additional volume beyond existing order
                    remaining[key] = desired_size - order.size
            else:
                # cancel order with no desired counterpart
                to_cancel.append(oid)

        # cancel the orders
        for oid in to_cancel:
            if self.debug_mode:
                print(f"  Cancel {oid}")
            market.add_cancel_request_with_latency(oid, self.latency)
            self.open_orders.pop(oid, None)

        # place remaining quotes with latency
        for (side, price), size in remaining.items():
            new_order = Order(self.agent_id, side, float(price), int(size), 'LIMIT', market.time)
            self.open_orders[new_order.order_id] = new_order
            request = OrderRequest('LIMIT', self.agent_id, new_order.order_id, side, int(size), float(price))
            market.add_order_with_latency(request, self.latency)
            if self.debug_mode:
                print(f"  Place {new_order.order_id} {side} {size}@{price}")

        # sum volume for all open order for each levels of the marketmaker
        # total_volume = {}
        # for order in self.open_orders.values():
        #     level = order.price // self.tick_size
        #     total_volume[level] = total_volume.get(level, 0) + order.size
        #     if total_volume[level] > 30:
        #         pass
        
        # if self.debug_mode:
        #     print(f"  Open orders: {len(self.open_orders)}")
        #     print(f"  Total open order volume by level: {total_volume}")
    
    def process_fill(self, trade: dict):
        """
        Update cash/inventory when one of my resting orders is filled.
        (Preserves original behaviour where mms only respond to resting fills.)
        """
        if trade.get('resting_agent') == self.agent_id:
            roid = trade.get('resting_order_id')
            order = self.open_orders.get(roid)
            fill_size = trade['size']
            fill_price = trade['price']
            if order is not None:
                if order.side == 'BUY':
                    self.cash -= fill_size * fill_price
                    self.inventory += fill_size
                else:
                    self.cash += fill_size * fill_price
                    self.inventory -= fill_size

                order.size -= fill_size
                if order.size <= 0:
                    self.open_orders.pop(roid, None)