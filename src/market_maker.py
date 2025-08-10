"""
Market maker module implementing Avellaneda-Stoikov quoting and order management.
"""

import numpy as np
from .agent import Agent
from .order import Order
from .market import Market


class MarketMaker(Agent):
    def __init__(self, agent_id: str, initial_cash: float, initial_price: float,
                 risk_aversion: float, vol: float, liquidity: float,
                 tick_size: float = 5.0, debug_mode: bool = False):
        super().__init__(agent_id=agent_id, initial_cash=initial_cash)
        self.gamma = float(risk_aversion)
        self.sigma = float(vol)
        self.k = float(liquidity)
        self.s = float(initial_price)  # reference mid price
        self.tick_size = float(tick_size)
        self.debug_mode = bool(debug_mode)
        self.open_orders = {}  # order_id -> Order

    def update_state(self, market_data, current_fv: float = None):
        """Update internal mid reference; fall back to provided fundamental value if mid is None."""
        best_bid, best_ask, mid = market_data
        self.s = mid if mid is not None else (self.s if current_fv is None else current_fv)

    def get_current_pl(self, current_price: float = None):
        """Mark-to-market P/L: fallback to self.s when current_price is None."""
        price = current_price if current_price is not None else self.s
        return self.cash + self.inventory * price

    def avellaneda_stoikov(self, T_minus_t: int, v_opt: int = 10, levels: int = 10):
        """
        Return desired quotes dict { (side, price): volume }.
        Behaviour preserved from original implementation.
        """
        Tm = max(1, int(T_minus_t))
        r = self.s - self.inventory * self.gamma * (self.sigma ** 2)
        delta_half = 0.5 * self.gamma * (self.sigma ** 2) * Tm + (1.0 / self.gamma) * np.log(1.0 + self.gamma / self.k)

        bid_center = self._round_tick(r - delta_half, 'BUY')
        ask_center = self._round_tick(r + delta_half, 'SELL')

        if bid_center >= ask_center:
            ask_center = bid_center + self.tick_size

        desired = {}
        for i in range(levels):
            volume = max(1, int(v_opt / np.sqrt(i + 1)))
            p_bid = self._round_tick(bid_center - i * self.tick_size, 'BUY')
            p_ask = self._round_tick(ask_center + i * self.tick_size, 'SELL')
            desired[('BUY', float(p_bid))] = volume
            desired[('SELL', float(p_ask))] = volume

        return desired

    def _round_tick(self, x: float, side: str):
        if side == 'BUY':
            return np.floor(x / self.tick_size) * self.tick_size
        return np.ceil(x / self.tick_size) * self.tick_size

    def manage_orders(self, market: Market, T_minus_t: int, latency: int = 2, v_opt: int = 10):
        """
        Synchronize internal desired quote book with market orders.

        NOTE: preserves the original logic/semantics: when reducing an existing order,
        the original code computed 'reduce_by = order.initial_size - desired_size' and
        passed that value to market.update_order(order, reduce_by). To keep behaviour identical,
        we retain that call pattern here (even though it's a non-intuitive semantics).
        """
        if self.debug_mode:
            print(f"--- {self.agent_id} manage @ t={market.time} ---")

        target = self.avellaneda_stoikov(T_minus_t, v_opt=v_opt)
        remaining = dict(target)

        to_cancel = []
        for oid, order in list(self.open_orders.items()):
            key = (order.side, float(order.price))
            desired_size = remaining.get(key)

            if desired_size is not None:
                if desired_size == order.initial_size:
                    # perfect match
                    remaining.pop(key, None)
                elif desired_size < order.initial_size:
                    # original code computed reduce_by = initial - desired and passed that into market.update_order
                    reduce_by = order.initial_size - desired_size
                    if self.debug_mode:
                        print(f"  Reducing order {oid} size from {order.initial_size} to {desired_size} (calling update_order with {reduce_by})")
                    market.update_order(order, reduce_by)  # preserve original behaviour
                    order.initial_size = desired_size
                    remaining.pop(key, None)
                else:
                    # need additional volume beyond existing order
                    remaining[key] = desired_size - order.initial_size
            else:
                # cancel order with no desired counterpart
                to_cancel.append(oid)

        # cancel the orders
        for oid in to_cancel:
            if self.debug_mode:
                print(f"  Cancel {oid}")
            market.cancel_order(oid)
            self.open_orders.pop(oid, None)

        # place remaining quotes with latency
        for (side, price), size in remaining.items():
            new_order = Order(self.agent_id, side, float(price), int(size), 'LIMIT', market.time)
            self.open_orders[new_order.order_id] = new_order
            market.add_order_with_latency(new_order, latency)
            if self.debug_mode:
                print(f"  Place {new_order.order_id} {side} {size}@{price}")

        # cleanup only keep OPEN orders
        self.open_orders = {oid: o for oid, o in self.open_orders.items() if o.status == "OPEN"}

        if self.debug_mode:
            print(f"  Open orders after manage: {len(self.open_orders)}")
            print("-------------------------------")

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
                    # fully filled -> remove
                    self.open_orders.pop(roid, None)
