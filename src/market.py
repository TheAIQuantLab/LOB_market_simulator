"""
Market: efficient limit order book with latency queue and matching.
"""

import heapq
from collections import defaultdict, deque
from .order import Order


class Market:
    def __init__(self, tick_size: float = 1.0):
        self.tick_size = float(tick_size)
        # limit order book: side -> { price -> deque(orders) }
        self.lob = {'BUY': defaultdict(deque), 'SELL': defaultdict(deque)}
        # heaps for best price discovery; BUY heap stores negative prices
        self.buy_heap = []
        self.sell_heap = []
        # O(1) lookup of orders
        self.orders_by_id = {}
        # latency queue: heap of (ready_time, seq, Order)
        self._upcoming_heap = []
        self._seq = 0
        self.time = 0
        self.last_trade_price = None

    # -----------------
    # latency queue
    # -----------------
    def add_order_with_latency(self, order: Order, latency: int = 0):
        ready_time = self.time + int(latency)
        heapq.heappush(self._upcoming_heap, (ready_time, self._seq, order))
        self._seq += 1

    def process_upcoming_orders(self):
        ready = []
        while self._upcoming_heap and self._upcoming_heap[0][0] <= self.time:
            _, _, order = heapq.heappop(self._upcoming_heap)
            ready.append(order)
        return ready

    # -----------------
    # LOB helpers
    # -----------------
    def _push_price(self, side: str, price: float):
        if side == 'BUY':
            heapq.heappush(self.buy_heap, -price)
        else:
            heapq.heappush(self.sell_heap, price)

    def _get_best_price(self, side: str):
        heap = self.buy_heap if side == 'BUY' else self.sell_heap
        while heap:
            price = -heap[0] if side == 'BUY' else heap[0]
            level = self.lob.get(side, {}).get(price)
            if level and any(o.status == "OPEN" for o in level):
                return price
            # stale entry
            heapq.heappop(heap)
        return None

    def update_lob(self, order: Order):
        """Place a resting limit order into the LOB and index it."""
        if order.status == "CANCELLED":
            return
        queue = self.lob[order.side][order.price]
        queue.append(order)
        self.orders_by_id[order.order_id] = order
        self._push_price(order.side, order.price)

    def cancel_order(self, order_id: str) -> bool:
        order = self.orders_by_id.get(order_id)
        if order is None:
            return False
        order.status = "CANCELLED"
        self.orders_by_id.pop(order_id, None)
        return True

    def place_order(self, order: Order):
        """
        Entry point for new orders (MARKET or LIMIT). Aggressor matching happens here.
        Returns list of trades generated.
        """
        trades = []
        if order.size <= 0 or order.status == "CANCELLED":
            return trades

        if order.order_type == 'MARKET':
            trades = self.match_orders(order)
            return trades

        # LIMIT orders: check crossing against best opposite
        is_buy = (order.side == 'BUY')
        opp_side = 'SELL' if is_buy else 'BUY'
        best_opp_price = self._get_best_price(opp_side)
        if best_opp_price is not None:
            # crossing -> aggressor match
            if (is_buy and order.price >= best_opp_price) or (not is_buy and order.price <= best_opp_price):
                trades = self.match_orders(order)
            else:
                self.update_lob(order)
        else:
            self.update_lob(order)

        return trades

    def update_order(self, order: Order, new_size: int):
        """
        Update the order size (preserve semantics: set its size to new_size).
        If set to <= 0, mark as CANCELLED and drop from index.
        """
        if order.status != "OPEN":
            return
        order.size = int(new_size)
        if order.size <= 0:
            order.status = "CANCELLED"
            self.orders_by_id.pop(order.order_id, None)
        else:
            self.orders_by_id[order.order_id] = order

    # -----------------
    # Matching engine
    # -----------------
    def match_orders(self, order: Order):
        trades = []
        if order.size <= 0 or order.status == "CANCELLED":
            return trades

        is_buy = (order.side == 'BUY')
        opp_side = 'SELL' if is_buy else 'BUY'

        while order.size > 0:
            best_price = self._get_best_price(opp_side)
            if best_price is None:
                break

            # bound-check for incoming LIMIT order
            if order.order_type == 'LIMIT':
                if (is_buy and best_price > order.price) or (not is_buy and best_price < order.price):
                    break

            level = self.lob[opp_side][best_price]

            while order.size > 0 and level:
                resting = level[0]
                # skip cancelled restings
                if resting.status == "CANCELLED":
                    level.popleft()
                    continue

                trade_size = min(order.size, resting.size)
                trades.append({
                    'aggressor_agent': order.agent_id,
                    'aggressor_order_id': order.order_id,
                    'resting_agent': resting.agent_id,
                    'resting_order_id': resting.order_id,
                    'price': best_price,
                    'size': trade_size,
                    'timestamp': self.time,
                    'aggressor_side': order.side
                })

                order.size -= trade_size
                resting.size -= trade_size

                if resting.size <= 0:
                    resting.status = "FILLED"
                    level.popleft()

            if not level:
                # delete empty level entry
                del self.lob[opp_side][best_price]

        # leftover of LIMIT becomes resting
        if order.size > 0 and order.order_type == 'LIMIT':
            self.update_lob(order)

        if trades:
            self.last_trade_price = trades[-1]['price']

        return trades

    # -----------------
    # utilities / snapshots
    # -----------------
    def get_market_data(self):
        best_bid = self._get_best_price('BUY')
        best_ask = self._get_best_price('SELL')
        mid = None
        if best_bid is not None and best_ask is not None:
            mid = (best_bid + best_ask) / 2.0
        elif best_bid is not None:
            mid = best_bid
        elif best_ask is not None:
            mid = best_ask
        return best_bid, best_ask, mid

    def get_simplified_state(self):
        bids = {p: sum(o.size for o in q if o.status == 'OPEN') for p, q in self.lob['BUY'].items() if any(o.status == 'OPEN' for o in q)}
        asks = {p: sum(o.size for o in q if o.status == 'OPEN') for p, q in self.lob['SELL'].items() if any(o.status == 'OPEN' for o in q)}
        return bids, asks

    def cleanup_lob(self):
        """Garbage-collect cancelled/zero-size orders at level heads and remove empty levels."""
        for side in ['BUY', 'SELL']:
            for price in list(self.lob[side].keys()):
                level = self.lob[side][price]
                while level and (level[0].status == "CANCELLED" or level[0].size <= 0):
                    level.popleft()
                if not level:
                    del self.lob[side][price]
