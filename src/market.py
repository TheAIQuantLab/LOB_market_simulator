"""
Market: efficient limit order book with latency queue and matching.
"""

import heapq
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from .order import Order

@dataclass
class OrderRequest:
    order_type: str
    agent_id: str
    order_id: str
    side: str
    size: int
    price: float

@dataclass
class CancelRequest:
    order_id: str

class Market:
    def __init__(self, tick_size: float = 1.0):
        self.tick_size = float(tick_size)
        # limit order book: side -> { price -> deque(orders) }
        self.lob = {'BUY': defaultdict(deque), 'SELL': defaultdict(deque)}
        # heaps for best price discovery; BUY heap stores negative prices
        self.buy_heap = []
        self.sell_heap = []
        # O(1) lookup of orders
        self.orders_by_id: Dict[str, Order] = {}
        # latency queue: heap of (ready_time, seq, request)
        self._upcoming_heap = []
        self._seq = 0
        self.time = 0
        self.last_trade_price = None
        self.pending_cancellations = set()

    # -----------------
    # latency queue
    # -----------------
    def add_order_with_latency(self, request: OrderRequest, latency: int = 0):
        ready_time = self.time + int(latency) + int(np.random.exponential(1.0))  # add some random latency
        heapq.heappush(self._upcoming_heap, (ready_time, self._seq, request))
        self._seq += 1

    def add_cancel_request_with_latency(self, order_id: str, latency: int = 0):
        ready_time = self.time + int(latency) + int(np.random.exponential(1.0))  # add some random latency
        request = CancelRequest(order_id)
        heapq.heappush(self._upcoming_heap, (ready_time, self._seq, request))
        self._seq += 1

    def process_upcoming_requests(self) -> List[dict]:
        trades = []
        processed_orders = []
        while self._upcoming_heap and self._upcoming_heap[0][0] <= self.time:
            _, _, request = heapq.heappop(self._upcoming_heap)

            if isinstance(request, OrderRequest):
                order = Order(request.agent_id, request.side, request.price, request.size, request.order_type, self.time)
                order.order_id = request.order_id # use the original ID
                order.initial_size = request.size
                trades.extend(self.place_order(order))
                processed_orders.append(order)
            elif isinstance(request, CancelRequest):
                self.cancel_order(request.order_id)
        
        return trades

    # -----------------
    # LOB helpers
    # -----------------
    def _push_price(self, side: str, price: float):
        if side == 'BUY':
            if -price not in self.buy_heap:
                heapq.heappush(self.buy_heap, -price)
        else:
            if price not in self.sell_heap:
                heapq.heappush(self.sell_heap, price)

    def _get_best_price(self, side: str):
        heap = self.buy_heap if side == 'BUY' else self.sell_heap
        while heap:
            price = -heap[0] if side == 'BUY' else heap[0]
            level = self.lob.get(side, {}).get(price)
            if level and any(o.size > 0 for o in level):
                return price
            # stale entry
            heapq.heappop(heap)
        return None

    def update_lob(self, order: Order):
        """Place a resting limit order into the LOB and index it."""
        if order.size <= 0 or order.order_id in self.pending_cancellations:
            return
        
        queue = self.lob[order.side][order.price]
        queue.append(order)
        self.orders_by_id[order.order_id] = order
        self._push_price(order.side, order.price)

    def cancel_order(self, order_id: str) -> bool:
        order = self.orders_by_id.get(order_id)
        if order is None:
            return False
        self.orders_by_id.pop(order_id, None)
        self.pending_cancellations.add(order_id)
        return True

    def place_order(self, order: Order):
        """
        Entry point for new orders (MARKET or LIMIT). Aggressor matching happens here.
        Returns list of trades generated.
        """
        trades = []
        if order.size <= 0:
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

    # -----------------
    # Matching engine
    # -----------------
    def match_orders(self, order: Order):
        trades = []
        if order.size <= 0:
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
                if resting.order_id in self.pending_cancellations or resting.size <= 0:
                    level.popleft()
                    if resting.order_id in self.orders_by_id:
                        self.orders_by_id.pop(resting.order_id)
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
                    if resting.order_id in self.orders_by_id:
                        self.orders_by_id.pop(resting.order_id)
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
        bids = {p: sum(o.size for o in q if o.size > 0 and o.order_id not in self.pending_cancellations) for p, q in self.lob['BUY'].items() if any(o.size > 0 for o in q)}
        asks = {p: sum(o.size for o in q if o.size > 0 and o.order_id not in self.pending_cancellations) for p, q in self.lob['SELL'].items() if any(o.size > 0 for o in q)}
        return bids, asks

    def cleanup_lob(self):
        """Garbage-collect cancelled/zero-size orders at level heads and remove empty levels."""
        for side in ['BUY', 'SELL']:
            for price in list(self.lob[side].keys()):
                level = self.lob[side][price]
                while level and (level[0].order_id in self.pending_cancellations or level[0].size <= 0):
                    if level[0].order_id in self.pending_cancellations:
                        self.pending_cancellations.remove(level[0].order_id)
                    level.popleft()
                if not level:
                    del self.lob[side][price]