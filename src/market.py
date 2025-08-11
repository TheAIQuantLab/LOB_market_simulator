# src/market.py
import heapq
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from src.order import Order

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

@dataclass
class ModifyRequest:
    order_id: str
    new_size: int

class Market:
    def __init__(self, tick_size: float = 1.0) -> None:
        self.tick_size = tick_size
        self.lob: Dict[str, defaultdict[float, deque[Order]]] = {'BUY': defaultdict(deque), 'SELL': defaultdict(deque)}
        self.buy_heap: List[float] = []
        self.sell_heap: List[float] = []
        self.orders_by_id: Dict[str, Order] = {}
        self._upcoming_heap: List[Tuple[int, int, OrderRequest | CancelRequest | ModifyRequest]] = []
        self._seq = 0
        self.time = 0
        self.last_trade_price: Optional[float] = None
        self.pending_cancellations: set[str] = set()

    def add_order_with_latency(self, request: OrderRequest, latency: int = 0) -> None:
        ready_time = self.time + latency + int(np.random.exponential(1.0))
        heapq.heappush(self._upcoming_heap, (ready_time, self._seq, request))
        self._seq += 1

    def add_cancel_request_with_latency(self, order_id: str, latency: int = 0) -> None:
        ready_time = self.time + latency + int(np.random.exponential(1.0))
        request = CancelRequest(order_id)
        heapq.heappush(self._upcoming_heap, (ready_time, self._seq, request))
        self._seq += 1

    def add_modify_request_with_latency(self, order_id: str, new_size: int, latency: int = 0) -> None:
        ready_time = self.time + latency + int(np.random.exponential(1.0))
        request = ModifyRequest(order_id, new_size)
        heapq.heappush(self._upcoming_heap, (ready_time, self._seq, request))
        self._seq += 1

    def process_upcoming_requests(self) -> List[dict]:
        trades: List[dict] = []
        requests_to_add = []
        while self._upcoming_heap and self._upcoming_heap[0][0] <= self.time:
            request_time, _, request = heapq.heappop(self._upcoming_heap)

            if isinstance(request, OrderRequest):
                order = Order(request.agent_id, request.side, request.price, request.size, request.order_type, self.time)
                order.order_id = request.order_id
                order.initial_size = request.size
                trades.extend(self.place_order(order))
            elif isinstance(request, CancelRequest):
                res = self.cancel_order(request.order_id)
                if res == False: # add back to _upcoming_heap
                    requests_to_add.append((request_time, self._seq, request))


            elif isinstance(request, ModifyRequest):
                res = self.reduce_order_size(request.order_id, request.new_size)
                if res == False:  # add back to _upcoming_heap
                    requests_to_add.append((request_time, self._seq, request))
        
        for request_time, _, request in requests_to_add:
            heapq.heappush(self._upcoming_heap, (request_time, self._seq, request))
            self._seq += 1

        return trades

    def _push_price(self, side: str, price: float) -> None:
        if side == 'BUY':
            if -price not in self.buy_heap:
                heapq.heappush(self.buy_heap, -price)
        else:
            if price not in self.sell_heap:
                heapq.heappush(self.sell_heap, price)

    def _get_best_price(self, side: str) -> Optional[float]:
        heap = self.buy_heap if side == 'BUY' else self.sell_heap
        while heap:
            price = -heap[0] if side == 'BUY' else heap[0]
            level = self.lob.get(side, {}).get(price)
            if level and any(o.size > 0 for o in level):
                return price
            heapq.heappop(heap) # Pop stale entry
        return None

    def update_lob(self, order: Order) -> None:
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
    
    def reduce_order_size(self, order_id: str, reduce_size: int) -> bool:
        order = self.orders_by_id.get(order_id)
        if order is None:
            return False

        if order.size - reduce_size <= 0:
            self.cancel_order(order_id)
            return True
        else:
            order.size -= reduce_size
            return True

    def place_order(self, order: Order) -> List[dict]:
        """
        Entry point for new orders (MARKET or LIMIT). Aggressor matching happens here.
        Returns list of trades generated.
        """
        trades: List[dict] = []
        if order.size <= 0:
            return trades

        if order.order_type == 'MARKET':
            trades = self.match_orders(order)
            return trades

        is_buy = (order.side == 'BUY')
        opp_side = 'SELL' if is_buy else 'BUY'
        best_opp_price = self._get_best_price(opp_side)

        if best_opp_price is not None:
            if (is_buy and order.price >= best_opp_price) or (not is_buy and order.price <= best_opp_price):
                trades = self.match_orders(order)
            else:
                self.update_lob(order)
        else:
            self.update_lob(order)
        return trades

    def match_orders(self, order: Order) -> List[dict]:
        trades: List[dict] = []
        if order.size <= 0:
            return trades

        is_buy = (order.side == 'BUY')
        opp_side = 'SELL' if is_buy else 'BUY'

        while order.size > 0:
            best_price = self._get_best_price(opp_side)
            if best_price is None:
                break

            if (is_buy and best_price > order.price) or \
               (not is_buy and best_price < order.price):
                break

            level = self.lob[opp_side][best_price]

            while order.size > 0 and level:
                resting = level[0]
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
                del self.lob[opp_side][best_price]

        if order.size > 0 and order.order_type == 'LIMIT':
            self.update_lob(order)

        if trades:
            self.last_trade_price = trades[-1]['price']
            
        return trades

    def get_market_data(self) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        best_bid = self._get_best_price('BUY')
        best_ask = self._get_best_price('SELL')
        mid: Optional[float] = None
        if best_bid is not None and best_ask is not None:
            mid = (best_bid + best_ask) / 2.0
        elif best_bid is not None:
            mid = best_bid
        elif best_ask is not None:
            mid = best_ask
        return best_bid, best_ask, mid

    def get_last_trade_volumes(self, trades: List[dict]) -> Tuple[Dict[float, int], Dict[float, int]]:
        """Return ask_volumes and bid_volumes in form of (price: volume)"""
        ask_volumes: Dict[float, int] = {}
        bid_volumes: Dict[float, int] = {}
        for trade in trades:
            if trade['aggressor_side'] == 'SELL':
                bid_volumes[trade['price']] = bid_volumes.get(trade['price'], 0) + trade['size']
            else:
                ask_volumes[trade['price']] = ask_volumes.get(trade['price'], 0) + trade['size']
        return (bid_volumes, ask_volumes)

    def get_simplified_state(self) -> Tuple[Dict[float, List[Order]], Dict[float, List[Order]]]:
        # Return a dictionary of lists of orders, preserving individual order details
        bids = {p: [o for o in q if o.size > 0 and o.order_id not in self.pending_cancellations] for p, q in self.lob['BUY'].items()}
        asks = {p: [o for o in q if o.size > 0 and o.order_id not in self.pending_cancellations] for p, q in self.lob['SELL'].items()}
        return (bids, asks)

    def cleanup_lob(self) -> None:
        """Garbage-collect cancelled/zero-size orders and remove empty levels."""
        for side in ['BUY', 'SELL']:
            for price in list(self.lob[side].keys()):
                level = self.lob[side][price]
                
                new_level = deque()
                for order in level:
                    if order.size > 0 and order.order_id not in self.pending_cancellations:
                        new_level.append(order)
                    else:
                        if order.order_id in self.pending_cancellations:
                            self.pending_cancellations.remove(order.order_id)
                
                self.lob[side][price] = new_level
                
                if not new_level:
                    del self.lob[side][price]