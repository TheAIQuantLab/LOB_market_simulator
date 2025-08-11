# src/simulator.py
import numpy as np
import time
from typing import List, Dict, Tuple, Optional
from src.market import Market
from src.trader import Trader
from src.market_maker import MarketMaker
from src.expected_value_market import ExpectedValueMarket
from src.order import Order


class Simulation:
    def __init__(self, num_steps: int, num_traders: int,
                 tick_size: float = 1.0, initial_price: float = 10000.0,
                 debug_mode: bool = False) -> None:
        self.num_steps = num_steps
        self.market = Market(tick_size=tick_size)
        self.expected_value_market = ExpectedValueMarket(initial_price=initial_price, step_std=0.4)

        self.traders: List[Trader] = [
            Trader(f"trader_{i}", trading_prob=0.2, expected_value_market=self.expected_value_market,
                   direction_std=1.0, trade_size_mean=1.0, trade_size_std=0.6)
            for i in range(num_traders)
        ]
        self.market_makers: List[MarketMaker] = [
            MarketMaker("mm_0", 10_000_000.0, initial_price, 0.00001, 0.5, 1.0, latency=2, tick_size=tick_size),
            MarketMaker("mm_1", 10_000_000.0, initial_price, 0.00001, 0.5, 1.0, latency=4, tick_size=tick_size),
            MarketMaker("mm_2", 10_000_000.0, initial_price, 0.00001, 0.5, 1.0, latency=4, tick_size=tick_size),
            MarketMaker("mm_3", 10_000_000.0, initial_price, 0.00001, 0.5, 1.0, latency=4, tick_size=tick_size)
        ]

        self.debug_mode = debug_mode

        # Data collection
        self.price_history: List[float] = []
        self.expected_value_history: List[float] = []
        self.bid_ask_history: List[Dict[str, Optional[float]]] = []
        self.lob_history: List[Tuple[Dict[float, List[Order]], Dict[float, List[Order]]]] = []
        self.time_history: List[int] = []

        self.market.time = 0

    def run(self, v_opt: int = 10) -> None:
        t0 = time.time()
        iteration_trades: List[Tuple[Dict[float, int], Dict[float, int]]] = []

        for mm in self.market_makers:
            mm.update_state(self.market.get_market_data(), self.expected_value_market.mu)
            seed_quotes = mm.strategy(v_opt=v_opt)
            for (side, price), size in seed_quotes.items():
                order = Order(mm.agent_id, side, price, size, 'LIMIT', 0)
                self.market.place_order(order)
                mm.open_orders[order.order_id] = order

        for step in range(self.num_steps):
            self.market.time = step

            best_bid, best_ask, mid = self.market.get_market_data()
            if mid is None:
                mid = self.expected_value_market.mu

            self.expected_value_market.update_mu()

            if self.debug_mode:
                print(f"Step {step}: Expected Value={self.expected_value_market.mu:.2f} Mid={mid:.2f}")
                bids_dict, asks_dict = self.market.get_simplified_state()
                print(f"  Book depth snapshots: bids={len(bids_dict)} asks={len(asks_dict)}")

            trades_from_upcoming = self.market.process_upcoming_requests()
            if trades_from_upcoming and self.debug_mode:
                print("  >>> Trades from pending limit order:", trades_from_upcoming)
            for trade in trades_from_upcoming:
                for mm in self.market_makers:
                    mm.process_fill(trade)
                for tr in self.traders:
                    tr.process_fill(trade)

            for mm in self.market_makers:
                mm.update_state(self.market.get_market_data())
                mm.manage_orders(self.market, v_opt=v_opt, last_iteration_trades=iteration_trades)
                mm.open_orders = {oid: o for oid, o in mm.open_orders.items() if oid not in self.market.pending_cancellations}
            
            iteration_trades = []

            trader_orders: List[Order] = []
            for t in self.traders:
                decision = t.trade(mid, self.market.tick_size)
                if decision:
                    direction, size, price = decision
                    side = 'BUY' if direction == 1 else 'SELL'
                    new_order = Order(t.agent_id, side, price, size, 'MARKET', self.market.time)
                    trader_orders.append(new_order)

            for order in trader_orders:
                trades = self.market.place_order(order)
                iteration_trades.append(self.market.get_last_trade_volumes(trades))
                if trades and self.debug_mode:
                    print("  >>> Trades from market order:", trades)
                if trades:
                    for trade in trades:
                        for mm in self.market_makers:
                            mm.process_fill(trade)
                        for tr in self.traders:
                            tr.process_fill(trade)

            self.market.cleanup_lob()
            best_bid, best_ask, mid = self.market.get_market_data()
            if mid is None:
                mid = self.expected_value_market.mu

            self.price_history.append(mid)
            self.expected_value_history.append(self.expected_value_market.mu)
            self.bid_ask_history.append({'bids': best_bid, 'asks': best_ask})
            self.lob_history.append(self.market.get_simplified_state())
            self.time_history.append(step)

            for mm in self.market_makers:
                mm.pl_history.append(mm.get_current_pl(mid))

            if step % 1_000 == 0:
                print(f"Step {step}")

        elapsed = time.time() - t0
        print(f"Simulation finished: {self.num_steps} steps in {elapsed:.2f}s")