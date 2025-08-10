"""
Simulation harness that wires together Market, Traders, MarketMakers and EV model.
"""

import numpy as np
import time

from .market import Market
from .trader import Trader
from .market_maker import MarketMaker
from .expected_value_market import ExpectedValueMarket
from .order import Order


class Simulation:
    def __init__(self, num_steps: int, num_traders: int, num_market_makers: int,
                tick_size: float = 5.0, initial_price: float = 10000.0, fv_volatility: float = 1.0,
                 debug_mode: bool = False):
        self.num_steps = int(num_steps)
        self.market = Market(tick_size=tick_size)
        self.expected_value_market = ExpectedValueMarket(initial_price=initial_price, step_std=0.2)

        # create traders and market makers (parameters kept same as original defaults)
        self.traders = [
            Trader(f"trader_{i}", trading_prob=0.2, expected_value_market=self.expected_value_market,
                   direction_std=1.0, trade_size_mean=1.0, trade_size_std=0.6)
            for i in range(int(num_traders))
        ]
        self.market_makers = [
            MarketMaker(f"mm_{i}", 1_000_000.0, initial_price, 0.000001, 0.5, 1.0, tick_size=tick_size)
            for i in range(int(num_market_makers))
        ]

        self.fundamental_value = float(initial_price)
        self.fv_volatility = float(fv_volatility)
        self.debug_mode = debug_mode

        # Data collection
        self.price_history = []
        self.expected_value_history = []
        self.bid_ask_history = []
        self.lob_history = []
        self.time_history = []

        # initialize market time
        self.market.time = 0

    def run(self, latency_for_mms: int = 2, v_opt: int = 10):
        t0 = time.time()

        # Seed LOB with MM initial quotes (no latency)
        for mm in self.market_makers:
            mm.update_state(self.market.get_market_data(), self.fundamental_value)
            seed_quotes = mm.avellaneda_stoikov(self.num_steps, v_opt=v_opt)
            for (side, price), size in seed_quotes.items():
                order = Order(mm.agent_id, side, float(price), size, 'LIMIT', 0)
                self.market.place_order(order)
                mm.open_orders[order.order_id] = order

        for step in range(self.num_steps):
            self.market.time = step
            T_minus_t = max(1, self.num_steps - step)

            # Market snapshot
            best_bid, best_ask, mid = self.market.get_market_data()
            if mid is None:
                mid = self.fundamental_value

            # Evolve fundamental (original BM for fundamental)
            drift = np.random.normal(0.0, self.fv_volatility)
            self.fundamental_value += drift

            # Evolve expected value mu (for traders)
            self.expected_value_market.update_mu()

            if self.debug_mode:
                print(f"Step {step}: Expected Mu={self.expected_value_market.mu:.2f} Mid={mid:.2f}")
                bids_dict, asks_dict = self.market.get_simplified_state()
                print(f"  Book depth snapshots: bids={len(bids_dict)} asks={len(asks_dict)}")

            # 1) Process latency-ready orders
            ready = self.market.process_upcoming_orders()
            for order in ready:
                trades = self.market.place_order(order)
                if trades and self.debug_mode:
                    print("  >>> Trades from pending limit order:", trades)
                if trades:
                    # apply fills to all agents (MMs and traders) just like original
                    for trade in trades:
                        for mm in self.market_makers:
                            mm.process_fill(trade)
                        for tr in self.traders:
                            tr.process_fill(trade)

            # 2) Market makers manage orders (send new limit orders into latency queue)
            for mm in self.market_makers:
                mm.update_state(self.market.get_market_data(), self.fundamental_value)
                mm.manage_orders(self.market, T_minus_t, latency=latency_for_mms, v_opt=v_opt)

            # 3) Traders produce market orders
            trader_orders = []
            for t in self.traders:
                decision = t.trade(mid)
                if decision:
                    direction, size = decision
                    side = 'BUY' if direction == 1 else 'SELL'
                    price = float('inf') if side == 'BUY' else 0.0  # original uses extreme prices for market orders
                    new_order = Order(t.agent_id, side, price, size, 'MARKET', self.market.time)
                    trader_orders.append(new_order)

            # 4) Process trader market orders (aggressors)
            for order in trader_orders:
                trades = self.market.place_order(order)
                if trades and self.debug_mode:
                    print("  >>> Trades from market order:", trades)
                if trades:
                    for trade in trades:
                        for mm in self.market_makers:
                            mm.process_fill(trade)
                        for tr in self.traders:
                            tr.process_fill(trade)

            # 5) Clean LOB and snapshot
            self.market.cleanup_lob()
            best_bid, best_ask, mid = self.market.get_market_data()
            if mid is None:
                mid = self.fundamental_value

            self.price_history.append(mid)
            self.expected_value_history.append(self.expected_value_market.mu)
            self.bid_ask_history.append({'bids': best_bid, 'asks': best_ask})
            self.lob_history.append(self.market.get_simplified_state())
            self.time_history.append(step)

            # update MM P/L and prune their open_orders map
            for mm in self.market_makers:
                mm.pl_history.append(mm.get_current_pl(mid))
                mm.open_orders = {oid: o for oid, o in mm.open_orders.items() if o.status == "OPEN"}

        elapsed = time.time() - t0
        print(f"Simulation finished: {self.num_steps} steps in {elapsed:.2f}s")
