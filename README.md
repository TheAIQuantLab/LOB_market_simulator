### An Agent-Based Market Making Simulation

![Simulation Animation](simulation_animation_1.gif)

This project is a high-fidelity simulation framework for studying the intricate interactions between **traders, market makers, and a market with built-in latency**.

The simulation has three main components:
* **The Market Engine:** A sophisticated exchange that manages a Limit Order Book (LOB) with real-world latency.
* **Noise Traders:** A population of bots that place random orders to create dynamic and unpredictable market activity.
* **Market Maker Agents:** The core of the project. These are intelligent trading bots that provide liquidity and try to profit from the spread while managing risk.

---

## How the Simulation Works

The simulation runs in discrete time steps, and a lot happens in each one:

1.  **Market Makers Plan:** The Market Maker bots observe the new market state and decide on their new prices and volumes. They send these new orders to the market's latency queue.
2.  **Noise Traders Trade:** The Noise Traders act, placing aggressive orders that immediately fill against the resting orders in the LOB.
3.  **Order matching:** Traders market orders match when possible whith market makers pending limit orders
4.  **Snapshot:** The final state of the market for this step is recorded for analysis.

---

## The Market Engine

The virtual market is built to mimic a real electronic exchange, including latency!!. This will help us evaluate market making strategies taking into account its latencies for repricing:

* **Limit Order Book (LOB):** The LOB strictly follows **price-time priority**. This means the best prices get filled first, and for orders at the same price, the one that arrived earlier wins.
* **Latency Model:** Every action, from placing an order to canceling one, is delayed. This delay is based on the agent's latency and a bit of random variation, making for a more complex and realistic environment.
* **Matching Logic:** The market correctly identifies and executes trades when an aggressive order (like a market order) crosses the bid-ask spread and consumes liquidity from the LOB.

---

## The Market Maker Agent

Our strategic bot is designed to be quick, smart and risk-aware, its been quite of a pain to set up all so it prices in an stable way reacting quickly to market shifts in expected values:

* **Microstructure-Aware Price:** Instead of just using the mid-price, the bot calculates a **volume-weighted microprice**. This gives it a better sense of which way the market is leaning in the short term, so it can reprice faster.
* **Inventory Risk Management:** The bot doesn't want to get stuck with too much inventory. It manages this risk with two mechanisms:
    * **Price Skew:** It slightly adjusts its prices to encourage trades that will bring its inventory back to zero.
    * **Volume Skew:** It quotes larger sizes on the side of the market that will help balance its inventory.
* **Multi-Level Quoting:** The bot place orders at multiple price levels on both the bid and ask side of the market, with prices and sizes adjusted based on how far from best bid/asks are.

**TODO:**

 - verify latency effects on mm memory and real market
 - add traders strategy (momentum)
 - set expected value market with stochastic variance - Heston style
 - looks like somewhere there is a bottleneck for longer runs (+3000 steps)