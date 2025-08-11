from src.simulator import Simulation
from src.visuals import plot_price_history, plot_mm_pl, animate_order_book_bars, create_simulation_animation

if __name__ == "__main__":
    NUM_STEPS = 100
    NUM_TRADERS = 100
    TICK_SIZE = 1.0
    INITIAL_PRICE = 10_000.0

    sim = Simulation(
        num_steps=NUM_STEPS,
        num_traders=NUM_TRADERS,
        tick_size=TICK_SIZE,
        initial_price=INITIAL_PRICE,
        debug_mode=False
    )
    sim.run()

    plot_price_history(sim.time_history, sim.price_history, sim.expected_value_history)
    plot_mm_pl(sim.time_history, sim.market_makers)
    animate_order_book_bars(sim.lob_history, sim.price_history, sim.num_steps, sim.market_makers, interval=100, tick_size=TICK_SIZE)
    create_simulation_animation(
        time_history=sim.time_history,
        price_history=sim.price_history,
        expected_value_history=sim.expected_value_history,
        lob_history=sim.lob_history,
        market_makers=sim.market_makers,
        bid_ask_history=sim.bid_ask_history,
        num_steps=sim.num_steps,
        tick_size=TICK_SIZE,
        interval=25
    )
