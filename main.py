from src.simulator import Simulation
from src.visuals import plot_price_history, plot_mm_pl, animate_order_book_bars

if __name__ == "__main__":
    NUM_STEPS = 20000
    NUM_TRADERS = 20
    NUM_MARKET_MAKERS = 2
    TICK_SIZE = 1

    sim = Simulation(NUM_STEPS, NUM_TRADERS, NUM_MARKET_MAKERS, tick_size=TICK_SIZE, debug_mode=False)
    sim.run(latency_for_mms=2)

    # Plotting / animation
    plot_price_history(sim.time_history, sim.price_history, sim.expected_value_history)
    plot_mm_pl(sim.time_history, sim.market_makers)
    animate_order_book_bars(sim.lob_history, sim.price_history, sim.num_steps, tick_size=TICK_SIZE)
