from src.simulator import Simulation
from src.visuals import plot_price_history, plot_mm_pl, animate_order_book_bars

if __name__ == "__main__":
    NUM_STEPS = 10000
    NUM_TRADERS = 100
    TICK_SIZE = 1

    sim = Simulation(NUM_STEPS, NUM_TRADERS, tick_size=TICK_SIZE, debug_mode=False)
    sim.run()

    # Plotting / animation
    plot_price_history(sim.time_history, sim.price_history, sim.expected_value_history)
    plot_mm_pl(sim.time_history, sim.market_makers)
    animate_order_book_bars(sim.lob_history, sim.price_history, sim.num_steps, sim.market_makers, interval=100, tick_size=TICK_SIZE)