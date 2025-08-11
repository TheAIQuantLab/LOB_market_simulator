import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm
import numpy as np
from matplotlib.gridspec import GridSpec


def plot_price_history(time_history, price_history, expected_value_history, title="Mid-Price Over Time"):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(time_history, price_history, label="Mid-Price", linewidth=2)
    ax.plot(time_history, expected_value_history, label=r"Expected Value ($\mu$)", linestyle='--')
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Time (steps)", fontsize=14)
    ax.set_ylabel("Price ($)", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_mm_pl(time_history, market_makers):
    fig, ax = plt.subplots(figsize=(12, 6))
    for mm in market_makers:
        ax.plot(time_history, mm.pl_history, label=f"P/L of {mm.agent_id}", linewidth=2)
    ax.set_title("Market Maker P/L Over Time", fontsize=16)
    ax.set_xlabel("Time (steps)", fontsize=14)
    ax.set_ylabel("P/L ($)", fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def animate_order_book_bars(lob_history, price_history, num_steps, market_makers, interval=50, tick_size=5.0):
    fig, ax = plt.subplots(figsize=(10, 6))
    mm_ids = sorted([mm.agent_id for mm in market_makers])
    num_mms = len(mm_ids)
    
    red_tones = cm.Reds(np.linspace(0.4, 1.0, num_mms))
    green_tones = cm.Greens(np.linspace(0.4, 1.0, num_mms))

    mm_colors = {}
    for i, mm_id in enumerate(mm_ids):
        mm_colors[mm_id] = {'SELL': red_tones[i], 'BUY': green_tones[i]}

    def update(frame):
        ax.clear()
        if frame >= len(lob_history):
            return

        bids_by_price, asks_by_price = lob_history[frame]
        mid_price = price_history[frame]

        # Plot bids as stacked bars
        bid_prices = sorted(bids_by_price.keys())
        for price in bid_prices:
            bottom = 0
            orders = bids_by_price[price]
            # Deques provide time priority, so iterating through them plots oldest first
            for order in orders:
                volume = order.size
                ax.bar(price, volume, width=tick_size * 0.8, bottom=bottom,
                       align='center', color=mm_colors[order.agent_id]['BUY'])
                bottom += volume

        # Plot asks as stacked bars
        ask_prices = sorted(asks_by_price.keys())
        for price in ask_prices:
            bottom = 0
            orders = asks_by_price[price]
            for order in orders:
                volume = order.size
                ax.bar(price, volume, width=tick_size * 0.8, bottom=bottom,
                       align='center', color=mm_colors[order.agent_id]['SELL'])
                bottom += volume

        # Create custom legend handles
        legend_handles = []
        for mm_id in mm_ids:
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, fc=mm_colors[mm_id]['BUY'], ec='black'))
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, fc=mm_colors[mm_id]['SELL'], ec='black'))
        
        legend_labels = [f"Bids: {mm_id}" for mm_id in mm_ids] + [f"Asks: {mm_id}" for mm_id in mm_ids]
        
        #ax.legend(legend_handles, legend_labels, fontsize=12)

        ax.axvline(mid_price, linestyle='--', linewidth=2, color='gray', label=f'Mid-Price: ${mid_price:,.2f}')
        ax.set_title(f"Order Book at Time Step {frame}")
        ax.set_xlabel("Price ($)")
        ax.set_ylabel("Total Volume")
        ax.grid(True, linestyle='--', alpha=0.6)
        
        max_volume = 0
        for price in bids_by_price:
            max_volume = max(max_volume, sum(o.size for o in bids_by_price[price]))
        for price in asks_by_price:
            max_volume = max(max_volume, sum(o.size for o in asks_by_price[price]))
            
        ax.set_ylim(0, max(50, max_volume + 5))

    ani = animation.FuncAnimation(fig, update, frames=num_steps, interval=interval, blit=False)

    # Save animation as GIF
    writer = animation.PillowWriter(fps=10)
    ani.save("OB_animation.gif", writer=writer)

    plt.show()

def create_simulation_animation(
    time_history: list[float],
    price_history: list[float],
    expected_value_history: list[float],
    lob_history: list[tuple],
    market_makers: list,
    bid_ask_history: list[dict], # Added this new parameter
    num_steps: int,
    tick_size: float,
    filename: str = "simulation_animation.gif",
    interval: int = 50,
    N: int = 100
):
    """
    Creates and saves a GIF animation of the trading simulation.

    The animation figure is divided into three subplots:
    1. Top: Best Bid and Best Ask movement over time.
    2. Bottom Left: P/L (Profit/Loss) of all market makers over time.
    3. Bottom Right: Bar plot of the Limit Order Book (LOB) at each step.

    Args:
        time_history (list[float]): A list of time steps.
        price_history (list[float]): A list of mid-prices at each step.
        expected_value_history (list[float]): A list of expected fundamental values.
        lob_history (list[tuple]): A list of tuples, where each tuple contains the
                                     bids and asks dictionary for a given step.
        market_makers (list): A list of MarketMaker objects.
        bid_ask_history (list[dict]): A list of dictionaries with best bids and asks.
        num_steps (int): The total number of steps in the simulation.
        tick_size (float): The minimum price increment.
        filename (str, optional): The filename for the output GIF. Defaults to "simulation_animation.gif".
        interval (int, optional): Delay between frames in milliseconds. Defaults to 50.
    """
    # take only 100 first from the data
    time_history = time_history[:N]
    price_history = price_history[:N]
    expected_value_history = expected_value_history[:N]
    lob_history = lob_history[:N]
    market_makers = market_makers[:N]
    bid_ask_history = bid_ask_history[:N]

    # Create the main figure and a GridSpec to arrange the subplots
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    ax_price = fig.add_subplot(gs[0, :])  # Top subplot spans both columns
    ax_pl = fig.add_subplot(gs[1, 0])     # Bottom-left subplot
    ax_lob = fig.add_subplot(gs[1, 1])    # Bottom-right subplot

    # Set up colors for market makers
    mm_ids = sorted([mm.agent_id for mm in market_makers])
    num_mms = len(mm_ids)
    red_tones = cm.Reds(np.linspace(0.4, 1.0, num_mms))
    green_tones = cm.Greens(np.linspace(0.4, 1.0, num_mms))
    mm_colors = {mm_id: {'SELL': red_tones[i], 'BUY': green_tones[i]} for i, mm_id in enumerate(mm_ids)}

    # Extract best bid and best ask histories
    best_bid_history = [data['bids'] for data in bid_ask_history]
    best_ask_history = [data['asks'] for data in bid_ask_history]

    def update(frame):
        # Clear all axes for the new frame
        ax_price.clear()
        ax_pl.clear()
        ax_lob.clear()

        if frame >= num_steps:
            return

        # -----------------
        # Top Subplot: Best Bid and Best Ask
        # -----------------
        ax_price.set_title("Best Bid and Best Ask Movement", fontsize=14)
        ax_price.set_xlabel("Time (steps)")
        ax_price.set_ylabel("Price ($)")
        ax_price.grid(True, linestyle='--', alpha=0.7)
        # Plot best bid and best ask history up to the current frame
        ax_price.plot(time_history[:frame+1], best_bid_history[:frame+1], label="Best Bid", linewidth=2, color='green')
        ax_price.plot(time_history[:frame+1], best_ask_history[:frame+1], label="Best Ask", linewidth=2, color='red')
        ax_price.plot(time_history[:frame+1], expected_value_history[:frame+1], label=r"Expected Value ($\mu$)", linestyle='--')
        ax_price.legend()

        # -----------------
        # Bottom-Left Subplot: Market Maker P/L
        # -----------------
        ax_pl.set_title("Market Maker P/L", fontsize=14)
        ax_pl.set_xlabel("Time (steps)")
        ax_pl.set_ylabel("P/L ($)")
        ax_pl.grid(True, linestyle='--', alpha=0.7)
        # Plot P/L for each market maker up to the current frame
        for mm in market_makers:
            ax_pl.plot(time_history[:frame+1], mm.pl_history[:frame+1], label=f"{mm.agent_id}", linewidth=2)
        ax_pl.legend()

        # -----------------
        # Bottom-Right Subplot: Limit Order Book
        # -----------------
        bids_by_price, asks_by_price = lob_history[frame]
        mid_price = (best_bid_history[frame] + best_ask_history[frame]) / 2 if best_bid_history[frame] and best_ask_history[frame] else None
        ax_lob.set_title(f"Order Book at Step {frame}", fontsize=14)
        ax_lob.set_xlabel("Price ($)")
        ax_lob.set_ylabel("Total Volume")
        ax_lob.grid(True, linestyle='--', alpha=0.6)

        # Plot bids as stacked bars
        bid_prices = sorted(bids_by_price.keys())
        for price in bid_prices:
            bottom = 0
            orders = bids_by_price[price]
            for order in orders:
                volume = order.size
                ax_lob.bar(price, volume, width=tick_size * 0.8, bottom=bottom,
                            align='center', color=mm_colors[order.agent_id]['BUY'])
                bottom += volume

        # Plot asks as stacked bars
        ask_prices = sorted(asks_by_price.keys())
        for price in ask_prices:
            bottom = 0
            orders = asks_by_price[price]
            for order in orders:
                volume = order.size
                ax_lob.bar(price, volume, width=tick_size * 0.8, bottom=bottom,
                            align='center', color=mm_colors[order.agent_id]['SELL'])
                bottom += volume

        # Custom legend for LOB
        legend_handles = []
        for mm_id in mm_ids:
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, fc=mm_colors[mm_id]['BUY'], ec='black'))
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, fc=mm_colors[mm_id]['SELL'], ec='black'))
        legend_labels = [f"Bids: {mm_id}" for mm_id in mm_ids] + [f"Asks: {mm_id}" for mm_id in mm_ids]
        ax_lob.legend(legend_handles, legend_labels, loc='upper right', fontsize=8)

        # Add mid-price line to the LOB plot
        if mid_price is not None:
            ax_lob.axvline(mid_price, linestyle='--', linewidth=2, color='gray', label=f'Mid-Price: ${mid_price:.2f}')
        ax_lob.legend()
        
        # Set a reasonable y-limit for the LOB
        max_volume = 0
        for price in bids_by_price:
            max_volume = max(max_volume, sum(o.size for o in bids_by_price[price]))
        for price in asks_by_price:
            max_volume = max(max_volume, sum(o.size for o in asks_by_price[price]))
        ax_lob.set_ylim(0, max(50, max_volume + 5))

        fig.suptitle(f"Trading Simulation at Step {frame}", fontsize=16)
        plt.tight_layout()

    # Create the animation
    anim = animation.FuncAnimation(fig, update, frames=N, interval=interval, blit=False)
    
    # Save the animation to a GIF file
    writer = animation.PillowWriter(fps=10)
    anim.save(filename, writer=writer)

    plt.show()