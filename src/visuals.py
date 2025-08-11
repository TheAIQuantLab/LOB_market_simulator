import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.cm as cm
import numpy as np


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
        mm_colors[mm_id] = {'BUY': red_tones[i], 'SELL': green_tones[i]}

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
    plt.show()