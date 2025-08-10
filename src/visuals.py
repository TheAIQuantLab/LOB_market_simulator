import matplotlib.pyplot as plt
import matplotlib.animation as animation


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


def animate_order_book_bars(lob_history, price_history, num_steps, interval=50, tick_size=5.0):
    fig, ax = plt.subplots(figsize=(10, 6))

    def update(frame):
        ax.clear()
        if frame >= len(lob_history):
            return

        bids_dict, asks_dict = lob_history[frame]
        mid_price = price_history[frame]

        if bids_dict:
            ax.bar(list(bids_dict.keys()), list(bids_dict.values()), width=tick_size * 0.8, align='center', label='Bids')
        if asks_dict:
            ax.bar(list(asks_dict.keys()), list(asks_dict.values()), width=tick_size * 0.8, align='center', label='Asks')

        ax.axvline(mid_price, linestyle='--', linewidth=1, label=f'Mid-Price: ${mid_price:,.2f}')
        ax.set_title(f"Order Book at Time Step {frame}")
        ax.set_xlabel("Price ($)")
        ax.set_ylabel("Total Volume")
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        max_volume = max(list(bids_dict.values()) + list(asks_dict.values()) + [0])
        ax.set_ylim(0, max(50, max_volume + 5))

    ani = animation.FuncAnimation(fig, update, frames=num_steps, interval=interval, blit=False)
    plt.show()
