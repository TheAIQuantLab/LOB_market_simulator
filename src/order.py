import random

# lightweight Order object
class Order:
    """
    Represents a single order. Intended to be small and efficient.
    """
    __slots__ = ("order_id", "agent_id", "side", "price", "size", "initial_size",
                 "timestamp", "order_type", "status")

    def __init__(self, agent_id: str, side: str, price: float, size: int, order_type: str, timestamp: int):
        self.order_id = f"{agent_id}-{timestamp}-{random.randint(0, 1<<30)}"
        self.agent_id = agent_id
        self.side = side  # 'BUY' / 'SELL'
        self.price = float(price)
        self.size = int(size)
        self.initial_size = int(size)
        self.timestamp = int(timestamp)
        self.order_type = order_type  # 'MARKET' / 'LIMIT'
        self.status = "OPEN"  # OPEN / CANCELLED / FILLED

    def __repr__(self):
        return f"Order({self.order_id}, {self.agent_id}, {self.side}, {self.price:.2f}, {self.size}, status='{self.status}')"

    def __lt__(self, other):
        # time priority (lower timestamp => higher priority)
        return self.timestamp < other.timestamp
