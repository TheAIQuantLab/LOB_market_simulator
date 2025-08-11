# src/order.py
import random

class Order:
    """
    Represents a single order. Intended to be small and efficient.
    """
    __slots__ = ("order_id", "agent_id", "side", "price", "size", "initial_size",
                 "timestamp", "order_type")

    def __init__(self, agent_id: str, side: str, price: float, size: int, order_type: str, timestamp: int) -> None:
        self.order_id = f"{agent_id}-{timestamp}-{random.randint(0, 1<<30)}"
        self.agent_id = agent_id
        self.side = side  # 'BUY' / 'SELL'
        self.price = price
        self.size = size
        self.initial_size = size
        self.timestamp = timestamp
        self.order_type = order_type  # 'MARKET' / 'LIMIT'

    def __repr__(self) -> str:
        return f"Order({self.order_id}, {self.agent_id}, {self.side}, {self.price:.2f}, {self.size})"

    def __lt__(self, other: 'Order') -> bool:
        # time priority (lower timestamp => higher priority)
        return self.timestamp < other.timestamp