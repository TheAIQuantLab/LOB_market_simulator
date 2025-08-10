"""Common Agent base class and helpers."""

from typing import Optional


class Agent:
    """
    Lightweight base class for agents. Keeps identity, cash, inventory and P/L history.
    Subclasses should implement process_fill and any decision methods they need.
    """
    def __init__(self, agent_id: str, initial_cash: float = 1_000_000.0):
        self.agent_id = agent_id
        self.cash = float(initial_cash)
        self.inventory = 0
        self.pl_history = []

    def get_current_pl(self, current_price: Optional[float]) -> float:
        """
        Simple mark-to-market using provided price. If price is None, caller may
        fallback to another reference price.
        """
        price = 0.0 if current_price is None else float(current_price)
        return self.cash + self.inventory * price

    # Helper method for subclasses to apply fills consistently.
    def _apply_fill(self, side: str, price: float, size: int):
        """
        Update cash and inventory based on a fill side ('BUY' or 'SELL').
        BUY  => pay cash, increase inventory
        SELL => receive cash, decrease inventory
        """
        if side == "BUY":
            self.cash -= price * size
            self.inventory += size
        else:
            self.cash += price * size
            self.inventory -= size
