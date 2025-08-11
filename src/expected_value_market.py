# src/expected_value_market.py
import numpy as np


class ExpectedValueMarket:
    """
    Simple Brownian motion expected-value (mu) model.
    """
    def __init__(self, initial_price: float, step_std: float = 0.01) -> None:
        self.mu = initial_price
        self.step_std = step_std

    def update_mu(self) -> float:
        """Apply one Brownian increment and return the updated mu."""
        self.mu += np.random.normal(0.0, self.step_std)
        return self.mu