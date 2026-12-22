"""Compare demand with capacity: lost demand, idle slots, and a better spread of the same slots."""
import numpy as np
from scipy.stats import norm


def expected_lost(mu, sigma, capacity) -> np.ndarray:
    """Expected demand above capacity, when log demand is normal(mu, sigma)."""
    mu, capacity = np.asarray(mu, float), np.asarray(capacity, float)
    d = (mu - np.log(np.maximum(capacity, 1e-9))) / sigma
    return np.exp(mu + sigma**2 / 2) * norm.cdf(d + sigma) - capacity * norm.cdf(d)


def expected_idle(mu, sigma, capacity) -> np.ndarray:
    """Expected slots that stay empty."""
    return np.asarray(capacity, float) - np.exp(np.asarray(mu, float) + sigma**2 / 2) + expected_lost(mu, sigma, capacity)


def spread_slots(mu, sigma, current, max_change: float = 0.3) -> np.ndarray:
    """Spread the same total number of slots over the days to lose as little demand as possible.

    Each slot goes to the day where it is most likely to be used. No day changes by more than `max_change`.
    """
    mu, current = np.asarray(mu, float), np.asarray(current, int)
    slots = np.ceil(current * (1 - max_change)).astype(int)
    highest = np.floor(current * (1 + max_change)).astype(int)
    for _ in range(current.sum() - slots.sum()):
        chance_used = norm.sf((np.log(slots + 1) - mu) / sigma)
        chance_used[slots >= highest] = -1
        slots[np.argmax(chance_used)] += 1
    return slots


def demand_when_full(mu, sigma, capacity) -> np.ndarray:
    """Expected demand on a day when all slots were booked, so demand was at least the capacity."""
    mu = np.asarray(mu, float)
    a = (np.log(np.asarray(capacity, float)) - mu) / sigma
    return np.exp(mu + sigma**2 / 2 + norm.logsf(a - sigma) - norm.logsf(a))
