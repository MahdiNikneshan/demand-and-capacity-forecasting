"""Synthetic daily demand, capacity and bookings for a made-up clinic network. No real data."""
import holidays
import numpy as np
import pandas as pd

START, END = "2023-01-01", "2025-12-31"
# service: (demand per day at the start, yearly growth, winter effect, slots per day compared with demand)
SERVICES = {"General practice": (110, 0.10, 0.12, 1.06), "Dermatology": (45, 0.18, -0.10, 1.10),
            "Physiotherapy": (60, 0.04, 0.03, 1.22), "Mental health": (35, 0.22, 0.08, 1.02)}
DEMAND_BY_WEEKDAY = np.array([1.28, 1.12, 1.05, 1.02, 0.98, 0.80, 0.75])  # Monday first
SLOTS_BY_WEEKDAY = np.array([1.08, 1.08, 1.08, 1.08, 1.08, 0.80, 0.80])
NOISE = 0.10


def public_holidays(start, end) -> pd.Series:
    """Dutch public holidays: date -> name."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = holidays.country_holidays("NL", years=range(start.year, end.year + 1))
    s = pd.Series({pd.Timestamp(d): name for d, name in sorted(days.items())}, dtype=object)
    return s[(s.index >= start) & (s.index <= end)]


def simulate(seed: int = 7) -> pd.DataFrame:
    """One row per service and day.

    `demand` is how many patients wanted an appointment. A real clinic only sees `bookings`,
    which cannot be higher than `capacity`. `expected` is the average behind the random demand.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END)
    years = np.arange(len(dates)) / 365.25
    winter = np.cos(2 * np.pi * (dates.day_of_year.to_numpy() - 20) / 365.25)
    names = public_holidays(START, END)
    drop = {name: rng.uniform(0.35, 0.75) for name in names.unique()}  # each holiday has its own effect
    holiday = np.array([drop[names[d]] if d in names.index else 1.0 for d in dates])
    after = np.array([1.2 if d - pd.Timedelta(days=1) in names.index and d not in names.index else 1.0 for d in dates])

    parts = []
    for service, (base, growth, winter_effect, slack) in SERVICES.items():
        trend = base * (1 + growth) ** years
        mean = trend * DEMAND_BY_WEEKDAY[dates.day_of_week] * np.exp(winter_effect * winter) * holiday * after
        demand = rng.poisson(mean * rng.lognormal(-NOISE**2 / 2, NOISE, len(dates)))
        # Slots are only reviewed twice a year, are flat over the week, and are halved on holidays.
        step = base * (1 + growth) ** (np.floor(years * 2) / 2)
        slots = step * slack * SLOTS_BY_WEEKDAY[dates.day_of_week] * np.where(holiday < 1, 0.5, 1)
        capacity = np.round(slots).astype(int)
        parts.append(pd.DataFrame({"service": service, "date": dates, "expected": mean, "demand": demand, "capacity": capacity,
                                   "bookings": np.minimum(demand, capacity)}))
    return pd.concat(parts, ignore_index=True)
