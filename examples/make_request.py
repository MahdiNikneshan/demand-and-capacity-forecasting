"""Print an example request for the API, from the synthetic data."""
import json

import pandas as pd

from capacity_forecast.simulate import simulate

d = simulate()
d = d[d["service"] == "Dermatology"].assign(day=lambda t: t["date"].dt.strftime("%Y-%m-%d"))
past, future = d[d["date"] < "2025-12-01"], d[(d["date"] >= "2025-12-01") & (d["date"] < pd.Timestamp("2025-12-15"))]
print(json.dumps({
    "history": [{"date": a, "bookings": b, "capacity": c} for a, b, c in zip(past["day"], past["bookings"], past["capacity"])],
    "future": [{"date": a, "capacity": c} for a, c in zip(future["day"], future["capacity"])]}))
