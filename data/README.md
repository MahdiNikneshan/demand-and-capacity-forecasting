# Data

There are no data files. `src/capacity_forecast/simulate.py` generates three years of daily data (2023 to 2025) for four services of a made-up clinic network, from a fixed random seed.

| Column | Meaning |
|---|---|
| `demand` | Patients who wanted an appointment. A real clinic does not see this |
| `expected` | The average behind the random demand. Used only to calculate the best possible result |
| `capacity` | Available slots |
| `bookings` | The lower of demand and capacity |

Demand has growth, a weekly pattern with busy Mondays, a yearly pattern, Dutch public holidays and random noise. Slots are reviewed twice a year and are the same from Monday to Friday. All numbers are invented and do not come from any clinic.
