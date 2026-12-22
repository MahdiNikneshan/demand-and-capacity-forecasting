# Demand and capacity forecasting for clinics

A clinic only sees the appointments that were booked. On a fully booked day, the patients who could not get a slot are missing from the data, so a forecast trained on bookings is too low exactly where more slots are needed. This project forecasts the real demand, compares it with capacity, and serves the result through a small API.

**All data is synthetic.** The clinic network is made up. The results show how the method behaves, not how a real clinic performs.

![Lost demand per service](figures/lost_demand.png)

## Approach

1. **Daily forecast** with Prophet on log demand: trend, weekly and yearly patterns, and Dutch public holidays.
2. **Correction for full days.** On a full day we only know that demand was at least the number of slots. The model fills in the expected demand, fits again, and repeats (EM for censored data).
3. **Demand against capacity:** expected lost demand and idle slots per day, using the whole range of the forecast.
4. **Better spread of the same slots** over the week, with no day changing by more than 30%.
5. **Monthly forecast in five steps** that a manager can follow, with a range based on past errors.

## Results

### Daily: twelve forecasts of 28 days in 2025, four services

| | Error | Bias | Error on holidays | True demand inside the 80% range |
|---|---|---|---|---|
| Same weekday average | 15.2% | -5.7% | 55% | |
| Prophet | 14.2% | -4.9% | 51% | 74% |
| Prophet + holidays | 13.1% | -4.8% | 27% | 63% |
| **Prophet + holidays + full days** | **12.4%** | **+1.5%** | **25%** | **82%** |
| Best possible | 11.8% | | | |

Error is the total absolute error divided by total demand. Best possible means knowing the true average, so only random daily noise is left. 36% of the test days were fully booked.

![Forecast demand against slots](figures/demand_and_slots.png)

### Monthly: average error by months ahead

| | 1 month | 2 months | 3 months |
|---|---|---|---|
| Same as last month | 4.1% | 5.5% | 7.4% |
| Step by step | 4.2% | 5.1% | 5.8% |
| Prophet, summed per month | 3.7% | 4.6% | 5.1% |

![One monthly forecast, step by step](figures/monthly_steps.png)

### What I learned

- **Uncorrected forecasts hide most of the problem.** 6,086 patients could not book in the test period. The forecast without the correction expected 2,031.
- **The correction overshoots.** It expected 7,561, which is 24% too high. A forecast that is about 5% too high can nearly double the lost demand, so this number needs a range and a careful reader.
- **Spreading slots better helps a little.** With the same slots per week, lost demand falls by 12%. Knowing the true average would give 15%. The rest needs more slots or patients who can move to another day.
- **The correction hardly changes that plan.** Without it, lost demand falls by 11%. It matters for how many slots are needed, less for which day they go to.
- **The simple monthly forecast costs little accuracy.** It is 0.4 to 0.7 points worse than Prophet, and anyone can check it by hand. One month ahead, repeating last month is just as good.
- **Ranges based on past errors were too narrow.** Aiming for 80%, the last monthly forecast had 7 of 12 results inside the range.

## Run it

You need Python 3.10 or newer.

```bash
make setup      # virtual environment and packages
make run        # full analysis, about two minutes
make test       # unit tests
make notebook   # re-run the walkthrough notebook
```

Start with [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) for the full story.

### API

```bash
docker build -t capacity-forecast .
docker run --rm -p 127.0.0.1:8000:8000 capacity-forecast
```

In a second terminal:

```bash
.venv/bin/python examples/make_request.py > request.json
curl -X POST localhost:8000/forecast -H "Content-Type: application/json" -d @request.json
```

You get demand, an 80% range, lost demand and idle slots for each day. Interactive documentation is at `localhost:8000/docs`.

## Structure

| Path | Contents |
|---|---|
| `src/capacity_forecast/simulate.py` | Synthetic demand, slots and bookings |
| `src/capacity_forecast/model.py` | Prophet model and the correction for full days |
| `src/capacity_forecast/capacity.py` | Lost demand, idle slots and spreading slots |
| `src/capacity_forecast/monthly.py` | Monthly forecast in five steps |
| `src/capacity_forecast/run.py` | Both backtests |
| `src/capacity_forecast/api.py` | FastAPI service |
| `tests/` | Unit tests, including a check that no model sees the future or the true demand |

## Limitations

- Patients who find no slot are counted as lost. In practice some book another day, which also adds to demand later.
- The simulator and the model both use log-normal noise and patterns that multiply. Real demand will fit less well.
- The range covers daily noise, not uncertainty about future growth.
- No-shows and cancellations are not included.
- The API fits a model on every request and has no login. It is a demonstration, not a production service.

## Stack

Python, Prophet, pandas, SciPy, FastAPI, Docker, matplotlib, pytest
