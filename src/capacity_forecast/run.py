"""Run the full analysis: python -m capacity_forecast.run

Daily backtest: twelve times, train on everything before a date and forecast the next 28 days.
Monthly backtest: ten times, train on everything up to a month and forecast the next three months.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .capacity import expected_lost, spread_slots
from .model import DemandModel, same_weekday_average
from .monthly import error_range, estimated_demand, full_months, seasonal_effects, step_forecast
from .simulate import END, NOISE, SERVICES, public_holidays, simulate

HORIZON, ORIGINS = 28, 12
CUTOFFS = pd.date_range("2024-12-01", "2025-09-01", freq="MS")  # last month known to the monthly forecast
STEPS, PROPHET, NAIVE = "Step by step", "Prophet, summed per month", "Same as last month"
WORKERS = min(4, os.cpu_count() or 1)
MODELS = {"Prophet": (False, False), "Prophet + holidays": (True, False), "Prophet + holidays + full days": (True, True)}
BASELINE, BEST = "Same weekday average", "Prophet + holidays + full days"


def forecast_window(job) -> pd.DataFrame:
    """Forecast one service from one start date with every model."""
    data, start = job
    history = data.loc[data["date"] < start, ["date", "bookings", "capacity"]]  # true demand is never passed on
    future = data[(data["date"] >= start) & (data["date"] < start + pd.Timedelta(days=HORIZON))]
    out = [future.assign(model=BASELINE, forecast=same_weekday_average(history, future["date"]), mu=np.nan, sigma=np.nan)]
    for name, (use_holidays, correct) in MODELS.items():
        m = DemandModel(use_holidays, correct).fit(history)
        p = m.predict(future["date"])
        out.append(future.assign(model=name, forecast=p["demand"].to_numpy(), mu=p["mu"].to_numpy(), sigma=m.sigma,
                                 low=p["low"].to_numpy(), high=p["high"].to_numpy()))
    return pd.concat(out).assign(start=start)


def backtest(data: pd.DataFrame) -> pd.DataFrame:
    first = pd.Timestamp(END) - pd.Timedelta(days=HORIZON * ORIGINS - 1)
    jobs = [(data[data["service"] == s], first + pd.Timedelta(days=HORIZON * i)) for s in SERVICES for i in range(ORIGINS)]
    with ProcessPoolExecutor(WORKERS) as pool:
        return pd.concat(pool.map(forecast_window, jobs), ignore_index=True)


def monthly_window(job) -> pd.DataFrame:
    """Forecast three months of one service, using data up to the end of the month `cutoff`."""
    data, cutoff = job
    history = data.loc[data["date"] < cutoff + pd.DateOffset(months=1), ["date", "bookings", "capacity"]]
    model = DemandModel().fit(history)
    per_day = full_months(estimated_demand(history, model))
    steps = step_forecast(per_day, seasonal_effects(model))
    daily = data.set_index("date")["demand"]
    dates = pd.date_range(steps["month"].iloc[0], steps["month"].iloc[-1] + pd.offsets.MonthEnd())
    prophet = pd.Series(model.predict(dates)["demand"].to_numpy(), dates).resample("MS").sum()
    actual = daily.loc[dates[0]:dates[-1]].resample("MS").sum().to_numpy()
    steps = steps.assign(service=data["service"].iloc[0], cutoff=cutoff, actual=actual)
    naive = steps["last_month_per_day"] * steps["month"].dt.days_in_month
    out = [steps.assign(method=m, forecast=v) for m, v in ((STEPS, steps["forecast"]), (PROPHET, prophet.to_numpy()), (NAIVE, naive))]
    return pd.concat(out).assign(error=lambda t: t["forecast"] / t["actual"] - 1)


def monthly_backtest(data: pd.DataFrame) -> pd.DataFrame:
    jobs = [(data[data["service"] == s], c) for s in SERVICES for c in CUTOFFS]
    with ProcessPoolExecutor(WORKERS) as pool:
        return pd.concat(pool.map(monthly_window, jobs), ignore_index=True)


def latest_monthly(m: pd.DataFrame) -> pd.DataFrame:
    """The last monthly forecast, with a range from forecasts whose months had already passed."""
    steps, last = m[m["method"] == STEPS], CUTOFFS[-1]
    known = steps[steps["month"] <= last]
    out = steps[steps["cutoff"] == last].copy()
    width = out["months_ahead"].map(error_range(known))
    return out.assign(low=out["forecast"] * (1 - width), high=out["forecast"] * (1 + width))


def error(forecast, actual) -> float:
    """Total absolute error as a share of the total."""
    return float(np.abs(forecast - actual).sum() / actual.sum())


def accuracy(f: pd.DataFrame) -> pd.DataFrame:
    holiday = f["date"].isin(public_holidays(f["date"].min(), f["date"].max()).index)
    full = f["bookings"] >= f["capacity"]
    rows = {}
    for name in [BASELINE, *MODELS]:
        m = f["model"] == name
        g = f[m]
        seen = np.minimum(g["forecast"], g["capacity"]) if name == BASELINE else \
            g["forecast"] - expected_lost(g["mu"], g["sigma"], g["capacity"])
        rows[name] = {"error": error(g["forecast"], g["demand"]), "bias": g["forecast"].sum() / g["demand"].sum() - 1,
                      "error_holidays": error(*(f.loc[m & holiday, c] for c in ("forecast", "demand"))),
                      "bias_full_days": f.loc[m & full, "forecast"].sum() / f.loc[m & full, "demand"].sum() - 1,
                      "error_bookings": error(seen, g["bookings"]),
                      "in_80_range": np.nan if name == BASELINE else g["demand"].between(g["low"], g["high"]).mean()}
    best = f[f["model"] == BASELINE]  # knowing the true average, only the daily noise is left
    rows["Best possible"] = {"error": error(best["expected"], best["demand"])}
    return pd.DataFrame(rows).T


def lost_and_idle(f: pd.DataFrame) -> pd.DataFrame:
    """Lost demand and idle slots per service, and how close the forecasts came."""
    truth = f[f["model"] == BASELINE]
    out = pd.DataFrame({"demand": truth.groupby("service")["demand"].sum(), "capacity": truth.groupby("service")["capacity"].sum(),
                        "lost": (truth["demand"] - truth["bookings"]).groupby(truth["service"]).sum(),
                        "idle": (truth["capacity"] - truth["bookings"]).groupby(truth["service"]).sum()})
    for name in ("Prophet + holidays", BEST):
        g = f[f["model"] == name]
        out[f"lost: {name}"] = pd.Series(expected_lost(g["mu"], g["sigma"], g["capacity"]), g.index).groupby(g["service"]).sum()
    return out.loc[list(SERVICES)]


def plan(f: pd.DataFrame) -> dict:
    """Spread each week's slots with the forecast, then count lost demand against true demand."""
    out = {}
    truth = f[f["model"] == BASELINE]
    spread = np.sqrt(NOISE**2 + 1 / truth.groupby("service")["expected"].transform("mean"))
    truth = truth.assign(model="Best possible", sigma=spread, mu=np.log(truth["expected"]) - spread**2 / 2)
    f = pd.concat([f, truth], ignore_index=True)
    for name in ("Prophet + holidays", BEST, "Best possible"):
        g = f[f["model"] == name].sort_values(["service", "date"])
        week = (g["date"] - g["start"]).dt.days // 7
        slots = pd.Series(0, g.index)
        for _, w in g.groupby(["service", "start", week]):
            slots[w.index] = spread_slots(w["mu"], w["sigma"].iloc[0], w["capacity"])
        assert slots.sum() == g["capacity"].sum()
        out["Current slots"] = int((g["demand"] - g["capacity"]).clip(lower=0).sum())
        out[name] = int((g["demand"] - slots).clip(lower=0).sum())
    return out


def analysis() -> dict:
    data = simulate()
    f, m = backtest(data), monthly_backtest(data)
    return {"monthly": m, "latest": latest_monthly(m), "data": data, "forecasts": f, "accuracy": accuracy(f), "capacity": lost_and_idle(f), "plan": plan(f)}


def summary(r: dict) -> dict:
    d, f = r["data"], r["forecasts"]
    t = f[f["model"] == BASELINE]
    m, latest = r["monthly"], r["latest"]
    return {"monthly_error": m["error"].abs().groupby([m["method"], m["months_ahead"]]).mean().unstack().to_dict("index"),
            "monthly_bias": m.groupby("method")["error"].mean().to_dict(),
            "latest_monthly_in_range": int(latest["actual"].between(latest["low"], latest["high"]).sum()),
            "latest_monthly_example": latest[latest["service"] == "Dermatology"].iloc[-1].drop("cutoff").map(
                lambda v: str(v.date()) if isinstance(v, pd.Timestamp) else v).to_dict(),
            "rows": len(d), "test_days": t["date"].nunique(), "full_day_share": (t["bookings"] >= t["capacity"]).mean(),
            "accuracy": r["accuracy"].to_dict("index"), "capacity": r["capacity"].to_dict("index"),
            "capacity_total": r["capacity"].sum().to_dict(), "lost_after_planning": r["plan"],
            "error_by_service": {s: error(g["forecast"], g["demand"]) for s, g in f[f["model"] == BEST].groupby("service")}}


def main() -> None:
    from . import plots
    root = Path(__file__).resolve().parents[2]
    result = analysis()
    plots.save_all(result, root / "figures")
    text = json.dumps(summary(result), indent=2, default=lambda v: v.item()).replace("NaN", "null")
    (root / "figures" / "metrics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
