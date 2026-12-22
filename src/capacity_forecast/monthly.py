"""A monthly forecast that can be explained line by line.

    1. Take the last full month: demand per day.
    2. Remove the seasonal effect of that month.
    3. Grow the result by the average monthly growth of the last year.
    4. Add the seasonal effect of the month to forecast.
    5. Multiply by the number of days.
"""
import numpy as np
import pandas as pd

from .capacity import demand_when_full
from .model import DemandModel


def estimated_demand(history: pd.DataFrame, model: DemandModel) -> pd.Series:
    """Bookings per date, with fully booked days replaced by the demand the model expects there."""
    h = history.sort_values("date")
    filled = demand_when_full(model.predict(h["date"])["mu"], model.sigma, h["capacity"])
    return pd.Series(np.where(h["bookings"] >= h["capacity"], filled, h["bookings"]), pd.DatetimeIndex(h["date"]))


def full_months(daily: pd.Series) -> pd.Series:
    """Average per day for each month that has every day."""
    m = daily.resample("MS").agg(["mean", "count"])
    return m.loc[m["count"] == m.index.days_in_month, "mean"]


def seasonal_effects(model: DemandModel) -> pd.Series:
    """How far each month (1 to 12) is above or below the yearly average, as a factor."""
    days = pd.date_range("2025-01-01", "2025-12-31")
    yearly = np.exp(model.component("yearly", days))
    return pd.Series(yearly / yearly.mean()).groupby(days.month).mean()


def step_forecast(per_day: pd.Series, effects: pd.Series, horizon: int = 3, growth_months: int = 12) -> pd.DataFrame:
    """Forecast the months after the last one in `per_day`, keeping every step as a column."""
    if len(per_day) <= growth_months:
        raise ValueError(f"Need more than {growth_months} full months, got {len(per_day)}")
    level = per_day / per_day.index.month.map(effects)
    growth = (level.iloc[-1] / level.iloc[-1 - growth_months]) ** (1 / growth_months) - 1
    ahead = np.arange(1, horizon + 1)
    months = pd.DatetimeIndex([per_day.index[-1] + pd.DateOffset(months=int(k)) for k in ahead])
    out = pd.DataFrame({"month": months, "months_ahead": ahead, "last_month_per_day": per_day.iloc[-1],
                        "without_season": level.iloc[-1], "monthly_growth": growth})
    out["after_growth"] = level.iloc[-1] * (1 + growth) ** ahead
    out["seasonal_effect"] = effects.loc[months.month].to_numpy() - 1
    out["per_day"] = out["after_growth"] * (1 + out["seasonal_effect"])
    out["forecast"] = out["per_day"] * months.days_in_month
    return out


def error_range(errors: pd.DataFrame, share: float = 0.8) -> pd.Series:
    """Per number of months ahead: the relative error that `share` of past forecasts stayed within."""
    return errors["error"].abs().groupby(errors["months_ahead"]).quantile(share)
