"""Prophet on log demand, with a correction for fully booked days."""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

logging.getLogger("prophet.plot").setLevel(logging.CRITICAL)  # no message about the optional plotly
from prophet import Prophet  # noqa: E402

from .simulate import public_holidays  # noqa: E402

for name in ("prophet", "cmdstanpy"):
    logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger(name).propagate = False


@dataclass
class DemandModel:
    """After `fit`, log demand on a day is normal with mean `predict(...)` and spread `sigma`."""
    use_holidays: bool = True
    correct_full_days: bool = True
    iterations: int = 6

    def fit(self, history: pd.DataFrame) -> "DemandModel":
        """`history` needs date, bookings and capacity."""
        h = history.sort_values("date")
        observed = np.log(np.maximum(h["bookings"].to_numpy(float), 0.5))
        full = (h["bookings"] >= h["capacity"]).to_numpy() & self.correct_full_days
        self._fit_prophet(h["date"], observed)
        fitted = self._mean(h["date"])
        self.sigma = float(np.std(observed - fitted))
        if not full.any():
            return self
        # On a full day we only know that demand was at least the capacity. Fill in the expected
        # demand given that, fit again, and repeat (EM for censored data).
        for _ in range(self.iterations):
            a = (observed[full] - fitted[full]) / self.sigma
            ratio = np.exp(norm.logpdf(a) - norm.logsf(a))
            y = observed.copy()
            y[full] = fitted[full] + self.sigma * ratio
            hidden_variance = self.sigma**2 * np.clip(1 + a * ratio - ratio**2, 0, 1)
            self._fit_prophet(h["date"], y)
            fitted = self._mean(h["date"])
            self.sigma = float(np.sqrt((np.sum((y - fitted) ** 2) + hidden_variance.sum()) / len(y)))
        return self

    def _fit_prophet(self, dates, y) -> None:
        days = None
        if self.use_holidays:
            # One shared effect: every holiday is seen only a few times, too few for its own estimate.
            names = public_holidays(dates.min(), dates.max() + pd.Timedelta(days=400))
            days = pd.DataFrame({"holiday": "public_holiday", "ds": names.index, "lower_window": 0, "upper_window": 1})
        long_enough = (dates.max() - dates.min()).days >= 540
        self._prophet = Prophet(holidays=days, weekly_seasonality=True, daily_seasonality=False,
                                yearly_seasonality=3 if long_enough else False, uncertainty_samples=0)
        self._prophet.fit(pd.DataFrame({"ds": np.asarray(dates), "y": y}))

    def _mean(self, dates) -> np.ndarray:
        return self.component("yhat", dates)

    def component(self, name: str, dates) -> np.ndarray:
        """One part of the Prophet forecast on the log scale, such as "yearly" or "trend"."""
        return self._prophet.predict(pd.DataFrame({"ds": np.asarray(dates)}))[name].to_numpy()

    def predict(self, dates) -> pd.DataFrame:
        """Expected demand and an 80% range per date."""
        mu = self._mean(dates)
        z = norm.ppf(0.9)
        return pd.DataFrame({"date": np.asarray(dates), "mu": mu, "demand": np.exp(mu + self.sigma**2 / 2),
                             "low": np.exp(mu - z * self.sigma), "high": np.exp(mu + z * self.sigma)})


def same_weekday_average(history: pd.DataFrame, dates, weeks: int = 4) -> np.ndarray:
    """Simple baseline: average bookings on the same weekday in the last weeks."""
    recent = history.sort_values("date").tail(7 * weeks)
    return pd.DatetimeIndex(dates).day_of_week.map(recent.groupby(recent["date"].dt.day_of_week)["bookings"].mean()).to_numpy(float)
