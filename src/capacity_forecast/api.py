"""A small forecast service: uvicorn capacity_forecast.api:app"""
import datetime as dt

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from .capacity import expected_idle, expected_lost
from .model import DemandModel

app = FastAPI(title="Demand and capacity forecast")


class PastDay(BaseModel):
    date: dt.date
    bookings: int = Field(ge=0)
    capacity: int = Field(ge=1)

    @model_validator(mode="after")
    def bookings_fit(self):
        if self.bookings > self.capacity:
            raise ValueError("bookings cannot be higher than capacity")
        return self


class FutureDay(BaseModel):
    date: dt.date
    capacity: int = Field(ge=1)


class Request(BaseModel):
    history: list[PastDay] = Field(min_length=56, max_length=4000)
    future: list[FutureDay] = Field(min_length=1, max_length=92)

    @model_validator(mode="after")
    def dates_make_sense(self):
        past, future = [d.date for d in self.history], [d.date for d in self.future]
        if len(set(past)) < len(past) or len(set(future)) < len(future):
            raise ValueError("each date can appear only once")
        if min(future) <= max(past):
            raise ValueError("future dates must come after the history")
        return self


class ForecastDay(BaseModel):
    date: dt.date
    capacity: int
    demand: float
    low: float
    high: float
    lost_demand: float
    idle_slots: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/forecast")
def forecast(request: Request) -> list[ForecastDay]:
    history = pd.DataFrame([d.model_dump() for d in request.history]).assign(date=lambda t: pd.to_datetime(t["date"]))
    future = pd.DataFrame([d.model_dump() for d in request.future]).assign(date=lambda t: pd.to_datetime(t["date"]))
    future = future.sort_values("date", ignore_index=True)
    model = DemandModel().fit(history)
    p = model.predict(future["date"])
    lost = expected_lost(p["mu"], model.sigma, future["capacity"])
    idle = expected_idle(p["mu"], model.sigma, future["capacity"])
    numbers = np.round(np.column_stack([p["demand"], p["low"], p["high"], lost, idle]), 1).tolist()
    return [ForecastDay(date=d.date(), capacity=c, demand=n[0], low=n[1], high=n[2], lost_demand=n[3], idle_slots=n[4])
            for d, c, n in zip(future["date"], future["capacity"], numbers)]
