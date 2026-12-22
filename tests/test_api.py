import copy

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from capacity_forecast.api import app

client = TestClient(app)


@pytest.fixture
def request_body():
    days = pd.date_range("2025-01-01", periods=77).strftime("%Y-%m-%d")
    past = [{"date": d, "bookings": 40 + (i * 7) % 11, "capacity": 50} for i, d in enumerate(days[:70])]
    return {"history": past, "future": [{"date": d, "capacity": 50} for d in days[70:]]}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_forecast_adds_up(request_body):
    r = client.post("/forecast", json=request_body)
    assert r.status_code == 200 and len(r.json()) == 7
    for day in r.json():
        assert day["low"] < day["demand"] < day["high"]
        # demand = capacity + lost - idle
        assert day["demand"] == pytest.approx(day["capacity"] + day["lost_demand"] - day["idle_slots"], abs=0.2)


def test_bad_requests_are_rejected(request_body):
    def broken(change):
        body = copy.deepcopy(request_body)
        change(body)
        return client.post("/forecast", json=body).status_code

    assert broken(lambda b: b["history"][0].update(bookings=51)) == 422
    assert broken(lambda b: b["future"][0].update(date="2025-01-05")) == 422
    assert broken(lambda b: b["history"].append(b["history"][0])) == 422
    assert broken(lambda b: b.update(history=b["history"][:20])) == 422
