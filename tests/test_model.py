import numpy as np
import pandas as pd
import pytest

from capacity_forecast import run
from capacity_forecast.capacity import demand_when_full, expected_idle, expected_lost, spread_slots
from capacity_forecast.model import DemandModel, same_weekday_average
from capacity_forecast.monthly import error_range, full_months, step_forecast
from capacity_forecast.simulate import public_holidays, simulate


@pytest.fixture(scope="module")
def data():
    return simulate()


def test_simulation(data):
    assert (data["bookings"] == data[["demand", "capacity"]].min(axis=1)).all()
    assert 0.1 < (data["bookings"] >= data["capacity"]).mean() < 0.6
    assert pd.Timestamp("2025-04-26") in public_holidays("2025-01-01", "2025-12-31").index  # King's Day, moved from Sunday
    pd.testing.assert_frame_equal(data, simulate())


def test_lost_demand_and_idle_slots_match_a_simulation():
    demand = np.random.default_rng(0).lognormal(4, 0.3, 400_000)
    for capacity in (40, 60, 90):
        assert expected_lost(4, 0.3, capacity) == pytest.approx(np.maximum(demand - capacity, 0).mean(), rel=0.02)
        assert expected_idle(4, 0.3, capacity) == pytest.approx(np.maximum(capacity - demand, 0).mean(), rel=0.02)
        assert demand_when_full(4, 0.3, capacity) == pytest.approx(demand[demand >= capacity].mean(), rel=0.01)


def test_slots_move_to_the_busy_day_within_the_limit():
    current = np.array([50, 50, 50])
    slots = spread_slots(np.log([80, 50, 20]), 0.2, current, max_change=0.3)
    assert slots.sum() == 150
    assert slots[0] == 65 and slots[2] == 35  # both stop at the 30% limit


def test_correction_recovers_demand_hidden_by_full_days():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=400)
    demand = rng.lognormal(np.log(100), 0.2, 400)
    h = pd.DataFrame({"date": dates, "capacity": 100, "bookings": np.minimum(demand, 100).round().astype(int)})
    truth = 100 * np.exp(0.2**2 / 2)
    plain, corrected = (DemandModel(use_holidays=False, correct_full_days=c).fit(h).predict(dates)["demand"].mean() for c in (False, True))
    assert plain < 0.95 * truth  # half of the days are full, so bookings are far too low
    assert corrected == pytest.approx(truth, rel=0.04)


def test_forecast_does_not_see_the_future_or_the_true_demand(data):
    start = pd.Timestamp("2025-06-01")
    one = data[data["service"] == "Dermatology"]
    changed = one.copy()
    changed["demand"] = 1  # hidden from the models everywhere
    changed.loc[changed["date"] >= start, "bookings"] = 1
    cols = ["model", "date", "forecast"]
    pd.testing.assert_frame_equal(run.forecast_window((one, start))[cols], run.forecast_window((changed, start))[cols])


def test_same_weekday_average():
    dates = pd.date_range("2025-01-06", periods=35)  # Monday first
    h = pd.DataFrame({"date": dates, "bookings": [999] * 7 + [10, 20, 30, 40, 50, 60, 70] * 4})
    assert same_weekday_average(h, pd.date_range("2025-02-10", periods=3)).tolist() == [10, 20, 30]


def test_steps_recover_known_growth_and_season():
    effects = pd.Series(1 + 0.1 * np.sin(np.arange(12)), range(1, 13))
    months = pd.date_range("2023-01-01", periods=27, freq="MS")
    per_day = pd.Series(100 * 1.02 ** np.arange(27) * effects.loc[months.month].to_numpy(), months)
    f = step_forecast(per_day.iloc[:24], effects)
    assert f["monthly_growth"].iloc[0] == pytest.approx(0.02)
    np.testing.assert_allclose(f["forecast"], per_day.iloc[24:] * [31, 28, 31])
    with pytest.raises(ValueError, match="full months"):
        step_forecast(per_day.iloc[:12], effects)


def test_partial_months_are_dropped():
    daily = pd.Series(2.0, pd.date_range("2025-01-01", "2025-03-30"))
    assert [m.month for m in full_months(daily).index] == [1, 2]


def test_error_range():
    e = pd.DataFrame({"months_ahead": [1] * 5 + [2] * 5, "error": [-0.1, 0.2, 0.3, -0.4, 0.5, 0, 0, 0, 0, 1]})
    assert error_range(e).to_dict() == pytest.approx({1: 0.42, 2: 0.2})
