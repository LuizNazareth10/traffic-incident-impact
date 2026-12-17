import types

import numpy as np
import pandas as pd
import pytest

from incident_impact import gold

START = pd.Timestamp("2026-11-06T07:00:00Z")


def make_sensors():
    # Four sensors on a road that goes north, 1 km apart, and one on the other direction.
    lat = 52.0 - np.array([0, 1000, 2000, 3500, 1000]) / 110_540
    return pd.DataFrame(
        {
            "site_id": ["s0", "s1", "s2", "far", "other"],
            "lat": lat,
            "lon": 5.0,
            "degrees": [0, 0, 0, 0, 180],
            "carriageway": "mainCarriageway",
        }
    )


def make_speeds(slow_from=None, slow=50.0):
    rows = []
    for t in pd.date_range(START - pd.Timedelta(minutes=30), periods=61, freq="min"):
        for site in ("s0", "s1", "s2"):
            v = slow if slow_from is not None and t >= slow_from else 100.0
            rows.append((site, t, v, 1800))
    return pd.DataFrame(rows, columns=["site_id", "t_measured", "speed_kmh", "flow_vph"])


@pytest.fixture
def section():
    inc = types.SimpleNamespace(lat=52.0, lon=5.0, bearing=0.0, carriageway="mainCarriageway")
    return gold.corridor(inc, make_sensors())


def test_corridor_keeps_the_sensors_behind_in_the_same_direction(section):
    assert list(section["site_id"]) == ["s2", "s1", "s0"]
    assert section["length_m"].sum() == pytest.approx(2000, abs=5)


def test_no_delay_at_normal_speed(section):
    s = gold.delay_series(section, make_speeds(), START, START + pd.Timedelta(minutes=30))
    assert s["delay_s"].max() == 0


def test_delay_at_half_speed(section):
    until = START + pd.Timedelta(minutes=30)
    s = gold.delay_series(section, make_speeds(START), START, until)
    # 2 km take 72 s at 100 km/h and 144 s at 50 km/h.
    assert s["delay_s"].iloc[-1] == pytest.approx(72, abs=0.5)
    after = s[s["t"] >= START]
    assert gold.has_impact(after["delay_s"])
    cost = gold.remaining_cost(after["delay_s"].to_numpy(), after["flow_vpm"].to_numpy())
    assert cost[0] == pytest.approx(31 * 30 * 72 / 3600, rel=0.05)
    assert (np.diff(cost) <= 0).all()


def test_impact_needs_five_minutes():
    assert not gold.has_impact([80] * 4 + [0] * 20)
    assert gold.has_impact([80] * 5 + [0] * 20)


def test_repeated_records_become_one_incident():
    def record(record_id, minute, lat=52.0, bearing=0.0):
        t = START + pd.Timedelta(minutes=minute)
        return {
            "record_id": record_id, "run": 0, "type": "Accident", "subtype": None, "lat": lat,
            "lon": 5.0, "bearing": bearing, "carriageway": "mainCarriageway", "t_start": t,
            "t_created": t, "t_first_arrival": t + pd.Timedelta(seconds=50),
            "t_gone": t + pd.Timedelta(minutes=20), "censored": False,
        }  # fmt: skip

    events = pd.DataFrame(
        [record("A", 0), record("A_2", 5), record("B", 6, lat=52.005), record("C", 6, bearing=180)]
    )
    inc = gold.group_incidents(events)
    assert sorted(inc["records"]) == ["A|A_2|B", "C"]
    assert inc["t_start"].min() == START


def test_the_first_message_describes_the_incident():
    """A stopped vehicle that becomes an accident 24 minutes later was a stopped vehicle in the warning."""

    def record(record_id, kind, subtype, arrival, carriageway):
        return {
            "record_id": record_id, "run": 0, "type": kind, "subtype": subtype, "lat": 52.0, "lon": 5.0,
            "bearing": 0.0, "carriageway": carriageway, "t_start": START, "t_created": START,
            "t_first_arrival": START + pd.Timedelta(minutes=arrival),
            "t_gone": START + pd.Timedelta(minutes=arrival + 20), "censored": False,
        }  # fmt: skip

    events = pd.DataFrame(
        [
            record("A_2", "Accident", "other", 24, "exitSlipRoad"),
            record("A_1", "VehicleObstruction", "brokenDownVehicle", 1, "mainCarriageway"),
        ]
    )
    inc = gold.group_incidents(events)
    assert len(inc) == 1
    assert inc.loc[0, "category"] == "stopped vehicle"
    assert inc.loc[0, "final_category"] == "accident"
    assert inc.loc[0, "carriageway"] == "mainCarriageway"
    assert inc.loc[0, "end"] == START + pd.Timedelta(minutes=44)
