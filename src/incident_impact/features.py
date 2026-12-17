"""One row per incident with what was known when the warning arrived.

A reading only enters if the file that carries it had already arrived. The time of the measurement
is not enough: speeds take about three and a half minutes to reach us.
"""

import duckdb
import numpy as np
import pandas as pd

from incident_impact.config import DATA
from incident_impact.gold import BEFORE_MIN, MIN_SENSORS, MIN_SPEED_KMH

TIMEZONE = "Europe/Amsterdam"
PEAK_HOURS = [6, 7, 8, 15, 16, 17]
TRAIN_UNTIL = pd.Timestamp("2026-11-12", tz="UTC")
FROZEN = pd.Timestamp("2026-12-12", tz="UTC")


def split(t_start):
    """Train, test, and the later period collected after the models were final."""
    return np.select([t_start < TRAIN_UNTIL, t_start < FROZEN], ["train", "test"], "later")


def message_features(inc, messages):
    """First version of each record that had arrived together with the warning."""
    ids = inc[["incident", "t_arrival_local"]].assign(record_id=inc["records"].str.split("|"))
    m = ids.explode("record_id").merge(messages, on="record_id")
    m = m[m["t_arrival"] <= m["t_arrival_local"] + pd.Timedelta(seconds=1)]
    m = m.sort_values(["incident", "t_arrival", "version", "record_id"])
    m["from_ndw"] = m["source"].str.startswith("NDW")
    m["inspector"] = m["inspector"] == "true"
    m["known_by_centre"] = m["known_by_centre"] == "true"
    return m.groupby("incident").agg(
        subtype=("subtype", "first"),
        evidence=("evidence", "max"),
        inspector=("inspector", "max"),
        known_by_centre=("known_by_centre", "max"),
        from_ndw=("from_ndw", "max"),
    )


def known_speeds(inc, corridors, only_arrived=True):
    windows = corridors[["incident", "site_id"]].merge(
        inc[["incident", "t_start", "t_arrival_local"]], on="incident"
    )
    windows["t_from"] = windows["t_start"].dt.floor("min") - pd.Timedelta(minutes=BEFORE_MIN)
    con = duckdb.connect()
    con.execute("set timezone='UTC'")
    con.register("windows", windows)
    arrived = "and s.t_arrived <= w.t_arrival_local" if only_arrived else ""
    return con.execute(f"""
        select w.incident, s.site_id, s.t_measured, avg(s.speed_kmh) as speed_kmh,
               avg(s.flow_vph) as flow_vph
        from read_parquet('{(DATA / "speeds.parquet").as_posix()}') s
        join windows w on s.site_id = w.site_id
         and s.t_measured between w.t_from and w.t_arrival_local {arrived}
        group by all
        order by all
    """).df()


def sensor_features(r, section, speeds):
    nothing = {"sensors_reading": 0}
    if speeds is None:
        return nothing
    v = speeds.pivot_table(index="t_measured", columns="site_id", values="speed_kmh")
    q = speeds.pivot_table(index="t_measured", columns="site_id", values="flow_vph")
    start = r.t_start.floor("min")
    before = v[v.index < start]
    if len(before.dropna(how="all")) < BEFORE_MIN // 2:
        return nothing
    normal = before.median()
    ok = [s for s in section["site_id"] if s in v.columns and pd.notna(normal.get(s))]
    if len(ok) < MIN_SENSORS:
        return nothing
    length = section.set_index("site_id").loc[ok, "length_m"]
    base = normal[ok].clip(lower=MIN_SPEED_KMH)
    now = v[ok].clip(lower=MIN_SPEED_KMH).fillna(base)
    delay = ((length * 3.6 / now) - (length * 3.6 / base)).sum(axis=1).clip(lower=0)

    last = v.index.max()
    minutes = pd.Timedelta(minutes=1)
    recent = delay[delay.index >= last - 10 * minutes]
    pre = delay[(delay.index >= start - 15 * minutes) & (delay.index < start)]
    earlier = delay[delay.index <= last - 5 * minutes]
    drop = 1 - v[ok].loc[last] / base
    return {
        "sensors_reading": len(ok),
        "normal_speed_kmh": base.mean(),
        "normal_flow_vpm": q[ok][q.index < start].median().median() / 60,
        "delay_now_s": delay.iloc[-1],
        "delay_max_10min_s": recent.max(),
        "delay_before_start_s": pre.max() if len(pre) else 0.0,
        "trend_5min_s": delay.iloc[-1] - earlier.iloc[-1] if len(earlier) else 0.0,
        "largest_drop_pct": np.nanmax(drop.to_numpy()) * 100 if drop.notna().any() else 0.0,
        "reading_age_s": (r.t_arrival_local - last).total_seconds(),
    }


def build(wait_min=0, only_arrived=True, save=True):
    """`wait_min` predicts that many minutes after the warning. `only_arrived=False` ignores when
    the readings arrived and is there only to measure how much that mistake is worth."""
    inc = pd.read_parquet(DATA / "incidents.parquet")
    labels = pd.read_parquet(DATA / "labels.parquet")
    corridors = pd.read_parquet(DATA / "corridors.parquet")
    inc = inc.merge(labels, on="incident")
    inc["t_arrival_local"] += pd.Timedelta(minutes=wait_min)
    corridors = corridors[corridors["incident"].isin(inc["incident"])]

    local = inc["t_start"].dt.tz_convert(TIMEZONE)
    t = pd.DataFrame(
        {
            "incident": inc["incident"],
            "split": split(inc["t_start"]),
            "day": local.dt.date.astype(str),
            "category": inc["category"],
            "carriageway": inc["carriageway"].where(
                inc["carriageway"].isin(["mainCarriageway", "parallelCarriageway"]),
                "other",
            ),
            "hour": local.dt.hour + local.dt.minute / 60,
            "weekend": (local.dt.dayofweek >= 5).astype(float),
            "peak": local.dt.hour.isin(PEAK_HOURS).astype(float),
            "n_sensors": inc["n_sensors"],
            "section_km": inc["section_km"],
            "detection_s": inc["detection_s"],
            "publication_s": inc["publication_s"],
            "warning_age_s": inc["warning_age_s"],
        }
    )
    messages = pd.read_parquet(DATA / "messages.parquet")
    t = t.join(message_features(inc, messages), on="incident")
    t["subtype"] = t["subtype"].fillna("none")
    for c in ["inspector", "known_by_centre", "from_ndw"]:
        t[c] = t[c].astype(float)

    speeds = dict(tuple(known_speeds(inc, corridors, only_arrived).groupby("incident")))
    sections = dict(tuple(corridors.groupby("incident")))
    rows = [
        {"incident": r.incident} | sensor_features(r, sections[r.incident], speeds.get(r.incident))
        for r in inc.itertuples()
    ]
    t = t.merge(pd.DataFrame(rows), on="incident", how="left")
    t["largest_drop_pct"] = t["largest_drop_pct"].clip(-100, 100)

    # Two columns from the physics of the delay: what was already lost if the delay seen now had
    # been there since the start, and the delay per kilometre.
    t["initial_loss_vh"] = (t["warning_age_s"] / 60) * t["normal_flow_vpm"] * t["delay_now_s"] / 3600
    t["delay_per_km"] = t["delay_max_10min_s"] / t["section_km"].clip(lower=0.2)

    for c in ["impact", "total_vh", "lost_vh"]:
        t[c] = inc[c].to_numpy()
    if save:
        t.to_parquet(DATA / "features.parquet", index=False)
    return t
