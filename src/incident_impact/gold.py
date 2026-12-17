"""Silver to gold: one row per incident, the road section behind it and the delay on that section.

The delay of a minute is the extra time needed to cross the section, compared with the normal speed
of each sensor, which is its median in the 30 minutes before the incident.
"""

import math

import duckdb
import numpy as np
import pandas as pd

from incident_impact.config import DATA, SILVER
from incident_impact.silver import manifest

UPSTREAM_M = 3000
DOWNSTREAM_M = 200
LATERAL_M = 300
BEARING_TOL = 75
MIN_SENSORS = 2
BEFORE_MIN = 30
AFTER_MIN = 30
MIN_SPEED_KMH = 5.0
IMPACT_DELAY_S = 60
IMPACT_MINUTES = 5

MERGE_M = 1500
MERGE_BEARING = 45
MERGE_GAP_MIN = 10

BEARINGS = {
    "northBound": 0,
    "northEastBound": 45,
    "eastBound": 90,
    "southEastBound": 135,
    "southBound": 180,
    "southWestBound": 225,
    "westBound": 270,
    "northWestBound": 315,
}
PRIORITY = {"accident": 0, "obstruction": 1, "stopped vehicle": 2}


def category(kind, subtype):
    """Road works are planned and congestion is an effect, so both stay out."""
    if kind == "Accident":
        return "accident"
    if kind == "VehicleObstruction" and subtype == "brokenDownVehicle":
        return "stopped vehicle"
    if kind == "GeneralObstruction":
        return "obstruction"
    return None


def bearing_difference(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def project(lat0, lon0, bearing, lat, lon):
    """Metres along the bearing (negative is behind the incident) and metres to the side."""
    x = (lon - lon0) * math.cos(math.radians(lat0)) * 111_320
    y = (lat - lat0) * 110_540
    t = math.radians(bearing)
    return x * math.sin(t) + y * math.cos(t), x * math.cos(t) - y * math.sin(t)


def group_incidents(events):
    """Joins the records that describe the same incident.

    Same uuid, or same place, same direction and overlapping in time. The incident is described by the
    first record that arrived, because that is the warning. Later ones can change the type or the place,
    but nobody knew that yet, so they only move the end."""
    d = events.copy()
    d["category"] = [category(t, s) for t, s in zip(d["type"], d["subtype"], strict=True)]
    d = d[d["category"].notna() & d["lat"].notna() & d["bearing"].notna() & d["t_start"].notna()]
    d = d.assign(uuid=d["record_id"].str.replace(r"_\d+$", "", regex=True))
    d = d.sort_values(["t_start", "t_first_arrival", "record_id"])

    groups = []
    for r in d.itertuples():
        target = None
        for g in reversed(groups[-200:]):
            if g["run"] != r.run:
                continue
            if r.uuid in g["uuids"]:
                target = g
                break
            last = g["records"][0].t_start if g["end"] is None else g["end"]
            if r.t_start > last + pd.Timedelta(minutes=MERGE_GAP_MIN):
                continue
            first = g["records"][0]
            if bearing_difference(first.bearing, r.bearing) > MERGE_BEARING:
                continue
            along, side = project(first.lat, first.lon, first.bearing, r.lat, r.lon)
            if math.hypot(along, side) <= MERGE_M:
                target = g
                break
        if target is None:
            target = {"run": r.run, "uuids": set(), "records": [], "end": None}
            groups.append(target)
        target["uuids"].add(r.uuid)
        target["records"].append(r)
        if pd.notna(r.t_gone) and (target["end"] is None or r.t_gone > target["end"]):
            target["end"] = r.t_gone

    rows = []
    for g in groups:
        arrival = min(r.t_first_arrival for r in g["records"])
        # Several records can come in the same read of the feed. The most serious one is the warning.
        warning = min(
            (r for r in g["records"] if r.t_first_arrival == arrival),
            key=lambda r: (PRIORITY[r.category], r.t_start, r.record_id),
        )
        rows.append(
            {
                "run": g["run"],
                "records": "|".join(r.record_id for r in g["records"]),
                "category": warning.category,
                "final_category": min((r.category for r in g["records"]), key=PRIORITY.__getitem__),
                "lat": warning.lat,
                "lon": warning.lon,
                "bearing": warning.bearing,
                "carriageway": warning.carriageway,
                "t_start": warning.t_start,
                "t_created": warning.t_created,
                "t_arrival_local": arrival,
                "end": g["end"],
                "censored": any(r.censored for r in g["records"]),
            }
        )
    table = pd.DataFrame(rows).sort_values(["t_start", "t_arrival_local", "records"], ignore_index=True)
    table.insert(0, "incident", [f"I{i:05d}" for i in range(len(table))])
    return table


def add_clocks(incidents, runs, m):
    """Age of the warning, with the local clock corrected by the server clock of each run."""
    situations = m[(m["feed"] == "situations") & m["status"].astype(str).isin(["200", "200.0"])]
    inc = pd.merge_asof(
        incidents.sort_values("t_arrival_local"),
        situations[["t_arrival", "t_published"]].rename(columns={"t_arrival": "t_arrival_local"}),
        on="t_arrival_local",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=5),
    )
    both = m.dropna(subset=["t_server"])
    starts = runs["start"].to_numpy()
    run = np.searchsorted(starts, both["t_arrival"].to_numpy(), side="right") - 1
    offset = (both["t_arrival"] - both["t_server"]).dt.total_seconds().groupby(run).median()
    inc["clock_offset_s"] = inc["run"].map(offset).astype(float).fillna(0.0)
    arrival = inc["t_arrival_local"] - pd.to_timedelta(inc["clock_offset_s"], unit="s")
    inc["detection_s"] = (inc["t_created"] - inc["t_start"]).dt.total_seconds()
    inc["publication_s"] = (inc["t_published"] - inc["t_created"]).dt.total_seconds()
    inc["collection_s"] = (arrival - inc["t_published"]).dt.total_seconds()
    inc["warning_age_s"] = (arrival - inc["t_start"]).dt.total_seconds()
    return inc


def corridor(inc, sensors):
    """Sensors behind the incident, same road and direction, and the length each one stands for."""
    along, side = project(
        inc.lat,
        inc.lon,
        inc.bearing,
        sensors["lat"].to_numpy(),
        sensors["lon"].to_numpy(),
    )
    carriageway = inc.carriageway if isinstance(inc.carriageway, str) else "mainCarriageway"
    keep = (
        (along >= -UPSTREAM_M)
        & (along <= DOWNSTREAM_M)
        & (np.abs(side) <= LATERAL_M)
        & (sensors["carriageway"].to_numpy() == carriageway)
        & (bearing_difference(sensors["degrees"].to_numpy(), inc.bearing) <= BEARING_TOL)
    )
    if keep.sum() < MIN_SENSORS:
        return None
    c = sensors.loc[keep, ["site_id"]].assign(along_m=along[keep]).sort_values("along_m")
    pos = c["along_m"].to_numpy()
    middle = (pos[1:] + pos[:-1]) / 2
    last = min(pos[-1], 0.0) if pos[-1] > 0 else pos[-1]
    edges = np.concatenate([[pos[0]], middle, [last]])
    c["length_m"] = np.maximum(edges[1:] - edges[:-1], 0.0)
    return c[c["length_m"] > 0]


def corridors(incidents, sensors):
    sensors = sensors.assign(degrees=sensors["side"].map(BEARINGS))
    sensors = sensors.dropna(subset=["degrees", "carriageway"])
    parts = []
    for r in incidents.itertuples():
        c = corridor(r, sensors)
        if c is not None and len(c) >= MIN_SENSORS:
            parts.append(c.assign(incident=r.incident))
    return pd.concat(parts, ignore_index=True)


def speed_files():
    return (SILVER / "speed" / "*" / "*.parquet").as_posix()


def window_speeds(windows):
    """Every reading of the corridor sensors inside the window of each incident, with its arrival."""
    con = duckdb.connect()
    con.execute("set memory_limit='5GB'; set threads=4; set timezone='UTC'")
    con.register("windows", windows)
    return con.execute(f"""
        with s as (
            select site_id::varchar as site_id, t_measured, speed_kmh, flow_vph,
                   strptime(regexp_extract(filename, '(\\d{{8}}T\\d{{6}})Z', 1) || ' UTC',
                            '%Y%m%dT%H%M%S %Z') as t_arrived
            from read_parquet('{speed_files()}', filename = true)
            where site_id::varchar in (select site_id from windows)
        )
        select distinct s.*
        from s join windows w
          on s.site_id = w.site_id and s.t_measured between w.t_from and w.t_to
        order by s.site_id, s.t_measured, s.t_arrived
    """).df()


def build(until=None):
    runs = pd.read_parquet(SILVER / "runs.parquet")
    events = pd.read_parquet(SILVER / "events.parquet")
    sensors = pd.read_parquet(SILVER / "sensors.parquet")
    inc = add_clocks(group_incidents(events), runs, manifest(until))

    c = corridors(inc, sensors)
    con = duckdb.connect()
    live = con.execute(
        f"select distinct site_id::varchar as site_id from read_parquet('{speed_files()}')"
    ).df()
    c = c[c["site_id"].isin(live["site_id"])]
    size = c.groupby("incident").size()
    c = c[c["incident"].map(size) >= MIN_SENSORS].reset_index(drop=True)

    inc["corridor"] = inc["incident"].isin(c["incident"])
    start = inc["run"].map(runs.set_index("run")["start"])
    stop = inc["run"].map(runs.set_index("run")["end"])
    after = inc["end"] + pd.Timedelta(minutes=AFTER_MIN)
    inc["open_end"] = inc["end"].isna() | (after > stop)
    inc["t_until"] = after.where(~inc["open_end"], stop)
    full_before = inc["t_start"] - pd.Timedelta(minutes=BEFORE_MIN) >= start
    inc["candidate"] = inc["corridor"] & ~inc["censored"] & full_before

    candidates = inc[inc["candidate"]]
    windows = c.merge(
        candidates.assign(
            t_from=candidates["t_start"].dt.floor("min") - pd.Timedelta(minutes=BEFORE_MIN),
            t_to=candidates["t_until"],
        )[["incident", "t_from", "t_to"]],
        on="incident",
    )
    speeds = window_speeds(windows[["site_id", "t_from", "t_to"]])

    messages = pd.read_parquet(SILVER / "messages.parquet")
    used = inc["records"].str.split("|").explode()
    messages = messages[messages["record_id"].isin(used)]
    messages = messages[
        ["record_id", "version", "t_arrival", "subtype", "evidence", "inspector",
         "known_by_centre", "source"]
    ]  # fmt: skip

    DATA.mkdir(exist_ok=True)
    inc.to_parquet(DATA / "incidents.parquet", index=False)
    c.to_parquet(DATA / "corridors.parquet", index=False)
    messages.to_parquet(DATA / "messages.parquet", index=False, compression="zstd")
    speeds.to_parquet(DATA / "speeds.parquet", index=False, compression="zstd", compression_level=19)
    sensors[sensors["site_id"].isin(c["site_id"])].to_parquet(DATA / "sensors.parquet", index=False)
    runs.to_parquet(DATA / "runs.parquet", index=False)
    return {
        "incidents": len(inc),
        "candidates": int(inc["candidate"].sum()),
        "readings": len(speeds),
    }


def delay_series(section, speeds, t_start, t_until):
    """Delay and flow minute by minute, from 30 minutes before the start."""
    begin = t_start.floor("min") - pd.Timedelta(minutes=BEFORE_MIN)
    grid = pd.date_range(begin, t_until.ceil("min"), freq="min")
    s = speeds[(speeds["t_measured"] >= begin) & (speeds["t_measured"] <= t_until)]
    if s.empty:
        return None
    v = s.pivot_table(index="t_measured", columns="site_id", values="speed_kmh").reindex(grid)
    q = s.pivot_table(index="t_measured", columns="site_id", values="flow_vph").reindex(grid)
    v = v.interpolate(limit=5, limit_area="inside").rolling(3, center=True, min_periods=1).median()
    before = v[v.index < t_start.floor("min")]
    if len(before.dropna(how="all")) < BEFORE_MIN // 2:
        return None
    normal = before.median()
    ok = [i for i in section["site_id"] if i in v.columns and pd.notna(normal.get(i))]
    if len(ok) < MIN_SENSORS:
        return None
    length = section.set_index("site_id").loc[ok, "length_m"]
    # A minute without reading counts as normal, so a hole never becomes delay.
    base = normal[ok].clip(lower=MIN_SPEED_KMH)
    now = v[ok].clip(lower=MIN_SPEED_KMH).fillna(base)
    delay = ((length * 3.6 / now) - (length * 3.6 / base)).sum(axis=1).clip(lower=0)
    flow = q[ok].median(axis=1).interpolate(limit=5).fillna(0) / 60.0
    return pd.DataFrame({"t": grid, "delay_s": delay.to_numpy(), "flow_vpm": flow.to_numpy()})


def remaining_cost(delay_s, flow_vpm):
    """B(d): vehicle-hours of delay from minute d after the start until the end."""
    per_minute = flow_vpm * delay_s / 3600.0
    return np.cumsum(per_minute[::-1])[::-1]


def has_impact(delay_s, seconds=IMPACT_DELAY_S, minutes=IMPACT_MINUTES):
    return bool((np.asarray(delay_s) >= seconds).sum() >= minutes)


def labels():
    inc = pd.read_parquet(DATA / "incidents.parquet")
    sections = dict(tuple(pd.read_parquet(DATA / "corridors.parquet").groupby("incident")))
    speeds = pd.read_parquet(DATA / "speeds.parquet")
    by_site = dict(tuple(speeds.groupby("site_id")))
    rows, series = [], []
    for r in inc[inc["candidate"]].itertuples():
        section = sections[r.incident]
        parts = [by_site[s] for s in section["site_id"] if s in by_site]
        if not parts:
            continue
        s = delay_series(section, pd.concat(parts), r.t_start, r.t_until)
        if s is None:
            continue
        after = s[s["t"] >= r.t_start.floor("min")]
        delay = after["delay_s"].to_numpy()
        cost = remaining_cost(delay, after["flow_vpm"].to_numpy())
        cost = np.append(cost, np.zeros(181))[:181]
        age_min = max(r.warning_age_s / 60, 0.0)
        impact = has_impact(delay)
        rows.append(
            {
                "incident": r.incident,
                "n_sensors": len(section),
                "section_km": section["length_m"].sum() / 1000,
                "peak_delay_s": delay.max(),
                "minutes_delayed": int((delay >= IMPACT_DELAY_S).sum()),
                "impact": impact,
                "total_vh": cost[0],
                "lost_vh": cost[0] - np.interp(age_min, np.arange(181), cost) if impact else np.nan,
            }
        )
        series.append(s.assign(incident=r.incident))
    table = pd.DataFrame(rows)
    table.to_parquet(DATA / "labels.parquet", index=False)
    pd.concat(series, ignore_index=True).to_parquet(DATA / "delay.parquet", index=False, compression="zstd")
    return table


def comparison_days(batch=400):
    """The same section at the same time on the other collected days, without the incident.

    Working days are compared with working days and weekends with weekends. It needs the silver
    speeds, because data/speeds.parquet only has the windows of the incidents."""
    inc = pd.read_parquet(DATA / "incidents.parquet")
    inc = inc[inc["incident"].isin(pd.read_parquet(DATA / "labels.parquet")["incident"])]
    sections = pd.read_parquet(DATA / "corridors.parquet")
    sections = sections[sections["incident"].isin(inc["incident"])]
    runs = pd.read_parquet(DATA / "runs.parquet")
    first, last = runs["start"].min().floor("D"), runs["end"].max().floor("D")
    offsets = range(-(last - first).days, (last - first).days + 1)

    shifted = []
    for r in inc.itertuples():
        for k in offsets:
            start, until = (
                r.t_start + pd.Timedelta(days=k),
                r.t_until + pd.Timedelta(days=k),
            )
            if k == 0 or (start.dayofweek >= 5) != (r.t_start.dayofweek >= 5):
                continue
            covered = (runs["start"] <= start - pd.Timedelta(minutes=BEFORE_MIN)) & (runs["end"] >= until)
            if covered.any():
                shifted.append((r.incident, k, start, until))
    shifted = pd.DataFrame(shifted, columns=["incident", "days", "t_start", "t_until"])

    path = SILVER / "corridor_speeds.parquet"
    con = duckdb.connect(str(SILVER / "tmp.duckdb"))
    con.execute("set memory_limit='4GB'; set threads=4; set timezone='UTC'")
    if not path.exists():
        con.register("used", sections[["site_id"]].drop_duplicates())
        con.execute(f"""
            copy (select site_id::varchar as site_id, t_measured, avg(speed_kmh) as speed_kmh,
                         avg(flow_vph) as flow_vph
                  from read_parquet('{speed_files()}')
                  where site_id::varchar in (select site_id from used)
                  group by all order by site_id, t_measured)
            to '{path.as_posix()}' (format parquet, compression zstd)
        """)
    rows = []
    for names in np.array_split(inc["incident"].unique(), max(1, len(inc) // batch)):
        part = shifted[shifted["incident"].isin(names)]
        windows = sections[["incident", "site_id"]].merge(part, on="incident")
        windows["t_from"] = windows["t_start"].dt.floor("min") - pd.Timedelta(minutes=BEFORE_MIN)
        con.register("windows", windows)
        found = con.execute(f"""
            select w.incident, w.days, s.* from read_parquet('{path.as_posix()}') s
            join windows w on s.site_id = w.site_id
             and s.t_measured between w.t_from and w.t_until
        """).df()
        found = dict(tuple(found.groupby(["incident", "days"])))
        own = dict(tuple(sections[sections["incident"].isin(names)].groupby("incident")))
        for r in part.itertuples():
            if (r.incident, r.days) not in found:
                continue
            s = delay_series(own[r.incident], found[(r.incident, r.days)], r.t_start, r.t_until)
            if s is None:
                continue
            s = s[s["t"] >= r.t_start.floor("min")]
            delay = s["delay_s"].to_numpy()
            rows.append({"incident": r.incident, "days": r.days, "impact": has_impact(delay),
                         "total_vh": remaining_cost(delay, s["flow_vpm"].to_numpy())[0]})  # fmt: skip
    con.close()
    table = pd.DataFrame(rows)
    table.to_parquet(DATA / "comparison_days.parquet", index=False)
    return table
