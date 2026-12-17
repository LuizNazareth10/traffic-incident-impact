"""Bronze to silver: the XML files become typed tables.

speed/      one sensor in one minute, one Parquet file per version of the feed. The file name is
            the time the version arrived.
messages    one published version of one situation record
events      one situation record in one run: first arrival and when it left the feed
runs        stretches of collection without a gap
sensors     position and direction of each sensor
"""

import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from incident_impact.config import BRONZE, SILVER

MAX_GAP_S = 120

SITE = re.compile(
    rb'<measurementSiteReference id="([^"]+)"[^>]*/>'
    rb"<measurementTimeDefault>([^<]+)</measurementTimeDefault>(.*?)</siteMeasurements>",
    re.S,
)
# Motorway sensors publish the speed without numberOfInputValuesUsed. Flow and speed come one after
# the other, so each speed takes the flow right before it.
VALUE = re.compile(
    rb"<vehicleFlowRate>(-?\d+)<"
    rb'|<averageVehicleSpeed(?: numberOfInputValuesUsed="(\d+)")?[^>]*><speed>(-?[\d.]+)<'
)


def site_speed(body):
    """Speed averaged over the lanes, weighted by vehicles, and total flow. -1 means no reading."""
    flow = missing = total = last_flow = 0
    weighted = weight = 0.0
    for f, n, speed in VALUE.findall(body):
        if f:
            last_flow = max(int(f), 0)
            flow += last_flow
            continue
        total += 1
        v = float(speed)
        k = int(n) if n else last_flow
        if v < 0 or k == 0:
            missing += 1
            continue
        weighted += v * k
        weight += k
    return (weighted / weight if weight else None), flow, missing, total


def convert_speed_file(paths):
    source, target = paths
    raw = gzip.decompress(source.read_bytes())
    rows = {"site_id": [], "t_measured": [], "speed_kmh": [], "flow_vph": []}
    sites = missing = total = 0
    for m in SITE.finditer(raw):
        sites += 1
        v, flow, miss, n = site_speed(m.group(3))
        missing += miss
        total += n
        if v is None:
            continue
        rows["site_id"].append(m.group(1).decode())
        rows["t_measured"].append(m.group(2).decode())
        rows["speed_kmh"].append(v)
        rows["flow_vph"].append(flow)
    table = pa.table(
        {
            "site_id": pa.array(rows["site_id"], pa.string()).dictionary_encode(),
            "t_measured": pa.array(
                pd.to_datetime(rows["t_measured"], utc=True, format="ISO8601"),
                pa.timestamp("s", tz="UTC"),
            ),
            "speed_kmh": pa.array(rows["speed_kmh"], pa.float32()),
            "flow_vph": pa.array(rows["flow_vph"], pa.int32()),
        }
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, compression="zstd", compression_level=9)
    return {
        "file": source.name,
        "sites": sites,
        "sites_with_speed": len(rows["site_id"]),
        "values": total,
        "values_missing": missing,
        "bronze_bytes": source.stat().st_size,
        "silver_bytes": target.stat().st_size,
    }


def speeds(processes=2, until=None):
    """Only converts the files that do not have a Parquet yet."""
    todo = []
    for source in sorted((BRONZE / "speed").glob("*/*.xml.gz")):
        if until is not None and source.name[:16] > f"{until:%Y%m%dT%H%M%SZ}":
            continue
        target = SILVER / "speed" / source.parent.name / source.name.replace(".xml.gz", ".parquet")
        if not target.exists():
            todo.append((source, target))
    path = SILVER / "speed_log.parquet"
    log = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if todo:
        with ProcessPoolExecutor(processes) as pool:
            new = pd.DataFrame(list(pool.map(convert_speed_file, todo, chunksize=8)))
        log = pd.concat([log, new], ignore_index=True)
        log.to_parquet(path, index=False)
    return log


SENSOR = re.compile(
    r'<measurementSiteRecord id="([^"]+)" version="(\d+)">(.*?)</measurementSiteRecord>',
    re.S,
)


def field(pattern, text):
    m = re.search(pattern, text, re.S)
    return m.group(1) if m else None


def number(value):
    return float(value) if value is not None else None


def sensors(file=None):
    """`file` picks one version of the sensor table. Without it, the latest one is used."""
    path = file or sorted((BRONZE / "sensors").glob("*/*.xml.gz"))[-1]
    text = gzip.decompress(path.read_bytes()).decode("utf-8", "replace")
    rows = []
    for m in SENSOR.finditer(text):
        body = m.group(3)
        place = body[body.find("<measurementSiteLocation") :]
        lat, lon = (
            field(r"<latitude>([^<]+)<", place),
            field(r"<longitude>([^<]+)<", place),
        )
        if lat is None or lon is None:
            continue
        rows.append(
            {
                "site_id": m.group(1),
                "lat": float(lat),
                "lon": float(lon),
                "side": field(r"<measurementSide>([^<]+)<", body),
                "carriageway": field(r"<carriageway>([^<]+)<", place),
            }
        )
    table = pd.DataFrame(rows)
    table.to_parquet(SILVER / "sensors.parquet", index=False)
    return table


def manifest(until=None):
    m = pd.read_csv(BRONZE / "manifest.csv", low_memory=False)
    for c in ("t_arrival", "t_server", "t_published"):
        m[c] = pd.to_datetime(m[c], utc=True, format="ISO8601")
    if until is not None:
        m = m[m["t_arrival"] <= until]
    return m.sort_values("t_arrival", kind="stable").reset_index(drop=True)


def runs(m):
    gap = m["t_arrival"].diff().dt.total_seconds() > MAX_GAP_S
    table = (
        m.assign(run=gap.cumsum())
        .groupby("run")
        .agg(
            start=("t_arrival", "min"),
            end=("t_arrival", "max"),
            polls=("t_arrival", "size"),
        )
        .reset_index()
    )
    table.to_parquet(SILVER / "runs.parquet", index=False)
    return table


def parse_record(xml):
    head = re.search(r'xsi:type="sit:(\w+)" id="([^"]+)" version="(\d+)"', xml)
    points = re.findall(r"<loc:latitude>([^<]+)</loc:latitude><loc:longitude>([^<]+)<", xml)

    def when(tag):
        return field(rf"<(?:sit|com):{tag}>([^<]+)<", xml)

    return {
        "type": head.group(1),
        "record_id": head.group(2),
        "version": int(head.group(3)),
        "t_created": when("situationRecordCreationTime"),
        "t_start": when("overallStartTime"),
        # "<com:value " with the space, otherwise the pattern stops at the empty <com:values>
        "source": field(r"<com:sourceName>.*?<com:value [^>]*>([^<]*)<", xml),
        "evidence": number(field(r"<srx:persistenceEvidenceLevel>([^<]+)<", xml)),
        "known_by_centre": field(r"<srx:knownByTmc>([^<]+)<", xml),
        "inspector": field(r"<srx:isProtected>([^<]+)<", xml),
        "lat": float(points[0][0]) if points else None,
        "lon": float(points[0][1]) if points else None,
        "bearing": number(field(r"<loc:bearing>([^<]+)<", xml)),
        "carriageway": field(r"<loc:carriageway>([^<]+)</loc:carriageway>", xml),
        "subtype": field(
            r"<sit:(?:vehicleObstructionType|obstructionType|accidentType|"
            r"roadOrCarriagewayOrLaneManagementType|speedManagementType|"
            r"reroutingManagementType)>([^<]+)<",
            xml,
        ),
    }


def read_lines(path):
    # Each poll appends one gzip member, and a power cut can leave the last one incomplete.
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    except (EOFError, OSError, json.JSONDecodeError):
        return


def messages(run_table, until=None):
    versions, gone = [], []
    for path in sorted((BRONZE / "situations").glob("*/*.jsonl.gz")):
        for row in read_lines(path):
            t = pd.Timestamp(row["t_arrival"])
            if until is not None and t > until:
                continue
            if row["change"] == "gone":
                gone.append({"record_id": row["id"], "t_gone": t})
                continue
            versions.append({**parse_record(row["xml"]), "t_arrival": t})
    v = pd.DataFrame(versions)
    for c in ("t_created", "t_start"):
        v[c] = pd.to_datetime(v[c], utc=True, format="ISO8601")
    v["run"] = pd.cut(
        v["t_arrival"],
        bins=[pd.Timestamp.min.tz_localize("UTC"), *run_table["end"]],
        labels=list(run_table["run"]),
    ).astype("Int64")
    # In the first poll of a run everything looks new, so the arrival says nothing about the delay.
    first_poll = v.groupby("run", observed=True)["t_arrival"].transform("min")
    v["censored"] = v["t_arrival"] == first_poll
    v = v.sort_values(["record_id", "t_arrival"])

    first = [
        "type", "subtype", "lat", "lon", "bearing", "carriageway", "t_created", "t_start",
        "censored",
    ]  # fmt: skip
    e = v.groupby(["record_id", "run"], observed=True).agg(
        **{c: (c, "first") for c in first}, t_first_arrival=("t_arrival", "first")
    )
    e = pd.merge_asof(
        e.reset_index().sort_values("t_first_arrival"),
        pd.DataFrame(gone).sort_values("t_gone"),
        left_on="t_first_arrival",
        right_on="t_gone",
        by="record_id",
        direction="forward",
    )
    v.to_parquet(SILVER / "messages.parquet", index=False)
    e.to_parquet(SILVER / "events.parquet", index=False)
    return v, e


def build(processes=2, until=None, sensors_file=None):
    SILVER.mkdir(parents=True, exist_ok=True)
    log = speeds(processes, until)
    run_table = runs(manifest(until))
    v, e = messages(run_table, until)
    s = sensors(sensors_file)
    return {
        "speed_files": len(log),
        "messages": len(v),
        "events": len(e),
        "sensors": len(s),
    }


def volume(until=None):
    """Counts and sizes of the raw and typed files."""
    log = pd.read_parquet(SILVER / "speed_log.parquet")
    m = manifest(until)
    raw_messages = sum(p.stat().st_size for p in (BRONZE / "situations").glob("*/*.jsonl.gz"))
    reads = (m["feed"] == "situations") & m["status"].astype(str).isin(["200", "200.0"])
    return {
        "speed_files": len(log),
        "raw_gb": log["bronze_bytes"].sum() / 1e9,
        "readings": int(log["sites_with_speed"].sum()),
        "values_missing_pct": 100 * log["values_missing"].sum() / log["values"].sum(),
        "silver_gb": log["silver_bytes"].sum() / 1e9,
        "situation_reads": int(reads.sum()),
        "raw_messages_gb": raw_messages / 1e9,
        "messages": len(pd.read_parquet(SILVER / "messages.parquet", columns=["record_id"])),
        "sensors": len(pd.read_parquet(SILVER / "sensors.parquet", columns=["site_id"])),
    }
