"""Polls the NDW open data feeds and keeps every version with the time it arrived.

Speeds are stored as whole files, one per minute. The situations feed barely changes between two
polls, so only new, changed and removed records are written.
"""

import csv
import gzip
import json
import re
import shutil
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import requests

from incident_impact.config import BRONZE

BASE = "https://opendata.ndw.nu/"
FEEDS = {
    "speed": "trafficspeed.xml.gz",
    "situations": "actueel_beeld.xml.gz",
    "sensors": "measurement_current.xml.gz",
}
SENSORS_EVERY_S = 24 * 3600
MIN_FREE_GB = 2.0

FIELDS = [
    "feed", "t_arrival", "t_server", "t_published", "t_internal", "status", "bytes", "file",
    "new", "changed", "gone",
]  # fmt: skip

PUBLICATION = re.compile(rb"<(?:\w+:)?publicationTime>([^<]+)<")
RECORD = re.compile(
    r'<sit:situationRecord [^>]*?id="([^"]+)" version="(\d+)".*?</sit:situationRecord>',
    re.S,
)


def situation_records(xml):
    """id -> (version, xml of the record)"""
    return {m.group(1): (m.group(2), m.group(0)) for m in RECORD.finditer(xml)}


class Collector:
    def __init__(self, folder=BRONZE):
        self.folder = folder
        self.session = requests.Session()
        self.validators = {}
        self.seen = {}

    def get(self, feed):
        headers = {}
        etag, modified = self.validators.get(feed, ("", ""))
        if etag:
            headers["If-None-Match"] = etag
        if modified:
            headers["If-Modified-Since"] = modified
        response = self.session.get(BASE + FEEDS[feed], headers=headers, timeout=180)
        arrived = datetime.now(UTC)
        if response.status_code == 200:
            self.validators[feed] = (
                response.headers.get("ETag", ""),
                response.headers.get("Last-Modified", ""),
            )
        return response, arrived

    def poll(self, feed, manifest):
        try:
            response, arrived = self.get(feed)
        except requests.RequestException as error:
            manifest.writerow(
                {
                    "feed": feed,
                    "t_arrival": datetime.now(UTC).isoformat(),
                    "status": f"error:{type(error).__name__}",
                }
            )
            return
        row = {
            "feed": feed,
            "t_arrival": arrived.isoformat(),
            "status": response.status_code,
            "bytes": len(response.content),
        }
        for column, header in (("t_published", "Last-Modified"), ("t_server", "Date")):
            if response.headers.get(header):
                row[column] = parsedate_to_datetime(response.headers[header]).isoformat()
        if response.status_code == 200:
            raw = gzip.decompress(response.content)
            found = PUBLICATION.search(raw[:20000])
            row["t_internal"] = found.group(1).decode() if found else ""
            if feed == "situations":
                row.update(self.save_changes(raw.decode("utf-8", "replace"), arrived))
            else:
                row["file"] = self.save_file(feed, response.content, arrived)
        manifest.writerow(row)

    def save_file(self, feed, content, arrived):
        folder = self.folder / feed / f"{arrived:%Y%m%d}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{arrived:%Y%m%dT%H%M%SZ}.xml.gz"
        path.write_bytes(content)
        return path.relative_to(self.folder).as_posix()

    def save_changes(self, xml, arrived):
        now = situation_records(xml)
        new = [k for k in now if k not in self.seen]
        changed = [k for k in now if k in self.seen and self.seen[k] != now[k][0]]
        gone = [k for k in self.seen if k not in now]

        folder = self.folder / "situations" / f"{arrived:%Y%m%d}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{arrived:%Y%m%dT%H}.jsonl.gz"
        with gzip.open(path, "at", encoding="utf-8") as f:
            for change, keys in (("new", new), ("changed", changed), ("gone", gone)):
                for key in keys:
                    row = {
                        "t_arrival": arrived.isoformat(),
                        "change": change,
                        "id": key,
                    }
                    if change != "gone":
                        row["xml"] = now[key][1]
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.seen = {k: version for k, (version, _) in now.items()}
        return {
            "new": len(new),
            "changed": len(changed),
            "gone": len(gone),
            "file": path.relative_to(self.folder).as_posix(),
        }


def collect(hours=None, every_s=30, folder=BRONZE):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.csv"
    first = not path.exists()
    collector = Collector(folder)
    start, last_sensors = time.monotonic(), float("-inf")
    with path.open("a", newline="", encoding="utf-8") as f:
        manifest = csv.DictWriter(f, fieldnames=FIELDS)
        if first:
            manifest.writeheader()
        while True:
            t0 = time.monotonic()
            if shutil.disk_usage(folder).free / 1e9 < MIN_FREE_GB:
                print("disk almost full, stopping")
                break
            collector.poll("speed", manifest)
            collector.poll("situations", manifest)
            if t0 - last_sensors >= SENSORS_EVERY_S:
                collector.poll("sensors", manifest)
                last_sensors = t0
            f.flush()
            if hours is not None and time.monotonic() - start > hours * 3600:
                break
            time.sleep(max(0.0, every_s - (time.monotonic() - t0)))
