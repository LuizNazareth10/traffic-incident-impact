import argparse
import json
from pathlib import Path

import pandas as pd

from incident_impact import collect, features, gold, silver
from incident_impact.config import RESULTS


def main():
    parser = argparse.ArgumentParser(prog="incident-impact")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect", help="poll the live feeds")
    p.add_argument("--hours", type=float)
    p = sub.add_parser("lake", help="bronze -> silver -> gold, from the collected files")
    p.add_argument("--until", type=lambda s: pd.Timestamp(s, tz="UTC"))
    p.add_argument("--sensors-file", type=Path)
    p.add_argument("--processes", type=int, default=2)
    sub.add_parser("labels", help="delay and labels, from data/")
    sub.add_parser("features", help="the table the models read, from data/")
    sub.add_parser("other-days", help="the same sections on days without the incident")
    args = parser.parse_args()

    if args.command == "collect":
        collect.collect(args.hours)
    elif args.command == "lake":
        print(silver.build(args.processes, args.until, args.sensors_file))
        print(gold.build(args.until))
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "volume.json").write_text(json.dumps(silver.volume(args.until), indent=1))
    elif args.command == "labels":
        t = gold.labels()
        print(len(t), "incidents,", int(t["impact"].sum()), "with impact")
    elif args.command == "features":
        t = features.build()
        print(t.groupby("split")["impact"].agg(["size", "sum"]))
    elif args.command == "other-days":
        print(len(gold.comparison_days()), "comparisons")


if __name__ == "__main__":
    main()
