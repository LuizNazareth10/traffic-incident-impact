"""What the ranking is worth: share of the delay found in the first k% of the warnings."""

import numpy as np
import pandas as pd

from experiments.train import PERIODS, PREDICTIONS
from incident_impact.config import DATA, TABLES
from incident_impact.scores import RESAMPLES, covered

RANKINGS = {
    "model": "XGBoost | message + sensors",
    "delay rule": "delay rule | none",
    "group rate": "group rate | none",
}
FRACTIONS = [0.05, 0.10, 0.20, 0.30]


def main():
    other = pd.read_parquet(DATA / "comparison_days.parquet").groupby("incident")["total_vh"].median()
    curves, rows = [], []
    for period in PERIODS:
        f = pd.read_parquet(PREDICTIONS / f"impact_{period}.parquet")
        # What the section does not usually have at that time of the day.
        f["extra_vh"] = (f["total_vh"] - f["incident"].map(other).fillna(0)).clip(lower=0)
        rng = np.random.default_rng(42)
        samples = [rng.integers(0, len(f), len(f)) for _ in range(RESAMPLES)]
        for target in ["total_vh", "extra_vh", "lost_vh"]:
            v = f[target].fillna(0).clip(lower=0).to_numpy()
            rank = {name: f[c].to_numpy() for name, c in RANKINGS.items()}
            for k in np.linspace(0, 1, 101):
                row = {"period": period, "target": target, "fraction": k, "random": k}
                row |= {name: covered(v, s, k) for name, s in rank.items()}
                curves.append(row | {"best possible": covered(v, v, k)})
            for k in FRACTIONS:
                gain = [
                    covered(v[i], rank["model"][i], k) - covered(v[i], rank["group rate"][i], k)
                    for i in samples
                ]
                low, high = np.percentile(gain, [2.5, 97.5])
                rows.append({"period": period, "target": target, "fraction": k,
                             "hours": v.sum(), **{n: covered(v, s, k) for n, s in rank.items()},
                             "best possible": covered(v, v, k), "gain": np.median(gain),
                             "low": low, "high": high})  # fmt: skip
    pd.DataFrame(curves).to_csv(TABLES / "value_curve.csv", index=False)
    pd.DataFrame(rows).to_csv(TABLES / "value.csv", index=False)


if __name__ == "__main__":
    main()
