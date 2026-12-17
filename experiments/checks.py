"""How far the main result can be trusted. Every check uses XGBoost with message + sensors.

arrival      what happens if readings are joined by measurement time, ignoring when they arrived
later_type   the same for the type of incident, which later messages can change
waiting      predicting 5, 10 and 15 minutes after the warning, and what that wait costs
label        other definitions of impact
days         how many training days are needed
seeds        ten repetitions of the hyperparameter search
types        one score per type of incident and period of the day
calibration  do the probabilities mean what they say
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from experiments.train import PERIODS, PREDICTIONS, load
from incident_impact import features, gold, models, scores
from incident_impact.config import DATA, RESULTS, TABLES

COLUMNS = models.FEATURE_SETS["message + sensors"]


def xgboost(train, y=None, seed=models.SEED):
    y = train["impact"].to_numpy() if y is None else y
    model, space = models.classifiers((1 - y.mean()) / y.mean())["XGBoost"]
    found = models.search(model, space, COLUMNS, train, y, train["day"], "average_precision", seed)
    return found.best_estimator_


def probability(model, x):
    return model.predict_proba(x[COLUMNS])[:, 1]


def both_scores(y, p):
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}


def split_sets(t):
    return {s: g.reset_index(drop=True) for s, g in t.groupby("split")}


def arrival(sets):
    naive = split_sets(features.build(only_arrived=False, save=False))
    right, wrong = xgboost(sets["train"]), xgboost(naive["train"])
    rows, pairs = [], {}
    for p in PERIODS:
        y = sets[p]["impact"].to_numpy()
        assert (naive[p]["incident"] == sets[p]["incident"]).all()
        ours = probability(right, sets[p])
        reported = probability(wrong, naive[p])
        real = probability(wrong, sets[p])
        for name, v in [("joined by arrival", ours), ("joined by measurement, reported", reported),
                        ("joined by measurement, in use", real)]:  # fmt: skip
            rows.append({"period": p, "features": name, **both_scores(y, v)})
        pairs[p] = {
            "in_use_minus_reported": scores.paired_bootstrap(y, real, reported, average_precision_score),
            "reported_minus_ours": scores.paired_bootstrap(y, reported, ours, average_precision_score),
        }
    pd.DataFrame(rows).to_csv(TABLES / "arrival.csv", index=False)
    return pairs


def later_type(sets):
    """The same mistake in the messages: using the type that the incident only received later."""
    inc = pd.read_parquet(DATA / "incidents.parquet").set_index("incident")["final_category"]
    final = {s: t.assign(category=t["incident"].map(inc)) for s, t in sets.items()}
    right, wrong = xgboost(sets["train"]), xgboost(final["train"])
    rows = []
    for p in PERIODS:
        y = sets[p]["impact"].to_numpy()
        changed = (final[p]["category"] != sets[p]["category"]).to_numpy()
        rows.append({"period": p, "changed": int(changed.sum()), "changed_impact": int(y[changed].sum()),
                     "ours": average_precision_score(y, probability(right, sets[p])),
                     "reported": average_precision_score(y, probability(wrong, final[p])),
                     "in_use": average_precision_score(y, probability(wrong, sets[p]))})  # fmt: skip
    pd.DataFrame(rows).to_csv(TABLES / "later_type.csv", index=False)


def waiting(sets):
    labels = pd.read_parquet(DATA / "labels.parquet").set_index("incident")
    delay = dict(tuple(pd.read_parquet(DATA / "delay.parquet").groupby("incident")))
    start = pd.read_parquet(DATA / "incidents.parquet").set_index("incident")["t_start"]
    rows = []
    for wait in [0, 5, 10, 15]:
        t = sets if wait == 0 else split_sets(features.build(wait_min=wait, save=False))
        model = xgboost(t["train"])
        for p in PERIODS:
            y = t[p]["impact"].to_numpy()
            lost = []
            for r in t[p][t[p]["impact"]].itertuples():
                s = delay[r.incident]
                s = s[s["t"] >= start[r.incident].floor("min")]
                cost = gold.remaining_cost(s["delay_s"].to_numpy(), s["flow_vpm"].to_numpy())
                cost = np.append(cost, np.zeros(181))[:181]
                age = max(r.warning_age_s / 60, 0)
                at = np.interp([age, age + wait], np.arange(181), cost)
                lost.append(at[0] - at[1])
            rows.append({"wait_min": wait, "period": p, **both_scores(y, probability(model, t[p])),
                         "lost_median_vh": np.median(lost), "lost_total_vh": np.sum(lost),
                         "total_vh": labels.loc[t[p]["incident"], "total_vh"].sum()})  # fmt: skip
    pd.DataFrame(rows).to_csv(TABLES / "waiting.csv", index=False)


def label(sets):
    inc = pd.read_parquet(DATA / "incidents.parquet").set_index("incident")
    lab = pd.read_parquet(DATA / "labels.parquet").set_index("incident")
    delay = pd.read_parquet(DATA / "delay.parquet")
    delay = delay[delay["t"] >= delay["incident"].map(inc["t_start"].dt.floor("min"))]
    arrived = delay["t"] >= delay["incident"].map(inc["t_arrival_local"].dt.ceil("min"))
    per_km = delay["delay_s"] / delay["incident"].map(lab["section_km"])

    def minutes(mask):
        return mask.groupby(delay["incident"]).sum()

    options = {
        f"{s} s for {m} min": minutes(delay["delay_s"] >= s) >= m
        for s in (30, 60, 120) for m in (3, 5, 10)
    }  # fmt: skip
    options["60 s for 5 min, counted after the warning"] = minutes((delay["delay_s"] >= 60) & arrived) >= 5
    options["60 s per km for 5 min"] = minutes(per_km >= 60) >= 5
    path = DATA / "comparison_days.parquet"
    if path.exists():
        other = pd.read_parquet(path).groupby("incident")["impact"].mean()
        usual = other.reindex(lab.index).fillna(0) >= 0.5
        options["60 s for 5 min, not usual on other days"] = lab["impact"] & ~usual
    rows = []
    for name, new in options.items():
        y = {s: sets[s]["incident"].map(new).to_numpy(dtype=bool) for s in sets}
        model = xgboost(sets["train"], y["train"])
        for p in PERIODS:
            base = sets["train"].assign(impact=y["train"])
            rate = models.group_rate(base, sets[p], "impact", "mean")
            rows.append({"label": name, "period": p, "share": y[p].mean(),
                         **both_scores(y[p], probability(model, sets[p])),
                         "pr_auc_group_rate": average_precision_score(y[p], rate)})  # fmt: skip
        print(rows[-2], flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "label.csv", index=False)


def days(sets):
    """Same hyperparameters, fewer training days, five random choices of days for each size."""
    train = sets["train"]
    best = xgboost(train).named_steps["m"].get_params()
    names = sorted(train["day"].unique())
    rng = np.random.default_rng(models.SEED)
    rows = []
    for k in range(1, len(names) + 1):
        for draw in range(1 if k == len(names) else 5):
            part = train[train["day"].isin(rng.choice(names, k, replace=False))]
            if part["impact"].sum() < 5:
                continue
            model = models.classifiers(1.0)["XGBoost"][0].set_params(**best)
            fitted = models.pipeline(model, COLUMNS).fit(part[COLUMNS], part["impact"])
            for p in PERIODS:
                y = sets[p]["impact"].to_numpy()
                rows.append({"days": k, "draw": draw, "incidents": len(part), "period": p,
                             **both_scores(y, probability(fitted, sets[p]))})  # fmt: skip
    pd.DataFrame(rows).to_csv(TABLES / "training_days.csv", index=False)


def seeds(sets):
    rows = []
    for seed in range(10):
        model = xgboost(sets["train"], seed=seed)
        for p in PERIODS:
            y = sets[p]["impact"].to_numpy()
            rows.append(
                {
                    "seed": seed,
                    "period": p,
                    **both_scores(y, probability(model, sets[p])),
                }
            )
    pd.DataFrame(rows).to_csv(TABLES / "seeds.csv", index=False)


def types(sets):
    rows = []
    for p in PERIODS:
        pred = pd.read_parquet(PREDICTIONS / f"impact_{p}.parquet").merge(
            sets[p][["incident", "peak", "weekend", "warning_age_s"]], on="incident"
        )
        groups = {"all": pred["impact"].notna()}
        groups |= {c: pred["category"] == c for c in sorted(pred["category"].unique())}
        groups |= {"peak hours": pred["peak"] == 1, "other hours": pred["peak"] == 0}
        groups |= {d: pred["day"] == d for d in sorted(pred["day"].unique())}
        for name, mask in groups.items():
            g = pred[mask]
            if g["impact"].nunique() < 2:
                continue
            row = {
                "period": p,
                "group": name,
                "incidents": len(g),
                "impact": int(g["impact"].sum()),
            }
            row |= both_scores(g["impact"], g["XGBoost | message + sensors"])
            rate = average_precision_score(g["impact"], g["group rate | none"])
            rows.append(row | {"pr_auc_group_rate": rate})
    pd.DataFrame(rows).to_csv(TABLES / "types.csv", index=False)


def calibration(sets):
    train = sets["train"]
    y = train["impact"].to_numpy()
    model = xgboost(train)
    folds = list(GroupKFold(models.FOLDS).split(train, groups=train["day"]))
    adjusted = CalibratedClassifierCV(model, method="sigmoid", cv=folds).fit(train[COLUMNS], y)
    rows, summary = [], []
    for p in PERIODS:
        pred = pd.read_parquet(PREDICTIONS / f"impact_{p}.parquet")
        truth = sets[p]["impact"].to_numpy()
        options = {
            "XGBoost": probability(model, sets[p]),
            "XGBoost, calibrated": adjusted.predict_proba(sets[p][COLUMNS])[:, 1],
            "group rate": pred["group rate | none"].to_numpy(),
        }
        if "TabPFN | message + sensors" in pred:
            options["TabPFN"] = pred["TabPFN | message + sensors"].to_numpy()
        for name, v in options.items():
            bins = np.clip((v * 10).astype(int), 0, 9)
            t = pd.DataFrame({"bin": bins, "p": v, "y": truth}).groupby("bin")
            t = t.agg(mean_p=("p", "mean"), share=("y", "mean"), size=("y", "size")).reset_index()
            gap = float((t["size"] * (t["mean_p"] - t["share"]).abs()).sum() / len(v))
            rows.append(t.assign(model=name, period=p))
            summary.append({"period": p, "model": name, "brier": brier_score_loss(truth, v),
                            "calibration_error": gap, **both_scores(truth, v)})  # fmt: skip
    pd.concat(rows).to_csv(TABLES / "calibration_bins.csv", index=False)
    pd.DataFrame(summary).to_csv(TABLES / "calibration.csv", index=False)


def comparisons(sets):
    """The differences quoted in the text, with their intervals."""
    pairs = {
        "XGBoost - group rate": ("XGBoost | message + sensors", "group rate | none"),
        "XGBoost - delay rule": ("XGBoost | message + sensors", "delay rule | none"),
        "sensors - message": ("XGBoost | message + sensors", "XGBoost | message"),
        "physics - sensors": ("XGBoost | message + sensors + physics", "XGBoost | message + sensors"),
        "deep MLP - XGBoost": ("deep MLP | message + sensors", "XGBoost | message + sensors"),
        "TabPFN - XGBoost": ("TabPFN | message + sensors", "XGBoost | message + sensors"),
    }  # fmt: skip
    value = {
        "XGBoost - group median": ("XGBoost | message + sensors + physics", "group median | none"),
        "TabPFN - group median": ("TabPFN | message + sensors + physics", "group median | none"),
        "TabPFN - XGBoost": ("TabPFN | message + sensors + physics",
                             "XGBoost | message + sensors + physics"),
    }  # fmt: skip
    rows = []
    frames = {p: pd.read_parquet(PREDICTIONS / f"impact_{p}.parquet") for p in PERIODS}
    frames["both"] = pd.concat(frames.values(), ignore_index=True)
    for p, f in frames.items():
        for name, (a, b) in pairs.items():
            y, score = f["impact"], average_precision_score
            rows.append({"target": "impact", "period": p, "pair": name, "resampled": "incidents",
                         **scores.paired_bootstrap(y, f[a], f[b], score)})  # fmt: skip
            rows.append({"target": "impact", "period": p, "pair": name, "resampled": "days",
                         **scores.day_bootstrap(y, f[a], f[b], f["day"], score)})  # fmt: skip
    for target in ["lost_vh", "total_vh"]:
        for p in PERIODS:
            f = pd.read_parquet(PREDICTIONS / f"{target}_{p}.parquet")
            for name, (a, b) in value.items():
                rows.append({"target": target, "period": p, "pair": name, "resampled": "incidents",
                             **scores.paired_bootstrap(f[target], f[a], f[b],
                                                       scores.minus_log_error)})  # fmt: skip
    pd.DataFrame(rows).to_csv(TABLES / "comparisons.csv", index=False)


CHECKS = {f.__name__: f for f in
          (comparisons, types, seeds, days, calibration, arrival, later_type, waiting, label)}  # fmt: skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*", choices=[*CHECKS, []])
    sets = load()
    for name in parser.parse_args().only or CHECKS:
        print(name, flush=True)
        extra = CHECKS[name](sets)
        if extra:
            (RESULTS / f"{name}.json").write_text(json.dumps(extra, indent=1))


if __name__ == "__main__":
    main()
