"""Trains every model with every feature set and scores it on the two test periods.

    python -m experiments.train                # about 40 min on a 6-core CPU
    python -m experiments.train impact --skip-tabpfn

Choices are made on the training days only. `test` goes up to 11 December and `later` was
collected after the models were final.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict

from incident_impact import models, scores
from incident_impact.config import DATA, RESULTS, RUNS, TABLES

PREDICTIONS = RESULTS / "predictions"
PERIODS = ["test", "later"]
TARGETS = ["lost_vh", "total_vh"]


def load(path=DATA / "features.parquet"):
    t = pd.read_parquet(path)
    return {s: g.reset_index(drop=True) for s, g in t.groupby("split")}


def by_fold(model, columns, x, y, days, task):
    """Out-of-fold predictions and mean fold score of a model that needs no search."""
    out, fold_scores = np.zeros(len(x)), []
    for a, b in GroupKFold(models.FOLDS).split(x, groups=days):
        fitted = models.pipeline(clone(model), columns).fit(x.iloc[a][columns], y[a])
        if task == "class":
            out[b] = fitted.predict_proba(x.iloc[b][columns])[:, 1]
            fold_scores.append(average_precision_score(y[b], out[b]))
        else:
            out[b] = fitted.predict(x.iloc[b][columns])
            fold_scores.append(mean_absolute_error(y[b], out[b]))
    return (
        models.pipeline(clone(model), columns).fit(x[columns], y),
        out,
        float(np.mean(fold_scores)),
    )


def classification(sets, with_tabpfn=True):
    train = sets["train"]
    y, days = train["impact"].to_numpy(), train["day"]
    rows, fitted = [], {}
    pred = {p: sets[p][["incident", "day", "category", "impact", "total_vh", "lost_vh"]].copy()
            for p in PERIODS}  # fmt: skip

    def record(features, name, cv, threshold, probability):
        for p in PERIODS:
            pred[p][f"{name} | {features}"] = probability[p]
            s = scores.class_scores(sets[p]["impact"].to_numpy(), probability[p], threshold)
            rows.append({"features": features, "model": name, "period": p, "cv_pr_auc": cv, **s})
        print(f"{features:30s}{name:12s} cv {cv:.3f}  test {rows[-2]['pr_auc']:.3f}  "
              f"later {rows[-1]['pr_auc']:.3f}", flush=True)  # fmt: skip

    oof = np.zeros(len(train))
    for a, b in GroupKFold(models.FOLDS).split(train, groups=days):
        oof[b] = models.group_rate(train.iloc[a], train.iloc[b], "impact", "mean")
    record("none", "group rate", average_precision_score(y, oof), scores.best_f1_threshold(y, oof),
           {p: models.group_rate(train, sets[p], "impact", "mean") for p in PERIODS})  # fmt: skip
    record("none", "always no", y.mean(), 0.5, {p: np.zeros(len(sets[p])) for p in PERIODS})
    # A rule with no learning: the larger the delay already on the sensors, the higher the risk.
    column = "delay_max_10min_s"
    rule = {p: sets[p][column].fillna(0).to_numpy() for p in PERIODS}
    base = train[column].fillna(0).to_numpy()
    cut = scores.best_f1_threshold(y, base)
    for p in PERIODS:
        truth = sets[p]["impact"].to_numpy()
        s = scores.class_scores(truth, rule[p], cut) | {"brier": np.nan}
        rows.append({"features": "none", "model": "delay rule", "period": p,
                     "cv_pr_auc": average_precision_score(y, base), **s})  # fmt: skip
        pred[p]["delay rule | none"] = rule[p]

    weight = (1 - y.mean()) / y.mean()
    for features, columns in models.FEATURE_SETS.items():
        for name, (model, space) in models.classifiers(weight).items():
            found = models.search(model, space, columns, train, y, days, "average_precision")
            best = found.best_estimator_
            oof = cross_val_predict(clone(best), train[columns], y, groups=days,
                                    cv=GroupKFold(models.FOLDS), method="predict_proba")[:, 1]  # fmt: skip
            threshold = scores.best_f1_threshold(y, oof)
            record(features, name, found.best_score_, threshold,
                   {p: best.predict_proba(sets[p][columns])[:, 1] for p in PERIODS})  # fmt: skip
            fitted[(features, name)] = (best, columns, threshold, found.best_params_)
        if with_tabpfn:
            best, oof, cv = by_fold(models.tabpfn("class"), columns, train, y, days, "class")
            record(features, "TabPFN", cv, scores.best_f1_threshold(y, oof),
                   {p: best.predict_proba(sets[p][columns])[:, 1] for p in PERIODS})  # fmt: skip
    return pd.DataFrame(rows), pred, fitted


def regression(sets, target, with_tabpfn=True):
    data = {s: t[t["impact"] & t[target].notna()].reset_index(drop=True) for s, t in sets.items()}
    train = data["train"]
    y, days = np.log1p(train[target].to_numpy()), train["day"]
    rows, fitted = [], {}
    pred = {p: data[p][["incident", "day", target]].copy() for p in PERIODS}

    def record(features, name, cv, value):
        for p in PERIODS:
            pred[p][f"{name} | {features}"] = value[p]
            s = scores.value_scores(data[p][target].to_numpy(), value[p])
            rows.append(
                {
                    "features": features,
                    "model": name,
                    "period": p,
                    "cv_log_mae": cv,
                    **s,
                }
            )
        print(f"{target} {features:30s}{name:12s} cv {cv:.3f}", flush=True)

    record("none", "group median", np.nan,
           {p: models.group_rate(train, data[p], target, "median") for p in PERIODS})  # fmt: skip
    for features, columns in models.FEATURE_SETS.items():
        for name, (model, space) in models.regressors().items():
            found = models.search(model, space, columns, train, y, days, "neg_mean_absolute_error")
            best = found.best_estimator_
            record(features, name, -found.best_score_,
                   {p: np.expm1(best.predict(data[p][columns])) for p in PERIODS})  # fmt: skip
            fitted[(features, name)] = (best, columns, None, found.best_params_)
        if with_tabpfn:
            best, _, cv = by_fold(models.tabpfn("value"), columns, train, y, days, "value")
            record(features, "TabPFN", cv,
                   {p: np.expm1(best.predict(data[p][columns])) for p in PERIODS})  # fmt: skip
    return pd.DataFrame(rows), pred, fitted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="*", default=["impact", *TARGETS])
    parser.add_argument("--skip-tabpfn", action="store_true")
    args = parser.parse_args()
    for folder in (TABLES, PREDICTIONS, RUNS):
        folder.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "parameters.json"
    params = json.loads(path.read_text()) if path.exists() else {}

    sets = load()
    for target in args.targets:
        if target == "impact":
            table, pred, fitted = classification(sets, not args.skip_tabpfn)
            table.to_csv(TABLES / "classification.csv", index=False)
            chosen = fitted[("message + sensors", "XGBoost")]
        else:
            table, pred, fitted = regression(sets, target, not args.skip_tabpfn)
            table.to_csv(TABLES / f"regression_{target}.csv", index=False)
            chosen = fitted[("message + sensors + physics", "XGBoost")]
        for p in PERIODS:
            pred[p].to_parquet(PREDICTIONS / f"{target}_{p}.parquet", index=False)
        joblib.dump(chosen, RUNS / f"{target}.joblib")
        params[target] = {f"{m} | {f}": v[3] for (f, m), v in fitted.items()}
        path.write_text(json.dumps(params, indent=1, default=float))


if __name__ == "__main__":
    main()
