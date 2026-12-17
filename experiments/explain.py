"""Why the model decides what it decides: permutation importance, a small tree and past cases."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, make_scorer, mean_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, export_text

from experiments.train import load
from incident_impact import models
from incident_impact.config import RUNS, TABLES


def importance(model, columns, x, y, scorer):
    r = permutation_importance(model, x[columns], y, scoring=scorer, n_repeats=20, random_state=models.SEED)
    t = pd.DataFrame({"feature": columns, "drop": r.importances_mean, "sd": r.importances_std})
    return t.sort_values("drop", ascending=False)


def readable(x, columns, like=None):
    numeric = [c for c in columns if c not in models.CATEGORICAL]
    text = [c for c in columns if c in models.CATEGORICAL]
    t = pd.concat(
        [x[numeric].fillna(x[numeric].median()), pd.get_dummies(x[text], dtype=float)],
        axis=1,
    )
    return t if like is None else t.reindex(columns=like, fill_value=0)


def nodes(tree, names, i=0):
    t = tree.tree_
    node = {"size": int(t.n_node_samples[i]), "alert": float(t.value[i][0][1] / t.value[i][0].sum())}
    if t.children_left[i] != -1:
        node |= {
            "feature": names[t.feature[i]],
            "limit": float(t.threshold[i]),
            "yes": nodes(tree, names, t.children_left[i]),
            "no": nodes(tree, names, t.children_right[i]),
        }
    return node


def main():
    sets = load()
    train, test = sets["train"], sets["test"]
    model, columns, threshold, _ = joblib.load(RUNS / "impact.joblib")
    score = make_scorer(average_precision_score, response_method="predict_proba")
    importance(model, columns, test, test["impact"].to_numpy(), score).to_csv(
        TABLES / "importance_impact.csv", index=False
    )
    lost, lost_columns, _, _ = joblib.load(RUNS / "lost_vh.joblib")
    hit = test[test["impact"] & test["lost_vh"].notna()]
    error = make_scorer(lambda y, p: -mean_absolute_error(y, p))
    importance(lost, lost_columns, hit, np.log1p(hit["lost_vh"].to_numpy()), error).to_csv(
        TABLES / "importance_lost_vh.csv", index=False
    )

    # A tree of three levels trained to copy the decisions of the model.
    x = readable(train, columns)
    decided = {s: model.predict_proba(sets[s][columns])[:, 1] >= threshold for s in sets}
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=models.SEED)
    tree.fit(x, decided["train"])
    same = {s: (tree.predict(readable(sets[s], columns, x.columns)) == decided[s]).mean()
            for s in ("test", "later")}  # fmt: skip
    text = export_text(tree, feature_names=list(x.columns), decimals=1, show_weights=True)
    (TABLES / "surrogate_tree.txt").write_text(
        f"same decision: test {same['test']:.3f}, later {same['later']:.3f}\n\n{text}"
    )

    (TABLES / "surrogate_tree.json").write_text(json.dumps(nodes(tree, list(x.columns)), indent=1))

    # The first hit, miss and false alarm of the test period, with their five nearest past cases.
    prep = model.named_steps["prep"]
    near = NearestNeighbors(n_neighbors=5).fit(prep.transform(train[columns]))
    t = test.assign(p=model.predict_proba(test[columns])[:, 1], alert=decided["test"])
    cases = {
        "hit": t[t["alert"] & t["impact"]],
        "miss": t[~t["alert"] & t["impact"]],
        "false alarm": t[t["alert"] & ~t["impact"]],
    }
    rows = []
    for name, g in cases.items():
        case = g.sort_values("incident").iloc[[0]]
        past = train.iloc[near.kneighbors(prep.transform(case[columns]))[1][0]]
        c = case.iloc[0]
        rows.append({"case": name, "incident": c["incident"], "category": c["category"],
                     "hour": c["hour"], "section_km": c["section_km"],
                     "delay_max_10min_s": c["delay_max_10min_s"],
                     "largest_drop_pct": c["largest_drop_pct"], "probability": c["p"],
                     "past_with_impact": int(past["impact"].sum()),
                     "past_types": ", ".join(past["category"])})  # fmt: skip
    pd.DataFrame(rows).to_csv(TABLES / "cases.csv", index=False)


if __name__ == "__main__":
    main()
