"""The files in data/ and results/ have to agree with the code."""

import json

import numpy as np
import pandas as pd
import pytest
from experiments.train import PREDICTIONS, load
from sklearn.metrics import average_precision_score

from incident_impact import features, gold, models
from incident_impact.config import DATA, RESULTS, TABLES


@pytest.fixture(scope="module")
def sets():
    return load()


def test_labels_can_be_rebuilt():
    inc = pd.read_parquet(DATA / "incidents.parquet").set_index("incident")
    sections = dict(tuple(pd.read_parquet(DATA / "corridors.parquet").groupby("incident")))
    speeds = dict(tuple(pd.read_parquet(DATA / "speeds.parquet").groupby("site_id")))
    labels = pd.read_parquet(DATA / "labels.parquet")
    for r in labels.sample(40, random_state=1).itertuples():
        i, section = inc.loc[r.incident], sections[r.incident]
        readings = pd.concat([speeds[s] for s in section["site_id"] if s in speeds])
        s = gold.delay_series(section, readings, i["t_start"], i["t_until"])
        after = s[s["t"] >= i["t_start"].floor("min")]["delay_s"]
        assert gold.has_impact(after) == r.impact
        assert after.max() == pytest.approx(r.peak_delay_s)


def test_features_can_be_rebuilt():
    stored = pd.read_parquet(DATA / "features.parquet")
    pd.testing.assert_frame_equal(features.build(save=False), stored, rtol=1e-6)


def test_no_reading_comes_from_the_future():
    inc = pd.read_parquet(DATA / "incidents.parquet")
    inc = inc[inc["incident"].isin(pd.read_parquet(DATA / "labels.parquet")["incident"])]
    sections = pd.read_parquet(DATA / "corridors.parquet")
    used = features.known_speeds(inc, sections)
    last = used.groupby("incident")["t_measured"].max()
    arrival = inc.set_index("incident")["t_arrival_local"]
    age = (arrival.loc[last.index] - last).dt.total_seconds()
    # A speed needs at least a minute to be measured and published.
    assert age.min() > 60


def test_periods_do_not_mix(sets):
    assert sets["train"]["day"].max() < sets["test"]["day"].min()
    assert sets["test"]["day"].max() < sets["later"]["day"].min()


def test_the_chosen_model_gives_the_published_score(sets):
    columns = models.FEATURE_SETS["message + sensors"]
    best = json.loads((RESULTS / "parameters.json").read_text())["impact"]["XGBoost | message + sensors"]
    train = sets["train"]
    y = train["impact"].mean()
    model = models.classifiers((1 - y) / y)["XGBoost"][0]
    ints = {"m__max_depth", "m__min_child_weight"}
    best = {k[3:]: int(v) if k in ints else v for k, v in best.items()}
    fitted = models.pipeline(model.set_params(**best), columns).fit(train[columns], train["impact"])
    table = pd.read_csv(TABLES / "classification.csv").set_index(["features", "model", "period"])
    for period in ("test", "later"):
        p = fitted.predict_proba(sets[period][columns])[:, 1]
        score = average_precision_score(sets[period]["impact"], p)
        published = table.loc[("message + sensors", "XGBoost", period), "pr_auc"]
        assert score == pytest.approx(published, abs=0.01)


def test_predictions_match_the_table():
    table = pd.read_csv(TABLES / "classification.csv")
    for period in ("test", "later"):
        pred = pd.read_parquet(PREDICTIONS / f"impact_{period}.parquet")
        for r in table[table["period"] == period].itertuples():
            name = f"{r.model} | {r.features}"
            if name in pred:
                assert np.isclose(average_precision_score(pred["impact"], pred[name]), r.pr_auc)
