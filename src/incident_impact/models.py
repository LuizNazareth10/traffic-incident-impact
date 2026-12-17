"""The candidates, from the simplest to the most flexible, with the search space of each one."""

import os

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

SEED = 42
SEARCH_DRAWS = 25
FOLDS = 4

CATEGORICAL = ["category", "carriageway", "subtype"]
MESSAGE = [
    "hour", "weekend", "peak", "n_sensors", "section_km", "detection_s", "publication_s",
    "warning_age_s", "evidence", "inspector", "known_by_centre", "from_ndw",
]  # fmt: skip
SENSORS = [
    "sensors_reading", "normal_speed_kmh", "normal_flow_vpm", "delay_now_s", "delay_max_10min_s",
    "delay_before_start_s", "trend_5min_s", "largest_drop_pct", "reading_age_s",
]  # fmt: skip
PHYSICS = ["initial_loss_vh", "delay_per_km"]

FEATURE_SETS = {
    "message": CATEGORICAL + MESSAGE,
    "message + sensors": CATEGORICAL + MESSAGE + SENSORS,
    "message + sensors + physics": CATEGORICAL + MESSAGE + SENSORS + PHYSICS,
}

# Most values are close to zero and a few are huge, so these columns go through log(1 + x).
LONG_TAIL = {
    "detection_s", "publication_s", "warning_age_s", "delay_now_s", "delay_max_10min_s",
    "delay_before_start_s", "reading_age_s", "normal_flow_vpm", "initial_loss_vh", "delay_per_km",
}  # fmt: skip


def circular_hour(x):
    h = np.asarray(x, dtype=float)
    return np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)])


def log_positive(x):
    return np.log1p(np.clip(np.asarray(x, dtype=float), 0, None))


def preprocessing(columns):
    cat = [c for c in columns if c in CATEGORICAL]
    tail = [c for c in columns if c in LONG_TAIL]
    rest = [c for c in columns if c not in {*cat, *tail, "hour"}]
    log = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(log_positive),
        StandardScaler(),
    )
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat),
            (
                "hour",
                FunctionTransformer(circular_hour),
                [c for c in columns if c == "hour"],
            ),
            ("log", log, tail),
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                rest,
            ),
        ]
    )


DEEP_LAYERS = [(64, 32), (128, 64), (128, 64, 32), (256, 128), (256, 128, 64)]


def classifiers(positive_weight):
    return {
        "linear": (
            LogisticRegression(class_weight="balanced", max_iter=2000),
            {"m__C": loguniform(1e-3, 1e2)},
        ),
        "kNN": (
            KNeighborsClassifier(),
            {"m__n_neighbors": randint(5, 80), "m__weights": ["uniform", "distance"]},
        ),
        "tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"m__max_depth": randint(2, 8), "m__min_samples_leaf": randint(5, 60)},
        ),
        "forest": (
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=4,
            ),
            {
                "m__max_depth": [4, 6, 8, 12, None],
                "m__min_samples_leaf": randint(1, 30),
                "m__max_features": ["sqrt", 0.3, 0.5],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                scale_pos_weight=positive_weight,
                eval_metric="logloss",
                random_state=SEED,
                n_jobs=4,
            ),
            {
                "m__max_depth": randint(2, 7),
                "m__learning_rate": loguniform(0.01, 0.3),
                "m__subsample": uniform(0.6, 0.4),
                "m__colsample_bytree": uniform(0.5, 0.5),
                "m__min_child_weight": randint(1, 10),
            },
        ),
        "MLP": (
            MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED),
            {
                "m__hidden_layer_sizes": [(16,), (32,), (32, 16), (64, 32)],
                "m__alpha": loguniform(1e-4, 1e0),
                "m__learning_rate_init": loguniform(1e-4, 1e-2),
            },
        ),
        "deep MLP": (
            MLPClassifier(max_iter=2000, early_stopping=True, random_state=SEED),
            {
                "m__hidden_layer_sizes": DEEP_LAYERS,
                "m__alpha": loguniform(1e-4, 1e1),
                "m__learning_rate_init": loguniform(1e-4, 1e-2),
                "m__batch_size": [32, 64, 128],
            },
        ),
    }


def regressors():
    return {
        "linear": (Ridge(), {"m__alpha": loguniform(1e-2, 1e3)}),
        "kNN": (
            KNeighborsRegressor(),
            {"m__n_neighbors": randint(3, 40), "m__weights": ["uniform", "distance"]},
        ),
        "tree": (
            DecisionTreeRegressor(random_state=SEED),
            {"m__max_depth": randint(2, 8), "m__min_samples_leaf": randint(5, 40)},
        ),
        "forest": (
            RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=4),
            {
                "m__max_depth": [3, 5, 8, None],
                "m__min_samples_leaf": randint(1, 20),
                "m__max_features": ["sqrt", 0.3, 0.5, 1.0],
            },
        ),
        "XGBoost": (
            XGBRegressor(n_estimators=300, random_state=SEED, n_jobs=4),
            {
                "m__max_depth": randint(2, 6),
                "m__learning_rate": loguniform(0.01, 0.3),
                "m__subsample": uniform(0.6, 0.4),
                "m__colsample_bytree": uniform(0.5, 0.5),
                "m__min_child_weight": randint(1, 10),
            },
        ),
        "MLP": (
            MLPRegressor(max_iter=3000, early_stopping=True, random_state=SEED),
            {
                "m__hidden_layer_sizes": [(8,), (16,), (32, 16)],
                "m__alpha": loguniform(1e-3, 1e1),
                "m__learning_rate_init": loguniform(1e-4, 1e-2),
            },
        ),
        "deep MLP": (
            MLPRegressor(max_iter=3000, early_stopping=True, random_state=SEED),
            {
                "m__hidden_layer_sizes": DEEP_LAYERS,
                "m__alpha": loguniform(1e-4, 1e1),
                "m__learning_rate_init": loguniform(1e-4, 1e-2),
                "m__batch_size": [32, 64, 128],
            },
        ),
    }


def tabpfn(task):
    """TabPFN v2 on the CPU. It has nothing to tune, the training rows are its context."""
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    torch.set_num_threads(4)
    model = TabPFNClassifier if task == "class" else TabPFNRegressor
    return model.create_default_for_version(ModelVersion.V2, device="cpu", n_estimators=4, random_state=SEED)


def pipeline(model, columns):
    return Pipeline([("prep", preprocessing(columns)), ("m", model)])


def search(model, space, columns, x, y, days, scoring, seed=SEED):
    """25 random draws, validated on whole days that were left out."""
    found = RandomizedSearchCV(
        pipeline(model, columns),
        space,
        n_iter=SEARCH_DRAWS,
        scoring=scoring,
        cv=GroupKFold(FOLDS),
        random_state=seed,
        error_score="raise",
    )
    return found.fit(x[columns], y, groups=days)


def group_rate(train, test, target, how):
    """What happened before to incidents of the same type and period. Small groups use the type."""
    overall = train[target].agg(how)
    by_type = train.groupby("category")[target].agg([how, "size"])
    by_group = train.groupby(["category", "peak"])[target].agg([how, "size"])
    out = []
    for r in test.itertuples():
        if (r.category, r.peak) in by_group.index and by_group.loc[(r.category, r.peak), "size"] >= 20:
            out.append(by_group.loc[(r.category, r.peak), how])
        elif r.category in by_type.index and by_type.loc[r.category, "size"] >= 20:
            out.append(by_type.loc[r.category, how])
        else:
            out.append(overall)
    return np.asarray(out, dtype=float)
