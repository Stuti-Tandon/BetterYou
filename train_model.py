"""Train BetterYou's six-feature productivity model.

The evaluation uses a user-grouped holdout and GroupKFold so records from
one user cannot occur in both training and validation folds. After evaluation,
the selected pipeline is refitted on all available rows for app deployment.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "everyday_life_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "betteryou_model.joblib"
METRICS_PATH = MODEL_DIR / "training_metrics.json"
FEATURES = [
    "sleep_hours",
    "mood_score",
    "steps",
    "exercise_minutes",
    "caffeine_mg",
    "screen_time_hours",
]
TARGET = "productivity_rating"
GROUP = "user_id"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place everyday_life_dataset.csv in BetterYou/data/raw/ and run this script again."
        )

    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET, GROUP]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Keep only the six UI features, target, and grouping identifier.
    data = df[required].copy()
    for column in FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=[TARGET, GROUP])
    data = data.replace([np.inf, -np.inf], np.nan)

    X = data[FEATURES]
    y = data[TARGET].astype(float)
    groups = data[GROUP]

    if groups.nunique() < 6:
        raise ValueError("At least six distinct users are required for grouped 5-fold CV.")

    # Hold out complete users for a fairer estimate of unseen-user performance.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    assert set(groups_train).isdisjoint(set(groups.iloc[test_idx]))

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200, max_features=0.5, random_state=42)),
    ])

    cv = GroupKFold(n_splits=5)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"model__min_samples_leaf": [10, 20, 50]},
        scoring="neg_mean_absolute_error",
        cv=cv,
        refit=True,
    )
    search.fit(X_train, y_train, groups=groups_train)

    validation_model = search.best_estimator_
    test_predictions = validation_model.predict(X_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    metrics = {
        "dataset_rows_used": int(len(data)),
        "unique_users": int(groups.nunique()),
        "features": FEATURES,
        "model": "RandomForestRegressor",
        "n_trees": 200,
        "selected_min_samples_leaf": int(search.best_params_["model__min_samples_leaf"]),
        "group_cv_mae": float(-search.best_score_),
        "holdout_test_mae": float(mean_absolute_error(y_test, test_predictions)),
        "holdout_test_mse": float(mean_squared_error(y_test, test_predictions)),
        "holdout_test_r2": float(r2_score(y_test, test_predictions)),
        "dummy_baseline_test_mae": float(mean_absolute_error(y_test, baseline_predictions)),
        "dummy_baseline_test_mse": float(mean_squared_error(y_test, baseline_predictions)),
        "dummy_baseline_test_r2": float(r2_score(y_test, baseline_predictions)),
        "train_users": int(groups_train.nunique()),
        "test_users": int(groups.iloc[test_idx].nunique()),
        "note": (
            "Holdout metrics are from unseen users. The deployment model is refitted "
            "on all rows after evaluation. Mood-score timing is not verified; if it "
            "was recorded after productivity, it may introduce target leakage."
        ),
    }

    # Refit the selected six-feature pipeline on all data for the Streamlit app.
    final_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_features=0.5,
            min_samples_leaf=metrics["selected_min_samples_leaf"],
            random_state=42,
        )),
    ])
    final_model.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved evaluation metrics: {METRICS_PATH}")
    print(json.dumps(metrics, indent=2))
    print("Feature importance:")
    importances = final_model.named_steps["model"].feature_importances_
    for name, importance in sorted(zip(FEATURES, importances), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {importance:.6f}")


if __name__ == "__main__":
    main()
