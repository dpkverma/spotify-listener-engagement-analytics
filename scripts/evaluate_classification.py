#!/usr/bin/env python3
"""Select conversion classifiers using training CV, then evaluate a holdout once.

Default: authorized assignment workbook. ``--demo`` uses a separate synthetic
workbook and labels every report accordingly. A random user holdout does not
resolve study-window / post-conversion feature timing or prove future validity.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["weekly_sessions", "playlists_followed", "skip_rate", "ad_interactions_per_week"]
CATEGORICAL = ["ab_test_variant"]
TIMING_LIMITATION = (
    "Study-window behaviour may be measured after conversion. This is a retrospective "
    "user holdout, not temporal validation or a validated prospective conversion model. "
    "The features were inherited from prior exploratory analysis; this holdout is not "
    "a new, never-inspected dataset. Probability calibration is not established."
)


def score_classifier(name, estimator, X_test, y_test):
    probabilities = estimator.predict_proba(X_test)[:, 1]
    predictions = estimator.predict(X_test)  # Default threshold; not chosen on test outcomes.
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def evaluate(workbook, output_dir, seed=42, data_kind="authorized_assignment"):
    frame = pd.read_excel(workbook, sheet_name="user_data")
    required = {"user_id", "starting_subscription", "premium_converted", *NUMERIC, *CATEGORICAL}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")
    if frame["user_id"].isna().any() or frame["user_id"].duplicated().any():
        raise ValueError("Expected one row per non-missing user_id; use a group split for repeated users.")
    free = frame.loc[frame["starting_subscription"] == "Free"].copy()
    if free.empty or free["premium_converted"].isna().any():
        raise ValueError("Expected initially Free users with observed binary conversion outcomes.")
    if set(free["premium_converted"].unique()) != {0, 1}:
        raise ValueError("The Free-user target must contain both 0 and 1, with no other labels.")
    if not free["ab_test_variant"].isin(["Control", "Test"]).all():
        raise ValueError("ab_test_variant must contain Control or Test labels.")
    X = free[NUMERIC + CATEGORICAL]
    y = free["premium_converted"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    if y_train.value_counts().min() < 5:
        raise ValueError("At least five training users per class are needed for five-fold CV.")
    minimum_fold_train_rows = len(X_train) - int(np.ceil(len(X_train) / 5))
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=seed),
            {"model__C": [0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        "knn": (
            KNeighborsClassifier(),
            {"model__n_neighbors": [k for k in [5, 15, 31] if k <= minimum_fold_train_rows]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=seed),
            {"model__max_depth": [2, 3, 5], "model__min_samples_leaf": [5, 20],
             "model__class_weight": [None, "balanced"]},
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fitted, selections = {}, []
    for name, (estimator, grid) in candidates.items():
        pipeline = Pipeline([("preprocess", clone(preprocess)), ("model", estimator)])
        search = GridSearchCV(pipeline, grid, cv=cv, scoring="roc_auc", n_jobs=1,
                              error_score="raise", refit=True)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        selections.append({"model": name, "training_cv_roc_auc": float(search.best_score_),
                           "best_parameters": search.best_params_})
    # Freeze selection using TRAINING CV only, before calculating any test metric.
    selected = max(selections, key=lambda item: item["training_cv_roc_auc"])
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    metrics = [
        score_classifier("majority_baseline", baseline, X_test, y_test),
        score_classifier(selected["model"], fitted[selected["model"]], X_test, y_test),
    ]
    report = {
        "data_kind": data_kind,
        "synthetic_notice": "Synthetic scores are software demonstrations, not project findings."
        if data_kind == "synthetic_demonstration" else None,
        "workbook_filename": workbook.name,
        "workbook_sha256": hashlib.sha256(workbook.read_bytes()).hexdigest(),
        "seed": seed,
        "split": "80:20 stratified user split; hyperparameters and model selected on training CV only",
        "threshold": "Estimator default; no threshold selected using holdout outcomes",
        "limitations": TIMING_LIMITATION,
        "eligible_free_users": len(free),
        "train_users": len(X_train), "test_users": len(X_test),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "selected_model": selected["model"],
        "training_cv_selection": selections,
        "holdout_metrics": metrics,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(metrics).to_csv(output_dir / "holdout_metrics.csv", index=False)
    pd.DataFrame([
        {**item, "best_parameters": json.dumps(item["best_parameters"], sort_keys=True)}
        for item in selections
    ]).to_csv(output_dir / "training_cv_selection.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--demo", action="store_true", help="Use only the separately generated synthetic workbook.")
    choice.add_argument("--data", type=Path, help="Path to an authorized original workbook.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.demo:
        workbook = ROOT / "data/spotify_listener_dataset_demo.xlsx"
        kind = "synthetic_demonstration"
        default_output = ROOT / "outputs/synthetic_demo/classification_holdout"
    else:
        workbook = args.data or ROOT / "data/spotify_listener_dataset.xlsx"
        if workbook.name.endswith("_demo.xlsx"):
            parser.error("Use --demo for the synthetic workbook so reports are labelled correctly.")
        kind = "authorized_assignment"
        default_output = ROOT / "outputs/authorized_data/classification_holdout"
    if not workbook.is_file():
        parser.error(f"Workbook not found: {workbook}. Generate demo data with scripts/make_demo_data.py, "
                     "or provide the authorized assignment workbook.")
    output_dir = args.output_dir or default_output
    try:
        report = evaluate(workbook, output_dir, args.seed, kind)
    except ValueError as error:
        parser.error(str(error))
    print("SYNTHETIC SOFTWARE DEMO — NOT ORIGINAL FINDINGS" if args.demo else "AUTHORIZED-DATA RETROSPECTIVE HOLDOUT")
    print(f"Selected using training CV only: {report['selected_model']}")
    print(pd.DataFrame(report["holdout_metrics"]).round(4).to_string(index=False))
    print(TIMING_LIMITATION)
    print(f"Reports: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
