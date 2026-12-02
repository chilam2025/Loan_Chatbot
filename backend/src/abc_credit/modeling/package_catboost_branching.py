"""Package the branching-questionnaire model and estimate its hidden-test performance.

Two steps, both on every cleaned labelled record (training, validation and
internal test partitions together, 108,403 rows):

1. Nested estimate. Five profile-grouped outer folds. Inside each outer fold
   the cutoff for 40% DECLINED recall is chosen from three inner folds of the
   outer-training rows only; a model fitted on all outer-training rows is then
   scored on the untouched outer fold with that cutoff. This repeats, five
   times, exactly what happens when the packaged model meets an unseen test
   set, so the spread of the five results shows what to expect.

2. Final model. The cutoff is chosen from out-of-fold scores over all rows
   (models fitted on 80% of the data), and the packaged model is fitted on all
   rows. Training on more data than each cross-validation model saw makes the
   nested estimate conservative for a test set drawn from the same population.

    uv run --project backend python -m abc_credit.modeling.package_catboost_branching

Writes ``models/<version>/decision_model.joblib`` and ``metadata.json``.
"""

import argparse
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from abc_credit.modeling.branching_model import (
    BRANCH_DESIGNS,
    build_branching_pipeline,
    model_fields,
)
from abc_credit.modeling.feature_analysis import load_splits
from abc_credit.modeling.inference import load_model, predict_applications
from abc_credit.modeling.package_catboost_minimal_v2 import (
    RECALL_TARGETS,
    both_class_metrics,
    operating_points,
    profile_ids,
)

DESIGN = "employment_no__income_yes"
MODEL_VERSION = "catboost-branching-v3"
OUTPUT = Path("models/catboost_branching_v3")
TARGET_RECALL = 0.40
OUTER_FOLDS = 5
INNER_FOLDS = 3


def all_labelled_rows():
    splits = load_splits()
    X = pd.concat([splits.X_train, splits.X_validation, splits.X_test]).reset_index(drop=True)
    y = pd.concat([splits.y_train, splits.y_validation, splits.y_test]).eq("DECLINED").astype(int)
    return X, y.reset_index(drop=True)


def oof_scores(X, y, groups, design, folds, threads, seed=42, label=""):
    scores = np.empty(len(y))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    fields = model_fields(design)
    for fold, (fit, held_out) in enumerate(splitter.split(X, y, groups), 1):
        started = perf_counter()
        model = build_branching_pipeline(design, thread_count=threads)
        model.fit(X.iloc[fit][fields], y.iloc[fit])
        scores[held_out] = model.predict_proba(X.iloc[held_out][fields])[:, 1]
        print(f"  {label}fold {fold}/{folds} ({perf_counter() - started:.0f}s)", flush=True)
    return scores


def cutoff_for(y, scores, target=TARGET_RECALL):
    return next(p["cutoff"] for p in operating_points(y, scores) if p["target_recall"] == target)


def evaluate(y, scores, cutoff):
    metrics = both_class_metrics(y, scores, cutoff)
    return {
        "rows": len(y),
        "declines": int(np.asarray(y).sum()),
        "cutoff": float(cutoff),
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "declined_precision": metrics["declined"]["precision"],
        "declined_recall": metrics["declined"]["recall"],
        "declined_f1": metrics["declined"]["f1"],
        "approved_precision": metrics["approved"]["precision"],
        "approved_recall": metrics["approved"]["recall"],
        "approved_f1": metrics["approved"]["f1"],
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "share_flagged": float((np.asarray(scores) >= cutoff).mean()),
        "confusion_matrix_approved_declined": metrics["confusion_matrix_approved_declined"],
    }


def nested_estimate(X, y, groups, design, threads):
    outer = StratifiedGroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=2026)
    fields = model_fields(design)
    results = []
    for fold, (fit, held_out) in enumerate(outer.split(X, y, groups), 1):
        print(f"Nested outer fold {fold}/{OUTER_FOLDS}", flush=True)
        X_fit, y_fit = X.iloc[fit].reset_index(drop=True), y.iloc[fit].reset_index(drop=True)
        inner = oof_scores(X_fit, y_fit, groups.iloc[fit].reset_index(drop=True), design, INNER_FOLDS, threads,
                           label="  inner ")
        cutoff = cutoff_for(y_fit, inner)
        model = build_branching_pipeline(design, thread_count=threads)
        model.fit(X_fit[fields], y_fit)
        scores = model.predict_proba(X.iloc[held_out][fields])[:, 1]
        result = evaluate(y.iloc[held_out], scores, cutoff)
        result["fold"] = fold
        results.append(result)
        print(json.dumps({k: result[k] for k in ("accuracy", "declined_precision", "declined_recall",
                                                 "average_precision")}), flush=True)
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "declined_precision", "declined_recall", "declined_f1",
            "approved_precision", "approved_recall", "approved_f1", "average_precision", "roc_auc", "share_flagged"]
    summary = {
        key: {
            "mean": float(np.mean([r[key] for r in results])),
            "std": float(np.std([r[key] for r in results], ddof=1)),
            "min": float(np.min([r[key] for r in results])),
            "max": float(np.max([r[key] for r in results])),
        }
        for key in keys
    }
    return {"folds": results, "summary": summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", default=DESIGN, choices=list(BRANCH_DESIGNS))
    parser.add_argument("--version", default=MODEL_VERSION)
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)

    artifact_path = args.output / "decision_model.joblib"
    metadata_path = args.output / "metadata.json"
    if artifact_path.exists() or metadata_path.exists():
        raise FileExistsError(f"{args.output} already holds a model; use a new version and directory.")

    X, y = all_labelled_rows()
    groups = profile_ids(X)
    fields = model_fields(args.design)
    print(f"{len(y)} labelled rows, {int(y.sum())} declines, design {args.design}", flush=True)

    nested = nested_estimate(X, y, groups, args.design, args.threads)

    print("Choosing the final cutoff from out-of-fold scores", flush=True)
    oof = oof_scores(X, y, groups, args.design, OUTER_FOLDS, args.threads, label="cutoff ")
    threshold = cutoff_for(y, oof)
    points = operating_points(y, oof)

    print("Fitting the final model on all rows", flush=True)
    started = perf_counter()
    pipeline = build_branching_pipeline(args.design, thread_count=2)
    pipeline.fit(X[fields], y)
    training_seconds = perf_counter() - started

    metadata = {
        "model_version": args.version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Predict historical loan approval decisions",
        "status": "Academic prototype with limited decline recall",
        "model_type": "CatBoostClassifier pipeline, branching questionnaire",
        "questionnaire_design": args.design,
        "branching": BRANCH_DESIGNS[args.design],
        "branching_rule": "Follow-up fields the applicant was not asked are replaced inside the pipeline "
                          "with a 'not asked' marker, so batch files with every column are scored exactly "
                          "as the chatbot scores them.",
        "feature_columns": fields,
        "label_mapping": {"APPROVED": 0, "DECLINED": 1},
        "positive_class": "DECLINED",
        "positive_class_index": 1,
        "threshold": threshold,
        "decision_rule": "DECLINED if probability_declined >= threshold; otherwise APPROVED",
        "threshold_selection": {
            "data": f"Out-of-fold scores from {OUTER_FOLDS} profile-grouped folds over all labelled rows",
            "method": "Highest cutoff that reaches the target DECLINED recall",
            "target_recall": TARGET_RECALL,
        },
        "operating_points_out_of_fold": points,
        "out_of_fold_metrics_at_threshold": evaluate(y, oof, threshold),
        "expected_unseen_performance": {
            "method": f"Nested {OUTER_FOLDS}-fold profile-grouped cross-validation; cutoff chosen inside each "
                      f"outer-training split from {INNER_FOLDS} inner folds",
            **nested,
        },
        "training_rows": len(y),
        "training_declines": int(y.sum()),
        "training_seconds": training_seconds,
        "hyperparameters": {"iterations": 600, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 10,
                            "random_seed": 42},
        "unused_inputs": ["Qualifications", "Resident_Type", "Gender", "ID"],
        "recall_targets": list(RECALL_TARGETS),
        "environment": {
            "python": platform.python_version(),
            "catboost": version("catboost"),
            "scikit-learn": version("scikit-learn"),
            "pandas": version("pandas"),
        },
    }

    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, artifact_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    restored = load_model(artifact_path)
    check = predict_applications(restored, X[fields].head(50))
    np.testing.assert_allclose(check["probability_declined"].to_numpy(),
                               pipeline.predict_proba(X[fields].head(50))[:, 1])
    print(json.dumps({"threshold": threshold, "expected": nested["summary"]["accuracy"]}, indent=2))
    print("Saved", artifact_path)


if __name__ == "__main__":
    main()
