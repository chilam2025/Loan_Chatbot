"""Choose the follow-up question for each active-loan answer by cross-validation.

Every design in ``BRANCH_DESIGNS`` is scored with the same 5 profile-grouped
folds over the training and validation partitions. The internal test
partition is not touched. For each design the script reports out-of-fold
average precision, ROC AUC, and accuracy/precision/recall at the cutoff that
reaches 40% DECLINED recall, plus a paired bootstrap interval for the change in
average precision against the six-question model.

    uv run --project backend python -m abc_credit.modeling.compare_branching_questions

Writes ``reports/generated/branching_comparison.json``.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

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
from abc_credit.modeling.package_catboost_minimal_v2 import (
    both_class_metrics,
    operating_points,
    profile_ids,
)

OUTPUT = Path("reports/generated/branching_comparison.json")
BASELINE = "six_questions"
FOLDS = 5
BOOTSTRAPS = 1000


def development_data():
    splits = load_splits()
    X = pd.concat([splits.X_train, splits.X_validation]).reset_index(drop=True)
    y = pd.concat([splits.y_train, splits.y_validation]).eq("DECLINED").astype(int).reset_index(drop=True)
    return X, y


def out_of_fold(design, X, y, groups, threads):
    scores = np.empty(len(y))
    folds = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    fields = model_fields(design)
    for fold, (fit, held_out) in enumerate(folds.split(X, y, groups), 1):
        started = perf_counter()
        model = build_branching_pipeline(design, thread_count=threads)
        model.fit(X.iloc[fit][fields], y.iloc[fit])
        scores[held_out] = model.predict_proba(X.iloc[held_out][fields])[:, 1]
        print(f"  {design} fold {fold}/{FOLDS} ({perf_counter() - started:.0f}s)", flush=True)
    return scores


def paired_ap_interval(y, base, other, seed=7):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    diffs = []
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(0, len(y), len(y))
        diffs.append(average_precision_score(y[rows], other[rows]) - average_precision_score(y[rows], base[rows]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def summarise(y, scores):
    cutoff = next(p["cutoff"] for p in operating_points(y, scores) if p["target_recall"] == 0.4)
    metrics = both_class_metrics(y, scores, cutoff)
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "cutoff_for_40pct_recall": cutoff,
        "accuracy": metrics["accuracy"],
        "declined_precision": metrics["declined"]["precision"],
        "declined_recall": metrics["declined"]["recall"],
        "declined_f1": metrics["declined"]["f1"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--designs", nargs="*", default=list(BRANCH_DESIGNS))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)

    X, y = development_data()
    groups = profile_ids(X)
    designs = [BASELINE, *[d for d in args.designs if d != BASELINE]]

    scores = {}
    results = {}
    for design in designs:
        print(f"Design {design}", flush=True)
        scores[design] = out_of_fold(design, X, y, groups, args.threads)
        results[design] = summarise(y, scores[design])
        if design != BASELINE:
            results[design]["ap_change_vs_six_questions"] = (
                results[design]["average_precision"] - results[BASELINE]["average_precision"]
            )
            results[design]["ap_change_95pct_interval"] = paired_ap_interval(y, scores[BASELINE], scores[design])
        print(json.dumps({design: results[design]}, indent=2), flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps({"rows": len(y), "declines": int(y.sum()), "folds": FOLDS, "designs": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(OUTPUT.with_suffix(".npz"), y=y.to_numpy(), **scores)
    print("Saved", OUTPUT)


if __name__ == "__main__":
    main()
