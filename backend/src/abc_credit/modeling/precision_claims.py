"""How high can DECLINED precision honestly go, and what inflates it?

Reads the held-out scores saved by ``compare_all_models`` and answers:

1. The best DECLINED precision each model reaches at each recall level.
2. How much three common evaluation mistakes inflate precision, measured on one
   80/20 split with target-encoded gradient boosting:
   - a random split, so repeated applicant profiles land on both sides;
   - a test set oversampled to 50% declines (oversampling before splitting);
   - quoting APPROVED or weighted-average precision as "precision".

    uv run --project backend python -m abc_credit.modeling.precision_claims

Writes ``precision_by_recall.csv`` and ``precision_pitfalls.csv`` next to the
comparison results.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from abc_credit.modeling.compare_all_models import (
    BASELINE,
    OUTPUT,
    SEED,
    cutoff_for_recall,
    engineered,
)
from abc_credit.modeling.hgb_classifier import TargetEncodedHGB
from abc_credit.modeling.minimal_model import MINIMAL_FIELDS
from abc_credit.modeling.package_catboost_minimal_v2 import profile_ids

RECALLS = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)


def precision_by_recall(y, scores_by_model):
    """Highest precision reachable with at least each recall level."""

    rows = []
    for name, scores in scores_by_model.items():
        if name == BASELINE:
            continue
        precision, recall, _ = precision_recall_curve(y, scores)
        row = {"model": name}
        for target in RECALLS:
            row[f"recall_{target:.0%}"] = float(precision[recall >= target].max())
        rows.append(row)
    return pd.DataFrame(rows)


def _model():
    return Pipeline([
        ("features", FunctionTransformer(engineered)),
        ("classifier", TargetEncodedHGB(hierarchical=True, counts=True, random_state=SEED)),
    ])


def _split_scores(X, y, splitter, groups=None):
    fit, held = next(splitter.split(X, y, groups))
    model = _model().fit(X.iloc[fit][MINIMAL_FIELDS], y.iloc[fit])
    return y.iloc[held].to_numpy(), model.predict_proba(X.iloc[held][MINIMAL_FIELDS])[:, 1]


def pitfalls(X, y):
    rows = []

    def record(setting, truth, scores, cutoff):
        flagged = scores >= cutoff
        rows.append({
            "setting": setting,
            "test_rows": len(truth),
            "test_decline_share": float(truth.mean()),
            "declined_recall": float(flagged[truth == 1].mean()),
            "declined_precision": float(precision_score(truth, flagged, zero_division=0)),
            "approved_precision": float(precision_score(1 - truth, ~flagged, zero_division=0)),
            "weighted_precision": float(precision_score(truth, flagged, average="weighted",
                                                        zero_division=0)),
        })

    grouped = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    truth, scores = _split_scores(X, y, grouped, profile_ids(X))
    cutoff = cutoff_for_recall(truth, scores)
    record("Correct: profile-grouped split, real 5% declines", truth, scores, cutoff)

    strict = np.sort(scores)[-50]
    record("Very strict cutoff (top 50 applications flagged)", truth, scores, strict)

    rng = np.random.default_rng(SEED)
    declines = np.flatnonzero(truth == 1)
    extra = rng.choice(declines, size=int((truth == 0).sum() - len(declines)), replace=True)
    balanced = np.concatenate([np.arange(len(truth)), extra])
    record("Test set oversampled to 50% declines", truth[balanced], scores[balanced], cutoff)

    random = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    truth_r, scores_r = _split_scores(X, y, random)
    record("Random split (repeated profiles on both sides)", truth_r, scores_r,
           cutoff_for_recall(truth_r, scores_r))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    stored = np.load(args.output / "out_of_fold_scores.npz")
    y = stored["y"]
    scores = {name: stored[name] for name in stored.files if name not in ("y", "fold")}
    by_recall = precision_by_recall(y, scores)
    by_recall.to_csv(args.output / "precision_by_recall.csv", index=False)
    print("Best DECLINED precision at each recall level (held-out scores):")
    print(by_recall.round(3).to_string(index=False))

    from abc_credit.modeling.package_catboost_branching import all_labelled_rows

    X, labels = all_labelled_rows()
    table = pitfalls(X, labels)
    table.to_csv(args.output / "precision_pitfalls.csv", index=False)
    print()
    print("What inflates 'precision':")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
