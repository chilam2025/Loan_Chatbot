"""Train, evaluate and package catboost-adaptive-v3 with its dynamic question policy.

Run from the repository root (needs ``data/raw/training_data.csv``)::

    uv run --project backend python -m abc_credit.modeling.package_catboost_adaptive_v3

What it does:

1. Trains the answer-masked CatBoost model (see ``adaptive_model``) on the
   training partition.
2. Locks the decision cutoff exactly as for v2: the highest cutoff reaching
   40% DECLINED recall on held-out, profile-grouped training predictions made
   with all six answers.
3. Scores development validation with all six answers (comparable to v2) and
   with random subsets of answers (how well the model copes with gaps).
4. Simulates the chatbot on validation applications for several stopping
   tolerances and picks the most aggressive one whose decisions still agree
   with the six-answer decision at least ``--min-agreement`` (99%) of the time.
5. Saves ``models/catboost_adaptive_v3/decision_model.joblib`` (pipeline,
   metadata, policy config and reference pool) and a markdown report.
"""

import argparse
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from abc_credit.modeling.adaptive_model import (
    ADAPTIVE_FIELDS,
    MODEL_VERSION,
    QUESTION_FIELDS,
    QUESTIONS,
    build_adaptive_pipeline,
    make_scorer,
    mask_questions,
    training_frame,
)
from abc_credit.modeling.adaptive_policy import AdaptivePolicy, PolicyConfig, simulate

OUTPUT = Path("models/catboost_adaptive_v3")
REPORT = Path("reports/modeling/adaptive_v3_report.md")
V2_ARTIFACT = Path("models/catboost_minimal_v2/decision_model.joblib")
TARGET_RECALL = 0.40
RISK_GRID = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
POOL_ROWS = 2000


# --------------------------------------------------------------------------- metrics
PROFILE_KEY = ["Pincode", "Age", "Net_salary", "Qualifications", "Employment_Type",
               "Resident_Type", "Final_Tier", "PAST_LOANS_ACTIVE"]


def profile_ids(frame):
    """Same applicant-profile key as v2 (kept here so CatBoost is not imported)."""

    return frame[PROFILE_KEY].astype("string").fillna("__MISSING__").agg("|".join, axis=1)


def both_class_metrics(y, probabilities, threshold):
    y = np.asarray(y)
    flagged = np.asarray(probabilities) >= threshold
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())

    def ratio(a, b):
        return a / b if b else 0.0

    def f1(p, r):
        return ratio(2 * p * r, p + r)

    ap, ar = ratio(tn, tn + fn), ratio(tn, tn + fp)
    dp, dr = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "accuracy": ratio(tn + tp, len(y)),
        "balanced_accuracy": (ar + dr) / 2,
        "macro_f1": (f1(ap, ar) + f1(dp, dr)) / 2,
        "approved": {"precision": ap, "recall": ar, "f1": f1(ap, ar)},
        "declined": {"precision": dp, "recall": dr, "f1": f1(dp, dr)},
        "confusion_matrix_approved_declined": [[tn, fp], [fn, tp]],
    }


def ranking_metrics(y, probabilities):
    return {
        "average_precision": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }


def recall_cutoff(y, scores, target=TARGET_RECALL):
    """Highest cutoff whose DECLINED recall reaches ``target``."""

    y = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    caught = np.cumsum(y[order])
    reach = np.argmax(caught >= target * y.sum())
    return float(sorted_scores[reach])


# --------------------------------------------------------------------------- training
def classifier_factory_for(name):
    """``catboost`` (default, needs CatBoost) or ``hgb`` (scikit-learn only)."""

    if name == "hgb":
        from functools import partial

        from abc_credit.modeling.hgb_classifier import TargetEncodedHGB

        # Hierarchical pincode/vehicle encoding + frequency features: best on both
        # held-out training folds and validation among the variants tried.
        return partial(TargetEncodedHGB, hierarchical=True, counts=True)
    if name == "catboost":
        return None
    raise ValueError("classifier must be 'catboost' or 'hgb'")


def fit_adaptive(X, y, *, copies, seed=42, classifier_factory=None):
    rng = np.random.default_rng(seed)
    X_aug, y_aug = mask_questions(X.reset_index(drop=True), y.reset_index(drop=True),
                                  copies=copies, rng=rng)
    classifier = classifier_factory() if classifier_factory else None
    pipeline = build_adaptive_pipeline(seed=seed, classifier=classifier)
    params = {}
    if classifier is not None and "groups" in classifier.fit.__code__.co_varnames:
        # Masked copies follow the originals in order; group them by application.
        params["classifier__groups"] = np.tile(np.arange(len(X)), copies + 1)
    return pipeline.fit(X_aug, y_aug, **params)


def held_out_full_scores(X, y, groups, *, copies, folds=3, classifier_factory=None):
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = np.empty(len(y))
    for fold, (fit, held_out) in enumerate(cv.split(X, y, groups), 1):
        print(f"Cutoff folds: fold {fold}/{folds}", flush=True)
        model = fit_adaptive(X.iloc[fit], y.iloc[fit], copies=copies,
                             classifier_factory=classifier_factory)
        scores[held_out] = make_scorer(model)(X.iloc[held_out])
    return scores


def masked_quality(scorer, X, y, *, seed=7):
    """AP/AUC when only ``k`` randomly chosen questions are answered, k = 1..6."""

    rng = np.random.default_rng(seed)
    rows = {}
    n = len(QUESTIONS)
    for k in range(1, n + 1):
        masked = X.copy()
        ranks = np.argsort(rng.random((len(X), n)), axis=1)  # random question order per row
        for position, question in enumerate(QUESTIONS):
            hidden = ranks[:, position] >= k  # keep the first k questions of each order
            for column in QUESTION_FIELDS[question]:
                masked.loc[hidden, column] = np.nan if column in ("Age", "Loan_Amount",
                                                                  "Vehicle_Price") else None
        rows[k] = ranking_metrics(y, scorer(masked))
    return rows


# --------------------------------------------------------------------------- policy
_FORKED: dict = {}  # policy and rows handed to forked workers (scorers are not picklable)


def _simulate_chunk(args):
    rows, seed = args
    return simulate(_FORKED["policy"], _FORKED["X"].iloc[rows], seed=seed)


def evaluate_policy(policy, X, y, *, seed=0, jobs=1):
    """Simulate the chatbot on ``X``; compare with six-answer decisions on the same rows."""

    import multiprocessing

    started = perf_counter()
    # Workers share the (unpicklable) scorers by forking; where fork does not
    # exist (Windows) the simulation runs in this process.
    if jobs > 1 and "fork" not in multiprocessing.get_all_start_methods():
        jobs = 1
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        _FORKED.update(policy=policy, X=X)
        chunks = np.array_split(np.arange(len(X)), jobs)
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(jobs, mp_context=context) as pool:
            parts = list(pool.map(_simulate_chunk,
                                  [(c, seed + 100_003 * i) for i, c in enumerate(chunks)]))
        sim = pd.concat(parts)
    else:
        sim = simulate(policy, X, seed=seed)
    seconds = perf_counter() - started
    y = np.asarray(y)
    adaptive = sim["probability_adaptive"].to_numpy()
    six = sim["probability_full"].to_numpy()
    metrics = both_class_metrics(y, adaptive, policy.threshold)
    six_metrics = both_class_metrics(y, six, policy.threshold)
    counts = sim["questions_asked"].value_counts().sort_index()
    return sim, {
        "max_flip_risk": policy.config.max_flip_risk,
        "applications": len(sim),
        "mean_questions": float(sim["questions_asked"].mean()),
        "questions_distribution": {int(k): int(v) for k, v in counts.items()},
        "share_finished_before_six": float((sim["questions_asked"] < len(QUESTIONS)).mean()),
        "agreement_with_six_answer_decision": float(
            (sim["decision_adaptive"] == sim["decision_full"]).mean()
        ),
        "declined_recall": metrics["declined"]["recall"],
        "declined_precision": metrics["declined"]["precision"],
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "adaptive_average_precision": float(average_precision_score(y, adaptive)),
        "six_answer_average_precision": float(average_precision_score(y, six)),
        "six_answer_declined_recall": six_metrics["declined"]["recall"],
        "six_answer_declined_precision": six_metrics["declined"]["precision"],
        "six_answer_balanced_accuracy": six_metrics["balanced_accuracy"],
        "declines_in_sample": int(y.sum()),
        "policy_ms_per_application": 1000 * seconds * max(jobs, 1) / max(len(sim), 1),
        "first_question_counts": sim["order"].str.split(",").str[0].value_counts().to_dict(),
    }


def choose_risk(rows, min_agreement):
    """Fewest questions among tolerances that keep agreement >= min_agreement."""

    acceptable = [r for r in rows if r["agreement_with_six_answer_decision"] >= min_agreement]
    if not acceptable:
        return min(rows, key=lambda r: r["max_flip_risk"])
    return min(acceptable, key=lambda r: (r["mean_questions"], r["max_flip_risk"]))


def reference_pool(X, y, rows=POOL_ROWS, seed=42):
    """Training applications the policy samples completions from (private artifact)."""

    sample = X.assign(_y=y.to_numpy()).groupby("_y", group_keys=False).apply(
        lambda part: part.sample(
            n=min(len(part), max(1, round(rows * len(part) / len(X)))), random_state=seed
        ),
        include_groups=False,
    )
    return sample.reindex(columns=ADAPTIVE_FIELDS).reset_index(drop=True)


# --------------------------------------------------------------------------- report
def markdown_report(metadata):
    v = metadata["validation_full_information"]
    lines = [
        f"# {metadata['model_version']}: adaptive questioning report",
        "",
        (f"Generated {metadata['created_at_utc']}. Cutoff {metadata['threshold']:.5f} "
        f"(highest cutoff reaching {TARGET_RECALL:.0%} DECLINED recall on held-out, "
        "profile-grouped training predictions)."),
        "",
        "## Model with all six answers (development validation)",
        "",
        f"| Measure | {metadata['model_version']} | catboost-minimal-v2 |",
        "|---|---|---|",
    ]
    v2 = metadata.get("v2_validation") or {}
    for label, key in [("Average precision", "average_precision"), ("ROC AUC", "roc_auc")]:
        other = f"{v2[key]:.4f}" if key in v2 else "n/a"
        lines.append(f"| {label} | {v['ranking'][key]:.4f} | {other} |")
    m = v["at_cutoff"]
    lines += [
        f"| Accuracy | {m['accuracy']:.2%} | |",
        f"| Balanced accuracy | {m['balanced_accuracy']:.2%} | |",
        (f"| DECLINED precision / recall | {m['declined']['precision']:.2%} / "
        f"{m['declined']['recall']:.2%} | |"),
        "",
        "## Model with some answers missing (validation, random subsets)",
        "",
        "| Questions answered | AP | AUC |",
        "|---|---|---|",
    ]
    for k, row in metadata["validation_by_answers_given"].items():
        lines.append(f"| {k} | {row['average_precision']:.4f} | {row['roc_auc']:.4f} |")
    lines += [
        "",
        "## Dynamic questioning (simulated chatbot on validation)",
        "",
        "Each simulated applicant is scored twice: by the adaptive chatbot, which",
        "stops early, and by the model with all six answers (in brackets).",
        "",
        ("| Stop when flip risk ≤ | Mean questions | Finished before 6 | Same decision as "
        "6 answers | DECLINED recall | DECLINED precision | Balanced acc. | AP |"),
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in metadata["policy_sweep"]:
        lines.append(
            f"| {r['max_flip_risk']:.0%} | {r['mean_questions']:.2f} | "
            f"{r['share_finished_before_six']:.1%} | {r['agreement_with_six_answer_decision']:.2%} | "
            f"{r['declined_recall']:.2%} ({r['six_answer_declined_recall']:.2%}) | "
            f"{r['declined_precision']:.2%} ({r['six_answer_declined_precision']:.2%}) | "
            f"{r['balanced_accuracy']:.2%} ({r['six_answer_balanced_accuracy']:.2%}) | "
            f"{r['adaptive_average_precision']:.4f} ({r['six_answer_average_precision']:.4f}) |"
        )
    if metadata["policy_sweep"]:
        first = metadata["policy_sweep"][0]
        lines += ["", (f"{first['applications']:,} simulated validation applicants, "
                  f"{first['declines_in_sample']} of them declined.")]
    chosen = metadata["adaptive_policy"]
    lines += [
        "",
        (f"Chosen: stop when flip risk ≤ {chosen['max_flip_risk']:.0%} "
        f"(minimum {chosen['min_questions']} questions, always ask "
        f"{', '.join(chosen['always_ask']) or 'nothing'}), the fewest questions whose "
        f"decisions agree with the six-answer decision at least "
        f"{metadata['policy_selection']['min_agreement']:.0%} of the time."),
        "",
    ]
    return "\n".join(lines)


def _package_versions():
    found = {}
    for package in ["catboost", "scikit-learn", "pandas", "numpy", "joblib"]:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


# --------------------------------------------------------------------------- all data
def all_labelled_rows():
    """Training, validation and internal-test partitions together (as catboost-minimal-v3)."""

    from abc_credit.modeling.feature_analysis import load_splits

    splits = load_splits()
    raw = pd.concat([splits.X_train, splits.X_validation, splits.X_test], ignore_index=True)
    labels = pd.concat([splits.y_train, splits.y_validation, splits.y_test], ignore_index=True)
    return raw, training_frame(raw), labels.eq("DECLINED").astype(int)


def _summary(values):
    values = [float(v) for v in values]
    return {"mean": float(np.mean(values)), "min": min(values), "max": max(values),
            "folds": values}


def nested_estimate(X, y, groups, *, copies, factory, config, policy_rows, jobs,
                    outer_folds=5, inner_folds=3):
    """Unseen-data estimate for the six-answer model and the adaptive chatbot.

    Mirrors ``package_catboost_branching``: in each profile-grouped outer fold
    the cutoff comes from inner folds of the outer-training rows only, the model
    is fitted on all outer-training rows, and the untouched outer fold is scored
    with all six answers and through the simulated chatbot.
    """

    cv = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=42)
    six, adaptive = [], []
    for fold, (fit, test) in enumerate(cv.split(X, y, groups), 1):
        print(f"Nested estimate: outer fold {fold}/{outer_folds}", flush=True)
        X_fit, y_fit = X.iloc[fit], y.iloc[fit]
        inner = held_out_full_scores(X_fit, y_fit, groups.iloc[fit], copies=copies,
                                     folds=inner_folds, classifier_factory=factory)
        threshold = recall_cutoff(y_fit.to_numpy(), inner)
        model = fit_adaptive(X_fit, y_fit, copies=copies, classifier_factory=factory)
        scorer = make_scorer(model)
        X_test, y_test = X.iloc[test], y.iloc[test]
        scores = scorer(X_test)
        six.append({"threshold": threshold, **ranking_metrics(y_test, scores),
                    **both_class_metrics(y_test, scores, threshold)})
        sample = X_test.sample(n=min(policy_rows, len(X_test)), random_state=fold)
        policy = AdaptivePolicy(scorer, threshold, reference_pool(X_fit, y_fit), config)
        sim, row = evaluate_policy(policy, sample, y_test.loc[sample.index], jobs=jobs)
        row["mean_screens"] = float(sim["screens_shown"].mean())
        adaptive.append(row)
        print(json.dumps({"fold": fold, "six_accuracy": six[-1]["accuracy"],
                          "six_recall": six[-1]["declined"]["recall"],
                          "adaptive_questions": row["mean_questions"],
                          "adaptive_recall": row["declined_recall"],
                          "agreement": row["agreement_with_six_answer_decision"]}), flush=True)
    return {
        "six_answers": {
            "accuracy": _summary(r["accuracy"] for r in six),
            "balanced_accuracy": _summary(r["balanced_accuracy"] for r in six),
            "declined_recall": _summary(r["declined"]["recall"] for r in six),
            "declined_precision": _summary(r["declined"]["precision"] for r in six),
            "average_precision": _summary(r["average_precision"] for r in six),
        },
        "adaptive": {
            "mean_questions": _summary(r["mean_questions"] for r in adaptive),
            "mean_screens": _summary(r["mean_screens"] for r in adaptive),
            "agreement": _summary(r["agreement_with_six_answer_decision"] for r in adaptive),
            "accuracy": _summary(r["accuracy"] for r in adaptive),
            "balanced_accuracy": _summary(r["balanced_accuracy"] for r in adaptive),
            "declined_recall": _summary(r["declined_recall"] for r in adaptive),
            "declined_precision": _summary(r["declined_precision"] for r in adaptive),
            "six_answer_recall_same_rows": _summary(
                r["six_answer_declined_recall"] for r in adaptive),
            "six_answer_balanced_accuracy_same_rows": _summary(
                (r["six_answer_balanced_accuracy"]) for r in adaptive),
            "applications_per_fold": policy_rows,
        },
        "folds": {"six_answers": six, "adaptive": adaptive},
    }


def main_all_data(args, factory, version, config):
    """Nested estimate, then the final model fitted on every labelled record."""

    raw, X, y = all_labelled_rows()
    groups = profile_ids(raw).reset_index(drop=True)
    print(f"All labelled rows: {len(X):,} ({int(y.sum()):,} declined)", flush=True)
    nested = nested_estimate(X, y, groups, copies=args.copies, factory=factory, config=config,
                             policy_rows=args.policy_rows, jobs=args.jobs)

    print("Choosing the final cutoff from out-of-fold scores", flush=True)
    oof = held_out_full_scores(X, y, groups, copies=args.copies, folds=5,
                               classifier_factory=factory)
    threshold = recall_cutoff(y.to_numpy(), oof)
    print("Fitting the final model on all rows", flush=True)
    started = perf_counter()
    model = fit_adaptive(X, y, copies=args.copies, classifier_factory=factory)
    seconds = perf_counter() - started
    pool = reference_pool(X, y)

    metadata = {
        "model_version": version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Predict historical loan decisions from a partial or complete application",
        "model_type": ("CatBoostClassifier" if args.classifier == "catboost"
                       else "Target-encoded HistGradientBoostingClassifier")
        + " trained with answer masking",
        "classifier": args.classifier,
        "feature_columns": ADAPTIVE_FIELDS,
        "question_fields": {q: list(f) for q, f in QUESTION_FIELDS.items()},
        "supports_partial_applications": True,
        "label_mapping": {"APPROVED": 0, "DECLINED": 1},
        "positive_class": "DECLINED",
        "threshold": threshold,
        "decision_rule": "DECLINED if probability_declined >= threshold; otherwise APPROVED",
        "threshold_selection": {
            "data": "Out-of-fold scores from 5 profile-grouped folds over all labelled rows, "
                    "all answers",
            "target_recall": TARGET_RECALL,
        },
        "out_of_fold_metrics_at_threshold": {
            **ranking_metrics(y, oof), **both_class_metrics(y, oof, threshold)},
        "nested_estimate": nested,
        "training_rows": len(X),
        "masked_copies_per_row": args.copies,
        "adaptive_policy": config.to_dict(),
        "timing": {"training_seconds": seconds},
        "versions": {"python": platform.python_version(), **_package_versions()},
        "limitations": [
            "Labels represent historical decisions, not repayment.",
            ("Stopping early trades a small, measured disagreement with the six-answer "
            "decision for fewer questions."),
            ("Trained on every labelled record; the nested estimate is the expected "
            "unseen performance."),
            "Location (pincode) can act as a proxy for community traits.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    artifact_path = args.output / "decision_model.joblib"
    joblib.dump({"pipeline": model, "metadata": metadata, "reference_pool": pool}, artifact_path)
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    report = REPORT.with_name(f"{version.replace('-', '_')}_report.md")
    report.write_text(all_data_report(metadata), encoding="utf-8")
    print(f"Saved {artifact_path} and {report}")


def _pct(summary):
    return f"{summary['mean']:.1%} ({summary['min']:.1%}–{summary['max']:.1%})"


def all_data_report(metadata):
    nested = metadata["nested_estimate"]
    six, ada = nested["six_answers"], nested["adaptive"]
    config = metadata["adaptive_policy"]
    return "\n".join([
        f"# {metadata['model_version']}: adaptive questioning report",
        "",
        (f"Generated {metadata['created_at_utc']}. Trained on all {metadata['training_rows']:,} "
        f"labelled records; cutoff {metadata['threshold']:.5f} from out-of-fold scores "
        f"(highest cutoff reaching {TARGET_RECALL:.0%} DECLINED recall)."),
        "",
        "## Expected unseen performance (nested 5-fold, profile-grouped)",
        "",
        ("Same procedure as `catboost-minimal-v3`. In each outer fold the held-out "
        f"applicants are scored with all six answers, and {ada['applications_per_fold']:,} of "
        "them are run through the simulated chatbot. Mean (range over the five folds)."),
        "",
        "| | Adaptive chatbot | All six answers |",
        "|---|---|---|",
        (f"| Scored questions asked | {ada['mean_questions']['mean']:.2f} "
        f"({ada['mean_questions']['min']:.2f}–{ada['mean_questions']['max']:.2f}) | 6 |"),
        f"| Screens shown | {ada['mean_screens']['mean']:.2f} | 6 |",
        f"| Same decision as with all six answers | {_pct(ada['agreement'])} | 100% |",
        f"| Accuracy | {_pct(ada['accuracy'])} | {_pct(six['accuracy'])} |",
        f"| Balanced accuracy | {_pct(ada['balanced_accuracy'])} | {_pct(six['balanced_accuracy'])} |",
        f"| DECLINED recall | {_pct(ada['declined_recall'])} | {_pct(six['declined_recall'])} |",
        f"| DECLINED precision | {_pct(ada['declined_precision'])} | {_pct(six['declined_precision'])} |",
        f"| Average precision | — | {six['average_precision']['mean']:.4f} |",
        (f"| DECLINED recall on the chatbot's applicants | {_pct(ada['declined_recall'])} | "
         f"{_pct(ada['six_answer_recall_same_rows'])} |"),
        "",
        (f"Policy: stop when flip risk ≤ {config['max_flip_risk']:.0%}, at least "
        f"{config['min_questions']} questions, always ask {', '.join(config['always_ask'])}; "
        f"vehicle question cost {config['costs'].get('vehicle', 1)} in close calls "
        f"(weight {config['cost_weight']}); the vehicle is one screen, models grouped by type."),
        "",
    ])


# --------------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copies", type=int, default=3, help="masked replicas per row")
    parser.add_argument("--policy-rows", type=int, default=2000,
                        help="validation applications to simulate (0 = all)")
    parser.add_argument("--min-agreement", type=float, default=0.99)
    parser.add_argument("--min-questions", type=int, default=2)
    parser.add_argument("--always-ask", default="age",
                        help="comma-separated questions asked before any decision")
    parser.add_argument("--output", type=Path, default=None,
                        help="default: models/catboost_adaptive_v3 or models/hgb_adaptive_v3")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="parallel simulation processes")
    parser.add_argument("--classifier", choices=["catboost", "hgb"], default="catboost")
    parser.add_argument("--risk-grid", default=",".join(str(r) for r in RISK_GRID))
    parser.add_argument("--all-data", action="store_true",
                        help="nested estimate + final model on all labelled rows (as v3)")
    parser.add_argument("--max-flip-risk", type=float, default=0.05,
                        help="stopping tolerance for --all-data")
    # Deprioritising the vehicle question in close calls asks fewer questions overall
    # (nested estimate: 3.73 with this setting, 3.86 without).
    parser.add_argument("--cost-weight", type=float, default=0.03,
                        help="weight of question costs in close calls")
    parser.add_argument("--vehicle-cost", type=float, default=2.0,
                        help="relative cost of the vehicle question (others 1)")
    args = parser.parse_args(argv)

    from abc_credit.modeling.feature_analysis import load_splits

    factory = classifier_factory_for(args.classifier)
    version = MODEL_VERSION if args.classifier == "catboost" else "hgb-adaptive-v3"
    if args.output is None:
        args.output = Path("models") / version.replace("-", "_")
    if args.all_data:
        if (args.output / "decision_model.joblib").exists() and not args.overwrite:
            raise FileExistsError(f"{args.output} exists; pass --overwrite or a new --output")
        config = PolicyConfig(
            max_flip_risk=args.max_flip_risk, min_questions=args.min_questions,
            always_ask=tuple(q for q in args.always_ask.split(",") if q),
            costs={"vehicle": args.vehicle_cost}, cost_weight=args.cost_weight)
        main_all_data(args, factory, version, config)
        return

    artifact_path = args.output / "decision_model.joblib"
    if artifact_path.exists() and not args.overwrite:
        raise FileExistsError(f"{artifact_path} exists; pass --overwrite or a new --output")

    splits = load_splits()
    X_train, X_validation = training_frame(splits.X_train), training_frame(splits.X_validation)
    y_train = splits.y_train.eq("DECLINED").astype(int)
    y_validation = splits.y_validation.eq("DECLINED").astype(int)
    # Same applicant-profile groups as v2, so near-duplicate applicants never straddle folds.
    groups = profile_ids(splits.X_train)

    held_out = held_out_full_scores(X_train, y_train, groups, copies=args.copies,
                                    classifier_factory=factory)
    threshold = recall_cutoff(y_train.to_numpy(), held_out)
    print(f"Locked cutoff {threshold:.6f} ({TARGET_RECALL:.0%} held-out DECLINED recall)")

    print("Training the final model...", flush=True)
    started = perf_counter()
    model = fit_adaptive(X_train, y_train, copies=args.copies, classifier_factory=factory)
    training_seconds = perf_counter() - started
    scorer = make_scorer(model)

    full = scorer(X_validation)
    validation_full = {
        "ranking": ranking_metrics(y_validation, full),
        "at_cutoff": both_class_metrics(y_validation, full, threshold),
    }
    print("Validation, six answers:", json.dumps(validation_full["ranking"]))

    v2_validation = None
    v2_metadata = V2_ARTIFACT.with_name("metadata.json")
    if v2_metadata.is_file():
        # Same validation split as v2, so its packaged metrics compare directly.
        stored = json.loads(v2_metadata.read_text(encoding="utf-8"))["validation_metrics"]
        v2_validation = {"average_precision": stored["declined_pr_auc_average_precision"]}
    if args.classifier == "catboost" and V2_ARTIFACT.is_file():
        from abc_credit.modeling.inference import load_model, predict_applications
        from abc_credit.modeling.minimal_model import MINIMAL_FIELDS

        v2 = load_model(V2_ARTIFACT)
        v2_scores = predict_applications(v2, splits.X_validation[MINIMAL_FIELDS])
        v2_validation = ranking_metrics(y_validation, v2_scores["probability_declined"].to_numpy())
        print("Validation, minimal-v2:", json.dumps(v2_validation))

    by_answers = masked_quality(scorer, X_validation, y_validation)

    pool = reference_pool(X_train, y_train)
    policy_rows = X_validation if args.policy_rows <= 0 else X_validation.sample(
        n=min(args.policy_rows, len(X_validation)), random_state=11)
    policy_y = y_validation.loc[policy_rows.index]
    always_ask = tuple(q for q in args.always_ask.split(",") if q)
    sweep = []
    for risk in (float(r) for r in args.risk_grid.split(",")):
        config = PolicyConfig(max_flip_risk=risk, min_questions=args.min_questions,
                              always_ask=always_ask)
        _, row = evaluate_policy(AdaptivePolicy(scorer, threshold, pool, config),
                                 policy_rows, policy_y, jobs=args.jobs)
        print(json.dumps({k: row[k] for k in ("max_flip_risk", "mean_questions",
                                               "agreement_with_six_answer_decision",
                                               "declined_recall")}), flush=True)
        sweep.append(row)
    chosen = choose_risk(sweep, args.min_agreement)
    config = PolicyConfig(max_flip_risk=chosen["max_flip_risk"],
                          min_questions=args.min_questions, always_ask=always_ask)

    metadata = {
        "model_version": version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Predict historical loan decisions from a partial or complete application",
        "model_type": (
            "CatBoostClassifier" if args.classifier == "catboost"
            else "Target-encoded HistGradientBoostingClassifier"
        ) + " trained with answer masking",
        "classifier": args.classifier,
        "feature_columns": ADAPTIVE_FIELDS,
        "question_fields": {q: list(f) for q, f in QUESTION_FIELDS.items()},
        "supports_partial_applications": True,
        "label_mapping": {"APPROVED": 0, "DECLINED": 1},
        "positive_class": "DECLINED",
        "threshold": threshold,
        "decision_rule": "DECLINED if probability_declined >= threshold; otherwise APPROVED",
        "threshold_selection": {
            "data": "Held-out training predictions (three profile-grouped folds), all answers",
            "target_recall": TARGET_RECALL,
        },
        "masked_copies_per_row": args.copies,
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
        "validation_full_information": validation_full,
        "v2_validation": v2_validation,
        "validation_by_answers_given": {str(k): v for k, v in by_answers.items()},
        "policy_sweep": sweep,
        "policy_selection": {"min_agreement": args.min_agreement,
                             "simulated_applications": len(policy_rows)},
        "adaptive_policy": config.to_dict(),
        "timing": {"training_seconds": training_seconds},
        "versions": {"python": platform.python_version(), **_package_versions()},
        "limitations": [
            "Labels represent historical decisions, not repayment.",
            ("Stopping early trades a small, measured disagreement with the six-answer "
            "decision for fewer questions."),
            "Validation was reused during development; hidden-test performance is unknown.",
            "Location (pincode) can act as a proxy for community traits.",
        ],
    }
    bundle = {"pipeline": model, "metadata": metadata, "reference_pool": pool}

    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path)
    restored = joblib.load(artifact_path)
    np.testing.assert_allclose(make_scorer(restored["pipeline"])(X_validation.head(50)),
                               full[:50], rtol=1e-10)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n",
                                               encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = REPORT.with_name(f"{version.replace('-', '_')}_report.md")
    report.write_text(markdown_report(metadata), encoding="utf-8")
    print(f"Saved {artifact_path} and {report}")
    print(f"Chosen policy: {json.dumps(config.to_dict())}; "
          f"mean questions {chosen['mean_questions']:.2f}, agreement "
          f"{chosen['agreement_with_six_answer_decision']:.2%}")


if __name__ == "__main__":
    main()
