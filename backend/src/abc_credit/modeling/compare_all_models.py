"""Compare every candidate model on the same folds and draw presentation charts.

All models see the same ten contract fields (the six questionnaire answers and
the fields the backend derives from them) and are scored with the deployed
model's evaluation: five profile-grouped folds over all 108,403 labelled
records, so the same applicant profile never appears on both sides of a split.

Models compared:

- Approve everyone (the majority-class baseline)
- Logistic regression
- Random forest
- Extra trees
- HistGradientBoosting with target-encoded pincode and vehicle fields
- CatBoost, the ``catboost-minimal-v3`` configuration
- Autoencoder, anomaly score: rebuilds approved applications; a bad rebuild
  means "unlike past approvals" (``autoencoder.AutoencoderAnomaly``)
- Autoencoder features + boosting: compressed autoencoder features added to a
  gradient-boosting classifier (``autoencoder.AutoencoderFeatures``)
- The deployed model, ``hgb-adaptive-v3``: target-encoded HistGradientBoosting
  trained with three masked copies of every application, so it can decide
  from a partial application and the chatbot can stop early. Its recipe is
  ``package_catboost_adaptive_v3 --classifier hgb``.

Every model is ranked by average precision on its held-out scores, which needs
no cutoff. To compare decisions fairly, each model then gets its own cutoff
for 40% DECLINED recall, chosen from its out-of-fold scores (the rule used for
the deployed model). At equal recall the better model wrongly declines fewer
good applicants, so it has higher precision and accuracy.

    uv run --project backend python -m abc_credit.modeling.compare_all_models

Writes to ``reports/generated/model_comparison/``:

- ``summary.csv`` and ``summary.md``: one row per model
- ``fold_scores.csv``: average precision and ROC AUC per fold
- ``operating_points.csv``: each model's cutoff, precision and accuracy at
  30%, 40%, 50% and 60% DECLINED recall
- ``out_of_fold_scores.npz``: every model's held-out scores, for further charts
- ``fairness_by_gender.csv``: share flagged and DECLINED recall for women and
  men, at each model's cutoff (gender is never a model input)
- ``pr_curves.png``: precision-recall curves (the main chart)
- ``roc_curves.png``: ROC curves
- ``average_precision.png``: average precision with the range over folds
- ``metrics_at_equal_recall.png``: accuracy, precision and F1 at 40% recall
- ``confusion_matrix.png``: the deployed model's confusion matrix at its cutoff
- ``cutoff_tradeoff.png``: how precision, recall and accuracy move with the
  deployed model's cutoff

``--reuse`` keeps the held-out scores already saved in the output folder and
trains only models that are missing, so a new candidate can be added cheaply.
``--sample N`` runs on a random subset for a quick look (the figures are then
not the reported ones).
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

from abc_credit.modeling.autoencoder import AutoencoderAnomaly, AutoencoderFeatures
from abc_credit.modeling.branching_model import (
    build_branching_pipeline,
    model_fields,
)
from abc_credit.modeling.hgb_classifier import TargetEncodedHGB
from abc_credit.modeling.minimal_model import MINIMAL_FIELDS
from abc_credit.modeling.package_catboost_minimal_v2 import profile_ids

OUTPUT = Path("reports/generated/model_comparison")
TARGET_RECALL = 0.40
FOLDS = 5
SEED = 42
DESIGN = "six_questions"  # the catboost-minimal-v3 design
MISSING = "__MISSING__"
BASELINE = "Approve everyone"
DEPLOYED = "Adaptive HGB (deployed)"
CATBOOST = "CatBoost (minimal v3)"
MASKED_COPIES = 3  # as in the packaged hgb-adaptive-v3

NUMERIC = ["Age", "Loan_Amount", "LTV", "Vehicle_Price"]
LOW_CARDINALITY = ["Final_Tier", "PAST_LOANS_ACTIVE", "Make_Code", "Model_Variant", "Product_Code"]
HIGH_CARDINALITY = ["Pincode", "pin5", "pin4", "pin3", "pin2", "Model_Description"]

# Fixed categorical order (validated palette, light mode); the baseline is gray.
COLOURS = {
    "Adaptive HGB (deployed)": "#257de0",
    "CatBoost (minimal v3)": "#008a17",
    "HistGradientBoosting": "#f47230",
    "Random forest": "#00b894",
    "Extra trees": "#f2a600",
    "Logistic regression": "#6a4ce2",
    "Autoencoder features + boosting": "#ec4647",
    "Autoencoder (anomaly score)": "#ee7fac",
    "Approve everyone": "#8c8c8c",
}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"


# --------------------------------------------------------------------------- features
def engineered(frame):
    """Shared features for the non-CatBoost models, from the ten contract fields."""

    out = pd.DataFrame(index=frame.index)
    for column in ("Age", "Loan_Amount", "LTV"):
        out[column] = pd.to_numeric(frame[column], errors="coerce")
    ltv = out["LTV"].where(out["LTV"] > 0)
    out["Vehicle_Price"] = out["Loan_Amount"] / (ltv / 100)

    pincode = frame["Pincode"].astype("string").str.strip()
    valid = pincode.str.fullmatch(r"[1-9][0-9]{5}", na=False)
    out["Pincode"] = pincode.where(valid).fillna(MISSING)
    for length in (2, 3, 4, 5):
        out[f"pin{length}"] = pincode.where(valid).str[:length].fillna(MISSING)
    for column in (*LOW_CARDINALITY, "Model_Description"):
        out[column] = frame[column].astype("string").str.strip().fillna(MISSING)
    return out.astype({c: object for c in [*LOW_CARDINALITY, *HIGH_CARDINALITY]})


def encoded_pipeline(classifier, scale):
    """One-hot for few-valued fields, cross-fitted target encoding for the rest."""

    numeric = [SimpleImputer(strategy="median", add_indicator=True)]
    if scale:
        numeric.append(StandardScaler())
    encode = ColumnTransformer([
        ("numeric", make_pipeline(*numeric), NUMERIC),
        ("few_values", OneHotEncoder(handle_unknown="ignore", min_frequency=20), LOW_CARDINALITY),
        ("many_values", TargetEncoder(target_type="binary",
                                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED)),
         HIGH_CARDINALITY),
    ])
    return Pipeline([
        ("features", FunctionTransformer(engineered)),
        ("encode", encode),
        ("classifier", classifier),
    ])


class AdaptiveDeployed(BaseEstimator, ClassifierMixin):
    """The deployed hgb-adaptive-v3 recipe, fitted on raw contract fields."""

    def fit(self, X, y):
        from abc_credit.modeling.adaptive_model import training_frame
        from abc_credit.modeling.package_catboost_adaptive_v3 import (
            classifier_factory_for,
            fit_adaptive,
        )

        self.model_ = fit_adaptive(training_frame(X), pd.Series(np.asarray(y)),
                                   copies=MASKED_COPIES,
                                   classifier_factory=classifier_factory_for("hgb"))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        from abc_credit.modeling.adaptive_model import training_frame

        return self.model_.predict_proba(training_frame(X))


def candidates(threads):
    """Name -> (builder, input columns). Builders return a fresh unfitted model."""

    contract = list(MINIMAL_FIELDS)
    return {
        BASELINE: (
            lambda: DummyClassifier(strategy="prior"), contract),
        "Logistic regression": (
            lambda: encoded_pipeline(
                LogisticRegression(max_iter=2000, C=1.0, random_state=SEED), scale=True),
            contract),
        "Random forest": (
            lambda: encoded_pipeline(
                RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                       n_jobs=threads, random_state=SEED), scale=False),
            contract),
        "Extra trees": (
            lambda: encoded_pipeline(
                ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                     n_jobs=threads, random_state=SEED), scale=False),
            contract),
        "HistGradientBoosting": (
            lambda: Pipeline([
                ("features", FunctionTransformer(engineered)),
                ("classifier", TargetEncodedHGB(hierarchical=True, counts=True,
                                                random_state=SEED)),
            ]),
            contract),
        CATBOOST: (
            lambda: build_branching_pipeline(DESIGN, thread_count=threads),
            model_fields(DESIGN)),
        "Autoencoder (anomaly score)": (lambda: AutoencoderAnomaly(random_state=SEED), contract),
        "Autoencoder features + boosting": (
            lambda: AutoencoderFeatures(random_state=SEED), contract),
        DEPLOYED: (AdaptiveDeployed, contract),
    }


# --------------------------------------------------------------------------- evaluation
def cutoff_for_recall(y, scores, target=TARGET_RECALL):
    """Highest cutoff whose DECLINED recall reaches ``target``."""

    y = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    caught = np.cumsum(y[order]) / max(y.sum(), 1)
    return float(scores[order][int(np.argmax(caught >= target))])


def decision_metrics(y, scores, cutoff):
    y = np.asarray(y).astype(bool)
    flagged = scores >= cutoff
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn, tn = int((~flagged & y).sum()), int((~flagged & ~y).sum())

    def ratio(a, b):
        return a / b if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "cutoff": cutoff,
        "accuracy": ratio(tp + tn, len(y)),
        "declined_precision": precision,
        "declined_recall": recall,
        "declined_f1": ratio(2 * precision * recall, precision + recall),
        "approved_precision": ratio(tn, tn + fn),
        "approved_recall": ratio(tn, tn + fp),
        "share_flagged": ratio(tp + fp, len(y)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def summarise(y, scores_by_model, fold_of_row, seconds_by_model):
    """Summary table (best first) and per-fold threshold-free scores."""

    y = np.asarray(y)
    rows, folds = [], []
    for name, scores in scores_by_model.items():
        per_fold = []
        for fold in np.unique(fold_of_row):
            held = fold_of_row == fold
            ap = average_precision_score(y[held], scores[held])
            auc = roc_auc_score(y[held], scores[held])
            per_fold.append(ap)
            folds.append({"model": name, "fold": int(fold), "average_precision": ap,
                          "roc_auc": auc})
        # The baseline approves everyone: it has no cutoff and catches no declines.
        constant = name == BASELINE or np.ptp(scores) == 0
        cutoff = np.inf if constant else cutoff_for_recall(y, scores)
        metrics = decision_metrics(y, scores, cutoff)
        rows.append({
            "model": name,
            "average_precision": average_precision_score(y, scores),
            "average_precision_fold_min": min(per_fold),
            "average_precision_fold_max": max(per_fold),
            "roc_auc": 0.5 if constant else roc_auc_score(y, scores),
            **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
            "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
            "training_seconds_per_fold": seconds_by_model.get(name, 0.0),
        })
    summary = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    return summary.reset_index(drop=True), pd.DataFrame(folds)


def operating_points(y, scores_by_model, targets=(0.30, 0.40, 0.50, 0.60)):
    """Cutoff, share flagged, precision and accuracy at several recall levels."""

    rows = []
    for name, scores in scores_by_model.items():
        if name == BASELINE:
            continue
        for target in targets:
            metrics = decision_metrics(y, scores, cutoff_for_recall(y, scores, target))
            rows.append({"model": name, "target_recall": target,
                         **{k: v for k, v in metrics.items() if k != "confusion_matrix"}})
    return pd.DataFrame(rows)


def fairness_by_group(y, scores_by_model, summary, group):
    """Share flagged and DECLINED recall per group, at each model's own cutoff."""

    y = np.asarray(y)
    group = pd.Series(np.asarray(group, dtype=object)).fillna("Unknown").to_numpy()
    cutoffs = summary.set_index("model")["cutoff"]
    rows = []
    for name, scores in scores_by_model.items():
        flagged = scores >= cutoffs[name]
        for value in sorted(set(group)):
            members = group == value
            declines = members & (y == 1)
            rows.append({
                "model": name,
                "group": value,
                "applications": int(members.sum()),
                "historical_decline_rate": float(y[members].mean()),
                "share_flagged": float(flagged[members].mean()),
                "declined_recall": float(flagged[declines].mean()) if declines.any() else 0.0,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- charts
def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SECONDARY)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_SECONDARY)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_curves(y, scores_by_model, summary, output):
    order = list(summary["model"])
    prevalence = float(np.mean(y))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in order:
        if name == BASELINE:
            continue
        precision, recall, _ = precision_recall_curve(y, scores_by_model[name])
        ap = summary.set_index("model").loc[name, "average_precision"]
        ax.plot(recall, precision, color=COLOURS[name], linewidth=2,
                label=f"{name} (AP {ap:.3f})")
    ax.axhline(prevalence, color=COLOURS[BASELINE], linestyle="--", linewidth=1.5,
               label=f"No skill: decline rate {prevalence:.1%}")
    ax.axvline(TARGET_RECALL, color=INK_SECONDARY, linestyle=":", linewidth=1)
    ax.annotate("40% recall (deployed)", (TARGET_RECALL, ax.get_ylim()[1] * 0.97),
                xytext=(6, 0), textcoords="offset points", color=INK_SECONDARY, fontsize=9,
                va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    _style(ax, "Precision-recall: how well each model finds declines",
           "DECLINED recall (share of declines caught)",
           "DECLINED precision (flags that were real declines)")
    ax.legend(frameon=False, fontsize=9)
    _save(fig, output / "pr_curves.png")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name in order:
        if name == BASELINE:
            continue
        fpr, tpr, _ = roc_curve(y, scores_by_model[name])
        auc = summary.set_index("model").loc[name, "roc_auc"]
        ax.plot(fpr, tpr, color=COLOURS[name], linewidth=2, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=COLOURS[BASELINE], linestyle="--", linewidth=1.5,
            label="No skill (AUC 0.500)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "ROC curves", "False positive rate (good applicants flagged)",
           "True positive rate (declines caught)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _save(fig, output / "roc_curves.png")


def plot_average_precision(summary, output, prevalence):
    data = summary[summary["model"] != BASELINE].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = data["average_precision"].to_numpy()
    error = np.vstack([values - data["average_precision_fold_min"],
                       data["average_precision_fold_max"] - values])
    bars = ax.barh(data["model"], values, color=[COLOURS[m] for m in data["model"]],
                   height=0.6, edgecolor="white", linewidth=2)
    ax.errorbar(values, np.arange(len(data)), xerr=error, fmt="none", ecolor=INK,
                elinewidth=1, capsize=4)
    for bar, value, top in zip(bars, values, data["average_precision_fold_max"], strict=True):
        ax.text(top + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", color=INK, fontsize=10)
    ax.axvline(prevalence, color=COLOURS[BASELINE], linestyle="--", linewidth=1.5)
    ax.text(prevalence, -0.45, f" no skill {prevalence:.3f}", color=INK_SECONDARY,
            fontsize=9, va="bottom")
    ax.set_xlim(0, max(data["average_precision_fold_max"]) * 1.15)
    _style(ax, "Average precision (higher is better)",
           "Average precision; whiskers show the range over the 5 folds")
    ax.grid(axis="y", visible=False)
    _save(fig, output / "average_precision.png")


def plot_equal_recall(summary, output):
    # Models best first; the approve-everyone baseline last, in gray.
    data = pd.concat([summary[summary["model"] != BASELINE],
                      summary[summary["model"] == BASELINE]])
    measures = [("accuracy", "Accuracy", True), ("declined_precision", "DECLINED precision", True),
                ("declined_f1", "DECLINED F1", False),
                ("approved_recall", "Good applicants approved", True)]
    fig, axes = plt.subplots(1, len(measures), figsize=(14, 4.8), sharey=True)
    for ax, (column, label, percent) in zip(axes, measures, strict=True):
        values = data[column].to_numpy()
        top = 1.0 if column in ("accuracy", "approved_recall") else values.max() * 1.35
        bars = ax.barh(data["model"], values, color=[COLOURS[m] for m in data["model"]],
                       height=0.6, edgecolor="white", linewidth=2)
        for bar, value in zip(bars, values, strict=True):
            text = f"{value:.1%}" if percent else f"{value:.3f}"
            ax.text(value + top * 0.015, bar.get_y() + bar.get_height() / 2, text,
                    va="center", color=INK, fontsize=9)
        ax.set_xlim(0, top * 1.18)
        if percent:
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        _style(ax, label)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle(f"Each model at its own cutoff for {TARGET_RECALL:.0%} DECLINED recall "
                 "(approve everyone catches no declines)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    _save(fig, output / "metrics_at_equal_recall.png")


def featured(summary):
    """The deployed model when it was compared, otherwise the best one."""
    rows = summary[summary["model"] == DEPLOYED]
    if rows.empty:
        rows = summary[summary["model"] != BASELINE]
    return rows.iloc[0]


def plot_confusion(summary, output):
    best = featured(summary)
    (tn, fp), (fn, tp) = json.loads(best["confusion_matrix"])
    cells = np.array([[tn, fp], [fn, tp]])
    shares = cells / cells.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(shares, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f8fd", "#84b9f3", "#1757ac"]), vmin=0, vmax=1)
    labels = [["Approved correctly", "Good applicant flagged"],
              ["Decline missed", "Decline caught"]]
    for i in range(2):
        for j in range(2):
            colour = "white" if shares[i, j] > 0.55 else INK
            ax.text(j, i, f"{cells[i, j]:,}\n{shares[i, j]:.1%} of row\n{labels[i][j]}",
                    ha="center", va="center", color=colour, fontsize=10)
    ax.set_xticks([0, 1], ["Predicted APPROVED", "Predicted DECLINED"])
    ax.set_yticks([0, 1], ["Actually APPROVED", "Actually DECLINED"])
    ax.tick_params(colors=INK_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{best['model']}: out-of-fold confusion matrix\n"
                 f"cutoff {best['cutoff']:.4f}, accuracy {best['accuracy']:.1%}",
                 loc="left", fontsize=12, color=INK)
    _save(fig, output / "confusion_matrix.png")


def plot_cutoff_tradeoff(y, scores_by_model, summary, output):
    best = featured(summary)
    scores = scores_by_model[best["model"]]
    cutoffs = np.quantile(scores, np.linspace(0.5, 0.995, 120))
    rows = [decision_metrics(y, scores, c) for c in cutoffs]
    series = {
        "DECLINED recall": ("declined_recall", "#257de0"),
        "DECLINED precision": ("declined_precision", "#f47230"),
        "Accuracy": ("accuracy", "#00b894"),
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, (column, colour) in series.items():
        values = [r[column] for r in rows]
        ax.plot(cutoffs, values, color=colour, linewidth=2, label=label)
        ax.text(cutoffs[-1], values[-1], f"  {label}", color=INK, fontsize=9, va="center")
    ax.axvline(best["cutoff"], color=INK_SECONDARY, linestyle=":", linewidth=1.2)
    ax.text(best["cutoff"], 0.5, f" cutoff {best['cutoff']:.3f}\n (40% recall)",
            color=INK_SECONDARY, fontsize=9, ha="left", va="center")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _style(ax, f"{best['model']}: the cutoff trades declines caught for accuracy",
           "Cutoff on probability of DECLINED")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncols=3,
              bbox_to_anchor=(0.5, -0.14))
    _save(fig, output / "cutoff_tradeoff.png")


def write_markdown(summary, output, rows, declines):
    lines = [
        "# Model comparison",
        "",
        (f"{rows:,} labelled applications ({declines:,} declined), "
        f"{FOLDS} profile-grouped folds; every score is on applicants the model did not see."),
        f"Cutoffs give each model {TARGET_RECALL:.0%} DECLINED recall on its out-of-fold scores.",
        "",
        ("| Model | Average precision (fold range) | ROC AUC | Accuracy | DECLINED precision "
        "| DECLINED F1 | Good applicants approved | Training s / fold |"),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {r.model} | {r.average_precision:.3f} ({r.average_precision_fold_min:.3f} to "
            f"{r.average_precision_fold_max:.3f}) | {r.roc_auc:.3f} | {r.accuracy:.1%} | "
            f"{r.declined_precision:.1%} | {r.declined_f1:.3f} | {r.approved_recall:.1%} | "
            f"{r.training_seconds_per_fold:.0f} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_charts(y, scores_by_model, summary, output):
    y = np.asarray(y)
    prevalence = float(y.mean())
    plot_curves(y, scores_by_model, summary, output)
    plot_average_precision(summary, output, prevalence)
    plot_equal_recall(summary, output)
    plot_confusion(summary, output)
    plot_cutoff_tradeoff(y, scores_by_model, summary, output)


# --------------------------------------------------------------------------- main
def labelled_rows(sample):
    from abc_credit.modeling.package_catboost_branching import all_labelled_rows

    X, y = all_labelled_rows()
    if sample:
        keep = y.sample(n=min(sample, len(y)), random_state=SEED).index
        X, y = X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)
    return X, y


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sample", type=int, default=0, help="rows to use (0 = all)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reuse", action="store_true",
                        help="reuse saved held-out scores; train only missing models")
    parser.add_argument("--models", default="",
                        help="comma-separated subset of model names (default: all)")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    X, y = labelled_rows(args.sample)
    print(f"{len(y):,} labelled applications, {int(y.sum()):,} declined", flush=True)
    groups = profile_ids(X)
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y, groups))
    fold_of_row = np.empty(len(y), dtype=int)
    for fold, (_, held) in enumerate(splits, 1):
        fold_of_row[held] = fold

    models = candidates(args.threads)
    if args.models:
        wanted = {name.strip() for name in args.models.split(",")}
        models = {name: spec for name, spec in models.items() if name in wanted}

    scores_by_model, seconds = {}, {}
    saved = args.output / "out_of_fold_scores.npz"
    if args.reuse and saved.exists():
        stored = np.load(saved)
        if np.array_equal(stored["fold"], fold_of_row) and np.array_equal(stored["y"], y):
            previous = pd.read_csv(args.output / "summary.csv").set_index("model")
            for name in models:
                if name in stored.files:
                    scores_by_model[name] = stored[name]
                    seconds[name] = float(previous["training_seconds_per_fold"].get(name, 0.0))
                    print(f"{name}: reusing saved scores", flush=True)
        else:
            print("Saved scores use different folds; retraining everything.", flush=True)
    for name, (build, columns) in models.items():
        if name in scores_by_model:
            continue
        scores = np.empty(len(y))
        started = perf_counter()
        for fold, (fit, held) in enumerate(splits, 1):
            model = build()
            model.fit(X.iloc[fit][columns], y.iloc[fit])
            scores[held] = model.predict_proba(X.iloc[held][columns])[:, 1]
            print(f"  {name}: fold {fold}/{FOLDS}", flush=True)
        seconds[name] = (perf_counter() - started) / FOLDS
        scores_by_model[name] = scores
        print(f"{name}: average precision {average_precision_score(y, scores):.4f} "
              f"({seconds[name]:.0f}s per fold)", flush=True)

    summary, folds = summarise(y, scores_by_model, fold_of_row, seconds)
    summary.to_csv(args.output / "summary.csv", index=False)
    folds.to_csv(args.output / "fold_scores.csv", index=False)
    write_markdown(summary, args.output, len(y), int(y.sum()))
    operating_points(y, scores_by_model).to_csv(args.output / "operating_points.csv", index=False)
    np.savez_compressed(args.output / "out_of_fold_scores.npz", y=np.asarray(y),
                        fold=fold_of_row, **{name: v for name, v in scores_by_model.items()})
    if "Gender" in X.columns:
        fairness = fairness_by_group(y, scores_by_model, summary, X["Gender"])
        fairness.to_csv(args.output / "fairness_by_gender.csv", index=False)
        print(fairness.round(4).to_string(index=False))
    make_charts(y, scores_by_model, summary, args.output)

    print()
    print((args.output / "summary.md").read_text(encoding="utf-8"))
    print(f"Charts and tables saved to {args.output}")


if __name__ == "__main__":
    main()
