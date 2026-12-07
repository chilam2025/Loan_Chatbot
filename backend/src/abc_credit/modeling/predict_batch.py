"""Score a file of applications with a packaged model.

The input (CSV, TSV or Excel) needs the dataset's original columns; names are
matched ignoring case, spaces and underscores, and extra columns are ignored.
If it also has a labeled ``Decision`` column, metrics are printed.

Without ``--model`` the same artifact as the chatbot backend is used (see
``abc_credit.integrations.model.default_model_path``), so batch results and the
chatbot's decisions come from one model.

    python -m abc_credit.modeling.predict_batch --input applications.csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

from abc_credit.integrations.model import REPOSITORY_ROOT, default_model_path
from abc_credit.modeling.adaptive_model import recover_vehicle_price
from abc_credit.modeling.inference import load_model, predict_applications

DEFAULT_OUTPUT = REPOSITORY_ROOT / "reports" / "generated" / "predictions.csv"
LABELS = {"APPROVED": "APPROVED", "APPROVE": "APPROVED",
          "DECLINED": "DECLINED", "DECLINE": "DECLINED"}


def _key(name):
    return re.sub(r"[\s_\-]+", "", str(name)).lower()


def read_table(path):
    """Read CSV, TSV or Excel as text, with surrounding spaces removed."""
    suffix = Path(path).suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        try:
            frame = pd.read_excel(path, dtype=str)
        except ImportError as error:
            raise SystemExit(
                "Reading Excel needs openpyxl: run `pip install openpyxl`, "
                "or save the sheet as CSV."
            ) from error
    else:
        frame = pd.read_csv(path, dtype=str, sep=None, engine="python")
    frame.columns = [str(column).strip() for column in frame.columns]
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return frame


def align_columns(frame, wanted):
    """Rename columns that differ from ``wanted`` only in case or separators."""
    by_key = {_key(column): column for column in frame.columns}
    renames = {
        by_key[_key(name)]: name
        for name in wanted
        if name not in frame.columns and _key(name) in by_key
    }
    return frame.rename(columns=renames)


def run_batch(bundle, frame):
    """Return one prediction row per input row, in the same order."""
    features = bundle["metadata"]["feature_columns"]
    frame = align_columns(frame, [*features, "LTV", "ID", "Decision"])
    # The dataset records LTV, not the vehicle price the adaptive model asks
    # for; recover it exactly as in training.
    if ("Vehicle_Price" in features and "Vehicle_Price" not in frame.columns
            and {"Loan_Amount", "LTV"} <= set(frame.columns)):
        frame = frame.assign(Vehicle_Price=recover_vehicle_price(frame))
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    result = predict_applications(bundle, frame[features])

    output = pd.DataFrame(index=frame.index)
    if "ID" in frame.columns:
        output["ID"] = frame["ID"]
    output["Decision"] = result["decision"].to_numpy()
    output["probability_declined"] = result[
        "probability_declined"
    ].to_numpy()
    output["threshold"] = bundle["metadata"]["threshold"]
    output["model_version"] = bundle["metadata"]["model_version"]
    return output


def score_labeled(truth, output):
    """Metrics for both classes when the input carries true decisions."""
    truth = truth.astype(str).str.strip().str.upper().map(LABELS)
    known = truth.notna()
    y = truth[known].eq("DECLINED").astype(int).to_numpy()
    predicted = output.loc[known, "Decision"].eq("DECLINED").to_numpy()
    probability = output.loc[known, "probability_declined"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y, predicted.astype(int), labels=[0, 1]
    ).ravel()

    def ratio(a, b):
        return a / b if b else 0.0

    approved_precision, approved_recall = ratio(tn, tn + fn), ratio(tn, tn + fp)
    declined_precision, declined_recall = ratio(tp, tp + fp), ratio(tp, tp + fn)

    def f1(p, r):
        return ratio(2 * p * r, p + r)

    return {
        "rows_scored": int(known.sum()),
        "accuracy": ratio(tn + tp, len(y)),
        "balanced_accuracy": (approved_recall + declined_recall) / 2,
        "approved_precision": approved_precision,
        "approved_recall": approved_recall,
        "approved_f1": f1(approved_precision, approved_recall),
        "declined_precision": declined_precision,
        "declined_recall": declined_recall,
        "declined_f1": f1(declined_precision, declined_recall),
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "confusion_matrix_approved_declined": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--model", default=None, type=Path,
                        help="default: the model the chatbot backend uses")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    args = parser.parse_args(argv)

    frame = read_table(args.input)
    frame = align_columns(frame, ["ID", "Decision"])

    bundle = load_model(args.model or default_model_path())
    output = run_batch(bundle, frame)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    declined = int(output["Decision"].eq("DECLINED").sum())
    print(
        f"Scored {len(output)} applications with "
        f"{bundle['metadata']['model_version']} "
        f"(cutoff {bundle['metadata']['threshold']:.4f}): "
        f"{declined} DECLINED ({declined / len(output):.1%}), "
        f"{len(output) - declined} APPROVED."
    )
    print("Saved predictions to", args.output)

    if "Decision" in frame.columns:
        metrics = score_labeled(frame["Decision"], output)
        unlabeled = len(frame) - metrics["rows_scored"]
        if unlabeled:
            print(f"Note: {unlabeled} rows without an APPROVED/DECLINED label "
                  "are left out of the metrics.")
        print("Labeled-data metrics:")
        for name, value in metrics.items():
            shown = f"{value:.4f}" if isinstance(value, float) else value
            print(f"  {name}: {shown}")

    return output


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()