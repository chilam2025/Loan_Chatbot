"""Adaptive model (catboost-adaptive-v3): one CatBoost model that scores partial applications.

The chatbot asks questions in a dynamic order and stops as soon as the answers
still missing are unlikely to change the decision. That needs a model that can
score an application with some questions unanswered. We train one by
*answer masking*: every training application appears once complete and
several more times with a random set of questions hidden, so the model learns
what an unanswered question looks like instead of guessing it.

Model inputs are grouped by the question that supplies them:

==================  ==========================================================
question            model fields
==================  ==========================================================
age                 Age
pincode             Pincode, Final_Tier (and pincode prefixes built inside)
vehicle             Model_Description, Make_Code, Model_Variant, Product_Code
vehicle_price       Vehicle_Price
loan_amount         Loan_Amount
past_loans_active   PAST_LOANS_ACTIVE
==================  ==========================================================

``LTV`` is never asked: it is derived inside the pipeline whenever both the
loan amount and the vehicle price are known. ``Vehicle_Price`` is recovered for
training rows as ``Loan_Amount / (LTV / 100)``, the inverse of how the backend
derives LTV from the two answers.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

MODEL_VERSION = "catboost-adaptive-v3"
MISSING = "__MISSING__"

QUESTION_FIELDS: dict[str, tuple[str, ...]] = {
    "age": ("Age",),
    "pincode": ("Pincode", "Final_Tier"),
    "vehicle": ("Model_Description", "Make_Code", "Model_Variant", "Product_Code"),
    "vehicle_price": ("Vehicle_Price",),
    "loan_amount": ("Loan_Amount",),
    "past_loans_active": ("PAST_LOANS_ACTIVE",),
}
QUESTIONS = tuple(QUESTION_FIELDS)

NUMERIC_FIELDS = ["Age", "Loan_Amount", "Vehicle_Price"]
CATEGORICAL_FIELDS = [
    "Pincode",
    "Final_Tier",
    "PAST_LOANS_ACTIVE",
    "Make_Code",
    "Model_Variant",
    "Product_Code",
    "Model_Description",
]
ADAPTIVE_FIELDS = NUMERIC_FIELDS + CATEGORICAL_FIELDS
PINCODE_PREFIXES = (2, 3, 4, 5)
PREFIX_COLUMNS = [f"pin{n}" for n in PINCODE_PREFIXES]
DERIVED_NUMERIC = ["LTV", "answered_count"]
MODEL_CATEGORICAL = CATEGORICAL_FIELDS + PREFIX_COLUMNS


def recover_vehicle_price(raw: pd.DataFrame) -> pd.Series:
    """Vehicle price from the dataset's loan amount and LTV (price = loan / LTV%)."""

    loan = pd.to_numeric(raw["Loan_Amount"], errors="coerce").astype(float)
    ltv = pd.to_numeric(raw["LTV"], errors="coerce").astype(float)
    # Zero, missing or >100 LTV cannot recover a price; leave it unknown.
    valid_ltv = ltv.where(ltv.between(0, 100, inclusive="right"))
    return (loan / (valid_ltv / 100)).round(0)


def training_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn rows of the training CSV into the adaptive model's input fields."""

    frame = pd.DataFrame(index=raw.index)
    for column in ADAPTIVE_FIELDS:
        if column != "Vehicle_Price":
            frame[column] = raw[column]
    frame["Vehicle_Price"] = recover_vehicle_price(raw)
    return frame[ADAPTIVE_FIELDS]


def answered_questions(frame: pd.DataFrame) -> pd.DataFrame:
    """Boolean frame (rows x questions): is the question's primary field present?"""

    primary = {question: fields[0] for question, fields in QUESTION_FIELDS.items()}
    result = pd.DataFrame(index=frame.index)
    for question, column in primary.items():
        values = frame[column] if column in frame else pd.Series(np.nan, index=frame.index)
        result[question] = values.notna() & values.astype("string").str.strip().ne("")
    return result


class PrepareAdaptive(BaseEstimator, TransformerMixin):
    """Clean the adaptive fields, derive LTV and pincode prefixes, keep gaps as gaps.

    Any field may be absent or None. Categorical gaps become ``__MISSING__``
    (CatBoost treats it as its own category) and numeric gaps stay NaN.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for column in ADAPTIVE_FIELDS:
            if column not in X:
                X[column] = None
        # A pincode saved as a number (502110.0, from Excel or a float column)
        # must match the text the model was trained on (502110).
        X["Pincode"] = X["Pincode"].astype("string").str.strip().str.replace(
            r"\.0+$", "", regex=True)
        result = pd.DataFrame(index=X.index)

        for column in NUMERIC_FIELDS:
            result[column] = pd.to_numeric(X[column], errors="coerce").astype("float64")

        for column in CATEGORICAL_FIELDS:
            result[column] = (
                X[column].astype("string").str.strip().replace("", pd.NA)
                .fillna(MISSING).astype(object)
            )

        pincode = X["Pincode"].astype("string").str.strip()
        valid = pincode.str.fullmatch(r"[0-9]{6}", na=False)
        for length, column in zip(PINCODE_PREFIXES, PREFIX_COLUMNS, strict=True):
            result[column] = pincode.where(valid).str[:length].fillna(MISSING).astype(object)

        loan, price = result["Loan_Amount"], result["Vehicle_Price"]
        result["LTV"] = (loan / price.where(price > 0) * 100).where(lambda v: v <= 100)
        result["answered_count"] = answered_questions(X).sum(axis=1).astype("float64")
        return result


def mask_questions(
    frame: pd.DataFrame,
    y: pd.Series,
    *,
    copies: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.Series]:
    """Append ``copies`` masked replicas of every row, hiding random question subsets.

    For each replica the number of hidden questions is uniform on 1..5, so the
    model sees every stage of a conversation about equally often. The original,
    complete rows are kept first and unchanged.
    """

    parts, targets = [frame], [y]
    n_questions = len(QUESTIONS)
    for _ in range(copies):
        masked = frame.copy()
        hide_count = rng.integers(1, n_questions, size=len(frame))
        # Random permutation per row; hide the first ``hide_count`` questions.
        order = np.argsort(rng.random((len(frame), n_questions)), axis=1)
        for position, question in enumerate(QUESTIONS):
            rank = np.argmax(order == position, axis=1)
            hidden = rank < hide_count
            for column in QUESTION_FIELDS[question]:
                masked.loc[hidden, column] = None if column in CATEGORICAL_FIELDS else np.nan
        parts.append(masked)
        targets.append(y)
    return pd.concat(parts, ignore_index=True), pd.concat(targets, ignore_index=True)


def default_classifier(seed: int = 42):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=900,
        depth=5,
        learning_rate=0.05,
        l2_leaf_reg=10,
        loss_function="Logloss",
        cat_features=MODEL_CATEGORICAL,
        random_seed=seed,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def build_adaptive_pipeline(seed: int = 42, classifier=None) -> Pipeline:
    """Preparation plus a classifier; tests may pass any sklearn-style classifier."""

    return Pipeline([
        ("prepare", PrepareAdaptive()),
        ("classifier", classifier if classifier is not None else default_classifier(seed)),
    ])


def make_scorer(pipeline) -> Callable[[pd.DataFrame], np.ndarray]:
    """Return ``frame -> probability_declined`` for a fitted pipeline."""

    from threadpoolctl import threadpool_limits

    positive = list(pipeline.classes_).index(1)

    def score(frame: pd.DataFrame) -> np.ndarray:
        # A policy step scores ~2,000 rows; one thread is faster than many for
        # batches this small and avoids contention between concurrent requests.
        with threadpool_limits(limits=1):
            return pipeline.predict_proba(frame)[:, positive]

    return score
