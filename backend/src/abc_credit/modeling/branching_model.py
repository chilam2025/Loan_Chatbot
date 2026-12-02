"""CatBoost pipeline for a branching questionnaire.

The chatbot asks a follow-up question that depends on the active-loan answer.
A follow-up the applicant was not asked must look the same to the model in
training, in the chatbot and in batch scoring, so the branching rule lives in
the pipeline: ``apply_branching`` replaces every value the applicant would not
have been asked with a fixed "not asked" marker before anything else runs.
Batch files that carry every column (such as the hidden test set) are
therefore scored exactly as the chatbot would score them.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from abc_credit.modeling.compare_catboost import CATEGORICAL_FIELDS
from abc_credit.modeling.compare_pincode_signal import represent_pincode
from abc_credit.modeling.minimal_model import (
    HIERARCHY_COLUMNS,
    MINIMAL_FIELDS,
    PrepareWithPincodeHierarchy,
    add_pincode_hierarchy,
)

ACTIVE = "PAST_LOANS_ACTIVE"
NOT_ASKED = "__NOT_ASKED__"
CONSTANT = "__CONSTANT__"
OPTIONAL_CATEGORICAL = ["Qualifications", "Employment_Type", "Resident_Type"]
OPTIONAL_NUMERIC = ["Net_salary"]

# Which optional fields each design asks, and of whom.
BRANCH_DESIGNS = {
    "six_questions": {},
    "employment_all": {"always": ["Employment_Type"]},
    "employment_if_no_loan": {"if_no_active": ["Employment_Type"]},
    "employment_no__income_yes": {"if_no_active": ["Employment_Type"], "if_active": ["Net_salary"]},
    "employment_no__residence_yes": {"if_no_active": ["Employment_Type"], "if_active": ["Resident_Type"]},
    "employment_no__qualification_yes": {
        "if_no_active": ["Employment_Type"],
        "if_active": ["Qualifications"],
    },
    "employment_and_income_all": {"always": ["Employment_Type", "Net_salary"]},
}


def asked_fields(design):
    spec = BRANCH_DESIGNS[design]
    return [*spec.get("always", []), *spec.get("if_no_active", []), *spec.get("if_active", [])]


def apply_branching(frame, design):
    """Mask optional fields the applicant was not asked under ``design``."""
    spec = BRANCH_DESIGNS[design]
    frame = frame.copy()
    active = frame[ACTIVE].astype("string").str.strip().eq("PAST_LOANS_ACTIVE").fillna(False)
    asked_when = {field: np.ones(len(frame), dtype=bool) for field in spec.get("always", [])}
    for field in spec.get("if_no_active", []):
        asked_when[field] = ~active.to_numpy()
    for field in spec.get("if_active", []):
        asked_when[field] = active.to_numpy()

    for column in OPTIONAL_CATEGORICAL:
        if column in asked_when and column in frame:
            frame[column] = frame[column].astype(object).where(asked_when[column], NOT_ASKED)
        else:
            frame[column] = CONSTANT
    for column in OPTIONAL_NUMERIC:
        if column in asked_when and column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = values.where(asked_when[column])
        else:
            frame[column] = np.nan
    return frame


def build_branching_pipeline(design, seed=42, thread_count=2):
    return Pipeline([
        ("branching", FunctionTransformer(apply_branching, kw_args={"design": design})),
        ("pincode_hierarchy", FunctionTransformer(add_pincode_hierarchy)),
        (
            "pincode_prefix",
            FunctionTransformer(represent_pincode, kw_args={"variant": "prefix_3"}),
        ),
        ("prepare", PrepareWithPincodeHierarchy()),
        (
            "classifier",
            CatBoostClassifier(
                iterations=600,
                depth=4,
                learning_rate=0.05,
                l2_leaf_reg=10,
                loss_function="Logloss",
                cat_features=[*CATEGORICAL_FIELDS, *HIERARCHY_COLUMNS],
                random_seed=seed,
                thread_count=thread_count,
                verbose=False,
                allow_writing_files=False,
            ),
        ),
    ])


def model_fields(design):
    """Columns a caller must supply: the ten six-question fields plus follow-ups."""
    return [*MINIMAL_FIELDS, *asked_fields(design)]
