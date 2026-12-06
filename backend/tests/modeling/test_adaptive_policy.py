"""Adaptive model preparation, answer masking and the dynamic question policy.

A small sklearn classifier stands in for CatBoost so these tests run without
the private training data or the CatBoost dependency.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from abc_credit.modeling.adaptive_model import (
    ADAPTIVE_FIELDS,
    MISSING,
    MODEL_CATEGORICAL,
    QUESTION_FIELDS,
    QUESTIONS,
    PrepareAdaptive,
    answered_questions,
    build_adaptive_pipeline,
    make_scorer,
    mask_questions,
    training_frame,
)
from abc_credit.modeling.adaptive_policy import AdaptivePolicy, PolicyConfig, simulate

VEHICLES = {
    "JUPITER": ("JUPITER", "110CC", "SC", 90_000),
    "RAIDER": ("RAIDER", "125 CC DISC", "MC", 110_000),
    "XL": ("MOPEDS", "XL 100CC", "MO", 60_000),
}


def synthetic(n: int, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Declines driven mostly by LTV and pincode area, a little by age and past loans."""

    rng = np.random.default_rng(seed)
    areas = rng.choice(["110", "400", "560", "751", "302"], n)
    pins = [f"{area}{rng.integers(100, 999)}" for area in areas]
    names = rng.choice(list(VEHICLES), n)
    price = np.array([VEHICLES[v][3] for v in names]) * rng.uniform(0.9, 1.1, n)
    ltv = rng.uniform(55, 98, n)
    age = rng.integers(18, 61, n)
    past = rng.choice(["PAST_LOANS_ACTIVE", "NO_PAST_LOANS"], n)
    logit = (-3.5 + 0.12 * (ltv - 75) + np.isin(areas, ["751", "302"]) * 1.8
             - 0.03 * (age - 35) + (past == "NO_PAST_LOANS") * 0.4)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    frame = pd.DataFrame({
        "Age": age.astype(float),
        "Loan_Amount": (price * ltv / 100).round(),
        "Vehicle_Price": price.round(),
        "Pincode": pins,
        "Final_Tier": "05 Urban",
        "PAST_LOANS_ACTIVE": past,
        "Make_Code": [VEHICLES[v][0] for v in names],
        "Model_Variant": [VEHICLES[v][1] for v in names],
        "Product_Code": [VEHICLES[v][2] for v in names],
        "Model_Description": names,
    })
    return frame[ADAPTIVE_FIELDS], y


def stand_in_classifier():
    encode = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
          MODEL_CATEGORICAL)],
        remainder="passthrough",
    )
    return Pipeline([("encode", encode),
                     ("model", HistGradientBoostingClassifier(max_iter=120, random_state=0))])


@pytest.fixture(scope="module")
def fitted():
    X, y = synthetic(4000)
    X_aug, y_aug = mask_questions(X, y, copies=3, rng=np.random.default_rng(1))
    pipeline = build_adaptive_pipeline(classifier=stand_in_classifier()).fit(X_aug, y_aug)
    scorer = make_scorer(pipeline)
    threshold = float(np.quantile(scorer(X), 0.85))
    return X, y, scorer, threshold


def make_policy(fitted, **config):
    X, _, scorer, threshold = fitted
    return AdaptivePolicy(scorer, threshold, X.sample(600, random_state=0),
                          PolicyConfig(**{"samples": 64, **config}))


def test_training_frame_recovers_vehicle_price_from_ltv() -> None:
    raw = pd.DataFrame({
        "Age": [30, 40], "Loan_Amount": [80_000, 50_000], "LTV": [80.0, 0.0],
        "Pincode": ["560002", "110001"], "Final_Tier": ["a", "b"],
        "PAST_LOANS_ACTIVE": ["NO_PAST_LOANS"] * 2, "Make_Code": ["m"] * 2,
        "Model_Variant": ["v"] * 2, "Product_Code": ["MC"] * 2, "Model_Description": ["d"] * 2,
    })
    frame = training_frame(raw)
    assert list(frame.columns) == ADAPTIVE_FIELDS
    assert frame.loc[0, "Vehicle_Price"] == 100_000
    assert np.isnan(frame.loc[1, "Vehicle_Price"])  # zero LTV cannot give a price


def test_prepare_handles_missing_questions_and_derives_ltv() -> None:
    frame = pd.DataFrame([
        {"Loan_Amount": 80_000, "Vehicle_Price": 100_000, "Pincode": "560002"},
        {"Age": 30},
    ])
    prepared = PrepareAdaptive().transform(frame)
    assert prepared.loc[0, "LTV"] == pytest.approx(80.0)
    assert prepared.loc[0, "pin3"] == "560"
    assert np.isnan(prepared.loc[1, "LTV"])
    assert prepared.loc[1, "Model_Description"] == MISSING
    assert prepared["answered_count"].tolist() == [3.0, 1.0]


def test_mask_questions_hides_whole_questions_and_keeps_originals() -> None:
    X, y = synthetic(300)
    augmented, targets = mask_questions(X, y, copies=2, rng=np.random.default_rng(0))
    assert len(augmented) == len(targets) == 900
    pd.testing.assert_frame_equal(augmented.iloc[:300], X.reset_index(drop=True),
                                  check_dtype=False)
    answered = answered_questions(augmented.iloc[300:])
    # Every masked replica hides between 1 and 5 questions.
    assert answered.sum(axis=1).between(1, 5).all()
    for question, fields in QUESTION_FIELDS.items():
        hidden = ~answered[question]
        assert augmented.iloc[300:].loc[hidden, list(fields)].isna().all().all()


def test_policy_never_repeats_and_respects_mandatory_questions(fitted) -> None:
    X, *_ = fitted
    policy = make_policy(fitted, max_flip_risk=0.5, min_questions=1, always_ask=("age",))
    known = X.iloc[0].to_dict()
    answered: list[str] = []
    while (step := policy.step(known, answered, seed=1)).next_question:
        assert step.next_question not in answered
        answered.append(step.next_question)
    assert "age" in step.answered
    assert step.reason in {"confident", "all_answered"}


def test_policy_is_deterministic_for_a_seed(fitted) -> None:
    X, *_ = fitted
    policy = make_policy(fitted)
    known = X.iloc[3].to_dict()
    first = policy.step(known, ["age"], seed=42)
    second = policy.step(known, ["age"], seed=42)
    assert first == second


def test_next_question_depends_on_previous_answers(fitted) -> None:
    X, *_ = fitted
    policy = make_policy(fitted, max_flip_risk=0.0, always_ask=())
    chosen = {
        policy.step(row.to_dict(), ["pincode"], seed=5).next_question
        for _, row in X.head(60).iterrows()
    }
    assert len(chosen) > 1


def test_all_answered_finishes_with_full_information_score(fitted) -> None:
    X, _, scorer, _ = fitted
    policy = make_policy(fitted)
    step = policy.step(X.iloc[0].to_dict(), QUESTIONS)
    assert step.complete and step.reason == "all_answered"
    assert step.probability_declined == pytest.approx(scorer(X.head(1))[0])


def test_simulation_asks_fewer_questions_and_mostly_agrees(fitted) -> None:
    X_val, _ = synthetic(120, seed=9)
    result = simulate(make_policy(fitted, max_flip_risk=0.05), X_val)
    assert result["questions_asked"].mean() < len(QUESTIONS)
    assert (result["questions_asked"] >= 2).all()
    agreement = (result["decision_adaptive"] == result["decision_full"]).mean()
    assert agreement >= 0.9


def test_policy_config_round_trip() -> None:
    config = PolicyConfig(max_flip_risk=0.03, always_ask=("age", "vehicle"))
    assert PolicyConfig.from_dict(config.to_dict()) == config


def test_target_encoded_hgb_scores_partial_applications_without_leaking() -> None:
    from abc_credit.modeling.hgb_classifier import TargetEncodedHGB
    from abc_credit.modeling.package_catboost_adaptive_v3 import fit_adaptive

    X, y = synthetic(2000, seed=3)
    model = fit_adaptive(X, y, copies=2, classifier_factory=lambda: TargetEncodedHGB(max_iter=80))
    scorer = make_scorer(model)
    partial = X.head(5).copy()
    partial[["Pincode", "Final_Tier", "Loan_Amount"]] = None
    scores = scorer(pd.concat([X.head(5), partial]))
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    # Held-out ranking beats chance on the synthetic signal.
    X_val, y_val = synthetic(800, seed=4)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y_val, scorer(X_val)) > 0.65


def test_policy_tolerates_blank_answered_values(fitted) -> None:
    X, *_ = fitted
    known = X.iloc[0].to_dict()
    known["Age"], known["Vehicle_Price"] = None, float("nan")
    step = make_policy(fitted).step(known, ["age", "vehicle_price"], seed=3)
    assert step.next_question not in {"age", "vehicle_price"}


def test_hierarchical_encoding_falls_back_to_the_pincode_area() -> None:
    from abc_credit.modeling.hgb_classifier import TargetEncodedHGB

    X, y = synthetic(3000, seed=6)
    prepared = PrepareAdaptive().transform(X)
    model = TargetEncodedHGB(hierarchical=True, counts=True, max_iter=60).fit(prepared, y)
    risky_area = model.tables_["pin3"]["751"]
    safe_area = model.tables_["pin3"]["560"]
    assert risky_area > safe_area
    # An unseen pincode inherits its area's rate rather than the national average.
    raw = X.head(2).copy()
    raw["Pincode"] = ["751000", "560000"]  # not in the synthetic data
    encoded = model._encode(PrepareAdaptive().transform(raw))
    assert encoded["Pincode"].iloc[0] > encoded["Pincode"].iloc[1]
    assert {"count_Pincode", "count_pin3"} <= set(encoded.columns)
