"""Amount each approval covers, including when the loan amount was never asked."""

import pandas as pd
import pytest

from abc_credit.integrations.model import MockAdaptiveLoanModel, MockLoanModel
from abc_credit.schemas.questionnaire import QuestionId
from abc_credit.services.loan_limit import approved_loan_limit, typical_loan_cap
from abc_credit.services.reference_data import load_configured_reference_data


@pytest.fixture(scope="module")
def reference():
    loaded = load_configured_reference_data()
    assert loaded is not None
    return loaded


def test_requested_loan_is_the_approved_amount(reference) -> None:
    answers = {QuestionId.AGE: 40, QuestionId.LOAN_AMOUNT: 55_000}
    assert approved_loan_limit(MockLoanModel(), answers, reference) == (55_000, "requested")


def test_without_a_loan_amount_the_model_finds_the_largest_approved(reference) -> None:
    model = MockAdaptiveLoanModel()
    answers = {QuestionId.AGE: 40, QuestionId.VEHICLE_PRICE: 100_000,
               QuestionId.PAST_LOANS_ACTIVE: "NO_PAST_LOANS"}
    limit, basis = approved_loan_limit(model, answers, reference)
    assert basis == "maximum"
    assert 0 < limit <= 90_000 and limit % 1_000 == 0  # 90% lending rule
    # The limit is approved; the next step up (if within the price) is not.
    frame = pd.DataFrame([{"Age": 40.0, "Vehicle_Price": 100_000.0,
                           "PAST_LOANS_ACTIVE": "NO_PAST_LOANS", "Loan_Amount": float(a)}
                          for a in (limit, limit + 1_000)])
    scores = model.score_frame(frame)
    assert scores[0] < model.threshold
    if limit < 90_000:
        assert scores[1] >= model.threshold


def test_cheap_vehicle_is_approved_up_to_its_price(reference) -> None:
    answers = {QuestionId.AGE: 45, QuestionId.VEHICLE_PRICE: 45_000,
               QuestionId.PAST_LOANS_ACTIVE: "NO_PAST_LOANS"}
    model = MockAdaptiveLoanModel()
    limit, basis = approved_loan_limit(model, answers, reference)
    assert basis == "maximum" and limit <= 40_000  # 90% of 45,000 is 40,500


def test_without_a_price_the_limit_stays_within_past_loan_sizes(reference) -> None:
    model = MockAdaptiveLoanModel()
    cap = typical_loan_cap(model.adaptive_policy.pool)
    result = approved_loan_limit(model, {QuestionId.AGE: 45}, reference)
    assert result is not None
    assert result[0] <= cap < 1_000_000


def test_fixed_flow_models_without_a_loan_amount_give_no_limit(reference) -> None:
    assert approved_loan_limit(MockLoanModel(), {QuestionId.AGE: 40}, reference) is None


def test_requested_loan_above_the_lending_rule_is_capped(reference) -> None:
    answers = {QuestionId.AGE: 40, QuestionId.VEHICLE_PRICE: 100_000,
               QuestionId.LOAN_AMOUNT: 95_000}
    assert approved_loan_limit(MockLoanModel(), answers, reference) == (90_000, "maximum")
    answers[QuestionId.LOAN_AMOUNT] = 90_000
    assert approved_loan_limit(MockLoanModel(), answers, reference) == (90_000, "requested")


def test_lending_rule_is_configurable(reference, monkeypatch) -> None:
    monkeypatch.setenv("ABC_MAX_LOAN_TO_PRICE", "0.8")
    answers = {QuestionId.AGE: 40, QuestionId.VEHICLE_PRICE: 100_000,
               QuestionId.LOAN_AMOUNT: 95_000}
    assert approved_loan_limit(MockLoanModel(), answers, reference) == (80_000, "maximum")
    monkeypatch.setenv("ABC_MAX_LOAN_TO_PRICE", "1.5")
    with pytest.raises(ValueError):
        approved_loan_limit(MockLoanModel(), answers, reference)
