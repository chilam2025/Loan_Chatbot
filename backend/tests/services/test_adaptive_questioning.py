"""Question planner: fixed fallback, dynamic order and partial model payloads."""

from uuid import UUID

import pytest

from abc_credit.integrations.model import MockAdaptiveLoanModel, MockLoanModel
from abc_credit.schemas.questionnaire import QuestionId
from abc_credit.services.adaptive_questioning import QuestionPlanner, partial_model_payload
from abc_credit.services.questionnaire import QUESTION_BY_ID, localize_question, next_question
from abc_credit.services.reference_data import load_configured_reference_data

VEHICLE = "APACHE 200 4V 1CH - R MODE BSVI"
APPLICATION = UUID("12345678-1234-5678-1234-567812345678")
FULL = {
    QuestionId.AGE: 30,
    QuestionId.PINCODE: "560002",
    QuestionId.VEHICLE_TYPE: "MC",
    QuestionId.VEHICLE: VEHICLE,
    QuestionId.VEHICLE_PRICE: 100_000,
    QuestionId.LOAN_AMOUNT: 76_000,
    QuestionId.PAST_LOANS_ACTIVE: "PAST_LOANS_ACTIVE",
    QuestionId.NET_SALARY: 25_000,
    QuestionId.EMPLOYMENT_TYPE: "SAL",
}


@pytest.fixture(scope="module")
def reference():
    loaded = load_configured_reference_data()
    assert loaded is not None
    return loaded


def test_partial_payload_fills_only_answered_fields(reference) -> None:
    payload = partial_model_payload(
        {QuestionId.PINCODE: "560002", QuestionId.VEHICLE: VEHICLE,
         QuestionId.LOAN_AMOUNT: 80_000, QuestionId.VEHICLE_PRICE: 100_000},
        reference,
    )
    assert payload["Pincode"] == "560002"
    assert payload["Final_Tier"] == "02 Megapolis (B)"
    assert payload["Make_Code"] == "APACHE"
    assert payload["LTV"] == 80.0
    assert payload["Age"] is None and payload["PAST_LOANS_ACTIVE"] is None


def test_planner_without_partial_model_follows_branching_rules(reference) -> None:
    planner = QuestionPlanner.from_model(MockLoanModel(), reference)
    assert not planner.adaptive
    answers: dict = {}
    profile = {**FULL, QuestionId.PAST_LOANS_ACTIVE: "NO_PAST_LOANS"}
    while (step := planner.plan(answers)).question_id is not None:
        assert step.question_id == next_question(answers).question_id
        answers[step.question_id] = profile.get(step.question_id, "SAL")
    assert QuestionId.EMPLOYMENT_TYPE in answers and QuestionId.NET_SALARY not in answers
    assert len(answers) == 8


def test_planner_can_be_switched_off(reference, monkeypatch) -> None:
    monkeypatch.setenv("ABC_ADAPTIVE_QUESTIONS", "off")
    assert not QuestionPlanner.from_model(MockAdaptiveLoanModel(), reference).adaptive


def test_clear_cut_applicant_finishes_early(reference) -> None:
    planner = QuestionPlanner.from_model(MockAdaptiveLoanModel(), reference)
    assert planner.adaptive
    # Very low LTV, no active loan: the remaining answers cannot realistically flip it.
    answers = {QuestionId.AGE: 45, QuestionId.VEHICLE_PRICE: 200_000,
               QuestionId.LOAN_AMOUNT: 60_000, QuestionId.PAST_LOANS_ACTIVE: "NO_PAST_LOANS"}
    step = planner.plan(answers, APPLICATION)
    assert step.complete and step.finished_early
    assert planner.is_complete(answers, APPLICATION)


def answer_all(planner, profile, application=APPLICATION) -> dict:
    answers: dict = {}
    while (step := planner.plan(answers, application)).question_id is not None:
        assert step.question_id not in answers
        answers[step.question_id] = profile[step.question_id]
    return answers


def test_dynamic_planner_asks_each_question_at_most_once(reference) -> None:
    planner = QuestionPlanner.from_model(MockAdaptiveLoanModel(), reference)
    answers = answer_all(planner, FULL)
    assert QuestionId.AGE in answers  # eligibility question is always asked
    assert 2 <= len(answers) <= 6
    # Follow-ups are unscored and off by default.
    assert not {QuestionId.EMPLOYMENT_TYPE, QuestionId.NET_SALARY} & answers.keys()


def test_vehicle_is_one_screen_without_the_type_question(reference) -> None:
    planner = QuestionPlanner.from_model(MockAdaptiveLoanModel(), reference)
    for seed in range(20):
        answers = answer_all(planner, FULL, application=UUID(int=seed))
        assert QuestionId.VEHICLE_TYPE not in answers
        assert len(answers) <= 6


def test_vehicle_list_is_grouped_by_type_when_no_type_was_asked(reference) -> None:
    vehicle = QUESTION_BY_ID[QuestionId.VEHICLE]
    grouped = localize_question(vehicle, "en-IN", reference, {}).choices
    assert len(grouped) == len(reference.vehicles)
    assert all(choice.group for choice in grouped)
    groups = [choice.group for choice in grouped]
    assert groups == sorted(groups, key=groups.index)  # each group is contiguous
    assert grouped[0].group == "Motorcycle"
    hindi = localize_question(vehicle, "hi-IN", reference, {}).choices
    assert hindi[0].group == "मोटरसाइकिल"
    # The fixed branching flow still filters by the type asked, with no groups.
    filtered = localize_question(vehicle, "en-IN", reference, {QuestionId.VEHICLE_TYPE: "SC"})
    assert filtered.choices and all(choice.group is None for choice in filtered.choices)


def test_follow_up_is_asked_at_the_end_when_enabled(reference) -> None:
    policy = MockAdaptiveLoanModel().adaptive_policy
    planner = QuestionPlanner(policy, reference, ask_follow_ups=True)
    answers = answer_all(planner, FULL)
    assert QuestionId.PAST_LOANS_ACTIVE in answers
    assert QuestionId.NET_SALARY in answers  # active loan -> monthly income
    assert QuestionId.EMPLOYMENT_TYPE not in answers
    assert planner.max_questions(answers) == 7


def test_required_for_submission_matches_the_plan(reference) -> None:
    planner = QuestionPlanner.from_model(MockAdaptiveLoanModel(), reference)
    answers = answer_all(planner, FULL)
    assert planner.required_for(answers, APPLICATION) == frozenset()
    assert planner.required_for({}, APPLICATION)  # nothing answered: something is required
