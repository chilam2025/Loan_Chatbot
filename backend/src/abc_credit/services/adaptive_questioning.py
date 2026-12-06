"""Decide which question the chatbot asks next, and when it has asked enough.

With a model that scores partial applications (``catboost-adaptive-v3``, or
the ``mock-adaptive`` demo model) the order is dynamic: after every answer the
adaptive policy estimates how likely the unanswered questions are to change
the decision, stops when that is unlikely, and otherwise picks the question
most likely to settle it. With any other model the planner follows the branching
questionnaire's own rules, so ``catboost-minimal-v3`` works unchanged.
"""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from abc_credit.modeling.adaptive_policy import AdaptivePolicy, PolicyStep
from abc_credit.schemas.questionnaire import AnswerValue, QuestionId
from abc_credit.services.questionnaire import (
    NO_PAST_LOANS_VALUE,
    PAST_LOANS_ACTIVE_VALUE,
    calculate_ltv,
    next_question,
    relevant_answers,
    required_for,
    total_questions,
)
from abc_credit.services.reference_data import ReferenceData

ADAPTIVE_ENV = "ABC_ADAPTIVE_QUESTIONS"  # "on" (default) or "off"
# Ask the unscored sanction follow-up (occupation or monthly income) in adaptive mode.
FOLLOW_UPS_ENV = "ABC_SANCTION_FOLLOW_UPS"  # "off" (default) or "on"
SCORED_QUESTIONS = frozenset({
    QuestionId.AGE,
    QuestionId.PINCODE,
    QuestionId.VEHICLE,
    QuestionId.VEHICLE_PRICE,
    QuestionId.LOAN_AMOUNT,
    QuestionId.PAST_LOANS_ACTIVE,
})
logger = logging.getLogger(__name__)


def adaptive_enabled() -> bool:
    return os.getenv(ADAPTIVE_ENV, "on").strip().lower() not in {"0", "off", "false", "no"}


def follow_ups_enabled() -> bool:
    return os.getenv(FOLLOW_UPS_ENV, "off").strip().lower() in {"1", "on", "true", "yes"}


def partial_model_payload(
    answers: Mapping[QuestionId, AnswerValue],
    reference: ReferenceData,
) -> dict[str, object]:
    """Model fields for the questions answered so far; unanswered fields are None."""

    tables = reference.tables
    payload: dict[str, object] = {
        "Age": None,
        "Loan_Amount": None,
        "Vehicle_Price": None,
        "LTV": None,
        "Pincode": None,
        "Final_Tier": None,
        "PAST_LOANS_ACTIVE": None,
        "Make_Code": None,
        "Model_Variant": None,
        "Product_Code": None,
        "Model_Description": None,
    }
    if (age := answers.get(QuestionId.AGE)) is not None:
        payload["Age"] = float(age)
    if (pincode := answers.get(QuestionId.PINCODE)) is not None:
        payload["Pincode"] = str(pincode)
        payload["Final_Tier"] = tables["pincode_tier"].get(str(pincode))
    if (vehicle := answers.get(QuestionId.VEHICLE)) is not None:
        details = tables["vehicle_catalogue"][str(vehicle)]
        payload.update({
            "Model_Description": str(vehicle),
            "Make_Code": details["Make_Code"],
            "Model_Variant": details["Model_Variant"],
            "Product_Code": details["Product_Code"],
        })
    if (price := answers.get(QuestionId.VEHICLE_PRICE)) is not None:
        payload["Vehicle_Price"] = float(price)
    if (loan := answers.get(QuestionId.LOAN_AMOUNT)) is not None:
        payload["Loan_Amount"] = float(loan)
    if isinstance(loan, int) and isinstance(price, int) and price > 0:
        payload["LTV"] = calculate_ltv(loan, price)
    past = answers.get(QuestionId.PAST_LOANS_ACTIVE)
    if past in {PAST_LOANS_ACTIVE_VALUE, NO_PAST_LOANS_VALUE}:
        payload["PAST_LOANS_ACTIVE"] = past
    return payload


@dataclass(frozen=True)
class PlannedStep:
    """What the chatbot should do next."""

    question_id: QuestionId | None
    adaptive: bool
    finished_early: bool = False
    policy: PolicyStep | None = None

    @property
    def complete(self) -> bool:
        return self.question_id is None


class QuestionPlanner:
    """Chooses the next question; adaptive when a partial-answer policy is available.

    Without one, the branching questionnaire's own rules apply unchanged
    (``questionnaire.next_question``). With one, the policy picks the next
    *scored* question (age, pincode, vehicle, vehicle price, loan amount,
    active loans) and when to stop. The branching rules still shape how a
    choice is asked: picking the vehicle first asks its type, so the model list
    is filtered. The sanction-stage follow-ups (occupation or monthly income)
    are not scored; they are asked at the end only when
    ``ABC_SANCTION_FOLLOW_UPS=on``.
    """

    def __init__(
        self,
        policy: AdaptivePolicy | None = None,
        reference: ReferenceData | None = None,
        *,
        ask_follow_ups: bool | None = None,
    ) -> None:
        self._policy = policy if reference is not None else None
        self._reference = reference
        self._ask_follow_ups = follow_ups_enabled() if ask_follow_ups is None else ask_follow_ups

    @classmethod
    def from_model(cls, model: object, reference: ReferenceData | None) -> "QuestionPlanner":
        policy = getattr(model, "adaptive_policy", None)
        if policy is None or reference is None or not adaptive_enabled():
            return cls()
        logger.info("adaptive_questions_enabled config=%s", policy.config.to_dict())
        return cls(policy, reference)

    @property
    def adaptive(self) -> bool:
        return self._policy is not None

    def max_questions(self, answers: Mapping[QuestionId, AnswerValue]) -> int:
        """Most questions this applicant can still be asked in total (shown as progress)."""

        if self._policy is None:
            return total_questions(dict(answers))
        # Six scored questions plus the vehicle type, plus one follow-up if enabled.
        return len(SCORED_QUESTIONS) + 1 + (1 if self._ask_follow_ups else 0)

    def plan(
        self,
        answers: Mapping[QuestionId, AnswerValue],
        application_id: UUID | None = None,
    ) -> PlannedStep:
        answers = relevant_answers(dict(answers))
        if self._policy is None or self._reference is None:
            return self._fixed(answers)
        # A vehicle type was just answered: the policy already chose the vehicle.
        if QuestionId.VEHICLE_TYPE in answers and QuestionId.VEHICLE not in answers:
            return PlannedStep(QuestionId.VEHICLE, adaptive=True)
        try:
            scored = {q: v for q, v in answers.items() if q in SCORED_QUESTIONS}
            known = partial_model_payload(scored, self._reference)
            seed = ((application_id.int if application_id else 0) + len(scored)) % (2**32)
            step = self._policy.step(known, [q.value for q in scored], seed=seed)
        except Exception as error:  # noqa: BLE001 - never block the applicant on the planner
            logger.warning("adaptive_planner_failed error_type=%s", type(error).__name__)
            return self._fixed(answers)
        if not step.complete:
            question = QuestionId(step.next_question)
            if question is QuestionId.VEHICLE and QuestionId.VEHICLE_TYPE not in answers:
                question = QuestionId.VEHICLE_TYPE
            return PlannedStep(question, adaptive=True, policy=step)
        follow_up = self._follow_up(answers)
        if follow_up is not None:
            return PlannedStep(follow_up, adaptive=True, policy=step)
        return PlannedStep(
            None,
            adaptive=True,
            finished_early=len(scored) < len(SCORED_QUESTIONS),
            policy=step,
        )

    def _follow_up(self, answers: dict[QuestionId, AnswerValue]) -> QuestionId | None:
        """Sanction-stage follow-up, after the decision questions (only when enabled)."""

        if not self._ask_follow_ups:
            return None
        if QuestionId.PAST_LOANS_ACTIVE not in answers:
            return QuestionId.PAST_LOANS_ACTIVE  # it chooses which follow-up applies
        definition = next_question(answers)
        return definition.question_id if definition is not None else None

    @staticmethod
    def _fixed(answers: dict[QuestionId, AnswerValue]) -> PlannedStep:
        definition = next_question(answers)
        return PlannedStep(definition.question_id if definition else None, adaptive=False)

    def is_complete(self, answers: Mapping[QuestionId, AnswerValue], application_id=None) -> bool:
        return self.plan(answers, application_id).complete

    def required_for(
        self, answers: dict[QuestionId, AnswerValue], application_id: UUID | None = None
    ) -> frozenset[QuestionId]:
        """Questions that must be answered before submission.

        Adaptive: nothing more once the planner has finished (same seed as when
        the answers were saved), otherwise the question it would ask next.
        """

        if self._policy is None:
            return required_for(answers)
        step = self.plan(answers, application_id)
        return frozenset() if step.complete else frozenset({step.question_id})
