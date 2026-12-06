"""Schemas for the conversational application questionnaire."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field, StrictInt, StrictStr

from abc_credit.schemas.applications import ApplicationStatus


class QuestionId(StrEnum):
    """Applicant-provided fields for the branching questionnaire.

    Every applicant answers seven questions; the eighth depends on the
    active-loan answer. Gender, qualification and residence type are never
    collected.
    """

    AGE = "age"
    PINCODE = "pincode"
    VEHICLE_TYPE = "vehicle_type"
    VEHICLE = "vehicle"
    VEHICLE_PRICE = "vehicle_price"
    LOAN_AMOUNT = "loan_amount"
    PAST_LOANS_ACTIVE = "past_loans_active"
    # Follow-ups: asked only for one active-loan answer each.
    EMPLOYMENT_TYPE = "employment_type"
    NET_SALARY = "net_salary"


class AnswerType(StrEnum):
    """Input controls understood by the frontend."""

    INTEGER = "integer"
    TEXT = "text"
    CHOICE = "choice"


AnswerValue = StrictInt | StrictStr


class QuestionChoice(BaseModel):
    """A canonical answer value with a localized display label."""

    value: str
    label: str


class QuestionResponse(BaseModel):
    """One localized question and its validation metadata."""

    question_id: QuestionId
    prompt: str
    answer_type: AnswerType
    required: bool
    choices: list[QuestionChoice] = Field(default_factory=list)
    minimum: int | None = None
    maximum: int | None = None
    pattern: str | None = None


class AnswerInput(BaseModel):
    """One answer identified by its stable question identifier."""

    question_id: QuestionId
    value: AnswerValue


class SaveAnswersRequest(BaseModel):
    """A small atomic batch of applicant answers."""

    answers: Annotated[list[AnswerInput], Field(min_length=1, max_length=len(QuestionId))]


class QuestionnaireResponse(BaseModel):
    """Questionnaire progress without echoing sensitive applicant answers."""

    application_id: UUID
    status: ApplicationStatus
    answered_questions: int
    # Upper bound: an adaptive questionnaire may finish before asking all of them.
    total_questions: int
    next_action: str
    question: QuestionResponse | None
    # The next question depends on earlier answers (partial-answer model loaded).
    adaptive: bool = False
    # Enough information was collected before every question was asked.
    finished_early: bool = False
