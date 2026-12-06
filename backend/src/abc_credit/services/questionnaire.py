"""Branching, localized questionnaire.

Order: age, pincode, vehicle_type, vehicle, vehicle_price, loan_amount,
past_loans_active, then one follow-up chosen by the active-loan answer:

- no active loan  -> employment_type (what the applicant does for a living)
- an active loan  -> net_salary (monthly take-home income)

The follow-up answers are stored for ABC Credit's sanction stage. They are not
model inputs: cross-validation showed that neither improves the decision.

The vehicle list is also filtered by the vehicle type chosen just before it.
A question with ``asked_if`` is asked only when an earlier answer matches; an
answer to a question that no longer applies is ignored. Vehicle price is asked
before the loan amount so the loan can be checked against it; LTV is derived by
the backend and never asked.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from re import fullmatch

from abc_credit.schemas.applications import SupportedLocale
from abc_credit.schemas.questionnaire import (
    AnswerType,
    AnswerValue,
    QuestionChoice,
    QuestionId,
    QuestionResponse,
)
from abc_credit.services.reference_data import ReferenceData, ReferenceDataUnavailableError

# The project brief states that lending policy applies to ages 18 to 60.
MINIMUM_AGE = 18
MAXIMUM_AGE = 60

# Canonical values stored and sent to the model; the frontend shows the localized labels.
PAST_LOANS_ACTIVE_VALUE = "PAST_LOANS_ACTIVE"
NO_PAST_LOANS_VALUE = "NO_PAST_LOANS"

# Monthly income bounds for the follow-up asked of applicants with an active loan.
MINIMUM_MONTHLY_INCOME = 0
MAXIMUM_MONTHLY_INCOME = 10_00_000


class InvalidAnswerError(ValueError):
    """Raised when an answer does not satisfy its question definition."""


@dataclass(frozen=True)
class ChoiceDefinition:
    value: str
    labels: dict[SupportedLocale, str]


@dataclass(frozen=True)
class QuestionDefinition:
    question_id: QuestionId
    prompts: dict[SupportedLocale, str]
    answer_type: AnswerType
    choices: tuple[ChoiceDefinition, ...] = ()
    minimum: int | None = None
    maximum: int | None = None
    pattern: str | None = None
    # Choices loaded at runtime from the reference tables instead of being fixed here,
    # narrowed to the vehicle type answered earlier.
    choices_from_vehicle_catalogue: bool = False
    # Ask only when the answer to this earlier question is one of these values.
    asked_if: tuple[QuestionId, frozenset[str]] | None = None


def _choice(value: str, english: str, hindi: str) -> ChoiceDefinition:
    return ChoiceDefinition(value=value, labels={"en-IN": english, "hi-IN": hindi})


QUESTIONNAIRE = (
    QuestionDefinition(
        QuestionId.AGE,
        {"en-IN": "What is your age?", "hi-IN": "आपकी आयु क्या है?"},
        AnswerType.INTEGER,
        minimum=MINIMUM_AGE,
        maximum=MAXIMUM_AGE,
    ),
    QuestionDefinition(
        QuestionId.PINCODE,
        {
            "en-IN": "What is the six-digit PIN code of your residence?",
            "hi-IN": "आपके निवास का छह अंकों वाला पिन कोड क्या है?",
        },
        AnswerType.TEXT,
        pattern=r"^[1-9][0-9]{5}$",
    ),
    QuestionDefinition(
        QuestionId.VEHICLE_TYPE,
        {
            "en-IN": "What type of vehicle would you like to finance?",
            "hi-IN": "आप किस प्रकार के वाहन के लिए ऋण लेना चाहते हैं?",
        },
        AnswerType.CHOICE,
        choices=(
            _choice("MC", "Motorcycle", "मोटरसाइकिल"),
            _choice("SC", "Scooter", "स्कूटर"),
            _choice("MO", "Moped", "मोपेड"),
            _choice("EB", "Electric two-wheeler", "इलेक्ट्रिक दोपहिया"),
        ),
    ),
    QuestionDefinition(
        QuestionId.VEHICLE,
        {
            "en-IN": "Which model would you like to finance?",
            "hi-IN": "आप किस मॉडल के लिए ऋण लेना चाहते हैं?",
        },
        AnswerType.CHOICE,
        choices_from_vehicle_catalogue=True,
    ),
    QuestionDefinition(
        QuestionId.VEHICLE_PRICE,
        {
            "en-IN": "What is the on-road price of the vehicle in Indian rupees?",
            "hi-IN": "भारतीय रुपये में वाहन की ऑन-रोड कीमत कितनी है?",
        },
        AnswerType.INTEGER,
        minimum=10_000,
        maximum=1_000_000,
    ),
    QuestionDefinition(
        QuestionId.LOAN_AMOUNT,
        {
            "en-IN": "How much would you like to borrow in Indian rupees?",
            "hi-IN": "आप भारतीय रुपये में कितनी राशि उधार लेना चाहते हैं?",
        },
        AnswerType.INTEGER,
        minimum=1_000,
        maximum=1_000_000,
    ),
    QuestionDefinition(
        QuestionId.PAST_LOANS_ACTIVE,
        {
            "en-IN": "Do you currently have any active loans?",
            "hi-IN": "क्या आपके पास वर्तमान में कोई सक्रिय ऋण है?",
        },
        AnswerType.CHOICE,
        choices=(
            _choice(PAST_LOANS_ACTIVE_VALUE, "Yes", "हाँ"),
            _choice(NO_PAST_LOANS_VALUE, "No", "नहीं"),
        ),
    ),
    QuestionDefinition(
        QuestionId.EMPLOYMENT_TYPE,
        {
            "en-IN": "What do you do for a living?",
            "hi-IN": "आप जीविका के लिए क्या करते हैं?",
        },
        AnswerType.CHOICE,
        # Codes are the dataset's Employment_Type values.
        choices=(
            _choice("SAL", "Salaried job", "वेतनभोगी नौकरी"),
            _choice("SEP", "Self-employed or business", "स्व-रोज़गार या व्यवसाय"),
            _choice("AGR", "Farming or agriculture", "खेती या कृषि"),
            _choice("NREGI", "Irregular or daily-wage income", "अनियमित या दिहाड़ी आय"),
            _choice("NPP", "On probation or temporary job", "परिवीक्षा या अस्थायी नौकरी"),
            _choice("PEN", "Pensioner", "पेंशनभोगी"),
            _choice("STU", "Student", "छात्र"),
            _choice("NONEARNMEM", "Not earning (family-supported)", "कमाई नहीं (परिवार पर निर्भर)"),
        ),
        asked_if=(QuestionId.PAST_LOANS_ACTIVE, frozenset({NO_PAST_LOANS_VALUE})),
    ),
    QuestionDefinition(
        QuestionId.NET_SALARY,
        {
            "en-IN": "What is your monthly income in Indian rupees, after deductions?",
            "hi-IN": "कटौती के बाद भारतीय रुपये में आपकी मासिक आय कितनी है?",
        },
        AnswerType.INTEGER,
        minimum=MINIMUM_MONTHLY_INCOME,
        maximum=MAXIMUM_MONTHLY_INCOME,
        asked_if=(QuestionId.PAST_LOANS_ACTIVE, frozenset({PAST_LOANS_ACTIVE_VALUE})),
    ),
)

QUESTION_BY_ID = {question.question_id: question for question in QUESTIONNAIRE}
QUESTION_IDS = frozenset(QUESTION_BY_ID)


def applies(definition: QuestionDefinition, answers: dict[QuestionId, AnswerValue]) -> bool | None:
    """True if the question is asked, False if not, None while its trigger is unanswered."""

    if definition.asked_if is None:
        return True
    trigger, values = definition.asked_if
    if trigger not in answers:
        return None
    return answers[trigger] in values


def relevant_answers(answers: dict[QuestionId, AnswerValue]) -> dict[QuestionId, AnswerValue]:
    """Drop answers to questions that the other answers say were not asked."""

    return {
        question_id: value
        for question_id, value in answers.items()
        if applies(QUESTION_BY_ID[question_id], answers) is True
    }


def required_question_ids(answers: dict[QuestionId, AnswerValue]) -> frozenset[QuestionId]:
    """Questions that must be answered, given the answers so far."""

    return frozenset(
        question.question_id for question in QUESTIONNAIRE if applies(question, answers) is not False
    )


def required_for(answers: dict[QuestionId, AnswerValue]) -> frozenset[QuestionId]:
    """Required questions for a stored answer set, ignoring answers that no longer apply."""

    return required_question_ids(relevant_answers(answers))


def next_question(answers: dict[QuestionId, AnswerValue]) -> QuestionDefinition | None:
    """The first question that applies and is still unanswered."""

    return next(
        (
            question
            for question in QUESTIONNAIRE
            if applies(question, answers) is True and question.question_id not in answers
        ),
        None,
    )


def total_questions(answers: dict[QuestionId, AnswerValue]) -> int:
    """Questions this applicant will be asked: each pair of follow-ups counts once."""

    return sum(
        1
        for question in QUESTIONNAIRE
        if applies(question, answers) is True
        or (applies(question, answers) is None and _first_follow_up(question))
    )


def _first_follow_up(question: QuestionDefinition) -> bool:
    """While the trigger is unanswered, count only the first follow-up of each trigger."""

    trigger = question.asked_if[0] if question.asked_if else None
    return next(q for q in QUESTIONNAIRE if q.asked_if and q.asked_if[0] == trigger) is question


def _choices(
    definition: QuestionDefinition,
    locale: SupportedLocale,
    reference: ReferenceData | None,
    answers: dict[QuestionId, AnswerValue] | None = None,
) -> list[QuestionChoice]:
    if definition.choices_from_vehicle_catalogue:
        if reference is None:
            raise ReferenceDataUnavailableError("vehicle catalogue is not loaded")
        vehicle_type = (answers or {}).get(QuestionId.VEHICLE_TYPE)
        # Vehicle names are product names, so the label is the same in every locale.
        if vehicle_type is not None:
            return [
                QuestionChoice(value=v.value, label=v.label)
                for v in reference.vehicles
                if v.product_code == vehicle_type
            ]
        # No type asked (adaptive flow): one list, grouped under the type names.
        types = QUESTION_BY_ID[QuestionId.VEHICLE_TYPE].choices
        order = {choice.value: index for index, choice in enumerate(types)}
        names = {choice.value: choice.labels[locale] for choice in types}
        vehicles = sorted(reference.vehicles, key=lambda v: order.get(v.product_code, len(order)))
        return [
            QuestionChoice(value=v.value, label=v.label, group=names.get(v.product_code))
            for v in vehicles
        ]
    return [
        QuestionChoice(value=choice.value, label=choice.labels[locale])
        for choice in definition.choices
    ]


def localize_question(
    definition: QuestionDefinition,
    locale: SupportedLocale,
    reference: ReferenceData | None = None,
    answers: dict[QuestionId, AnswerValue] | None = None,
) -> QuestionResponse:
    """Convert an internal question definition to localized public metadata."""

    return QuestionResponse(
        question_id=definition.question_id,
        prompt=definition.prompts[locale],
        answer_type=definition.answer_type,
        required=True,
        choices=_choices(definition, locale, reference, answers),
        minimum=definition.minimum,
        maximum=definition.maximum,
        pattern=definition.pattern,
    )


def validate_answer(
    question_id: QuestionId,
    value: AnswerValue,
    reference: ReferenceData | None = None,
) -> AnswerValue:
    """Validate and return a canonical value for one question."""

    definition = QUESTION_BY_ID[question_id]
    if definition.answer_type is AnswerType.INTEGER:
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidAnswerError(f"{question_id.value} must be an integer")
        if definition.minimum is not None and value < definition.minimum:
            raise InvalidAnswerError(
                f"{question_id.value} must be at least {definition.minimum}"
            )
        if definition.maximum is not None and value > definition.maximum:
            raise InvalidAnswerError(
                f"{question_id.value} must be at most {definition.maximum}"
            )
        return value

    if not isinstance(value, str):
        raise InvalidAnswerError(f"{question_id.value} must be text")
    value = value.strip()
    if definition.choices_from_vehicle_catalogue:
        if reference is None:
            raise ReferenceDataUnavailableError("vehicle catalogue is not loaded")
        if not reference.is_known_vehicle(value):
            raise InvalidAnswerError(f"{question_id.value} must be chosen from the catalogue")
        return value
    if definition.answer_type is AnswerType.CHOICE:
        allowed = {choice.value for choice in definition.choices}
        if value not in allowed:
            raise InvalidAnswerError(f"{question_id.value} is not an allowed choice")
    if definition.pattern is not None and fullmatch(definition.pattern, value) is None:
        raise InvalidAnswerError(f"{question_id.value} has an invalid format")
    return value


MAX_LTV_PERCENT = 100.0


def calculate_ltv(loan_amount: int, vehicle_price: int) -> float:
    """Derive loan-to-value as a percentage, matching the training data's 0-100 scale."""

    return round(loan_amount / vehicle_price * 100, 2)


def validate_answer_set(
    answers: dict[QuestionId, AnswerValue],
    reference: ReferenceData | None = None,
) -> None:
    """Apply rules that span several answers: branching, vehicle type and the LTV limit."""

    for question_id in answers:
        if applies(QUESTION_BY_ID[question_id], answers) is not True:
            raise InvalidAnswerError(f"{question_id.value} does not apply to the earlier answers")

    vehicle_type = answers.get(QuestionId.VEHICLE_TYPE)
    vehicle = answers.get(QuestionId.VEHICLE)
    if reference is not None and isinstance(vehicle, str) and vehicle_type is not None:
        details = reference.tables["vehicle_catalogue"].get(vehicle)
        if details is not None and details["Product_Code"] != vehicle_type:
            raise InvalidAnswerError("vehicle must match the chosen vehicle_type")

    loan_amount = answers.get(QuestionId.LOAN_AMOUNT)
    vehicle_price = answers.get(QuestionId.VEHICLE_PRICE)
    # Compare exact integers; the rounded LTV would let a loan slightly above the price pass.
    if (
        isinstance(loan_amount, int)
        and isinstance(vehicle_price, int)
        and loan_amount * 100 > MAX_LTV_PERCENT * vehicle_price
    ):
        raise InvalidAnswerError("loan_amount must not exceed vehicle_price")


def model_answers(answers: dict[QuestionId, AnswerValue]) -> dict[str, object]:
    """Convert stored answers to the shape ``build_minimal_payload`` expects."""

    answers = relevant_answers(answers)
    past_loans = answers.get(QuestionId.PAST_LOANS_ACTIVE)
    return {
        "age": answers.get(QuestionId.AGE),
        "pincode": answers.get(QuestionId.PINCODE),
        "vehicle": answers.get(QuestionId.VEHICLE),
        "loan_amount": answers.get(QuestionId.LOAN_AMOUNT),
        "vehicle_price": answers.get(QuestionId.VEHICLE_PRICE),
        "past_loans_active": (
            past_loans == PAST_LOANS_ACTIVE_VALUE
            if past_loans in {PAST_LOANS_ACTIVE_VALUE, NO_PAST_LOANS_VALUE}
            else None
        ),
    }


def known_answers(rows: Sequence[tuple[str, AnswerValue]]) -> dict[QuestionId, AnswerValue]:
    """Keep only answers to current questions; legacy rows (e.g. gender) are ignored."""

    known = {question.value for question in QuestionId}
    return {QuestionId(question_id): value for question_id, value in rows if question_id in known}
