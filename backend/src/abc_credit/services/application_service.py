"""Application lifecycle service backed by a replaceable repository."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

from abc_credit.db.models import ApplicationModel
from abc_credit.db.repository import (
    RepositoryNotFoundError,
    RepositoryStateConflictError,
    SQLAlchemyApplicationRepository,
)
from abc_credit.db.session import (
    build_session_factory,
    create_database_engine,
    create_test_session_factory,
)
from abc_credit.schemas.applications import ApplicationStatus, SupportedLocale
from abc_credit.schemas.questionnaire import AnswerInput, AnswerValue, QuestionId, QuestionResponse
from abc_credit.services.adaptive_questioning import SCORED_QUESTIONS, QuestionPlanner
from abc_credit.services.questionnaire import (
    QUESTION_BY_ID,
    InvalidAnswerError,
    known_answers,
    localize_question,
    relevant_answers,
    validate_answer,
    validate_answer_set,
)
from abc_credit.services.reference_data import ReferenceData, load_configured_reference_data


class ApplicationNotFoundError(LookupError):
    """Raised when an application identifier is unknown."""


class ApplicationStateError(ValueError):
    """Raised when an operation is not allowed in the current lifecycle state."""


@dataclass(frozen=True)
class ApplicationRecord:
    """Persistence-independent application representation."""

    application_id: UUID
    status: ApplicationStatus
    locale: SupportedLocale
    created_at: datetime
    updated_at: datetime
    next_action: str
    answers: dict[QuestionId, AnswerValue] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class QuestionnaireProgress:
    """Localized progress returned without exposing previously supplied answers."""

    application: ApplicationRecord
    answered_questions: int
    total_questions: int
    question: QuestionResponse | None
    # True when the next question is chosen from earlier answers (partial-answer model).
    adaptive: bool = False
    # True when the chatbot has enough information before all six questions were asked.
    finished_early: bool = False


class ApplicationService:
    """Apply application rules while delegating persistence to a repository."""

    def __init__(
        self,
        repository: SQLAlchemyApplicationRepository | None = None,
        reference_data: ReferenceData | None = None,
        planner: QuestionPlanner | None = None,
    ) -> None:
        self._planner = planner or QuestionPlanner()
        self._repository = repository or SQLAlchemyApplicationRepository(
            create_test_session_factory()
        )
        # Loaded once; None means the catalogue is unavailable and the vehicle step returns 503.
        self._reference_data = reference_data or load_configured_reference_data()

    @property
    def reference_data(self) -> ReferenceData | None:
        """Vehicle catalogue and pincode tiers shared with the decision service."""

        return self._reference_data

    @property
    def planner(self) -> QuestionPlanner:
        return self._planner

    def use_planner(self, planner: QuestionPlanner) -> None:
        """Switch question planning (done once at startup, after the model loads)."""

        self._planner = planner

    @property
    def repository(self) -> SQLAlchemyApplicationRepository:
        """Expose the shared persistence boundary to adjacent domain services."""

        return self._repository

    @classmethod
    def from_database_url(
        cls,
        database_url: str,
        reference_data: ReferenceData | None = None,
    ) -> "ApplicationService":
        """Build the production service without implicitly changing its schema."""

        engine = create_database_engine(database_url)
        repository = SQLAlchemyApplicationRepository(build_session_factory(engine))
        return cls(repository, reference_data)

    def create(self, *, locale: SupportedLocale) -> ApplicationRecord:
        """Create a new application with a server-generated identifier."""

        return self._to_record(self._repository.create(locale))

    def get(self, application_id: UUID) -> ApplicationRecord:
        """Retrieve an application or raise an explicit domain error."""

        try:
            return self._to_record(self._repository.get(application_id))
        except RepositoryNotFoundError as error:
            raise ApplicationNotFoundError(str(application_id)) from error

    def questionnaire_progress(self, application_id: UUID) -> QuestionnaireProgress:
        """Return the next question in the application's locale.

        The planner picks it: dynamically from the answers so far when the model
        scores partial applications, otherwise the first unanswered question.
        Applications that are already submitted or ready get no question.
        """

        record = self.get(application_id)
        answers = record.answers
        if record.status in {
            ApplicationStatus.STARTED,
            ApplicationStatus.COLLECTING_INFORMATION,
        }:
            step = self._planner.plan(answers, application_id)
        else:
            step = None
        next_definition = (
            QUESTION_BY_ID[step.question_id] if step and step.question_id is not None else None
        )
        question = (
            localize_question(next_definition, record.locale, self._reference_data, answers)
            if next_definition is not None
            else None
        )
        return QuestionnaireProgress(
            application=record,
            answered_questions=len(answers),
            total_questions=self._planner.max_questions(answers),
            question=question,
            adaptive=self._planner.adaptive,
            finished_early=bool(step and step.finished_early)
            or (
                self._planner.adaptive
                and record.status is ApplicationStatus.READY_FOR_REVIEW
                and len(SCORED_QUESTIONS & answers.keys()) < len(SCORED_QUESTIONS)
            ),
        )

    def save_answers(
        self,
        application_id: UUID,
        answers: list[AnswerInput],
    ) -> QuestionnaireProgress:
        """Validate and atomically save answers, then return updated progress."""

        existing = self.get(application_id)
        if existing.status not in {
            ApplicationStatus.STARTED,
            ApplicationStatus.COLLECTING_INFORMATION,
        }:
            raise ApplicationStateError(
                f"Answers cannot be changed while application is {existing.status.value}"
            )
        question_ids = [answer.question_id for answer in answers]
        if len(question_ids) != len(set(question_ids)):
            raise InvalidAnswerError("Each question may appear only once per request")
        validated = {
            answer.question_id: validate_answer(
                answer.question_id, answer.value, self._reference_data
            )
            for answer in answers
        }
        merged = {**existing.answers, **validated}
        validate_answer_set(merged, self._reference_data)
        merged = relevant_answers(merged)
        complete = self._planner.is_complete(merged, application_id)
        try:
            self._repository.save_answers(
                application_id,
                validated,
                complete=complete,
            )
        except RepositoryNotFoundError as error:
            raise ApplicationNotFoundError(str(application_id)) from error
        except RepositoryStateConflictError as error:
            raise ApplicationStateError(
                "Answers cannot be changed while application is "
                f"{error.application_status}"
            ) from error
        return self.questionnaire_progress(application_id)

    @staticmethod
    def _to_record(application: ApplicationModel) -> ApplicationRecord:
        return ApplicationRecord(
            application_id=UUID(application.id),
            status=ApplicationStatus(application.status),
            locale=application.locale,  # type: ignore[arg-type]
            created_at=_ensure_utc(application.created_at),
            updated_at=_ensure_utc(application.updated_at),
            next_action=application.next_action,
            # Answers to questions that no longer apply (or legacy questions) are ignored.
            answers=relevant_answers(
                known_answers([(answer.question_id, answer.value) for answer in application.answers])
            ),
        )


def _ensure_utc(value: datetime) -> datetime:
    """Normalize SQLite's timezone-naive values to the API's UTC contract."""

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
