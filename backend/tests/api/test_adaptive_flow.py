"""End-to-end adaptive questioning through the API with the mock-adaptive model."""

from fastapi.testclient import TestClient
from sqlalchemy import select

from abc_credit.api.main import create_app
from abc_credit.db.decision_repository import SQLAlchemyDecisionRepository
from abc_credit.db.models import AuditEventModel
from abc_credit.integrations.model import MockAdaptiveLoanModel
from abc_credit.services.application_service import ApplicationService
from abc_credit.services.decision_service import DecisionService

VEHICLE = "APACHE 200 4V 1CH - R MODE BSVI"
LOW_RISK = {
    "age": 45,
    "pincode": "560002",
    "vehicle_type": "MC",
    "vehicle": VEHICLE,
    "vehicle_price": 200_000,
    "loan_amount": 60_000,
    "past_loans_active": "NO_PAST_LOANS",
}
SCORED = {"age", "pincode", "vehicle", "vehicle_price", "loan_amount", "past_loans_active"}
HIGH_RISK = {**LOW_RISK, "age": 22, "vehicle_price": 100_000, "loan_amount": 99_000,
             "past_loans_active": "PAST_LOANS_ACTIVE"}


def adaptive_client() -> tuple[TestClient, ApplicationService]:
    service = ApplicationService()
    decision_service = DecisionService(
        SQLAlchemyDecisionRepository(service.repository.session_factory),
        MockAdaptiveLoanModel(),
        service.reference_data,
    )
    return TestClient(create_app(service, decision_service=decision_service)), service


def answer_until_done(api: TestClient, profile: dict) -> tuple[str, list[str], dict]:
    created = api.post("/api/v1/applications",
                       json={"locale": "en-IN", "consent_to_data_processing": True})
    application_id = created.json()["application_id"]
    asked: list[str] = []
    progress = api.get(f"/api/v1/applications/{application_id}/next-question").json()
    while progress["question"] is not None:
        assert progress["adaptive"] is True
        question_id = progress["question"]["question_id"]
        assert question_id not in asked
        asked.append(question_id)
        response = api.patch(
            f"/api/v1/applications/{application_id}/answers",
            json={"answers": [{"question_id": question_id, "value": profile[question_id]}]},
        )
        assert response.status_code == 200
        progress = response.json()
    return application_id, asked, progress


def test_clear_case_finishes_before_six_questions_and_is_decided() -> None:
    api, service = adaptive_client()
    application_id, asked, progress = answer_until_done(api, LOW_RISK)

    assert "age" in asked
    assert len(set(asked) & SCORED) < 6
    assert "vehicle_type" not in asked  # the vehicle is one grouped list
    assert progress["status"] == "READY_FOR_REVIEW"
    assert progress["finished_early"] is True
    assert progress["total_questions"] == 6

    submitted = api.post(f"/api/v1/applications/{application_id}/submit")
    assert submitted.status_code == 200
    body = submitted.json()
    assert body["decision"] == "APPROVED"
    # Every approval names an amount: the requested loan, or the most the model approves.
    if "loan_amount" in asked:
        assert (body["approved_loan_limit"], body["approved_loan_basis"]) == (60_000, "requested")
    else:
        assert body["approved_loan_basis"] == "maximum"
        assert 0 < body["approved_loan_limit"] <= LOW_RISK["vehicle_price"]
    assert api.get(f"/api/v1/applications/{application_id}/decision").json() == body

    with service.repository.session_factory() as session:
        event = session.scalar(
            select(AuditEventModel).where(
                AuditEventModel.application_id == application_id,
                AuditEventModel.event_type == "MODEL_DECISION_RECORDED",
            )
        )
    assert event is not None
    assert event.details["adaptive_questions"] is True
    assert sorted(event.details["questions_asked"]) == sorted(asked)
    assert set(event.details["questions_skipped"]) == SCORED - set(asked)
    assert event.details["question_count"] == len(asked)


def test_high_risk_case_is_declined_after_adaptive_questions() -> None:
    api, _ = adaptive_client()
    application_id, asked, _ = answer_until_done(api, HIGH_RISK)

    body = api.post(f"/api/v1/applications/{application_id}/submit").json()
    assert body["decision"] == "DECLINED"
    assert body["approved_loan_limit"] is None
    assert 2 <= len(asked) <= 6


def test_next_question_is_stable_between_requests() -> None:
    api, _ = adaptive_client()
    created = api.post("/api/v1/applications",
                       json={"locale": "en-IN", "consent_to_data_processing": True})
    application_id = created.json()["application_id"]
    api.patch(f"/api/v1/applications/{application_id}/answers",
              json={"answers": [{"question_id": "age", "value": 30}]})
    first = api.get(f"/api/v1/applications/{application_id}/next-question").json()
    second = api.get(f"/api/v1/applications/{application_id}/next-question").json()
    assert first["question"]["question_id"] == second["question"]["question_id"]
