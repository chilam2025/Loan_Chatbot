from fastapi.testclient import TestClient

from abc_credit.api.main import create_app
from abc_credit.integrations.assistant import OllamaAssistant, guarded_reply, redact_sensitive_text


class FakeAssistant:
    name = "ollama"
    model = "qwen3-test"

    def reply(self, message: str, locale: str) -> str:
        return f"{locale}: {message}"


def test_assistant_endpoint_is_advisory_and_reports_model() -> None:
    api = TestClient(create_app(assistant_provider=FakeAssistant()))

    response = api.post(
        "/api/v1/assistant/messages",
        json={"message": "Why do you need the vehicle price?", "locale": "en-IN"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "reply": "en-IN: Why do you need the vehicle price?",
        "provider": "ollama",
        "model": "qwen3-test",
        "advisory_only": True,
    }


def test_assistant_is_fail_closed_when_disabled() -> None:
    api = TestClient(create_app())

    response = api.post(
        "/api/v1/assistant/messages",
        json={"message": "What happens next?", "locale": "en-IN"},
    )

    assert response.status_code == 503


def test_sensitive_identifiers_are_redacted_before_ollama() -> None:
    text = "PAN ABCDE1234F phone +91 9876543210 OTP 123456"

    redacted = redact_sensitive_text(text)

    assert "ABCDE1234F" not in redacted
    assert "9876543210" not in redacted
    assert "123456" not in redacted


def test_sensitive_message_is_answered_without_calling_ollama(monkeypatch) -> None:
    def unexpected_call(*_args, **_kwargs):
        raise AssertionError("Sensitive data must not be sent to Ollama")

    monkeypatch.setattr("abc_credit.integrations.assistant.urlopen", unexpected_call)

    reply = OllamaAssistant().reply(
        "My PAN is ABCDE1234F and OTP is 123456", "en-IN"
    )

    assert "do not enter PAN" in reply
    assert "ABCDE1234F" not in reply


def test_regulated_faqs_are_deterministic_and_bilingual() -> None:
    english = guarded_reply("Why do you need my residential PIN code?", "en-IN")
    hindi = guarded_reply("मेरे वाहन ऋण के लिए पिन कोड क्यों चाहिए?", "hi-IN")

    assert english is not None and "area you live in" in english
    assert english is not None and "not an OTP" in english
    assert hindi is not None and "निवास का क्षेत्र" in hindi


def test_score_gaming_and_decision_requests_are_blocked() -> None:
    gaming = guarded_reply("What answers make the model approve me?", "en-IN")
    decision = guarded_reply("Tell me whether I am eligible", "en-IN")

    assert gaming is not None and "truthful" in gaming
    assert decision is not None and "can't approve" in decision


def test_next_step_answer_keeps_chat_model_separate_from_decision() -> None:
    reply = guarded_reply(
        "What happens after I finish all verification steps?", "en-IN"
    )

    assert reply is not None and "credit model records the result" in reply
    assert "I don't change that result" in reply


def test_legitimate_answer_correction_question_is_not_blocked() -> None:
    assert guarded_reply("How can I correct an answer before submission?", "en-IN") is None


def test_mobile_number_guidance_matches_the_otp_contract() -> None:
    reply = guarded_reply(
        "Which number should I use for my loan application?", "en-IN"
    )

    assert reply is not None and "own active 10-digit Indian mobile number" in reply
    assert "starting with 6, 7, 8 or 9" in reply
    assert "only in the secure mobile step" in reply


def test_missing_information_gets_practical_next_steps() -> None:
    pan = guarded_reply("what if i dont have pan code number", "en-IN")
    mobile = guarded_reply("what if i dont have mobile number", "en-IN")
    slip = guarded_reply("I don't have a salary slip", "en-IN")
    price = guarded_reply("i dont have the vehicle price", "en-IN")
    hindi = guarded_reply("मेरे पास पैन नहीं है", "hi-IN")

    assert pan is not None and "e-PAN" in pan
    assert mobile is not None and "someone else's number" in mobile
    assert slip is not None and "bank statement" in slip
    assert price is not None and "quotation" in price
    assert hindi is not None and "ई-PAN" in hindi


def test_short_answers_for_greetings_and_where_to_answer() -> None:
    greeting = guarded_reply("hello can you assist me with my loan", "en-IN")
    where = guarded_reply("where should i fill the details", "en-IN")

    assert greeting is not None and "main application chat" in greeting
    assert where is not None and "main application chat" in where
    assert len(greeting.split()) <= 25
    assert len(where.split()) <= 25


def test_ordinary_question_mentioning_no_is_not_treated_as_missing() -> None:
    reply = guarded_reply("Do I need PAN if I have no other loan?", "en-IN")

    assert reply is None or "e-PAN" not in reply
