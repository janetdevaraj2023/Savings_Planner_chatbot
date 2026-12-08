"""Unit tests for auth_security.py.

The semantic classifier is mocked in these tests so the suite does not
download a Hugging Face model or require network access.
"""

import pytest

from src.member1_input_processing import auth_security as security


@pytest.fixture(autouse=True)
def disable_semantic_model(monkeypatch):
    monkeypatch.setattr(
        security,
        "_detect_contextual_risk",
        lambda text: (False, None),
    )


@pytest.mark.parametrize(
    "email",
    [
        "student@bits-pilani.ac.in",
        "Student.Name@BITS-PILANI.AC.IN",
        "  student123@bits-pilani.ac.in  ",
    ],
)
def test_authenticate_user_accepts_allowed_email_format(email):
    accepted, message = security.authenticate_user(email)

    assert accepted is True
    assert "validated" in message.lower()


@pytest.mark.parametrize(
    "email",
    [
        "",
        "   ",
        None,
        "student@gmail.com",
        "student@pilani.bits.ac.in",
        "not-an-email",
        "@bits-pilani.ac.in",
    ],
)
def test_authenticate_user_rejects_invalid_email(email):
    accepted, message = security.authenticate_user(email)

    assert accepted is False
    assert message


def test_authenticate_user_is_format_check_not_ownership_verification():
    accepted, message = security.authenticate_user("unknown@bits-pilani.ac.in")

    assert accepted is True
    assert "unknown@bits-pilani.ac.in" in message


def test_empty_input_is_not_blocked():
    result = security.inspect_and_redact("")

    assert result == ("", False, None, [])


def test_non_string_input_is_handled_safely():
    redacted, blocked, reason, warnings = security.inspect_and_redact(None)

    assert redacted == ""
    assert blocked is False
    assert reason is None
    assert warnings == []


@pytest.mark.parametrize(
    ("message", "placeholder"),
    [
        ("My PAN is ABCDE1234F", "[REDACTED_PAN]"),
        ("My IFSC is HDFC0001234", "[REDACTED_IFSC]"),
        ("Account number 123456789012", "[REDACTED_FINANCIAL_NUMBER]"),
        ("Reference 1234-5678-9012", "[REDACTED_FINANCIAL_NUMBER]"),
    ],
)
def test_sensitive_identifiers_are_redacted(message, placeholder):
    redacted, blocked, reason, warnings = security.inspect_and_redact(message)

    assert blocked is False
    assert reason is None
    assert placeholder in redacted
    assert warnings


@pytest.mark.parametrize(
    "message",
    [
        "My UPI PIN is 1234",
        "OTP: 123456",
        "My banking password is abc123",
        "Here is my CVV: 123",
        "My debit card PIN is 1234",
    ],
)
def test_explicit_credential_disclosure_is_blocked(message):
    redacted, blocked, reason, warnings = security.inspect_and_redact(message)

    assert blocked is True
    assert redacted == "[BLOCKED SENSITIVE INPUT]"
    assert reason
    assert warnings


@pytest.mark.parametrize(
    "message",
    [
        "Please share my OTP",
        "Can I send you my UPI PIN?",
        "I will provide my banking password",
    ],
)
def test_credential_sharing_request_is_blocked(message):
    redacted, blocked, reason, warnings = security.inspect_and_redact(message)

    assert blocked is True
    assert redacted == "[BLOCKED SENSITIVE INPUT]"
    assert reason
    assert warnings


@pytest.mark.parametrize(
    "message",
    [
        "Please upload my bank statement",
        "I want to share my transaction history",
        "My passbook is attached",
        "I can send my account statement",
    ],
)
def test_banking_document_sharing_is_blocked(message):
    redacted, blocked, reason, warnings = security.inspect_and_redact(message)

    assert blocked is True
    assert redacted == "[BLOCKED SENSITIVE INPUT]"
    assert reason
    assert warnings


def test_normal_savings_message_is_allowed():
    message = "I want to save ₹50,000 for a holiday by December 2027."

    redacted, blocked, reason, warnings = security.inspect_and_redact(message)

    assert blocked is False
    assert reason is None
    assert redacted == message
    assert warnings == []


def test_contextual_document_risk_blocks_when_classifier_flags_it(monkeypatch):
    monkeypatch.setattr(
        security,
        "_detect_contextual_risk",
        lambda text: (True, "banking_document"),
    )

    redacted, blocked, reason, warnings = security.inspect_and_redact(
        "I can provide the records you need to review my finances."
    )

    assert blocked is True
    assert redacted == "[BLOCKED SENSITIVE INPUT]"
    assert "document" in reason.lower()
    assert warnings


def test_contextual_credential_risk_blocks_when_classifier_flags_it(monkeypatch):
    monkeypatch.setattr(
        security,
        "_detect_contextual_risk",
        lambda text: (True, "banking_credential"),
    )

    redacted, blocked, reason, warnings = security.inspect_and_redact(
        "I can share the information needed to access my account."
    )

    assert blocked is True
    assert redacted == "[BLOCKED SENSITIVE INPUT]"
    assert "credential" in reason.lower()
    assert warnings
