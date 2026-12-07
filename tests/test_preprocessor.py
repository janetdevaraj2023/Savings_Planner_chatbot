"""Unit tests for preprocessor.py using schemas.py."""

from datetime import date

import pytest

from src.member1_input_processing.preprocessor import InputProcessor
from src.schemas import DialogueState


def test_empty_input_returns_parse_error(processor):
    result = processor.process("   ")

    assert result.cleaned_text == ""
    assert result.redacted_text == ""
    assert result.blocked is False
    assert result.parse_errors
    assert "empty" in result.parse_errors[0].lower()


def test_sensitive_input_is_blocked_before_extraction(processor):
    result = processor.process("My UPI PIN is 1234")

    assert result.blocked is True
    assert result.cleaned_text == "[BLOCKED SENSITIVE INPUT]"
    assert result.redacted_text == "[BLOCKED SENSITIVE INPUT]"
    assert result.target_entity is None
    assert result.current_entity is None
    assert result.budget_entity is None


@pytest.mark.parametrize(
    ("message", "expected_amount", "expected_currency"),
    [
        ("My target is ₹5 lakh", 500000.0, "INR"),
        ("My target is INR 50,000", 50000.0, "INR"),
        ("I need to save $2k", 2000.0, "USD"),
        ("I need to save €1.5 million", 1500000.0, "EUR"),
        ("My target is 75,000", 75000.0, "UNKNOWN"),
    ],
)
def test_target_amount_and_currency_extraction(
    processor, message, expected_amount, expected_currency
):
    result = processor.process(message)

    assert result.target_entity is not None
    assert result.target_entity.amount == pytest.approx(expected_amount)
    assert result.target_entity.currency == expected_currency
    assert result.target_entity.role == "target"


def test_monthly_budget_extraction(processor):
    result = processor.process("What if I save ₹10,000 per month?")

    assert result.budget_entity is not None
    assert result.budget_entity.amount == pytest.approx(10000)
    assert result.budget_entity.currency == "INR"
    assert result.budget_entity.role == "monthly_budget"


@pytest.mark.parametrize(
    ("message", "expected_amount", "expected_currency"),
    [
        ("I have ₹20,000", 20000.0, "INR"),
        ("I have saved $500", 500.0, "USD"),
        ("I have 15000", 15000.0, "UNKNOWN"),
        ("I have no savings", 0.0, "UNKNOWN"),
    ],
)
def test_current_savings_extraction(
    processor, message, expected_amount, expected_currency
):
    result = processor.process(message)

    assert result.current_entity is not None
    assert result.current_entity.amount == pytest.approx(expected_amount)
    assert result.current_entity.currency == expected_currency
    assert result.current_entity.role == "current"


def test_currency_is_not_inferred_from_user_location(processor):
    result = processor.process("My target is 50000")

    assert result.target_entity.currency == "UNKNOWN"


def test_financial_typo_correction_is_recorded(processor):
    result = processor.process("I want savin for my retirement")

    assert "savin" in result.spelling_corrections
    assert result.spelling_corrections["savin"] == "saving"
    assert "saving" in result.cleaned_text.lower()


def test_financial_terms_are_preserved(processor):
    message = "I use SIP and FD products and want SEBI information in INR, USD and EUR."
    result = processor.process(message)

    for token in ("SIP", "FD", "SEBI", "INR", "USD", "EUR"):
        assert token in result.cleaned_text


def test_goal_name_is_extracted(processor):
    result = processor.process("I want to save for a car by December 2027")

    assert result.goal_name == "Car"


def test_ambiguous_numeric_date_is_flagged(processor):
    result = processor.process("I need the money by 05/06/2027")

    assert result.deadline is None
    assert result.ambiguous_date is not None
    assert result.ambiguous_date.raw_token == "05/06/2027"
    assert result.ambiguous_date.dmy_date == date(2027, 6, 5)
    assert result.ambiguous_date.mdy_date == date(2027, 5, 6)


def test_unambiguous_day_first_numeric_date_is_parsed(processor):
    result = processor.process("I need the money by 25/06/2027")

    assert result.deadline == date(2027, 6, 25)
    assert result.ambiguous_date is None


def test_iso_full_date_is_parsed(processor):
    result = processor.process("Deadline is 2027-02-15")

    assert result.deadline == date(2027, 2, 15)


def test_iso_month_only_date_uses_month_end(processor):
    result = processor.process("Deadline is 2027-02")

    assert result.deadline == date(2027, 2, 28)


def test_month_year_uses_month_end(processor):
    result = processor.process("I need the money by February 2028")

    assert result.deadline == date(2028, 2, 29)


def test_invalid_numeric_date_is_not_silently_corrected(processor):
    result = processor.process("Deadline is 31/02/2027")

    assert result.deadline is None
    assert result.ambiguous_date is None


def test_relative_month_date_uses_configured_reference_date(processor):
    result = processor.process("I need the money in 2 months")

    # Reference date is 31 January 2026; adding two months gives 31 March.
    assert result.deadline == date(2026, 3, 31)


def test_standalone_amount_is_extracted_when_slot_is_pending(processor):
    state = DialogueState(
        session_id="pytest-session",
        pending_slots=["target_amount"],
    )

    result = processor.process("₹50,000", state=state)

    assert result.standalone_entity is not None
    assert result.standalone_entity.amount == pytest.approx(50000)
    assert result.standalone_entity.currency == "INR"
    assert result.standalone_entity.role == "standalone"


def test_standalone_amount_is_not_extracted_without_pending_slot(processor):
    state = DialogueState(session_id="pytest-session")

    result = processor.process("₹50,000", state=state)

    assert result.standalone_entity is None


def test_invalid_word_amount_adds_parse_error(processor):
    result = processor.process("My target amount is banana")

    assert any("invalid numeric value" in error.lower() for error in result.parse_errors)


def test_redacted_identifier_is_not_present_in_cleaned_text(processor):
    result = processor.process("My account number is 123456789012")

    assert "[REDACTED_FINANCIAL_NUMBER]" in result.redacted_text
    assert "123456789012" not in result.cleaned_text
