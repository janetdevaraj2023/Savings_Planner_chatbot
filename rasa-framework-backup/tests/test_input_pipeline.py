"""Integration tests for the security gate + preprocessor."""

from src.member1_input_processing import preprocessor


def test_security_gate_runs_before_spell_correction(processor, monkeypatch):
    calls = []

    def fake_security(text):
        calls.append(("security", text))
        return text, False, None, []

    original_spell_clean = processor._light_spell_clean

    def observed_spell_clean(text):
        calls.append(("spell", text))
        return original_spell_clean(text)

    monkeypatch.setattr(preprocessor, "inspect_and_redact", fake_security)
    monkeypatch.setattr(processor, "_light_spell_clean", observed_spell_clean)

    processor.process("I want savin for a car")

    assert calls[0][0] == "security"
    assert calls[1][0] == "spell"


def test_blocked_message_does_not_reach_spell_correction(processor, monkeypatch):
    def block_message(text):
        return "[BLOCKED SENSITIVE INPUT]", True, "blocked for test", ["test warning"]

    def should_not_run(text):
        raise AssertionError("Spell correction must not run for blocked input")

    monkeypatch.setattr(preprocessor, "inspect_and_redact", block_message)
    monkeypatch.setattr(processor, "_light_spell_clean", should_not_run)

    result = processor.process("some sensitive message")

    assert result.blocked is True
    assert result.block_reason == "blocked for test"
    assert result.cleaned_text == "[BLOCKED SENSITIVE INPUT]"


def test_redacted_text_is_preserved_separately_from_cleaned_text(processor):
    result = processor.process("My PAN is ABCDE1234F and I want savings")

    assert "[REDACTED_PAN]" in result.redacted_text
    assert "[REDACTED_PAN]" in result.cleaned_text
    assert "ABCDE1234F" not in result.redacted_text
    assert "ABCDE1234F" not in result.cleaned_text


def test_normal_financial_message_passes_through_pipeline(processor):
    result = processor.process(
        "I want to save ₹5 lakh for a car and I have ₹20,000 already."
    )

    assert result.blocked is False
    assert result.target_entity is not None
    assert result.target_entity.amount == 500000
    assert result.target_entity.currency == "INR"
