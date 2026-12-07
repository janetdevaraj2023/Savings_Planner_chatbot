"""
Authentication & Security / PII Redaction Gate.
Owner: Member 1 (Input Processing)

Responsibilities:
1. Mock institutional email authentication (@bits-pilani.ac.in only).
2. Security check: detect & mask long numeric sequences (10-16 digits, e.g., bank
   account numbers / card numbers) BEFORE text is sent to downstream models.
3. Block bank statement sharing/uploads or sensitive credential keywords.
"""

from __future__ import annotations

import re
from typing import List, Tuple


ALLOWED_DOMAIN = "@bits-pilani.ac.in"

# Matches 10 to 16 digits (allowing optional spaces or hyphens between digit groups)
LONG_NUMBER_PATTERN = re.compile(r"(?<!\d)(?:\d[\s-]?){10,16}(?!\d)")

BANK_STATEMENT_PATTERNS = [
    re.compile(r"\bbank\s+statement\b", re.IGNORECASE),
    re.compile(r"\baccount\s+statement\b", re.IGNORECASE),
    re.compile(r"\bpassbook\b", re.IGNORECASE),
    re.compile(r"\bstatement\.pdf\b", re.IGNORECASE),
    re.compile(r"\bifsc\s*[:=]?\s*[a-z]{4}0[a-z0-9]{6}\b", re.IGNORECASE),
    re.compile(r"\b(cvv|pin\s+number|atm\s+pin|netbanking\s+password)\b", re.IGNORECASE),
]


def authenticate_user(email: str) -> Tuple[bool, str]:
    """Verify that the user provides a valid @bits-pilani.ac.in institutional email."""
    cleaned = (email or "").strip().lower()
    if not cleaned:
        return False, "Please enter your BITS Pilani email address to continue."
    if not re.match(r"^[a-z0-9._%+-]+@bits-pilani\.ac\.in$", cleaned):
        return (
            False,
            f"Access restricted: only '{ALLOWED_DOMAIN}' email addresses are permitted for this prototype.",
        )
    return True, f"Authenticated as {cleaned}."


def inspect_and_redact(text: str) -> Tuple[str, bool, str | None, List[str]]:
    """
    Inspect raw user input for restricted financial documents and PII.

    Returns:
        (redacted_text, is_blocked, block_reason, security_warnings)
    """
    warnings: List[str] = []

    # 1. Block bank statements / sensitive banking credentials outright
    for pat in BANK_STATEMENT_PATTERNS:
        if pat.search(text):
            return (
                "[BLOCKED SENSITIVE INPUT]",
                True,
                (
                    "Security Policy: Sharing bank statements, passbooks, IFSC details, or "
                    "banking credentials is not allowed. Please enter only synthetic or approximate "
                    "target amounts, current savings, and deadlines."
                ),
                ["Blocked restricted financial document/credential reference."],
            )

    # 2. Redact long numbers (10-16 digits) such as account numbers or card numbers
    redacted = text
    matches = list(LONG_NUMBER_PATTERN.finditer(text))
    if matches:
        for m in reversed(matches):
            digits_only = re.sub(r"\D", "", m.group(0))
            if 10 <= len(digits_only) <= 16:
                redacted = redacted[: m.start()] + "[REDACTED_ACCOUNT_NO]" + redacted[m.end() :]
                warnings.append(
                    "Security Notice: A long number (potential bank account/card number) was "
                    "automatically masked before processing."
                )

    return redacted, False, None, warnings
