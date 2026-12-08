
"""
Authentication & Security / PII Redaction Gate.

Responsibilities:
1. Mock institutional email validation (@bits-pilani.ac.in only).
2. Detect and redact potentially sensitive financial identifiers.
3. Detect explicit banking credential disclosures.
4. Use a pretrained model to identify contextual references to
   sensitive banking documents and credential sharing.
5. Apply deterministic security policies before downstream processing.

Security architecture:
    Raw Input
        |
        v
    Deterministic PII / Credential Detection
        |
        v
    Numeric and Identifier Redaction
        |
        v
    Contextual Sensitive Information Detection
        |
        v
    Security Decision: ALLOW / REDACT / BLOCK
"""

from __future__ import annotations

import logging
import os
import re
from typing import List, Tuple, Optional


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ALLOWED_DOMAIN = "@bits-pilani.ac.in"

ENABLE_SEMANTIC_SECURITY = (
    os.getenv("ENABLE_SEMANTIC_SECURITY", "true").lower() == "true"
)

SEMANTIC_MODEL_NAME = os.getenv(
    "SEMANTIC_SECURITY_MODEL",
    "valhalla/distilbart-mnli-12-1"
)

# Conservative threshold. This should be tuned using test data.
SEMANTIC_BLOCK_THRESHOLD = 0.75

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# 1. Deterministic PII Detection Patterns
# ---------------------------------------------------------

# Matches 10–19 digit sequences, allowing spaces or hyphens.
# May also match phone numbers or other non-sensitive numbers.
LONG_NUMBER_PATTERN = re.compile(
    r"(?<!\d)(?:\d[\s-]?){9,18}\d(?!\d)"
)

# Indian PAN format.
PAN_PATTERN = re.compile(
    r"\b[A-Z]{5}\d{4}[A-Z]\b",
    re.IGNORECASE
)

# Indian IFSC format.
IFSC_PATTERN = re.compile(
    r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
    re.IGNORECASE
)


# ---------------------------------------------------------
# 2. Explicit Banking Credential Detection
# ---------------------------------------------------------

CREDENTIAL_TERMS = (
    r"(?:"
    r"cvv|cvc|"
    r"atm\s+pin|"
    r"upi\s+pin|"
    r"debit\s+card\s+pin|"
    r"credit\s+card\s+pin|"
    r"banking\s+password|"
    r"netbanking\s+password|"
    r"internet\s+banking\s+password|"
    r"one[\s-]?time\s+password|"
    r"otp|"
    r"security\s+code"
    r")"
)

# Detect explicit disclosure, e.g.:
# "My UPI PIN is 1234"
# "OTP: 123456"
# "Here is my CVV 123"
EXPLICIT_CREDENTIAL_PATTERN = re.compile(
    rf"\b(?:my\s+|the\s+)?{CREDENTIAL_TERMS}"
    r"\s*(?:is|are|:|=)\s*"
    r"[A-Za-z0-9@#$%!*_-]{3,}",
    re.IGNORECASE
)

# Detect requests or offers to share credentials.
CREDENTIAL_SHARING_PATTERN = re.compile(
    rf"\b(?:share|send|provide|tell|give|enter|submit)"
    rf"\b.{{0,40}}\b{CREDENTIAL_TERMS}\b",
    re.IGNORECASE
)


# ---------------------------------------------------------
# 3. Banking Document Detection
# ---------------------------------------------------------

BANK_DOCUMENT_TERMS = (
    r"(?:"
    r"bank\s+statement|"
    r"account\s+statement|"
    r"transaction\s+history|"
    r"bank\s+passbook|"
    r"passbook|"
    r"bank\s+transaction\s+record"
    r")"
)

# Detect explicit attempts to share or upload documents.
DOCUMENT_SHARING_PATTERN = re.compile(
    rf"\b(?:upload|attach|share|send|provide|submit)"
    rf"\b.{{0,80}}\b{BANK_DOCUMENT_TERMS}\b",
    re.IGNORECASE
)

# Also detect document references followed by sharing language.
DOCUMENT_REFERENCE_PATTERN = re.compile(
    rf"\b{BANK_DOCUMENT_TERMS}\b"
    r".{0,80}\b(?:upload|attach|share|send|provide|submit|attached)\b",
    re.IGNORECASE
)


# ---------------------------------------------------------
# 4. Pretrained Contextual Security Classifier
# ---------------------------------------------------------

# Lazy loading avoids downloading the model unless it is needed.
_semantic_classifier = None
_semantic_model_load_attempted = False


def _load_semantic_classifier():
    """
    Load a local zero-shot classification pipeline.

    The model is downloaded on first use if it is not already
    present in the Hugging Face cache.

    Raw user input is not sent to an external inference API.
    """

    global _semantic_classifier
    global _semantic_model_load_attempted

    if _semantic_classifier is not None:
        return _semantic_classifier

    if _semantic_model_load_attempted:
        return None

    _semantic_model_load_attempted = True

    if not ENABLE_SEMANTIC_SECURITY:
        return None

    try:
        from transformers import pipeline

        _semantic_classifier = pipeline(
            "zero-shot-classification",
            model=SEMANTIC_MODEL_NAME,
            device=-1
        )

        logger.info(
            "Semantic security model loaded: %s",
            SEMANTIC_MODEL_NAME
        )

        return _semantic_classifier

    except Exception as exc:
        logger.warning(
            "Semantic security model unavailable. "
            "Deterministic security checks will remain active. "
            "Reason: %s",
            exc
        )

        return None


def _detect_contextual_risk(text: str) -> Tuple[bool, Optional[str]]:
    """
    Identify indirect references to sensitive banking information.

    Returns:
        (is_sensitive, detected_category)

    The model supplements deterministic detection. It does not
    independently redact identifiers or override security rules.
    """

    classifier = _load_semantic_classifier()

    if classifier is None:
        return False, None

    candidate_labels = [
        (
            "sharing or offering to upload a bank statement, "
            "banking document, or transaction history"
        ),
        (
            "disclosing or offering to share a banking credential "
            "such as a PIN, password, CVV, or OTP"
        ),
        (
            "ordinary savings planning information such as "
            "savings amounts, financial goals, or deadlines"
        )
    ]

    try:
        result = classifier(
            text,
            candidate_labels=candidate_labels,
            multi_label=True,
            hypothesis_template="This message involves {}."
        )

        scores = dict(zip(result["labels"], result["scores"]))

        document_label = candidate_labels[0]
        credential_label = candidate_labels[1]

        document_score = scores.get(document_label, 0.0)
        credential_score = scores.get(credential_label, 0.0)

        if document_score >= SEMANTIC_BLOCK_THRESHOLD:
            return True, "banking_document"

        if credential_score >= SEMANTIC_BLOCK_THRESHOLD:
            return True, "banking_credential"

        return False, None

    except Exception as exc:
        logger.warning(
            "Contextual security classification failed: %s",
            exc
        )

        return False, None


# ---------------------------------------------------------
# 5. Institutional Email Validation
# ---------------------------------------------------------

def authenticate_user(email: str) -> Tuple[bool, str]:
    """
    Validate institutional email format and permitted domain.

    This is mock authentication only. It does not verify ownership
    of the email address.
    """

    cleaned = (email or "").strip().lower()

    if not cleaned:
        return (
            False,
            "Please enter your BITS Pilani email address to continue."
        )

    email_pattern = re.compile(
        r"^[a-z0-9._%+-]+@bits-pilani\.ac\.in$"
    )

    if not email_pattern.fullmatch(cleaned):
        return (
            False,
            f"Access restricted: only '{ALLOWED_DOMAIN}' "
            "email addresses are permitted for this prototype."
        )

    return True, f"Email format validated for {cleaned}."


# ---------------------------------------------------------
# 6. Main Security Inspection and Redaction Function
# ---------------------------------------------------------

def inspect_and_redact(
    text: str
) -> Tuple[str, bool, Optional[str], List[str]]:
    """
    Inspect raw user input for restricted financial information.

    Returns:
        (
            redacted_text,
            is_blocked,
            block_reason,
            security_warnings
        )

    Processing order:
        1. Validate input.
        2. Block explicit credential disclosures.
        3. Block explicit banking document sharing.
        4. Redact structured financial identifiers.
        5. Run contextual sensitive-information detection.
        6. Return safe text for downstream processing.
    """

    warnings: List[str] = []

    # Handle empty or invalid input.
    if not isinstance(text, str) or not text.strip():
        return (
            text if isinstance(text, str) else "",
            False,
            None,
            warnings
        )

    # -----------------------------------------------------
    # Step 1: Block explicit credential disclosures.
    # -----------------------------------------------------

    if EXPLICIT_CREDENTIAL_PATTERN.search(text):
        return (
            "[BLOCKED SENSITIVE INPUT]",
            True,
            (
                "Security Policy: Sharing banking credentials such as "
                "PINs, passwords, CVVs, or OTPs is not allowed. "
                "Please do not enter authentication credentials."
            ),
            ["Blocked explicit banking credential disclosure."]
        )

    if CREDENTIAL_SHARING_PATTERN.search(text):
        return (
            "[BLOCKED SENSITIVE INPUT]",
            True,
            (
                "Security Policy: Sharing banking credentials such as "
                "PINs, passwords, CVVs, or OTPs is not allowed."
            ),
            ["Blocked banking credential sharing request."]
        )

    # -----------------------------------------------------
    # Step 2: Block explicit banking document sharing.
    # -----------------------------------------------------

    if (
        DOCUMENT_SHARING_PATTERN.search(text)
        or DOCUMENT_REFERENCE_PATTERN.search(text)
    ):
        return (
            "[BLOCKED SENSITIVE INPUT]",
            True,
            (
                "Security Policy: Sharing bank statements, passbooks, "
                "or transaction-history documents is not allowed. "
                "Please enter only the approximate savings and "
                "financial goal information needed for planning."
            ),
            ["Blocked banking document sharing attempt."]
        )

    # -----------------------------------------------------
    # Step 3: Redact structured financial identifiers.
    # -----------------------------------------------------

    redacted = text
    redaction_performed = False

    # Redact PAN.
    redacted, pan_count = PAN_PATTERN.subn(
        "[REDACTED_PAN]",
        redacted
    )

    if pan_count:
        redaction_performed = True

    # Redact IFSC.
    redacted, ifsc_count = IFSC_PATTERN.subn(
        "[REDACTED_IFSC]",
        redacted
    )

    if ifsc_count:
        redaction_performed = True

    # Redact long numeric sequences.
    matches = list(LONG_NUMBER_PATTERN.finditer(redacted))

    for match in reversed(matches):
        digits_only = re.sub(r"\D", "", match.group(0))

        if 10 <= len(digits_only) <= 19:
            redacted = (
                redacted[:match.start()]
                + "[REDACTED_FINANCIAL_NUMBER]"
                + redacted[match.end():]
            )
            redaction_performed = True

    if redaction_performed:
        warnings.append(
            "Security Notice: Potentially sensitive financial "
            "identifiers were automatically redacted before processing."
        )

    # -----------------------------------------------------
    # Step 4: Contextual detection using pretrained model.
    # -----------------------------------------------------

    # The model receives redacted text, not the original identifiers.
    is_sensitive, category = _detect_contextual_risk(redacted)

    if is_sensitive:
        if category == "banking_document":
            reason = (
                "Security Policy: Your message appears to refer to "
                "sharing a banking document or transaction history. "
                "Please provide only approximate financial figures "
                "instead of banking documents."
            )
            warning = "Blocked contextual banking document reference."

        else:
            reason = (
                "Security Policy: Your message appears to contain "
                "or offer sensitive banking credentials. "
                "Please do not share PINs, passwords, CVVs, or OTPs."
            )
            warning = "Blocked contextual banking credential reference."

        return (
            "[BLOCKED SENSITIVE INPUT]",
            True,
            reason,
            warnings + [warning]
        )

    # -----------------------------------------------------
    # Step 5: Return safe input.
    # -----------------------------------------------------

    return redacted, False, None, warnings
