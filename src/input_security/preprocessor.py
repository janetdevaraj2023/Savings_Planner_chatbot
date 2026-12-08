
"""
Input Preprocessor: Conservative Spelling Cleanup, Currency Tagging,
Amount Extraction, and Date Detection.

Processes each user message after the security gate.

Responsibilities:
- Run security inspection and redaction before NLP processing.
- Apply conservative spelling correction without changing financial tokens.
- Extract target amount, current savings, and monthly budget.
- Preserve explicit currency tags (INR/USD/EUR).
- Detect ambiguous numeric dates without guessing.
- Support natural-language dates if dateparser is installed.
- Extract standalone amounts when a dialogue slot is pending.

Optional dependencies:
    pip install symspellpy dateparser
"""

from __future__ import annotations

import calendar
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.input_security.auth_security import inspect_and_redact
from src.schemas import (
    AmbiguousDateCandidate,
    DialogueState,
    MonetaryEntity,
    ProcessedInput,
)


# ---------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------

try:
    from symspellpy import SymSpell, Verbosity
    SYMSPELL_AVAILABLE = True
except ImportError:
    SymSpell = None
    Verbosity = None
    SYMSPELL_AVAILABLE = False

try:
    from dateparser.search import search_dates
    DATEPARSER_AVAILABLE = True
except ImportError:
    search_dates = None
    DATEPARSER_AVAILABLE = False


# ---------------------------------------------------------------------
# Month names and abbreviations
# ---------------------------------------------------------------------

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


# ---------------------------------------------------------------------
# Spelling correction vocabulary
# ---------------------------------------------------------------------

TYPO_CORRECTIONS = {
    "savin": "saving",
    "savngs": "savings",
    "svings": "savings",
    "targt": "target",
    "trget": "target",
    "dedline": "deadline",
    "deadlne": "deadline",
    "mnthly": "monthly",
    "montly": "monthly",
    "rupes": "rupees",
    "rupess": "rupees",
    "dolars": "dollars",
    "dollers": "dollars",
    "inflaton": "inflation",
    "emergncy": "emergency",
    "retirment": "retirement",
    "investmnt": "investment",
    "calculat": "calculate",
    "budgt": "budget",
    "statu": "status",
}

PROTECTED_WORDS = {
    "sip", "fd", "sebi",
    "inr", "usd", "eur", "rs",
    "rupee", "rupees",
    "dollar", "dollars",
    "euro", "euros",
    "lakh", "lakhs", "lac", "lacs",
    "million", "k", "m",
}


# ---------------------------------------------------------------------
# Regular expressions
# ---------------------------------------------------------------------

AMOUNT_TOKEN_RE = (
    r"([-+]?\s*(?:₹|rs\.?|inr|\$|usd|€|eur)?\s*"
    r"\d[\d,]*(?:\.\d+)?"
    r"\s*(?:k|thousands|hundreds|lakhs?|lacs?|m|million)?"
    r"\s*(?:rupees?|inr|dollars?|usd|euros?|eur)?)"
)

NATURAL_DATE_CUE_RE = re.compile(
    r"\b(today|tomorrow|yesterday|next|this|coming|"
    r"within|in\s+\d+|end\s+of|beginning\s+of)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------
# Input Processor
# ---------------------------------------------------------------------

class InputProcessor:
    """Stateless input processing, security, and entity extraction pipeline."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self.reference_date = reference_date
        self._symspell = self._load_symspell()

    def _today(self) -> date:
        """Return configured reference date or today's date."""
        return self.reference_date or date.today()

    # -----------------------------------------------------------------
    # Optional SymSpell initialisation
    # -----------------------------------------------------------------

    @staticmethod
    def _load_symspell():
        """
        Load SymSpell's English frequency dictionary if available.

        A custom dictionary path can be supplied through:
            SYMSPELL_DICTIONARY_PATH
        """
        if not SYMSPELL_AVAILABLE:
            return None

        try:
            symspell = SymSpell(
                max_dictionary_edit_distance=2,
                prefix_length=7,
            )

            configured_path = os.getenv("SYMSPELL_DICTIONARY_PATH")

            if configured_path:
                dictionary_path = Path(configured_path)
            else:
                import symspellpy

                dictionary_path = (
                    Path(symspellpy.__file__).resolve().parent
                    / "frequency_dictionary_en_82_765.txt"
                )

            if not dictionary_path.is_file():
                return None

            loaded = symspell.load_dictionary(
                str(dictionary_path),
                term_index=0,
                count_index=1,
            )

            if not loaded:
                return None

            domain_words = {
                "savings", "saving", "target", "deadline",
                "monthly", "rupees", "dollars", "inflation",
                "emergency", "retirement", "investment",
                "budget", "status", "lakhs", "lakh",
                "crore", "crores", "sebi", "sip", "fd",
                "inr", "usd", "eur",
            }

            for word in domain_words:
                symspell.create_dictionary_entry(word, 10_000_000)

            return symspell

        except Exception:
            # Spelling correction must not interrupt preprocessing.
            return None

    # -----------------------------------------------------------------
    # Main processing pipeline
    # -----------------------------------------------------------------

    def process(
        self,
        raw_text: str,
        state: Optional[DialogueState] = None,
    ) -> ProcessedInput:

        text = (raw_text or "").strip()

        if not text:
            return ProcessedInput(
                raw_text=raw_text,
                cleaned_text="",
                redacted_text="",
                parse_errors=[
                    "Empty input received. Please type a message or choose a menu option."
                ],
            )

        # 1. Security and PII redaction.
        # Always run this before spelling correction or extraction.
        redacted, blocked, block_reason, sec_warnings = (
            inspect_and_redact(text)
        )

        if blocked:
            return ProcessedInput(
                raw_text=raw_text,
                cleaned_text=redacted,
                redacted_text=redacted,
                blocked=True,
                block_reason=block_reason,
                security_warnings=sec_warnings,
            )

        # 2. Conservative spelling correction.
        cleaned, corrections = self._light_spell_clean(redacted)
        lower = cleaned.lower()

        result = ProcessedInput(
            raw_text=raw_text,
            cleaned_text=cleaned,
            redacted_text=redacted,
            security_warnings=sec_warnings,
            spelling_corrections=corrections,
        )

        # 3. Detect invalid non-numeric amount expressions.
        invalid_amt = re.search(
            r"\b(?:target|goal|save|savings|current savings|budget)"
            r"(?:\s+amount)?\s*(?:is|of|=|:)\s*([a-zA-Z]+)\b",
            lower,
        )

        if invalid_amt and invalid_amt.group(1) not in {
            "zero", "none", "nothing", "nil", "no",
            "inr", "usd", "eur", "rupees", "dollars",
        }:
            result.parse_errors.append(
                f"Invalid numeric value '{invalid_amt.group(1)}' "
                "detected for an amount. Please enter a valid number."
            )

        # 4. Extract goal name.
        goal_match = re.search(
            r"\bfor\s+(?:a|an|my)?\s*"
            r"([a-zA-Z][a-zA-Z0-9\s]{1,35}?)"
            r"(?:\s+(?:by|before|in|with|and)\b|[,.!?]|$)",
            cleaned,
            re.IGNORECASE,
        )

        if goal_match:
            candidate = goal_match.group(1).strip()

            if candidate.lower() not in {
                "me", "now", "this", "it", "the", "example",
            }:
                result.goal_name = candidate.title()

        # 5. Extract what-if monthly budget.
        what_if_match = re.search(
            rf"(?:what if|if i (?:can )?(?:only )?save|"
            rf"save only|contribute|monthly budget(?: of| is)?)\s*"
            rf"{AMOUNT_TOKEN_RE}\s*"
            rf"(?:per\s+month|a\s+month|/month|monthly)\b",
            lower,
        )

        if what_if_match:
            amount, currency = self._parse_amount_and_currency(
                what_if_match.group(1)
            )

            if amount is not None:
                result.budget_entity = MonetaryEntity(
                    amount=amount,
                    currency=currency,
                    role="monthly_budget",
                )

        # 6. Extract target amount and currency.
        if result.budget_entity is None:
            target_patterns = [
                rf"\b(?:target|goal)(?:\s+amount)?"
                rf"(?:\s+to|\s+is|\s+of|\s*[:=])\s*"
                rf"{AMOUNT_TOKEN_RE}",
                rf"\b(?:save|reach|need|accumulat\w+)\s+"
                rf"{AMOUNT_TOKEN_RE}"
                rf"(?!\s*(?:per\s+month|a\s+month|/month|monthly))",
            ]

            for pattern in target_patterns:
                match = re.search(pattern, lower)

                if match:
                    amount, currency = self._parse_amount_and_currency(
                        match.group(1)
                    )

                    if amount is not None:
                        result.target_entity = MonetaryEntity(
                            amount=amount,
                            currency=currency,
                            role="target",
                        )
                        break

        # 7. Extract current savings and currency.
        current_patterns = [
            rf"\b(?:already have|currently have|"
            rf"current savings(?:\s+are|\s+is|\s+of)?|"
            rf"saved so far(?:\s+is)?|have saved|"
            rf"starting with|i have)\s*"
            rf"{AMOUNT_TOKEN_RE}",
            rf"{AMOUNT_TOKEN_RE}\s*"
            rf"(?:saved|already saved|in savings)\b",
        ]

        for pattern in current_patterns:
            match = re.search(pattern, lower)

            if match:
                amount, currency = self._parse_amount_and_currency(
                    match.group(1)
                )

                if amount is not None:
                    result.current_entity = MonetaryEntity(
                        amount=amount,
                        currency=currency,
                        role="current",
                    )
                    break

        # Explicit zero-savings statements.
        if result.current_entity is None and re.search(
            r"\b(no savings|zero savings|nothing saved|"
            r"starting from 0|starting from zero|"
            r"haven't saved|have 0)\b",
            lower,
        ):
            result.current_entity = MonetaryEntity(
                amount=0.0,
                currency="UNKNOWN",
                role="current",
            )

        # 8. Extract a date or flag an ambiguous numeric date.
        exact_date, ambiguous_candidate = (
            self._extract_date_or_ambiguous(lower)
        )

        result.deadline = exact_date
        result.ambiguous_date = ambiguous_candidate

        # 9. Extract standalone amount if a dialogue slot is pending.
        if (
            state
            and state.pending_slots
            and result.target_entity is None
            and result.current_entity is None
            and result.budget_entity is None
        ):
            standalone = self._extract_standalone_amount(lower)

            if standalone is not None:
                result.standalone_entity = standalone

        return result

    # -----------------------------------------------------------------
    # Spelling correction
    # -----------------------------------------------------------------

    @staticmethod
    def _preserve_case(original: str, corrected: str) -> str:
        if original.isupper():
            return corrected.upper()

        if original.istitle():
            return corrected.capitalize()

        return corrected

    def _light_spell_clean(
        self,
        text: str,
    ) -> Tuple[str, Dict[str, str]]:

        corrections: Dict[str, str] = {}

        def replace_word(match: re.Match) -> str:
            word = match.group(0)
            lower_word = word.lower()

            if lower_word in PROTECTED_WORDS:
                return word

            start, end = match.span()

            # Protect tokens attached to digits, e.g. 50k or 5lakh.
            if start > 0 and text[start - 1].isdigit():
                return word

            if end < len(text) and text[end].isdigit():
                return word

            if word.isupper() or len(word) < 4:
                return word

            # Apply known financial-domain corrections first.
            if lower_word in TYPO_CORRECTIONS:
                corrected = TYPO_CORRECTIONS[lower_word]
                corrections[word] = corrected
                return self._preserve_case(word, corrected)

            # Use SymSpell only for conservative one-edit corrections.
            if self._symspell is not None and len(word) >= 5:
                try:
                    suggestions = self._symspell.lookup(
                        lower_word,
                        Verbosity.CLOSEST,
                        max_edit_distance=1,
                        include_unknown=True,
                    )

                    if suggestions:
                        suggestion = suggestions[0]

                        if (
                            suggestion.term != lower_word
                            and suggestion.distance == 1
                        ):
                            corrected = suggestion.term
                            corrections[word] = corrected
                            return self._preserve_case(word, corrected)

                except Exception:
                    pass

            return word

        cleaned = re.sub(
            r"[A-Za-z]+(?:'[A-Za-z]+)?",
            replace_word,
            text,
        )

        return cleaned, corrections

    # -----------------------------------------------------------------
    # Currency and amount parsing
    # -----------------------------------------------------------------

    @staticmethod
    def _detect_currency(token: str) -> str:
        value = token.lower()

        if "₹" in value or re.search(
            r"\b(rs\.?|inr|rupees?)\b",
            value,
        ):
            return "INR"

        if "$" in value or re.search(
            r"\b(usd|dollars?)\b",
            value,
        ):
            return "USD"

        if "€" in value or re.search(
            r"\b(eur|euros?)\b",
            value,
        ):
            return "EUR"

        return "UNKNOWN"

    def _parse_amount_and_currency(
        self,
        token: str,
    ) -> Tuple[Optional[float], str]:

        currency = self._detect_currency(token)
        value = token.strip().lower()

        negative = value.startswith("-")
        value = value.lstrip("+-").strip()

        # Remove leading and trailing currency markers.
        value = re.sub(
            r"^(?:₹|rs\.?|inr|\$|usd|€|eur)\s*",
            "",
            value,
        )

        value = re.sub(
            r"\s*(?:rupees?|inr|dollars?|usd|euros?|eur)$",
            "",
            value,
        ).strip()

        multiplier = 1.0

        if re.search(r"(?:lakhs?|lacs?)$", value):
            multiplier = 100_000.0
            value = re.sub(
                r"(?:lakhs?|lacs?)$",
                "",
                value,
            ).strip()

        elif value.endswith("k"):
            multiplier = 1_000.0
            value = value[:-1].strip()

        elif re.search(r"(?:million|m)$", value):
            multiplier = 1_000_000.0
            value = re.sub(
                r"(?:million|m)$",
                "",
                value,
            ).strip()

        # Supports Indian and Western comma grouping.
        value = value.replace(",", "").strip()

        try:
            amount = float(value) * multiplier
            return (-amount if negative else amount), currency

        except ValueError:
            return None, currency

    def _extract_standalone_amount(
        self,
        lower: str,
    ) -> Optional[MonetaryEntity]:

        # Remove date strings before searching for an amount.
        scrubbed = re.sub(
            r"\b\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b",
            "",
            lower,
        )

        scrubbed = re.sub(
            r"\b20\d{2}-\d{1,2}(?:-\d{1,2})?\b",
            "",
            scrubbed,
        )

        scrubbed = re.sub(
            r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
            r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
            r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
            r"dec(?:ember)?)\s+\d{4}\b",
            "",
            scrubbed,
        )

        match = re.search(AMOUNT_TOKEN_RE, scrubbed)

        if match and re.search(r"\d", match.group(1)):
            amount, currency = self._parse_amount_and_currency(
                match.group(1)
            )

            if amount is not None:
                return MonetaryEntity(
                    amount=amount,
                    currency=currency,
                    role="standalone",
                )

        return None

    # -----------------------------------------------------------------
    # Date extraction
    # -----------------------------------------------------------------

    def _extract_date_or_ambiguous(
        self,
        lower: str,
    ) -> Tuple[Optional[date], Optional[AmbiguousDateCandidate]]:

        today = self._today()

        # 1. Numeric dates: DD/MM/YYYY or MM/DD/YYYY.
        numeric_match = re.search(
            r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b",
            lower,
        )

        if numeric_match:
            first = int(numeric_match.group(1))
            second = int(numeric_match.group(2))
            year = int(numeric_match.group(3))
            raw_token = numeric_match.group(0)

            # Both interpretations are valid: flag ambiguity.
            if (
                1 <= first <= 12
                and 1 <= second <= 12
                and first != second
            ):
                try:
                    dmy_date = date(year, second, first)
                    mdy_date = date(year, first, second)

                    return None, AmbiguousDateCandidate(
                        raw_token=raw_token,
                        dmy_date=dmy_date,
                        mdy_date=mdy_date,
                    )

                except ValueError:
                    return None, None

            # First component > 12: DD/MM/YYYY.
            if first > 12 and 1 <= second <= 12:
                try:
                    return date(year, second, first), None
                except ValueError:
                    return None, None

            # Second component > 12: MM/DD/YYYY.
            if second > 12 and 1 <= first <= 12:
                try:
                    return date(year, first, second), None
                except ValueError:
                    return None, None

            # Equal components have the same interpretation.
            if first == second and 1 <= first <= 12:
                try:
                    return date(year, first, second), None
                except ValueError:
                    return None, None

            return None, None

        # 2. ISO dates: YYYY-MM-DD or YYYY-MM.
        iso_match = re.search(
            r"\b(20\d{2})-(\d{1,2})(?:-(\d{1,2}))?\b",
            lower,
        )

        if iso_match:
            year = int(iso_match.group(1))
            month = int(iso_match.group(2))

            if not 1 <= month <= 12:
                return None, None

            if iso_match.group(3):
                day = int(iso_match.group(3))
            else:
                day = calendar.monthrange(year, month)[1]

            try:
                return date(year, month, day), None
            except ValueError:
                return None, None

        # 3. Month and year, e.g. December 2027.
        month_names = "|".join(
            sorted(MONTH_MAP.keys(), key=len, reverse=True)
        )

        month_year_match = re.search(
            rf"\b({month_names})\s+(20\d{{2}})\b",
            lower,
        )

        if month_year_match:
            month = MONTH_MAP[month_year_match.group(1)]
            year = int(month_year_match.group(2))

            return date(
                year,
                month,
                calendar.monthrange(year, month)[1],
            ), None

        # 4. Deterministic relative expressions.
        relative_month_match = re.search(
            r"\bin\s+(\d+)\s+months?\b",
            lower,
        )

        if relative_month_match:
            return self._add_months(
                today,
                int(relative_month_match.group(1)),
            ), None

        relative_year_match = re.search(
            r"\bin\s+(\d+)\s+years?\b",
            lower,
        )

        if relative_year_match:
            return self._add_months(
                today,
                int(relative_year_match.group(1)) * 12,
            ), None

        if re.search(r"\bnext\s+year\b", lower):
            return self._add_months(today, 12), None

        # 5. Natural-language dates using dateparser, if installed.
        if (
            DATEPARSER_AVAILABLE
            and NATURAL_DATE_CUE_RE.search(lower)
        ):
            try:
                matches = search_dates(
                    lower,
                    settings={
                        "RELATIVE_BASE": datetime.combine(
                            today,
                            datetime.min.time(),
                        ),
                        "PREFER_DATES_FROM": "future",
                        "RETURN_AS_TIMEZONE_AWARE": False,
                    },
                )

                if matches:
                    parsed_date = matches[0][1].date()
                    return parsed_date, None

            except (TypeError, ValueError, OverflowError):
                pass

        return None, None

    # -----------------------------------------------------------------
    # Date arithmetic
    # -----------------------------------------------------------------

    @staticmethod
    def _add_months(
        start: date,
        months: int,
    ) -> date:

        total_months = (
            start.year * 12
            + (start.month - 1)
            + months
        )

        year = total_months // 12
        month = (total_months % 12) + 1

        # Clamp when adding months, e.g. Jan 31 + 1 month.
        day = min(
            start.day,
            calendar.monthrange(year, month)[1],
        )

        return date(year, month, day)
