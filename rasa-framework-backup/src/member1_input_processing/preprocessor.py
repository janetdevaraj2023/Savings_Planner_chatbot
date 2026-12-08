"""
Input Preprocessor: Light Spell Cleanup, Currency Tagging & Ambiguous Date Detection.
Owner: Member 1 (Input Processing)

Statelessly processes each user message after Member 1's security gate:
- Applies conservative spelling cleanup while preserving financial tokens (50k, lakhs, SIP, FD, SEBI).
- Extracts target amount, current savings, and monthly budget WITH explicit currency tags (INR/USD/EUR).
- Detects ambiguous numeric dates (e.g., 05/06/2027 -> DD/MM/YYYY vs MM/DD/YYYY) without guessing.
"""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Dict, Optional, Tuple

from src.member1_input_processing.auth_security import inspect_and_redact
from src.schemas import AmbiguousDateCandidate, DialogueState, MonetaryEntity, ProcessedInput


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

# Conservative domain-safe typo dictionary (never touches 50k, lakhs, SIP, FD, SEBI, INR, USD)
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

AMOUNT_TOKEN_RE = (
    r"([-+]?\s*(?:₹|rs\.?|inr|\$|usd|€|eur)?\s*[\d,]+(?:\.\d+)?"
    r"\s*(?:k|lakh|lakhs|lac|lacs|m|million|thousand|hundred)?\s*(?:rupees?|inr|dollars?|usd|euros?|eur)?)"
)


class InputProcessor:
    """Member 1's stateless input processing, security, and entity extraction pipeline."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self.reference_date = reference_date

    def _today(self) -> date:
        return self.reference_date or date.today()

    def process(self, raw_text: str, state: Optional[DialogueState] = None) -> ProcessedInput:
        text = (raw_text or "").strip()
        if not text:
            return ProcessedInput(
                raw_text=raw_text,
                cleaned_text="",
                redacted_text="",
                parse_errors=["Empty input received. Please type a message or choose a menu option."],
            )

        # 1. Security & PII Redaction Gate (always runs first!)
        redacted, blocked, block_reason, sec_warnings = inspect_and_redact(text)
        if blocked:
            return ProcessedInput(
                raw_text=raw_text,
                cleaned_text=redacted,
                redacted_text=redacted,
                blocked=True,
                block_reason=block_reason,
                security_warnings=sec_warnings,
            )

        # 2. Light, domain-safe spelling correction
        cleaned, corrections = self._light_spell_clean(redacted)
        lower = cleaned.lower()

        result = ProcessedInput(
            raw_text=raw_text,
            cleaned_text=cleaned,
            redacted_text=redacted,
            security_warnings=sec_warnings,
            spelling_corrections=corrections,
        )

        # 3. Detect invalid non-numeric amount expressions (e.g., "target is abc")
        invalid_amt = re.search(
            r"(?:target|goal|save|savings|current savings|budget)(?:\s+amount)?\s*(?:is|of|=|:)\s*([a-zA-Z]+)\b",
            lower,
        )
        if invalid_amt and invalid_amt.group(1) not in {
            "zero", "none", "nothing", "nil", "no", "inr", "usd", "eur", "rupees", "dollars",
        }:
            result.parse_errors.append(
                f"Invalid numeric value '{invalid_amt.group(1)}' detected for an amount. Please enter a valid number."
            )

        # 4. Extract Goal Name (e.g., "for a laptop", "for an emergency fund")
        goal_match = re.search(
            r"\bfor\s+(?:a|an|my)?\s*([a-zA-Z][a-zA-Z0-9\s]{1,35}?)(?:\s+(?:by|before|in|with|and)\b|[,.!?]|$)",
            cleaned,
            re.IGNORECASE,
        )
        if goal_match:
            candidate = goal_match.group(1).strip()
            if candidate.lower() not in {"me", "now", "this", "it", "the", "example"}:
                result.goal_name = candidate.title()

        # 5. Extract What-If Monthly Budget
        what_if_m = re.search(
            rf"(?:what if|if i (?:can )?(?:only )?save|save only|contribute|monthly budget(?: of| is)?)\s*{AMOUNT_TOKEN_RE}\s*(?:per\s+month|a\s+month|/month|monthly)",
            lower,
        )
        if what_if_m:
            amt, curr = self._parse_amount_and_currency(what_if_m.group(1))
            if amt is not None:
                result.budget_entity = MonetaryEntity(amount=amt, currency=curr, role="monthly_budget")

        # 6. Extract Target Amount + Currency
        if result.budget_entity is None:
            target_patterns = [
                rf"(?:target|goal)(?:\s+amount)?(?:\s+to|\s+is|\s+of|\s*[:=])\s*{AMOUNT_TOKEN_RE}",
                rf"(?:save|reach|need|accumulat\w+)\s+{AMOUNT_TOKEN_RE}(?!\s*(?:per\s+month|a\s+month|/month|monthly))",
            ]
            for pat in target_patterns:
                m = re.search(pat, lower)
                if m:
                    amt, curr = self._parse_amount_and_currency(m.group(1))
                    if amt is not None:
                        result.target_entity = MonetaryEntity(amount=amt, currency=curr, role="target")
                        break

        # 7. Extract Current Savings + Currency
        current_patterns = [
            rf"(?:already have|currently have|current savings(?:\s+are|\s+is|\s+of)?|saved so far(?:\s+is)?|have saved|starting with|i have)\s*{AMOUNT_TOKEN_RE}",
            rf"{AMOUNT_TOKEN_RE}\s*(?:saved|already saved|in savings)",
        ]
        for pat in current_patterns:
            m = re.search(pat, lower)
            if m:
                amt, curr = self._parse_amount_and_currency(m.group(1))
                if amt is not None:
                    result.current_entity = MonetaryEntity(amount=amt, currency=curr, role="current")
                    break

        if result.current_entity is None and re.search(
            r"\b(no savings|zero savings|nothing saved|starting from 0|starting from zero|haven't saved|have 0)\b",
            lower,
        ):
            result.current_entity = MonetaryEntity(amount=0.0, currency="UNKNOWN", role="current")

        # 8. Extract Date OR Flag Ambiguous Numeric Date (DD/MM/YYYY vs MM/DD/YYYY)
        exact_date, ambiguous_cand = self._extract_date_or_ambiguous(lower)
        result.deadline = exact_date
        result.ambiguous_date = ambiguous_cand

        # 9. Standalone amount extraction when replying to a missing-slot prompt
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

    @staticmethod
    def _light_spell_clean(text: str) -> Tuple[str, Dict[str, str]]:
        corrections: Dict[str, str] = {}

        def _replace(match: re.Match) -> str:
            word = match.group(0)
            lw = word.lower()
            if lw in TYPO_CORRECTIONS:
                fixed = TYPO_CORRECTIONS[lw]
                corrections[word] = fixed
                return fixed.capitalize() if word[0].isupper() else fixed
            return word

        cleaned = re.sub(r"\b[A-Za-z]+\b", _replace, text)
        return cleaned, corrections

    @staticmethod
    def _detect_currency(token: str) -> str:
        t = token.lower()
        if "₹" in t or re.search(r"\b(rs\.?|inr|rupees?)\b", t):
            return "INR"
        if "$" in t or re.search(r"\b(usd|dollars?)\b", t):
            return "USD"
        if "€" in t or re.search(r"\b(eur|euros?)\b", t):
            return "EUR"
        return "UNKNOWN"

    def _parse_amount_and_currency(self, token: str) -> Tuple[Optional[float], str]:
        currency = self._detect_currency(token)
        s = token.strip().lower()
        negative = s.startswith("-")
        s = s.lstrip("+-").strip()
        # Strip leading/trailing currency tokens
        s = re.sub(r"^(?:₹|rs\.?|inr|\$|usd|€|eur)\s*", "", s)
        s = re.sub(r"\s*(?:rupees?|inr|dollars?|usd|euros?|eur)$", "", s).strip()

        multiplier = 1.0
        if re.search(r"(?:lakhs?|lacs?)$", s):
            multiplier = 100_000.0
            s = re.sub(r"(?:lakhs?|lacs?)$", "", s).strip()
        elif s.endswith("k"):
            multiplier = 1_000.0
            s = s[:-1].strip()
        elif re.search(r"(?:million|m)$", s):
            multiplier = 1_000_000.0
            s = re.sub(r"(?:million|m)$", "", s).strip()

        s = s.replace(",", "").strip()
        try:
            val = float(s) * multiplier
            return (-val if negative else val), currency
        except ValueError:
            return None, currency

    def _extract_standalone_amount(self, lower: str) -> Optional[MonetaryEntity]:
        scrubbed = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b", "", lower)
        scrubbed = re.sub(r"\b20\d{2}-\d{1,2}(?:-\d{1,2})?\b", "", scrubbed)
        scrubbed = re.sub(
            r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4}\b",
            "",
            scrubbed,
        )
        m = re.search(AMOUNT_TOKEN_RE, scrubbed)
        if m and re.search(r"\d", m.group(1)):
            amt, curr = self._parse_amount_and_currency(m.group(1))
            if amt is not None:
                return MonetaryEntity(amount=amt, currency=curr, role="standalone")
        return None

    def _extract_date_or_ambiguous(
        self, lower: str
    ) -> Tuple[Optional[date], Optional[AmbiguousDateCandidate]]:
        today = self._today()

        # 1. Slash or dash numeric date: XX/YY/YYYY or XX-YY-YYYY
        slash_m = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", lower)
        if slash_m:
            p1, p2, year = int(slash_m.group(1)), int(slash_m.group(2)), int(slash_m.group(3))
            raw_tok = slash_m.group(0)
            if 1 <= p1 <= 12 and 1 <= p2 <= 12 and p1 != p2:
                # Ambiguous! Both DD/MM/YYYY and MM/DD/YYYY are valid dates.
                dmy = date(year, p2, min(p1, calendar.monthrange(year, p2)[1]))
                mdy = date(year, p1, min(p2, calendar.monthrange(year, p1)[1]))
                return None, AmbiguousDateCandidate(raw_token=raw_tok, dmy_date=dmy, mdy_date=mdy)
            elif p1 > 12 and 1 <= p2 <= 12:
                # Unambiguously DD/MM/YYYY
                day = min(p1, calendar.monthrange(year, p2)[1])
                return date(year, p2, day), None
            elif p2 > 12 and 1 <= p1 <= 12:
                # Unambiguously MM/DD/YYYY
                day = min(p2, calendar.monthrange(year, p1)[1])
                return date(year, p1, day), None
            elif p1 == p2 and 1 <= p1 <= 12:
                return date(year, p1, p2), None

        # 2. ISO format: YYYY-MM-DD or YYYY-MM
        iso_m = re.search(r"\b(20\d{2})-(\d{1,2})(?:-(\d{1,2}))?\b", lower)
        if iso_m:
            year, month = int(iso_m.group(1)), int(iso_m.group(2))
            if 1 <= month <= 12:
                day = int(iso_m.group(3)) if iso_m.group(3) else calendar.monthrange(year, month)[1]
                day = min(day, calendar.monthrange(year, month)[1])
                return date(year, month, day), None

        # 3. Month Year: "December 2027", "Jun 2028"
        month_names = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))
        my_m = re.search(rf"\b({month_names})\s+(20\d{{2}})\b", lower)
        if my_m:
            month = MONTH_MAP[my_m.group(1)]
            year = int(my_m.group(2))
            return date(year, month, calendar.monthrange(year, month)[1]), None

        # 4. Relative expressions: "in N months", "in N years", "next year"
        rel_m = re.search(r"\bin\s+(\d+)\s+months?\b", lower)
        if rel_m:
            return self._add_months(today, int(rel_m.group(1))), None

        rel_y = re.search(r"\bin\s+(\d+)\s+years?\b", lower)
        if rel_y:
            return self._add_months(today, int(rel_y.group(1)) * 12), None

        if re.search(r"\bnext\s+year\b", lower):
            return date(today.year + 1, today.month, min(today.day, calendar.monthrange(today.year + 1, today.month)[1])), None

        return None, None

    @staticmethod
    def _add_months(start: date, months: int) -> date:
        total_months = (start.year * 12 + (start.month - 1)) + months
        year = total_months // 12
        month = (total_months % 12) + 1
        day = min(start.day, calendar.monthrange(year, month)[1])
        return date(year, month, day)
