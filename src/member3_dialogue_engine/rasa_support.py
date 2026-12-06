"""Pure-Python helpers used by the Module 3 Rasa custom actions.

This module deliberately has no dependency on ``rasa`` or ``rasa-sdk`` so the
parsing and deterministic response generation can be unit tested separately
from the Rasa action server.
"""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Any, Mapping, Optional

from src.member3_dialogue_engine.calculator import CURRENCY_SYMBOLS, SavingsEngine
from src.schemas import DialogueState, SavingsPlan


AI_DISCLAIMER = (
    "_Disclaimer: This response is AI-generated for educational savings planning only "
    "and does not constitute certified financial advice._"
)

AMOUNT_MULTIPLIERS = {
    "": 1.0,
    "k": 1_000.0,
    "thousand": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
}

MONTHS = {
    name.lower(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
}

_CURRENCY_TOKEN = r"(?:₹|\$|€|\b(?:inr|usd|eur|rupees?|dollars?|euros?)\b|\brs\b\.?)"
_AMOUNT_TOKEN = (
    rf"(?:{_CURRENCY_TOKEN}\s*)?[+-]?\s*\d+(?:,\d+)*(?:\.\d+)?"
    rf"(?:\s*(?:thousand|lakhs?|lacs?|million|[km])\b)?"
    rf"(?:\s*{_CURRENCY_TOKEN})?(?!\w|[.,]\d)"
)
_ZERO_SAVINGS = r"(?:zero|none|nothing(?:\s+saved)?|no\s+savings)"
_REPLY_PREFIX = r"(?:(?:it|that)(?:['’]s|\s+is)|make\s+it|about|around)\s+"
_SHORT_AMOUNT = re.compile(rf"(?:{_REPLY_PREFIX})?(?P<amount>{_AMOUNT_TOKEN})", re.IGNORECASE)
_TARGET_AMOUNT = re.compile(
    rf"\b(?:save\s+|(?:target|goal)(?:\s+amount)?\s*(?:is\b|of\b|to\b|[:=])\s*)"
    rf"(?P<amount>{_AMOUNT_TOKEN})",
    re.IGNORECASE,
)
_MONTHLY_QUALIFIER = re.compile(r"\s*(?:per\s+month|a\s+month|/month|monthly)\b", re.IGNORECASE)
_CURRENT_AMOUNT = re.compile(
    rf"\b(?:i\s+(?:already\s+|currently\s+)?have(?:\s+already)?(?:\s+saved)?"
    rf"|(?:have\s+)?already\s+(?:have|saved)|currently\s+have|starting\s+with"
    rf"|current\s+savings\s*(?:are\b|is\b|of\b|[:=]))\s+"
    rf"(?P<amount>{_AMOUNT_TOKEN}|zero\b|nothing\b|no\s+savings\b)",
    re.IGNORECASE,
)
_AMOUNT_ALREADY_SAVED = re.compile(
    rf"(?<![\w.,])(?P<amount>{_AMOUNT_TOKEN})\s+(?:already\s+)?saved\b", re.IGNORECASE
)
_MONTHLY_REPLY = re.compile(
    rf"(?:(?:what\s+if\s+)?i\s+(?:can(?:\s+only)?(?:\s+(?:save|contribute|put\s+aside|do|manage))?"
    rf"|save|contribute|put\s+aside)\s+|(?:my\s+)?monthly\s+budget\s*(?:is\b|[:=])\s*)"
    rf"(?P<amount>{_AMOUNT_TOKEN})(?:\s*(?:per\s+month|a\s+month|/month|monthly))?",
    re.IGNORECASE,
)
_RELATIVE_MONTHS = r"\d{1,4}\s+months?\b"
_RELATIVE_DEADLINE = re.compile(
    rf"\b(?:in\s+{_RELATIVE_MONTHS}(?:\s+from\s+now)?|{_RELATIVE_MONTHS}\s+from\s+now\b)",
    re.IGNORECASE,
)
_RELATIVE_REPLY = re.compile(
    r"(?:in\s+)?(\d{1,4})\s+months?(?:\s+from\s+now)?", re.IGNORECASE
)
_MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))
_ABSOLUTE_DATE = (
    rf"(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{4}}"
    rf"|(?:(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?)?(?:{_MONTH_NAMES})\s+\d{{4}})\b"
)
_DATE_REPLY = re.compile(rf"(?:{_REPLY_PREFIX})?(?P<date>{_ABSOLUTE_DATE})", re.IGNORECASE)
_DATE_PHRASE = re.compile(
    rf"\b(?:(?:by|before|until)\s+|(?:my\s+)?deadline\s*(?:is\b|to\b|[:=])\s*)"
    rf"(?P<date>{_ABSOLUTE_DATE})",
    re.IGNORECASE,
)


class SlotValueError(ValueError):
    """Raised when a Rasa slot value cannot be safely normalized."""


def extract_savings_details(text: str) -> dict[str, str]:
    """Read explicitly worded savings details alongside Rasa's entity mappings."""
    details = {}
    target = _TARGET_AMOUNT.search(text)
    if target and not _MONTHLY_QUALIFIER.match(text, target.end()):
        details["target_amount"] = target.group("amount")
    current = _CURRENT_AMOUNT.search(text) or _AMOUNT_ALREADY_SAVED.search(text)
    if current:
        details["current_savings"] = current.group("amount")
    deadline = _DATE_PHRASE.search(text)
    if deadline:
        details["deadline"] = deadline.group("date")
    elif relative := _RELATIVE_DEADLINE.search(text):
        details["deadline"] = relative.group()
    return details


def extract_form_replies(text: str) -> dict[str, str]:
    """Identify short replies the active form can interpret using its requested slot."""
    text = text.strip().rstrip(".!?;\"'”’").strip()
    replies = {}
    if amount := _SHORT_AMOUNT.fullmatch(text):
        replies.update(dict.fromkeys(("target_amount", "current_savings", "monthly_budget"), amount.group("amount")))
    if target := _TARGET_AMOUNT.fullmatch(text):
        replies["target_amount"] = target.group("amount")
    current = _CURRENT_AMOUNT.fullmatch(text) or _AMOUNT_ALREADY_SAVED.fullmatch(text)
    if current:
        replies["current_savings"] = current.group("amount")
    if monthly := _MONTHLY_REPLY.fullmatch(text):
        replies["monthly_budget"] = monthly.group("amount")
    if re.fullmatch(_ZERO_SAVINGS, text, re.IGNORECASE):
        replies["current_savings"] = text
    if deadline := _DATE_REPLY.fullmatch(text) or _DATE_PHRASE.fullmatch(text):
        replies["deadline"] = deadline.group("date")
    elif _RELATIVE_REPLY.fullmatch(text):
        replies["deadline"] = text
    return replies


def extract_monthly_offer(text: str) -> Optional[str]:
    """Read an affordable monthly amount while leaving generic replies to the form."""
    match = _MONTHLY_REPLY.fullmatch(text.strip().rstrip(".!?;\"'”’").strip())
    return match.group("amount") if match else None


def parse_amount(value: Any, *, allow_zero: bool = False) -> float:
    """Convert common Indian/international amount text to a positive float."""
    if isinstance(value, bool) or value is None:
        raise SlotValueError("Please enter a numeric amount greater than zero.")
    if isinstance(value, (int, float)):
        amount = float(value)
    else:
        text = str(value).strip().lower()
        text = re.sub(_CURRENCY_TOKEN, "", text).strip()
        match = re.fullmatch(
            r"([+-]?\s*[\d,]+(?:\.\d+)?)\s*(k|thousand|lakhs?|lacs?|m|million)?",
            text,
        )
        if not match:
            raise SlotValueError("Please give a numeric amount, such as 20k or 120000 INR.")
        number = float(match.group(1).replace(" ", "").replace(",", ""))
        amount = number * AMOUNT_MULTIPLIERS[match.group(2) or ""]
    if amount < 0 or (amount == 0 and not allow_zero):
        raise SlotValueError("The amount must be greater than zero.")
    return round(amount, 2)


def parse_current_savings(value: Any) -> float:
    """Parse current savings, allowing zero but rejecting negative values."""
    if isinstance(value, str) and value.strip().lower() in {
        "zero", "none", "nothing", "no savings", "nothing saved",
    }:
        return 0.0
    return parse_amount(value, allow_zero=True)


def normalize_currency(value: Any, default: str = "INR") -> str:
    """Normalize currency symbols and names to INR, USD, or EUR."""
    if value is None or not str(value).strip():
        return default
    text = str(value).strip().lower()
    aliases = {
        "₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR",
        "rupee": "INR", "rupees": "INR",
        "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
        "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    }
    if text not in aliases:
        raise SlotValueError("Please choose INR, USD, or EUR.")
    return aliases[text]


def parse_deadline(value: Any, today: Optional[date] = None, *, require_future: bool = True) -> date:
    """Parse safe date formats; ambiguous numeric dates require clarification."""
    reference = today or date.today()
    if isinstance(value, date):
        parsed = value
    else:
        text = str(value or "").strip()
        if not text:
            raise SlotValueError("Please enter a future deadline, such as December 2027.")

        relative = _RELATIVE_REPLY.fullmatch(text)
        numeric = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text)
        if relative:
            months = int(relative.group(1))
            year, month_index = divmod(reference.year * 12 + reference.month - 1 + months, 12)
            month = month_index + 1
            try:
                day = min(reference.day, calendar.monthrange(year, month)[1])
                parsed = date(year, month, day)
            except ValueError as exc:
                raise SlotValueError("That deadline is outside the supported date range.") from exc
        elif numeric:
            first, second, year = map(int, numeric.groups())
            if first <= 12 and second <= 12:
                raise SlotValueError(
                    "That numeric date is ambiguous. Please use a month name, for example 5 June 2027."
                )
            day, month = (first, second) if first > 12 else (second, first)
            try:
                parsed = date(year, month, day)
            except ValueError as exc:
                raise SlotValueError("That deadline is not a valid calendar date.") from exc
        else:
            iso = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
            named = re.fullmatch(
                r"(?:(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?)?([A-Za-z]+)\s+(\d{4})",
                text,
                re.IGNORECASE,
            )
            if iso:
                year, month, day = map(int, iso.groups())
                try:
                    parsed = date(year, month, day)
                except ValueError as exc:
                    raise SlotValueError("That deadline is not a valid calendar date.") from exc
            elif named:
                day_text, month_text, year_text = named.groups()
                month = MONTHS.get(month_text.lower())
                if month is None:
                    raise SlotValueError("I could not recognize that month name.")
                day = int(day_text) if day_text else calendar.monthrange(int(year_text), month)[1]
                try:
                    parsed = date(int(year_text), month, day)
                except ValueError as exc:
                    raise SlotValueError("That deadline is not a valid calendar date.") from exc
            else:
                raise SlotValueError(
                    "I could not read that deadline. Try 'in 7 months' or a date such as December 2027."
                )

    if require_future and parsed <= reference:
        raise SlotValueError(
            f"The deadline must be after {reference.strftime('%d %B %Y')}."
        )
    return parsed


def build_state(
    slots: Mapping[str, Any],
    *,
    today: Optional[date] = None,
    mode: str = "contribution",
) -> DialogueState:
    """Create the existing Module 3 state object from normalized Rasa slots."""
    target_currency = normalize_currency(slots.get("target_currency"), "INR")
    current_currency = normalize_currency(slots.get("current_currency"), target_currency)
    selected_currency = normalize_currency(slots.get("selected_currency"), target_currency)

    target = parse_amount(slots.get("target_amount"))
    current = parse_current_savings(slots.get("current_savings"))
    if target_currency != selected_currency:
        target = SavingsEngine.convert_amount(target, target_currency, selected_currency)
    if current_currency != selected_currency:
        current = SavingsEngine.convert_amount(current, current_currency, selected_currency)

    deadline = None
    if slots.get("deadline"):
        try:
            deadline = parse_deadline(slots["deadline"], today=today, require_future=mode != "timeline")
        except SlotValueError:
            if mode != "timeline":
                raise

    monthly_budget = None
    if mode == "timeline":
        monthly_budget = parse_amount(slots.get("monthly_budget"))
        monthly_currency = normalize_currency(slots.get("monthly_currency"), selected_currency)
        if monthly_currency != selected_currency:
            monthly_budget = SavingsEngine.convert_amount(
                monthly_budget, monthly_currency, selected_currency
            )

    return DialogueState(
        session_id="rasa",
        goal_name=str(slots.get("goal_name") or "Savings Goal").strip().title(),
        currency=selected_currency,
        target_amount=target,
        current_savings=current,
        deadline=deadline,
        monthly_budget=monthly_budget,
        mode=mode,
    )


def calculate_from_slots(
    slots: Mapping[str, Any],
    *,
    today: Optional[date] = None,
    mode: str = "contribution",
) -> SavingsPlan:
    """Validate Rasa slots and run the existing deterministic savings engine."""
    state = build_state(slots, today=today, mode=mode)
    engine = SavingsEngine(reference_date=today)
    errors = engine.validate(state)
    if errors:
        raise SlotValueError(" ".join(errors))
    return engine.calculate_plan(state)


def format_plan(plan: SavingsPlan) -> str:
    """Generate the user-facing plan text used by Rasa custom actions."""
    symbol = CURRENCY_SYMBOLS.get(plan.currency, plan.currency + " ")
    if plan.mode == "already_met":
        return (
            f"Great news! Your **{plan.goal_name}** goal of "
            f"{symbol}{plan.target_amount:,.2f} is already met.\n"
            f"- Current savings: {symbol}{plan.current_savings:,.2f}\n"
            f"- Surplus: {symbol}{plan.surplus_amount:,.2f}\n\n{AI_DISCLAIMER}"
        )
    if plan.mode == "timeline":
        completion = (
            plan.projected_completion_date.strftime("%B %Y")
            if plan.projected_completion_date else "N/A"
        )
        period = "month" if plan.months_remaining == 1 else "months"
        comparison = ""
        if plan.deadline and plan.projected_completion_date:
            timing = "after" if plan.projected_completion_date > plan.deadline else "on or before"
            comparison = (
                f"\nYou’d reach your goal {timing} your original deadline of "
                f"**{plan.deadline.strftime('%d %B %Y')}**.\n"
            )
        return (
            f"**What-if timeline: {plan.goal_name} ({plan.currency})**\n"
            f"- Remaining gap: {symbol}{plan.remaining_amount:,.2f}\n"
            f"- Monthly savings: {symbol}{plan.monthly_contribution:,.2f}\n"
            f"- Time required: {plan.months_remaining} {period}\n"
            f"- Projected completion: **{completion}**\n"
            f"{comparison}\n{AI_DISCLAIMER}"
        )
    deadline = plan.deadline.strftime("%d %B %Y") if plan.deadline else "N/A"
    return (
        f"**Savings plan: {plan.goal_name} ({plan.currency})**\n"
        f"- Target amount: {symbol}{plan.target_amount:,.2f}\n"
        f"- Current savings: {symbol}{plan.current_savings:,.2f}\n"
        f"- Remaining gap: {symbol}{plan.remaining_amount:,.2f}\n"
        f"- Deadline: {deadline} ({plan.months_remaining} months remaining)\n"
        f"- Required monthly contribution: **{symbol}{plan.monthly_contribution:,.2f}/month**\n"
        f"- Equivalent weekly contribution: **{symbol}{plan.weekly_contribution:,.2f}/week**\n\n"
        f"{AI_DISCLAIMER}"
    )
