"""Deterministic financial validation and savings-plan calculations.

This module keeps financial arithmetic separate from conversational AI:
the dialogue manager supplies a validated goal, and this engine calculates
the plan using regular Python math and date operations.
"""

from __future__ import annotations

import calendar
import math
from datetime import date
from typing import List, Optional

from src.schemas import DialogueState, SavingsPlan

# DEMO FLOW:
# 1. GeminiDialogueManager gathers goal values into a DialogueState.
# 2. validate() checks those values and returns errors for the manager to explain.
# 3. calculate_plan() turns a valid state into a SavingsPlan; it does not write
#    conversation text or call Gemini.
# 4. The manager formats the plan for the user and may optionally add a Gemini tip.

# ---------------------------------------------------------------------
# DEMO PART 1 -- Currency display and conversion reference values
# ---------------------------------------------------------------------
# These fixed rates are examples for the demo, not live market exchange rates.
SAMPLE_FX_TO_INR = {"INR": 1.0, "USD": 85.0, "EUR": 92.0}
CURRENCY_SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€"}


# ---------------------------------------------------------------------
# DEMO PART 2 -- Savings calculator setup
# ---------------------------------------------------------------------
class SavingsEngine:
    # Input: DialogueState (goal details). Output: SavingsPlan (calculated result).
    """Validate financial inputs and calculate savings plans deterministically."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        """Store an optional fixed date so calculations can be repeatable in tests."""
        self.reference_date = reference_date

    def _today(self) -> date:
        """Use the configured reference date, or today's date when none was supplied."""
        return self.reference_date or date.today()

    # -----------------------------------------------------------------
    # DEMO PART 3 -- Validate the goal before doing arithmetic
    # -----------------------------------------------------------------
    def validate(self, state: DialogueState) -> List[str]:
        """Return all validation errors found in the goal; an empty list means valid."""
        errors: List[str] = []
        today = self._today()

        # A target must be positive, while already-saved money may be zero but not negative.
        if state.target_amount is not None and state.target_amount <= 0:
            errors.append(f"Target amount must be greater than zero (received {state.target_amount:,.2f}).")
        if state.current_savings is not None and state.current_savings < 0:
            errors.append(f"Current savings cannot be negative (received {state.current_savings:,.2f}).")

        # Contribution mode works backward from a deadline, so that date must still be ahead.
        if state.mode == "contribution" and state.deadline is not None and state.deadline <= today:
            errors.append(
                f"The deadline ({state.deadline.strftime('%d %B %Y')}) is in the past or today "
                f"(reference date: {today.strftime('%d %B %Y')}). Please choose a future deadline."
            )

        # Timeline mode works forward from a fixed monthly budget, which must be positive.
        if state.mode == "timeline" and state.monthly_budget is not None and state.monthly_budget <= 0:
            errors.append("Monthly savings budget must be greater than zero.")
        return errors

    # -----------------------------------------------------------------
    # DEMO PART 4 -- Calculate one of the three plan outcomes
    # -----------------------------------------------------------------
    def calculate_plan(self, state: DialogueState) -> SavingsPlan:
        """Build a plan for a met goal, a fixed-budget timeline, or a target deadline.

        The caller is expected to validate the state and collect required values first.
        """
        assert state.target_amount is not None and state.current_savings is not None
        today = self._today()
        currency = state.currency or "INR"
        target, current = float(state.target_amount), float(state.current_savings)
        # The remaining gap is the amount the plan needs to cover.
        remaining = target - current

        # If current savings meet or exceed the target, no further contribution is needed.
        if remaining <= 0:
            return SavingsPlan(
                mode="already_met", goal_name=state.goal_name, currency=currency,
                target_amount=target, current_savings=current, remaining_amount=0.0,
                deadline=state.deadline, surplus_amount=abs(remaining),
            )

        # Timeline mode answers: "At this monthly budget, when will I reach the target?"
        if state.mode == "timeline":
            assert state.monthly_budget is not None and state.monthly_budget > 0
            # Round up so the final partial month is counted as a full savings month.
            months_needed = math.ceil(remaining / state.monthly_budget)
            # Convert the monthly budget to an approximate weekly equivalent.
            return SavingsPlan(
                mode="timeline", goal_name=state.goal_name, currency=currency,
                target_amount=target, current_savings=current, remaining_amount=remaining,
                deadline=state.deadline, months_remaining=months_needed,
                monthly_contribution=round(state.monthly_budget, 2),
                weekly_contribution=round(state.monthly_budget / 4.3333, 2),
                projected_completion_date=self._add_months(today, months_needed),
            )

        # Contribution mode answers: "How much must I save by this deadline?"
        assert state.deadline is not None
        months_rem = self._months_between(today, state.deadline)
        weeks_rem = max((state.deadline - today).days / 7.0, 1.0)
        # Divide the same remaining gap by the time available at each frequency.
        monthly = round(remaining / months_rem, 2)
        weekly = round(remaining / weeks_rem, 2)

        # Compare with the last same-currency contribution plan, when one exists.
        prev_m, delta = None, None
        if state.last_plan and state.last_plan.mode == "contribution" and state.last_plan.currency == currency:
            prev_m = state.last_plan.monthly_contribution
            delta = round(monthly - prev_m, 2)

        return SavingsPlan(
            mode="contribution", goal_name=state.goal_name, currency=currency,
            target_amount=target, current_savings=current, remaining_amount=remaining,
            deadline=state.deadline, months_remaining=months_rem,
            monthly_contribution=monthly, weekly_contribution=weekly,
            previous_monthly_contribution=prev_m, monthly_delta=delta,
        )

    # -----------------------------------------------------------------
    # DEMO PART 5 -- Convert amounts using fixed INR reference rates
    # -----------------------------------------------------------------
    @staticmethod
    def convert_amount(amount: float, from_curr: str, to_curr: str) -> float:
        """Convert via the INR reference rates; return unchanged for same/unsupported currencies.

        For example, USD to EUR converts USD to INR first, then INR to EUR.
        The rates are fixed demo values and are not fetched from a live service.
        """
        if from_curr == to_curr or from_curr not in SAMPLE_FX_TO_INR or to_curr not in SAMPLE_FX_TO_INR:
            return amount
        return round((amount * SAMPLE_FX_TO_INR[from_curr]) / SAMPLE_FX_TO_INR[to_curr], 2)

    # -----------------------------------------------------------------
    # DEMO PART 6 -- Date calculations used by timeline and contribution plans
    # -----------------------------------------------------------------
    @staticmethod
    def _months_between(start: date, end: date) -> int:
        """Count month boundaries between dates, returning at least one month.

        This intentionally counts calendar-month boundaries rather than fractional months.
        """
        months = (end.year - start.year) * 12 + (end.month - start.month)
        return max(months, 1)

    @staticmethod
    def _add_months(start: date, months: int) -> date:
        """Add calendar months and clamp the day to the destination month's last day.

        For example, adding one month to January 31 lands on the last day of February.
        """
        total = (start.year * 12 + (start.month - 1)) + months
        yr, mo = total // 12, (total % 12) + 1
        return date(yr, mo, min(start.day, calendar.monthrange(yr, mo)[1]))
