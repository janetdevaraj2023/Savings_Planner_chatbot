"""
Deterministic Financial Calculation & Validation Engine.
"""

from __future__ import annotations

import calendar
import math
from datetime import date
from typing import List, Optional

from src.schemas import DialogueState, SavingsPlan

SAMPLE_FX_TO_INR = {"INR": 1.0, "USD": 85.0, "EUR": 92.0}
CURRENCY_SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€"}


class SavingsEngine:
    """Validates financial inputs and performs 100% deterministic savings math."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self.reference_date = reference_date

    def _today(self) -> date:
        return self.reference_date or date.today()

    def validate(self, state: DialogueState) -> List[str]:
        errors: List[str] = []
        today = self._today()
        if state.target_amount is not None and state.target_amount <= 0:
            errors.append(f"Target amount must be greater than zero (received {state.target_amount:,.2f}).")
        if state.current_savings is not None and state.current_savings < 0:
            errors.append(f"Current savings cannot be negative (received {state.current_savings:,.2f}).")
        if state.mode == "contribution" and state.deadline is not None and state.deadline <= today:
            errors.append(
                f"The deadline ({state.deadline.strftime('%d %B %Y')}) is in the past or today "
                f"(reference date: {today.strftime('%d %B %Y')}). Please choose a future deadline."
            )
        if state.mode == "timeline" and state.monthly_budget is not None and state.monthly_budget <= 0:
            errors.append("Monthly savings budget must be greater than zero.")
        return errors

    def calculate_plan(self, state: DialogueState) -> SavingsPlan:
        assert state.target_amount is not None and state.current_savings is not None
        today = self._today()
        currency = state.currency or "INR"
        target, current = float(state.target_amount), float(state.current_savings)
        remaining = target - current

        if remaining <= 0:
            return SavingsPlan(
                mode="already_met", goal_name=state.goal_name, currency=currency,
                target_amount=target, current_savings=current, remaining_amount=0.0,
                deadline=state.deadline, surplus_amount=abs(remaining),
            )

        if state.mode == "timeline":
            assert state.monthly_budget is not None and state.monthly_budget > 0
            months_needed = math.ceil(remaining / state.monthly_budget)
            return SavingsPlan(
                mode="timeline", goal_name=state.goal_name, currency=currency,
                target_amount=target, current_savings=current, remaining_amount=remaining,
                deadline=state.deadline, months_remaining=months_needed,
                monthly_contribution=round(state.monthly_budget, 2),
                weekly_contribution=round(state.monthly_budget / 4.3333, 2),
                projected_completion_date=self._add_months(today, months_needed),
            )

        assert state.deadline is not None
        months_rem = self._months_between(today, state.deadline)
        weeks_rem = max((state.deadline - today).days / 7.0, 1.0)
        monthly = round(remaining / months_rem, 2)
        weekly = round(remaining / weeks_rem, 2)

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

    @staticmethod
    def convert_amount(amount: float, from_curr: str, to_curr: str) -> float:
        if from_curr == to_curr or from_curr not in SAMPLE_FX_TO_INR or to_curr not in SAMPLE_FX_TO_INR:
            return amount
        return round((amount * SAMPLE_FX_TO_INR[from_curr]) / SAMPLE_FX_TO_INR[to_curr], 2)

    @staticmethod
    def _months_between(start: date, end: date) -> int:
        months = (end.year - start.year) * 12 + (end.month - start.month)
        return max(months, 1)

    @staticmethod
    def _add_months(start: date, months: int) -> date:
        total = (start.year * 12 + (start.month - 1)) + months
        yr, mo = total // 12, (total % 12) + 1
        return date(yr, mo, min(start.day, calendar.monthrange(yr, mo)[1]))
