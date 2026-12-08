"""Unit tests for Module 3's Rasa-independent parsing and plan generation."""

import unittest
from datetime import date

from src.member3_dialogue_engine.rasa_support import (
    SlotValueError,
    calculate_from_slots,
    format_plan,
    parse_amount,
    parse_current_savings,
    parse_deadline,
)


class RasaSupportTests(unittest.TestCase):
    reference_date = date(2026, 12, 1)

    def test_indian_amount_suffixes(self):
        self.assertEqual(parse_amount("₹1.2 lakh"), 120000.0)
        self.assertEqual(parse_amount("5k INR"), 5000.0)
        self.assertEqual(parse_current_savings("zero"), 0.0)

    def test_ambiguous_numeric_date_is_rejected(self):
        with self.assertRaisesRegex(SlotValueError, "ambiguous"):
            parse_deadline("05/06/2027", today=self.reference_date)

    def test_complete_contribution_plan(self):
        plan = calculate_from_slots(
            {
                "goal_name": "laptop",
                "target_amount": 120000,
                "current_savings": 20000,
                "deadline": "December 2027",
                "target_currency": "INR",
                "current_currency": "INR",
            },
            today=self.reference_date,
        )
        self.assertEqual(plan.monthly_contribution, 8333.33)
        response = format_plan(plan)
        self.assertIn("Laptop", response)
        self.assertIn("AI-generated", response)

    def test_currency_values_are_aligned(self):
        plan = calculate_from_slots(
            {
                "target_amount": 120000,
                "current_savings": 500,
                "deadline": "December 2027",
                "target_currency": "INR",
                "current_currency": "USD",
                "selected_currency": "INR",
            },
            today=self.reference_date,
        )
        self.assertEqual(plan.current_savings, 42500.0)

    def test_what_if_timeline(self):
        plan = calculate_from_slots(
            {
                "goal_name": "emergency fund",
                "target_amount": 100000,
                "current_savings": 20000,
                "monthly_budget": 5000,
                "target_currency": "INR",
                "current_currency": "INR",
            },
            today=self.reference_date,
            mode="timeline",
        )
        self.assertEqual(plan.months_remaining, 16)
        self.assertIn("What-if timeline", format_plan(plan))


if __name__ == "__main__":
    unittest.main()
