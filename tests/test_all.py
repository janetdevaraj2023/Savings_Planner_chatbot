"""
Automated Test Suite for Group #15 Savings Goal Planner (Phase I).
Covers all 5 core use cases, 5 negative/edge cases, and Short/Long-Term SQLite Memory.

Run with either:
    pytest -v
    python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.memory.memory_store import SQLiteMemoryStore
from src.rag.pipeline import SavingsGoalBot

REF_DATE = date(2026, 12, 1)


class SavingsGoalPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_memory.db"
        self.bot = SavingsGoalBot(reference_date=REF_DATE, db_path=self.db_path, use_gemini=False)
        ok, _ = self.bot.login("student15@bits-pilani.ac.in", session_id="t1")
        self.assertTrue(ok)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_uc1_complete_goal_setup(self):
        reply = self.bot.chat(
            "I want to save ₹1,20,000 for a laptop by December 2027. I already have ₹20,000 saved.",
            session_id="t1",
        )
        self.assertIn("Laptop", reply)
        self.assertIn("100,000.00", reply)
        self.assertIn("8,333.33/month", reply)
        self.assertIn("Disclaimer", reply)

    def test_uc2_missing_information_slot_filling(self):
        t1 = self.bot.chat("Help me plan to save ₹5,00,000 for an emergency fund.", session_id="t1")
        self.assertIn("500,000", t1)
        self.assertIn("currently have saved", t1.lower())
        t2 = self.bot.chat("I have ₹1,00,000 saved and my deadline is December 2028.", session_id="t1")
        self.assertIn("Emergency Fund", t2)
        self.assertIn("16,666.67/month", t2)

    def test_uc3_mid_chat_correction_and_recalculation(self):
        self.bot.chat("I want to save ₹1,20,000 for a laptop by December 2027. I have ₹20,000 saved.", session_id="t1")
        t2 = self.bot.chat("Actually, change my target to ₹1,50,000 and push the deadline to June 2028.", session_id="t1")
        self.assertEqual(self.bot.get_state("t1").current_savings, 20000.0)
        self.assertIn("7,222.22/month", t2)
        self.assertIn("decrease", t2.lower())

    def test_uc4_what_if_timeline_and_goal_already_met(self):
        self.bot.chat("I want to save ₹1,50,000 for a laptop by June 2028. I have ₹20,000 saved.", session_id="t1")
        t2 = self.bot.chat("What if I can only save ₹5,000 per month?", session_id="t1")
        self.assertIn("What-If Timeline", t2)
        self.assertIn("26 months", t2)

        self.bot.chat("2", session_id="t1")  # Reset
        met = self.bot.chat("I want to save ₹50,000 by next year and I have ₹55,000 saved.", session_id="t1")
        self.assertIn("already met", met.lower())
        self.assertIn("5,000.00", met)

    def test_uc5_rag_investment_guide_query(self):
        reply = self.bot.chat("How does inflation affect my financial goals?", session_id="t1")
        self.assertIn("Investment Planning Guide", reply)
        self.assertIn("inflation", reply.lower())
        self.assertIn("Sources:", reply)

    def test_neg1_auth_and_security_pii_gate(self):
        b = SavingsGoalBot(reference_date=REF_DATE, db_path=self.db_path, use_gemini=False)
        self.assertFalse(b.login("user@gmail.com", session_id="sec")[0])
        self.assertTrue(b.login("m1@bits-pilani.ac.in", session_id="sec")[0])

        stmt = b.chat("Here is my bank statement for review", session_id="sec")
        self.assertIn("not allowed", stmt.lower())

        pii = b.chat("My account 123456789012 has ₹20,000 saved and I want to save ₹1,20,000 by December 2027.", session_id="sec")
        self.assertIn("automatically masked", pii.lower())
        self.assertNotIn("123456789012", b.get_state("sec").history[-2]["text"])

    def test_neg2_currency_mismatch_and_ambiguous_date(self):
        c1 = self.bot.chat("I want to save ₹1,20,000 by December 2027 and I have $500 saved.", session_id="t1")
        self.assertIn("currency mismatch", c1.lower())
        c2 = self.bot.chat("INR", session_id="t1")
        self.assertIn("standardized to **INR**", c2)
        self.assertIn("Savings Plan", c2)

        self.bot.chat("2", session_id="t1")
        d1 = self.bot.chat("I want to save ₹1,20,000 by 05/06/2027 and I have ₹20,000 saved.", session_id="t1")
        self.assertIn("ambiguous date", d1.lower())
        d2 = self.bot.chat("1", session_id="t1")
        self.assertIn("05 June 2027", d2)

    def test_neg3_irrelevant_chat_blocker_three_strikes(self):
        r1 = self.bot.chat("What is the cricket score today?", session_id="t1")
        r2 = self.bot.chat("asdfgh", session_id="t1")
        r3 = self.bot.chat("hi", session_id="t1")
        self.assertIn("rephrase", r1.lower())
        self.assertIn("rephrase", r2.lower())
        self.assertIn("3 off-topic attempts", r3.lower())

    def test_neg4_past_deadline_and_negative_amount(self):
        r1 = self.bot.chat("I want to save ₹50,000 by January 2025. I have ₹10,000 saved.", session_id="t1")
        self.assertIn("past", r1.lower())
        r2 = self.bot.chat("I want to save ₹50,000 by December 2027 and my current savings are -₹10,000.", session_id="t1")
        self.assertIn("cannot be negative", r2.lower())

    def test_memory_short_term_window_and_long_term_sqlite_persistence(self):
        email = "persist@bits-pilani.ac.in"
        b1 = SavingsGoalBot(reference_date=REF_DATE, db_path=self.db_path, use_gemini=False)
        b1.login(email, session_id="s1")
        b1.chat("I want to save ₹1,20,000 for a laptop by December 2027. I have ₹20,000 saved.", session_id="s1")
        for _ in range(6):
            b1.chat("3", session_id="s1")
        self.assertEqual(len(b1.get_state("s1").short_term_memory), 10)  # Bounded sliding window

        # Brand new bot instance restores goal from SQLite long-term memory
        b2 = SavingsGoalBot(reference_date=REF_DATE, db_path=self.db_path, use_gemini=False)
        b2.login(email, session_id="s2", restore_long_term=True)
        status = b2.chat("1", session_id="s2")
        self.assertIn("Laptop", status)
        self.assertIn("120,000.00", status)

        # Reset clears SQLite long-term goal
        b2.chat("2", session_id="s2")
        self.assertIsNone(SQLiteMemoryStore(db_path=self.db_path).load_goal(email))


if __name__ == "__main__":
    unittest.main()
