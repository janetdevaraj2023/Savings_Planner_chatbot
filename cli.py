"""
Interactive Terminal CLI for Group #15 — Savings Goal Planner (Phase I).
Run: python cli.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from src.rag.pipeline import SavingsGoalBot


def main() -> None:
    load_dotenv()
    bot = SavingsGoalBot()
    sid = "cli_user"

    print("=" * 66)
    print("BITS Pilani WILP | AIMLCZG521 — Group #15 Savings Goal Planner")
    print("=" * 66)

    while True:
        email = input("Enter your @bits-pilani.ac.in email to login: ").strip()
        ok, msg = bot.login(email, session_id=sid)
        print(msg)
        if ok:
            break

    print(f"\nAssistant:\n{bot.greeting()}")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        reply = bot.chat(user_input, session_id=sid)
        print(f"\nAssistant:\n{reply}")
        if bot.get_state(sid).session_ended:
            break


if __name__ == "__main__":
    main()
