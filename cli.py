"""
Interactive CLI for Group #15 Savings Goal Planner (v2).
Run: python cli.py
"""

from src.member4_rag.pipeline import QUICK_MENU, RasaChatSession


def main() -> None:
    bot = RasaChatSession()

    print("=" * 68)
    print("BITS Pilani WILP | AIMLCZG521 — Group #15 Savings Goal Planner (CLI)")
    print("=" * 68)

    # Member 1: Institutional email authentication gate
    while True:
        try:
            email = input("Enter your @bits-pilani.ac.in email to login: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        ok, msg = bot.login(email)
        print(msg)
        if ok:
            break

    print(f"\nAssistant:\n{bot.greeting()}")
    print(" | ".join(label for label, _ in QUICK_MENU))

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        turn = bot.chat(user_input)
        print(f"\nAssistant:\n{turn.reply}")
        if bot.ended:
            break


if __name__ == "__main__":
    main()
