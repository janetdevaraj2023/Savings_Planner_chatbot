# ChatterBot is a Python package for building chatbots 
# that match incoming text to stored conversation examples.


# In our Savings Goal Planner, it runs locally and 
# can offer a fallback reply if a Gemini API call fails or the chatbot doesn’t recognize a message.
# It uses its own SQLite database 
# and returns a reply only when its confidence score is at least 0.5.


"""
ChatterBot Local Fallback Module.

Provides a lightweight local conversational fallback whenever the Gemini API
is unavailable, times out, or raises an error. Uses an isolated SQLite database
so its tables never collide with the application's long-term memory store.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------
# Module-level logger, cached bot instance, and local database location
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)

# Keep the initialized bot in memory so it is not rebuilt for every reply.
_fallback_bot = None
# Remember a failed initialization too, avoiding repeated expensive attempts.
_init_attempted = False

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "chatterbot_fallback.sqlite3"


# ---------------------------------------------------------------------
# Local bot setup
# ---------------------------------------------------------------------
def _get_bot():
    """Lazily initialize ChatterBot once, using its own SQLite database."""
    global _fallback_bot, _init_attempted
    if _fallback_bot is not None:
        return _fallback_bot
    if _init_attempted:
        return None
    _init_attempted = True

    try:
        from chatterbot import ChatBot
        from chatterbot.trainers import ChatterBotCorpusTrainer

        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        db_existed = DEFAULT_DB_PATH.exists()

        # Isolate fallback conversation data from the application's goal memory.
        bot = ChatBot(
            "SavingsGoalFallbackBot",
            read_only=True,
            database_uri=f"sqlite:///{DEFAULT_DB_PATH}",
        )

        # Train only a new database; existing trained data is reused on later runs.
        if not db_existed:
            trainer = ChatterBotCorpusTrainer(bot)
            trainer.train(
                "chatterbot.corpus.english.greetings",
                "chatterbot.corpus.english.conversations",
            )

        _fallback_bot = bot
        return _fallback_bot
    except Exception as exc:
        logger.warning("ChatterBot fallback unavailable: %s", exc)
        return None


# ---------------------------------------------------------------------
# Fallback response selection
# ---------------------------------------------------------------------
def get_fallback_reply(user_message: str, min_confidence: float = 0.5) -> Optional[str]:
    """
    Return a confident local ChatterBot response, or None if no suitable reply exists.

    Returning None lets the caller use its own deterministic response instead.
    """
    text = (user_message or "").strip()
    # Empty input cannot produce a useful local conversational response.
    if not text:
        return None

    bot = _get_bot()
    # If setup failed or the dependency is unavailable, the caller handles the reply.
    if bot is None:
        return None

    try:
        response = bot.get_response(text)
        # Avoid returning weak guesses; None signals the caller to use its own message.
        if getattr(response, "confidence", 0.0) >= min_confidence:
            return str(response)
    except Exception as exc:
        logger.warning("ChatterBot fallback error: %s", exc)
    return None
