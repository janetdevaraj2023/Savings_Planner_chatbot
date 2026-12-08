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

logger = logging.getLogger(__name__)

_fallback_bot = None
_init_attempted = False

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "chatterbot_fallback.sqlite3"


def _get_bot():
    """Lazily initialize and train the ChatterBot instance once."""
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

        bot = ChatBot(
            "SavingsGoalFallbackBot",
            read_only=True,
            database_uri=f"sqlite:///{DEFAULT_DB_PATH}",
        )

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


def get_fallback_reply(user_message: str, min_confidence: float = 0.5) -> Optional[str]:
    """
    Return a ChatterBot response if available and above confidence threshold,
    otherwise return None so the caller can use its standard deterministic message.
    """
    text = (user_message or "").strip()
    if not text:
        return None

    bot = _get_bot()
    if bot is None:
        return None

    try:
        response = bot.get_response(text)
        if getattr(response, "confidence", 0.0) >= min_confidence:
            return str(response)
    except Exception as exc:
        logger.warning("ChatterBot fallback error: %s", exc)
    return None
