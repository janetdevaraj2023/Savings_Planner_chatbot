"""Shared pytest fixtures for Module 1 tests."""

import sys
from pathlib import Path

# Add the repository root so imports such as `from src...` work when pytest
# is launched from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.member1_input_processing.preprocessor import InputProcessor
from src.schemas import DialogueState


@pytest.fixture
def processor():
    """Use a fixed date and disable optional SymSpell for repeatable tests."""
    instance = InputProcessor(reference_date=__import__("datetime").date(2026, 1, 31))
    instance._symspell = None
    return instance


@pytest.fixture
def dialogue_state():
    """DialogueState requires a session_id in the supplied schemas.py."""
    return DialogueState(session_id="pytest-session")
