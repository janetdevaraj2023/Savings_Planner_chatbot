"""
Shared Data Schemas for Group #15 — Savings Goal Planner (Phase I).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional


class RouteType(str, Enum):
    MENU = "menu"
    GOAL_MATH = "goal_math"
    RAG = "rag"
    BLOCKED_IRRELEVANT = "blocked_irrelevant"
    GIBBERISH = "gibberish"
    SECURITY_BLOCK = "security_block"
    UNKNOWN = "unknown"


class IntentType(str, Enum):
    MENU_STATUS = "menu_status"
    MENU_RESET = "menu_reset"
    MENU_HELP = "menu_help"
    MENU_QUIT = "menu_quit"
    CREATE_GOAL = "create_goal"
    UPDATE_GOAL = "update_goal"
    PROVIDE_INFO = "provide_info"
    WHAT_IF_BUDGET = "what_if_budget"
    CLARIFY_CURRENCY = "clarify_currency"
    CLARIFY_DATE = "clarify_date"
    RAG_QUERY = "rag_query"
    IRRELEVANT = "irrelevant"
    GIBBERISH = "gibberish"
    UNKNOWN = "unknown"


@dataclass
class MonetaryEntity:
    amount: float
    currency: str  # "INR" | "USD" | "EUR" | "UNKNOWN"
    role: str      # "target" | "current" | "monthly_budget" | "standalone"


@dataclass
class AmbiguousDateCandidate:
    raw_token: str
    dmy_date: date
    mdy_date: date


@dataclass
class ProcessedInput:
    """Output of Input Security (Authorization, Security & Input Preprocessing)."""
    raw_text: str
    cleaned_text: str
    redacted_text: str
    blocked: bool = False
    block_reason: Optional[str] = None
    security_warnings: List[str] = field(default_factory=list)
    spelling_corrections: Dict[str, str] = field(default_factory=dict)
    goal_name: Optional[str] = None
    target_entity: Optional[MonetaryEntity] = None
    current_entity: Optional[MonetaryEntity] = None
    budget_entity: Optional[MonetaryEntity] = None
    standalone_entity: Optional[MonetaryEntity] = None
    deadline: Optional[date] = None
    ambiguous_date: Optional[AmbiguousDateCandidate] = None
    parse_errors: List[str] = field(default_factory=list)


@dataclass
class ClassificationResult:
    """Output of Classifier (Intent Classifier & Irrelevant Chat Blocker)."""
    route: RouteType
    intent: IntentType
    confidence: float = 1.0
    strike_count: int = 0
    suggest_end_session: bool = False
    reason: str = ""


@dataclass
class SavingsPlan:
    """Deterministic output of Dialogue & Memory Financial Engine."""
    mode: str  # "contribution" | "timeline" | "already_met"
    goal_name: str
    currency: str
    target_amount: float
    current_savings: float
    remaining_amount: float
    deadline: Optional[date] = None
    months_remaining: int = 0
    monthly_contribution: float = 0.0
    weekly_contribution: float = 0.0
    projected_completion_date: Optional[date] = None
    surplus_amount: float = 0.0
    previous_monthly_contribution: Optional[float] = None
    monthly_delta: Optional[float] = None


@dataclass
class RAGResult:
    """Output of RAG Investment Guide RAG Module."""
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    top_score: float = 0.0


@dataclass
class DialogueState:
    """Session state combining Short-Term Memory (RAM deque) & Long-Term Memory (SQLite)."""
    session_id: str
    user_email: str = ""
    authenticated: bool = False
    goal_name: str = "Savings Goal"
    currency: Optional[str] = None
    target_amount: Optional[float] = None
    current_savings: Optional[float] = None
    deadline: Optional[date] = None
    monthly_budget: Optional[float] = None
    mode: str = "contribution"
    last_plan: Optional[SavingsPlan] = None
    pending_slots: List[str] = field(default_factory=list)
    pending_currency_mismatch: Optional[Dict[str, Any]] = None
    pending_ambiguous_date: Optional[AmbiguousDateCandidate] = None
    irrelevant_strikes: int = 0
    gibberish_strikes: int = 0
    session_ended: bool = False
    turn_count: int = 0
    short_term_memory: deque = field(default_factory=lambda: deque(maxlen=10))
    history: List[Dict[str, Any]] = field(default_factory=list)
