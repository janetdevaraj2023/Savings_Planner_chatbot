"""
End-to-End Orchestrator wiring all 4 Team Member Modules.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional, Tuple

from src.input_security.auth_security import authenticate_user
from src.input_security.preprocessor import InputProcessor
from src.classifier.router import IntentClassifierRouter
from src.dialogue_manager.gemini_dialogue import GeminiDialogueManager
from src.memory.memory_store import SQLiteMemoryStore
from src.rag.retriever import InvestmentGuideRAG
from src.schemas import DialogueState, RouteType


class SavingsGoalBot:
    """Complete 4-module Conversational AI application for Group #15."""

    def __init__(
        self,
        reference_date: Optional[date] = None,
        db_path: Optional[Path] = None,
        use_gemini: Optional[bool] = None,
    ) -> None:
        self.memory_store = SQLiteMemoryStore(db_path=db_path)
        self.input_processor = InputProcessor(reference_date=reference_date)
        self.classifier = IntentClassifierRouter()
        self.dialogue_manager = GeminiDialogueManager(
            reference_date=reference_date,
            memory_store=self.memory_store,
            use_gemini=use_gemini,
        )
        self.rag = InvestmentGuideRAG()
        self._last_restored_goal = None

    def login(self, email: str, session_id: str = "default", restore_long_term: bool = True) -> Tuple[bool, str]:
        ok, msg = authenticate_user(email)
        if ok:
            state = self.dialogue_manager.get_state(session_id)
            state.authenticated = True
            state.user_email = email.strip().lower()
            self._last_restored_goal = (
                self.dialogue_manager.hydrate_from_long_term(session_id, state.user_email)
                if restore_long_term else None
            )
        return ok, msg

    def greeting(self) -> str:
        return self.dialogue_manager.greeting_message(self._last_restored_goal)

    def chat(self, user_message: str, session_id: str = "default") -> str:
        try:
            state = self.dialogue_manager.get_state(session_id)
            if not state.authenticated:
                return "🔒 Please sign in with your **@bits-pilani.ac.in** email address first."
            if state.session_ended:
                return "This session has ended. Type **2 (Reset)** to start a new savings plan."

            processed = self.input_processor.process(user_message, state=state)
            classification = self.classifier.classify(processed, state=state)

            if classification.route == RouteType.RAG:
                state.turn_count += 1
                u_entry = {"role": "user", "text": processed.redacted_text, "route": "rag", "intent": "rag_query"}
                state.history.append(u_entry)
                state.short_term_memory.append(u_entry)
                self.memory_store.log_message(state.user_email, session_id, "user", processed.redacted_text, "rag_query")

                reply = self.rag.retrieve(processed.cleaned_text).answer
                if processed.security_warnings:
                    reply = "\n".join(f"🛡️ {w}" for w in processed.security_warnings) + f"\n\n{reply}"

                a_entry = {"role": "assistant", "text": reply}
                state.history.append(a_entry)
                state.short_term_memory.append(a_entry)
                self.memory_store.log_message(state.user_email, session_id, "assistant", reply)
                return reply

            return self.dialogue_manager.handle_turn(session_id, processed, classification)

        except Exception as exc:
            return f"An unexpected error occurred ({type(exc).__name__}). Please rephrase or type **2 (Reset)**."

    def get_state(self, session_id: str = "default") -> DialogueState:
        return self.dialogue_manager.get_state(session_id)
