# DEMO MAP — how this file fits into the full message flow:
# 1. InputProcessor and IntentClassifierRouter (outside this file) clean/extract
#    the message and decide its route.
# 2. This manager receives their ProcessedInput and ClassificationResult, then
#    manages session state, follow-up questions, menu actions, and responses.
# 3. SavingsEngine validates the goal and calculates all plan numbers.
# 4. Gemini is optional and only adds a short tip; it does not classify input
#    or calculate/change the savings numbers.


"""
Dialogue Manager powered by Google Gemini API (google-genai SDK) with
Deterministic Fallback, Short-Term Memory (deque) & Long-Term Memory (SQLite).
"""

from __future__ import annotations

import os
import re
from datetime import date
from typing import Dict, List, Optional

from src.dialogue_manager.calculator import CURRENCY_SYMBOLS, SavingsEngine
from src.memory.memory_store import SQLiteMemoryStore
from src.dialogue_manager.fallback_bot import get_fallback_reply
from src.schemas import (
    ClassificationResult,
    DialogueState,
    IntentType,
    ProcessedInput,
    RouteType,
    SavingsPlan,
)

# ---------------------------------------------------------------------
# Shared response text
# ---------------------------------------------------------------------
AI_DISCLAIMER = (
    "_Disclaimer: This response is AI-generated for educational savings planning only "
    "and does not constitute certified financial advice._"
)

MENU_TEXT = (
    "**Quick Menu** (type a number or keyword):\n"
    "1. **Status** — View your current savings goal\n"
    "2. **Reset** — Clear session & saved goal\n"
    "3. **Help** — See example prompts\n"
    "4. **Quit** — End session"
)


# ---------------------------------------------------------------------
# DEMO PART 1 — Session setup, memory restore, and greeting
# ---------------------------------------------------------------------
class GeminiDialogueManager:
    """
    Manages multi-turn dialogue state, short-term/long-term memory, and uses
    Google Gemini (gemini-2.5-flash) to polish conversational responses while
    keeping all financial math strictly deterministic.
    """

    def __init__(
        self,
        reference_date: Optional[date] = None,
        memory_store: Optional[SQLiteMemoryStore] = None,
        use_gemini: Optional[bool] = None,
    ) -> None:
        """Set up session handling, deterministic calculations, memory, and optional Gemini."""
        self._sessions: Dict[str, DialogueState] = {}
        self.engine = SavingsEngine(reference_date=reference_date)
        self.memory_store = memory_store or SQLiteMemoryStore()
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self._client = None

        # Gemini is optional: the app can still plan goals using deterministic logic.
        env_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        want_gemini = bool(env_key and env_key != "your_gemini_api_key_here") if use_gemini is None else use_gemini
        if want_gemini and env_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=env_key)
            except Exception:
                self._client = None

    @property
    def gemini_active(self) -> bool:
        """Indicate whether the optional Gemini client initialized successfully."""
        return self._client is not None

    def get_state(self, session_id: str) -> DialogueState:
        """Return the existing state for a session, creating it on first use."""
        if session_id not in self._sessions:
            self._sessions[session_id] = DialogueState(session_id=session_id)
        return self._sessions[session_id]

    def hydrate_from_long_term(self, session_id: str, user_email: str) -> Optional[Dict[str, object]]:
        """Restore returning user's saved goal & recent short-term window from SQLite."""
        state = self.get_state(session_id)
        saved = self.memory_store.load_goal(user_email)
        # Restore only fields that were actually saved, preserving defaults for missing data.
        if saved:
            if saved.get("goal_name"):
                state.goal_name = str(saved["goal_name"])
            if saved.get("currency"):
                state.currency = str(saved["currency"])
            if saved.get("target_amount") is not None:
                state.target_amount = float(saved["target_amount"])
            if saved.get("current_savings") is not None:
                state.current_savings = float(saved["current_savings"])
            if saved.get("deadline") is not None:
                state.deadline = saved["deadline"]
            if saved.get("monthly_budget") is not None:
                state.monthly_budget = float(saved["monthly_budget"])
            if saved.get("mode"):
                state.mode = str(saved["mode"])

        recent = self.memory_store.get_recent_messages(user_email, limit=10)
        state.short_term_memory.clear()
        # Rebuild the in-memory conversation window from the latest persisted messages.
        for row in recent:
            state.short_term_memory.append({"role": row["role"], "text": row["message"], "intent": row.get("intent", "")})
        return saved

    def greeting_message(self, returning_goal: Optional[Dict[str, object]] = None) -> str:
        """Build the welcome and menu text, optionally acknowledging a restored goal."""
        welcome_back = ""
        # Add a personalized note only when a saved goal has a target amount.
        if returning_goal and returning_goal.get("target_amount") is not None:
            sym = CURRENCY_SYMBOLS.get(str(returning_goal.get("currency") or "INR"), "₹")
            welcome_back = (
                f"\n\n💾 **Welcome back!** I restored your saved goal (**{returning_goal.get('goal_name', 'Savings Goal')}**: "
                f"Target {sym}{float(returning_goal['target_amount']):,.2f}) from long-term memory. "
                "Type **1 (Status)** to view it, update any detail, or type **2 (Reset)** to start fresh."
            )
        return (
            "Hello! I am the **Group #15 Savings Goal Planner**, here to help you calculate "
            "regular savings contributions and answer investment-planning questions."
            f"{welcome_back}\n\n{MENU_TEXT}\n\n{AI_DISCLAIMER}"
        )

    # -----------------------------------------------------------------
    # DEMO PART 2 — Consume upstream processing and handle one user turn
    # -----------------------------------------------------------------
    def handle_turn(
        self,
        session_id: str,
        processed: ProcessedInput,
        classification: ClassificationResult,
    ) -> str:
        """Handle one classified turn and return the appropriate user-facing reply."""
        # This method receives already-processed and already-classified input;
        # raw text cleaning and intent prediction happen upstream in the pipeline.
        state = self.get_state(session_id)
        state.turn_count += 1
        # Store only redacted text in conversation history and persistent memory.
        user_entry = {
            "role": "user", "text": processed.redacted_text,
            "route": classification.route.value, "intent": classification.intent.value,
        }
        state.history.append(user_entry)
        state.short_term_memory.append(user_entry)
        if state.user_email:
            self.memory_store.log_message(state.user_email, session_id, "user", processed.redacted_text, classification.intent.value)

        notes = list(processed.security_warnings)

        # Dispatch the route selected upstream. RAG questions are handled by the
        # outer pipeline; this method handles menu, blocked, unclear, and goal turns.
        if classification.route == RouteType.SECURITY_BLOCK:
            return self._record(state, f"🔒 {classification.reason}\n\n{AI_DISCLAIMER}")

        if classification.route == RouteType.MENU:
            reply = self._handle_menu(state, classification.intent)
            state = self.get_state(session_id)
            return self._record(state, reply)

        if classification.route in {RouteType.BLOCKED_IRRELEVANT, RouteType.GIBBERISH}:
            if classification.suggest_end_session:
                reply = (
                    "It looks like we haven't started a savings plan after 3 off-topic attempts. "
                    "Please pick an option below or type **4 (Quit)** to end the session.\n\n"
                    f"{MENU_TEXT}"
                )
            else:
                reply = (
                    "I can only help with **savings goal planning** and **investment guide questions**. "
                    "Could you rephrase? For example: *'Save ₹1,20,000 for a laptop by December 2027, I have ₹20,000 saved.'*"
                )
            return self._record(state, reply)

        if classification.route == RouteType.UNKNOWN:
            cb_reply = get_fallback_reply(processed.cleaned_text)
            if cb_reply:
                return self._record(
                    state,
                    f"{cb_reply}\n\n*(Tip: You can also tell me a savings goal or type **3 (Help)** for examples.)*",
                )
            return self._record(state, "I couldn't understand, can you rephrase? Type **3 (Help)** for examples.")

        # Parsing failures and clarification replies need specialized handling before
        # normal goal fields are merged into state.
        if processed.parse_errors:
            return self._record(state, self._attach_notes(notes, "I couldn't process that input: " + " ".join(processed.parse_errors)))

        if classification.intent == IntentType.CLARIFY_CURRENCY:
            reply = self._resolve_currency(state, processed.cleaned_text)
            return self._record(state, self._attach_notes(notes, reply))

        if classification.intent == IntentType.CLARIFY_DATE:
            reply = self._resolve_date(state, processed.cleaned_text)
            return self._record(state, self._attach_notes(notes, reply))

        reply = self._process_goal_math(state, processed, classification)
        return self._record(state, self._attach_notes(notes, reply))

    # -----------------------------------------------------------------
    # DEMO PART 3 — Optional Gemini tip (not classification or calculation)
    # -----------------------------------------------------------------
    def _polish_with_gemini(self, state: DialogueState, deterministic_reply: str) -> str:
        """
        Optionally uses Google Gemini API (gemini-2.5-flash) to add a brief,
        context-aware coaching tip while keeping deterministic numbers exact.
        """
        if not self._client:
            return deterministic_reply
        try:
            # Give Gemini brief recent context and the exact plan, not responsibility
            # for calculating it; the prompt explicitly forbids changing its numbers.
            recent_ctx = "\n".join(f"{m['role']}: {m['text'][:160]}" for m in list(state.short_term_memory)[-4:])
            prompt = (
                "You are a concise, polite Savings Goal Planner assistant. "
                "Given the recent conversation and the exact deterministic savings plan below, "
                "add ONE short, practical encouragement or next-step sentence (max 25 words). "
                "Do NOT change or recalculate any numbers.\n\n"
                f"Recent conversation:\n{recent_ctx}\n\nPlan:\n{deterministic_reply}"
            )
            resp = self._client.models.generate_content(model=self.model_name, contents=prompt)
            tip = (resp.text or "").strip()
            if tip:
                return f"{deterministic_reply}\n\n💡 **Gemini Tip:** {tip}"
        except Exception as exc:
            # If Gemini fails, try the local bot for a tip, then keep the exact plan.
            print(f"[Gemini API Fallback] Error: {exc}")
            cb_reply = get_fallback_reply(deterministic_reply[:200])
            if cb_reply:
                return f"{deterministic_reply}\n\n💬 **Local Fallback Tip:** {cb_reply}"
        return deterministic_reply

    # -----------------------------------------------------------------
    # DEMO PART 4 — Menu actions
    # -----------------------------------------------------------------
    def _handle_menu(self, state: DialogueState, intent: IntentType) -> str:
        """Run the selected menu action against the current session."""
        if intent == IntentType.MENU_STATUS:
            sym = CURRENCY_SYMBOLS.get(state.currency or "INR", "₹")
            t_str = f"{sym}{state.target_amount:,.2f}" if state.target_amount is not None else "Not set"
            c_str = f"{sym}{state.current_savings:,.2f}" if state.current_savings is not None else "Not set"
            d_str = state.deadline.strftime("%d %B %Y") if state.deadline else "Not set"
            return (
                f"**Current Session Status**\n"
                f"- Goal: {state.goal_name}\n"
                f"- Currency: {state.currency or 'Not set'}\n"
                f"- Target Amount: {t_str}\n"
                f"- Current Savings: {c_str}\n"
                f"- Deadline: {d_str}\n"
                f"- Short-Term Memory: {len(state.short_term_memory)}/10 messages | Turns: {state.turn_count}"
            )
        if intent == IntentType.MENU_RESET:
            # Keep login status, but replace goal/session data and clear its saved goal.
            email, auth = state.user_email, state.authenticated
            self._sessions[state.session_id] = DialogueState(session_id=state.session_id, user_email=email, authenticated=auth)
            if email:
                self.memory_store.clear_goal(email)
            return "Your session and saved goal have been reset. Tell me your new target, current savings, and deadline to start."
        if intent == IntentType.MENU_HELP:
            return (
                "**Examples:**\n"
                "- *'I want to save ₹1,20,000 for a laptop by December 2027. I have ₹20,000 saved.'*\n"
                "- *'Change my target to ₹1,50,000 and push the deadline to June 2028.'*\n"
                "- *'What if I can only save ₹5,000 per month?'*\n"
                "- *'How does inflation affect my financial goals?'*\n\n"
                f"{MENU_TEXT}"
            )
        if intent == IntentType.MENU_QUIT:
            state.session_ended = True
            return "Thank you for using the Group #15 Savings Goal Planner. Goodbye!"
        return MENU_TEXT

    # -----------------------------------------------------------------
    # DEMO PART 5 — Merge goal details and handle follow-up choices
    # -----------------------------------------------------------------
    def _process_goal_math(self, state: DialogueState, processed: ProcessedInput, classification: ClassificationResult) -> str:
        """Merge extracted goal details into state, then ask, clarify, or calculate."""
        if processed.goal_name:
            state.goal_name = processed.goal_name

        # Resolve mixed currencies before updating amounts, so the user chooses
        # one consistent currency for this plan.
        mismatch = self._check_currency_mismatch(state, processed)
        if mismatch is not None:
            state.pending_currency_mismatch = mismatch
            c1, c2 = mismatch["existing_currency"], mismatch["new_currency"]
            return (
                f"⚠️ **Currency Mismatch Detected:** You used both **{c1}** and **{c2}**.\n"
                f"Which single currency should we use? Reply **'{c1}'** or **'{c2}'**."
            )

        # Parsed entities have semantic roles, so update the matching goal fields.
        if processed.target_entity is not None:
            state.target_amount = processed.target_entity.amount
            if processed.target_entity.currency != "UNKNOWN":
                state.currency = processed.target_entity.currency
        if processed.current_entity is not None:
            state.current_savings = processed.current_entity.amount
            if processed.current_entity.currency != "UNKNOWN":
                state.currency = processed.current_entity.currency
        if processed.budget_entity is not None:
            state.mode = "timeline"
            state.monthly_budget = processed.budget_entity.amount
            if processed.budget_entity.currency != "UNKNOWN":
                state.currency = processed.budget_entity.currency
        if processed.standalone_entity is not None and state.pending_slots:
            # A bare amount is assigned to whichever field the last question requested.
            if "current_savings" in state.pending_slots and state.current_savings is None:
                state.current_savings = processed.standalone_entity.amount
            elif "target_amount" in state.pending_slots and state.target_amount is None:
                state.target_amount = processed.standalone_entity.amount
            if processed.standalone_entity.currency != "UNKNOWN" and state.currency is None:
                state.currency = processed.standalone_entity.currency

        if state.currency is None:
            state.currency = "INR"

        # Ask the user to disambiguate before accepting a possibly wrong deadline.
        if processed.ambiguous_date is not None:
            state.pending_ambiguous_date = processed.ambiguous_date
            c = processed.ambiguous_date
            return (
                f"⚠️ **Ambiguous Date (`{c.raw_token}`):** Did you mean:\n"
                f"1. **{c.dmy_date.strftime('%d %B %Y')}** (DD/MM/YYYY)\n"
                f"2. **{c.mdy_date.strftime('%d %B %Y')}** (MM/DD/YYYY)\n\n"
                "Reply **1 (DD/MM)** or **2 (MM/DD)**."
            )

        if processed.deadline is not None:
            state.deadline = processed.deadline
            if classification.intent != IntentType.WHAT_IF_BUDGET:
                state.mode = "contribution"

        return self._evaluate_and_respond(state)

    def _check_currency_mismatch(self, state: DialogueState, processed: ProcessedInput) -> Optional[Dict[str, object]]:
        """Return the conflicting currencies and parsed values when conversion is needed."""
        # Ignore entities without an explicit currency; they do not prove a mismatch.
        ents = [e for e in (processed.target_entity, processed.current_entity, processed.budget_entity, processed.standalone_entity) if e and e.currency != "UNKNOWN"]
        if not ents:
            return None
        distinct = list(dict.fromkeys(e.currency for e in ents))
        # First check conflicts within this message, then against the saved goal currency.
        if len(distinct) >= 2:
            return {"existing_currency": distinct[0], "new_currency": distinct[1], "target_entity": processed.target_entity, "current_entity": processed.current_entity, "deadline": processed.deadline}
        if state.currency is not None and state.currency != distinct[0]:
            return {"existing_currency": state.currency, "new_currency": distinct[0], "target_entity": processed.target_entity, "current_entity": processed.current_entity, "deadline": processed.deadline}
        return None

    def _resolve_currency(self, state: DialogueState, text: str) -> str:
        """Apply the user's currency choice and convert saved and newly parsed amounts."""
        low = text.lower()
        # Accept the supported currency codes, names, and symbols in the clarification.
        chosen = "INR" if re.search(r"\b(inr|rupees?|₹)\b", low) else ("USD" if re.search(r"\b(usd|dollars?|\$)\b", low) else ("EUR" if re.search(r"\b(eur|euros?|€)\b", low) else None))
        if not chosen:
            return "Please reply with **INR**, **USD**, or **EUR**."
        mm = state.pending_currency_mismatch or {}
        old = state.currency or mm.get("existing_currency", "INR")
        # Convert existing values from the old goal currency before applying any
        # newly parsed values stored with the pending mismatch.
        if state.target_amount is not None and old != chosen:
            state.target_amount = self.engine.convert_amount(state.target_amount, str(old), chosen)
        if state.current_savings is not None and old != chosen:
            state.current_savings = self.engine.convert_amount(state.current_savings, str(old), chosen)
        if mm.get("target_entity") is not None:
            te = mm["target_entity"]
            state.target_amount = self.engine.convert_amount(te.amount, te.currency, chosen)
        if mm.get("current_entity") is not None:
            ce = mm["current_entity"]
            state.current_savings = self.engine.convert_amount(ce.amount, ce.currency, chosen)
        if mm.get("deadline") is not None:
            state.deadline = mm["deadline"]
        state.currency = chosen
        state.pending_currency_mismatch = None
        return f"Currency standardized to **{chosen}**.\n\n" + self._evaluate_and_respond(state)

    def _resolve_date(self, state: DialogueState, text: str) -> str:
        """Use the user's selection to resolve a date that has two possible formats."""
        cand = state.pending_ambiguous_date
        assert cand is not None
        low = text.lower()
        # Accept either the numbered option, its format label, or a month name.
        if re.search(r"\b(1|dd/mm|dmy|first)\b", low) or cand.dmy_date.strftime("%B").lower() in low:
            state.deadline, fmt = cand.dmy_date, "DD/MM/YYYY"
        elif re.search(r"\b(2|mm/dd|mdy|second)\b", low) or cand.mdy_date.strftime("%B").lower() in low:
            state.deadline, fmt = cand.mdy_date, "MM/DD/YYYY"
        else:
            return "Please reply **1 (DD/MM/YYYY)** or **2 (MM/DD/YYYY)**."
        state.pending_ambiguous_date = None
        return f"Confirmed deadline: **{state.deadline.strftime('%d %B %Y')}** ({fmt}).\n\n" + self._evaluate_and_respond(state)

    # -----------------------------------------------------------------
    # DEMO PART 6 — Check required fields, validate, and calculate
    # -----------------------------------------------------------------
    def _evaluate_and_respond(self, state: DialogueState) -> str:
        """Check required goal fields, validate them, and produce a savings plan if ready."""
        missing = []
        if state.target_amount is None:
            missing.append("target_amount")
        if state.current_savings is None:
            missing.append("current_savings")
        if state.mode == "contribution" and state.deadline is None:
            missing.append("deadline")
        if state.mode == "timeline" and state.monthly_budget is None:
            missing.append("monthly_budget")
        state.pending_slots = missing
        # Ask for missing values first; the calculator expects the required inputs.
        if missing:
            return self._clarification_prompt(state, missing)

        errs = self.engine.validate(state)
        if errs:
            today = self.engine._today()
            # Clear invalid values so the next user message can replace them cleanly.
            if state.target_amount is not None and state.target_amount <= 0:
                state.target_amount = None
            if state.current_savings is not None and state.current_savings < 0:
                state.current_savings = None
            if state.deadline is not None and state.deadline <= today:
                state.deadline = None
            return "Please correct the following:\n" + "\n".join(f"- {e}" for e in errs)

        # All numbers come from the deterministic engine; Gemini only adds optional wording.
        plan = self.engine.calculate_plan(state)
        state.last_plan = plan
        return self._polish_with_gemini(state, self._format_plan(plan))

    @staticmethod
    def _clarification_prompt(state: DialogueState, missing: List[str]) -> str:
        """Summarize known values and ask for the goal details that are still missing."""
        sym = CURRENCY_SYMBOLS.get(state.currency or "INR", "₹")
        known = []
        # Confirm already-known details so the user can see what has been captured.
        if state.target_amount is not None:
            known.append(f"a target of {sym}{state.target_amount:,.0f}")
        if state.current_savings is not None:
            known.append(f"{sym}{state.current_savings:,.0f} already saved")
        if state.deadline is not None:
            known.append(f"a deadline of {state.deadline.strftime('%B %Y')}")
        prefix = f"Got it — I've noted {', '.join(known)}. " if known else ""
        qmap = {
            "target_amount": "what is your target savings amount",
            "current_savings": "how much do you currently have saved",
            "deadline": "what is your target deadline (e.g., December 2027)",
            "monthly_budget": "how much can you save per month",
        }
        # Build a natural-language request from the fields still missing.
        qs = [qmap[m] for m in missing]
        return f"{prefix}Could you tell me {' and '.join(qs)}?"

    # -----------------------------------------------------------------
    # DEMO PART 7 — Format the plan and record the conversation
    # -----------------------------------------------------------------
    @staticmethod
    def _format_plan(plan: SavingsPlan) -> str:
        """Format each supported plan type as a readable response with its disclaimer."""
        sym = CURRENCY_SYMBOLS.get(plan.currency, "₹")
        # Each mode has different useful output: surplus, projected timeline, or contributions.
        if plan.mode == "already_met":
            return (
                f"Great news! Your **{plan.goal_name}** goal of {sym}{plan.target_amount:,.2f} is already met.\n"
                f"- Current Savings: {sym}{plan.current_savings:,.2f}\n"
                f"- Surplus: {sym}{plan.surplus_amount:,.2f}\n"
                f"- Required Contribution: {sym}0.00\n\n{AI_DISCLAIMER}"
            )
        if plan.mode == "timeline":
            proj = plan.projected_completion_date.strftime("%B %Y") if plan.projected_completion_date else "N/A"
            comp = ""
            if plan.deadline and plan.projected_completion_date:
                comp = (
                    f"\n- Comparison: Later than your original deadline ({plan.deadline.strftime('%B %Y')})."
                    if plan.projected_completion_date > plan.deadline
                    else f"\n- Comparison: On or before your original deadline ({plan.deadline.strftime('%B %Y')})!"
                )
            return (
                f"**What-If Timeline: {plan.goal_name} ({plan.currency})**\n"
                f"- Remaining Gap: {sym}{plan.remaining_amount:,.2f}\n"
                f"- Fixed Monthly Savings: {sym}{plan.monthly_contribution:,.2f}/month\n"
                f"- Months Required: {plan.months_remaining} months\n"
                f"- Projected Completion: **{proj}**{comp}\n\n{AI_DISCLAIMER}"
            )
        d_str = plan.deadline.strftime("%d %B %Y") if plan.deadline else "N/A"
        delta = ""
        if plan.previous_monthly_contribution is not None and plan.monthly_delta is not None:
            direction = "increase" if plan.monthly_delta > 0 else "decrease"
            delta = f"\n- Change from Previous Plan: {sym}{abs(plan.monthly_delta):,.2f}/month {direction} (was {sym}{plan.previous_monthly_contribution:,.2f}/month)"
        return (
            f"**Savings Plan: {plan.goal_name} ({plan.currency})**\n"
            f"- Target Amount: {sym}{plan.target_amount:,.2f}\n"
            f"- Current Savings: {sym}{plan.current_savings:,.2f}\n"
            f"- Remaining Gap: {sym}{plan.remaining_amount:,.2f}\n"
            f"- Deadline: {d_str} ({plan.months_remaining} months remaining)\n"
            f"- Required Monthly Contribution: **{sym}{plan.monthly_contribution:,.2f}/month**\n"
            f"- Equivalent Weekly Contribution: **{sym}{plan.weekly_contribution:,.2f}/week**{delta}\n\n{AI_DISCLAIMER}"
        )

    @staticmethod
    def _attach_notes(notes: List[str], body: str) -> str:
        """Place preprocessing or security warnings before the main reply."""
        return ("\n".join(f"🛡️ {n}" for n in notes) + f"\n\n{body}") if notes else body

    def _record(self, state: DialogueState, reply: str) -> str:
        """Append the assistant reply to session memory and persist signed-in user data."""
        entry = {"role": "assistant", "text": reply}
        state.history.append(entry)
        state.short_term_memory.append(entry)
        if state.user_email:
            self.memory_store.log_message(state.user_email, state.session_id, "assistant", reply)
            # Save the goal once at least one goal-related field has been provided.
            if any(v is not None for v in (state.target_amount, state.current_savings, state.deadline, state.monthly_budget)):
                self.memory_store.save_goal(state)
        return reply
