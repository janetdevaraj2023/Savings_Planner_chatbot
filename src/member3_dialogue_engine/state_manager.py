"""
Dialogue Manager Module.
Owner: Member 3 (Dialogue Manager + Savings Engine)

Responsibilities:
- Polite opening greeting, numbered menu (1. Status, 2. Reset, 3. Help, 4. Quit),
  and mandatory AI-generated disclaimer.
- Multi-turn session state & slot-filling prompts.
- Currency mismatch resolution (e.g., target in INR vs. savings in USD).
- Ambiguous date format disambiguation (DD/MM/YYYY vs. MM/DD/YYYY).
- Graceful unknown fallback ("I couldn't understand, can you rephrase?").
"""

from __future__ import annotations

import re
from datetime import date
from typing import Dict, List, Optional

from src.member3_dialogue_engine.calculator import CURRENCY_SYMBOLS, SavingsEngine
from src.schemas import (
    ClassificationResult,
    DialogueState,
    IntentType,
    ProcessedInput,
    RouteType,
    SavingsPlan,
)


AI_DISCLAIMER = (
    "_Disclaimer: This response is AI-generated for educational savings planning only "
    "and does not constitute certified financial advice._"
)

MENU_TEXT = (
    "**Quick Menu** (type a number or keyword):\n"
    "1. **Status** — View your current savings goal details\n"
    "2. **Reset** — Clear your session and start a new goal\n"
    "3. **Help** — See example prompts\n"
    "4. **Quit** — End this session"
)


class DialogueManager:
    """Member 3's stateful dialogue controller and response generator."""

    def __init__(self, reference_date: Optional[date] = None) -> None:
        self._sessions: Dict[str, DialogueState] = {}
        self.engine = SavingsEngine(reference_date=reference_date)

    def get_state(self, session_id: str) -> DialogueState:
        if session_id not in self._sessions:
            self._sessions[session_id] = DialogueState(session_id=session_id)
        return self._sessions[session_id]

    def greeting_message(self) -> str:
        return (
            "Hello! I am the **Group #15 Savings Goal Planner** chatbot, here to help you "
            "plan regular contributions for your savings goals and answer goal-planning questions. "
            "Please let me know how I can help!\n\n"
            f"{MENU_TEXT}\n\n{AI_DISCLAIMER}"
        )

    def handle_turn(
        self,
        session_id: str,
        processed: ProcessedInput,
        classification: ClassificationResult,
    ) -> str:
        state = self.get_state(session_id)
        state.turn_count += 1
        state.history.append({
            "role": "user",
            "text": processed.redacted_text,
            "route": classification.route.value,
            "intent": classification.intent.value,
        })

        prefix_notes: List[str] = []
        if processed.security_warnings:
            prefix_notes.extend(processed.security_warnings)

        # 1. Security Block
        if classification.route == RouteType.SECURITY_BLOCK:
            reply = f"🔒 {classification.reason}\n\n{AI_DISCLAIMER}"
            return self._record(state, reply)

        # 2. Menu Commands
        if classification.route == RouteType.MENU:
            reply = self._handle_menu(state, classification.intent)
            return self._record(state, reply)

        # 3. Gibberish / Chitchat with 3-Strike Escalation
        if classification.route == RouteType.GIBBERISH:
            if classification.suggest_end_session:
                reply = (
                    "It looks like we haven't started a savings plan after 3 attempts. "
                    "Would you like to choose an option below or type **4 (Quit)** to end the session?\n\n"
                    f"{MENU_TEXT}"
                )
            else:
                reply = (
                    "I couldn't understand, can you rephrase? "
                    "You can tell me your savings target, current savings, and deadline "
                    "(e.g., *'Save ₹1,20,000 for a laptop by December 2027, I have ₹20,000 saved'*), "
                    "or ask a savings planning question."
                )
            return self._record(state, reply)

        # 4. Unknown Fallback
        if classification.route == RouteType.UNKNOWN:
            reply = (
                "I couldn't understand, can you rephrase? "
                "Type **3 (Help)** to see examples of what I can do."
            )
            return self._record(state, reply)

        # 5. Goal Math & Clarification Flows
        if processed.parse_errors:
            reply = "I couldn't process that input: " + " ".join(processed.parse_errors)
            return self._record(state, self._attach_notes(prefix_notes, reply))

        if classification.intent == IntentType.CLARIFY_CURRENCY:
            reply = self._resolve_currency_mismatch(state, processed.cleaned_text)
            return self._record(state, self._attach_notes(prefix_notes, reply))

        if classification.intent == IntentType.CLARIFY_DATE:
            reply = self._resolve_ambiguous_date(state, processed.cleaned_text)
            return self._record(state, self._attach_notes(prefix_notes, reply))

        # Merge entities and check for currency mismatch / ambiguous date
        reply = self._process_goal_math(state, processed, classification)
        return self._record(state, self._attach_notes(prefix_notes, reply))

    def _handle_menu(self, state: DialogueState, intent: IntentType) -> str:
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
                f"- Mode: `{state.mode}` | Turns: {state.turn_count}"
            )
        if intent == IntentType.MENU_RESET:
            user_email, auth = state.user_email, state.authenticated
            self._sessions[state.session_id] = DialogueState(
                session_id=state.session_id,
                user_email=user_email,
                authenticated=auth,
            )
            return "Your session has been reset. Tell me your new savings goal, current savings, and deadline to begin."
        if intent == IntentType.MENU_HELP:
            return (
                "**How to use the Savings Goal Planner:**\n"
                "- **Create a goal:** *'I want to save ₹1,20,000 for a laptop by December 2027. I already have ₹20,000 saved.'*\n"
                "- **Update a goal:** *'Change my target to ₹1,50,000 and push the deadline to June 2028.'*\n"
                "- **What-if timeline:** *'What if I can only save ₹5,000 per month?'*\n"
                "- **Ask SEBI guide (RAG):** *'How does inflation affect my savings goal?'*\n\n"
                f"{MENU_TEXT}"
            )
        if intent == IntentType.MENU_QUIT:
            state.session_ended = True
            return "Thank you for using the Group #15 Savings Goal Planner. Goodbye!"
        return MENU_TEXT

    def _process_goal_math(
        self, state: DialogueState, processed: ProcessedInput, classification: ClassificationResult
    ) -> str:
        if processed.goal_name:
            state.goal_name = processed.goal_name

        # Detect currency mismatch (either within the same turn or across turns)
        mismatch = self._check_currency_mismatch(state, processed)
        if mismatch is not None:
            state.pending_currency_mismatch = mismatch
            c1, c2 = mismatch["existing_currency"], mismatch["new_currency"]
            return (
                f"⚠️ **Currency Mismatch Detected:** You mentioned amounts in both **{c1}** and **{c2}**.\n"
                f"Which single currency would you like to use for your savings plan?\n"
                f"- Reply **'{c1}'** (to convert/use {c1}) or **'{c2}'** (to convert/use {c2})."
            )

        # Apply monetary entities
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
            if "current_savings" in state.pending_slots and state.current_savings is None:
                state.current_savings = processed.standalone_entity.amount
            elif "target_amount" in state.pending_slots and state.target_amount is None:
                state.target_amount = processed.standalone_entity.amount
            if processed.standalone_entity.currency != "UNKNOWN" and state.currency is None:
                state.currency = processed.standalone_entity.currency

        if state.currency is None:
            state.currency = "INR"

        # Handle Ambiguous Date (DD/MM/YYYY vs MM/DD/YYYY)
        if processed.ambiguous_date is not None:
            state.pending_ambiguous_date = processed.ambiguous_date
            cand = processed.ambiguous_date
            return (
                f"⚠️ **Ambiguous Date Format Detected (`{cand.raw_token}`):**\n"
                f"Did you mean:\n"
                f"1. **{cand.dmy_date.strftime('%d %B %Y')}** (DD/MM/YYYY)\n"
                f"2. **{cand.mdy_date.strftime('%d %B %Y')}** (MM/DD/YYYY)\n\n"
                f"Please reply with **1 (DD/MM)** or **2 (MM/DD)**."
            )

        if processed.deadline is not None:
            state.deadline = processed.deadline
            if classification.intent != IntentType.WHAT_IF_BUDGET:
                state.mode = "contribution"

        return self._evaluate_and_respond(state)

    def _check_currency_mismatch(
        self, state: DialogueState, processed: ProcessedInput
    ) -> Optional[Dict[str, object]]:
        entities = [
            e for e in (
                processed.target_entity,
                processed.current_entity,
                processed.budget_entity,
                processed.standalone_entity,
            )
            if e is not None and e.currency != "UNKNOWN"
        ]
        if not entities:
            return None

        # Same-turn mismatch (e.g., target in INR and savings in USD)
        distinct = []
        for e in entities:
            if e.currency not in distinct:
                distinct.append(e.currency)
        if len(distinct) >= 2:
            return {
                "existing_currency": distinct[0],
                "new_currency": distinct[1],
                "target_entity": processed.target_entity,
                "current_entity": processed.current_entity,
                "deadline": processed.deadline,
                "ambiguous_date": processed.ambiguous_date,
            }

        # Cross-turn mismatch (e.g., Turn 1 INR, Turn 2 USD)
        incoming_curr = distinct[0]
        if state.currency is not None and state.currency != incoming_curr:
            return {
                "existing_currency": state.currency,
                "new_currency": incoming_curr,
                "target_entity": processed.target_entity,
                "current_entity": processed.current_entity,
                "deadline": processed.deadline,
                "ambiguous_date": processed.ambiguous_date,
            }
        return None

    def _resolve_currency_mismatch(self, state: DialogueState, reply_text: str) -> str:
        lower = reply_text.lower()
        chosen = None
        if re.search(r"\b(inr|rupees?|₹)\b", lower):
            chosen = "INR"
        elif re.search(r"\b(usd|dollars?|\$)\b", lower):
            chosen = "USD"
        elif re.search(r"\b(eur|euros?|€)\b", lower):
            chosen = "EUR"

        if chosen is None:
            return "Please specify a currency to continue (e.g., **INR** or **USD**)."

        mismatch = state.pending_currency_mismatch or {}
        old_curr = state.currency or mismatch.get("existing_currency", "INR")

        # Convert any already-stored amounts if currency changed
        if state.target_amount is not None and old_curr != chosen:
            state.target_amount = self.engine.convert_amount(state.target_amount, str(old_curr), chosen)
        if state.current_savings is not None and old_curr != chosen:
            state.current_savings = self.engine.convert_amount(state.current_savings, str(old_curr), chosen)

        # Apply held entities from the mismatched turn
        t_ent = mismatch.get("target_entity")
        c_ent = mismatch.get("current_entity")
        if t_ent is not None:
            state.target_amount = self.engine.convert_amount(t_ent.amount, t_ent.currency, chosen)
        if c_ent is not None:
            state.current_savings = self.engine.convert_amount(c_ent.amount, c_ent.currency, chosen)
        if mismatch.get("deadline") is not None:
            state.deadline = mismatch["deadline"]

        state.currency = chosen
        state.pending_currency_mismatch = None
        note = f"Currency standardized to **{chosen}** (using sample conversion rates where applicable)."
        return f"{note}\n\n" + self._evaluate_and_respond(state)

    def _resolve_ambiguous_date(self, state: DialogueState, reply_text: str) -> str:
        cand = state.pending_ambiguous_date
        assert cand is not None
        lower = reply_text.lower()

        if re.search(r"\b(1|dd/mm|dmy|first)\b", lower) or cand.dmy_date.strftime("%B").lower() in lower:
            state.deadline = cand.dmy_date
            fmt_label = "DD/MM/YYYY"
        elif re.search(r"\b(2|mm/dd|mdy|second)\b", lower) or cand.mdy_date.strftime("%B").lower() in lower:
            state.deadline = cand.mdy_date
            fmt_label = "MM/DD/YYYY"
        else:
            return "Please reply with **1 (DD/MM/YYYY)** or **2 (MM/DD/YYYY)** to confirm your deadline."

        state.pending_ambiguous_date = None
        note = f"Confirmed deadline: **{state.deadline.strftime('%d %B %Y')}** ({fmt_label})."
        return f"{note}\n\n" + self._evaluate_and_respond(state)

    def _evaluate_and_respond(self, state: DialogueState) -> str:
        # Check for missing required slots
        missing: List[str] = []
        if state.target_amount is None:
            missing.append("target_amount")
        if state.current_savings is None:
            missing.append("current_savings")
        if state.mode == "contribution" and state.deadline is None:
            missing.append("deadline")
        if state.mode == "timeline" and state.monthly_budget is None:
            missing.append("monthly_budget")

        state.pending_slots = missing
        if missing:
            return self._build_clarification_prompt(state, missing)

        # Deterministic validation before math
        val_errors = self.engine.validate(state)
        if val_errors:
            today = self.engine._today()
            if state.target_amount is not None and state.target_amount <= 0:
                state.target_amount = None
            if state.current_savings is not None and state.current_savings < 0:
                state.current_savings = None
            if state.deadline is not None and state.deadline <= today:
                state.deadline = None
            return "Please correct the following:\n" + "\n".join(f"- {e}" for e in val_errors)

        plan = self.engine.calculate_plan(state)
        state.last_plan = plan
        return self._format_plan(plan)

    def _build_clarification_prompt(self, state: DialogueState, missing: List[str]) -> str:
        sym = CURRENCY_SYMBOLS.get(state.currency or "INR", "₹")
        known = []
        if state.target_amount is not None:
            known.append(f"a target of {sym}{state.target_amount:,.0f}")
        if state.current_savings is not None:
            known.append(f"{sym}{state.current_savings:,.0f} already saved")
        if state.deadline is not None:
            known.append(f"a deadline of {state.deadline.strftime('%B %Y')}")

        prefix = f"Got it — I've noted {', '.join(known)}"
        if state.goal_name and state.goal_name != "Savings Goal":
            prefix += f" for your {state.goal_name}"
        prefix += ". " if known else ""

        q_map = {
            "target_amount": "what is your target savings amount",
            "current_savings": "how much do you currently have saved",
            "deadline": "what is your target deadline (e.g., December 2027)",
            "monthly_budget": "how much can you save per month",
        }
        qs = [q_map[m] for m in missing]
        ask = f"Could you tell me {' and '.join(qs)}?" if len(qs) <= 2 else f"Could you tell me {', '.join(qs[:-1])}, and {qs[-1]}?"
        return f"{prefix}{ask}"

    @staticmethod
    def _format_plan(plan: SavingsPlan) -> str:
        sym = CURRENCY_SYMBOLS.get(plan.currency, "₹")
        if plan.mode == "already_met":
            return (
                f"Great news! Your **{plan.goal_name}** goal of {sym}{plan.target_amount:,.2f} is already met.\n"
                f"- Current Savings: {sym}{plan.current_savings:,.2f}\n"
                f"- Surplus: {sym}{plan.surplus_amount:,.2f}\n"
                f"- Required Contribution: {sym}0.00\n\n"
                f"{AI_DISCLAIMER}"
            )
        if plan.mode == "timeline":
            proj = plan.projected_completion_date.strftime("%B %Y") if plan.projected_completion_date else "N/A"
            comp = ""
            if plan.deadline and plan.projected_completion_date:
                if plan.projected_completion_date > plan.deadline:
                    comp = f"\n- Comparison: Later than your original deadline ({plan.deadline.strftime('%B %Y')})."
                else:
                    comp = f"\n- Comparison: On or before your original deadline ({plan.deadline.strftime('%B %Y')})!"
            return (
                f"**What-If Timeline: {plan.goal_name} ({plan.currency})**\n"
                f"- Remaining Gap: {sym}{plan.remaining_amount:,.2f}\n"
                f"- Fixed Monthly Savings: {sym}{plan.monthly_contribution:,.2f}/month\n"
                f"- Months Required: {plan.months_remaining} months\n"
                f"- Projected Completion: **{proj}**{comp}\n\n"
                f"{AI_DISCLAIMER}"
            )

        d_str = plan.deadline.strftime("%d %B %Y") if plan.deadline else "N/A"
        delta_line = ""
        if plan.previous_monthly_contribution is not None and plan.monthly_delta is not None:
            direction = "increase" if plan.monthly_delta > 0 else "decrease"
            delta_line = (
                f"\n- Change from Previous Plan: {sym}{abs(plan.monthly_delta):,.2f}/month "
                f"{direction} (was {sym}{plan.previous_monthly_contribution:,.2f}/month)"
            )
        return (
            f"**Savings Plan: {plan.goal_name} ({plan.currency})**\n"
            f"- Target Amount: {sym}{plan.target_amount:,.2f}\n"
            f"- Current Savings: {sym}{plan.current_savings:,.2f}\n"
            f"- Remaining Gap: {sym}{plan.remaining_amount:,.2f}\n"
            f"- Deadline: {d_str} ({plan.months_remaining} months remaining)\n"
            f"- Required Monthly Contribution: **{sym}{plan.monthly_contribution:,.2f}/month**\n"
            f"- Equivalent Weekly Contribution: **{sym}{plan.weekly_contribution:,.2f}/week**"
            f"{delta_line}\n\n"
            f"{AI_DISCLAIMER}"
        )

    @staticmethod
    def _attach_notes(notes: List[str], body: str) -> str:
        if not notes:
            return body
        header = "\n".join(f"🛡️ {n}" for n in notes)
        return f"{header}\n\n{body}"

    @staticmethod
    def _record(state: DialogueState, reply: str) -> str:
        state.history.append({"role": "assistant", "text": reply})
        return reply
