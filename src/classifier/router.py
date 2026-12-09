
"""
Intent Classifier & Traffic Router Module.

Responsibilities:
1. Use a trained text classifier to identify:
   - CHITCHAT
   - GIBBERISH
   - GOAL_RELATED
   - INFORMATIONAL
2. Maintain a 3-strike counter for chitchat and gibberish.
3. Route inputs to the appropriate downstream handler:
   - MENU: Status, Reset, Help, Quit
   - GOAL_MATH: Savings goal creation, updates, and clarifications
   - RAG: Informational questions for RAG SEBI Goal Planning Guide
   - GIBBERISH: Low-value or unintelligible input
4. Apply deterministic routing before ML classification wherever
   structured information or application state is more reliable.

Model:
    TF-IDF + Logistic Regression pipeline

Expected model file:
    models/intent_classifier.joblib

Expected model labels:
    CHITCHAT
    GIBBERISH
    GOAL_RELATED
    INFORMATIONAL

The model is trained separately. This module only loads and uses it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

try:
    import joblib
except ImportError:
    joblib = None

from src.schemas import (
    ClassificationResult,
    DialogueState,
    IntentType,
    ProcessedInput,
    RouteType,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

"""if "__file__" in globals():
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
else:
    PROJECT_ROOT = Path.cwd()

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "intent_classifier.joblib"
)"""


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "intent_classifier.joblib"
)

MODEL_PATH = Path(
    os.getenv("INTENT_MODEL_PATH", str(DEFAULT_MODEL_PATH))
)

try:
    CONFIDENCE_THRESHOLD = float(
        os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.60")
    )
except ValueError:
    CONFIDENCE_THRESHOLD = 0.60


# ---------------------------------------------------------------------
# Deterministic patterns for high-priority routing
# ---------------------------------------------------------------------

CURRENCY_CLARIFICATION_PATTERN = (
    r"(?:"
    r"\binr\b|\brupees?\b|₹|"
    r"\busd\b|\bdollars?\b|\$|"
    r"\beur\b|\beuros?\b|€|"
    r"\bconvert(?:\s+to)?\b|"
    r"(?<!\w)[12](?!\w)"
    r")"
)

DATE_CLARIFICATION_PATTERN = (
    r"(?:"
    r"\bdd/mm\b|\bmm/dd\b|\bdmy\b|\bmdy\b|"
    r"\bfirst\b|\bsecond\b|"
    r"\boption\s*[12]\b|"
    r"(?<!\w)[12](?!\w)|"
    r"\bjan(?:uary)?\b|\bfeb(?:ruary)?\b|"
    r"\bmar(?:ch)?\b|\bapr(?:il)?\b|\bmay\b|"
    r"\bjun(?:e)?\b|\bjul(?:y)?\b|\baug(?:ust)?\b|"
    r"\bsep(?:tember)?\b|\boct(?:ober)?\b|"
    r"\bnov(?:ember)?\b|\bdec(?:ember)?\b"
    r")"
)

UPDATE_CUE_PATTERN = (
    r"\b("
    r"change|update|revise|push|move|actually|instead|"
    r"increase|decrease|make it|adjust|modify"
    r")\b"
)


class IntentClassifierRouter:
    """
    Classifies processed user input and selects the downstream route.

    Deterministic rules take priority for security, clarification,
    menu commands, and extracted financial entities.

    Remaining messages are classified using the trained ML model.
    """

    MAX_STRIKES = 3

    VALID_LABELS = {
        "CHITCHAT",
        "GIBBERISH",
        "GOAL_RELATED",
        "INFORMATIONAL",
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:

        self.model_path = (
            Path(model_path) if model_path else MODEL_PATH
        )

        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else CONFIDENCE_THRESHOLD
        )

        self.model = None
        self.model_load_error = None

        self._load_model()

    # -----------------------------------------------------------------
    # Model loading
    # -----------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the saved TF-IDF + Logistic Regression pipeline.

        The model should be a fitted scikit-learn Pipeline saved
        using joblib.

        If the model or joblib is unavailable, classification
        falls back to UNKNOWN rather than using hardcoded
        chitchat or gibberish phrase lists.
        """

        if joblib is None:
            self.model_load_error = (
                "joblib is not installed. "
                "Install it using: pip install joblib"
            )
            return

        if not self.model_path.exists():
            self.model_load_error = (
                f"Trained model not found at: {self.model_path}"
            )
            return

        try:
            self.model = joblib.load(self.model_path)

            if not hasattr(self.model, "predict_proba"):
                self.model = None
                self.model_load_error = (
                    "Loaded model does not support predict_proba(). "
                    "A Logistic Regression pipeline is expected."
                )
                return

        except Exception as exc:
            self.model = None
            self.model_load_error = (
                f"Could not load intent classifier: {exc}"
            )

    # -----------------------------------------------------------------
    # Main classification method
    # -----------------------------------------------------------------

    def classify(
        self,
        processed: ProcessedInput,
        state: DialogueState,
    ) -> ClassificationResult:
        """
        Classify processed input and return its route and intent.
        """

        lower = (processed.cleaned_text or "").strip().lower()

        # -------------------------------------------------------------
        # 1. Security-blocked input
        # -------------------------------------------------------------

        if processed.blocked:
            return ClassificationResult(
                route=RouteType.SECURITY_BLOCK,
                intent=IntentType.UNKNOWN,
                reason=(
                    processed.block_reason
                    or "Blocked by Input Security security gate."
                ),
            )

        # -------------------------------------------------------------
        # 2. Pending currency clarification
        # -------------------------------------------------------------

        if state.pending_currency_mismatch is not None:
            import re

            if re.search(CURRENCY_CLARIFICATION_PATTERN, lower):
                state.gibberish_strikes = 0

                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.CLARIFY_CURRENCY,
                    reason=(
                        "User responded to a pending "
                        "currency clarification."
                    ),
                )

        # -------------------------------------------------------------
        # 3. Pending ambiguous-date clarification
        # -------------------------------------------------------------

        if state.pending_ambiguous_date is not None:
            import re

            if re.search(DATE_CLARIFICATION_PATTERN, lower):
                state.gibberish_strikes = 0

                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.CLARIFY_DATE,
                    reason=(
                        "User responded to a pending "
                        "ambiguous-date clarification."
                    ),
                )

        # -------------------------------------------------------------
        # 4. Menu commands
        # -------------------------------------------------------------

        menu_commands = {
            "1": IntentType.MENU_STATUS,
            "status": IntentType.MENU_STATUS,
            "1. status": IntentType.MENU_STATUS,
            "show status": IntentType.MENU_STATUS,
            "my status": IntentType.MENU_STATUS,

            "2": IntentType.MENU_RESET,
            "reset": IntentType.MENU_RESET,
            "2. reset": IntentType.MENU_RESET,
            "start over": IntentType.MENU_RESET,
            "clear": IntentType.MENU_RESET,

            "3": IntentType.MENU_HELP,
            "help": IntentType.MENU_HELP,
            "3. help": IntentType.MENU_HELP,
            "menu": IntentType.MENU_HELP,
            "?": IntentType.MENU_HELP,

            "4": IntentType.MENU_QUIT,
            "quit": IntentType.MENU_QUIT,
            "4. quit": IntentType.MENU_QUIT,
            "exit": IntentType.MENU_QUIT,
            "bye": IntentType.MENU_QUIT,
            "end session": IntentType.MENU_QUIT,
        }

        if lower in menu_commands:
            state.gibberish_strikes = 0

            return ClassificationResult(
                route=RouteType.MENU,
                intent=menu_commands[lower],
                reason=f"Recognised menu command: {lower}.",
            )

        # -------------------------------------------------------------
        # 5. Preprocessing errors
        # -------------------------------------------------------------

        if processed.parse_errors:
            state.gibberish_strikes = 0

            return ClassificationResult(
                route=RouteType.GOAL_MATH,
                intent=IntentType.CREATE_GOAL,
                reason=(
                    "Forwarding Input Security preprocessing errors "
                    "to the Dialogue Manager."
                ),
            )

        # -------------------------------------------------------------
        # 6. Extracted financial entities and dates
        # -------------------------------------------------------------

        has_entities = any(
            entity is not None
            for entity in (
                processed.target_entity,
                processed.current_entity,
                processed.budget_entity,
                processed.standalone_entity,
                processed.deadline,
                processed.ambiguous_date,
            )
        )

        if has_entities:
            state.gibberish_strikes = 0

            # Fixed monthly budget for a what-if calculation.
            if processed.budget_entity is not None:
                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.WHAT_IF_BUDGET,
                    reason=(
                        "Detected a fixed monthly budget "
                        "for what-if timeline calculation."
                    ),
                )

            # Existing goal revision.
            import re

            if (
                re.search(UPDATE_CUE_PATTERN, lower)
                and state.target_amount is not None
            ):
                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.UPDATE_GOAL,
                    reason="Detected a mid-conversation goal revision.",
                )

            # Reply to a pending slot request.
            if state.pending_slots:
                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.PROVIDE_INFO,
                    reason=(
                        "Detected information for a pending goal slot."
                    ),
                )

            return ClassificationResult(
                route=RouteType.GOAL_MATH,
                intent=IntentType.CREATE_GOAL,
                reason="Detected new savings goal parameters.",
            )

        # -------------------------------------------------------------
        # 7. Run the trained text classifier
        # -------------------------------------------------------------

        # Use the preprocessed text, not the original raw input.
        # This ensures the model does not receive unredacted PII.
        model_text = (processed.cleaned_text or "").strip()

        if not model_text:
            return ClassificationResult(
                route=RouteType.UNKNOWN,
                intent=IntentType.UNKNOWN,
                reason="No usable text available for classification.",
            )

        predicted_label, confidence = self._predict_label(model_text)

        if predicted_label is None:
            return ClassificationResult(
                route=RouteType.UNKNOWN,
                intent=IntentType.UNKNOWN,
                reason=(
                    "Intent classification unavailable or confidence "
                    "below threshold. "
                    f"Model status: {self.model_load_error or 'Prediction failed.'}"
                ),
            )

        # -------------------------------------------------------------
        # 8. Route based on the predicted class
        # -------------------------------------------------------------

        # CHITCHAT and GIBBERISH share the same route and strike counter.
        if predicted_label in {"CHITCHAT", "GIBBERISH"}:
            state.gibberish_strikes += 1

            suggest_end = (
                state.gibberish_strikes >= self.MAX_STRIKES
            )

            return ClassificationResult(
                route=RouteType.GIBBERISH,
                intent=IntentType.GIBBERISH,
                strike_count=state.gibberish_strikes,
                suggest_end_session=suggest_end,
                reason=(
                    f"ML classifier identified {predicted_label} "
                    f"(confidence: {confidence:.3f}; "
                    f"strike {state.gibberish_strikes}/{self.MAX_STRIKES})."
                ),
            )

        # Goal-related input.
        if predicted_label == "GOAL_RELATED":
            state.gibberish_strikes = 0

            # If the user is responding to a pending question,
            # treat this as information for the existing goal.
            if state.pending_slots:
                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.PROVIDE_INFO,
                    reason=(
                        "ML classifier identified goal-related input "
                        "while waiting for missing information."
                    ),
                )

            # An update cue with an existing target indicates revision.
            import re

            if (
                re.search(UPDATE_CUE_PATTERN, lower)
                and state.target_amount is not None
            ):
                return ClassificationResult(
                    route=RouteType.GOAL_MATH,
                    intent=IntentType.UPDATE_GOAL,
                    reason=(
                        "ML classifier identified a goal update request."
                    ),
                )

            return ClassificationResult(
                route=RouteType.GOAL_MATH,
                intent=IntentType.CREATE_GOAL,
                reason=(
                    "ML classifier identified a savings goal request "
                    f"(confidence: {confidence:.3f})."
                ),
            )

        # Informational financial-planning question.
        if predicted_label == "INFORMATIONAL":
            state.gibberish_strikes = 0

            return ClassificationResult(
                route=RouteType.RAG,
                intent=IntentType.RAG_QUERY,
                reason=(
                    "ML classifier identified an informational query "
                    f"(confidence: {confidence:.3f})."
                ),
            )

        # -------------------------------------------------------------
        # 9. Unknown or unsupported label
        # -------------------------------------------------------------

        return ClassificationResult(
            route=RouteType.UNKNOWN,
            intent=IntentType.UNKNOWN,
            reason=f"Unsupported classifier label: {predicted_label}.",
        )

    # -----------------------------------------------------------------
    # Model prediction
    # -----------------------------------------------------------------

    def _predict_label(
        self,
        text: str,
    ) -> Tuple[Optional[str], float]:
        """
        Predict the intent class and its probability.

        Returns:
            (label, confidence)

        If the model is unavailable, prediction fails, the label is
        unsupported, or confidence is below threshold, returns:
            (None, 0.0)
        """

        if self.model is None:
            return None, 0.0

        try:
            probabilities = self.model.predict_proba([text])[0]

            classes = self.model.classes_

            if len(probabilities) != len(classes):
                return None, 0.0

            best_index = max(
                range(len(probabilities)),
                key=lambda index: probabilities[index],
            )

            confidence = float(probabilities[best_index])
            label = str(classes[best_index]).strip().upper()

            if label not in self.VALID_LABELS:
                return None, confidence

            if confidence < self.confidence_threshold:
                return None, confidence

            return label, confidence

        except Exception:
            return None, 0.0
