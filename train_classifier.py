"""
Train and save the TF-IDF + Logistic Regression intent classifier
expected by src/classifier/router.py at models/intent_classifier.joblib.

Run: python train_classifier.py
"""

from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TRAINING_DATA = [
    # INFORMATIONAL -> RouteType.RAG
    ("How does inflation affect my financial goals?", "INFORMATIONAL"),
    ("What is inflation and how does it impact savings?", "INFORMATIONAL"),
    ("Explain asset allocation for long term goals", "INFORMATIONAL"),
    ("How much should I keep in an emergency fund?", "INFORMATIONAL"),
    ("What is a Systematic Investment Plan or SIP?", "INFORMATIONAL"),
    ("Explain rupee cost averaging in mutual funds", "INFORMATIONAL"),
    ("How does compounding help grow my savings?", "INFORMATIONAL"),
    ("What is the power of compounding?", "INFORMATIONAL"),
    ("What does SEBI recommend for financial goal planning?", "INFORMATIONAL"),
    ("What are the basics and risks of mutual funds?", "INFORMATIONAL"),
    ("How should I do budgeting and track expenses?", "INFORMATIONAL"),
    ("Difference between savings and investments", "INFORMATIONAL"),
    ("What is investible surplus in financial planning?", "INFORMATIONAL"),
    ("Explain EPF, PPF, and fixed deposits", "INFORMATIONAL"),
    ("Why should I maintain a financial diary?", "INFORMATIONAL"),
    ("How to plan for retirement savings?", "INFORMATIONAL"),

    # GOAL_RELATED -> RouteType.GOAL_MATH
    ("I want to start a new savings goal", "GOAL_RELATED"),
    ("Help me plan my savings for a laptop", "GOAL_RELATED"),
    ("Calculate my monthly savings contribution", "GOAL_RELATED"),
    ("I need to save money for an emergency fund", "GOAL_RELATED"),
    ("Can you help me reach my target corpus?", "GOAL_RELATED"),
    ("Change my savings target and deadline", "GOAL_RELATED"),
    ("Update my current savings amount", "GOAL_RELATED"),
    ("What if I save a fixed amount every month?", "GOAL_RELATED"),
    ("I want to save for a vacation next year", "GOAL_RELATED"),
    ("Revise my savings plan", "GOAL_RELATED"),
    ("How much do I need to save per month?", "GOAL_RELATED"),
    ("Set up a goal for my child's education", "GOAL_RELATED"),

    # CHITCHAT -> RouteType.GIBBERISH (3-strike blocker)
    ("hi", "CHITCHAT"),
    ("hello", "CHITCHAT"),
    ("hey there", "CHITCHAT"),
    ("good morning", "CHITCHAT"),
    ("how are you doing today", "CHITCHAT"),
    ("what is the cricket score today?", "CHITCHAT"),
    ("tell me a joke", "CHITCHAT"),
    ("what is the weather like outside?", "CHITCHAT"),
    ("who won the football match?", "CHITCHAT"),
    ("recommend a good movie to watch", "CHITCHAT"),
    ("lol haha okay", "CHITCHAT"),
    ("nothing much just testing", "CHITCHAT"),

    # GIBBERISH -> RouteType.GIBBERISH (3-strike blocker)
    ("asdfgh", "GIBBERISH"),
    ("qwertyuiop", "GIBBERISH"),
    ("zxcvbnm", "GIBBERISH"),
    ("hjkl dfgh", "GIBBERISH"),
    ("blargghh xkcd", "GIBBERISH"),
    ("aaaaaaa bbbbbbb", "GIBBERISH"),
    ("qazwsx edcrfvtgb", "GIBBERISH"),
    ("sdjkfhsdjkfh", "GIBBERISH"),
    ("xyz123abc", "GIBBERISH"),
    ("mnbvcxz", "GIBBERISH"),
]

texts = [t for t, _ in TRAINING_DATA]
labels = [lbl for _, lbl in TRAINING_DATA]

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("clf", LogisticRegression(C=5.0, max_iter=1000, random_state=42)),
])

pipeline.fit(texts, labels)

out_path = Path("models") / "intent_classifier.joblib"
out_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, out_path)
print(f"Saved intent classifier to {out_path.resolve()}")
print("Classes:", list(pipeline.classes_))