"""
Long-Term Memory Store (SQLite).
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.schemas import DialogueState


class SQLiteMemoryStore:
    """Persists user savings goals and redacted conversation history across sessions."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        default_path = Path(__file__).resolve().parents[2] / "data" / "savings_memory.db"
        self.db_path = Path(db_path) if db_path is not None else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_goals (
                    user_email TEXT PRIMARY KEY,
                    goal_name TEXT,
                    currency TEXT,
                    target_amount REAL,
                    current_savings REAL,
                    deadline TEXT,
                    monthly_budget REAL,
                    mode TEXT DEFAULT 'contribution',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    intent TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def save_goal(self, state: DialogueState) -> None:
        if not state.user_email:
            return
        deadline_str = state.deadline.isoformat() if state.deadline else None
        with self._connect() as conn:
            conn.execute("""
                INSERT INTO user_goals (
                    user_email, goal_name, currency, target_amount,
                    current_savings, deadline, monthly_budget, mode, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_email) DO UPDATE SET
                    goal_name = excluded.goal_name,
                    currency = excluded.currency,
                    target_amount = excluded.target_amount,
                    current_savings = excluded.current_savings,
                    deadline = excluded.deadline,
                    monthly_budget = excluded.monthly_budget,
                    mode = excluded.mode,
                    updated_at = CURRENT_TIMESTAMP
            """, (
                state.user_email.lower(), state.goal_name, state.currency,
                state.target_amount, state.current_savings, deadline_str,
                state.monthly_budget, state.mode,
            ))
            conn.commit()

    def load_goal(self, user_email: str) -> Optional[Dict[str, Any]]:
        if not user_email:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM user_goals WHERE user_email = ?",
                (user_email.strip().lower(),),
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        if data.get("deadline"):
            try:
                data["deadline"] = date.fromisoformat(data["deadline"])
            except ValueError:
                data["deadline"] = None
        return data

    def clear_goal(self, user_email: str) -> None:
        if not user_email:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM user_goals WHERE user_email = ?", (user_email.strip().lower(),))
            conn.commit()

    def log_message(self, user_email: str, session_id: str, role: str, message: str, intent: str = "") -> None:
        if not user_email or not message:
            return
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversation_logs (user_email, session_id, role, message, intent) VALUES (?, ?, ?, ?, ?)",
                (user_email.strip().lower(), session_id, role, message, intent),
            )
            conn.commit()

    def get_recent_messages(self, user_email: str, limit: int = 10) -> List[Dict[str, Any]]:
        if not user_email:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, message, intent, created_at FROM conversation_logs WHERE user_email = ? ORDER BY id DESC LIMIT ?",
                (user_email.strip().lower(), limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]
