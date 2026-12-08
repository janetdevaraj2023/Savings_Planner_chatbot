"""
Streamlit Web Interface for Group #15 — Savings Goal Planner (Phase I).
Run: streamlit run app.py
"""

import sys
from pathlib import Path

# Guarantee local 'src' package is always first on sys.path (prevents Windows import issues)
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from dotenv import load_dotenv

from src.rag.pipeline import SavingsGoalBot

load_dotenv()

st.set_page_config(page_title="Group #15 — Savings Goal Planner", page_icon="💰", layout="centered")
st.title("💰 Savings Goal Planner (Group #15)")
st.caption("BITS Pilani WILP | S1-26_AIMLCZG521 Conversational AI — Phase I")

if "bot" not in st.session_state:
    st.session_state.bot = SavingsGoalBot()
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.authenticated:
    st.info("Sign in with your BITS Pilani institutional email (`@bits-pilani.ac.in`) to continue.")
    with st.form("login_form"):
        email = st.text_input("BITS Email", placeholder="2026xxxx@bits-pilani.ac.in")
        if st.form_submit_button("Login"):
            ok, msg = st.session_state.bot.login(email, session_id="web_user")
            if ok:
                st.session_state.authenticated = True
                st.session_state.messages = [{"role": "assistant", "content": st.session_state.bot.greeting()}]
                st.rerun()
            else:
                st.error(msg)
    st.stop()

with st.sidebar:
    st.header("Quick Menu")
    choice = st.selectbox("Choose an action", ["-- Select --", "1. Status", "2. Reset", "3. Help", "4. Quit"])
    if st.button("Run Action") and choice != "-- Select --":
        reply = st.session_state.bot.chat(choice.split(".")[0], session_id="web_user")
        st.session_state.messages.append({"role": "user", "content": choice})
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

    st.divider()
    st.header("Live State & Memory")
    st_obj = st.session_state.bot.get_state("web_user")
    st.write(f"**User:** `{st_obj.user_email}`")
    st.write(f"**Goal:** {st_obj.goal_name}")
    st.write(f"**Target:** {f'{st_obj.target_amount:,.2f}' if st_obj.target_amount is not None else 'Not set'} `{st_obj.currency or ''}`")
    st.write(f"**Current Savings:** {f'{st_obj.current_savings:,.2f}' if st_obj.current_savings is not None else 'Not set'}")
    st.write(f"**Deadline:** {st_obj.deadline.strftime('%d %B %Y') if st_obj.deadline else 'Not set'}")
    st.write(f"**Short-Term Memory:** `{len(st_obj.short_term_memory)}/10` msgs")
    st.write(f"**Long-Term Memory:** `SQLite` (`savings_memory.db`)")
    st.write(f"**Gemini API:** `{'Active' if st.session_state.bot.dialogue_manager.gemini_active else 'Fallback Mode'}`")
    st.write(f"**Off-Topic Strikes:** `{st_obj.irrelevant_strikes}/3`")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Enter your savings goal, ask an investment question, or type 1–4..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    reply = st.session_state.bot.chat(prompt, session_id="web_user")
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
    st.rerun()
