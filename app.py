"""Streamlit UI for the Group #15 Savings Goal Planner."""

import streamlit as st

from src.member4_rag.pipeline import QUICK_MENU, RasaChatSession

st.set_page_config(page_title="Group #15 — Savings Goal Planner", page_icon="💰", layout="centered")
st.title("💰 Savings Goal Planner (Group #15)")
st.caption("BITS Pilani WILP | AIMLCZG521 Conversational AI — Phase I")

if "rasa_chat" not in st.session_state:
    st.session_state.rasa_chat = RasaChatSession()
    st.session_state.messages = []
bot = st.session_state.rasa_chat


def sign_in() -> None:
    ok, message = bot.login(st.session_state.login_email)
    if ok:
        st.session_state.messages = [{"role": "assistant", "content": bot.greeting()}]
    else:
        st.session_state.login_error = message


if not bot.user_email:
    st.info("Sign in with your BITS Pilani institutional email (`@bits-pilani.ac.in`) to continue.")
    with st.form("login_form"):
        st.text_input("BITS Email", placeholder="2026xxxx@bits-pilani.ac.in", key="login_email")
        st.form_submit_button("Login", on_click=sign_in)
        if message := st.session_state.get("login_error"):
            st.error(message)
    st.stop()


def submit_message(text: str) -> None:
    turn = bot.chat(text)
    if turn.display_text:
        st.session_state.messages.append({"role": "user", "content": turn.display_text})
    st.session_state.messages.append({"role": "assistant", "content": turn.reply})


def run_menu_action() -> None:
    if st.session_state.menu_choice != "-- Select --":
        submit_message(st.session_state.menu_choice)


with st.sidebar:
    st.header("Quick Menu")
    st.selectbox("Choose an action", ["-- Select --", *(label for label, _ in QUICK_MENU)], key="menu_choice")
    st.button("Run Menu Action", on_click=run_menu_action)

    st.divider()
    st.header("Live Dialogue State")
    st.text(f"User: {bot.user_email}")
    slots = bot.tracker_slots()
    if slots is None:
        st.caption("Rasa tracker unavailable.")
    else:
        for label, key in (
            ("Goal", "goal_name"),
            ("Target", "target_amount"),
            ("Target currency", "target_currency"),
            ("Current savings", "current_savings"),
            ("Current savings currency", "current_currency"),
            ("Plan currency", "selected_currency"),
            ("Deadline", "deadline"),
            ("Monthly budget", "monthly_budget"),
        ):
            value = slots.get(key)
            st.text(f"{label}: {value if value is not None else 'Not set'}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if bot.ended:
    st.info("Choose **2. Reset** in the Quick Menu to start again.")
if prompt := st.chat_input("Type a savings goal, SEBI question, or menu number (1–4)", disabled=bot.ended):
    submit_message(prompt)
    st.rerun()
