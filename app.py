"""Minimal Streamlit web UI for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import uuid
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.graph import build_graph

load_dotenv()

st.set_page_config(page_title="Talent Market Scout Agent", page_icon=":mag:", layout="wide")


def _init_session() -> None:
    if "store" not in st.session_state:
        st.session_state.store = InMemoryStore()
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = MemorySaver()
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph(
            checkpointer=st.session_state.checkpointer,
            store=st.session_state.store,
        )
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "result" not in st.session_state:
        st.session_state.result = None


def _get_saved_currency(user_id: str) -> str | None:
    item = st.session_state.store.get(("preferences", user_id), "user_prefs")
    return (item.value or {}).get("preferred_currency") if item else None


_init_session()

st.title("Talent Market Scout Agent")
st.caption(
    "Human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief."
)

with st.sidebar:
    st.header("Session & Memory")
    user_id = st.text_input("User ID", value="default-csm").strip() or "default-csm"
    currency_choice = st.selectbox(
        "Preferred Currency",
        options=["Auto", "USD", "INR", "GBP", "EUR", "CAD", "AUD"],
        index=0,
    )
    require_plan_review = st.checkbox("Approve/Edit Search Plan Before Fetching", value=True)
    saved_pref = _get_saved_currency(user_id)
    st.info(
        f"Saved Store currency for `{user_id}`: **{saved_pref}**"
        if saved_pref
        else f"No saved currency in Store for `{user_id}` yet."
    )
    if st.button("Start New Session"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.result = None
        st.rerun()

with st.form("scout_request_form"):
    raw_request = st.text_input(
        "Hiring Request",
        placeholder="e.g. Data Analyst, Bangalore  OR  Engineer, Texas",
    )
    submitted = st.form_submit_button("Run Scout Agent", type="primary")

if submitted:
    if not raw_request.strip():
        st.warning("Please enter a hiring request.")
    else:
        st.session_state.thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": st.session_state.thread_id}, "max_concurrency": 2}
        initial_state: dict[str, Any] = {
            "raw_request": raw_request.strip(),
            "user_id": user_id,
            "auto_approve_plan": not require_plan_review,
        }
        if currency_choice != "Auto":
            initial_state["optional_details"] = {"currency": currency_choice}

        with st.spinner("Analysing request and gathering live job postings..."):
            st.session_state.result = st.session_state.graph.invoke(initial_state, config=config)

result = st.session_state.result

if result and "__interrupt__" in result:
    interrupts = result["__interrupt__"]
    payload = interrupts[0].value if interrupts else {}
    interrupt_type = payload.get("type") if isinstance(payload, dict) else None

    if interrupt_type == "review_search_plan":
        plan = payload.get("search_plan") or {}
        st.subheader("Review & Approve Search Plan")
        st.write("Adjust any search parameters below or approve as-is before fetching postings:")

        with st.form("review_plan_form"):
            variants_str = st.text_input(
                "Title Variants (comma-separated, up to 3)",
                value=", ".join(plan.get("title_variants") or []),
            )
            col_a, col_b = st.columns(2)
            with col_a:
                edited_location = st.text_input(
                    "Location (where — leave blank for nationwide)",
                    value=plan.get("location") or "",
                )
                edited_days = st.number_input(
                    "Max Days Old",
                    min_value=7,
                    max_value=90,
                    value=int(plan.get("max_days_old") or 30),
                )
            with col_b:
                edited_country = st.text_input(
                    "Country Code (e.g. us, in, gb)",
                    value=plan.get("country_code") or "us",
                )
                edited_target = st.number_input(
                    "Target Postings",
                    min_value=20,
                    max_value=150,
                    value=int(plan.get("target_postings") or 50),
                )

            approved = st.form_submit_button("Approve & Fetch Postings", type="primary")

        if approved:
            config = {"configurable": {"thread_id": st.session_state.thread_id}, "max_concurrency": 2}
            edited_payload = {
                "title_variants": [v.strip() for v in variants_str.split(",") if v.strip()],
                "location": edited_location.strip(),
                "country_code": edited_country.strip(),
                "max_days_old": int(edited_days),
                "target_postings": int(edited_target),
            }
            with st.spinner("Fetching postings and generating market brief..."):
                st.session_state.result = st.session_state.graph.invoke(
                    Command(resume=edited_payload),
                    config=config,
                )
            st.rerun()
    else:
        questions = payload.get("questions") if isinstance(payload, dict) else []

        st.subheader("Clarification Needed")
        st.write("The agent paused before searching. Please answer the question(s) below:")
        for idx, question in enumerate(questions or [str(payload)], start=1):
            st.markdown(f"**{idx}.** {question}")

        with st.form("clarify_resume_form"):
            user_answer = st.text_input(
                "Your Answer",
                placeholder="e.g. Backend Software Engineer, Austin, TX",
            )
            resumed = st.form_submit_button("Submit & Resume", type="primary")

        if resumed:
            config = {"configurable": {"thread_id": st.session_state.thread_id}, "max_concurrency": 2}
            with st.spinner("Resuming run, fetching postings, and generating market brief..."):
                st.session_state.result = st.session_state.graph.invoke(
                    Command(resume=user_answer.strip()),
                    config=config,
                )
            st.rerun()

elif result:
    brief_json = result.get("brief_json")
    brief_md = result.get("brief_markdown") or ""

    if brief_md:
        st.markdown(brief_md)

    if brief_json:
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Brief (JSON)",
                data=json.dumps(brief_json, indent=2, ensure_ascii=False),
                file_name="market_brief.json",
                mime="application/json",
            )
        with col2:
            st.download_button(
                "Download Brief (Markdown)",
                data=brief_md,
                file_name="market_brief.md",
                mime="text/markdown",
            )

        with st.expander("Inspect Raw Brief JSON"):
            st.json(brief_json)

    with st.expander("Execution Run Notes"):
        for note in result.get("run_notes") or []:
            st.markdown(f"- {note}")
