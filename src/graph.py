"""LangGraph StateGraph assembly for the Talent Market Scout Agent."""

from __future__ import annotations

from typing import Literal, Optional, Union

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from src.nodes import (
    ANALYSIS_BATCH_SIZE,
    MAX_BROADEN_RETRIES,
    MIN_POSTINGS_THRESHOLD,
    analyse_batch_node,
    broaden_search_node,
    clarify_node,
    fetch_postings_node,
    intake_node,
    merge_analysis_node,
    plan_search_node,
    prepare_analysis_node,
    review_plan_node,
    write_brief_node,
)
from src.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Route ambiguous requests to the HITL clarify pause, or straight to planning."""
    if not state.get("is_clear", False):
        return "clarify"
    return "plan_search"


def route_after_fetch(state: ScoutState) -> Literal["broaden_search", "prepare_analysis"]:
    """Broaden and retry at most twice if fewer than MIN_POSTINGS_THRESHOLD postings exist."""
    postings_count = len(state.get("postings") or [])
    fetch_attempts = int(state.get("fetch_attempts") or 0)

    if postings_count < MIN_POSTINGS_THRESHOLD and fetch_attempts <= MAX_BROADEN_RETRIES:
        return "broaden_search"
    return "prepare_analysis"


def fan_out_analysis_batches(state: ScoutState) -> Union[list[Send], Literal["merge_analysis"]]:
    """Split postings into parallel Send() workers so >200 postings stay inside context limits."""
    postings = state.get("postings") or []
    if not postings:
        return "merge_analysis"

    role = (state.get("role") or state["raw_request"]).strip()
    chunks = [
        postings[i : i + ANALYSIS_BATCH_SIZE]
        for i in range(0, len(postings), ANALYSIS_BATCH_SIZE)
    ]
    return [
        Send(
            "analyse_batch",
            {
                "batch_index": idx,
                "role": role,
                "postings_batch": chunk,
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


def build_graph(
    checkpointer: Optional[BaseCheckpointSaver] = None,
    store: Optional[BaseStore] = None,
):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("review_plan", review_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("prepare_analysis", prepare_analysis_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "review_plan")
    builder.add_edge("review_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "prepare_analysis": "prepare_analysis",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "prepare_analysis",
        fan_out_analysis_batches,
        ["analyse_batch", "merge_analysis"],
    )
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store if store is not None else InMemoryStore(),
    )
