"""Typed graph state schema for the Talent Market Scout Agent.

Every field in ``ScoutState`` is explicitly typed and documented so the graph's
inputs, human-in-the-loop pause/resume state, search loop, and outputs can be
traced and explained field by field.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict


class OptionalDetails(TypedDict, total=False):
    """Optional hiring qualifiers extracted from the request or user answers."""

    seniority: Optional[str]
    work_mode: Optional[Literal["remote", "on-site", "hybrid"]]
    currency: Optional[str]


class SearchPlan(TypedDict):
    """Structured search parameters produced before calling the jobs API."""

    title_variants: list[str]
    location: str
    country_code: str
    max_days_old: int
    target_postings: int
    broadened_notes: Optional[str]


class JobPosting(TypedDict):
    """Normalized job posting returned by the jobs API tool."""

    id: str
    title: str
    company: str
    location: str
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_is_predicted: bool
    created: Optional[str]
    description: str
    url: str
    contract_type: Optional[str]
    contract_time: Optional[str]


class BatchWorkerState(TypedDict):
    """Isolated payload passed to each parallel analyse_batch worker via Send()."""

    batch_index: int
    role: str
    postings_batch: list[JobPosting]


class ScoutState(TypedDict):
    """Central LangGraph state shared across all nodes in the Scout Agent.

    Fields are grouped by stage:
    1. Input & Clarification (Steps 1-2)
    2. Search Planning & Fetching (Step 3)
    3. Analysis & Structured Brief (Steps 4-5)
    4. Observability & Error Handling
    """

    # --- 1. Input & Clarification (Steps 1-2) ---
    raw_request: str
    user_id: NotRequired[str]
    role: NotRequired[Optional[str]]
    location: NotRequired[Optional[str]]
    country_code: NotRequired[str]
    optional_details: NotRequired[OptionalDetails]
    is_clear: NotRequired[bool]
    clarifying_questions: NotRequired[list[str]]
    clarifying_answers: NotRequired[Optional[str]]

    # --- 2. Search Planning & Fetching (Step 3) ---
    search_plan: NotRequired[Optional[SearchPlan]]
    auto_approve_plan: NotRequired[bool]
    postings: NotRequired[list[JobPosting]]
    fetch_attempts: NotRequired[int]
    api_total_available: NotRequired[int]

    # --- 3. Analysis & Brief (Steps 4-5) ---
    batch_results: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    analysis_results: NotRequired[Optional[dict[str, Any]]]
    brief_json: NotRequired[Optional[dict[str, Any]]]
    brief_markdown: NotRequired[Optional[str]]

    # --- 4. Observability & Error Handling ---
    # Append-only reducers so each node can emit notes/errors without overwriting prior ones.
    run_notes: NotRequired[Annotated[list[str], operator.add]]
    error_log: NotRequired[Annotated[list[str], operator.add]]
