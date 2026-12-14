"""LangGraph node implementations for Steps 1-3 of the Talent Market Scout Agent."""

from __future__ import annotations

import json
import os
from typing import Any, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.analysis import compute_demand_metrics, merge_skill_counts, normalize_compensation
from src.schemas import BatchExtractionResult, ConfidenceLevel, MarketBrief, MarketInsight, Recommendations
from src.state import BatchWorkerState, JobPosting, OptionalDetails, ScoutState, SearchPlan
from src.tools import ALL_TOOLS, deduplicate_postings, normalize_country_code, search_adzuna_jobs

MIN_POSTINGS_THRESHOLD = 25
MAX_BROADEN_RETRIES = 2
ANALYSIS_BATCH_SIZE = 25


# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------


class IntakeExtraction(BaseModel):
    """Structured parse of a hiring request and ambiguity check."""

    role: Optional[str] = Field(
        default=None,
        description="Specific job role or title (e.g. 'Data Analyst', 'Backend Software Engineer').",
    )
    location: Optional[str] = Field(
        default=None,
        description="Normalized city, state, or country for the search (e.g. 'Bangalore', 'Austin, TX').",
    )
    country_code: str = Field(
        default=None,
        description="Two-letter Adzuna country code such as 'in', 'us', 'gb', 'au', 'ca', 'de', 'sg'.",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Optional seniority level (e.g. 'junior', 'mid', 'senior', 'lead').",
    )
    work_mode: Optional[Literal["remote", "on-site", "hybrid"]] = Field(
        default=None,
        description="Optional work arrangement if specified.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Optional preferred currency code (e.g. 'INR', 'USD', 'GBP').",
    )
    is_clear: bool = Field(
        description=(
            "True if both the role specialization and location scope are clear enough to search. "
            "False if the role is overly broad (e.g. 'Engineer') or location is ambiguous (e.g. 'Texas' without city vs statewide)."
        )
    )
    ambiguity_reason: Optional[str] = Field(
        default=None,
        description="Short explanation of what is ambiguous when is_clear is False, or assumptions made.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted clarifying questions when is_clear is False; empty when True.",
    )


class SearchPlanOutput(BaseModel):
    """Structured search plan produced before querying the jobs API."""

    title_variants: list[str] = Field(
        description="2 to 3 closely related job title search queries (primary title first)."
    )
    location: str = Field(
        description="City or region string to pass to Adzuna 'where' (empty string for nationwide)."
    )
    country_code: str = Field(
        default="us",
        description="Two-letter Adzuna country code.",
    )
    max_days_old: int = Field(
        default=30,
        description="Recency window in days (typically 30).",
    )
    target_postings: int = Field(
        default=50,
        description="Target number of postings to gather (typically 50 to 100).",
    )


# ---------------------------------------------------------------------------
# LLM Factory
# ---------------------------------------------------------------------------


def _get_llm(model_override: Optional[str] = None):
    """Instantiate the configured chat model from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    model = (model_override or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")).strip()

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=0, max_retries=0, request_timeout=30.0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=0)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=0)

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")


def _get_structured_llm(schema: type[BaseModel]):
    """Build a structured-output runnable with strict json_schema, retry, and backup models."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        current_model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b").strip()
        primary = (
            _get_llm()
            .with_structured_output(schema, method="json_schema")
            .with_retry(stop_after_attempt=2)
        )
        fallbacks = [_get_llm().with_structured_output(schema, method="json_mode")]
        for backup in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"):
            if current_model != backup:
                fallbacks.append(_get_llm(backup).with_structured_output(schema, method="json_schema"))
                fallbacks.append(_get_llm(backup).with_structured_output(schema, method="json_mode"))
        return primary.with_fallbacks(fallbacks)
    return _get_llm().with_structured_output(schema).with_retry(stop_after_attempt=2)


def _get_tool_llm():
    """Bind jobs API tools to the primary model with backup Groq model fallbacks."""
    primary = _get_llm().bind_tools(ALL_TOOLS)
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        current_model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
        fallbacks = [
            _get_llm(backup).bind_tools(ALL_TOOLS)
            for backup in ("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b")
            if current_model != backup
        ]
        if fallbacks:
            return primary.with_fallbacks(fallbacks)
    return primary


def _build_optional_details(parsed: IntakeExtraction) -> OptionalDetails:
    """Extract non-empty optional qualifiers into an OptionalDetails dict."""
    details: OptionalDetails = {}
    if parsed.seniority:
        details["seniority"] = parsed.seniority.strip()
    if parsed.work_mode:
        details["work_mode"] = parsed.work_mode
    if parsed.currency:
        details["currency"] = parsed.currency.strip().upper()
    return details


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------


def intake_node(state: ScoutState, *, store: Optional[BaseStore] = None) -> dict[str, Any]:
    """Step 1: Parse the hiring request and decide if clarification is needed."""
    raw_request = state["raw_request"].strip()
    user_id = (state.get("user_id") or "default-csm").strip()
    structured_llm = _get_structured_llm(IntakeExtraction)

    system_prompt = (
        "You are a recruiting market analyst parsing a hiring request. "
        "Respond with valid JSON matching the requested schema.\n"
        "Extract role, location, two-letter Adzuna country_code ('in' for India, 'us' for USA, "
        "'gb' for UK, etc.), and any optional details (seniority, work_mode, currency).\n\n"
        "Clarity rules:\n"
        "- Set is_clear=False ONLY when the role discipline is genuinely ambiguous (e.g. 'Engineer', "
        "'Manager', 'Developer' without domain) OR the location scope is ambiguous (e.g. a whole large "
        "state like 'Texas' where city vs statewide matters, or missing location).\n"
        "- Set is_clear=True when both the role and a specific city/region (or explicit remote scope) "
        "are given, such as 'Data Analyst, Bangalore' or 'Senior Backend Engineer, Austin TX'. Do NOT "
        "mark a clear request ambiguous just because salary currency or seniority was omitted.\n"
        "- When is_clear=False, provide 1 to 3 short, targeted clarifying_questions."
    )

    parsed: IntakeExtraction = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Hiring request: {raw_request}"),
        ]
    )

    country_code = normalize_country_code(parsed.country_code)
    questions = [q.strip() for q in parsed.clarifying_questions if q.strip()][:3]

    if not parsed.is_clear and not questions:
        questions = [
            "Could you specify the exact role specialization and target city (or remote scope)?"
        ]

    optional_details = {**state.get("optional_details", {}), **_build_optional_details(parsed)}
    notes = [
        f"Intake parsed role={parsed.role!r}, location={parsed.location!r}, "
        f"country={country_code}, is_clear={parsed.is_clear}."
    ]
    if parsed.ambiguity_reason and not parsed.is_clear:
        notes[0] += f" Reason: {parsed.ambiguity_reason}"

    if not optional_details.get("currency") and store is not None:
        saved = store.get(("preferences", user_id), "user_prefs")
        saved_currency = (saved.value or {}).get("preferred_currency") if saved else None
        if saved_currency:
            optional_details["currency"] = str(saved_currency).upper()
            notes.append(
                f"Loaded saved currency preference '{optional_details['currency']}' "
                f"from LangGraph Store for user '{user_id}'."
            )

    return {
        "user_id": user_id,
        "role": parsed.role,
        "location": parsed.location,
        "country_code": country_code,
        "optional_details": optional_details,
        "is_clear": parsed.is_clear,
        "clarifying_questions": [] if parsed.is_clear else questions,
        "fetch_attempts": state.get("fetch_attempts", 0),
        "postings": state.get("postings", []),
        "run_notes": notes,
    }


def clarify_node(state: ScoutState) -> dict[str, Any]:
    """Step 2 (HITL): Pause with clarifying questions and merge user answers on resume."""
    questions = state.get("clarifying_questions") or [
        "Please clarify the specific role specialization and target location."
    ]

    # interrupt() must precede any side effects or LLM calls because the node
    # re-executes from the top when resumed via Command(resume=...).
    user_response = interrupt(
        {
            "questions": questions,
            "extracted_role": state.get("role"),
            "extracted_location": state.get("location"),
        }
    )

    answer_text = (
        user_response
        if isinstance(user_response, str)
        else json.dumps(user_response, ensure_ascii=False)
    ).strip()

    structured_llm = _get_structured_llm(IntakeExtraction)
    system_prompt = (
        "You are merging an initial hiring request with the user's clarifying answers. "
        "Respond with valid JSON matching the requested schema.\n"
        "Produce a resolved role, location, Adzuna two-letter country_code, and optional details.\n"
        "Always set is_clear=True and leave clarifying_questions empty.\n"
        "If the user's answer is still brief or vague (e.g. 'anywhere' or 'any level'), make the "
        "most practical default choice and explain the assumption in ambiguity_reason."
    )
    user_prompt = (
        f"Original request: {state['raw_request']}\n"
        f"Questions asked: {questions}\n"
        f"User answers: {answer_text or '(no details provided)'}"
    )

    resolved: IntakeExtraction = structured_llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    country_code = normalize_country_code(resolved.country_code)
    merged_details = {**state.get("optional_details", {}), **_build_optional_details(resolved)}

    notes = [
        f"Clarifying Q&A -> Questions: {questions} | Answer: {answer_text or '(empty)'}",
        f"Resolved search target: role={resolved.role!r}, location={resolved.location!r}, country={country_code}.",
    ]
    if resolved.ambiguity_reason:
        notes.append(f"Clarification assumption: {resolved.ambiguity_reason}")

    return {
        "role": resolved.role or state.get("role") or state["raw_request"],
        "location": resolved.location if resolved.location is not None else state.get("location"),
        "country_code": country_code,
        "optional_details": merged_details,
        "clarifying_answers": answer_text,
        "is_clear": True,
        "run_notes": notes,
    }


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3a: Draft a structured search plan (title variants, location, date window)."""
    role = (state.get("role") or state["raw_request"]).strip()
    location = (state.get("location") or "").strip()
    country_code = normalize_country_code(state.get("country_code", "us"))
    optional_details = state.get("optional_details") or {}

    structured_llm = _get_structured_llm(SearchPlanOutput)
    system_prompt = (
        "Create a concise job-board search plan for Adzuna. "
        "Respond with valid JSON matching the requested schema.\n"
        "- Provide 2 to 3 realistic job title_variants (starting with the exact target role, plus close synonyms).\n"
        "- Set location to the target city/region for Adzuna's 'where' parameter (or empty string if nationwide/remote).\n"
        "- Use the provided country_code, max_days_old=30, and target_postings=50."
    )
    user_prompt = (
        f"Role: {role}\n"
        f"Location: {location or '(unspecified)'}\n"
        f"Country code: {country_code}\n"
        f"Optional details: {json.dumps(optional_details)}"
    )

    plan_out: SearchPlanOutput = structured_llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    variants = [v.strip() for v in plan_out.title_variants if v.strip()][:3]
    if not variants:
        variants = [role]

    search_plan = SearchPlan(
        title_variants=variants,
        location=plan_out.location.strip(),
        country_code=normalize_country_code(plan_out.country_code or country_code),
        max_days_old=max(7, min(int(plan_out.max_days_old), 90)),
        target_postings=max(20, min(int(plan_out.target_postings), 150)),
        broadened_notes=None,
    )

    return {
        "search_plan": search_plan,
        "run_notes": [
            f"Search plan: titles={search_plan['title_variants']}, "
            f"where={search_plan['location']!r}, country={search_plan['country_code']}, "
            f"max_days_old={search_plan['max_days_old']}, target={search_plan['target_postings']}."
        ],
    }


def review_plan_node(state: ScoutState) -> dict[str, Any]:
    """Step 3a-HITL: Pause for the user to approve or edit the search plan before fetching."""
    plan = state.get("search_plan")
    if not plan or state.get("auto_approve_plan", False):
        return {}

    # interrupt() runs first so resuming via Command(resume=...) does not re-trigger planning.
    decision = interrupt(
        {
            "type": "review_search_plan",
            "message": "Review, approve, or edit the search plan before fetching job postings.",
            "search_plan": plan,
        }
    )

    if decision is None or decision is True:
        return {"run_notes": ["Search plan approved by user as-is."]}

    parsed_edits: Optional[dict[str, Any]] = None
    if isinstance(decision, dict):
        parsed_edits = decision
    elif isinstance(decision, str):
        text = decision.strip()
        if not text or text.lower() in {"approve", "approved", "ok", "yes", "y"}:
            return {"run_notes": ["Search plan approved by user as-is."]}
        try:
            maybe_json = json.loads(text)
            if isinstance(maybe_json, dict):
                parsed_edits = maybe_json
        except ValueError:
            parsed_edits = None

        if parsed_edits is None:
            structured_llm = _get_structured_llm(SearchPlanOutput)
            system_prompt = (
                "Update the provided Adzuna search plan according to the user's edit request. "
                "Respond with valid JSON matching the requested schema."
            )
            user_prompt = (
                f"Current search plan:\n{json.dumps(plan, indent=2)}\n\n"
                f"User edit instructions: {text}"
            )
            edited: SearchPlanOutput = structured_llm.invoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            )
            parsed_edits = edited.model_dump()

    if not parsed_edits:
        return {"run_notes": ["Search plan approved by user as-is."]}

    raw_variants = parsed_edits.get("title_variants", plan["title_variants"])
    if isinstance(raw_variants, str):
        variants = [v.strip() for v in raw_variants.split(",") if v.strip()][:3]
    else:
        variants = [str(v).strip() for v in raw_variants if str(v).strip()][:3]
    if not variants:
        variants = plan["title_variants"]

    updated_plan = SearchPlan(
        title_variants=variants,
        location=str(parsed_edits.get("location", plan["location"])).strip(),
        country_code=normalize_country_code(
            str(parsed_edits.get("country_code", plan["country_code"]))
        ),
        max_days_old=max(7, min(int(parsed_edits.get("max_days_old", plan["max_days_old"])), 90)),
        target_postings=max(
            20, min(int(parsed_edits.get("target_postings", plan["target_postings"])), 150)
        ),
        broadened_notes=plan.get("broadened_notes"),
    )

    return {
        "search_plan": updated_plan,
        "run_notes": [
            f"Search plan updated by user: titles={updated_plan['title_variants']}, "
            f"where={updated_plan['location']!r}, country={updated_plan['country_code']}, "
            f"max_days_old={updated_plan['max_days_old']}, target={updated_plan['target_postings']}."
        ],
    }


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Step 3b: Use LLM tool calling against search_adzuna_jobs and deduplicate postings."""
    search_plan = state.get("search_plan")
    if not search_plan:
        return {
            "fetch_attempts": state.get("fetch_attempts", 0) + 1,
            "error_log": ["fetch_postings_node called without a search_plan."],
        }

    attempt = state.get("fetch_attempts", 0) + 1
    existing_postings = list(state.get("postings") or [])
    prev_total_available = int(state.get("api_total_available") or 0)

    llm_with_tools = _get_tool_llm()
    page_hint = (
        "Also consider fetching page=2 if previous results were smaller than total_available."
        if attempt > 1 and prev_total_available > len(existing_postings)
        else "Use page=1."
    )
    system_prompt = (
        "You have access to the `search_adzuna_jobs` tool.\n"
        "Emit parallel `search_adzuna_jobs` tool calls — one call for EACH title variant in "
        "title_variants (up to 3 calls) — using the plan's location (where), country, max_days_old, "
        f"and results_per_page=50. {page_hint}"
    )
    user_prompt = f"Execute this search plan:\n{json.dumps(search_plan, indent=2)}"

    ai_msg = llm_with_tools.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])

    collected: list[JobPosting] = list(existing_postings)
    errors: list[str] = []
    api_totals: list[int] = []
    calls_executed = 0

    if not tool_calls:
        # Defensive fallback if the model omits tool calls so the run remains resilient.
        tool_calls = [
            {
                "name": "search_adzuna_jobs",
                "args": {
                    "what": variant,
                    "where": search_plan["location"],
                    "country": search_plan["country_code"],
                    "results_per_page": 50,
                    "page": 1,
                    "max_days_old": search_plan["max_days_old"],
                },
            }
            for variant in search_plan["title_variants"][:3]
        ]

    for tc in tool_calls:
        if tc.get("name") != "search_adzuna_jobs":
            continue
        result = search_adzuna_jobs.invoke(tc.get("args") or {})
        calls_executed += 1
        if result.get("status") == "ok":
            collected.extend(result.get("postings") or [])
            api_totals.append(int(result.get("total_available") or 0))
        else:
            errors.append(str(result.get("error") or "Unknown search_adzuna_jobs failure"))

    deduped = deduplicate_postings(collected)
    max_total_available = max(api_totals) if api_totals else prev_total_available

    notes = [
        f"Fetch attempt #{attempt}: executed {calls_executed} tool call(s), "
        f"collected {len(deduped)} cumulative unique posting(s)"
        + (f" (Adzuna reported totals: {api_totals})." if api_totals else ".")
    ]
    if attempt > MAX_BROADEN_RETRIES and len(deduped) < MIN_POSTINGS_THRESHOLD:
        notes.append(
            f"Reached max {MAX_BROADEN_RETRIES} broaden retries with {len(deduped)} posting(s) "
            f"(below threshold {MIN_POSTINGS_THRESHOLD}); continuing with available postings."
        )

    update: dict[str, Any] = {
        "postings": deduped,
        "fetch_attempts": attempt,
        "api_total_available": max_total_available,
        "run_notes": notes,
    }
    if errors:
        update["error_log"] = errors
    return update


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Step 3c: Broaden title variants, location scope, and recency window after low results."""
    current_plan = state.get("search_plan") or {}
    retry_number = max(1, int(state.get("fetch_attempts", 1)))
    role = (state.get("role") or state["raw_request"]).strip()
    country_code = normalize_country_code(
        current_plan.get("country_code") or state.get("country_code", "us")
    )
    current_count = len(state.get("postings") or [])

    structured_llm = _get_structured_llm(SearchPlanOutput)

    if retry_number == 1:
        escalation_guidance = (
            "This is Broaden Retry #1 of 2.\n"
            "- Propose 3 broader or adjacent job title variants (e.g., drop narrow modifiers).\n"
            "- If location is a specific city, widen it to its real state or region name "
            "(e.g. 'Austin, TX' -> 'Texas'; never append words like 'metro').\n"
            "- Set max_days_old to 60."
        )
        min_days = 60
    else:
        escalation_guidance = (
            "This is Broaden Retry #2 of 2 (final broadening).\n"
            "- Use broad, high-volume parent role titles (e.g., 'Software Engineer' instead of 'Backend Software Engineer').\n"
            "- Set location to empty string '' for nationwide search within country_code.\n"
            "- Set max_days_old to 90."
        )
        min_days = 90

    system_prompt = (
        "The previous job search returned too few postings. Broaden the search plan. "
        "Respond with valid JSON matching the requested schema.\n"
        f"{escalation_guidance}"
    )
    user_prompt = (
        f"Target role: {role}\n"
        f"Postings collected so far: {current_count} (minimum target: {MIN_POSTINGS_THRESHOLD})\n"
        f"Previous search plan: {json.dumps(current_plan)}"
    )

    broadened: SearchPlanOutput = structured_llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    variants = [v.strip() for v in broadened.title_variants if v.strip()][:3]
    if not variants:
        variants = [role]

    new_location = "" if retry_number >= 2 else broadened.location.strip()
    new_days = max(min_days, min(int(broadened.max_days_old), 120))
    reason = (
        f"Retry #{retry_number}: found {current_count} (< {MIN_POSTINGS_THRESHOLD}); "
        f"broadened titles={variants}, where={new_location or '(nationwide)'!r}, "
        f"max_days_old={new_days}."
    )

    updated_plan = SearchPlan(
        title_variants=variants,
        location=new_location,
        country_code=normalize_country_code(broadened.country_code or country_code),
        max_days_old=new_days,
        target_postings=int(current_plan.get("target_postings") or 50),
        broadened_notes=reason,
    )

    return {
        "search_plan": updated_plan,
        "run_notes": [f"Broadened search ({reason})"],
    }


def prepare_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Step 4a: Prepare batch dispatch after fetching finishes."""
    postings = state.get("postings") or []
    batch_count = (len(postings) + ANALYSIS_BATCH_SIZE - 1) // ANALYSIS_BATCH_SIZE if postings else 0
    return {
        "run_notes": [
            f"Dispatching {len(postings)} unique posting(s) across {batch_count} analysis batch(es) "
            f"(batch_size={ANALYSIS_BATCH_SIZE})."
        ]
    }


def analyse_batch_node(state: BatchWorkerState) -> dict[str, Any]:
    """Step 4b (Send worker): Extract skills, relevance, and trends for one posting batch."""
    batch_index = state["batch_index"]
    role = state["role"]
    batch = state["postings_batch"]

    compact_rows = [
        {
            "id": p.get("id", ""),
            "title": p.get("title", ""),
            "company": p.get("company", ""),
            "description": (p.get("description") or "")[:350],
        }
        for p in batch
    ]

    structured_llm = _get_structured_llm(BatchExtractionResult)
    system_prompt = (
        "You are analysing a batch of job postings for a specific target role. "
        "Respond with valid JSON matching this exact structure:\n"
        '{"relevant_count": <int>, "irrelevant_ids": [<str>], '
        '"skills": [{"skill": "<name>", "posting_count": <int>}], '
        '"batch_observations": [<str>]}\n\n'
        "1. Count how many postings are genuinely relevant to the target role (relevant_count) "
        "and list IDs of clearly off-target postings in irrelevant_ids.\n"
        "2. Populate `skills` with the 5-15 most requested technical, domain, and tool skills "
        "from the relevant postings (never leave `skills` empty if postings mention tools or skills).\n"
        "   CRITICAL: Count each skill AT MOST ONCE per posting (1 <= posting_count <= relevant_count), "
        "and merge obvious spelling variants (e.g., Postgres / PostgreSQL -> PostgreSQL).\n"
        "3. Add 1 to 3 concise batch_observations (seniority mix, remote/hybrid, domain demand)."
    )
    user_prompt = (
        f"Target role: {role}\n"
        f"Batch #{batch_index + 1} ({len(batch)} postings):\n"
        f"{json.dumps(compact_rows, ensure_ascii=False)}"
    )

    try:
        parsed: BatchExtractionResult = structured_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        skill_counts = {
            item.skill.strip(): min(item.posting_count, len(batch))
            for item in parsed.skills
            if item.skill.strip()
        }
        return {
            "batch_results": [
                {
                    "batch_index": batch_index,
                    "batch_size": len(batch),
                    "relevant_count": min(parsed.relevant_count, len(batch)),
                    "irrelevant_ids": parsed.irrelevant_ids,
                    "skill_counts": skill_counts,
                    "observations": parsed.batch_observations,
                }
            ]
        }
    except Exception as exc:
        return {
            "batch_results": [],
            "error_log": [f"Batch #{batch_index + 1} analysis failed: {exc}"],
        }


def merge_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Step 4c: Merge deterministic demand/pay metrics with batched LLM skill extractions."""
    all_postings = list(state.get("postings") or [])
    batch_results = list(state.get("batch_results") or [])

    irrelevant_id_set = {
        str(pid)
        for batch in batch_results
        for pid in (batch.get("irrelevant_ids") or [])
        if pid
    }
    relevant_postings = [
        p for p in all_postings if str(p.get("id") or "") not in irrelevant_id_set
    ]

    filter_note: Optional[str] = None
    if all_postings and not relevant_postings:
        relevant_postings = all_postings
        filter_note = (
            "All postings were flagged irrelevant by batch review; retained full fetched set "
            "and marked evidence as low confidence."
        )

    country_code = normalize_country_code(state.get("country_code", "us"))
    preferred_currency = (state.get("optional_details") or {}).get("currency")

    demand = compute_demand_metrics(relevant_postings)
    compensation = normalize_compensation(
        relevant_postings,
        country_code=country_code,
        preferred_currency=preferred_currency,
    )

    skill_maps = [batch.get("skill_counts") or {} for batch in batch_results]
    top_skills = merge_skill_counts(
        skill_maps,
        max_postings=len(relevant_postings),
        top_n=15,
    )

    observations = [
        obs.strip()
        for batch in batch_results
        for obs in (batch.get("observations") or [])
        if obs and obs.strip()
    ]

    analysis_results = {
        "total_fetched_postings": len(all_postings),
        "filtered_irrelevant_count": len(all_postings) - len(relevant_postings),
        "relevant_postings_analysed": len(relevant_postings),
        "batches_merged": len(batch_results),
        "demand": demand,
        "compensation": compensation,
        "top_skills": top_skills,
        "observations": observations[:10],
    }

    notes = [
        f"Merged {len(batch_results)} batch(es): {len(relevant_postings)} relevant postings analysed, "
        f"{compensation['disclosed_count']} disclosed salaries "
        f"({compensation['disclosure_share_pct']}%), {len(top_skills)} top skills extracted."
    ]
    if filter_note:
        notes.append(filter_note)

    return {
        "analysis_results": analysis_results,
        "run_notes": notes,
    }


def _cap_confidence(
    requested: ConfidenceLevel,
    *,
    category: str,
    posting_count: int,
    disclosed_count: int,
    total_relevant: int,
) -> ConfidenceLevel:
    """Enforce documented confidence thresholds so ratings match real sample sizes."""
    effective_n = min(posting_count, total_relevant) if total_relevant > 0 else 0
    if category == "Compensation":
        if disclosed_count < 3:
            return "Low"
        if disclosed_count < 10 and requested == "High":
            return "Medium"
        return requested

    if effective_n < 10:
        return "Low"
    if effective_n < 25 and requested == "High":
        return "Medium"
    return requested


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief into readable client-ready Markdown."""
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** **{brief.hiring_outlook}** — {brief.hiring_outlook_reason}",
        "",
        "## Market Summary",
        brief.summary,
        "",
        "## Key Insights",
    ]
    for item in brief.insights:
        lines.append(
            f"- **[{item.category} | {item.confidence} confidence | {item.posting_count} postings]** "
            f"{item.finding}"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_to_lead_with) or 'N/A'}",
            "",
            "## Run Notes",
        ]
    )
    for note in brief.run_notes:
        lines.append(f"- {note}")

    lines.extend(
        [
            "",
            "_Confidence thresholds: High = >=25 postings (>=10 disclosed salaries for pay); "
            "Medium = 10-24 postings (3-9 disclosed salaries); Low = <10 postings (<3 disclosed salaries)._",
        ]
    )
    return "\n".join(lines)


def write_brief_node(state: ScoutState, *, store: Optional[BaseStore] = None) -> dict[str, Any]:
    """Step 5: Generate the structured MarketBrief (JSON + Markdown) from verified analysis."""
    user_id = (state.get("user_id") or "default-csm").strip()
    role = (state.get("role") or state["raw_request"]).strip()
    location = (state.get("location") or "Unspecified").strip() or "Nationwide"
    analysis = state.get("analysis_results") or {}
    verified_notes = list(state.get("run_notes") or [])
    errors = list(state.get("error_log") or [])
    relevant_total = int(analysis.get("relevant_postings_analysed") or 0)
    comp = analysis.get("compensation") or {}
    disclosed_count = int(comp.get("disclosed_count") or 0)

    preferred_currency = (state.get("optional_details") or {}).get("currency")
    if preferred_currency and store is not None:
        store.put(
            ("preferences", user_id),
            "user_prefs",
            {"preferred_currency": str(preferred_currency).upper()},
        )

    if relevant_total == 0:
        fallback_brief = MarketBrief(
            role=role,
            location=location,
            summary=(
                f"No active job postings were retrieved for {role} in {location} even after "
                "broadening the search criteria up to the maximum retry limit. Market benchmarks "
                "cannot be established reliably from live postings alone."
            ),
            insights=[
                MarketInsight(
                    category="Demand",
                    finding=f"Zero matching postings were returned for {role} across initial and broadened searches.",
                    confidence="Low",
                    posting_count=0,
                )
            ],
            recommendations=Recommendations(
                suggested_job_title=role,
                salary_band="Not established (0 postings retrieved with disclosed compensation).",
                top_skills_to_lead_with=[],
            ),
            hiring_outlook="Hard to fill",
            hiring_outlook_reason="Zero relevant postings retrieved after broadening; verify role title or expand target geography.",
            run_notes=verified_notes + errors,
        )
        return {
            "brief_json": fallback_brief.model_dump(),
            "brief_markdown": render_brief_markdown(fallback_brief),
            "run_notes": ["Generated low-confidence fallback brief due to 0 retrieved postings."],
        }

    structured_llm = _get_structured_llm(MarketBrief)
    system_prompt = (
        "You are a senior recruiting market strategist writing a concise, evidence-backed Talent Market Brief "
        "for a customer success manager to share with a client. "
        "Respond with valid JSON matching the requested schema.\n\n"
        "STRICT GROUNDING RULES:\n"
        "- Use ONLY the numbers, employers, salaries, and skills present in analysis_results. Never invent stats.\n"
        "- Summary: 2-3 crisp sentences covering volume, pay transparency/range, and skill demand.\n"
        "- Insights: include 4-6 insights covering Demand, Compensation, Skills, and Market Dynamics.\n"
        "  Every insight MUST specify `posting_count` <= relevant_postings_analysed:\n"
        "    * For Demand, Skills, and Market Dynamics insights, set `posting_count` to the total sample "
        "evaluated (i.e. relevant_postings_analysed) when reporting across the full dataset.\n"
        "    * For Compensation insights, set `posting_count` to `disclosed_count` if citing disclosed pay "
        "(or `predicted_count` if citing predicted pay).\n"
        "  Confidence thresholds:\n"
        "    * High: >= 25 postings (and >= 10 disclosed salaries for Compensation)\n"
        "    * Medium: 10-24 postings (or 3-9 disclosed salaries for Compensation)\n"
        "    * Low: < 10 postings (or < 3 disclosed salaries for Compensation)\n"
        "- Recommendations: provide a clear suggested_job_title, salary_band in the normalized currency & annual period "
        "(state clearly if pay disclosure is thin/absent), and 5-8 top_skills_to_lead_with.\n"
        "- Hiring outlook: choose EXACTLY one of 'Favourable', 'Competitive', or 'Hard to fill' with a one-line reason.\n"
        "- Run notes: summarize ONLY facts from the verified run log (clarifying Q&A if any, postings analysed, "
        "actual broaden retries if any, and real assumptions). Do NOT claim the search was broadened unless "
        "the verified run log reports a Broadened search."
    )
    user_prompt = (
        f"Role: {role}\n"
        f"Location: {location}\n"
        f"Optional details: {json.dumps(state.get('optional_details') or {})}\n"
        f"Clarifying questions asked: {json.dumps(state.get('clarifying_questions') or [])}\n"
        f"Clarifying answers: {state.get('clarifying_answers') or 'None (request was clear)'}\n"
        f"Analysis results:\n{json.dumps(analysis, indent=2)}\n"
        f"Verified run log:\n{json.dumps(verified_notes, indent=2)}"
    )

    try:
        brief: MarketBrief = structured_llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
    except Exception as exc:
        errors.append(f"Brief LLM fallback activated: {exc}")
        demand = analysis.get("demand") or {}
        top_skills = [s["skill"] for s in (analysis.get("top_skills") or [])[:6]]
        stats = comp.get("disclosed_salary_stats") or {}
        currency = comp.get("currency", "USD")
        band = (
            f"{currency} {stats['p25']:,.0f} - {stats['p75']:,.0f} per year "
            f"(median {stats['median']:,.0f}; {disclosed_count} disclosed)"
            if stats
            else f"Not established ({disclosed_count} disclosed salaries)."
        )
        brief = MarketBrief(
            role=role,
            location=location,
            summary=(
                f"Analysed {relevant_total} relevant postings for {role} in {location} "
                f"across {demand.get('unique_named_employers', 0)} named employers. "
                f"Pay disclosure is {comp.get('disclosure_share_pct', 0.0)}% ({disclosed_count} postings)."
            ),
            insights=[
                MarketInsight(
                    category="Demand",
                    finding=f"Analysed {relevant_total} relevant postings across {demand.get('unique_named_employers', 0)} named employers.",
                    confidence="High" if relevant_total >= 25 else "Medium" if relevant_total >= 10 else "Low",
                    posting_count=relevant_total,
                ),
                MarketInsight(
                    category="Compensation",
                    finding=f"Pay disclosure rate is {comp.get('disclosure_share_pct', 0.0)}% ({disclosed_count} postings); {band}",
                    confidence="High" if disclosed_count >= 10 else "Medium" if disclosed_count >= 3 else "Low",
                    posting_count=disclosed_count,
                ),
            ],
            recommendations=Recommendations(
                suggested_job_title=role,
                salary_band=band,
                top_skills_to_lead_with=top_skills,
            ),
            hiring_outlook="Competitive" if relevant_total >= 20 else "Hard to fill",
            hiring_outlook_reason="Generated from deterministic posting metrics after LLM brief generation fallback.",
            run_notes=verified_notes,
        )

    calibrated_insights = []
    for insight in brief.insights:
        capped_count = min(max(0, insight.posting_count), relevant_total)
        if insight.category == "Compensation" and disclosed_count > 0 and capped_count > disclosed_count:
            # Keep compensation posting count accurate if referring to disclosed pay
            if "disclos" in insight.finding.lower() or "median" in insight.finding.lower() or "p25" in insight.finding.lower():
                capped_count = disclosed_count
        calibrated_conf = _cap_confidence(
            insight.confidence,
            category=insight.category,
            posting_count=capped_count,
            disclosed_count=disclosed_count,
            total_relevant=relevant_total,
        )
        calibrated_insights.append(
            MarketInsight(
                category=insight.category,
                finding=insight.finding,
                confidence=calibrated_conf,
                posting_count=capped_count,
            )
        )

    combined_notes = list(dict.fromkeys([*verified_notes, *brief.run_notes, *errors]))
    final_brief = MarketBrief(
        role=role,
        location=location,
        summary=brief.summary,
        insights=calibrated_insights,
        recommendations=brief.recommendations,
        hiring_outlook=brief.hiring_outlook,
        hiring_outlook_reason=brief.hiring_outlook_reason,
        run_notes=combined_notes,
    )

    return {
        "brief_json": final_brief.model_dump(),
        "brief_markdown": render_brief_markdown(final_brief),
        "run_notes": ["Generated final MarketBrief (JSON + Markdown)."],
    }
