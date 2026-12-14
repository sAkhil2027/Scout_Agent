"""Unit and integration tests for LangGraph routing, HITL pause/resume, Send batching, and edge cases."""

from __future__ import annotations

from types import SimpleNamespace

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.graph import build_graph, fan_out_analysis_batches, route_after_fetch, route_after_intake
from src.nodes import (
    ANALYSIS_BATCH_SIZE,
    IntakeExtraction,
    SearchPlanOutput,
    _cap_confidence,
    merge_analysis_node,
    write_brief_node,
)
from src.schemas import BatchExtractionResult, MarketBrief, MarketInsight, Recommendations, SkillCountItem


def test_route_after_intake() -> None:
    assert route_after_intake({"raw_request": "Engineer, Texas", "is_clear": False}) == "clarify"
    assert route_after_intake({"raw_request": "Data Analyst, Bangalore", "is_clear": True}) == "plan_search"


def test_route_after_fetch_caps_retries_at_two() -> None:
    assert route_after_fetch({"raw_request": "x", "postings": [{}] * 10, "fetch_attempts": 1}) == "broaden_search"
    assert route_after_fetch({"raw_request": "x", "postings": [{}] * 10, "fetch_attempts": 2}) == "broaden_search"
    assert route_after_fetch({"raw_request": "x", "postings": [{}] * 10, "fetch_attempts": 3}) == "prepare_analysis"
    assert route_after_fetch({"raw_request": "x", "postings": [{}] * 25, "fetch_attempts": 1}) == "prepare_analysis"


def test_fan_out_over_200_postings_with_send() -> None:
    assert fan_out_analysis_batches({"raw_request": "x", "postings": []}) == "merge_analysis"

    postings = [{"id": str(i), "title": "SWE", "company": f"Co{i % 5}"} for i in range(220)]
    sends = fan_out_analysis_batches({"raw_request": "SWE, US", "role": "SWE", "postings": postings})
    expected_batches = (220 + ANALYSIS_BATCH_SIZE - 1) // ANALYSIS_BATCH_SIZE
    assert len(sends) == expected_batches
    assert sum(len(s.arg["postings_batch"]) for s in sends) == 220


def test_confidence_cap_thresholds() -> None:
    assert _cap_confidence("High", category="Compensation", posting_count=40, disclosed_count=2, total_relevant=40) == "Low"
    assert _cap_confidence("High", category="Compensation", posting_count=6, disclosed_count=6, total_relevant=40) == "Medium"
    assert _cap_confidence("High", category="Compensation", posting_count=12, disclosed_count=12, total_relevant=40) == "High"
    assert _cap_confidence("High", category="Demand", posting_count=8, disclosed_count=0, total_relevant=40) == "Low"
    assert _cap_confidence("High", category="Demand", posting_count=15, disclosed_count=0, total_relevant=40) == "Medium"


def test_zero_posting_fallback_brief() -> None:
    out = write_brief_node(
        {
            "raw_request": "Unicorn Engineer, Mars",
            "role": "Unicorn Engineer",
            "location": "Mars",
            "analysis_results": {"relevant_postings_analysed": 0, "compensation": {"disclosed_count": 0}},
            "run_notes": ["Reached max 2 broaden retries with 0 posting(s)."],
        }
    )
    assert out["brief_json"]["hiring_outlook"] == "Hard to fill"
    assert out["brief_json"]["insights"][0]["confidence"] == "Low"
    assert "Zero matching postings" in out["brief_markdown"]


def test_end_to_end_hitl_with_vague_clarification_answer(monkeypatch) -> None:
    class FakeLLM:
        def __init__(self, schema=None):
            self.schema = schema

        def with_structured_output(self, schema, **_kwargs):
            return FakeLLM(schema)

        def with_retry(self, **_kwargs):
            return self

        def with_fallbacks(self, *_args, **_kwargs):
            return self

        def bind_tools(self, *_args, **_kwargs):
            return self

        def invoke(self, messages):
            content = " ".join(m.content for m in messages)
            if self.schema is IntakeExtraction:
                if "User answers:" in content:
                    # Simulate handling a vague answer ("anything") cleanly with an assumption
                    return IntakeExtraction(
                        role="Software Developer",
                        location="United States",
                        country_code="us",
                        is_clear=True,
                        ambiguity_reason="User replied 'anything'; defaulted to nationwide Software Developer.",
                        clarifying_questions=[],
                    )
                return IntakeExtraction(
                    role="Developer",
                    location=None,
                    country_code="us",
                    is_clear=False,
                    ambiguity_reason="Role specialty and location are unspecified.",
                    clarifying_questions=["Which developer domain and city are you hiring in?"],
                )
            if self.schema is SearchPlanOutput:
                return SearchPlanOutput(
                    title_variants=["Software Developer"],
                    location="",
                    country_code="us",
                    max_days_old=30,
                    target_postings=50,
                )
            if self.schema is BatchExtractionResult:
                return BatchExtractionResult(
                    relevant_count=26,
                    irrelevant_ids=[],
                    skills=[SkillCountItem(skill="Python", posting_count=20)],
                    batch_observations=["Strong demand for full-stack Python experience."],
                )
            if self.schema is MarketBrief:
                return MarketBrief(
                    role="Software Developer",
                    location="United States",
                    summary="National Software Developer market shows steady demand across 26 postings.",
                    insights=[
                        MarketInsight(
                            category="Demand",
                            finding="26 relevant postings retrieved across mocked search.",
                            confidence="High",
                            posting_count=26,
                        )
                    ],
                    recommendations=Recommendations(
                        suggested_job_title="Software Developer",
                        salary_band="USD 120,000 - 150,000 per year",
                        top_skills_to_lead_with=["Python", "SQL"],
                    ),
                    hiring_outlook="Competitive",
                    hiring_outlook_reason="Steady nationwide demand across multiple tech hubs.",
                    run_notes=["Analysed 26 postings."],
                )
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"what": "Software Developer", "where": "", "country": "us"},
                    }
                ]
            )

    fake_postings = [
        {
            "id": str(i),
            "title": "Software Developer",
            "company": f"Co{i}",
            "location": "US",
            "salary_min": 120000.0,
            "salary_max": 150000.0,
            "salary_is_predicted": False,
            "created": "2026-12-10T00:00:00Z",
            "description": "Python SQL",
            "url": "",
            "contract_type": None,
            "contract_time": None,
        }
        for i in range(26)
    ]

    monkeypatch.setattr("src.nodes._get_llm", lambda *_args, **_kwargs: FakeLLM())
    monkeypatch.setattr(
        "src.nodes.search_adzuna_jobs",
        SimpleNamespace(
            invoke=lambda *_args, **_kwargs: {
                "status": "ok",
                "total_available": 26,
                "returned_count": 26,
                "postings": fake_postings,
                "error": None,
            }
        ),
    )

    graph = build_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "vague-test"}}

    paused = graph.invoke({"raw_request": "Developer"}, config=cfg)
    assert "__interrupt__" in paused

    paused_plan = graph.invoke(Command(resume="anything"), config=cfg)
    assert "__interrupt__" in paused_plan
    assert paused_plan["__interrupt__"][0].value["type"] == "review_search_plan"

    resumed = graph.invoke(
        Command(resume={"location": "Austin, TX", "max_days_old": 60}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["role"] == "Software Developer"
    assert resumed["search_plan"]["location"] == "Austin, TX"
    assert resumed["search_plan"]["max_days_old"] == 60
    assert resumed["brief_json"]["hiring_outlook"] == "Competitive"
    assert any("Clarification assumption" in n for n in resumed["run_notes"])
    assert any("Search plan updated by user" in n for n in resumed["run_notes"])


def test_review_plan_approve_as_is(monkeypatch) -> None:
    from src.nodes import review_plan_node

    g = build_graph(checkpointer=MemorySaver())
    # Unit test review_plan_node directly inside a StateGraph via approve
    from langgraph.graph import END, START, StateGraph
    from src.state import ScoutState

    mini = StateGraph(ScoutState)
    mini.add_node("review_plan", review_plan_node)
    mini.add_edge(START, "review_plan")
    mini.add_edge("review_plan", END)
    app = mini.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "approve-test"}}

    plan = {
        "title_variants": ["Data Analyst"],
        "location": "Bangalore",
        "country_code": "in",
        "max_days_old": 30,
        "target_postings": 50,
        "broadened_notes": None,
    }
    paused = app.invoke({"raw_request": "Data Analyst, Bangalore", "search_plan": plan}, config=cfg)
    assert paused["__interrupt__"][0].value["type"] == "review_search_plan"

    resumed = app.invoke(Command(resume="approve"), config=cfg)
    assert resumed["search_plan"] == plan
    assert any("approved by user as-is" in n for n in resumed["run_notes"])


def test_long_term_store_persists_currency_across_threads(monkeypatch) -> None:
    class ClearFakeLLM:
        def __init__(self, schema=None):
            self.schema = schema

        def with_structured_output(self, schema, **_kwargs):
            return ClearFakeLLM(schema)

        def with_retry(self, **_kwargs):
            return self

        def with_fallbacks(self, *_args, **_kwargs):
            return self

        def bind_tools(self, *_args, **_kwargs):
            return self

        def invoke(self, _messages):
            if self.schema is IntakeExtraction:
                return IntakeExtraction(
                    role="Data Analyst",
                    location="Austin, TX",
                    country_code="us",
                    is_clear=True,
                )
            if self.schema is SearchPlanOutput:
                return SearchPlanOutput(
                    title_variants=["Data Analyst"],
                    location="Austin, TX",
                    country_code="us",
                )
            if self.schema is BatchExtractionResult:
                return BatchExtractionResult(
                    relevant_count=25,
                    irrelevant_ids=[],
                    skills=[SkillCountItem(skill="SQL", posting_count=20)],
                    batch_observations=[],
                )
            if self.schema is MarketBrief:
                return MarketBrief(
                    role="Data Analyst",
                    location="Austin, TX",
                    summary="Market summary.",
                    insights=[
                        MarketInsight(
                            category="Demand",
                            finding="25 postings analysed.",
                            confidence="High",
                            posting_count=25,
                        )
                    ],
                    recommendations=Recommendations(
                        suggested_job_title="Data Analyst",
                        salary_band="EUR 90,000 - 110,000 per year",
                        top_skills_to_lead_with=["SQL"],
                    ),
                    hiring_outlook="Competitive",
                    hiring_outlook_reason="Steady demand.",
                    run_notes=[],
                )
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_adzuna_jobs",
                        "args": {"what": "Data Analyst", "where": "Austin, TX", "country": "us"},
                    }
                ]
            )

    fake_postings = [
        {
            "id": str(i),
            "title": "Data Analyst",
            "company": f"Co{i}",
            "location": "Austin, TX",
            "salary_min": 100000.0,
            "salary_max": 120000.0,
            "salary_is_predicted": False,
            "created": "2026-12-10T00:00:00Z",
            "description": "SQL",
            "url": "",
            "contract_type": None,
            "contract_time": None,
        }
        for i in range(25)
    ]

    monkeypatch.setattr("src.nodes._get_llm", lambda *_args, **_kwargs: ClearFakeLLM())
    monkeypatch.setattr(
        "src.nodes.search_adzuna_jobs",
        SimpleNamespace(
            invoke=lambda *_args, **_kwargs: {
                "status": "ok",
                "total_available": 25,
                "returned_count": 25,
                "postings": fake_postings,
                "error": None,
            }
        ),
    )

    store = InMemoryStore()
    graph = build_graph(checkpointer=MemorySaver(), store=store)

    # Run 1 saves explicit currency="EUR" for user "csm-alice"
    run1 = graph.invoke(
        {
            "raw_request": "Data Analyst, Austin, TX",
            "user_id": "csm-alice",
            "auto_approve_plan": True,
            "optional_details": {"currency": "EUR"},
        },
        config={"configurable": {"thread_id": "thread-1"}},
    )
    assert run1["analysis_results"]["compensation"]["currency"] == "EUR"

    # Run 2 on a brand-new thread without specifying currency automatically loads "EUR" from Store
    run2 = graph.invoke(
        {
            "raw_request": "Data Analyst, Austin, TX",
            "user_id": "csm-alice",
            "auto_approve_plan": True,
        },
        config={"configurable": {"thread_id": "thread-2"}},
    )
    assert run2["analysis_results"]["compensation"]["currency"] == "EUR"
    assert any("Loaded saved currency preference 'EUR'" in n for n in run2["run_notes"])
