# Talent Market Scout Agent — Architecture & Design Write-Up

## 1. Architecture
The agent is implemented as an explicit LangGraph `StateGraph` (`src/graph.py`) over a typed `ScoutState` schema (`src/state.py`):

- **Flow:** `intake` → *(conditional `route_after_intake`)* → `clarify` (optional) → `plan_search` → `review_plan` (2nd HITL pause) → `fetch_postings` ↔ *(conditional `route_after_fetch`, max 2 retries)* `broaden_search` → `prepare_analysis` → *(parallel `Send` fan-out)* `analyse_batch` → `merge_analysis` → `write_brief`.
- **Why this state & hybrid design:** Every number a client sees—total postings, recency buckets, top employers, pay disclosure share, median, and P25–P75—is computed deterministically in Python (`src/analysis.py`) directly from deduplicated `JobPosting` records, never estimated by an LLM. The LLM is reserved for tasks requiring language understanding: intake parsing, search planning/broadening, per-batch skill extraction & relevance filtering (`BatchExtractionResult`), and brief synthesis (`MarketBrief`).
- **Batching & Resilience:** `fan_out_analysis_batches` chunks postings into batches of 25 via LangGraph's `Send` API so >200-posting runs stay well within context limits. `_get_structured_llm` enforces Pydantic schemas with `json_schema`, retries, `json_mode` + backup-model fallbacks, and a deterministic fallback brief if LLM generation fails. Post-validation (`_cap_confidence`) clamps insight confidence tags to exact sample-size thresholds.

## 2. Human-in-the-Loop (HITL)
- **Where it pauses:**
  1. **Clarification pause (`clarify_node`):** `route_after_intake` inspects `state["is_clear"]`. Specific requests skip straight to `plan_search`; ambiguous requests route to `clarify_node`.
  2. **Search-plan review pause (`review_plan_node`):** Placed after `plan_search` so users can approve or edit `title_variants`, `location`, `country_code`, `max_days_old`, or `target_postings` before API calls run (optional `--auto-approve` / UI toggle can skip it).
- **How resuming works:** Both `clarify_node` and `review_plan_node` call LangGraph's `interrupt()` as their **first operation**—before any LLM call—because LangGraph re-executes a paused node from the start upon resume. Backed by `MemorySaver` and a run `thread_id`, both the CLI (`main.py`) and Streamlit UI (`app.py`) catch `__interrupt__` and resume seamlessly with `Command(resume=...)`.

## 3. Failure Modes (Honest Assessment)
1. **Salary unit & FX heuristics:** Adzuna does not always tag whether a salary is hourly, monthly, or annual. Magnitude ceilings and regex cues (`"/hr"`, `"LPA"`) prevent `"monthly reports"` descriptions from scaling annual salaries, but unusual edge cases (e.g., daily contractor rates or non-standard currencies) can still be misclassified. Cross-currency conversions use static reference rates.
2. **Low real pay disclosure & predicted pay:** In markets like Bangalore (`12.2%` disclosed in our sample), most listings omit real pay or carry Adzuna-predicted numbers. Separating disclosed vs. predicted pay keeps stats honest, but leaves compensation confidence at `Medium` or `Low`.
3. **LLM batch variance & free-tier rate limits:** In skill extraction, LLMs occasionally split or combine compound skills slightly differently across runs, and Groq free-tier TPM limits (`8,000` TPM on `openai/gpt-oss-20b`) can fail a batch if concurrency spikes (`max_concurrency=2` and fallbacks mitigate but don't eliminate this).
4. **Broadening sensitivity to location wording:** Adzuna's `where` parameter expects real place names; vague phrases or overly narrow queries still rely on Retry #2 falling back to nationwide search.
5. **In-memory state lifetime:** `MemorySaver` and `InMemoryStore` keep checkpoints and currency preferences within one session/process, not across CLI restarts.

## 4. What's Next
- **Persistent Checkpointer & Store:** Swap `MemorySaver` / `InMemoryStore` for `SqliteSaver` / `PostgresStore` so paused threads and user preferences survive restarts.
- **Multi-Source Jobs Tools:** Add additional `@tool` connectors (e.g., Greenhouse/Lever public boards or Joveo feeds) with semantic embedding deduplication across publishers.
- **Evaluation Harness:** Build a golden dataset of 15–20 hiring requests to measure skill-recall accuracy, ambiguity-detection precision, and brief grounding automatically.
