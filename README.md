# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief (JSON and Markdown) using real job postings from the Adzuna Jobs API.

---

## What It Does

1. **Intake & Ambiguity Check (`intake`):** Extracts role, target location, Adzuna country code, and optional qualifiers (`seniority`, `work_mode`, `currency`) into a typed `ScoutState`. Reads any saved currency preference from LangGraph's `InMemoryStore`.
2. **Human-in-the-Loop Clarification (`clarify`):** If the request is ambiguous (e.g., `"Engineer, Texas"`), pauses via LangGraph `interrupt()` with 1–3 targeted questions and resumes on the same `thread_id` via `Command(resume=...)` backed by `MemorySaver`.
3. **Search Planning, Plan Review & Bounded Broadening (`plan_search` → `review_plan` → `fetch_postings` ↔ `broaden_search`):** Pauses for a second HITL checkpoint (`review_plan`) so the user can approve or edit title variants, location, country, recency window, or target count before any jobs API calls run. Then uses LLM tool calling against `@tool search_adzuna_jobs`, deduplicates postings, and broadens up to **at most 2 retries** when fewer than 25 postings are retrieved.
4. **Parallel Batched Market Analysis (`prepare_analysis` → `analyse_batch` via `Send()` → `merge_analysis`):**
   - Splits postings into batches of `25` using LangGraph's `Send` API so runs with >200 postings stay safely inside LLM context limits.
   - Computes demand/recency/employer counts and normalizes mixed hourly/monthly/LPA/annual compensation deterministically in Python (`src/analysis.py`) so every number traces back to real postings.
   - Extracts and merges canonicalized skills (counted at most once per posting) using strict `json_schema` structured outputs with retry and backup-model fallbacks.
5. **Structured Market Brief (`write_brief`):** Produces a Pydantic-validated `MarketBrief` (exported as JSON and readable Markdown) with calibrated confidence tags, recommendations, hiring outlook (`Favourable` / `Competitive` / `Hard to fill`), and full run notes.

---

## Graph Architecture

```mermaid
flowchart TD
    __start__([Start]) --> intake(intake)
    intake -. "is_clear == False" .-> clarify(clarify)
    intake -. "is_clear == True" .-> plan_search(plan_search)
    clarify --> plan_search
    plan_search --> review_plan["review_plan (2nd interrupt)"]
    review_plan --> fetch_postings(fetch_postings)
    fetch_postings -. "postings < 25 and attempts <= 2" .-> broaden_search(broaden_search)
    fetch_postings -. "enough postings or max retries" .-> prepare_analysis(prepare_analysis)
    broaden_search --> fetch_postings
    prepare_analysis -. "Send() batches (size 25)" .-> analyse_batch(analyse_batch)
    prepare_analysis -. "0 postings" .-> merge_analysis(merge_analysis)
    analyse_batch --> merge_analysis
    merge_analysis --> write_brief(write_brief)
    write_brief --> __end__([End])
```

---

## State Schema (`ScoutState` in `src/state.py`)

| Group | Field | Type | Purpose |
| :--- | :--- | :--- | :--- |
| Input & HITL | `raw_request` | `str` | Original hiring request text |
| Input & HITL | `user_id` | `str` | User identifier for LangGraph `Store` preferences |
| Input & HITL | `role`, `location`, `country_code` | `Optional[str]` / `str` | Resolved role, location, and 2-letter Adzuna code |
| Input & HITL | `optional_details` | `OptionalDetails` | `seniority`, `work_mode`, and `currency` |
| Input & HITL | `is_clear` | `bool` | Routing flag for `route_after_intake` |
| Input & HITL | `clarifying_questions`, `clarifying_answers` | `list[str]` / `Optional[str]` | HITL questions emitted on `interrupt()` and user reply |
| Search Loop | `search_plan` | `Optional[SearchPlan]` | `title_variants`, `location`, `country_code`, `max_days_old`, `target_postings`, `broadened_notes` |
| Search Loop | `postings` | `list[JobPosting]` | Deduplicated normalized postings |
| Search Loop | `fetch_attempts`, `api_total_available` | `int` | Fetch counter (max 3 total = 1 initial + 2 retries) & Adzuna total |
| Analysis & Brief | `batch_results` | `Annotated[list[dict], operator.add]` | Parallel `Send` worker outputs merged automatically |
| Analysis & Brief | `analysis_results` | `Optional[dict]` | Merged demand, normalized compensation, and top skills |
| Analysis & Brief | `brief_json`, `brief_markdown` | `Optional[dict]` / `Optional[str]` | Final validated JSON and rendered Markdown brief |
| Observability | `run_notes`, `error_log` | `Annotated[list[str], operator.add]` | Append-only audit trail and graceful API/LLM error logs |

---

## Confidence Tag Thresholds

Confidence tags are prompted **and** post-validated in Python (`_cap_confidence` in `src/nodes.py`):
- **High:** `>= 25` relevant postings (and `>= 10` employer-disclosed salaries for `Compensation` insights).
- **Medium:** `10–24` relevant postings (or `3–9` disclosed salaries for `Compensation`).
- **Low:** `< 10` relevant postings (or `< 3` disclosed salaries for `Compensation` — directional only).

---

## Setup

### Prerequisites
- Python **3.11+**
- Free [Adzuna Developer](https://developer.adzuna.com/) `ADZUNA_APP_ID` & `ADZUNA_APP_KEY`
- An LLM API key (`GROQ_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`)

### Installation
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Fill in ADZUNA_APP_ID, ADZUNA_APP_KEY, and your LLM key
```

---

## How to Run

### 1. CLI (`main.py`)
```bash
# Clear request (skips clarification pause, pauses once to review search plan)
python main.py "Data Analyst, Bangalore"

# Skip search-plan approval pause
python main.py "Data Analyst, Bangalore" --auto-approve

# Ambiguous request (pauses with 1-3 clarifying questions in terminal)
python main.py "Engineer, Texas"

# Non-interactive run saving JSON, Markdown, and clarifying Q&A
python main.py "Engineer, Texas" --answer "Backend Software Engineer, Austin, TX" --out samples/my_run

# Persist preferred currency across runs via LangGraph Store
python main.py "Data Analyst, Bangalore" --user-id alice --currency USD
```

### 2. Minimal Web UI (`app.py`)
```bash
streamlit run app.py
```
Handles the `interrupt()` pause inline, resumes on the same `thread_id`, displays saved `Store` currency preferences, and provides JSON/Markdown downloads.

### 3. Automated Tests (`pytest`)
```bash
pytest -v
```

---

## Sample Runs (`samples/`)

- **Clear Request (`"Data Analyst, Bangalore"`):**
  - [`samples/clear_data_analyst_bangalore.json`](samples/clear_data_analyst_bangalore.json)
  - [`samples/clear_data_analyst_bangalore.md`](samples/clear_data_analyst_bangalore.md)
- **Ambiguous Request (`"Engineer, Texas"` → `"Backend Software Engineer, Austin, TX"`):**
  - [`samples/ambiguous_engineer_texas_questions.md`](samples/ambiguous_engineer_texas_questions.md)
  - [`samples/ambiguous_engineer_texas.json`](samples/ambiguous_engineer_texas.json)
  - [`samples/ambiguous_engineer_texas.md`](samples/ambiguous_engineer_texas.md)

---

## Known Limitations

- **Adzuna pay sparsity:** Many listings omit salaries or provide Adzuna-predicted estimates; disclosed vs. predicted counts are separated explicitly rather than blended.
- **Heuristic salary period detection:** Annualization of hourly (`< 500` USD / `< 2000` INR), monthly, and LPA figures uses regex cues plus magnitude ceilings, and cross-currency requests use static reference FX rates.
- **Single-turn clarification:** `clarify_node` asks one round of 1–3 questions and proceeds with documented assumptions if the user reply remains vague.
- **Ephemeral persistence:** `MemorySaver` and `InMemoryStore` persist across interrupts and runs within a live process (or Streamlit session), not across CLI process restarts.
- **Free-tier LLM rate limits:** Parallel `Send` execution uses `max_concurrency=2` and model fallbacks (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`), though heavy concurrent runs can still hit provider token-per-minute limits.
