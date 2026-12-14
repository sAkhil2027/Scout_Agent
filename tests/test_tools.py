"""Unit tests for Adzuna tool normalization, deduplication, and API error handling."""

from __future__ import annotations

import httpx

from src.tools import (
    deduplicate_postings,
    normalize_country_code,
    normalize_posting,
    search_adzuna_jobs,
)


def test_normalize_country_code() -> None:
    assert normalize_country_code("India") == "in"
    assert normalize_country_code("UK") == "gb"
    assert normalize_country_code("USA") == "us"
    assert normalize_country_code("unknown-country") == "us"


def test_normalize_and_deduplicate_postings() -> None:
    raw_1 = {
        "id": "101",
        "title": "<b>Data Analyst</b>",
        "company": {"display_name": "Acme Corp"},
        "location": {"display_name": "Bangalore, Karnataka"},
        "salary_min": 800000,
        "salary_max": 1000000,
        "salary_is_predicted": "0",
        "description": "<p>SQL &amp; Python</p>",
        "redirect_url": "https://example.com/101",
    }
    raw_2_same_id = {**raw_1, "title": "Data Analyst (Duplicate)"}
    raw_3_same_fingerprint = {**raw_1, "id": "202", "title": "data  analyst", "company": {"display_name": "ACME CORP"}}

    deduped = deduplicate_postings(
        [normalize_posting(raw_1), normalize_posting(raw_2_same_id), normalize_posting(raw_3_same_fingerprint)]
    )
    assert len(deduped) == 1
    assert deduped[0]["description"] == "SQL & Python"
    assert deduped[0]["salary_is_predicted"] is False


def test_search_adzuna_jobs_missing_credentials(monkeypatch) -> None:
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    res = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})
    assert res["status"] == "error"
    assert "Missing ADZUNA_APP_ID" in res["error"]


def test_search_adzuna_jobs_handles_rate_limit_and_timeout(monkeypatch) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "demo-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "demo-key")
    monkeypatch.setattr("src.tools.time.sleep", lambda *_args, **_kwargs: None)

    class RateLimitClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, *_args, **_kwargs):
            return httpx.Response(429, headers={"Retry-After": "0"})

    monkeypatch.setattr("src.tools.httpx.Client", RateLimitClient)
    rate_res = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Austin", "country": "us"})
    assert rate_res["status"] == "error"
    assert "429" in rate_res["error"]

    class TimeoutClient(RateLimitClient):
        def get(self, *_args, **_kwargs):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("src.tools.httpx.Client", TimeoutClient)
    timeout_res = search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Austin", "country": "us"})
    assert timeout_res["status"] == "error"
    assert "timed out" in timeout_res["error"]
