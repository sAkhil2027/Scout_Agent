"""Unit tests for deterministic demand, compensation, and skill merging helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src.analysis import (
    _annualize_salary,
    canonicalize_skill,
    compute_demand_metrics,
    merge_skill_counts,
    normalize_compensation,
)


def _posting(
    pid: str,
    *,
    company: str = "Acme",
    salary_min=None,
    salary_max=None,
    predicted: bool = False,
    created: str = "2026-12-10T00:00:00Z",
    description: str = "Python SQL",
) -> dict:
    return {
        "id": pid,
        "title": "Software Engineer",
        "company": company,
        "location": "Austin, TX",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": predicted,
        "created": created,
        "description": description,
        "url": "",
        "contract_type": None,
        "contract_time": None,
    }


def test_annualize_salary_respects_ceilings_and_units() -> None:
    assert _annualize_salary(55, "Pay $55/hr", "USD") == (114400.0, "hourly")
    assert _annualize_salary(8000, "Pay $8,000 per month", "USD") == (96000.0, "monthly")
    assert _annualize_salary(12, "Compensation 12 LPA", "INR") == (1200000.0, "lpa")
    # Descriptions mentioning "monthly reports" must NOT rescale already-annual figures
    assert _annualize_salary(1_600_000, "Prepare monthly reports", "INR") == (1_600_000, "annual")
    assert _annualize_salary(140_000, "Monthly team reviews", "USD") == (140_000, "annual")


def test_normalize_compensation_mixed_disclosed_predicted_missing() -> None:
    postings = [
        _posting("1", salary_min=55, salary_max=55, description="$55/hr"),
        _posting("2", salary_min=140_000, salary_max=140_000, description="Annual base"),
        _posting("3", salary_min=125_000, salary_max=125_000, predicted=True),
        _posting("4"),
    ]
    comp = normalize_compensation(postings, country_code="us")
    assert comp["currency"] == "USD"
    assert comp["period"] == "annual"
    assert comp["disclosed_count"] == 2
    assert comp["predicted_count"] == 1
    assert comp["missing_count"] == 1
    assert comp["disclosure_share_pct"] == 50.0
    assert comp["disclosed_salary_stats"] == {
        "count": 2,
        "min": 114400.0,
        "p25": 120800.0,
        "median": 127200.0,
        "p75": 133600.0,
        "max": 140000.0,
    }


def test_normalize_compensation_no_disclosed_salaries() -> None:
    postings = [_posting("1"), _posting("2", salary_min=95_000, salary_max=95_000, predicted=True)]
    comp = normalize_compensation(postings, country_code="us")
    assert comp["disclosed_count"] == 0
    assert comp["disclosed_salary_stats"] is None
    assert comp["predicted_salary_stats"]["median"] == 95000.0
    assert any("platform-predicted" in note for note in comp["notes"])


def test_compute_demand_metrics_recency_and_employers() -> None:
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    postings = [
        _posting("1", company="Alpha", created=(now - timedelta(days=2)).isoformat()),
        _posting("2", company="Alpha", created=(now - timedelta(days=10)).isoformat()),
        _posting("3", company="Beta", created=(now - timedelta(days=25)).isoformat()),
        _posting("4", company="Unknown", created=(now - timedelta(days=45)).isoformat()),
    ]
    demand = compute_demand_metrics(postings, now=now)
    assert demand["total_postings"] == 4
    assert demand["recency_buckets"] == {
        "last_7_days": 1,
        "last_14_days": 1,
        "last_30_days": 1,
        "over_30_days": 1,
        "unknown_date": 0,
    }
    assert demand["unknown_employer_postings"] == 1
    assert demand["top_employers"] == [
        {"company": "Alpha", "posting_count": 2},
        {"company": "Beta", "posting_count": 1},
    ]


def test_canonicalize_and_merge_skills_caps_at_max_postings() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("powerbi") == "Power BI"
    merged = merge_skill_counts(
        [{"Postgres": 3, "PowerBI": 2}, {"PostgreSQL": 4, "Power BI": 1}],
        max_postings=5,
    )
    assert merged[0] == {"skill": "PostgreSQL", "posting_count": 5, "share_pct": 100.0}
    assert merged[1] == {"skill": "Power BI", "posting_count": 3, "share_pct": 60.0}
