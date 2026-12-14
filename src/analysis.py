"""Deterministic demand, compensation, and normalization helpers.

Every numeric count, percentile, and disclosure rate is computed directly from
the fetched JobPosting records so numbers in the final brief trace back to
verified postings without LLM estimation.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from src.state import JobPosting

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# Approximate reference FX rates to 1 USD, used only when the user explicitly
# requests output in a currency different from the job country's native currency.
APPROX_RATES_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 85.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "AUD": 1.54,
    "CAD": 1.39,
    "SGD": 1.34,
    "CHF": 0.88,
    "NZD": 1.69,
    "BRL": 5.80,
    "MXN": 20.0,
    "PLN": 4.05,
    "ZAR": 18.0,
}

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python3": "Python",
    "python": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "amazon web services": "AWS",
    "aws": "AWS",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "gcp": "GCP",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "ms sql": "SQL Server",
    "sql server": "SQL Server",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llms": "LLMs",
    "llm": "LLMs",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
}

_HOURLY_RE = re.compile(r"(?:/\s*hr\b|\bper\s+hour\b|\ban\s+hour\b|\bhourly\b)", re.IGNORECASE)
_MONTHLY_RE = re.compile(
    r"(?:/\s*mo(?:nth)?\b|\bper\s+month\b|\bmonthly\b|\bp\.?\s*m\.?\b)", re.IGNORECASE
)
_LPA_RE = re.compile(r"(?:\blpa\b|\blakhs?\s+per\s+annum\b|\blacs?\b)", re.IGNORECASE)


def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not value:
        return None
    try:
        cleaned = value.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _percentile(sorted_vals: list[float], pct: float) -> Optional[float]:
    """Compute linear-interpolated percentile (0-100) from a pre-sorted list."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 2)


def _summarize_distribution(values: list[float]) -> Optional[dict[str, Any]]:
    """Compute count, min, P25, median, P75, and max for a list of annual salaries."""
    if not values:
        return None
    sorted_vals = sorted(values)
    return {
        "count": len(sorted_vals),
        "min": round(sorted_vals[0], 2),
        "p25": _percentile(sorted_vals, 25.0),
        "median": _percentile(sorted_vals, 50.0),
        "p75": _percentile(sorted_vals, 75.0),
        "max": round(sorted_vals[-1], 2),
    }


def _convert_currency(amount: float, from_currency: str, to_currency: str) -> tuple[float, bool]:
    """Convert amount between currencies using approximate FX rates if needed."""
    src = from_currency.upper()
    dst = to_currency.upper()
    if src == dst:
        return amount, False
    if src not in APPROX_RATES_PER_USD or dst not in APPROX_RATES_PER_USD:
        return amount, False
    usd_val = amount / APPROX_RATES_PER_USD[src]
    return usd_val * APPROX_RATES_PER_USD[dst], True


def _annualize_salary(
    raw_midpoint: float,
    text_blob: str,
    native_currency: str,
) -> tuple[float, str]:
    """Normalize hourly/monthly/LPA figures into an annual figure in native_currency."""
    hourly_ceiling = 2_000 if native_currency == "INR" else 500
    monthly_ceiling = 300_000 if native_currency == "INR" else 25_000

    if raw_midpoint < hourly_ceiling and (
        _HOURLY_RE.search(text_blob) or native_currency != "INR"
    ):
        return raw_midpoint * 2080.0, "hourly" #40 hours/week
    if native_currency == "INR" and raw_midpoint < 200 and _LPA_RE.search(text_blob):
        return raw_midpoint * 100_000.0, "lpa"
    if raw_midpoint < monthly_ceiling and (
        _MONTHLY_RE.search(text_blob)
        or (native_currency == "INR" and 200 <= raw_midpoint < 100_000)
        or (native_currency != "INR" and 500 <= raw_midpoint < 12_000)
    ):
        return raw_midpoint * 12.0, "monthly"
    return raw_midpoint, "annual"


def compute_demand_metrics(
    postings: list[JobPosting],
    *,
    now: Optional[datetime] = None,
    top_n_employers: int = 8,
) -> dict[str, Any]:
    """Compute posting volume, recency distribution, and top hiring employers."""
    ref_now = now or datetime.now(timezone.utc)
    recency = {
        "last_7_days": 0,
        "last_14_days": 0,
        "last_30_days": 0,
        "over_30_days": 0,
        "unknown_date": 0,
    }

    employer_counts: Counter[str] = Counter()
    unknown_employer_count = 0
    ages_days: list[float] = []

    for posting in postings:
        company = (posting.get("company") or "").strip()
        if not company or company.lower() == "unknown":
            unknown_employer_count += 1
        else:
            employer_counts[company] += 1

        dt = _parse_iso_datetime(posting.get("created"))
        if dt is None:
            recency["unknown_date"] += 1
            continue

        age = max(0.0, (ref_now - dt) / timedelta(days=1))
        ages_days.append(age)
        if age <= 7:
            recency["last_7_days"] += 1
        elif age <= 14:
            recency["last_14_days"] += 1
        elif age <= 30:
            recency["last_30_days"] += 1
        else:
            recency["over_30_days"] += 1

    sorted_ages = sorted(ages_days)
    top_employers = [
        {"company": name, "posting_count": count}
        for name, count in employer_counts.most_common(top_n_employers)
    ]

    return {
        "total_postings": len(postings),
        "recency_buckets": recency,
        "median_posting_age_days": _percentile(sorted_ages, 50.0),
        "unique_named_employers": len(employer_counts),
        "unknown_employer_postings": unknown_employer_count,
        "top_employers": top_employers,
    }


def normalize_compensation(
    postings: list[JobPosting],
    *,
    country_code: str = "us",
    preferred_currency: Optional[str] = None,
) -> dict[str, Any]:
    """Compute salary statistics in one normalized currency and annual period."""
    native_currency = COUNTRY_CURRENCY_MAP.get((country_code or "us").lower(), "USD")
    target_currency = (preferred_currency or native_currency).strip().upper()

    disclosed_annual: list[float] = []
    predicted_annual: list[float] = []
    missing_count = 0
    conversion_counts: Counter[str] = Counter()
    fx_applied = False

    for posting in postings:
        s_min = posting.get("salary_min")
        s_max = posting.get("salary_max")
        if s_min is None and s_max is None:
            missing_count += 1
            continue

        if s_min is not None and s_max is not None:
            midpoint = (float(s_min) + float(s_max)) / 2.0
        else:
            midpoint = float(s_min if s_min is not None else s_max)

        if midpoint <= 0:
            missing_count += 1
            continue

        text_blob = f"{posting.get('title', '')} {posting.get('description', '')}"
        annual_native, detected_period = _annualize_salary(midpoint, text_blob, native_currency)
        conversion_counts[detected_period] += 1

        annual_target, used_fx = _convert_currency(annual_native, native_currency, target_currency)
        if used_fx:
            fx_applied = True

        if posting.get("salary_is_predicted"):
            predicted_annual.append(annual_target)
        else:
            disclosed_annual.append(annual_target)

    total = len(postings)
    disclosed_count = len(disclosed_annual)
    predicted_count = len(predicted_annual)
    disclosure_share_pct = round((disclosed_count / total) * 100.0, 1) if total else 0.0

    notes: list[str] = []
    if disclosed_count == 0 and predicted_count > 0:
        notes.append(
            f"No postings explicitly disclosed pay; {predicted_count} included platform-predicted estimates only."
        )
    elif disclosed_count == 0:
        notes.append("No salary figures (disclosed or predicted) were present in the fetched postings.")

    if conversion_counts["hourly"]:
        notes.append(
            f"Annualized {conversion_counts['hourly']} hourly salary figure(s) assuming 2,080 hours/year."
        )
    if conversion_counts["monthly"]:
        notes.append(
            f"Annualized {conversion_counts['monthly']} monthly salary figure(s) (x12)."
        )
    if conversion_counts["lpa"]:
        notes.append(
            f"Converted {conversion_counts['lpa']} LPA salary figure(s) to INR/year."
        )
    if fx_applied:
        notes.append(
            f"Converted native {native_currency} figures to {target_currency} using approximate reference FX rates."
        )

    return {
        "currency": target_currency,
        "period": "annual",
        "total_postings": total,
        "disclosed_count": disclosed_count,
        "predicted_count": predicted_count,
        "missing_count": missing_count,
        "disclosure_share_pct": disclosure_share_pct,
        "disclosed_salary_stats": _summarize_distribution(disclosed_annual),
        "predicted_salary_stats": _summarize_distribution(predicted_annual),
        "notes": notes,
    }


def canonicalize_skill(skill: str) -> str:
    """Normalize common skill spelling variants to a canonical display label."""
    cleaned = re.sub(r"\s+", " ", skill or "").strip()
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def merge_skill_counts(
    batch_skill_maps: list[dict[str, int]],
    *,
    max_postings: int,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Merge per-batch skill counts across canonical aliases and cap at max_postings."""
    merged: Counter[str] = Counter()
    for skill_map in batch_skill_maps:
        for raw_skill, count in (skill_map or {}).items():
            canonical = canonicalize_skill(raw_skill)
            if not canonical:
                continue
            try:
                numeric = max(0, int(count))
            except (TypeError, ValueError):
                continue
            merged[canonical] += numeric

    results: list[dict[str, Any]] = []
    for skill_name, raw_count in merged.most_common(top_n):
        capped = min(raw_count, max_postings) if max_postings > 0 else raw_count
        share_pct = round((capped / max_postings) * 100.0, 1) if max_postings > 0 else 0.0
        results.append(
            {
                "skill": skill_name,
                "posting_count": capped,
                "share_pct": share_pct,
            }
        )
    return results
