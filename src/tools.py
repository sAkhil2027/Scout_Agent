"""LangChain @tool wrappers and helpers for the Adzuna Jobs API."""

from __future__ import annotations

import html
import os
import re
import time
from typing import Any, Optional

import httpx
from langchain_core.tools import tool

from src.state import JobPosting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}

COUNTRY_ALIASES = {
    "uk": "gb",
    "united kingdom": "gb",
    "great britain": "gb",
    "england": "gb",
    "usa": "us",
    "united states": "us",
    "united states of america": "us",
    "america": "us",
    "india": "in",
    "australia": "au",
    "canada": "ca",
    "germany": "de",
    "france": "fr",
    "singapore": "sg",
    "netherlands": "nl",
    "spain": "es",
    "italy": "it",
    "brazil": "br",
    "mexico": "mx",
    "poland": "pl",
    "switzerland": "ch",
    "austria": "at",
    "belgium": "be",
    "new zealand": "nz",
    "south africa": "za",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_country_code(country: str) -> str:
    """Normalize a country name or ISO code to a supported Adzuna country code."""
    cleaned = (country or "us").strip().lower()
    cleaned = COUNTRY_ALIASES.get(cleaned, cleaned)
    if cleaned in SUPPORTED_COUNTRIES:
        return cleaned
    return "us"


def _clean_text(text: Optional[str], max_len: Optional[int] = None) -> str:
    """Decode HTML entities, strip tags, collapse whitespace, and optionally cap length."""
    if not text:
        return ""
    unescaped = html.unescape(str(text))
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    collapsed = _WHITESPACE_RE.sub(" ", no_tags).strip()
    if max_len is not None and len(collapsed) > max_len:
        truncated = collapsed[:max_len].rsplit(" ", 1)[0].rstrip(".,;:")
        return f"{truncated}..." if truncated else collapsed[:max_len]
    return collapsed


def _to_float(value: Any) -> Optional[float]:
    """Safely convert numeric salary fields to float."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_posting(raw: dict[str, Any]) -> JobPosting:
    """Convert a raw Adzuna job result dict into a compact JobPosting."""
    company_obj = raw.get("company") or {}
    location_obj = raw.get("location") or {}

    company_name = _clean_text(company_obj.get("display_name")) or "Unknown"
    location_name = _clean_text(location_obj.get("display_name"))
    if not location_name and isinstance(location_obj.get("area"), list):
        location_name = ", ".join(str(part) for part in location_obj["area"] if part)

    return JobPosting(
        id=str(raw.get("id") or ""),
        title=_clean_text(raw.get("title")),
        company=company_name,
        location=location_name or "Unknown",
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        created=raw.get("created"),
        description=_clean_text(raw.get("description"), max_len=700),
        url=str(raw.get("redirect_url") or ""),
        contract_type=raw.get("contract_type"),
        contract_time=raw.get("contract_time"),
    )


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate postings by Adzuna ID and (title, company, location) fingerprint."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for posting in postings:
        pid = (posting.get("id") or "").strip()
        if pid and pid in seen_ids:
            continue

        norm_title = _WHITESPACE_RE.sub(" ", (posting.get("title") or "").lower()).strip()
        norm_company = _WHITESPACE_RE.sub(" ", (posting.get("company") or "").lower()).strip()
        norm_location = _WHITESPACE_RE.sub(" ", (posting.get("location") or "").lower()).strip()

        fingerprint = (norm_title, norm_company, norm_location)
        if norm_company and norm_company != "unknown" and fingerprint in seen_fingerprints:
            continue

        if pid:
            seen_ids.add(pid)
        if norm_company and norm_company != "unknown":
            seen_fingerprints.add(fingerprint)
        unique.append(posting)

    return unique


def _fetch_adzuna_page(
    *,
    what: str,
    where: str,
    country: str,
    results_per_page: int,
    page: int,
    max_days_old: int,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Execute one Adzuna search HTTP request with timeout and transient-error handling."""
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        return {
            "status": "error",
            "total_available": 0,
            "returned_count": 0,
            "postings": [],
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
        }

    country_code = normalize_country_code(country)
    clamped_rpp = max(1, min(int(results_per_page), 50))
    clamped_page = max(1, int(page))
    clamped_days = max(1, int(max_days_old))

    url = f"{ADZUNA_BASE_URL}/{country_code}/search/{clamped_page}"
    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what.strip(),
        "results_per_page": clamped_rpp,
        "max_days_old": clamped_days,
    }
    if where and where.strip():
        params["where"] = where.strip()

    last_error: Optional[str] = None
    for attempt in range(2):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.get(url, params=params)

            if response.status_code == 429:
                retry_after = min(float(response.headers.get("Retry-After", "1.5")), 3.0)
                last_error = f"Adzuna API rate limit hit (HTTP 429) for country={country_code}."
                if attempt == 0:
                    time.sleep(retry_after)
                    continue
                break

            if response.status_code >= 500:
                last_error = f"Adzuna API server error (HTTP {response.status_code})."
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                break

            if response.status_code != 200:
                return {
                    "status": "error",
                    "total_available": 0,
                    "returned_count": 0,
                    "postings": [],
                    "error": f"Adzuna API HTTP {response.status_code}: {response.text[:200]}",
                }

            payload = response.json()
            raw_results = payload.get("results") or []
            normalized = deduplicate_postings([normalize_posting(item) for item in raw_results])
            return {
                "status": "ok",
                "country_code": country_code,
                "total_available": int(payload.get("count") or 0),
                "returned_count": len(normalized),
                "postings": normalized,
                "error": None,
            }

        except httpx.TimeoutException:
            last_error = f"Adzuna API request timed out after {timeout}s."
            if attempt == 0:
                continue
        except httpx.RequestError as exc:
            last_error = f"Adzuna API network error: {exc}"
            break
        except ValueError as exc:
            last_error = f"Adzuna API returned invalid JSON: {exc}"
            break

    return {
        "status": "error",
        "total_available": 0,
        "returned_count": 0,
        "postings": [],
        "error": last_error or "Unknown Adzuna API error.",
    }


@tool
def search_adzuna_jobs(
    what: str,
    where: str = "",
    country: str = "us",
    results_per_page: int = 50,
    page: int = 1,
    max_days_old: int = 30,
) -> dict[str, Any]:
    """Search real job postings using the Adzuna Jobs API.

    Args:
        what: Job title or search keywords (e.g. "Data Analyst", "Backend Engineer").
        where: City, state, or region (e.g. "Bangalore", "Austin, TX"). Leave empty for nationwide.
        country: Two-letter Adzuna country code (e.g. "in" for India, "us" for USA, "gb" for UK).
        results_per_page: Number of postings to fetch per page (1 to 50).
        page: 1-based result page number.
        max_days_old: Only include postings published within this many days.

    Returns:
        Dictionary with status ("ok" or "error"), total_available, returned_count,
        deduplicated list of normalized postings, and optional error message.
    """
    return _fetch_adzuna_page(
        what=what,
        where=where,
        country=country,
        results_per_page=results_per_page,
        page=page,
        max_days_old=max_days_old,
    )


ALL_TOOLS = [search_adzuna_jobs]
