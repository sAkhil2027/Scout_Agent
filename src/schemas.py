"""Pydantic structured-output schemas for batched analysis and market briefs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SkillCountItem(BaseModel):
    """Number of postings in a batch that mention a given skill."""

    skill: str = Field(description="Normalized skill or tool name (e.g. 'SQL', 'Python', 'PostgreSQL').")
    posting_count: int = Field(
        ge=1,
        description="Number of postings in this batch mentioning the skill (counted at most once per posting).",
    )


class BatchExtractionResult(BaseModel):
    """Structured extraction output produced by each parallel batch worker."""

    relevant_count: int = Field(
        ge=0,
        description="Number of postings in this batch that are genuinely relevant to the target role.",
    )
    irrelevant_ids: list[str] = Field(
        default_factory=list,
        description="IDs of any postings in this batch that are clearly off-target for the role.",
    )
    skills: list[SkillCountItem] = Field(
        default_factory=list,
        description="Top skills requested in the relevant postings, each counted once per posting.",
    )
    batch_observations: list[str] = Field(
        default_factory=list,
        description="1 to 3 short factual observations about seniority, work mode, or domain trends in this batch.",
    )


ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class MarketInsight(BaseModel):
    """A single evidence-backed finding in the final market brief."""

    category: Literal["Demand", "Compensation", "Skills", "Market Dynamics"]
    finding: str = Field(description="Specific, concise market finding backed by the analysed postings.")
    confidence: ConfidenceLevel
    posting_count: int = Field(
        ge=0,
        description="Exact number of postings supporting this insight.",
    )


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the client and job description."""

    suggested_job_title: str
    salary_band: str = Field(
        description="Recommended compensation range in one currency and annual period, or clear guidance if pay was not disclosed."
    )
    top_skills_to_lead_with: list[str] = Field(
        description="Top 5 to 8 skills the job description should highlight first."
    )


class MarketBrief(BaseModel):
    """Final structured market brief delivered as JSON and rendered to Markdown."""

    role: str
    location: str
    summary: str = Field(description="2 to 3 sentences summarizing the talent market for this role and location.")
    insights: list[MarketInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlookLabel
    hiring_outlook_reason: str = Field(description="One-line justification for the hiring outlook rating.")
    run_notes: list[str] = Field(
        description="Questions asked and answers given, postings analysed, retries, and key assumptions."
    )
