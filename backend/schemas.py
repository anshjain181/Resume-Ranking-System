from typing import List, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., description="Plain text version of the candidate resume")
    job_description: str = Field(..., description="Target job description text")


class ScoreBreakdown(BaseModel):
    skillMatchScore: float
    experienceRelevanceScore: float
    keywordRelevanceScore: float
    finalScore: float
    semanticSimilarityScore: float


class ExperienceAnalysis(BaseModel):
    candidate_years: float
    required_years: float
    gap_years: float
    is_sufficient: bool


class AnalyzeResponse(BaseModel):
    overall_verdict: str
    score_breakdown: ScoreBreakdown
    matched_skills: List[str]
    missing_skills: List[str]
    resume_only_skills: List[str]
    experience_analysis: ExperienceAnalysis
    improvement_suggestions: List[str]
    suitable_job_titles: List[str]
    keyword_matches: List[str]
    keyword_gaps: List[str]
    extracted_resume_summary: dict
    extracted_job_summary: dict
    notes: Optional[List[str]] = None
