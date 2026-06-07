from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ScoreResult:
    skill_match_score: float
    experience_relevance_score: float
    keyword_relevance_score: float
    final_score: float
    keyword_matches: List[str]
    keyword_gaps: List[str]



def compute_skill_match(candidate_skills: List[str], required_skills: List[str]) -> float:
    required = {s.lower() for s in required_skills}
    candidate = {s.lower() for s in candidate_skills}
    if not required:
        return 100.0 if candidate else 0.0
    matched = len(required & candidate)
    return round((matched / len(required)) * 100, 2)



def compute_experience_relevance(candidate_years: float, required_years: float) -> float:
    if required_years <= 0:
        return 100.0 if candidate_years > 0 else 70.0
    ratio = min(candidate_years / required_years, 1.0) if required_years else 0.0
    return round(ratio * 100, 2)



def compute_keyword_relevance(resume_text: str, jd_text: str, jd_keywords: List[str]) -> Dict[str, object]:
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    score = round(similarity * 100, 2)

    resume_tokens = set(vectorizer.build_tokenizer()(resume_text.lower()))
    matches = sorted([keyword for keyword in jd_keywords if keyword.lower() in resume_tokens])
    gaps = sorted([keyword for keyword in jd_keywords if keyword.lower() not in resume_tokens])
    return {
        "score": score,
        "matches": matches[:20],
        "gaps": gaps[:20],
    }



def calculate_final_score(skill_match_score: float, experience_relevance_score: float, keyword_relevance_score: float) -> float:
    score = (0.6 * skill_match_score) + (0.3 * experience_relevance_score) + (0.1 * keyword_relevance_score)
    return round(score, 2)



def build_score_result(resume_text: str, jd_text: str, candidate_skills: List[str], required_skills: List[str], candidate_years: float, required_years: float, jd_keywords: List[str]) -> ScoreResult:
    skill_score = compute_skill_match(candidate_skills, required_skills)
    exp_score = compute_experience_relevance(candidate_years, required_years)
    keyword_details = compute_keyword_relevance(resume_text, jd_text, jd_keywords)
    final = calculate_final_score(skill_score, exp_score, float(keyword_details["score"]))
    return ScoreResult(
        skill_match_score=skill_score,
        experience_relevance_score=exp_score,
        keyword_relevance_score=float(keyword_details["score"]),
        final_score=final,
        keyword_matches=keyword_details["matches"],
        keyword_gaps=keyword_details["gaps"],
    )
