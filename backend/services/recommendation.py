from __future__ import annotations
from typing import Dict, List, Sequence



# 🔹 Existing skill mapping (keep it as backup)
TITLE_SKILL_MAP: Dict[str, Sequence[str]] = {
    "Data Scientist": ["python", "machine learning", "deep learning", "nlp", "statistics", "pandas"],
    "Machine Learning Engineer": ["python", "pytorch", "tensorflow", "transformers", "bert", "docker"],
    "Data Analyst": ["sql", "excel", "power bi", "tableau", "python", "data analysis"],
    "Backend Developer": ["python", "fastapi", "flask", "django", "api", "sql"],
    "NLP Engineer": ["nlp", "bert", "llm", "transformers", "python", "spacy"],
    "Software Engineer": ["java", "python", "c++", "git", "docker", "problem solving"],
    "AI Product Analyst": ["python", "sql", "data analysis", "communication", "machine learning", "excel"],
}


# 🔹 OLD skill-based method (fallback)
def suggest_titles_from_skills(resume_skills: List[str], top_k: int = 5) -> List[str]:
    skill_set = {skill.lower() for skill in resume_skills}
    ranking = []

    for title, required in TITLE_SKILL_MAP.items():
        required_set = {item.lower() for item in required}
        score = len(skill_set & required_set) / max(len(required_set), 1)
        ranking.append((title, score))

    ranking.sort(key=lambda item: (-item[1], item[0]))

    return [title for title, score in ranking[:top_k] if score > 0]


# 🔥 MAIN FUNCTION (UPDATED)
def recommend_jobs(resume_text: str, resume_skills: List[str] = None):
    
    # ✅ Step 1: Try AI model prediction
    try:
        job_titles = predict_top_jobs(resume_text, top_k=3)
    except Exception as e:
        print("AI model failed, using fallback:", e)
        job_titles = []

    # ✅ Step 2: If model fails, use skill-based fallback
    if not job_titles and resume_skills:
        job_titles = suggest_titles_from_skills(resume_skills)

    # ✅ Step 3: Default fallback (if nothing works)
    if not job_titles:
        job_titles = ["Software Engineer", "Data Analyst", "Backend Developer"]

    # ✅ Step 4: Format output
    recommendations = []
    for job in job_titles:
        recommendations.append({
            "job_title": job,
            "score": 0.9  # can improve later
        })

    return recommendations