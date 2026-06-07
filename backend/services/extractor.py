from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Set

DEFAULT_SKILL_LEXICON = {
    "python", "java", "c++", "sql", "nosql", "mongodb", "postgresql", "mysql",
    "excel", "power bi", "tableau", "machine learning", "deep learning", "nlp",
    "bert", "llm", "transformers", "tensorflow", "pytorch", "keras", "scikit-learn",
    "data analysis", "data visualization", "statistics", "api", "fastapi", "flask",
    "django", "streamlit", "git", "github", "docker", "kubernetes", "aws", "gcp",
    "azure", "linux", "html", "css", "javascript", "react", "node.js", "pandas",
    "numpy", "matplotlib", "seaborn", "etl", "spark", "hadoop", "communication",
    "problem solving", "teamwork", "leadership", "time management", "nltk", "spacy",
    "resume screening", "information retrieval", "semantic search", "embedding", "bert model"
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "your", "our",
    "you", "are", "not", "all", "job", "role", "must", "should", "can", "into", "using",
    "use", "has", "had", "was", "were", "their", "them", "they", "who", "what", "where",
    "when", "why", "how", "also", "such", "than", "then", "able", "work", "works", "working",
    "experience", "skills", "skill", "candidate", "resume", "description", "requirements"
}


class TextExtractor:
    def __init__(self, lexicon_path: str | None = None):
        self.skills = set(DEFAULT_SKILL_LEXICON)
        if lexicon_path and Path(lexicon_path).exists():
            try:
                loaded = json.loads(Path(lexicon_path).read_text())
                if isinstance(loaded, list):
                    self.skills.update({s.lower().strip() for s in loaded if str(s).strip()})
            except Exception:
                pass

    def extract_skills(self, text: str) -> List[str]:
        normalized = normalize_text(text)
        found = set()
        for skill in self.skills:
            pattern = rf"(?<!\w){re.escape(skill)}(?!\w)"
            if re.search(pattern, normalized):
                found.add(skill)
        return sorted(found)

    def extract_years(self, text: str) -> float:
        normalized = normalize_text(text)
        matches = []

        for pattern in [
            r"(\d+(?:\.\d+)?)\+?\s+years?",
            r"(\d+(?:\.\d+)?)\+?\s+yrs?",
            r"experience of\s+(\d+(?:\.\d+)?)",
            r"minimum\s+(\d+(?:\.\d+)?)\s+years?",
        ]:
            matches.extend(float(value) for value in re.findall(pattern, normalized))

        if matches:
            return max(matches)

        # fallback: count date ranges approximately (simple heuristic)
        year_tokens = re.findall(r"\b(20\d{2}|19\d{2})\b", text)
        if len(year_tokens) >= 2:
            years = sorted(int(y) for y in year_tokens)
            return float(max(0, years[-1] - years[0]))
        return 0.0

    def extract_keywords(self, text: str, limit: int = 25) -> List[str]:
        normalized = normalize_text(text)
        tokens = re.findall(r"[a-zA-Z][a-zA-Z\-\+\.]{2,}", normalized)
        freq: Dict[str, int] = {}
        for token in tokens:
            if token in STOPWORDS:
                continue
            freq[token] = freq.get(token, 0) + 1
        ranked = sorted(freq.items(), key=lambda item: (-item[1], item[0]))
        return [word for word, _ in ranked[:limit]]

    def summarize(self, text: str) -> Dict[str, object]:
        skills = self.extract_skills(text)
        years = self.extract_years(text)
        keywords = self.extract_keywords(text)
        return {
            "skills": skills,
            "years_of_experience": years,
            "top_keywords": keywords,
            "length": len(text.split()),
        }


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = text.replace("\u2019", "'").replace("\u2013", "-")
    return re.sub(r"\s+", " ", text).strip()


def overlap(left: Iterable[str], right: Iterable[str]) -> Set[str]:
    return set(map(str.lower, left)) & set(map(str.lower, right))
