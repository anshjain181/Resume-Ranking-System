from backend.services.scoring import calculate_final_score, compute_experience_relevance, compute_skill_match


def test_final_score_formula():
    assert calculate_final_score(80, 70, 60) == 75.0


def test_skill_match_score():
    assert compute_skill_match(["python", "sql"], ["python", "sql", "bert"]) == 66.67


def test_experience_score():
    assert compute_experience_relevance(2, 4) == 50.0
