import os
import torch
import pickle
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ResumeAnalyzer:
    def __init__(self):

        BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.model_path = os.path.join(BASE_DIR, "models", "best_model")

        # Load model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)

        # Load label encoder
        encoder_path = os.path.join(self.model_path, "label_encoder.pkl")
        with open(encoder_path, "rb") as f:
            self.label_encoder = pickle.load(f)

        self.id2label = {i: label for i, label in enumerate(self.label_encoder.classes_)}

        # Skill model
        self.skill_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')

        # Skill DB
        self.skill_db = [
            "Python", "Java", "SQL",
            "Machine Learning", "Deep Learning",
            "NLP", "TensorFlow", "PyTorch",
            "Scikit-learn",
            "FastAPI", "Flask",
            "Docker", "Kubernetes",
            "AWS", "Azure",
            "HTML", "CSS", "JavaScript",
            "Data Science", "Data Analysis"
        ]

    # ================= SKILLS =================
    def extract_skills(self, text):
        if not text:
            return []

        text = text.lower()
        text_embedding = self.skill_model.encode(text, convert_to_tensor=True)

        matched = []

        for skill in self.skill_db:
            skill_embedding = self.skill_model.encode(skill, convert_to_tensor=True)
            similarity = util.cos_sim(text_embedding, skill_embedding)

            if similarity > 0.3:
                matched.append(skill.lower())

        return list(set(matched))

    # ================= JOB PREDICTION =================
    def predict_jobs(self, text, top_k=1):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        top_probs, top_indices = torch.topk(probs, top_k)

        results = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            results.append({
                "role": self.id2label[idx.item()],
                "confidence": prob.item()
            })

        return results

    # ================= MAIN FUNCTION =================
    def analyze(self, resume_text, job_description=None):

        resume_text = (resume_text or "").lower()
        job_description = (job_description or "").lower()

        # Skills
        resume_skills = self.extract_skills(resume_text)
        jd_skills = self.extract_skills(job_description)

        matched_skills = list(set(resume_skills) & set(jd_skills))
        missing_skills = list(set(jd_skills) - set(resume_skills))

        # Similarity
        documents = [resume_text, job_description]
        tfidf = TfidfVectorizer().fit_transform(documents)
        semantic_similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

        # Scores
        skill_score = (len(matched_skills) / max(len(jd_skills), 1)) * 100
        semantic_score = semantic_similarity * 100
        keyword_score = skill_score
        experience_score = 75 if "experience" in resume_text else 50

        final_score = (
            skill_score * 0.4 +
            semantic_score * 0.3 +
            keyword_score * 0.2 +
            experience_score * 0.1
        )

        # Verdict
        if final_score >= 75:
            overall_verdict = "Excellent Match"
        elif final_score >= 60:
            overall_verdict = "Good Match"
        elif final_score >= 40:
            overall_verdict = "Needs Improvement"
        else:
            overall_verdict = "Poor Match"

        # Prediction
        job_predictions = self.predict_jobs(resume_text)

        if job_predictions:
            predicted_category = job_predictions[0]["role"]
            confidence = job_predictions[0]["confidence"]
        else:
            predicted_category = "GENERAL"
            confidence = 0.0

        # Role mapping
        role_map = {
            "INFORMATION-TECHNOLOGY": [
                "Software Engineer", "Backend Developer", "Frontend Developer",
                "Full Stack Developer", "ML Engineer", "Data Scientist"
            ],
            "DATA-SCIENCE": [
                "Data Analyst", "Data Scientist", "ML Engineer"
            ],
            "FINANCE": [
                "Financial Analyst", "Accountant"
            ]
        }

        suitable_jobs = role_map.get(predicted_category, []).copy()

        # Skill boost
        skills_lower = [s.lower() for s in matched_skills]

        if "python" in skills_lower:
            suitable_jobs.append("Python Developer")

        if "machine learning" in skills_lower:
            suitable_jobs.append("Machine Learning Engineer")

        if "data analysis" in skills_lower:
            suitable_jobs.append("Data Analyst")

        if "docker" in skills_lower:
            suitable_jobs.append("DevOps Engineer")

        suitable_jobs = list(set(suitable_jobs))

        if not suitable_jobs:
            suitable_jobs = ["General Role", "Internship"]

        # Suggestions
        suggestions = []

        if missing_skills:
            suggestions.append("Add missing skills: " + ", ".join(missing_skills))

        if final_score < 60:
            suggestions.append("Improve alignment with job description")

        if not suggestions:
            suggestions.append("Your resume is well aligned")

        # ================= FINAL RETURN =================
        return {
            "match_score": round(final_score, 2),

            "job_prediction": predicted_category,
            "confidence": round(confidence * 100, 2),

            # 🔥 IMPORTANT (for dashboard)
            "suitable_job_titles": suitable_jobs,
            "recommended_roles": suitable_jobs,

            "skills": {
                "matched": matched_skills,
                "missing": missing_skills
            },

            "overall_verdict": overall_verdict,
            "recommendations": suggestions,

            "visual_data": {
                "bar_chart": {
                    "labels": ["Skill", "Semantic", "Keyword", "Experience"],
                    "values": [
                        skill_score,
                        semantic_score,
                        keyword_score,
                        experience_score
                    ]
                },
                "pie_chart": {
                    "labels": ["Matched Skills", "Missing Skills"],
                    "values": [
                        len(matched_skills),
                        len(missing_skills)
                    ]
                },
                "gauge": {
                    "value": round(final_score, 2)
                }
            }
        }