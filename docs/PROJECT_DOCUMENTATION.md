# Complete Project Documentation

## Project title
AI Powered Resume Ranking System

## Abstract
This project is designed from the student perspective. It helps students understand why their resumes may be rejected before they reach the interview stage. The system accepts a resume and a job description, analyzes both using NLP and BERT-family models, and generates an interpretable result. The output includes missing skills, experience matching, skill matching, keyword relevance, improvement suggestions, and recommended job titles that better fit the student's profile.

## Objectives
1. Detect resume-job description mismatch.
2. Highlight missing skills and low-signal keywords.
3. Compare candidate experience with job requirements.
4. Calculate a transparent ranking score.
5. Recommend alternative job titles suitable for the candidate.
6. Provide a practical student-facing interface in Python.

## Functional requirements
- Upload or paste resume text
- Paste job description
- Parse PDF, DOCX, and TXT resumes
- Extract skills from both texts
- Estimate years of experience
- Compute keyword relevance
- Apply weighted scoring formula
- Recommend suitable job titles
- Show suggestions for improvement

## Non-functional requirements
- Explainable results
- Fast inference for classroom demo usage
- Modular codebase
- Easy model retraining with Kaggle data
- API-first backend design

## System design

### Frontend
The frontend is built using Streamlit. It allows resume upload, manual text entry, job description input, and visual display of the ranking results.

### Backend
The backend is built using FastAPI. It exposes API endpoints for text-based and file-based analysis.

### NLP pipeline
1. Resume parsing
2. Text normalization
3. Skill extraction
4. Experience extraction
5. Keyword matching with TF-IDF cosine similarity
6. Semantic similarity using Sentence-BERT
7. Role recommendation using fine-tuned BERT classifier
8. Feedback generation

## Scoring methodology
The final score strictly follows the required formula:

```text
score = (0.6 * skillMatchScore) + (0.3 * experienceReleveanceScore) + (0.1 * keywordRelevanceScore)
```

### Metric details
- **skillMatchScore** = percentage of job-required skills found in the resume
- **experienceRelevanceScore** = percentage alignment between candidate experience and required experience
- **keywordRelevanceScore** = TF-IDF cosine similarity between resume text and job description text converted to a 0-100 scale

### Interpretation
- 80-100: strong match
- 60-79: moderate match
- 40-59: weak match
- 0-39: high rejection risk

## Dataset strategy
This project is intended to be trained on Kaggle datasets.

### Suggested datasets
- Resume and Job Description: resume-job comparison data
- Resume Dataset: resume category or job-title training data
- Resume Screening Dataset4500: structured resume screening experiments

### Training plan
1. Fine-tune `bert-base-uncased` on a Kaggle resume classification dataset.
2. Save the trained model under `models/job_title_classifier`.
3. Use the trained classifier for recommended job titles.
4. Build or expand the skill lexicon using Kaggle job descriptions.

## API specification

### `GET /health`
Returns service health.

### `POST /analyze`
Accepts JSON:

```json
{
  "resume_text": "candidate resume text",
  "job_description": "target job description"
}
```

### `POST /analyze-upload`
Accepts multipart form data:
- `resume_file` or `resume_text`
- `job_description`

## Example result schema

```json
{
  "overall_verdict": "Moderate Match",
  "score_breakdown": {
    "skillMatchScore": 72.5,
    "experienceRelevanceScore": 66.0,
    "keywordRelevanceScore": 58.2,
    "finalScore": 68.57,
    "semanticSimilarityScore": 74.1
  },
  "matched_skills": ["python", "sql", "fastapi"],
  "missing_skills": ["bert", "transformers"],
  "improvement_suggestions": ["Add relevant projects using BERT and NLP."],
  "suitable_job_titles": ["Backend Developer", "Data Analyst", "NLP Engineer"]
}
```

## Advantages
- Student-centric design
- Transparent formula
- Combines explainability and AI
- Uses practical Kaggle datasets
- Useful for final-year project/demo

## Limitations
- Experience extraction is heuristic unless richer structured data is available
- Skill extraction depends on lexicon quality
- Resume quality also depends on formatting and impact statements, not only content
- Domain adaptation is needed for specialized industries

## Suggested viva points
- Why BERT was chosen
- Why explainable scoring matters more than a single black-box output
- Why Kaggle data is useful for initial model training
- How the weighted formula reflects hiring priorities
- How this system helps students target more suitable roles

## Deployment options
- Local demonstration using FastAPI + Streamlit
- Docker deployment
- Cloud deployment on Render, Railway, Azure, or AWS

## Conclusion
The AI Powered Resume Ranking System is a meaningful academic and practical project. It directly addresses a common student problem: rejection because the resume is not aligned with the job description. By combining resume parsing, BERT-based analysis, ranking, and interpretable feedback, the system helps students improve their resumes and apply more strategically.
