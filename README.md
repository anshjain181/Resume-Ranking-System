# AI Powered Resume Ranking System

A student-focused NLP project that explains **why a resume may get rejected** and shows **how to improve it**. The system accepts a resume and a job description, then returns:

- missing skills
- matched skills
- experience relevance
- keyword relevance
- final resume ranking score
- improvement suggestions
- suitable job titles for the candidate

## 1. Problem statement

Many students get rejected before interviews because their resumes are not aligned with a job description or an ATS-style screening process. This system helps students understand their resume flaws before applying.

## 2. Core idea

The system compares a student resume with a target job description using NLP and BERT-family models. It produces explainable feedback instead of a black-box score.

### Score formula

```text
score = (0.6 * skillMatchScore) + (0.3 * experienceReleveanceScore) + (0.1 * keywordRelevanceScore)
```

> Note: the implementation keeps the formula exactly as requested. In code, the variable is written as `experienceRelevanceScore`.

## 3. Proposed architecture

### Frontend
- **Streamlit** in Python
- Upload `.pdf`, `.docx`, or `.txt` resumes
- Paste job description
- Visual dashboard for score and improvement guidance

### Backend
- **FastAPI**
- Resume parsing
- Skill extraction
- Experience estimation
- Keyword relevance calculation
- Sentence-BERT semantic similarity
- Optional fine-tuned **BERT** job-title classifier

### Model layer
- `all-MiniLM-L6-v2` for semantic comparison
- `bert-base-uncased` fine-tuned on a Kaggle resume dataset for role prediction/job-title recommendation

## 4. Folder structure

```text
ai_resume_ranking_system/
├── backend/
│   ├── app.py
│   ├── schemas.py
│   └── services/
├── frontend/
│   └── streamlit_app.py
├── training/
│   ├── train_job_title_classifier.py
│   └── build_skill_lexicon.py
├── tests/
│   └── test_scoring.py
├── data/
│   └── datasets_and_sources.md
├── requirements.txt
└── README.md
```

## 5. Main modules

### Resume parser
Reads PDF, DOCX, and TXT resumes and converts them into clean text.

### Skill extractor
Finds important technical and soft skills from the resume and job description.

### Experience analyzer
Estimates candidate years of experience and compares them to the job requirement.

### Keyword relevance engine
Uses TF-IDF and cosine similarity to calculate ATS-style keyword overlap.

### Final scoring engine
Applies the required formula:

```python
final_score = (0.6 * skillMatchScore) + (0.3 * experienceRelevanceScore) + (0.1 * keywordRelevanceScore)
```

### Job title recommender
Uses a fine-tuned BERT classifier if available, otherwise falls back to skill-based role suggestions.

## 6. Kaggle datasets for training

Use at least one of the following Kaggle datasets:

1. **Resume and Job Description**  
   https://www.kaggle.com/datasets/pranavvenugo/resume-and-job-description

2. **Resume Dataset**  
   https://www.kaggle.com/datasets/saugataroyarghya/resume-dataset

3. **Resume Screening Dataset4500**  
   https://www.kaggle.com/datasets/kawsertalukder/resume-screening-dataset4500

### Recommended usage
- Use **Resume Dataset** or **Resume Screening Dataset4500** to fine-tune BERT for category/job-title prediction.
- Use **Resume and Job Description** for skill-gap analysis and evaluation of matching quality.

## 7. Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Run backend

```bash
uvicorn backend.app:app --reload
```

## 9. Run frontend

```bash
streamlit run frontend/streamlit_app.py
```

## 10. Train BERT job-title classifier

```bash
python training/train_job_title_classifier.py \
  --input_csv /path/to/kaggle_resume_dataset.csv \
  --output_dir ./models/job_title_classifier
```

If your dataset uses different column names, pass them explicitly:

```bash
python training/train_job_title_classifier.py \
  --input_csv /path/to/data.csv \
  --text_column Resume \
  --label_column Category
```

## 11. Build custom skill lexicon

```bash
python training/build_skill_lexicon.py \
  --input_csv /path/to/job_descriptions.csv \
  --text_column job_description \
  --output_json ./data/skill_lexicon.json
```

## 12. Example API usage

### JSON endpoint

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Python developer with 2 years of experience in FastAPI, SQL, and NLP.",
    "job_description": "Looking for an NLP engineer with Python, BERT, FastAPI, SQL, and 3 years experience."
  }'
```

### Upload endpoint

Use the Streamlit UI or a multipart form request to send a resume file plus job description.

## 13. Output fields

- `overall_verdict`
- `score_breakdown`
- `matched_skills`
- `missing_skills`
- `resume_only_skills`
- `experience_analysis`
- `improvement_suggestions`
- `suitable_job_titles`
- `keyword_matches`
- `keyword_gaps`

## 14. Why this project is good academically

- Solves a real student problem
- Uses explainable AI rather than only classification
- Combines parsing, NLP, ranking, and recommendation
- Uses Kaggle data for training
- Can be demonstrated with both UI and API

## 15. Future improvements

- add OCR for scanned resumes
- add section-wise resume quality analysis
- add grammar and action-verb scoring
- add multilingual support
- add recruiter dashboard
- deploy with Docker and cloud hosting
