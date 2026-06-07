from __future__ import annotations

import os
import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="AI Powered Resume Ranking System", page_icon="📄", layout="wide")
st.title("📄 AI Powered Resume Ranking System")
st.caption("Student-centric resume feedback system for identifying rejection risks, missing skills, and better-fit roles.")

with st.sidebar:
    st.header("How it works")
    st.write(
        "1. Upload or paste your resume.\n"
        "2. Paste the target job description.\n"
        "3. Get score, gaps, and role suggestions."
    )
    st.info("Backend: FastAPI + BERT-family NLP models | Frontend: Streamlit")

col1, col2 = st.columns(2)

with col1:
    uploaded_resume = st.file_uploader("Upload resume (.pdf, .docx, .txt)", type=["pdf", "docx", "txt"])
    resume_text = st.text_area("Or paste resume text", height=320)

with col2:
    job_description = st.text_area("Paste job description", height=420)

run = st.button("Analyze Resume", type="primary", use_container_width=True)

if run:
    if not job_description.strip():
        st.error("Please paste a job description.")
    elif uploaded_resume is None and not resume_text.strip():
        st.error("Please upload a resume or paste resume text.")
    else:
        with st.spinner("Analyzing resume against job description..."):
            try:
                if uploaded_resume is not None:
                    files = {"resume_file": (uploaded_resume.name, uploaded_resume.getvalue(), uploaded_resume.type or "application/octet-stream")}
                    data = {"job_description": job_description}
                    response = requests.post(f"{API_BASE_URL}/analyze-upload", files=files, data=data, timeout=180)
                else:
                    response = requests.post(
                        f"{API_BASE_URL}/analyze",
                        json={"resume_text": resume_text, "job_description": job_description},
                        timeout=180,
                    )

                response.raise_for_status()
                result = response.json()

                sb = result["score_breakdown"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Final Score", f"{sb['finalScore']:.2f}")
                m2.metric("Skill Match", f"{sb['skillMatchScore']:.2f}")
                m3.metric("Experience Relevance", f"{sb['experienceRelevanceScore']:.2f}")
                m4.metric("Keyword Relevance", f"{sb['keywordRelevanceScore']:.2f}")
                st.success(f"Verdict: {result['overall_verdict']}")

                left, right = st.columns(2)
                with left:
                    st.subheader("Matched Skills")
                    st.write(result["matched_skills"] or ["No direct skill overlap found"])
                    st.subheader("Missing Skills")
                    st.write(result["missing_skills"] or ["No major skill gaps detected"])
                    st.subheader("Keyword Gaps")
                    st.write(result["keyword_gaps"] or ["No keyword gaps detected"])

                with right:
                    st.subheader("Suitable Job Titles")
                    st.write(result["suitable_job_titles"])
                    st.subheader("Experience Analysis")
                    st.json(result["experience_analysis"])
                    st.subheader("Improvement Suggestions")
                    for suggestion in result["improvement_suggestions"]:
                        st.write(f"- {suggestion}")

                with st.expander("Extracted Resume Summary"):
                    st.json(result["extracted_resume_summary"])
                with st.expander("Extracted Job Summary"):
                    st.json(result["extracted_job_summary"])
                with st.expander("Model Notes"):
                    st.write(result.get("notes", []))

            except requests.RequestException as exc:
                st.error(f"Unable to reach backend API: {exc}")
