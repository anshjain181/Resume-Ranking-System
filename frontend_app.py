import streamlit as st
import requests

st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("AI Resume Analyzer")
st.write("Analyze your resume and get job recommendations")

# INPUT
resume_text = st.text_area("Paste your Resume Text")
job_description = st.text_area("Paste Job Description")

if st.button("Analyze Resume"):

    response = requests.post(
        "http://127.0.0.1:8000/analyze",
        json={
            "resume_text": resume_text,
            "job_description": job_description
        }
    )

    if response.status_code == 200:
        data = response.json()

        st.success("Analysis Complete")

        # =========================
        # VERDICT
        # =========================
        st.subheader("Overall Verdict")
        st.write(data["overall_verdict"])

        # =========================
        # SCORE
        # =========================
        st.subheader("Score")

        score = data["score_breakdown"]["finalScore"]
        st.progress(score / 100)

        # =========================
        # SCORE BREAKDOWN
        # =========================
        st.subheader("Score Breakdown")

        scores = data["score_breakdown"]

        st.write(f"Final Score: {scores['finalScore']}%")
        st.write(f"Skill Match: {scores['skillMatchScore']}")
        st.write(f"Experience: {scores['experienceScore']}")
        st.write(f"Keyword Match: {scores['keywordMatchScore']}")
        st.write(f"Semantic Score: {scores['semanticScore']}")

        # =========================
        # MATCHED SKILLS
        # =========================
        st.subheader("Matched Skills")

        for skill in data["matched_skills"]:
            st.write(f"- {skill}")

        # =========================
        # MISSING SKILLS
        # =========================
        st.subheader("Missing Skills")

        for skill in data["missing_skills"]:
            st.write(f"- {skill}")

        # =========================
        # JOB ROLES
        # =========================
        st.subheader("Suitable Job Titles")

        for job in data["suitable_job_titles"]:
            st.write(f"- {job}")

        # =========================
        # SUGGESTIONS
        # =========================
        st.subheader("Suggestions")

        for s in data["improvement_suggestions"]:
            st.write(f"- {s}")

    else:
        st.error("Backend Error")