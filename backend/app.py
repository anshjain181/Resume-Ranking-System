from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import AnalyzeRequest, AnalyzeResponse
from backend.services.model_service import ResumeAnalyzer
from backend.services.parser import extract_text_from_upload


MODEL_DIR = os.getenv("JOB_TITLE_MODEL_DIR", "./models/job_title_classifier")
SKILL_LEXICON_PATH = os.getenv("SKILL_LEXICON_PATH", "./data/skill_lexicon.json")

app = FastAPI(title="AI Powered Resume Ranking System", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = ResumeAnalyzer()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=AnalyzeResponse)
async def analyze_resume(request: AnalyzeRequest):
    try:
        result = analyzer.analyze(request.resume_text, request.job_description)
        return AnalyzeResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/analyze-upload", response_model=AnalyzeResponse)
async def analyze_uploaded_resume(
    job_description: str = Form(...),
    resume_file: Optional[UploadFile] = File(default=None),
    resume_text: Optional[str] = Form(default=None),
):
    try:
        if resume_file is not None:
            content = await resume_file.read()
            parsed_resume = extract_text_from_upload(resume_file.filename, content)
        elif resume_text:
            parsed_resume = resume_text
        else:
            raise HTTPException(status_code=400, detail="Provide either resume_file or resume_text")

        result = analyzer.analyze(parsed_resume, job_description)
        return AnalyzeResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
