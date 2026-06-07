from fastapi import FastAPI
from pydantic import BaseModel
from backend.services.model_service import ResumeAnalyzer

app = FastAPI()

# ==============================
# ✅ INIT ANALYZER (loads your best_model internally)
# ==============================
analyzer = ResumeAnalyzer()

# ==============================
# ✅ REQUEST FORMAT
# ==============================
class ResumeRequest(BaseModel):
    resume_text: str
    job_description: str

# ==============================
# ✅ MAIN ANALYSIS API
# ==============================
@app.post("/analyze")
def analyze(request: ResumeRequest):
    result = analyzer.analyze(
        resume_text=request.resume_text,
        job_description=request.job_description
    )
    return result

# ==============================
# ✅ HEALTH CHECK
# ==============================
@app.get("/")
def home():
    return {"message": "AI Resume Analyzer API is running 🚀"}