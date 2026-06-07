import streamlit as st
import requests
import plotly.graph_objects as go
from fpdf import FPDF
import os

# ================= PAGE =================
st.set_page_config(page_title="AI Resume Analyzer", layout="wide")

# ================= THEME =================
if "theme" not in st.session_state:
    st.session_state.theme = "light"

# ================= SECTION (FIXED ICONS) =================
def section(title, icon_url):
    col1, col2 = st.columns([1, 12])

    with col1:
        st.image(icon_url, width=30)

    with col2:
        st.markdown(f"### {title}")

# ================= SIDEBAR =================
with st.sidebar:

    st.markdown("""
    <div style="text-align:center;">
        <img src="https://img.icons8.com/fluency/120/robot-2.png" width="80">
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## AI Analyzer")

    toggle = st.toggle("🌙 Dark Mode", value=(st.session_state.theme == "dark"))
    st.session_state.theme = "dark" if toggle else "light"

    st.markdown("---")

    resume_text = st.text_area("Resume Text", height=200)
    job_description = st.text_area("Job Description", height=200)

    analyze_btn = st.button("Analyze")

# ================= COLORS =================
if st.session_state.theme == "light":
    main_bg = "#f5f7fa"
    sidebar_bg = "#ffffff"
    card_bg = "rgba(255,255,255,0.9)"
    text_color = "#000"
    input_bg = "#ffffff"
    border = "#ccc"
    glow = "rgba(0, 114, 255, 0.4)"
else:
    main_bg = "#0e1117"
    sidebar_bg = "#161a23"
    card_bg = "rgba(40,40,40,0.95)"
    text_color = "#ffffff"
    input_bg = "#262730"
    border = "#444"
    glow = "rgba(0, 198, 255, 0.6)"

# ================= CSS (FIXED) =================
st.markdown(f"""
<style>

/* BACKGROUND */
.stApp {{
    background-color: {main_bg};
    color: {text_color};
}}

/* GRID BACKGROUND (FIXED) */
.stApp::before {{
    content: "";
    position: fixed;
    width: 100%;
    height: 100%;
    z-index: -1;
    background-image: radial-gradient(circle at 1px 1px, rgba(0,0,0,0.05) 1px, transparent 0);
    background-size: 40px 40px;
    opacity: 0.3;
}}

/* SIDEBAR */
section[data-testid="stSidebar"] {{
    background-color: {sidebar_bg} !important;
    border-right: 1px solid {border};
}}

/* TEXT */
h1, h2, h3, h4, h5, h6, p, label, span {{
    color: {text_color} !important;
}}

/* INPUT */
textarea, input {{
    background-color: {input_bg} !important;
    color: {text_color} !important;
    border: 1px solid {border} !important;
    border-radius: 10px !important;
}}

textarea:focus, input:focus {{
    border-color: #0072ff !important;
    box-shadow: 0 0 10px {glow};
}}

/* BUTTON */
.stButton>button {{
    background: linear-gradient(135deg, #00c6ff, #0072ff);
    color: white !important;
    border-radius: 12px;
    padding: 10px 20px;
    border: none;
}}

.stButton>button:hover {{
    transform: scale(1.05);
    box-shadow: 0 0 15px {glow};
}}

/* GLASS CARD */
.glass {{
    background: {card_bg};
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 20px;
    border: 1px solid {border};
    transition: 0.3s;
}}

.glass:hover {{
    border: 1px solid #0072ff;
    box-shadow: 0 0 20px {glow};
    transform: translateY(-3px);
}}

</style>
""", unsafe_allow_html=True)

# ================= TITLE =================
col1, col2 = st.columns([1, 8])

with col1:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=60)

with col2:
    st.markdown("## AI Resume Analyzer")

# ================= STOP IF EMPTY =================
if not resume_text or not job_description:
    st.info("Enter resume & job description to begin")
    st.stop()

# ================= PDF =================
def clean_text(text):
    return str(text).encode("latin-1", "ignore").decode("latin-1")

def generate_pdf(data):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, clean_text("Resume Analysis Report"), ln=True)

    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, clean_text(f"Match Score: {data['match_score']}"), ln=True)
    pdf.cell(200, 10, clean_text(f"Category: {data['job_prediction']}"), ln=True)
    pdf.cell(200, 10, clean_text(f"Verdict: {data['overall_verdict']}"), ln=True)

    # ================= JOB ROLES IN PDF =================
    pdf.ln(5)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, clean_text("Recommended Job Roles"), ln=True)

    pdf.set_font("Arial", size=12)

    roles = data.get("recommended_roles", [])

    if roles:
        for role in roles:
            pdf.cell(200, 8, clean_text(f"- {role}"), ln=True)
    else:
        pdf.cell(200, 8, clean_text("No roles found"), ln=True)

    if os.path.exists("gauge.png"):
        pdf.image("gauge.png", w=180)

    if os.path.exists("bar.png"):
        pdf.image("bar.png", w=180)

    if os.path.exists("pie.png"):
        pdf.image("pie.png", w=180)

    pdf.ln(5)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(200, 10, "Recommendations", ln=True)

    pdf.set_font("Arial", size=12)
    for r in data["recommendations"]:
        pdf.multi_cell(0, 8, clean_text("- " + r))

    file_path = "report.pdf"
    pdf.output(file_path)
    return file_path

# ================= ANALYZE =================
if analyze_btn:

    with st.spinner("Analyzing..."):
        res = requests.post(
            "http://127.0.0.1:8000/analyze",
            json={
                "resume_text": resume_text,
                "job_description": job_description
            }
        )

    if res.status_code == 200:
        data = res.json()

        score = data["match_score"]
        visuals = data["visual_data"]

        # ================= OVERVIEW =================
        section("Overview", "https://img.icons8.com/fluency/48/combo-chart.png")

        col1, col2 = st.columns(2)
        col1.metric("Category", data["job_prediction"])
        col2.metric("Verdict", data["overall_verdict"])

        # ================= GAUGE =================
        section("Match Score", "https://img.icons8.com/fluency/48/speed.png")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            gauge={'axis': {'range': [0, 100]}}
        ))

        st.plotly_chart(fig, use_container_width=True)
        fig.write_image("gauge.png")

        # ================= BAR =================
        section("Score Breakdown", "https://img.icons8.com/fluency/48/bar-chart.png")

        bar_data = visuals["bar_chart"]

        fig2 = go.Figure(data=[
            go.Bar(
                x=bar_data["labels"],
                y=bar_data["values"],
                text=[f"{v}%" for v in bar_data["values"]],
                textposition="outside"
            )
        ])

        st.plotly_chart(fig2, use_container_width=True)
        fig2.write_image("bar.png")

        # ================= PIE =================
        section("Skills Distribution", "https://img.icons8.com/fluency/48/pie-chart.png")

        pie_data = visuals["pie_chart"]

        fig3 = go.Figure(go.Pie(
            labels=pie_data["labels"],
            values=pie_data["values"],
            hole=0.4
        ))

        st.plotly_chart(fig3, use_container_width=True)
        fig3.write_image("pie.png")

        # ================= RECOMMENDED JOB ROLES =================
        section("Recommended Job Roles", "https://img.icons8.com/fluency/48/job.png")

        roles = data.get("recommended_roles", [])

        if roles:
            for role in roles:
                st.markdown(f"- {role}")
        else:
            st.markdown("No roles found")
            
        # ================= RECOMMENDATIONS =================
        section("Recommendations", "https://img.icons8.com/fluency/48/idea.png")

        for r in data["recommendations"]:
            st.markdown(f"- {r}")

        # ================= DOWNLOAD =================
        pdf_path = generate_pdf(data)

        with open(pdf_path, "rb") as f:
            st.download_button(
                "Download Report",
                f.read(),
                file_name="Resume_Report.pdf",
                mime="application/pdf"
            )