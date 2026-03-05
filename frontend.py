import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/rank_resumes"

st.set_page_config(page_title="Resume Ranking System", layout="wide")

st.title("📄 AI Resume Ranking System")

st.markdown("Upload resumes and a job description to rank candidates.")

# Job description input
jd_text = st.text_area("Job Description", height=200)

# Candidate level
candidate_level = st.selectbox(
    "Candidate Level",
    ["internship", "entry", "experienced"]
)

# Resume uploader
uploaded_files = st.file_uploader(
    "Upload Resumes (PDF/DOCX)",
    accept_multiple_files=True
)

if st.button("Rank Resumes"):

    if not jd_text:
        st.warning("Please enter a Job Description")
        st.stop()

    if not uploaded_files:
        st.warning("Please upload at least one resume")
        st.stop()

    files = []

    for file in uploaded_files:
        files.append(
            ("files", (file.name, file.getvalue(), file.type))
        )

    data = {
        "jd_text": jd_text,
        "candidate_level": candidate_level
    }

    with st.spinner("Processing resumes..."):

        response = requests.post(
            API_URL,
            files=files,
            data=data
        )

    if response.status_code == 200:

        results = response.json()["ranking"]

        st.success("Ranking Completed!")

        st.subheader("🏆 Resume Rankings")

        for i, r in enumerate(results, start=1):

            st.write(
                f"{i}. **{r['resume']}** | Score: `{r['score']}` | Fit: **{r['fit']}**"
            )

    else:
        st.error("Error connecting to backend")