import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Extract text from PDF
def extract_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# Streamlit UI
st.title("AI Resume Analyzer")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

job_description = st.text_area("Enter Job Description")

if uploaded_file and job_description:
    resume_text = extract_text(uploaded_file)

    # Compare resume and job description
    text = [resume_text, job_description]

    cv = CountVectorizer()
    matrix = cv.fit_transform(text)

    score = cosine_similarity(matrix)[0][1]

    st.subheader(f"Resume Match Score: {round(score*100,2)}%")

    # Basic keyword suggestion
    resume_words = set(resume_text.lower().split())
    jd_words = set(job_description.lower().split())

    missing_skills = jd_words - resume_words

    st.subheader("Missing Keywords:")
    st.write(list(missing_skills)[:10])
    st.success("Analysis Complete ✅")