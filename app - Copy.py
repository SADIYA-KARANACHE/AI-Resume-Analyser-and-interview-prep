import streamlit as st
import pdfplumber
import docx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

# -----------------------------
# LOAD MODEL
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# GROQ CLIENT
# -----------------------------
client = Groq(api_key="Enter your key")

# -----------------------------
# READ PDF
# -----------------------------
def read_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

# -----------------------------
# READ DOCX
# -----------------------------
def read_docx(file):
    doc = docx.Document(file)
    text = ""
    for para in doc.paragraphs:
        text += para.text
    return text


# -----------------------------
# SIMILARITY CALCULATION
# -----------------------------
def calculate_similarity(resume_text, jd_text):

    embeddings = model.encode([resume_text, jd_text])

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    return similarity * 100


# -----------------------------
# GROQ RESUME SUGGESTIONS
# -----------------------------
def generate_recommendations(resume_text, jd_text):

    resume_text = resume_text[:4000]
    jd_text = jd_text[:2000]

    prompt = f"""
You are an expert ATS resume analyzer.

Resume:
{resume_text}

Job Description:
{jd_text}

Provide:

1. Missing skills
2. Resume improvements
3. Keywords to add
4. Project suggestions
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    return response.choices[0].message.content


# -----------------------------
# GENERATE INTERVIEW QUESTIONS
# -----------------------------
def generate_questions(jd_text):

    prompt = f"""
You are an expert technical interviewer.

Based on this job description generate 3 interview questions.

Job Description:
{jd_text}

Return only the questions numbered.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )

    return response.choices[0].message.content


# -----------------------------
# ANALYZE USER ANSWERS
# -----------------------------
def analyze_answers(questions, answers, jd_text):

    prompt = f"""
You are an expert interview coach.

Job Description:
{jd_text}

Questions:
{questions}

Candidate Answers:
{answers}

Evaluate the answers and give:

1. Strengths
2. Weaknesses
3. How to improve
4. A better sample answer
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )

    return response.choices[0].message.content


# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("AI Resume Analyzer & Interview Coach")

st.write("Upload your resume and paste a job description.")

resume_file = st.file_uploader(
    "Upload Resume", type=["pdf", "docx"]
)

jd_text = st.text_area("Paste Job Description")


# -----------------------------
# RESUME ANALYSIS
# -----------------------------
if st.button("Analyze Resume"):

    if resume_file is not None and jd_text != "":

        if resume_file.type == "application/pdf":
            resume_text = read_pdf(resume_file)
        else:
            resume_text = read_docx(resume_file)

        score = calculate_similarity(resume_text, jd_text)

        st.subheader(" Resume Match Score")

        st.progress(int(score))

        st.success(f"Your resume matches **{score:.2f}%** with the job description")

        st.subheader("AI Resume Recommendations")

        with st.spinner("Analyzing resume..."):
            suggestions = generate_recommendations(resume_text, jd_text)

        st.write(suggestions)

        st.session_state["resume_text"] = resume_text

    else:
        st.warning("Upload resume and paste job description")


# -----------------------------
# INTERVIEW QUESTIONS
# -----------------------------
st.subheader(" AI Interview Preparation")

if st.button("Generate Interview Questions"):

    if jd_text != "":

        with st.spinner("Generating questions..."):
            questions = generate_questions(jd_text)

        st.session_state["questions"] = questions

        st.write(questions)

    else:
        st.warning("Please paste job description first")


# -----------------------------
# USER ANSWERS
# -----------------------------
if "questions" in st.session_state:

    st.subheader(" Write Your Answers")

    ans1 = st.text_area("Answer 1")
    ans2 = st.text_area("Answer 2")
    ans3 = st.text_area("Answer 3")

    if st.button("Analyze My Answers"):

        answers = f"""
Answer 1:
{ans1}

Answer 2:
{ans2}

Answer 3:
{ans3}
"""

        with st.spinner("AI evaluating answers..."):

            feedback = analyze_answers(
                st.session_state["questions"],
                answers,
                jd_text
            )

        st.subheader(" AI Interview Feedback")

        st.write(feedback)