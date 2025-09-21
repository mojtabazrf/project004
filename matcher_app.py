import os
import json
import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from openai import OpenAI
from dotenv import load_dotenv

# مسیر فایل‌ها
resumes_file = "resumes.json"
jobs_file = "job_opportunities.json"

# بارگذاری داده‌ها
with open(resumes_file, "r", encoding="utf-8") as f:
    resumes = json.load(f)

with open(jobs_file, "r", encoding="utf-8") as f:
    jobs = json.load(f)


# بارگذاری توکن
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://api.metisai.ir/openai/v1")

def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=text,
        encoding_format = "float"
    )
    return response.data[0].embedding

# گرفتن متن رزومه‌ها و شغل‌ها
resume_texts = [r["text"] for r in resumes]
job_texts = [j["text"] for j in jobs]

# ساخت embedding‌ها
resume_embeddings = [get_embedding(text) for text in resume_texts]
job_embeddings = [get_embedding(text) for text in job_texts]


# اصلاح تابع find_top_matches
def find_top_matches(job_idx, top_n=3):
    job_emb = np.array(job_embeddings[job_idx]).reshape(1, -1)
    distances = euclidean_distances(job_emb, resume_embeddings)[0]  # distances array
    top_indices = distances.argsort()[:top_n]  # top N indices

    top_resumes = []
    for idx in top_indices:
        resume = resumes[idx]
        score = distances[idx]
        top_resumes.append({
            "id": resume.get("id", "No ID"),
            "title": resume.get("title", "No Title"),
            "text": resume.get("text", "No Text"),
            "key_words": resume.get("key_words", []),
            "score": score
        })
    return top_resumes



st.set_page_config(page_title="Resume-to-Job Matcher", layout="wide")
st.title("🧠 Resume-to-Job Matcher")

# Sidebar: list all job titles as fixed radio buttons
job_titles = [j["title"] for j in jobs]
selected_job_title = st.sidebar.radio("Job Opportunities:", job_titles)

# Only display details after a job is selected
if selected_job_title:
    job_idx = job_titles.index(selected_job_title)
    selected_job = jobs[job_idx]

    # Job info box
    with st.expander("Job Details", expanded=True):
        st.subheader(f"Title: {selected_job.get('title', 'No Title')}")
        st.markdown(f"Job ID: {selected_job.get('id', 'No ID')}")
        st.markdown(f"**Description:**\n{selected_job.get('text', 'No Description')}")
        st.markdown(f"**Key Words:** {', '.join(selected_job.get('key_words', []))}")

    # Top 3 resumes box
    top_matches = find_top_matches(job_idx, top_n=3)
    with st.expander("Top 3 Matching Resumes", expanded=True):
        for i, resume in enumerate(top_matches, 1):
            st.subheader(f"**Title:** {resume['title']}")
            st.markdown(f"{i}. Resume ID: {resume['id']}")
            st.markdown(f"**Description:**\n{resume['text']}")
            st.markdown(f"**Key Words:** {', '.join(resume['key_words'])}")
            st.markdown(f"**Embedding Score (Euclidean Distance):** {resume['score']:.4f}")
            st.markdown("---")



