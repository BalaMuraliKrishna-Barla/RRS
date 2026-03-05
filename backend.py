# ================================================================
# Resume Ranking System Backend
# ================================================================

import io
import json
import numpy as np

from fastapi import FastAPI, UploadFile, File, Form
from typing import List

from google import genai
from google.genai import types

from docx import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

import nltk
nltk.download("punkt")

# ================================================================
# CONFIG
# ================================================================

GOOGLE_API_KEY = "AIzaSyAriVqIHEl5si5_k179g9W_E8UQbPrBNDs"
client = genai.Client(api_key=GOOGLE_API_KEY)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

app = FastAPI(title="Resume Ranking System")


# ================================================================
# SECTION EXTRACTION
# ================================================================

def safe_parse_llm_json(response_text):

    cleaned = response_text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        return {}

    json_string = cleaned[start:end+1]

    try:
        return json.loads(json_string)

    except json.JSONDecodeError:
        # fallback cleaning
        json_string = json_string.replace("\n", " ")
        json_string = json_string.replace(",]", "]")
        json_string = json_string.replace(",}", "}")

        try:
            return json.loads(json_string)
        except:
            return {}

def extract_structured_resume_from_pdf(pdf_bytes):

    prompt = """
Extract resume sections into JSON:

experience
projects
skills
certifications
education

Output only JSON.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            prompt
        ],
        config={"temperature":0}
    )

    return safe_parse_llm_json(response.text)


def extract_raw_text_from_docx(file_bytes):

    doc = Document(io.BytesIO(file_bytes))
    text = []

    for p in doc.paragraphs:
        if p.text.strip():
            text.append(p.text.strip())

    return "\n".join(text)


def extract_structured_resume_from_docx(file_bytes):

    raw_text = extract_raw_text_from_docx(file_bytes)

    prompt = f"""
Resume text:
{raw_text}

Extract into JSON sections:
experience, projects, skills, certifications, education
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt]
    )

    return safe_parse_llm_json(response.text)


def extract_resume_structured(filename, file_bytes):

    if filename.endswith(".pdf"):
        return extract_structured_resume_from_pdf(file_bytes)

    if filename.endswith(".docx"):
        return extract_structured_resume_from_docx(file_bytes)

    raise ValueError("Unsupported format")


#  Sanitization function to ensure all sections are consistent strings (empty if missing)
def sanitize_sections(sections):

    normalized = {}

    for k, v in sections.items():

        # if None
        if v is None:
            normalized[k] = ""
            continue

        # if string
        if isinstance(v, str):
            normalized[k] = v
            continue

        # if list
        if isinstance(v, list):

            clean_items = []

            for item in v:

                if isinstance(item, str):
                    clean_items.append(item)

                elif isinstance(item, dict):
                    # convert dict → text
                    clean_items.append(" ".join(str(val) for val in item.values()))

                else:
                    clean_items.append(str(item))

            normalized[k] = " ".join(clean_items)
            continue

        # fallback
        normalized[k] = str(v)

    return normalized


# ================================================================
# SIMILARITY CALCULATIONS
# ================================================================

def embed_resume_sections(resume_sections):

    embeddings = {}

    for sec, txt in resume_sections.items():

        # convert list → string
        if isinstance(txt, list):
            txt = " ".join(txt)

        if txt and txt.strip():
            emb = embedding_model.encode(txt, convert_to_numpy=True)
            embeddings[sec] = emb.reshape(1, -1)
        else:
            embeddings[sec] = None

    return embeddings

def compute_semantic_similarity(section_embeddings, jd_embedding):

    scores = {}

    for sec, emb in section_embeddings.items():

        if emb is None:
            scores[sec] = 0
        else:
            scores[sec] = float(cosine_similarity(emb, jd_embedding)[0][0])

    return scores


def compute_keyword_similarity(sections, jd_text):

    scores = {}

    for sec, txt in sections.items():

        if txt.strip():

            vec = TfidfVectorizer(stop_words="english")
            tfidf = vec.fit_transform([jd_text, txt])

            scores[sec] = float(
                cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            )

        else:
            scores[sec] = 0

    return scores


def compute_hybrid_scores(semantic, keyword):

    hybrid = {}

    for s in semantic:
        hybrid[s] = 0.75 * semantic[s] + 0.25 * keyword[s]

    return hybrid


# ================================================================
# SCORING PIPELINE
# ================================================================

def compute_section_lengths(resume_sections):

    lengths = {}

    for s, txt in resume_sections.items():

        if isinstance(txt, list):
            txt = " ".join(txt)

        lengths[s] = len(txt.split()) if txt else 0

    return lengths


def compute_length_penalties(lengths):

    return {s: 1 + (l / 1000) for s, l in lengths.items()}


def compute_normalized_scores(hybrid, penalties):

    return {s: hybrid[s] / penalties[s] for s in hybrid}


DYNAMIC_WEIGHTS = {
    "entry": {
        "experience": 0.20,
        "projects": 0.45,
        "skills": 0.20,
        "education": 0.10,
        "certifications": 0.05
    },
    "internship": {
        "experience": 0.15,
        "projects": 0.35,
        "skills": 0.25,
        "education": 0.20,
        "certifications": 0.05
    },
    "experienced": {
        "experience": 0.45,
        "projects": 0.20,
        "skills": 0.20,
        "education": 0.10,
        "certifications": 0.05
    }
}


def detect_available_sections(sections):

    return [s for s, txt in sections.items() if txt.strip()]


def renormalize_weights(base_weights, available):

    total = sum(base_weights[s] for s in available)

    return {s: base_weights[s] / total for s in available}


def compute_weighted_score(normalized, weights):

    score = 0

    for s in weights:
        score += normalized.get(s, 0) * weights[s]

    return score


def apply_boost(score):

    return min(score * 1.55, 1)


def classify_fit(score):

    if score >= 0.70:
        return "Excellent Fit"

    elif score >= 0.50:
        return "Moderate Fit"

    elif score >= 0.35:
        return "Weak Fit"

    else:
        return "Poor Fit"




# ================================================================
# API ENDPOINT
# ================================================================

@app.post("/rank_resumes")
async def rank_resumes(
        jd_text: str = Form(...),
        candidate_level: str = Form(...),
        files: List[UploadFile] = File(...)
):

    jd_embedding = embedding_model.encode(
        jd_text, convert_to_numpy=True
    ).reshape(1, -1)

    base_weights = DYNAMIC_WEIGHTS[candidate_level]

    results = []

    for file in files:

        try:

            content = await file.read()

            sections = sanitize_sections(
                extract_resume_structured(file.filename, content)
            )

            embeds = embed_resume_sections(sections)

            semantic = compute_semantic_similarity(embeds, jd_embedding)

            keyword = compute_keyword_similarity(sections, jd_text)

            hybrid = compute_hybrid_scores(semantic, keyword)

            lengths = compute_section_lengths(sections)

            penalties = compute_length_penalties(lengths)

            normalized = compute_normalized_scores(hybrid, penalties)

            available = detect_available_sections(sections)

            weights = renormalize_weights(base_weights, available)

            raw_score = compute_weighted_score(normalized, weights)

            final_score = apply_boost(raw_score)

            fit = classify_fit(final_score)

            results.append({
                "resume": file.filename,
                "score": round(final_score, 4),
                "fit": fit
            })

        except Exception as e:

            # If one resume fails, continue processing others
            results.append({
                "resume": file.filename,
                "score": 0,
                "fit": "Parsing Failed",
                "error": str(e)
            })

            continue

    # Sort results by score
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return {"ranking": results}