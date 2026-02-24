import streamlit as st
from sentence_transformers import SentenceTransformer
import psycopg2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from llm_service import extract_keywords, explain_alert

# -----------------------------
# Config
# -----------------------------
DB_CONFIG = {
    "host": "localhost",
    "database": "issue_alert_db",
    "user": "postgres",
    "password": "Postgres"
}

SIMILARITY_THRESHOLD = 0.70
KEYWORD_OVERLAP_THRESHOLD = 2

# -----------------------------
# Helper
# -----------------------------
def keyword_overlap(keywords, text):
    text = text.lower()
    return sum(1 for kw in keywords if kw in text)

# -----------------------------
# Load model once
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Issue Alert System", layout="centered")
st.title("🚨 Hybrid Issue Alert System")

user_issue = st.text_area(
    "Enter Issue Description",
    placeholder="User unable to login after password reset"
)

if st.button("Check Issue"):
    if not user_issue.strip():
        st.warning("Please enter an issue description.")
    else:
        with st.spinner("Analyzing issue..."):

            keywords_text = extract_keywords(user_issue)
            keywords = [k.strip().lower() for k in keywords_text.split(",")]

            query_embedding = model.encode(user_issue).reshape(1, -1)

            conn = psycopg2.connect(**DB_CONFIG)
            cur = conn.cursor()

            base_query = """
                SELECT incident_number, short_description, embedding
                FROM issues
                WHERE
            """
            conditions = []
            values = []

            for kw in keywords:
                conditions.append("(short_description ILIKE %s OR description ILIKE %s)")
                values.extend([f"%{kw}%", f"%{kw}%"])

            query = base_query + " OR ".join(conditions)
            cur.execute(query, values)
            rows = cur.fetchall()

            if not rows:
                cur.execute("""
                    SELECT incident_number, short_description, embedding
                    FROM issues
                    WHERE embedding IS NOT NULL
                """)
                rows = cur.fetchall()

            results = []
            for inc, desc, emb in rows:
                sim = cosine_similarity(
                    query_embedding,
                    np.array(emb).reshape(1, -1)
                )[0][0]
                results.append((inc, desc, sim))

            results.sort(key=lambda x: x[2], reverse=True)
            top_match = results[0]

            similarity = top_match[2]
            overlap = keyword_overlap(keywords, top_match[1])

            if similarity >= SIMILARITY_THRESHOLD and overlap >= KEYWORD_OVERLAP_THRESHOLD:
                alert_status = False
            else:
                alert_status = True

            explanation = explain_alert(
                user_issue,
                top_match[1],
                round(similarity, 2),
                alert_status
            )

            # -----------------------------
            # Display
            # -----------------------------
            st.subheader("🔍 Result")

            st.write("**Extracted Keywords (LLM):**", ", ".join(keywords))
            st.write("**Top Matching Incident:**", top_match[0])
            st.write("**Description:**", top_match[1])
            st.write("**Similarity Score:**", round(similarity, 2))
            st.write("**Keyword Overlap Count:**", overlap)

            if alert_status:
                st.error("🚨 Alert Status: TRUE (New Issue)")
            else:
                st.success("✅ Alert Status: FALSE (Duplicate Issue)")

            st.subheader("🧠 LLM Explanation")
            st.write(explanation)

            cur.close()
            conn.close()
