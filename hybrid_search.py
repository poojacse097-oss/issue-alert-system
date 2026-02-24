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
    "password": "Postgres"   # change if needed
}

SIMILARITY_THRESHOLD = 0.70
KEYWORD_OVERLAP_THRESHOLD = 2

# -----------------------------
# Helper: keyword overlap
# -----------------------------
def keyword_overlap(keywords, text):
    text = text.lower()
    return sum(1 for kw in keywords if kw in text)

# -----------------------------
# Load model
# -----------------------------
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# New issue
# -----------------------------
new_issue_text = "User unable to login after password reset"
query_embedding = model.encode(new_issue_text).reshape(1, -1)

# -----------------------------
# LLM keyword extraction
# -----------------------------
keywords_text = extract_keywords(new_issue_text)
keywords = [k.strip().lower() for k in keywords_text.split(",")]
print("\nLLM Extracted Keywords:", keywords)

# -----------------------------
# DB connection
# -----------------------------
conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()

# -----------------------------
# Keyword-based search
# -----------------------------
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

# Fallback
if not rows:
    cur.execute("""
        SELECT incident_number, short_description, embedding
        FROM issues
        WHERE embedding IS NOT NULL
    """)
    rows = cur.fetchall()

# -----------------------------
# Semantic similarity
# -----------------------------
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

# -----------------------------
# Hybrid decision (METHOD 2)
# -----------------------------
if similarity >= SIMILARITY_THRESHOLD and overlap >= KEYWORD_OVERLAP_THRESHOLD:
    alert_status = False   # duplicate
else:
    alert_status = True    # new issue

# -----------------------------
# LLM explanation
# -----------------------------
explanation = explain_alert(
    new_issue_text,
    top_match[1],
    round(similarity, 2),
    alert_status
)

# -----------------------------
# Output
# -----------------------------
print("\nHybrid Search Result (Method 2)")
print("--------------------------------")
print("New Issue:", new_issue_text)
print("Top Match:", top_match[0])
print("Description:", top_match[1])
print("Similarity Score:", round(similarity, 2))
print("Keyword Overlap Count:", overlap)
print("Alert Status:", alert_status)

print("\nLLM Explanation:")
print(explanation)

cur.close()
conn.close()