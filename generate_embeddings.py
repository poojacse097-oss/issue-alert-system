from sentence_transformers import SentenceTransformer
import psycopg2

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to PostgreSQL
conn = psycopg2.connect(
    host="localhost",
    database="issue_alert_db",
    user="postgres",
    password="Postgres"
)
cur = conn.cursor()

# Fetch issues
cur.execute("""
    SELECT incident_number, short_description, description
    FROM issues
    WHERE embedding IS NULL
""")

rows = cur.fetchall()

for incident_number, short_desc, desc in rows:
    text = f"{short_desc}. {desc}"
    embedding = model.encode(text).tolist()

    cur.execute(
        "UPDATE issues SET embedding = %s WHERE incident_number = %s",
        (embedding, incident_number)
    )

conn.commit()
cur.close()
conn.close()

print("Embeddings generated and stored successfully")
