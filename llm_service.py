import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def extract_keywords(issue_text: str):
    """
    Extract important keywords from the issue using Groq LLM
    """
    prompt = f"""
    Extract 3 to 5 important keywords from the following IT issue.
    Return ONLY a comma-separated list.

    Issue:
    {issue_text}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content.strip()


def explain_alert(issue_text, top_match, score, alert_status):
    """
    Generate IT support resolution steps for the issue
    """
    prompt = f"""
    You are an experienced IT support engineer.

    A user reported the following issue:
    "{issue_text}"

    The closest matching issue already present in the system is:
    "{top_match}"

    Similarity score: {score}
    Alert status: {alert_status}

    Your task:
    - Identify the probable root cause
    - Provide clear, step-by-step resolution steps
    - Suggest preventive measures (if applicable)

    Guidelines:
    - Use bullet points
    - Keep steps practical and actionable
    - Write like an IT Service Desk knowledge article
    - Do NOT repeat the problem statement unnecessarily
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()
