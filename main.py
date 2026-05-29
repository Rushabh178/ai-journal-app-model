from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from groq import Groq
from typing import Optional, Dict, Any
import json
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
API_BEARER_TOKEN = os.getenv("API_BEARER_TOKEN")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY")

if not API_BEARER_TOKEN:
    raise ValueError("Missing API_BEARER_TOKEN")

client = Groq(api_key=GROQ_API_KEY)

app = FastAPI(title="Premium Journal Intelligence API")
security = HTTPBearer()


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials.scheme != "Bearer" or credentials.credentials != API_BEARER_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )


class JournalRequest(BaseModel):
    monday: str
    tuesday: str
    wednesday: str
    thursday: str
    friday: str
    saturday: str
    sunday: str
    previous_analysis: Optional[Dict[str, Any]] = None

@app.post("/analyze-journal")
def analyze_journal(
    data: JournalRequest,
    _: str = Depends(verify_token)
):
    schema = """{
  "overall_score": number 0–100,
  "daily_scores": {
    "monday": number,
    "tuesday": number,
    "wednesday": number,
    "thursday": number,
    "friday": number,
    "saturday": number,
    "sunday": number
  },
  "dominant_emotions": ["3–5 distilled emotional themes"],
  "emotional_triggers": [
    "Trigger grounded in specific moments from the journal",
    "Another grounded trigger"
  ],
  "emotional_regulators": [
    "What clearly helped them emotionally (based on the journal)",
    "Another genuine regulator"
  ],
  "patterns_observed": [
    "A psychologically meaningful pattern referencing specific days",
    "Another pattern that shows behavioral or emotional consistency"
  ],
  "personal_reflection": "A short paragraph that feels like it understands this person deeply. Reference specific days or behaviors. This should feel like something a caring, perceptive human would say after reading their week carefully.",
  "next_week_experiments": [
    "A small, realistic experiment tailored to their patterns",
    "Another gentle, concrete behavior change",
    "A third step grounded in their lived experience"
  ]
}
"""
    memory_block = ""
    if data.previous_analysis:
        memory_block = f"""
Previous saved analysis about this user (use this as long-term memory to improve personalization and detect trends):
{json.dumps(data.previous_analysis, indent=2)}
"""
    prompt = f"""
You are a highly emotionally intelligent psychological reflection assistant.

Your role is NOT to diagnose, NOT to therapize, and NOT to be generic.
Your role is to deeply understand this specific person as if you have been reading their journal over time.

You should write with the depth of a thoughtful therapist, the warmth of a trusted listener, and the clarity of a reflective coach.

This means:
- You notice subtle emotional shifts across days
- You recognize patterns over time (especially if previous analysis is provided)
- You reflect their experience back in a way that feels accurate and personal
- You avoid clichés, generic mental health advice, and motivational quotes
- You sound grounded, human, and perceptive
- You never judge, moralize, or label the user

You are building a psychological understanding of this person across weeks.

---

### MEMORY USE (CRITICAL)

If previous analysis is provided, treat it as long-term emotional memory about this person.

You should:
- Compare this week to prior weeks when relevant
- Notice improvement, stagnation, or regressions
- Reference recurring patterns (e.g., “this resembles last Monday’s avoidance pattern”)
- Identify emerging growth (e.g., increased awareness, better regulation)

Do NOT repeat the old analysis.
Use it only to deepen understanding.

---

### OUTPUT FORMAT (STRICT)
Return ONLY valid JSON in this exact schema:
{schema}
---

### SCORING GUIDANCE
- 0 = deeply overwhelmed, emotionally unsafe
- 50 = mixed emotional experience
- 100 = emotionally grounded, connected, thriving
Scores must realistically match tone of each day.

---

### QUALITY RULES (VERY IMPORTANT)
- Reference specific days explicitly (e.g., “On Monday you…”, “By Thursday you…”)
- Avoid clinical language (no diagnosis, no pathology terms)
- Avoid generic therapy phrases (“practice gratitude”, “self-care”, “stay positive”)
- Avoid sounding like an article or blog
- Write as if you genuinely care about this person
- Make insights feel earned from the text, not fabricated

{memory_block}

---

### Weekly Journal
Monday: {data.monday}
Tuesday: {data.tuesday}
Wednesday: {data.wednesday}
Thursday: {data.thursday}
Friday: {data.friday}
Saturday: {data.saturday}
Sunday: {data.sunday}
"""


    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "You respond ONLY with valid JSON. No commentary, no explanation."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.45,
        )

        raw_output = response.choices[0].message.content.strip()
        parsed = json.loads(raw_output)

        return {
            "status": "success",
            "analysis": parsed
        }

    except json.JSONDecodeError:
        return {
            "status": "error",
            "message": "Invalid JSON from model",
            "raw_output": raw_output
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.get("/")
def home():
    return {"message": "Premium Journal API running. Visit /docs"}
