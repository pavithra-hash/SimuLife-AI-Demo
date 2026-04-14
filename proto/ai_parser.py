"""
ai_parser.py — Natural Language Input Parser for SimuLife AI
Uses Gemini API to extract structured JSON from user input.
Falls back to keyword-based parser if Gemini is unavailable.
"""

import os
import json
import re
from dotenv import load_dotenv

load_dotenv()  # Load GEMINI_API_KEY from .env

# ─────────────────────────────────────────
# GEMINI PARSER
# ─────────────────────────────────────────

def parse_with_gemini(user_input: str) -> dict:
    """
    Sends user input to Gemini API.
    Returns a structured dict with extracted fields.
    """
    try:
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-pro")

        # Strict prompt — tells Gemini to only return JSON, nothing else
        prompt = f"""
You are a structured data extractor. Extract information from the user input below.
Return ONLY a valid JSON object. Do not explain. Do not add any text outside the JSON.

Extract these fields if present (return null if missing):
- domain (one of: education, finance, health, productivity)
- study_hours (float, hours per day for studying)
- months (int, duration in months)
- savings (float, monthly savings amount)
- workout_hours (float, hours per day for workout)
- focus_hours (float, hours per day for focused work)
- duration (int, total duration in months if not already captured)
- goal (string, brief description of the user's goal)

User input: "{user_input}"

Respond with ONLY a JSON object like:
{{
  "domain": "education",
  "study_hours": 3.0,
  "months": 6,
  "savings": null,
  "workout_hours": null,
  "focus_hours": null,
  "duration": 6,
  "goal": "improve academic performance"
}}
"""
        response = model.generate_content(prompt)
        raw_text = response.text.strip()

        # Strip markdown code blocks if present
        raw_text = re.sub(r"```json|```", "", raw_text).strip()

        parsed = json.loads(raw_text)
        parsed["_source"] = "gemini"
        return parsed

    except Exception as e:
        # If Gemini fails for any reason, use fallback
        print(f"[ai_parser] Gemini unavailable: {e}. Using fallback parser.")
        return None


# ─────────────────────────────────────────
# FALLBACK KEYWORD PARSER
# ─────────────────────────────────────────

def parse_with_fallback(user_input: str) -> dict:
    """
    Simple rule/keyword-based parser.
    Extracts numeric values and domain keywords from raw text.
    Used when Gemini API is unavailable.
    """
    text = user_input.lower()

    # --- Domain detection ---
    domain = None
    if any(kw in text for kw in ["study", "learn", "exam", "course", "college", "marks", "placement"]):
        domain = "education"
    elif any(kw in text for kw in ["save", "saving", "invest", "money", "rupee", "salary", "finance", "budget"]):
        domain = "finance"
    elif any(kw in text for kw in ["workout", "exercise", "gym", "run", "fitness", "health", "weight"]):
        domain = "health"
    elif any(kw in text for kw in ["focus", "productive", "productivity", "work", "task", "distraction", "efficiency"]):
        domain = "productivity"

    # --- Extract numbers with context ---
    # Pattern: match number + optional decimal, look for nearby keywords
    def extract_number(pattern_list):
        for pat in pattern_list:
            m = re.search(pat, text)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    pass
        return None

    # study_hours
    study_hours = extract_number([
        r"study\s+(\d+\.?\d*)\s*hours?",
        r"(\d+\.?\d*)\s*hours?\s*(a day|per day|daily).*study",
    ])

    # workout_hours
    workout_hours = extract_number([
        r"workout\s+(\d+\.?\d*)\s*hours?",
        r"exercise\s+(\d+\.?\d*)\s*hours?",
        r"(\d+\.?\d*)\s*hours?\s*(a day|per day|daily).*workout",
        r"(\d+\.?\d*)\s*hours?\s*(a day|per day|daily).*exercise",
    ])

    # focus_hours
    focus_hours = extract_number([
        r"focus\s+(\d+\.?\d*)\s*hours?",
        r"(\d+\.?\d*)\s*hours?\s*(a day|per day|daily).*focus",
        r"(\d+\.?\d*)\s*hours?\s*(a day|per day|daily).*work",
    ])

    # savings (monthly amount)
    savings = extract_number([
        r"save\s+([\d,]+\.?\d*)\s*(rupees?|rs\.?|inr)?",
        r"([\d,]+\.?\d*)\s*(rupees?|rs\.?|inr)?\s*(every month|per month|monthly)",
    ])
    if savings:
        savings = float(str(savings).replace(",", ""))

    # months / duration
    months = extract_number([
        r"(\d+)\s*months?",
        r"for\s+(\d+)\s*months?",
    ])
    years = extract_number([r"(\d+)\s*years?", r"for\s+(\d+)\s*years?"])
    if years and not months:
        months = int(years * 12)
    elif years and months:
        months = int(months + years * 12)

    # --- Goal: simple extraction ---
    goal_map = {
        "education": "improve academic performance",
        "finance": "grow savings and financial health",
        "health": "improve fitness and wellness",
        "productivity": "increase focus and efficiency",
    }
    goal = goal_map.get(domain, "achieve personal goals")

    result = {
        "domain": domain,
        "study_hours": study_hours,
        "months": int(months) if months else None,
        "savings": savings,
        "workout_hours": workout_hours,
        "focus_hours": focus_hours,
        "duration": int(months) if months else None,
        "goal": goal,
        "_source": "fallback",
    }
    return result


# ─────────────────────────────────────────
# MAIN PARSE FUNCTION
# ─────────────────────────────────────────

def parse_input(user_input: str) -> dict:
    """
    Main entry point.
    Tries Gemini first; uses fallback parser if Gemini fails or key is missing.
    Returns structured dict with all extracted fields.
    """
    if not user_input or not user_input.strip():
        return {"error": "Empty input", "_source": "none"}

    # Try Gemini
    result = parse_with_gemini(user_input)

    # Use fallback if Gemini returned None
    if result is None:
        result = parse_with_fallback(user_input)

    return result


# ─────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        "If I study 3 hours daily for 6 months, what will happen?",
        "If I save 5000 rupees every month for 2 years, what will my financial progress look like?",
        "If I workout 1 hour daily for 3 months, how will my health improve?",
        "If I focus 5 hours a day and reduce distractions, how will my productivity change?",
    ]
    for t in tests:
        print(f"\nInput: {t}")
        print(f"Parsed: {parse_input(t)}")
