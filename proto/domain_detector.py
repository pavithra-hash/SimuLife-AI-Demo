"""
domain_detector.py — Domain Detection for SimuLife AI
Detects the life domain from parsed input or raw text.
Supported: education, finance, health, productivity
"""

# ─────────────────────────────────────────
# DOMAIN KEYWORD MAP
# ─────────────────────────────────────────

DOMAIN_KEYWORDS = {
    "education": [
        "study", "learn", "exam", "course", "college", "university",
        "marks", "grade", "placement", "tutor", "homework", "revision",
        "test", "class", "lecture", "degree", "certification",
    ],
    "finance": [
        "save", "saving", "invest", "money", "rupee", "inr", "salary",
        "budget", "finance", "income", "expense", "loan", "emi",
        "fund", "stock", "sip", "bank", "wealth", "deposit",
    ],
    "health": [
        "workout", "exercise", "gym", "run", "jog", "fitness",
        "health", "weight", "calories", "diet", "sleep", "yoga",
        "meditate", "steps", "protein", "muscle", "cardio",
    ],
    "productivity": [
        "focus", "productive", "productivity", "work", "task",
        "distraction", "efficiency", "output", "goal", "habit",
        "schedule", "time management", "deep work", "pomodoro",
    ],
}

SUPPORTED_DOMAINS = list(DOMAIN_KEYWORDS.keys())


# ─────────────────────────────────────────
# DETECT FROM PARSED DICT
# ─────────────────────────────────────────

def detect_from_parsed(parsed: dict) -> str:
    """
    If the AI parser already identified a domain, use it directly.
    Also validates that it is a supported domain.
    """
    domain = parsed.get("domain", "").strip().lower() if parsed.get("domain") else ""

    if domain in SUPPORTED_DOMAINS:
        return domain

    # If domain field is missing or unrecognised, try from raw fields
    if parsed.get("study_hours") is not None:
        return "education"
    if parsed.get("savings") is not None:
        return "finance"
    if parsed.get("workout_hours") is not None:
        return "health"
    if parsed.get("focus_hours") is not None:
        return "productivity"

    return "unsupported"


# ─────────────────────────────────────────
# DETECT FROM RAW TEXT (keyword matching)
# ─────────────────────────────────────────

def detect_from_text(text: str) -> str:
    """
    Counts matching keywords per domain.
    Returns the domain with the highest count.
    Falls back to 'unsupported' if nothing matches.
    """
    text_lower = text.lower()
    scores = {domain: 0 for domain in SUPPORTED_DOMAINS}

    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[domain] += 1

    best_domain = max(scores, key=scores.get)
    if scores[best_domain] == 0:
        return "unsupported"

    return best_domain


# ─────────────────────────────────────────
# MAIN DETECT FUNCTION
# ─────────────────────────────────────────

def detect_domain(parsed: dict, raw_text: str = "") -> str:
    """
    Main entry point.
    First checks parsed dict, then falls back to raw text keyword matching.
    Returns one of: education, finance, health, productivity, unsupported
    """
    # Try parsed dict first
    domain = detect_from_parsed(parsed)

    if domain != "unsupported":
        return domain

    # Fall back to raw text keyword scoring
    if raw_text:
        domain = detect_from_text(raw_text)

    return domain


def is_supported(domain: str) -> bool:
    """Returns True if the domain is one of the 4 supported domains."""
    return domain in SUPPORTED_DOMAINS


def unsupported_message() -> str:
    """Returns a user-friendly message for unsupported domains."""
    return (
        "⚠️ This prototype currently supports only the following domains: "
        "Education, Finance, Health, and Productivity. "
        "Please rephrase your query to match one of these areas."
    )


# ─────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        ({"domain": "education", "study_hours": 3}, "If I study 3 hours daily"),
        ({"domain": None, "savings": 5000}, "save 5000 rupees monthly"),
        ({"domain": "fitness"}, "run 5km daily"),  # unsupported from parsed
        ({}, "cook recipes every day"),             # truly unsupported
    ]
    for parsed, text in samples:
        result = detect_domain(parsed, text)
        print(f"Parsed domain: {parsed.get('domain')} | Text: '{text}' → Detected: {result}")
