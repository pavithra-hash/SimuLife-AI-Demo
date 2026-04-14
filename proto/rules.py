"""
rules.py — Rule-Based Adjustment Layer for SimuLife AI
Adjusts ML predictions using domain-specific heuristics.
Returns adjusted score + explanation + recommendation.
"""

# ─────────────────────────────────────────
# EDUCATION RULES
# ─────────────────────────────────────────

def apply_education_rules(score: float, parsed: dict) -> tuple:
    adjustments = []

    study_hours = parsed.get("study_hours") or 0
    months      = parsed.get("months") or 0

    if 0 < study_hours < 1:
        score -= 10
        adjustments.append("⬇ Very low study hours (< 1 hr/day) significantly reduce chances.")

    elif study_hours >= 4:
        score += 5
        adjustments.append("⬆ Consistent high study hours (≥ 4 hrs/day) boost your score.")

    if 0 < months < 2:
        score -= 8
        adjustments.append("⬇ Very short duration (< 2 months) limits improvement.")

    elif months >= 6:
        score += 5
        adjustments.append("⬆ Long-term consistency (≥ 6 months) greatly improves outcomes.")

    explanation = " ".join(adjustments) if adjustments else "No major adjustments — input is within normal range."
    return round(min(max(score, 0), 100), 2), explanation


# ─────────────────────────────────────────
# FINANCE RULES
# ─────────────────────────────────────────

def apply_finance_rules(score: float, parsed: dict) -> tuple:
    adjustments = []

    savings = parsed.get("savings") or 0
    months  = parsed.get("months") or 0

    if 0 < savings < 500:
        score -= 10
        adjustments.append("⬇ Very low monthly savings (< ₹500) limit financial growth.")

    elif savings >= 10000:
        score += 8
        adjustments.append("⬆ High monthly savings (≥ ₹10,000) accelerate wealth building.")

    if months >= 12:
        score += 6
        adjustments.append("⬆ Saving for 12+ months gives strong compounding benefits.")

    elif months < 3:
        score -= 5
        adjustments.append("⬇ Very short saving period (< 3 months) limits meaningful growth.")

    explanation = " ".join(adjustments) if adjustments else "No major adjustments — input is within normal range."
    return round(min(max(score, 0), 100), 2), explanation


# ─────────────────────────────────────────
# HEALTH RULES
# ─────────────────────────────────────────

def apply_health_rules(score: float, parsed: dict) -> tuple:
    adjustments = []

    workout_hours = parsed.get("workout_hours") or 0
    months        = parsed.get("months") or 0

    if 0 < workout_hours < 0.5:
        score -= 10
        adjustments.append("⬇ Very short daily workout (< 30 min) gives minimal improvement.")

    elif 1 <= workout_hours <= 2:
        score += 7
        adjustments.append("⬆ Optimal workout duration (1–2 hrs/day) is highly effective.")

    elif workout_hours > 3:
        score -= 3
        adjustments.append("⬇ Workout > 3 hrs/day may lead to fatigue — consider recovery.")

    if months < 2:
        score -= 5
        adjustments.append("⬇ Health improvements take time — short duration limits results.")

    elif months >= 3:
        score += 4
        adjustments.append("⬆ Sustained effort over 3+ months produces visible health changes.")

    explanation = " ".join(adjustments) if adjustments else "No major adjustments — input is within normal range."
    return round(min(max(score, 0), 100), 2), explanation


# ─────────────────────────────────────────
# PRODUCTIVITY RULES
# ─────────────────────────────────────────

def apply_productivity_rules(score: float, parsed: dict) -> tuple:
    adjustments = []

    focus_hours = parsed.get("focus_hours") or 0
    months      = parsed.get("months") or 0

    goal_text = str(parsed.get("goal") or "").lower()
    raw_text  = str(parsed.get("_raw") or "").lower()
    combined  = goal_text + " " + raw_text

    if 0 < focus_hours < 2:
        score -= 8
        adjustments.append("⬇ Low focused hours (< 2 hrs/day) limit productivity gains.")

    elif focus_hours >= 5:
        score += 8
        adjustments.append("⬆ High daily focus time (≥ 5 hrs) indicates strong deep-work habit.")

    if "distraction" in combined and ("reduce" in combined or "less" in combined or "low" in combined):
        score += 5
        adjustments.append("⬆ Actively reducing distractions strongly boosts productivity.")

    if months >= 2:
        score += 3
        adjustments.append("⬆ Sustained 2+ months of focused work builds strong productive habits.")

    explanation = " ".join(adjustments) if adjustments else "No major adjustments — input is within normal range."
    return round(min(max(score, 0), 100), 2), explanation


# ─────────────────────────────────────────
# MAIN APPLY FUNCTION
# ─────────────────────────────────────────

RULE_FUNCTIONS = {
    "education":    apply_education_rules,
    "finance":      apply_finance_rules,
    "health":       apply_health_rules,
    "productivity": apply_productivity_rules,
}


def apply_rules(domain: str, score: float, parsed: dict) -> dict:

    if domain not in RULE_FUNCTIONS:
        return {
            "adjusted_score": score,
            "explanation": "No rules available for this domain.",
            "recommendation": "Increase effort for better results.",
        }

    adjusted_score, explanation = RULE_FUNCTIONS[domain](score, parsed)

    # 🔥 IMPROVED DOMAIN-BASED RECOMMENDATIONS

    if domain == "education":
        if adjusted_score < 40:
            recommendation = "Increase study time to at least 1–2 hours daily and extend duration beyond 3 months."
        elif adjusted_score < 70:
            recommendation = "Add revision sessions and weekly mock tests to improve performance."
        else:
            recommendation = "Maintain your current strategy for excellent academic success."

    elif domain == "finance":
        if adjusted_score < 40:
            recommendation = "Increase monthly savings and focus on long-term investment plans."
        elif adjusted_score < 70:
            recommendation = "Diversify your investments for better financial growth."
        else:
            recommendation = "Continue your current financial strategy for strong wealth building."

    elif domain == "health":
        if adjusted_score < 40:
            recommendation = "Increase workout time and improve diet consistency."
        elif adjusted_score < 70:
            recommendation = "Maintain regular exercise and balanced nutrition."
        else:
            recommendation = "Keep up your healthy routine for long-term fitness."

    elif domain == "productivity":
        if adjusted_score < 40:
            recommendation = "Reduce distractions and increase focused work hours."
        elif adjusted_score < 70:
            recommendation = "Improve consistency and maintain focus habits."
        else:
            recommendation = "Excellent productivity — maintain your current routine."

    else:
        recommendation = "Increase effort for better results."

    return {
        "adjusted_score": adjusted_score,
        "explanation": explanation,
        "recommendation": recommendation,
        "delta": round(adjusted_score - score, 2),
    }