"""
simulator.py — Scenario Simulation Engine for SimuLife AI
Generates 3 effort scenarios (Low / Medium / High) for any domain.
Uses model.py for predictions and rules.py for adjustments.
"""

import copy
from model import predict
from rules import apply_rules

# ─────────────────────────────────────────
# SCENARIO MULTIPLIERS
# ─────────────────────────────────────────

SCENARIO_MULTIPLIERS = {
    "education": {
        "low":    {"study_hours": 0.5, "months": 0.5,  "revision_sessions": 0.3, "mock_tests": 0.3},
        "medium": {"study_hours": 1.0, "months": 1.0,  "revision_sessions": 1.0, "mock_tests": 1.0},
        "high":   {"study_hours": 1.5, "months": 1.5,  "revision_sessions": 2.0, "mock_tests": 2.0},
    },
    "finance": {
        "low":    {"savings": 0.4,  "months": 0.5, "investment_type_encoded": 0},
        "medium": {"savings": 1.0,  "months": 1.0, "investment_type_encoded": 1},
        "high":   {"savings": 2.0,  "months": 2.0, "investment_type_encoded": 2},
    },
    "health": {
        "low":    {"workout_hours": 0.4, "months": 0.5, "diet_score": 0.5},
        "medium": {"workout_hours": 1.0, "months": 1.0, "diet_score": 1.0},
        "high":   {"workout_hours": 1.5, "months": 1.5, "diet_score": 1.3},
    },
    "productivity": {
        "low":    {"focus_hours": 0.5, "months": 0.5, "distraction_level": 2.0},
        "medium": {"focus_hours": 1.0, "months": 1.0, "distraction_level": 1.0},
        "high":   {"focus_hours": 1.5, "months": 1.5, "distraction_level": 0.5},
    },
}

SCENARIO_LABELS = {
    "low":    "🐢 Low Effort",
    "medium": "⚡ Medium Effort",
    "high":   "🚀 High Effort",
}

# ─────────────────────────────────────────
# FEATURE LIMITS
# ─────────────────────────────────────────

FEATURE_CLAMPS = {
    "study_hours":             (0.5, 12),
    "workout_hours":           (0.25, 4),
    "focus_hours":             (0.5, 12),
    "months":                  (1, 60),
    "savings":                 (100, 200000),
    "diet_score":              (1, 10),
    "distraction_level":       (0, 10),
    "revision_sessions":       (0, 30),
    "mock_tests":              (0, 20),
    "investment_type_encoded": (0, 2),
}

def clamp(value, low, high):
    return max(low, min(high, value))

# ─────────────────────────────────────────
# BUILD SCENARIO
# ─────────────────────────────────────────

def build_scenario_parsed(domain: str, base_parsed: dict, level: str) -> dict:
    mults  = SCENARIO_MULTIPLIERS[domain][level]
    result = copy.deepcopy(base_parsed)

    for field, multiplier in mults.items():
        current = base_parsed.get(field)

        if current is None:
            defaults = {
                "study_hours": 2.0, "months": 3, "revision_sessions": 5,
                "mock_tests": 3, "savings": 3000, "workout_hours": 0.5,
                "diet_score": 5.0, "focus_hours": 3.0, "distraction_level": 5.0,
                "investment_type_encoded": 0,
            }
            current = defaults.get(field, 1.0)

        if field == "investment_type_encoded":
            result[field] = int(multiplier)
        elif field == "distraction_level":
            raw = float(current) * multiplier
            result[field] = clamp(raw, *FEATURE_CLAMPS.get(field, (0, 999)))
        else:
            raw = float(current) * multiplier
            limits = FEATURE_CLAMPS.get(field, (0, 999))
            result[field] = round(clamp(raw, *limits), 2)

    return result

# ─────────────────────────────────────────
# RUN SCENARIO (UPDATED)
# ─────────────────────────────────────────

def run_scenario(domain: str, parsed: dict, level: str) -> dict:
    scenario_parsed = build_scenario_parsed(domain, parsed, level)

    ml_result   = predict(domain, scenario_parsed)
    base_score  = ml_result["score"]

    rule_result     = apply_rules(domain, base_score, scenario_parsed)
    adjusted_score  = rule_result["adjusted_score"]
    explanation     = rule_result["explanation"]
    recommendation = rule_result.get("recommendation", "Increase effort for better results.")  # ✅ fixed   # ✅ NEW

    # Category from score
    if adjusted_score < 30:
        final_category = "Low"
    elif adjusted_score < 60:
        final_category = "Medium"
    elif adjusted_score < 80:
        final_category = "Good"
    else:
        final_category = "Excellent"

    return {
        "level": level,
        "label": SCENARIO_LABELS[level],
        "features_used": {k: v for k, v in scenario_parsed.items() if not k.startswith("_")},
        "base_score": base_score,
        "adjusted_score": adjusted_score,
        "category": final_category,
        "explanation": explanation,
        "recommendation": recommendation,   # ✅ NEW
    }

# ─────────────────────────────────────────
# SIMULATE
# ─────────────────────────────────────────

def simulate(domain: str, parsed: dict) -> list:
    scenarios = []
    for level in ["low", "medium", "high"]:
        scenarios.append(run_scenario(domain, parsed, level))
    return scenarios