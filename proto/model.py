"""
model.py — Machine Learning Models for SimuLife AI
Linear Regression: predicts numeric score
Decision Tree Classifier: predicts Low / Medium / High category
Models are trained on synthetic data from dataset.py
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from dataset import (
    get_education_data,
    get_finance_data,
    get_health_data,
    get_productivity_data,
)

# ─────────────────────────────────────────
# DOMAIN CONFIG
# Each domain maps to its feature columns and regression target
# ─────────────────────────────────────────

DOMAIN_CONFIG = {
    "education": {
        "features":     ["study_hours", "months", "sleep_hours", "revision_sessions", "mock_tests"],
        "reg_target":   "success_score",
        "clf_target":   "category",
        "get_data":     get_education_data,
        "output_label": "success_score",
    },
    "finance": {
        "features":     ["monthly_savings", "months", "income", "expenses_ratio", "investment_type_encoded"],
        "reg_target":   "savings_growth_score",
        "clf_target":   "category",
        "get_data":     get_finance_data,
        "output_label": "savings_growth_score",
    },
    "health": {
        "features":     ["workout_hours", "months", "diet_score", "sleep_hours", "water_intake_liters"],
        "reg_target":   "fitness_score",
        "clf_target":   "category",
        "get_data":     get_health_data,
        "output_label": "fitness_score",
    },
    "productivity": {
        "features":     ["focus_hours", "months", "distraction_level", "tasks_per_day", "break_frequency"],
        "reg_target":   "productivity_score",
        "clf_target":   "category",
        "get_data":     get_productivity_data,
        "output_label": "productivity_score",
    },
}

# Trained model store — populated by train_all_models()
_MODELS = {}


# ─────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────

def train_domain_models(domain: str):
    """
    Trains both LinearRegression and DecisionTreeClassifier for a domain.
    Stores models in the _MODELS dict.
    """
    config = DOMAIN_CONFIG[domain]
    df = config["get_data"]()

    features   = config["features"]
    reg_target = config["reg_target"]
    clf_target = config["clf_target"]

    X = df[features].values
    y_reg = df[reg_target].values

    # Encode category labels: Low=0, Medium=1, High=2
    le = LabelEncoder()
    y_clf = le.fit_transform(df[clf_target].astype(str))

    # Train/test split (for internal validation; full data used for final model)
    X_train, _, y_reg_train, _ = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    _, _, y_clf_train, _ = train_test_split(X, y_clf, test_size=0.2, random_state=42)

    # Linear Regression
    reg_model = LinearRegression()
    reg_model.fit(X_train, y_reg_train)

    # Decision Tree Classifier (max_depth=5 to avoid overfitting on synthetic data)
    clf_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    clf_model.fit(X_train, y_clf_train)

    _MODELS[domain] = {
        "reg":      reg_model,
        "clf":      clf_model,
        "le":       le,
        "features": features,
    }


def train_all_models():
    """Trains models for all 4 supported domains."""
    for domain in DOMAIN_CONFIG:
        train_domain_models(domain)
    print("[model.py] All domain models trained successfully.")


# ─────────────────────────────────────────
# FEATURE PREPARATION
# ─────────────────────────────────────────

def build_feature_vector(domain: str, parsed: dict) -> np.ndarray:
    """
    Builds a numpy feature vector from the parsed input dict.
    Missing values are filled with sensible defaults.
    """
    defaults = {
        # Education
        "study_hours": 2.0,
        "sleep_hours": 7.0,
        "revision_sessions": 5,
        "mock_tests": 3,
        # Finance
        "monthly_savings": 3000.0,
        "income": 30000.0,
        "expenses_ratio": 0.6,
        "investment_type_encoded": 0,
        # Health
        "workout_hours": 0.5,
        "diet_score": 5.0,
        "water_intake_liters": 2.0,
        # Productivity
        "focus_hours": 3.0,
        "distraction_level": 5.0,
        "tasks_per_day": 5,
        "break_frequency": 1.0,
        # Shared
        "months": 3,
        "savings": 3000.0,
    }

    # Merge parsed values over defaults
    merged = {**defaults}
    for k, v in parsed.items():
        if v is not None and k in defaults:
            merged[k] = v

    # Finance: "savings" field from parser → "monthly_savings" in dataset
    if domain == "finance" and parsed.get("savings") is not None:
        merged["monthly_savings"] = parsed["savings"]

    config = DOMAIN_CONFIG[domain]
    vector = np.array([merged.get(f, defaults.get(f, 0)) for f in config["features"]], dtype=float)
    return vector


# ─────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────

def predict_score(domain: str, parsed: dict) -> float:
    """
    Runs Linear Regression to predict the numeric score (0-100).
    """
    if domain not in _MODELS:
        train_domain_models(domain)

    X = build_feature_vector(domain, parsed).reshape(1, -1)
    score = _MODELS[domain]["reg"].predict(X)[0]
    return round(float(np.clip(score, 0, 100)), 2)


def predict_category(domain: str, parsed: dict) -> str:
    """
    Runs Decision Tree Classifier to predict category: Low / Medium / High
    """
    if domain not in _MODELS:
        train_domain_models(domain)

    X = build_feature_vector(domain, parsed).reshape(1, -1)
    le = _MODELS[domain]["le"]
    label_encoded = _MODELS[domain]["clf"].predict(X)[0]
    category = le.inverse_transform([label_encoded])[0]
    return category


def predict(domain: str, parsed: dict) -> dict:
    """
    Combined prediction: returns both numeric score and category.
    """
    score    = predict_score(domain, parsed)
    category = predict_category(domain, parsed)

    config = DOMAIN_CONFIG[domain]
    return {
        "domain":       domain,
        "score":        score,
        "score_label":  config["output_label"],
        "category":     category,
    }


# ─────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    train_all_models()

    tests = [
        ("education",    {"study_hours": 3.0, "months": 6}),
        ("finance",      {"savings": 5000,    "months": 24}),
        ("health",       {"workout_hours": 1, "months": 3}),
        ("productivity", {"focus_hours": 5,   "months": 2}),
    ]
    for domain, parsed in tests:
        result = predict(domain, parsed)
        print(f"\n{domain.upper()} → {result}")
