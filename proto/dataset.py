"""
dataset.py — Synthetic Dataset Generator for SimuLife AI
Generates realistic training data for Education, Finance, Health, Productivity domains.
Uses pandas and numpy. No external data sources needed.
"""

import numpy as np
import pandas as pd

# Fix random seed for reproducibility
np.random.seed(42)
N = 500  # Number of samples per domain


# ─────────────────────────────────────────
# EDUCATION DATASET
# ─────────────────────────────────────────
def get_education_data():
    """
    Features: study_hours, months, sleep_hours, revision_sessions, mock_tests
    Targets:
        - success_score (regression, 0-100)
        - placement_probability (regression, 0-1)
        - category (Low/Medium/High)
    """
    study_hours        = np.random.uniform(0.5, 8, N)
    months             = np.random.randint(1, 13, N)
    sleep_hours        = np.random.uniform(4, 9, N)
    revision_sessions  = np.random.randint(0, 20, N)
    mock_tests         = np.random.randint(0, 15, N)

    # Score formula — more study + sleep + revision = higher score
    success_score = (
        study_hours * 6
        + months * 1.5
        + sleep_hours * 2
        + revision_sessions * 0.8
        + mock_tests * 1.2
        + np.random.normal(0, 3, N)
    )
    success_score = np.clip(success_score, 0, 100)

    placement_probability = success_score / 100 + np.random.normal(0, 0.05, N)
    placement_probability = np.clip(placement_probability, 0, 1)

    # Categorical label
    category = pd.cut(
        success_score,
        bins=[0, 40, 70, 100],
        labels=["Low", "Medium", "High"]
    )

    df = pd.DataFrame({
        "study_hours": study_hours,
        "months": months,
        "sleep_hours": sleep_hours,
        "revision_sessions": revision_sessions,
        "mock_tests": mock_tests,
        "success_score": success_score,
        "placement_probability": placement_probability,
        "category": category,
    })
    return df


# ─────────────────────────────────────────
# FINANCE DATASET
# ─────────────────────────────────────────
def get_finance_data():
    """
    Features: monthly_savings, months, income, expenses_ratio, investment_type_encoded
    Targets:
        - savings_growth_score (regression, 0-100)
        - future_value (regression, actual INR value)
        - category (Low/Medium/High)
    """
    monthly_savings         = np.random.uniform(500, 50000, N)
    months                  = np.random.randint(1, 61, N)       # up to 5 years
    income                  = np.random.uniform(10000, 200000, N)
    expenses_ratio          = np.random.uniform(0.2, 0.9, N)    # fraction of income spent
    investment_type_encoded = np.random.randint(0, 3, N)         # 0=savings, 1=FD, 2=mutual fund

    # Compound-like future value
    rate = [0.04, 0.06, 0.10][0] * np.ones(N)
    for i in range(N):
        rate[i] = [0.04, 0.06, 0.10][investment_type_encoded[i]]

    future_value = monthly_savings * months * (1 + rate * months / 12)
    future_value += np.random.normal(0, 500, N)
    future_value = np.clip(future_value, 0, None)

    # Normalize to 0-100 score
    savings_growth_score = np.log1p(future_value) / np.log1p(future_value.max()) * 100
    savings_growth_score += np.random.normal(0, 2, N)
    savings_growth_score = np.clip(savings_growth_score, 0, 100)

    category = pd.cut(
        savings_growth_score,
        bins=[0, 40, 70, 100],
        labels=["Low", "Medium", "High"]
    )

    df = pd.DataFrame({
        "monthly_savings": monthly_savings,
        "months": months,
        "income": income,
        "expenses_ratio": expenses_ratio,
        "investment_type_encoded": investment_type_encoded,
        "savings_growth_score": savings_growth_score,
        "future_value": future_value,
        "category": category,
    })
    return df


# ─────────────────────────────────────────
# HEALTH DATASET
# ─────────────────────────────────────────
def get_health_data():
    """
    Features: workout_hours, months, diet_score, sleep_hours, water_intake_liters
    Targets:
        - fitness_score (regression, 0-100)
        - wellness_improvement (regression, 0-100)
        - category (Low/Medium/High)
    """
    workout_hours       = np.random.uniform(0.25, 3, N)
    months              = np.random.randint(1, 13, N)
    diet_score          = np.random.uniform(1, 10, N)    # 1=poor, 10=excellent
    sleep_hours         = np.random.uniform(4, 9, N)
    water_intake_liters = np.random.uniform(0.5, 4, N)

    fitness_score = (
        workout_hours * 12
        + months * 1.2
        + diet_score * 3
        + sleep_hours * 2
        + water_intake_liters * 2
        + np.random.normal(0, 3, N)
    )
    fitness_score = np.clip(fitness_score, 0, 100)

    wellness_improvement = fitness_score * 0.8 + np.random.normal(0, 4, N)
    wellness_improvement = np.clip(wellness_improvement, 0, 100)

    category = pd.cut(
        fitness_score,
        bins=[0, 40, 70, 100],
        labels=["Low", "Medium", "High"]
    )

    df = pd.DataFrame({
        "workout_hours": workout_hours,
        "months": months,
        "diet_score": diet_score,
        "sleep_hours": sleep_hours,
        "water_intake_liters": water_intake_liters,
        "fitness_score": fitness_score,
        "wellness_improvement": wellness_improvement,
        "category": category,
    })
    return df


# ─────────────────────────────────────────
# PRODUCTIVITY DATASET
# ─────────────────────────────────────────
def get_productivity_data():
    """
    Features: focus_hours, months, distraction_level, tasks_per_day, break_frequency
    Targets:
        - productivity_score (regression, 0-100)
        - efficiency_gain (regression, 0-100)
        - category (Low/Medium/High)
    """
    focus_hours       = np.random.uniform(0.5, 10, N)
    months            = np.random.randint(1, 13, N)
    distraction_level = np.random.uniform(0, 10, N)  # 0=none, 10=very distracted
    tasks_per_day     = np.random.randint(1, 20, N)
    break_frequency   = np.random.uniform(0, 5, N)   # breaks per hour

    # Higher focus, lower distraction → higher score
    productivity_score = (
        focus_hours * 7
        + months * 1.0
        - distraction_level * 2
        + tasks_per_day * 0.8
        + break_frequency * 1.5
        + np.random.normal(0, 3, N)
    )
    productivity_score = np.clip(productivity_score, 0, 100)

    efficiency_gain = productivity_score * 0.75 + np.random.normal(0, 4, N)
    efficiency_gain = np.clip(efficiency_gain, 0, 100)

    category = pd.cut(
        productivity_score,
        bins=[0, 40, 70, 100],
        labels=["Low", "Medium", "High"]
    )

    df = pd.DataFrame({
        "focus_hours": focus_hours,
        "months": months,
        "distraction_level": distraction_level,
        "tasks_per_day": tasks_per_day,
        "break_frequency": break_frequency,
        "productivity_score": productivity_score,
        "efficiency_gain": efficiency_gain,
        "category": category,
    })
    return df


# ─────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────
if __name__ == "__main__":
    for name, fn in [
        ("Education", get_education_data),
        ("Finance", get_finance_data),
        ("Health", get_health_data),
        ("Productivity", get_productivity_data),
    ]:
        df = fn()
        print(f"\n--- {name} Dataset ---")
        print(df.head(3))
        print(f"Shape: {df.shape}")
        print(f"Category distribution:\n{df['category'].value_counts()}")
