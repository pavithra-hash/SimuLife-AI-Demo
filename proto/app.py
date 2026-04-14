"""
app.py — FastAPI Backend for SimuLife AI
Receives user input, orchestrates the full pipeline, returns structured JSON.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import traceback

from ai_parser import parse_input
from domain_detector import detect_domain, is_supported, unsupported_message
from model import predict, train_all_models
from rules import apply_rules
from simulator import simulate

# ─────────────────────────────────────────
# STARTUP — Train models once on boot
# ─────────────────────────────────────────
print("[SimuLife AI] Training ML models...")
train_all_models()
print("[SimuLife AI] Backend ready.")

# ─────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────
app = FastAPI(
    title="SimuLife AI",
    description="Hybrid AI Life Decision Simulation System",
    version="1.0.0",
)

# Allow Streamlit frontend to call this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────

class SimulateRequest(BaseModel):
    user_input: str


class SimulateResponse(BaseModel):
    status: str
    user_input: str
    parsed_input: dict
    domain: str
    base_score: float
    score_label: str
    category: str
    adjusted_score: float
    explanation: str
    scenarios: list
    message: str = ""


# ─────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "SimuLife AI backend is running.", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


# ─────────────────────────────────────────
# MAIN SIMULATION ENDPOINT
# ─────────────────────────────────────────

@app.post("/simulate", response_model=SimulateResponse)
def simulate_endpoint(request: SimulateRequest):
    """
    Full pipeline:
    1. Parse NL input with Gemini / fallback
    2. Detect domain
    3. If unsupported → return clear message
    4. Run ML prediction (regression + classification)
    5. Apply rule-based adjustment
    6. Generate 3 scenarios
    7. Return structured JSON
    """
    user_input = request.user_input.strip()

    if not user_input:
        raise HTTPException(status_code=400, detail="Input cannot be empty.")

    try:
        # Step 1: Parse
        parsed = parse_input(user_input)

        # Step 2: Detect domain
        domain = detect_domain(parsed, raw_text=user_input)

        # Step 3: Unsupported domain
        if not is_supported(domain):
            return SimulateResponse(
                status="unsupported",
                user_input=user_input,
                parsed_input=parsed,
                domain="unsupported",
                base_score=0.0,
                score_label="N/A",
                category="N/A",
                adjusted_score=0.0,
                explanation="",
                scenarios=[],
                message=unsupported_message(),
            )

        # Step 4: ML Prediction
        ml_result  = predict(domain, parsed)
        base_score = ml_result["score"]
        score_label = ml_result["score_label"]
        category   = ml_result["category"]

        # Step 5: Rule-based adjustment
        rule_result    = apply_rules(domain, base_score, parsed)
        adjusted_score = rule_result["adjusted_score"]
        explanation    = rule_result["explanation"]

        # Step 6: Scenario simulation
        scenarios = simulate(domain, parsed)

        # Return structured response
        return SimulateResponse(
            status="success",
            user_input=user_input,
            parsed_input=parsed,
            domain=domain,
            base_score=base_score,
            score_label=score_label,
            category=category,
            adjusted_score=adjusted_score,
            explanation=explanation,
            scenarios=scenarios,
            message=f"Simulation complete for domain: {domain}",
        )

    except Exception as e:
        # Log full traceback for debugging
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
