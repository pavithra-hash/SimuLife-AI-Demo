"""
ui.py — Streamlit Frontend for SimuLife AI
Runs the full SimuLife pipeline directly inside Streamlit
(no separate FastAPI backend required).
"""

import streamlit as st

from ai_parser import parse_input
from domain_detector import detect_domain, is_supported, unsupported_message
from model import predict, train_all_models
from rules import apply_rules
from simulator import simulate
from visualization import (
    domain_score_bar_chart,
    scenario_line_chart,
    score_gauge,
    scenario_bar_chart,
)

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="SimuLife AI",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────
# LOAD MODELS ONCE
# ─────────────────────────────────────────
@st.cache_resource
def load_models_once():
    train_all_models()
    return True

load_models_once()

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f0f1a; }

    .sim-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        border: 1px solid #2a2a3e;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #a5b4fc;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
        text-transform: uppercase;
    }

    .metric-big {
        font-size: 2.6rem;
        font-weight: 700;
        color: #e2e8f0;
        line-height: 1.1;
    }

    .metric-sub {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 2px;
    }

    .badge-low {
        background:#ef4444;
        color:white;
        padding:4px 14px;
        border-radius:20px;
        font-weight:600;
        font-size:0.95rem;
        display:inline-block;
    }

    .badge-medium {
        background:#f59e0b;
        color:white;
        padding:4px 14px;
        border-radius:20px;
        font-weight:600;
        font-size:0.95rem;
        display:inline-block;
    }

    .badge-good {
        background:#22c55e;
        color:white;
        padding:4px 14px;
        border-radius:20px;
        font-weight:600;
        font-size:0.95rem;
        display:inline-block;
    }

    .badge-excellent {
        background:#10b981;
        color:white;
        padding:4px 14px;
        border-radius:20px;
        font-weight:600;
        font-size:0.95rem;
        display:inline-block;
    }

    .badge-high {
        background:#10b981;
        color:white;
        padding:4px 14px;
        border-radius:20px;
        font-weight:600;
        font-size:0.95rem;
        display:inline-block;
    }

    .domain-pill {
        background: #312e81;
        color: #a5b4fc;
        padding: 4px 16px;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        display: inline-block;
        text-transform: capitalize;
    }

    .explanation-box {
        background: #1a1a2e;
        border-left: 4px solid #6366f1;
        border-radius: 6px;
        padding: 12px 16px;
        color: #cbd5e1;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .custom-divider {
        border: none;
        border-top: 1px solid #2a2a3e;
        margin: 20px 0;
    }

    .stTextArea textarea {
        background: #1e1e2e !important;
        border: 1px solid #3f3f5e !important;
        color: #e2e8f0 !important;
        font-size: 1rem !important;
        border-radius: 10px !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        transition: opacity 0.2s;
    }

    .stButton > button:hover {
        opacity: 0.88;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def get_badge(category: str) -> str:
    category_lower = category.lower()
    cls_map = {
        "low": "badge-low",
        "medium": "badge-medium",
        "good": "badge-good",
        "excellent": "badge-excellent",
        "high": "badge-high",
    }
    icon_map = {
        "low": "🔴",
        "medium": "🟡",
        "good": "🟢",
        "excellent": "🏆",
        "high": "🟢",
    }
    cls = cls_map.get(category_lower, "badge-medium")
    icon = icon_map.get(category_lower, "⚪")
    return f'<span class="{cls}">{icon} {category}</span>'


def score_to_category(score: float) -> str:
    if score < 30:
        return "Low"
    if score < 60:
        return "Medium"
    if score < 80:
        return "Good"
    return "Excellent"


def get_result_summary(domain: str, category: str, adjusted_score: float) -> str:
    summaries = {
        ("education", "low"): "Minimal academic improvement expected. Consider increasing study time.",
        ("education", "medium"): "Moderate academic improvement expected with consistent study effort.",
        ("education", "good"): "Good academic improvement expected with your current effort.",
        ("education", "excellent"): "Excellent academic growth likely — your learning strategy is very strong.",

        ("finance", "low"): "Limited financial growth expected. Try saving more or for longer.",
        ("finance", "medium"): "Steady financial progress expected with consistent saving habits.",
        ("finance", "good"): "Good financial growth expected with your current saving plan.",
        ("finance", "excellent"): "Excellent financial growth likely — your savings strategy is highly effective.",

        ("health", "low"): "Minor health improvement expected. Consider increasing workout intensity.",
        ("health", "medium"): "Noticeable health and fitness improvement expected over time.",
        ("health", "good"): "Good fitness progress expected with your current routine.",
        ("health", "excellent"): "Significant fitness transformation likely — great workout commitment!",

        ("productivity", "low"): "Small productivity gains expected. Try reducing distractions further.",
        ("productivity", "medium"): "Moderate productivity improvement expected with focused effort.",
        ("productivity", "good"): "Good productivity improvement expected with your routine.",
        ("productivity", "excellent"): "Major efficiency gains likely — your focus routine is excellent!",
    }
    key = (domain.lower(), category.lower())
    return summaries.get(key, f"Improvement expected with continued effort over time. Final score: {adjusted_score}/100.")


def get_domain_explanation(domain: str) -> str:
    explanations = {
        "education": "📚 Detected Education domain — based on keywords like study, learn, exam, or course.",
        "finance": "💰 Detected Finance domain — based on keywords like save, money, rupees, or invest.",
        "health": "💪 Detected Health domain — based on keywords like workout, fitness, exercise, or gym.",
        "productivity": "⚡ Detected Productivity domain — based on keywords like focus, work, tasks, or distraction.",
    }
    return explanations.get(domain.lower(), f"🎯 Detected domain: {domain.capitalize()}")


def build_result(user_input: str) -> dict:
    user_input = user_input.strip()
    if not user_input:
        return {"error": "Input cannot be empty."}

    try:
        parsed_input = parse_input(user_input)
        domain = detect_domain(parsed_input, raw_text=user_input)

        if not is_supported(domain):
            return {
                "status": "unsupported",
                "user_input": user_input,
                "parsed_input": parsed_input,
                "domain": "unsupported",
                "base_score": 0.0,
                "score_label": "N/A",
                "category": "N/A",
                "adjusted_score": 0.0,
                "explanation": "",
                "recommendation": "",
                "scenarios": [],
                "message": unsupported_message(),
            }

        ml_result = predict(domain, parsed_input)
        base_score = ml_result["score"]
        score_label = ml_result["score_label"]

        rule_result = apply_rules(domain, base_score, parsed_input)
        adjusted_score = rule_result["adjusted_score"]
        explanation = rule_result["explanation"]
        recommendation = rule_result.get("recommendation", "")
        delta = rule_result.get("delta", round(adjusted_score - base_score, 2))

        scenarios = simulate(domain, parsed_input)
        final_category = score_to_category(adjusted_score)

        return {
            "status": "success",
            "user_input": user_input,
            "parsed_input": parsed_input,
            "domain": domain,
            "base_score": base_score,
            "score_label": score_label,
            "category": final_category,
            "adjusted_score": adjusted_score,
            "explanation": explanation,
            "recommendation": recommendation,
            "delta": delta,
            "scenarios": scenarios,
            "message": f"Simulation complete for domain: {domain}",
        }

    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}


# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.markdown("""
<div style="text-align:center; padding: 32px 0 8px 0;">
    <div style="font-size:3rem;">🔮</div>
    <h1 style="color:#e2e8f0; font-size:2.4rem; font-weight:800; margin:8px 0 4px 0;">SimuLife AI</h1>
    <p style="color:#64748b; font-size:1.05rem; margin:0;">
        Hybrid AI Life Decision Simulation System
    </p>
    <div style="margin-top:12px; display:flex; gap:8px; justify-content:center; flex-wrap:wrap;">
        <span style="background:#1e1e2e; color:#a5b4fc; padding:4px 12px; border-radius:20px; font-size:0.8rem;">🎓 Education</span>
        <span style="background:#1e1e2e; color:#34d399; padding:4px 12px; border-radius:20px; font-size:0.8rem;">💰 Finance</span>
        <span style="background:#1e1e2e; color:#fbbf24; padding:4px 12px; border-radius:20px; font-size:0.8rem;">💪 Health</span>
        <span style="background:#1e1e2e; color:#60a5fa; padding:4px 12px; border-radius:20px; font-size:0.8rem;">⚡ Productivity</span>
    </div>
</div>
<hr class="custom-divider"/>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────

st.markdown('<div class="section-title">✏️ Your Scenario</div>', unsafe_allow_html=True)

example_inputs = {
    "🎓 Education": "If I study 3 hours daily for 6 months, what will happen to my academic performance?",
    "💰 Finance": "If I save 5000 rupees every month for 2 years, what will my financial progress look like?",
    "💪 Health": "If I workout 1 hour daily for 3 months, how will my health and fitness improve?",
    "⚡ Productivity": "If I focus 5 hours a day and reduce distractions for 2 months, how will my productivity change?",
}

col_ex1, col_ex2 = st.columns([3, 1])

with col_ex1:
    user_input = st.text_area(
        "Describe a life decision or habit:",
        placeholder="e.g. If I study 3 hours daily for 6 months...",
        height=90,
        label_visibility="collapsed",
        value=st.session_state.get("loaded_input", "")
    )

with col_ex2:
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    example_choice = st.selectbox("Try an example:", list(example_inputs.keys()), label_visibility="collapsed")
    if st.button("Load Example"):
        st.session_state["loaded_input"] = example_inputs[example_choice]
        st.rerun()

st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
run_sim = st.button("🚀 Run Simulation")

# ─────────────────────────────────────────
# SIMULATION RESULTS
# ─────────────────────────────────────────

if run_sim and user_input.strip():
    with st.spinner("🤖 Analyzing your scenario using AI... This may take a few seconds."):
        result = build_result(user_input)

    if "error" in result:
        st.markdown(f"""
        <div class="sim-card" style="border-color:#ef4444;">
            <div class="section-title" style="color:#ef4444;">⚠️ Error</div>
            <p style="color:#fca5a5;">{result['error']}</p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    if result.get("status") == "unsupported":
        st.markdown(f"""
        <div class="sim-card" style="border-color:#f59e0b;">
            <div class="section-title" style="color:#f59e0b;">🚫 Unsupported Domain</div>
            <p style="color:#fde68a;">{result.get('message')}</p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    st.markdown("<hr class='custom-divider'/>", unsafe_allow_html=True)

    summary_text = get_result_summary(result["domain"], result["category"], result["adjusted_score"])
    summary_color_map = {
        "low": "#ef4444",
        "medium": "#f59e0b",
        "good": "#22c55e",
        "excellent": "#10b981",
        "high": "#10b981",
    }
    summary_color = summary_color_map.get(result["category"].lower(), "#6366f1")

    st.markdown(f"""
    <div class="sim-card" style="border-left: 5px solid {summary_color}; padding: 20px 28px;">
        <div style="font-size:0.8rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:6px;">Your Decision Outcome</div>
        <div style="font-size:1.45rem; font-weight:700; color:#e2e8f0; line-height:1.4;">{summary_text}</div>
    </div>
    """, unsafe_allow_html=True)

    domain_explain = get_domain_explanation(result["domain"])
    st.markdown(f"""
    <div style="background:#1a1a2e; border-radius:8px; padding:10px 18px; margin-bottom:16px; color:#94a3b8; font-size:0.88rem;">
        {domain_explain}
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">📊 Your Simulation Results</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="sim-card">
            <div class="metric-sub">Life Area</div>
            <div style="margin-top:8px;">
                <span class="domain-pill">🎯 {result['domain'].capitalize()}</span>
            </div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="sim-card">
            <div class="metric-sub">AI Estimate (Raw AI Output)</div>
            <div class="metric-big">{result['base_score']}</div>
            <div class="metric-sub">{result['score_label']}</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="sim-card">
            <div class="metric-sub">Final Result (After AI + Rule-Based Adjustment)</div>
            <div class="metric-big">{result['adjusted_score']}</div>
            <div class="metric-sub">out of 100</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        badge = get_badge(result["category"])
        delta = result["delta"]
        delta_html = (
            f'<span style="color:#10b981; font-size:0.85rem;">▲ +{delta:.1f} improvement</span>'
            if delta >= 0
            else f'<span style="color:#ef4444; font-size:0.85rem;">▼ {delta:.1f} reduction</span>'
        )
        st.markdown(f"""
        <div class="sim-card">
            <div class="metric-sub">Overall Outcome</div>
            <div style="margin-top:10px;">{badge}</div>
            <div style="margin-top:6px;">{delta_html}</div>
        </div>""", unsafe_allow_html=True)

    rec = result.get("recommendation", "").strip()
    if not rec:
        score = result["adjusted_score"]
        domain = result["domain"].lower()

        if domain == "education":
            rec = (
                "👉 Increase your daily study time and continue for a longer duration."
                if score < 30 else
                "👉 Add revision sessions and mock tests to improve performance."
                if score < 60 else
                "👉 Maintain this study strategy for strong academic improvement."
            )
        elif domain == "finance":
            rec = (
                "👉 Increase monthly savings and stay invested for a longer time."
                if score < 30 else
                "👉 Stay consistent and consider improving your savings plan."
                if score < 60 else
                "👉 Maintain your current financial habit for strong long-term growth."
            )
        elif domain == "health":
            rec = (
                "👉 Increase workout consistency and improve your diet habits."
                if score < 30 else
                "👉 Continue your routine and gradually improve intensity."
                if score < 60 else
                "👉 Great progress — maintain your current fitness plan."
            )
        elif domain == "productivity":
            rec = (
                "👉 Reduce distractions and increase your focused work time."
                if score < 30 else
                "👉 Improve consistency and maintain better focus habits."
                if score < 60 else
                "👉 Excellent focus pattern — continue this routine."
            )
        else:
            rec = "👉 Increase effort and duration for better results."

    st.markdown(f"""
    <div class="sim-card">
        <div class="section-title">🚀 Recommended Action</div>
        <div class="explanation-box">{rec}</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔍 What did the AI understand from your input? (click to expand)", expanded=False):
        parsed_clean = {
            k: v for k, v in result["parsed_input"].items()
            if v is not None and not k.startswith("_")
        }
        src = result["parsed_input"].get("_source", "unknown")
        st.markdown(
            f'<span style="color:#94a3b8; font-size:0.8rem;">Parser used: <b>{src}</b> — This shows what values the AI extracted from your sentence.</span>',
            unsafe_allow_html=True
        )
        st.json(parsed_clean)

    st.markdown("<hr class='custom-divider'/>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">🔬 Effort Comparison — What if you try harder or easier?</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div style="color:#64748b; font-size:0.88rem; margin-bottom:14px;">See how your results change depending on how much effort you put in.</div>',
        unsafe_allow_html=True
    )

    scenarios = result["scenarios"]
    sc1, sc2, sc3 = st.columns(3)
    cols_map = {"low": sc1, "medium": sc2, "high": sc3}
    icons = {"low": "🐢", "medium": "⚡", "high": "🚀"}
    level_colors = {"low": "#ef4444", "medium": "#f59e0b", "high": "#10b981"}

    for s in scenarios:
        level = s["level"]
        col = cols_map[level]
        color = level_colors[level]
        badge_html = get_badge(s["category"])

        with col:
            st.markdown(f"""
            <div class="sim-card" style="border-top: 3px solid {color};">
                <div style="font-size:1.5rem; text-align:center;">{icons[level]}</div>
                <div style="text-align:center; font-weight:700; color:#e2e8f0; margin:6px 0;">{s['label']}</div>
                <hr class="custom-divider" style="margin:10px 0;"/>
                <div class="metric-sub">Score</div>
                <div style="font-size:1.9rem; font-weight:700; color:{color};">{s['adjusted_score']}</div>
                <div style="margin-top:8px;">{badge_html}</div>
                <div style="margin-top:10px; font-size:0.8rem; color:#64748b;">{s['explanation'][:120]}{"..." if len(s['explanation']) > 120 else ""}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr class='custom-divider'/>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">📈 Visual Summary</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="color:#64748b; font-size:0.88rem; margin-bottom:14px;">These charts show your predicted score, final adjusted result, and how different effort levels compare.</div>',
        unsafe_allow_html=True
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig_gauge = score_gauge(result["adjusted_score"], result["domain"])
        st.plotly_chart(fig_gauge, use_container_width=True)

    with chart_col2:
        fig_bar = domain_score_bar_chart(
            result["domain"],
            result["base_score"],
            result["adjusted_score"]
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    fig_line = scenario_line_chart(scenarios, result["domain"])
    st.plotly_chart(fig_line, use_container_width=True)

    fig_group = scenario_bar_chart(scenarios, result["domain"])
    st.plotly_chart(fig_group, use_container_width=True)

elif run_sim and not user_input.strip():
    st.warning("Please enter a scenario to simulate.")

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown("<hr class='custom-divider'/>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#334155; font-size:0.82rem; padding:8px 0 16px 0;">
    SimuLife AI — Hybrid NLP + ML + Rule-Based Simulation Prototype &nbsp;|&nbsp;
    Built with Streamlit · scikit-learn · Gemini · Plotly
</div>
""", unsafe_allow_html=True)