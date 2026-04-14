"""
visualization.py — Plotly Chart Generators for SimuLife AI
Creates charts compatible with Streamlit (plotly_chart).
1. Bar chart: domain-wise scores
2. Line chart: scenario comparison
3. Gauge: overall score indicator
"""

import plotly.graph_objects as go
import plotly.express as px


# ─────────────────────────────────────────
# COLOR PALETTE
# ─────────────────────────────────────────

COLORS = {
    "low":       "#ef4444",   # red
    "medium":    "#f59e0b",   # amber
    "high":      "#10b981",   # green
    "primary":   "#6366f1",   # indigo
    "secondary": "#8b5cf6",   # violet
    "bg":        "#1e1e2e",   # dark bg
    "surface":   "#2a2a3e",   # card bg
    "text":      "#e2e8f0",   # light text
}

DOMAIN_COLORS = {
    "education":    "#6366f1",
    "finance":      "#10b981",
    "health":       "#f59e0b",
    "productivity": "#3b82f6",
}


# ─────────────────────────────────────────
# 1. DOMAIN BAR CHART
# ─────────────────────────────────────────

def domain_score_bar_chart(domain: str, base_score: float, adjusted_score: float):
    """
    Bar chart comparing base ML score vs rule-adjusted score for the detected domain.
    """
    labels = ["ML Prediction", "Adjusted Score"]
    values = [base_score, adjusted_score]
    bar_colors = [DOMAIN_COLORS.get(domain, COLORS["primary"]), COLORS["high"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=bar_colors,
                text=[f"{v:.1f}" for v in values],
                textposition="outside",
                width=0.4,
            )
        ]
    )

    fig.update_layout(
        title=dict(
            text=f"📊 Score Comparison — {domain.capitalize()}",
            font=dict(size=18, color=COLORS["text"]),
        ),
        yaxis=dict(range=[0, 110], title="Score (0–100)", color=COLORS["text"]),
        xaxis=dict(color=COLORS["text"]),
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"]),
        margin=dict(l=40, r=40, t=60, b=40),
        height=350,
    )
    return fig


# ─────────────────────────────────────────
# 2. SCENARIO COMPARISON LINE CHART
# ─────────────────────────────────────────

def scenario_line_chart(scenarios: list, domain: str):
    """
    Line chart showing adjusted score across Low / Medium / High effort scenarios.
    scenarios: list of dicts from simulator.simulate()
    """
    labels = [s["label"] for s in scenarios]
    scores = [s["adjusted_score"] for s in scenarios]
    cats   = [s["category"] for s in scenarios]

    # Color each point by category
    marker_colors = [COLORS.get(c.lower(), COLORS["primary"]) for c in cats]

    fig = go.Figure()

    # Line trace
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=scores,
            mode="lines+markers+text",
            line=dict(color=COLORS["secondary"], width=3),
            marker=dict(size=14, color=marker_colors, line=dict(width=2, color="white")),
            text=[f"{s:.1f}" for s in scores],
            textposition="top center",
            name="Score",
        )
    )

    # Fill under the curve
    fig.add_trace(
        go.Scatter(
            x=labels + labels[::-1],
            y=scores + [0] * len(scores),
            fill="toself",
            fillcolor="rgba(99,102,241,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"📈 Scenario Comparison — {domain.capitalize()}",
            font=dict(size=18, color=COLORS["text"]),
        ),
        yaxis=dict(range=[0, 110], title="Adjusted Score (0–100)", color=COLORS["text"]),
        xaxis=dict(color=COLORS["text"]),
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"]),
        margin=dict(l=40, r=40, t=60, b=40),
        height=380,
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────
# 3. GAUGE — OVERALL SCORE
# ─────────────────────────────────────────

def score_gauge(score: float, domain: str):
    """
    Gauge chart showing the adjusted score as a dial (0-100).
    Color changes from red → amber → green.
    """
    if score < 40:
        bar_color = COLORS["low"]
    elif score < 70:
        bar_color = COLORS["medium"]
    else:
        bar_color = COLORS["high"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={"reference": 50, "increasing": {"color": COLORS["high"]}, "decreasing": {"color": COLORS["low"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": COLORS["text"]},
                "bar":  {"color": bar_color},
                "steps": [
                    {"range": [0, 40],  "color": "rgba(239,68,68,0.15)"},
                    {"range": [40, 70], "color": "rgba(245,158,11,0.15)"},
                    {"range": [70, 100],"color": "rgba(16,185,129,0.15)"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 2},
                    "thickness": 0.75,
                    "value": score,
                },
            },
            title={"text": f"Overall Score — {domain.capitalize()}", "font": {"color": COLORS["text"], "size": 16}},
            number={"font": {"color": COLORS["text"], "size": 40}},
        )
    )

    fig.update_layout(
        paper_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"]),
        margin=dict(l=30, r=30, t=60, b=30),
        height=300,
    )
    return fig


# ─────────────────────────────────────────
# 4. SCENARIO GROUPED BAR CHART (bonus)
# ─────────────────────────────────────────

def scenario_bar_chart(scenarios: list, domain: str):
    """
    Grouped bar chart: base_score vs adjusted_score per scenario level.
    """
    labels   = [s["label"] for s in scenarios]
    base     = [s["base_score"] for s in scenarios]
    adjusted = [s["adjusted_score"] for s in scenarios]

    fig = go.Figure(data=[
        go.Bar(name="ML Score",       x=labels, y=base,     marker_color=COLORS["primary"],   width=0.3),
        go.Bar(name="Adjusted Score", x=labels, y=adjusted, marker_color=COLORS["secondary"],  width=0.3),
    ])

    fig.update_layout(
        barmode="group",
        title=dict(
            text=f"🔍 ML vs Adjusted Score by Scenario — {domain.capitalize()}",
            font=dict(size=16, color=COLORS["text"]),
        ),
        yaxis=dict(range=[0, 110], title="Score", color=COLORS["text"]),
        xaxis=dict(color=COLORS["text"]),
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"]),
        legend=dict(font=dict(color=COLORS["text"])),
        margin=dict(l=40, r=40, t=60, b=40),
        height=360,
    )
    return fig
