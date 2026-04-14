# SimuLife AI 🔮

**A Hybrid AI-Based Life Decision Simulation System**

SimuLife AI takes natural language input, parses it using Gemini AI, detects the life domain, runs machine learning models, applies rule-based reasoning, generates multiple future scenarios, and visualizes the results.

---

## 🧠 Architecture

```
User Input (Natural Language)
        ↓
AI/NLP Parser (Gemini API)  →  Fallback Keyword Parser
        ↓
Domain Detector (Education / Finance / Health / Productivity)
        ↓
Feature Preprocessing
        ↓
ML Models: Linear Regression + Decision Tree Classifier
        ↓
Rule-Based Adjustment Layer
        ↓
Scenario Simulation (Low / Medium / High Effort)
        ↓
Data Visualization (Plotly Charts)
        ↓
Streamlit Frontend Display
```

---

## 📁 Project Structure

```
simulife-ai/
│
├── app.py              # FastAPI backend
├── ai_parser.py        # Gemini NLP parser + fallback
├── domain_detector.py  # Domain classification logic
├── model.py            # ML models (Regression + Decision Tree)
├── rules.py            # Rule-based adjustment layer
├── simulator.py        # Scenario simulation engine
├── visualization.py    # Plotly chart generators
├── dataset.py          # Synthetic dataset generator
├── ui.py               # Streamlit frontend
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── README.md           # This file
```

---

## 🚀 Setup & Run Instructions

### 1. Clone / Download the project

```bash
cd simulife-ai
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
# Edit .env and add your Gemini API key
```

> **Note:** If you don't have a Gemini API key, the system will automatically use the fallback keyword parser. All features still work.

### 5. Run the FastAPI backend

```bash
uvicorn app:app --reload --port 8000
```

Backend will be available at: `http://localhost:8000`  
API docs at: `http://localhost:8000/docs`

### 6. Run the Streamlit frontend (in a new terminal)

```bash
streamlit run ui.py
```

Frontend will open at: `http://localhost:8501`

---

## 💡 Example Inputs

| Domain | Example Input |
|--------|--------------|
| Education | "If I study 3 hours daily for 6 months, what will happen?" |
| Finance | "If I save 5000 rupees every month for 2 years, what will my financial progress look like?" |
| Health | "If I workout 1 hour daily for 3 months, how will my health improve?" |
| Productivity | "If I focus 5 hours a day and reduce distractions, how will my productivity change?" |

---

## 🔬 Supported Domains

- **Education** – Study hours, exam performance, placement probability
- **Finance** – Monthly savings, investment growth, financial health
- **Health** – Workout routine, fitness improvement, wellness score
- **Productivity** – Focus hours, efficiency gain, output quality

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Backend | FastAPI |
| NLP Parsing | Google Gemini API |
| ML Models | scikit-learn |
| Data | pandas, numpy |
| Visualization | Plotly |

---

## 📊 ML Models Used

- **Linear Regression** – Predicts numeric score (e.g., success_score, fitness_score)
- **Decision Tree Classifier** – Classifies outcome as Low / Medium / High
- **Rule-Based Logic** – Adjusts predictions based on domain-specific heuristics

---

## ⚠️ Limitations (Prototype)

- Synthetic data is used for training (not real-world data)
- Gemini parser may occasionally misparse complex inputs
- Predictions are indicative, not clinically or financially accurate

---

## 👨‍🎓 Project Info

SimuLife AI — College Project Prototype  
Domain: Artificial Intelligence + Machine Learning  
Stack: Python, FastAPI, Streamlit, scikit-learn, Gemini API
