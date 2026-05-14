import datetime as dt
import math
import time
from collections import Counter, deque
from pathlib import Path
from html import escape

import firebase_admin
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from firebase_admin import credentials, db

# -----------------------------------------------------------------------------
# Streamlit page configuration - keep this as the first Streamlit command.
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Classroom Stress Monitor",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Project paths
# This app.py is expected to be inside:
# C:/Users/didul/Final Year Project/dashboard/app.py
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

MODEL_CANDIDATES = [
    PROJECT_ROOT / "ml" / "models" / "best_stress_model.joblib",
    PROJECT_ROOT / "ML" / "models" / "best_stress_model.joblib",
    APP_DIR / "best_stress_model.joblib",
    Path("C:/Users/didul/Final Year Project/ml/models/best_stress_model.joblib"),
    Path("C:/Users/didul/Final Year Project/ML/models/best_stress_model.joblib"),
]

FIREBASE_KEY_CANDIDATES = [
    PROJECT_ROOT / "ml" / "firebase_key.json",
    PROJECT_ROOT / "ML" / "firebase_key.json",
    APP_DIR / "firebase_key.json",
    Path("C:/Users/didul/Final Year Project/ml/firebase_key.json"),
    Path("C:/Users/didul/Final Year Project/ML/firebase_key.json"),
]

MODEL_COMPARISON_CANDIDATES = [
    PROJECT_ROOT / "ml" / "results" / "final_model_comparison.csv",
    PROJECT_ROOT / "ML" / "results" / "final_model_comparison.csv",
    PROJECT_ROOT / "ml" / "results" / "model_comparison.csv",
    PROJECT_ROOT / "ML" / "results" / "model_comparison.csv",
]

DATABASE_URL = "https://classroom-stress-project-default-rtdb.firebaseio.com"
MODEL_NAME = "Random Forest"
WINDOW_SECONDS = 60
HISTORY_MAXLEN = 600
MIN_POINTS_FOR_INFERENCE = 3
DEFAULT_LOW_THRESHOLD = 0.35
DEFAULT_HIGH_THRESHOLD = 0.65

# The model you saved in notebook 02 was trained using these features.
# If you retrain later with FUN09 feature names, this app will automatically use
# model.feature_names_in_ when available.
PHASE2_MODEL_FEATURES = [
    "mean", "std", "min", "max", "median",
    "range", "slope", "diff", "q25", "q75",
]

# Aliases let the app work with a future model trained using FUN09-style names.
FEATURE_ALIASES = {
    "mean_hr": "mean",
    "std_hr": "std",
    "min_hr": "min",
    "max_hr": "max",
    "median_hr": "median",
    "range_hr": "range",
    "delta_hr": "delta",
    "diff_hr": "diff",
    "slope_hr": "slope",
    "ma_15s": "ma_15s",
    "ma_60s": "ma_60s",
    "ratio": "ratio_short_long",
    "ratio_short_long": "ratio_short_long",
    "percent_above_baseline": "percent_above_baseline",
    "pct_above_baseline": "percent_above_baseline",
}

# -----------------------------------------------------------------------------
# Custom CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
#MainMenu, footer { visibility: hidden; }
header { visibility: visible; }
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; }

.top-banner {
    background: linear-gradient(135deg, #0f2044 0%, #1a3a6e 60%, #1e4d8c 100%);
    border-radius: 14px;
    padding: 18px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(15,32,68,0.25);
}
.banner-left h1 { color: #ffffff; font-size: 1.35rem; font-weight: 700; margin: 0 0 3px 0; }
.banner-left p { color: #93b4d9; font-size: 0.8rem; margin: 0; font-family: 'DM Mono', monospace; }
.live-pill {
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.20);
    border-radius: 20px;
    padding: 6px 14px;
    color: #7dffc0;
    font-size: 0.75rem;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 6px;
}
.live-dot { width: 7px; height: 7px; background: #7dffc0; border-radius: 50%; animation: pulse 1.4s infinite; display: inline-block; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }

.section-header {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #8a96ad;
    margin: 6px 0 14px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid #e8ecf4;
}
.summary-card {
    background: #ffffff;
    border: 1px solid #e8ecf4;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    min-height: 110px;
}
.summary-card .label {
    font-size: 0.72rem;
    color: #8a96ad;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 6px;
}
.summary-card .value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0f2044;
    line-height: 1.1;
}
.summary-card .sub { font-size: 0.73rem; color: #aab2c4; margin-top: 4px; }

.rec-box {
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 20px;
    display: flex;
    align-items: flex-start;
    gap: 14px;
    border-left: 4px solid;
}
.rec-box.low { background: #edfaf4; border-color: #1dbd7a; }
.rec-box.moderate { background: #fff8ed; border-color: #f5a623; }
.rec-box.high { background: #fff0f0; border-color: #e84646; }
.rec-box.unknown { background: #f6f8fc; border-color: #aab2c4; }
.rec-icon { font-size: 1.5rem; line-height: 1; }
.rec-title { font-weight: 700; font-size: 0.95rem; margin-bottom: 3px; }
.rec-body { font-size: 0.82rem; color: #555; line-height: 1.5; }
.rec-box.low .rec-title { color: #0d6e45; }
.rec-box.moderate .rec-title { color: #8a5900; }
.rec-box.high .rec-title { color: #8b1a1a; }
.rec-box.unknown .rec-title { color: #586174; }

.student-card {
    background: #ffffff;
    border: 1px solid #e8ecf4;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    position: relative;
    overflow: hidden;
}
.student-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    border-radius: 14px 14px 0 0;
}
.student-card.low::before { background: #1dbd7a; }
.student-card.moderate::before { background: #f5a623; }
.student-card.high::before { background: #e84646; }
.student-card.unknown::before { background: #cccccc; }
.card-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 14px; }
.card-name { font-size: 1rem; font-weight: 700; color: #0f2044; }
.card-device { font-size: 0.72rem; color: #aab2c4; font-family: 'DM Mono', monospace; margin-top: 2px; }
.stress-badge { display: inline-block; font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 20px; text-transform: uppercase; letter-spacing: 0.5px; }
.badge-low { background: #edfaf4; color: #0d6e45; }
.badge-moderate { background: #fff8ed; color: #8a5900; }
.badge-high { background: #fff0f0; color: #8b1a1a; }
.badge-unknown { background: #f0f0f0; color: #777; }
.bpm-row { display: flex; align-items: baseline; gap: 5px; margin-bottom: 12px; }
.bpm-value { font-size: 2.35rem; font-weight: 700; color: #0f2044; font-family: 'DM Mono', monospace; line-height: 1; }
.bpm-unit { font-size: 0.8rem; color: #aab2c4; font-weight: 500; }
.stat-row { display: flex; gap: 10px; margin-bottom: 10px; }
.stat-box { flex: 1; background: #f6f8fc; border-radius: 8px; padding: 8px 10px; text-align: center; }
.stat-box .s-label { font-size: 0.65rem; color: #aab2c4; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
.stat-box .s-value { font-size: 0.92rem; font-weight: 700; color: #0f2044; font-family: 'DM Mono', monospace; }
.trend-row { display: flex; align-items: center; gap: 6px; font-size: 0.75rem; color: #8a96ad; }
.disclaimer {
    background: #f6f8fc;
    border: 1px solid #e0e5f0;
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 0.74rem;
    color: #8a96ad;
    text-align: center;
    margin-top: 20px;
}
.alert-box {
    background: #fff0f0;
    border: 1px solid #f5c0c0;
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.8rem;
    color: #8b1a1a;
    margin-bottom: 10px;
    display: flex;
    gap: 8px;
    align-items: flex-start;
}
.small-note { color: #8a96ad; font-size: 0.75rem; }

/* Keep Streamlit sidebar visible for demo mode. */
section[data-testid="stSidebar"] {
    visibility: visible !important;
}
div[data-testid="stSidebarContent"] {
    visibility: visible !important;
}
div[data-testid="collapsedControl"] {
    visibility: visible !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Cached resource loading
# -----------------------------------------------------------------------------
def first_existing_path(candidates):
    for path in candidates:
        try:
            if path.exists():
                return path
        except OSError:
            continue
    return None


@st.cache_resource
def init_firebase():
    if not firebase_admin._apps:
        key_path = first_existing_path(FIREBASE_KEY_CANDIDATES)
        if key_path is None:
            searched = "\n".join(str(p) for p in FIREBASE_KEY_CANDIDATES)
            raise FileNotFoundError(
                "Firebase key file not found. Searched these paths:\n" + searched
            )
        cred = credentials.Certificate(str(key_path))
        firebase_admin.initialize_app(cred, {"databaseURL": DATABASE_URL})
    return db


@st.cache_resource
def load_stress_model():
    model_path = first_existing_path(MODEL_CANDIDATES)
    if model_path is None:
        searched = "\n".join(str(p) for p in MODEL_CANDIDATES)
        raise FileNotFoundError(
            "best_stress_model.joblib not found. Searched these paths:\n" + searched
        )
    model = joblib.load(model_path)
    return model, model_path


@st.cache_data
def load_model_comparison():
    comparison_path = first_existing_path(MODEL_COMPARISON_CANDIDATES)
    if comparison_path is None:
        return None, None
    try:
        return pd.read_csv(comparison_path), comparison_path
    except Exception:
        return None, comparison_path


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def safe_text(value):
    return escape(str(value))


def clean_heart_rate(value):
    if value is None:
        return None
    try:
        if isinstance(value, str):
            cleaned = value.lower().replace("bpm", "").strip()
            hr = float(cleaned)
        else:
            hr = float(value)
    except (TypeError, ValueError):
        return None

    if math.isnan(hr) or hr < 30 or hr > 220:
        return None
    return hr


def parse_timestamp(value):
    if value is None or value == "":
        return dt.datetime.now(dt.timezone.utc)
    try:
        text = str(value).replace("Z", "+00:00")
        parsed = dt.datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed
    except ValueError:
        return dt.datetime.now(dt.timezone.utc)


def get_model_feature_names(model):
    if hasattr(model, "feature_names_in_"):
        return [str(x) for x in model.feature_names_in_]
    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "feature_names_in_"):
                return [str(x) for x in step.feature_names_in_]
    return PHASE2_MODEL_FEATURES


def get_model_classes(model):
    if hasattr(model, "classes_"):
        return list(model.classes_)
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "classes_"):
                return list(step.classes_)
    return None


def update_hr_history(student_id, latest_record):
    hr = clean_heart_rate(latest_record.get("heart_rate"))
    if hr is None:
        return None, None

    timestamp = parse_timestamp(latest_record.get("timestamp"))
    record_key = f"{timestamp.isoformat()}|{hr:.3f}"

    if student_id not in st.session_state.hr_history:
        st.session_state.hr_history[student_id] = deque(maxlen=HISTORY_MAXLEN)

    # Prevent duplicate points when Streamlit refreshes faster than Firebase updates.
    if st.session_state.last_seen_record.get(student_id) != record_key:
        st.session_state.hr_history[student_id].append(
            {"timestamp": timestamp, "heart_rate": hr}
        )
        st.session_state.last_seen_record[student_id] = record_key

    return hr, timestamp


def get_recent_records(student_id, window_seconds=WINDOW_SECONDS):
    records = list(st.session_state.hr_history.get(student_id, []))
    if not records:
        return []
    latest_ts = records[-1]["timestamp"]
    cutoff = latest_ts - dt.timedelta(seconds=window_seconds)
    return [r for r in records if r["timestamp"] >= cutoff]


def get_or_create_baseline(student_id, latest_record, all_records):
    # Prefer an already stored baseline from Firebase only if session_state has none.
    stored_baseline = clean_heart_rate(latest_record.get("baseline_hr"))
    if student_id not in st.session_state.baseline_hr and stored_baseline is not None:
        st.session_state.baseline_hr[student_id] = stored_baseline

    if student_id in st.session_state.baseline_hr:
        return st.session_state.baseline_hr[student_id]

    values = [r["heart_rate"] for r in all_records]
    if len(values) >= MIN_POINTS_FOR_INFERENCE:
        baseline = float(np.median(values[: min(20, len(values))]))
        st.session_state.baseline_hr[student_id] = baseline
        return baseline

    return float(values[-1]) if values else None


def mean_for_last_seconds(records, seconds):
    if not records:
        return 0.0
    latest_ts = records[-1]["timestamp"]
    cutoff = latest_ts - dt.timedelta(seconds=seconds)
    vals = [r["heart_rate"] for r in records if r["timestamp"] >= cutoff]
    if not vals:
        vals = [records[-1]["heart_rate"]]
    return float(np.mean(vals))


def build_feature_dict(records, baseline_hr):
    values = np.array([r["heart_rate"] for r in records], dtype=float)
    if len(values) == 0:
        raise ValueError("Cannot extract features from an empty HR window.")

    mean_val = float(np.mean(values))
    std_val = float(np.std(values))
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    median_val = float(np.median(values))
    range_val = max_val - min_val
    slope_val = float(np.polyfit(np.arange(len(values)), values, 1)[0]) if len(values) >= 2 else 0.0
    delta_val = float(values[-1] - values[0]) if len(values) >= 2 else 0.0
    q25 = float(np.percentile(values, 25))
    q75 = float(np.percentile(values, 75))

    ma_15s = mean_for_last_seconds(records, 15)
    ma_60s = mean_for_last_seconds(records, 60)
    ratio_short_long = float(ma_15s / ma_60s) if ma_60s else 1.0
    percent_above_baseline = (
        float(((values[-1] - baseline_hr) / baseline_hr) * 100)
        if baseline_hr and baseline_hr > 0
        else 0.0
    )

    return {
        # Phase 2 model feature names
        "mean": mean_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "median": median_val,
        "range": range_val,
        "slope": slope_val,
        "diff": delta_val,
        "q25": q25,
        "q75": q75,
        # FUN09/report-style feature names
        "mean_hr": mean_val,
        "std_hr": std_val,
        "min_hr": min_val,
        "max_hr": max_val,
        "slope_hr": slope_val,
        "delta": delta_val,
        "delta_hr": delta_val,
        "ma_15s": ma_15s,
        "ma_60s": ma_60s,
        "ratio_short_long": ratio_short_long,
        "percent_above_baseline": percent_above_baseline,
        "latest_hr": float(values[-1]),
        "window_samples": int(len(values)),
    }


def make_model_input(feature_dict, model_feature_names):
    row = {}
    for name in model_feature_names:
        source_name = FEATURE_ALIASES.get(name, name)
        row[name] = float(feature_dict.get(name, feature_dict.get(source_name, 0.0)))
    return pd.DataFrame([row], columns=model_feature_names)


def predict_stress_probability(model, feature_df):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_df)[0]
        classes = get_model_classes(model)
        if classes is not None and 1 in classes:
            stress_index = classes.index(1)
        elif len(probabilities) >= 2:
            stress_index = 1
        else:
            stress_index = int(np.argmax(probabilities))
        return float(probabilities[stress_index])

    # Fallback for a model without predict_proba.
    prediction = model.predict(feature_df)[0]
    return float(prediction)


def probability_to_level(probability, low_threshold, high_threshold):
    if probability < low_threshold:
        return "Low"
    if probability < high_threshold:
        return "Moderate"
    return "High"


def get_stress_class(level):
    if level == "Low":
        return "low"
    if level == "Moderate":
        return "moderate"
    if level == "High":
        return "high"
    return "unknown"


def get_badge_class(level):
    if level == "Low":
        return "badge-low"
    if level == "Moderate":
        return "badge-moderate"
    if level == "High":
        return "badge-high"
    return "badge-unknown"


def compute_trend(records):
    if len(records) < 2:
        return "Stable"
    change = records[-1]["heart_rate"] - records[-2]["heart_rate"]
    if change >= 2:
        return "Rising"
    if change <= -2:
        return "Falling"
    return "Stable"


def get_trend_icon(trend):
    trend_text = str(trend).lower()
    if "rising" in trend_text:
        return "↗", "#e84646"
    if "falling" in trend_text:
        return "↘", "#1dbd7a"
    return "→", "#aab2c4"


def rule_based_level(feature_dict):
    pct = feature_dict.get("percent_above_baseline", 0.0)
    slope = feature_dict.get("slope", 0.0)
    ratio = feature_dict.get("ratio_short_long", 1.0)
    hr_range = feature_dict.get("range", 0.0)

    score = 0
    if pct >= 25:
        score += 2
    elif pct >= 15:
        score += 1
    if slope > 0.8:
        score += 1
    if ratio > 1.08:
        score += 1
    if hr_range >= 15:
        score += 1

    if score >= 3:
        return "High"
    if score >= 1:
        return "Moderate"
    return "Low"


def stress_prob_gauge(probability):
    value = max(0.0, min(1.0, float(probability))) * 100
    bar_color = "#e84646" if value >= 65 else "#f5a623" if value >= 35 else "#1dbd7a"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(value, 1),
            number={"suffix": "%", "font": {"size": 18, "family": "DM Mono"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 0, "showticklabels": False},
                "bar": {"color": bar_color, "thickness": 0.6},
                "bgcolor": "#f6f8fc",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#edfaf4"},
                    {"range": [35, 65], "color": "#fff8ed"},
                    {"range": [65, 100], "color": "#fff0f0"},
                ],
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    )
    fig.update_layout(
        height=120,
        margin=dict(t=10, b=0, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def hr_sparkline(records):
    if not records or len(records) < 2:
        return None
    y_values = [r["heart_rate"] for r in records]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=y_values,
            mode="lines",
            line=dict(color="#1a3a6e", width=2, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(26,58,110,0.07)",
        )
    )
    fig.update_layout(
        height=70,
        margin=dict(t=4, b=4, l=4, r=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def class_summary_from_results(results):
    active = [r for r in results if r["heart_rate"] is not None]
    if not active:
        return {
            "average_hr": "N/A",
            "overall_stress": "Unknown",
            "active_students": 0,
            "high_count": 0,
            "moderate_count": 0,
            "low_count": 0,
        }

    avg_hr = round(float(np.mean([r["heart_rate"] for r in active])), 1)
    level_counts = Counter(r["ml_stress_level"] for r in active)
    high_count = level_counts.get("High", 0)
    moderate_count = level_counts.get("Moderate", 0)
    low_count = level_counts.get("Low", 0)
    total = len(active)

    if high_count >= 2 or (total == 1 and high_count == 1):
        overall = "High"
    elif high_count >= 1 or moderate_count >= max(1, math.ceil(total / 2)):
        overall = "Moderate"
    else:
        overall = "Low"

    return {
        "average_hr": avg_hr,
        "overall_stress": overall,
        "active_students": total,
        "high_count": high_count,
        "moderate_count": moderate_count,
        "low_count": low_count,
    }


def recommendation_for_summary(summary):
    overall = summary.get("overall_stress", "Unknown")
    if overall == "High":
        return {
            "cls": "high",
            "icon": "🔴",
            "action": "Take a Break",
            "title": "Take a short break — high stress detected",
            "body": "Pause for 2-3 minutes. Ask students to breathe, drink water, or stretch. Resume with a short recap before adding new content.",
        }
    if overall == "Moderate":
        return {
            "cls": "moderate",
            "icon": "🟡",
            "action": "Slow Down",
            "title": "Slow down — stress is rising",
            "body": "Reduce the pace slightly. Ask a simple check-for-understanding question and recap the last key point before continuing.",
        }
    if overall == "Low":
        return {
            "cls": "low",
            "icon": "🟢",
            "action": "Continue",
            "title": "Continue — class appears stable",
            "body": "Current pace appears suitable. Continue teaching and monitor the dashboard for changes.",
        }
    return {
        "cls": "unknown",
        "icon": "⚪",
        "action": "Monitor",
        "title": "Waiting for enough data",
        "body": "The system is collecting heart-rate samples. Wait until the rolling window has enough readings for reliable inference.",
    }


def update_period_info(session_id, class_name, period_number, subject, teacher_id, duration_minutes):
    """Save current Sri Lankan school period/timetable context to Firebase."""
    now = dt.datetime.now(dt.timezone.utc)
    period_data = {
        "date": now.strftime("%Y-%m-%d"),
        "class_name": class_name,
        "period_number": int(period_number),
        "subject": subject,
        "teacher_id": teacher_id,
        "period_duration_minutes": int(duration_minutes),
        "start_time": now.isoformat(),
        "status": "running",
    }
    db.reference(f"sessions/{session_id}/period_info").update(period_data)


def save_period_summary(
    session_id,
    class_name,
    period_number,
    subject,
    teacher_id,
    avg_hr,
    overall_stress,
    high_count,
    moderate_count,
    low_count,
    active_students,
    recommendation,
):
    """Save an end-of-period summary for teacher and principal review."""
    now = dt.datetime.now(dt.timezone.utc)
    month_key = now.strftime("%Y-%m")
    week_key = f"week_{now.isocalendar().week:02d}"
    safe_class = class_name.replace(" ", "_").lower()
    safe_period = f"period_{int(period_number)}"

    summary = {
        "date": now.strftime("%Y-%m-%d"),
        "class_name": class_name,
        "period_number": int(period_number),
        "subject": subject,
        "teacher_id": teacher_id,
        "average_hr": avg_hr,
        "dominant_stress": overall_stress,
        "high_count": int(high_count),
        "moderate_count": int(moderate_count),
        "low_count": int(low_count),
        "active_students": int(active_students),
        "recommendation": recommendation,
        "saved_at": now.isoformat(),
    }

    db.reference(f"sessions/{session_id}/period_summary").set(summary)
    db.reference(f"sessions/{session_id}/period_info").update({
        "status": "ended",
        "end_time": now.isoformat(),
    })

    # This path is used by the principal weekly/monthly report table.
    report_path = f"school_reports/{month_key}/{safe_class}/{week_key}/{safe_period}"
    db.reference(report_path).set(summary)
    return report_path


def load_principal_report(month_key, class_name):
    """Load saved period summaries for the selected class and current month."""
    safe_class = class_name.replace(" ", "_").lower()
    return db.reference(f"school_reports/{month_key}/{safe_class}").get() or {}


def suggested_principal_action(row):
    """Ethical admin recommendation. It supports review, not punishment."""
    stress = row.get("Dominant Stress", "Low")
    subject = row.get("Subject", "N/A")
    period = row.get("Period", "N/A")

    if stress == "High":
        return (
            f"Review Period {period} {subject}. Consider class observation, slower lesson pacing, "
            "micro-breaks, counselling/student support, or timetable load review."
        )
    if stress == "Moderate":
        return (
            f"Monitor Period {period} {subject}. Consider recap activities, shorter explanations, "
            "or reduced lesson pace."
        )
    return "No immediate action needed. Continue normal monitoring."


def update_firebase_with_inference(session_id, results, summary, recommendation):
    updates = {}
    inference_time = dt.datetime.now(dt.timezone.utc).isoformat()

    for r in results:
        student_path = f"students/{r['student_id']}/latest"
        updates[f"{student_path}/stress_probability"] = round(float(r["stress_probability"]), 4)
        updates[f"{student_path}/stress_level"] = r["ml_stress_level"]
        updates[f"{student_path}/ml_stress_level"] = r["ml_stress_level"]
        updates[f"{student_path}/rule_stress_level"] = r["rule_stress_level"]
        updates[f"{student_path}/model"] = MODEL_NAME
        updates[f"{student_path}/baseline_hr"] = round(float(r["baseline_hr"]), 2) if r["baseline_hr"] is not None else "N/A"
        updates[f"{student_path}/trend"] = r["trend"]
        updates[f"{student_path}/window_seconds"] = WINDOW_SECONDS
        updates[f"{student_path}/window_samples"] = int(r["window_samples"])
        updates[f"{student_path}/inference_status"] = r["inference_status"]
        updates[f"{student_path}/inference_timestamp"] = inference_time
        updates[f"{student_path}/percent_above_baseline"] = round(float(r["percent_above_baseline"]), 2)

    updates["class_summary/average_hr"] = summary["average_hr"]
    updates["class_summary/overall_stress"] = summary["overall_stress"]
    updates["class_summary/recommendation"] = recommendation["action"]
    updates["class_summary/recommendation_text"] = recommendation["title"]
    updates["class_summary/active_students"] = summary["active_students"]
    updates["class_summary/high_count"] = summary["high_count"]
    updates["class_summary/moderate_count"] = summary["moderate_count"]
    updates["class_summary/low_count"] = summary["low_count"]
    updates["class_summary/model"] = MODEL_NAME
    updates["class_summary/last_updated"] = inference_time

    db.reference(f"sessions/{session_id}").update(updates)


def render_summary_card(label, value, sub, color="#0f2044"):
    st.markdown(
        f"""
        <div class='summary-card'>
            <div class='label'>{safe_text(label)}</div>
            <div class='value' style='color:{color}'>{safe_text(value)}</div>
            <div class='sub'>{safe_text(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_student_card(result):
    level = result["ml_stress_level"]
    stress_class = get_stress_class(level)
    badge_class = get_badge_class(level)
    trend_icon, trend_color = get_trend_icon(result["trend"])
    hr_display = "N/A" if result["heart_rate"] is None else f"{result['heart_rate']:.0f}"
    baseline_display = "N/A" if result["baseline_hr"] is None else f"{result['baseline_hr']:.0f}"
    prob_display = f"{result['stress_probability']:.2f}"
    window_display = f"{result['window_samples']} pts"

    # Keep this HTML left-aligned and avoid blank lines inside it.
    # Indented / blank-line HTML can be interpreted by Streamlit Markdown as a code block.
    card_html = f"""<div class='student-card {stress_class}'>
<div class='card-header'>
<div>
<div class='card-name'>{safe_text(result['student_id'])}</div>
<div class='card-device'>Device: {safe_text(result['device_status'])}</div>
</div>
<span class='stress-badge {badge_class}'>{safe_text(level)}</span>
</div>
<div class='bpm-row'>
<span class='bpm-value'>{safe_text(hr_display)}</span>
<span class='bpm-unit'>BPM</span>
</div>
<div class='stat-row'>
<div class='stat-box'>
<div class='s-label'>ML Prob</div>
<div class='s-value'>{safe_text(prob_display)}</div>
</div>
<div class='stat-box'>
<div class='s-label'>Baseline</div>
<div class='s-value'>{safe_text(baseline_display)}</div>
</div>
</div>
<div class='stat-row'>
<div class='stat-box'>
<div class='s-label'>Rule</div>
<div class='s-value'>{safe_text(result['rule_stress_level'])}</div>
</div>
<div class='stat-box'>
<div class='s-label'>Window</div>
<div class='s-value'>{safe_text(window_display)}</div>
</div>
</div>
<div class='trend-row'>
<span style='color:{trend_color}; font-size:0.9rem'>{trend_icon}</span>
<span>Trend: {safe_text(result['trend'])} · {safe_text(result['inference_status'])}</span>
</div>
</div>"""
    st.markdown(card_html, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
if "hr_history" not in st.session_state:
    st.session_state.hr_history = {}
if "last_seen_record" not in st.session_state:
    st.session_state.last_seen_record = {}
if "baseline_hr" not in st.session_state:
    st.session_state.baseline_hr = {}
if "refresh_count" not in st.session_state:
    st.session_state.refresh_count = 0
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = dt.datetime.now()

# -----------------------------------------------------------------------------
# Load model and Firebase
# -----------------------------------------------------------------------------
try:
    init_firebase()
    model, model_path = load_stress_model()
    model_feature_names = get_model_feature_names(model)
except Exception as exc:
    st.error("Startup error: the dashboard could not load Firebase or the ML model.")
    st.exception(exc)
    st.stop()

comparison_df, comparison_path = load_model_comparison()

# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Dashboard Settings")
    session_id = st.text_input("Session ID", value="session_001")
    refresh_interval = st.slider("Auto-refresh (seconds)", 5, 30, 10, 5)
    show_gauges = st.toggle("Show stress probability gauges", value=True)
    show_sparklines = st.toggle("Show HR trend sparklines", value=True)
    write_back_to_firebase = st.toggle("Write ML inference back to Firebase", value=True)

    st.divider()
    st.markdown("### 🎚️ Stress Thresholds")
    low_threshold = st.slider("Low → Moderate threshold", 0.10, 0.60, DEFAULT_LOW_THRESHOLD, 0.05)
    high_threshold = st.slider("Moderate → High threshold", 0.40, 0.95, DEFAULT_HIGH_THRESHOLD, 0.05)
    if high_threshold <= low_threshold:
        st.error("High threshold must be greater than low threshold.")
        st.stop()

    st.divider()
    st.markdown("### 🕒 Lesson Period")
    class_name = st.text_input("Class", value="Grade 10A")
    period_number = st.selectbox("Period", list(range(1, 9)), index=0)
    subject = st.text_input("Subject", value="Mathematics")
    teacher_id = st.text_input("Teacher ID", value="T001")
    period_duration = st.number_input(
        "Period duration (minutes)",
        min_value=10,
        max_value=60,
        value=40,
    )
    start_period = st.button("Start / Update Period")
    end_period = st.button("End Period & Save Summary")
    show_principal_report = st.toggle("Show Principal Report", value=False)

    if start_period:
        try:
            update_period_info(
                session_id=session_id,
                class_name=class_name,
                period_number=period_number,
                subject=subject,
                teacher_id=teacher_id,
                duration_minutes=period_duration,
            )
            st.success("Period information saved.")
        except Exception as exc:
            st.error(f"Could not save period information: {exc}")

    st.divider()
    if st.button("Reset HR baselines"):
        st.session_state.baseline_hr = {}
        st.success("Baselines reset. New baselines will be calculated from incoming HR samples.")

    now = dt.datetime.now()
    st.markdown(
        f"""
        <div class='small-note'>
        <b>Model file</b><br>{safe_text(model_path)}<br><br>
        <b>Model features</b><br>{safe_text(', '.join(model_feature_names))}<br><br>
        <b>Refreshes</b>: {st.session_state.refresh_count}<br>
        <b>Current time</b>: {now.strftime('%H:%M:%S')}<br><br>
        <b>Note</b>: Dashboard inference uses the live HR rolling window and ignores stored Firebase stress_level values.
        </div>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Fetch Firebase session data
# -----------------------------------------------------------------------------
session_ref = db.reference(f"sessions/{session_id}")
session_data = session_ref.get()

if session_data is None:
    st.error(f"No data found in Firebase at sessions/{session_id}. Start mock_data.py first or check the session ID.")
    st.stop()

students = session_data.get("students", {})
period_info = session_data.get("period_info", {})
if not students:
    st.error(f"No students found at sessions/{session_id}/students.")
    st.stop()

# -----------------------------------------------------------------------------
# Live inference per student
# -----------------------------------------------------------------------------
results = []

for student_id, student_data in sorted(students.items()):
    latest = student_data.get("latest", {})
    current_hr, latest_ts = update_hr_history(student_id, latest)
    all_records = list(st.session_state.hr_history.get(student_id, []))
    recent_records = get_recent_records(student_id, WINDOW_SECONDS)
    baseline_hr = get_or_create_baseline(student_id, latest, all_records)
    device_status = latest.get("device_status", latest.get("status", "unknown"))

    if current_hr is None or not recent_records or baseline_hr is None:
        results.append(
            {
                "student_id": student_id,
                "heart_rate": current_hr,
                "stress_probability": 0.0,
                "ml_stress_level": "Unknown",
                "rule_stress_level": "Unknown",
                "baseline_hr": baseline_hr,
                "trend": "Stable",
                "device_status": device_status,
                "window_samples": 0,
                "inference_status": "No valid HR",
                "percent_above_baseline": 0.0,
                "recent_records": recent_records,
            }
        )
        continue

    feature_dict = build_feature_dict(recent_records, baseline_hr)
    model_input = make_model_input(feature_dict, model_feature_names)

    try:
        stress_probability = predict_stress_probability(model, model_input)
        ml_level = probability_to_level(stress_probability, low_threshold, high_threshold)
        inference_status = "ML live"
    except Exception as exc:
        stress_probability = 0.0
        ml_level = "Unknown"
        inference_status = f"ML error: {exc.__class__.__name__}"

    rule_level = rule_based_level(feature_dict)
    trend = compute_trend(recent_records)

    # Mark warm-up but still show an ML result so Phase 5 screenshots are possible.
    if feature_dict["window_samples"] < MIN_POINTS_FOR_INFERENCE:
        inference_status = "Warming up"

    results.append(
        {
            "student_id": student_id,
            "heart_rate": current_hr,
            "stress_probability": stress_probability,
            "ml_stress_level": ml_level,
            "rule_stress_level": rule_level,
            "baseline_hr": baseline_hr,
            "trend": trend,
            "device_status": device_status,
            "window_samples": feature_dict["window_samples"],
            "inference_status": inference_status,
            "percent_above_baseline": feature_dict.get("percent_above_baseline", 0.0),
            "recent_records": recent_records,
        }
    )

summary = class_summary_from_results(results)
recommendation = recommendation_for_summary(summary)

if end_period:
    try:
        saved_path = save_period_summary(
            session_id=session_id,
            class_name=class_name,
            period_number=period_number,
            subject=subject,
            teacher_id=teacher_id,
            avg_hr=summary["average_hr"],
            overall_stress=summary["overall_stress"],
            high_count=summary["high_count"],
            moderate_count=summary["moderate_count"],
            low_count=summary["low_count"],
            active_students=summary["active_students"],
            recommendation=recommendation["action"],
        )
        st.sidebar.success(f"Period summary saved for principal report: {saved_path}")
        # Refresh local copy used by the UI after save.
        session_data = session_ref.get() or session_data
        period_info = session_data.get("period_info", period_info)
    except Exception as exc:
        st.sidebar.error(f"Could not save period summary: {exc}")

if write_back_to_firebase:
    try:
        update_firebase_with_inference(session_id, results, summary, recommendation)
    except Exception as exc:
        st.warning(f"Dashboard displayed ML inference, but Firebase write-back failed: {exc}")

st.session_state.refresh_count += 1
st.session_state.last_refresh = dt.datetime.now()

# -----------------------------------------------------------------------------
# UI rendering
# -----------------------------------------------------------------------------
now_str = dt.datetime.now().strftime("%A, %d %B %Y · %H:%M:%S")
st.markdown(
    f"""
    <div class='top-banner'>
        <div class='banner-left'>
            <h1>🏫 Student Well-being Monitor</h1>
            <p>Session: {safe_text(session_id)} · Live ML inference · {safe_text(now_str)}</p>
        </div>
        <div class='live-pill'><span class='live-dot'></span> LIVE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

period_number_display = period_info.get("period_number", "N/A")
subject_display = period_info.get("subject", subject)
class_display = period_info.get("class_name", class_name)
teacher_display = period_info.get("teacher_id", teacher_id)
status_display = period_info.get("status", "not started")
duration_display = period_info.get("period_duration_minutes", period_duration)

st.info(
    f"Current Lesson: Period {period_number_display} | "
    f"{subject_display} | {class_display} | "
    f"Teacher: {teacher_display} | Duration: {duration_display} min | Status: {status_display}"
)

st.markdown("<div class='section-header'>Class Overview</div>", unsafe_allow_html=True)

level_color = {
    "Low": "#1dbd7a",
    "Moderate": "#f5a623",
    "High": "#e84646",
    "Unknown": "#aab2c4",
}.get(summary["overall_stress"], "#aab2c4")

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_summary_card("Avg Heart Rate", summary["average_hr"], "BPM across active students")
with c2:
    render_summary_card("Overall Stress", summary["overall_stress"], "Computed from live ML", level_color)
with c3:
    render_summary_card("Active Students", summary["active_students"], "Valid HR streams")
with c4:
    render_summary_card("High Stress", summary["high_count"], "Students elevated", "#e84646")
with c5:
    render_summary_card("Last Refresh", st.session_state.last_refresh.strftime("%H:%M:%S"), f"Every {refresh_interval}s")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    f"""
    <div class='rec-box {recommendation['cls']}'>
        <div class='rec-icon'>{recommendation['icon']}</div>
        <div>
            <div class='rec-title'>{safe_text(recommendation['title'])}</div>
            <div class='rec-body'>{safe_text(recommendation['body'])}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Alerts for disconnected/offline bands.
for r in results:
    status = str(r["device_status"]).lower()
    if status in ["disconnected", "offline", "error"]:
        st.markdown(
            f"""
            <div class='alert-box'>
                ⚠️ <div><b>{safe_text(r['student_id'])}</b> — Band disconnected. Check strap and Bluetooth connection.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div class='section-header'>Per-Student Status</div>", unsafe_allow_html=True)
student_cols = st.columns(max(1, len(results)))

for idx, result in enumerate(results):
    with student_cols[idx % max(1, len(results))]:
        render_student_card(result)
        if show_gauges and result["ml_stress_level"] != "Unknown":
            st.plotly_chart(
                stress_prob_gauge(result["stress_probability"]),
                use_container_width=True,
                key=f"gauge_{result['student_id']}_{st.session_state.refresh_count}",
            )
        if show_sparklines:
            spark = hr_sparkline(result["recent_records"])
            if spark is not None:
                st.plotly_chart(
                    spark,
                    use_container_width=True,
                    key=f"spark_{result['student_id']}_{st.session_state.refresh_count}",
                )

# Per-student rule-based vs ML comparison for the current live window.
st.markdown("<div class='section-header' style='margin-top:10px'>Live Comparison — Rule-based vs ML</div>", unsafe_allow_html=True)
level_map = {"Unknown": 0, "Low": 1, "Moderate": 2, "High": 3}
fig = go.Figure()
fig.add_trace(
    go.Bar(
        name="Rule-based",
        x=[r["student_id"] for r in results],
        y=[level_map.get(r["rule_stress_level"], 0) for r in results],
        text=[r["rule_stress_level"] for r in results],
        textposition="auto",
        marker_color="#1a3a6e",
    )
)
fig.add_trace(
    go.Bar(
        name="ML Model",
        x=[r["student_id"] for r in results],
        y=[level_map.get(r["ml_stress_level"], 0) for r in results],
        text=[r["ml_stress_level"] for r in results],
        textposition="auto",
        marker_color="#1dbd7a",
    )
)
fig.update_layout(
    barmode="group",
    height=230,
    margin=dict(t=10, b=30, l=10, r=10),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    yaxis=dict(tickvals=[0, 1, 2, 3], ticktext=["Unknown", "Low", "Moderate", "High"], gridcolor="#f0f0f0"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    font=dict(family="DM Sans", size=12),
)
st.plotly_chart(fig, use_container_width=True)

# Optional offline metrics table/chart from Phase 3.
if comparison_df is not None and {"model", "accuracy", "f1_stress"}.issubset(comparison_df.columns):
    with st.expander("Offline model comparison metrics from Phase 3"):
        st.caption(f"Loaded from: {comparison_path}")
        st.dataframe(comparison_df, use_container_width=True)
        metrics_fig = go.Figure()
        metrics_fig.add_trace(go.Bar(name="Accuracy", x=comparison_df["model"], y=comparison_df["accuracy"]))
        metrics_fig.add_trace(go.Bar(name="F1 stress", x=comparison_df["model"], y=comparison_df["f1_stress"]))
        metrics_fig.update_layout(barmode="group", height=280, margin=dict(t=20, b=30, l=10, r=10))
        st.plotly_chart(metrics_fig, use_container_width=True)

if show_principal_report:
    st.markdown("<div class='section-header' style='margin-top:18px'>Principal Weekly / Monthly Report</div>", unsafe_allow_html=True)
    month_key = dt.datetime.now().strftime("%Y-%m")
    report_data = load_principal_report(month_key, class_name)
    rows = []

    for week, periods in report_data.items():
        if not isinstance(periods, dict):
            continue
        for period_key, item in periods.items():
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "Week": week,
                    "Date": item.get("date"),
                    "Class": item.get("class_name"),
                    "Period": item.get("period_number"),
                    "Subject": item.get("subject"),
                    "Teacher ID": item.get("teacher_id"),
                    "Average HR": item.get("average_hr"),
                    "Dominant Stress": item.get("dominant_stress"),
                    "High Count": item.get("high_count"),
                    "Moderate Count": item.get("moderate_count"),
                    "Low Count": item.get("low_count"),
                    "Recommendation": item.get("recommendation"),
                }
            )

    if rows:
        report_df = pd.DataFrame(rows)
        report_df["Suggested Action"] = report_df.apply(suggested_principal_action, axis=1)
        st.dataframe(report_df, use_container_width=True)

        high_periods = report_df[report_df["Dominant Stress"] == "High"]
        st.subheader("High Stress Periods")
        if not high_periods.empty:
            st.dataframe(high_periods, use_container_width=True)
        else:
            st.success("No high-stress periods recorded for this class/month.")

        with st.expander("Ethical use note for principal reports"):
            st.write(
                "These summaries should support timetable review, lesson pacing, teacher support, "
                "and student well-being interventions. They should not be used to punish students "
                "or judge teachers using heart-rate data alone."
            )
    else:
        st.info("No principal report data available yet. Click 'End Period & Save Summary' to save one period summary.")

st.markdown(
    """
    <div class='disclaimer'>
        ⚠️ This system is for classroom decision support only. It is <b>not</b> a medical diagnosis tool.
        HR data is anonymised. No student names are stored.
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Auto-refresh
# -----------------------------------------------------------------------------
time.sleep(refresh_interval)
st.rerun()
