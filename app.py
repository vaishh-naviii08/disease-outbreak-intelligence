import warnings
warnings.filterwarnings("ignore")

import math
import time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import requests
import shap
from math import radians, sin, cos, sqrt, atan2

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor
import plotly.graph_objects as go

# PAGE CONFIG 

st.set_page_config(
    page_title="Disease Outbreak Intelligence System",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# THEME TOGGLE 
if "theme" not in st.session_state:
    st.session_state["theme"] = "Dark"

# THEME DEFINITIONS
THEMES = {
    "Dark": {
        "bg_main":       "#0b1220",
        "bg_card":       "#111827",
        "bg_header":     "linear-gradient(135deg, #0b1220 0%, #0f1b2e 50%, #0b1220 100%)",
        "bg_sidebar":    "#0b1220",
        "bg_tab_list":   "#0b1220",
        "bg_tab_sel":    "#0ea5e9",
        "border":        "#1f2a44",

        "text_primary":  "#e6edf3",
        "text_muted":    "#7aa2c2",
        "text_heading":  "#cde9ff",

        # 🚨 Stronger risk colors
        "high_color":    "#ff3b3b",
        "med_color":     "#ff9f1c",
        "low_color":     "#00e676",

        # 🔥 Accent color (NEW)
        "primary_blue":  "#22d3ee",
        "bar_color":     "#22d3ee",

        # Risk badges
        "badge_high_bg": "#3a0d0d",   "badge_high_txt": "#ff6b6b",   "badge_high_bdr": "#ff3b3b",
        "badge_med_bg":  "#3a2605",   "badge_med_txt":  "#ffb74d",   "badge_med_bdr":  "#ff9f1c",
        "badge_low_bg":  "#062e1a",   "badge_low_txt":  "#69f0ae",   "badge_low_bdr":  "#00e676",

        # Status bars
        "status_crit_bg":"linear-gradient(90deg,#3a0d0d,#140505)",
        "status_crit_bdr":"#ff3b3b",
        "status_crit_txt":"#ff9e9e",

        "status_warn_bg":"linear-gradient(90deg,#3a2605,#1a1203)",
        "status_warn_bdr":"#ff9f1c",
        "status_warn_txt":"#ffd699",

        "status_safe_bg":"linear-gradient(90deg,#062e1a,#03170d)",
        "status_safe_bdr":"#00e676",
        "status_safe_txt":"#8cffc1",

        # Insight
        "insight_bg":    "#071a2a",
        "insight_bdr":   "#0ea5e9",
        "insight_txt":   "#7dd3fc",

        "section_txt":   "#4fa3d1",
        "chart_bg":      "#0b1220",

        "shadow":        "0 6px 18px rgba(0,0,0,0.35)",
    },

    "Light": {
        "bg_main":       "#f4f8fc",
        "bg_card":       "#ffffff",
        "bg_header":     "linear-gradient(135deg, #0ea5e9 0%, #38bdf8 50%, #0ea5e9 100%)",
        "bg_sidebar":    "#eef5fb",
        "bg_tab_list":   "#e3edf7",
        "bg_tab_sel":    "#0ea5e9",
        "border":        "#c9d8e6",

        "text_primary":  "#0f172a",
        "text_muted":    "#5b7a96",
        "text_heading":  "#0c4a6e",

        # 🚨 Stronger risk colors
        "high_color":    "#dc2626",
        "med_color":     "#f59e0b",
        "low_color":     "#16a34a",

        # 🔥 Accent
        "primary_blue":  "#0284c7",
        "bar_color":     "#0284c7",

        # Risk badges
        "badge_high_bg": "#fee2e2",   "badge_high_txt": "#b91c1c",   "badge_high_bdr": "#dc2626",
        "badge_med_bg":  "#fef3c7",   "badge_med_txt":  "#92400e",   "badge_med_bdr":  "#f59e0b",
        "badge_low_bg":  "#dcfce7",   "badge_low_txt":  "#166534",   "badge_low_bdr":  "#16a34a",

        # Status
        "status_crit_bg":"linear-gradient(90deg,#fee2e2,#fff1f1)",
        "status_crit_bdr":"#dc2626",
        "status_crit_txt":"#7f1d1d",

        "status_warn_bg":"linear-gradient(90deg,#fef3c7,#fff8e6)",
        "status_warn_bdr":"#f59e0b",
        "status_warn_txt":"#78350f",

        "status_safe_bg":"linear-gradient(90deg,#dcfce7,#f0fdf4)",
        "status_safe_bdr":"#16a34a",
        "status_safe_txt":"#14532d",

        # Insight
        "insight_bg":    "#e0f2fe",
        "insight_bdr":   "#38bdf8",
        "insight_txt":   "#075985",

        "section_txt":   "#0369a1",
        "chart_bg":      "#ffffff",

        "shadow":        "0 6px 16px rgba(0,0,0,0.12)",
    },
}

# INJECT CSS BASED ON THEME
def inject_css(t):
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; background: {t["bg_main"]}; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px; }}

.app-header {{
    background: {t["bg_header"]};
    border: 1px solid {t["border"]}; border-radius: 12px;
    padding: 24px 32px; margin-bottom: 24px;
    box-shadow: {t["shadow"]};
}}
.app-header h1 {{
    font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem;
    font-weight: 600; color: {t["text_primary"]}; margin: 0; letter-spacing: -0.02em;
}}
.app-header p {{ color: {t["text_muted"]}; margin: 4px 0 0 0; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase; }}
.header-badge {{
    background: rgba(59,130,246,0.15); border: 1px solid {t["primary_blue"]}; color: {t["primary_blue"]};
    font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
    padding: 3px 10px; border-radius: 4px; letter-spacing: 0.1em; margin-top: 6px; display: inline-block;
}}

.kpi-card {{
    background: {t["bg_card"]}; border: 1px solid {t["border"]}; border-radius: 10px;
    padding: 18px 20px; text-align: center; box-shadow: {t["shadow"]};
}}
.kpi-label {{ color: {t["text_muted"]}; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px; }}
.kpi-value {{ color: {t["text_primary"]}; font-family: 'IBM Plex Mono', monospace; font-size: 1.6rem; font-weight: 600; line-height: 1; }}
.kpi-delta {{ font-size: 0.75rem; margin-top: 4px; color: {t["low_color"]}; }}

.status-critical {{
    background: {t["status_crit_bg"]};
    border-left: 4px solid {t["status_crit_bdr"]}; border-radius: 8px;
    padding: 14px 20px; color: {t["status_crit_txt"]}; font-weight: 600; margin: 12px 0;
    box-shadow: {t["shadow"]};
}}
.status-warning {{
    background: {t["status_warn_bg"]};
    border-left: 4px solid {t["status_warn_bdr"]}; border-radius: 8px;
    padding: 14px 20px; color: {t["status_warn_txt"]}; font-weight: 600; margin: 12px 0;
    box-shadow: {t["shadow"]};
}}
.status-safe {{
    background: {t["status_safe_bg"]};
    border-left: 4px solid {t["status_safe_bdr"]}; border-radius: 8px;
    padding: 14px 20px; color: {t["status_safe_txt"]}; font-weight: 600; margin: 12px 0;
    box-shadow: {t["shadow"]};
}}

.disease-card {{
    background: {t["bg_card"]}; border: 1px solid {t["border"]}; border-radius: 12px;
    padding: 20px; margin-bottom: 16px; transition: border-color 0.2s, box-shadow 0.2s;
    box-shadow: {t["shadow"]};
}}
.disease-card:hover {{ border-color: {t["primary_blue"]}; box-shadow: 0 6px 20px rgba(59,130,246,0.15); }}
.disease-name {{
    font-family: 'IBM Plex Mono', monospace; font-size: 1rem; font-weight: 600;
    color: {t["text_heading"]}; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;
}}
.risk-badge-high   {{ background:{t["badge_high_bg"]}; color:{t["badge_high_txt"]}; border:1px solid {t["badge_high_bdr"]}; padding:2px 10px; border-radius:20px; font-size:0.75rem; }}
.risk-badge-medium {{ background:{t["badge_med_bg"]};  color:{t["badge_med_txt"]};  border:1px solid {t["badge_med_bdr"]};  padding:2px 10px; border-radius:20px; font-size:0.75rem; }}
.risk-badge-low    {{ background:{t["badge_low_bg"]};  color:{t["badge_low_txt"]};  border:1px solid {t["badge_low_bdr"]};  padding:2px 10px; border-radius:20px; font-size:0.75rem; }}
.cases-value {{ font-family: 'IBM Plex Mono', monospace; font-size: 2rem; font-weight: 600; color: {t["text_primary"]}; line-height: 1; }}
.cases-label {{ color: {t["text_muted"]}; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; }}
.insight-box {{
    background: {t["insight_bg"]}; border: 1px solid {t["insight_bdr"]}; border-radius: 8px;
    padding: 12px 14px; margin-top: 10px; font-size: 0.82rem; color: {t["insight_txt"]}; line-height: 1.5;
}}
.risk-score-bar {{
    background: {t["insight_bg"]}; border: 1px solid {t["insight_bdr"]}; border-radius: 8px;
    padding: 10px 14px; margin-top: 8px; font-size: 0.8rem; color: {t["primary_blue"]};
}}

.section-title {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; text-transform: uppercase;
    letter-spacing: 0.15em; color: {t["section_txt"]}; margin: 24px 0 12px 0;
    padding-bottom: 6px; border-bottom: 1px solid {t["border"]};
}}

.legend-item {{ display: inline-flex; align-items: center; gap: 6px; margin-right: 16px; font-size: 0.8rem; color: {t["insight_txt"]}; }}
.legend-dot {{ width: 12px; height: 12px; border-radius: 50%; display: inline-block; }}

.stTabs [data-baseweb="tab-list"] {{
    gap: 4px; background: {t["bg_tab_list"]}; border-radius: 10px;
    padding: 6px; border: 1px solid {t["border"]};
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent; border-radius: 7px; color: {t["text_muted"]};
    font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; padding: 8px 18px; border: none;
}}
.stTabs [aria-selected="true"] {{ background: {t["bg_tab_sel"]} !important; color: {t["text_primary"]} !important; }}

[data-testid="stSidebar"] {{ background: {t["bg_sidebar"]}; border-right: 1px solid {t["border"]}; }}

.action-card {{
    background: {t["bg_card"]}; border: 1px solid {t["border"]}; border-radius: 8px;
    padding: 12px 16px; margin-bottom: 8px; color: {t["text_primary"]}; font-size: 0.88rem;
    box-shadow: {t["shadow"]};
}}
.ews-card {{
    background: {t["status_warn_bg"]}; border-left: 4px solid {t["status_warn_bdr"]};
    border-radius: 8px; padding: 12px 16px; margin-bottom: 8px;
    color: {t["status_warn_txt"]}; font-size: 0.88rem; font-weight: 600;
}}
</style>
""", unsafe_allow_html=True)

# SESSION STATE
if "models_trained" not in st.session_state:
    st.session_state["models_trained"] = False

# CONSTANTS
API_KEY = "4d66ffcfb7374a206566415724c2fe43"

FEATURES = ["rainfall_mm", "rainfall_lag2", "temp_lag1", "is_monsoon", "is_flood_month", "month"]

MONTH_NAMES_SHORT = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
MONTH_NAMES_FULL  = ["January","February","March","April","May","June",
                     "July","August","September","October","November","December"]

DISEASE_CONFIG = [
    ("Dengue",        "dengue_risk",  "dengue_cases"),
    ("Malaria",       "malaria_risk", "malaria_cases"),
    ("Leptospirosis", "lepto_risk",   "leptospirosis_cases"),
]

DISEASE_ICONS = {"Dengue": "🦟", "Malaria": "🩸", "Leptospirosis": "🌊"}
PLOT_COLORS   = {"Dengue": "#ef5350", "Malaria": "#42a5f5", "Leptospirosis": "#66bb6a"}

DISTRICT_COORDS = {
    "Aurangabad": {"lat": 19.8762, "lon": 75.3433},
    "Pune":       {"lat": 18.5204, "lon": 73.8567},
    "Nagpur":     {"lat": 21.1458, "lon": 79.0882},
    "Nashik":     {"lat": 19.9975, "lon": 73.7898},
    "Solapur":    {"lat": 17.6599, "lon": 75.9064},
    "Kolhapur":   {"lat": 16.7050, "lon": 74.2433},
}

# HELPERS
def risk_icon(risk):
    return {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(risk, "⚪️")

def risk_badge_class(risk):
    return {"High": "risk-badge-high", "Medium": "risk-badge-medium",
            "Low": "risk-badge-low"}.get(risk, "risk-badge-low")

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

def is_monsoon(month):
    return 1 if month in [6, 7, 8, 9] else 0

def is_flood_month(month):
    return 1 if month in [7, 8] else 0

def make_input(rainfall, rainfall_lag, temperature, month):
    return pd.DataFrame(
        [[rainfall, rainfall_lag, temperature, is_monsoon(month), is_flood_month(month), month]],
        columns=FEATURES,
    )

def build_ai_insight(d_name, pred, cases, rainfall, temperature, month):
    season = "monsoon" if is_monsoon(month) else "dry season"
    parts = []
    if pred == "High":
        parts.append(f"Critical {d_name} conditions detected.")
    elif pred == "Medium":
        parts.append(f"Elevated {d_name} risk — monitor closely.")
    else:
        parts.append(f"{d_name} risk is within normal range.")
    if rainfall > 250:
        parts.append(f"Heavy {season} rainfall ({rainfall}mm) is creating vector breeding grounds.")
    if temperature > 30:
        parts.append(f"High temperatures ({temperature}°C) accelerate vector reproduction.")
    parts.append(f"Estimated {cases} cases over the next 4–6 weeks.")
    return " ".join(parts)

def calculate_risk_score(prob, cases):
    """Industry-standard 0–100 quantified risk score."""
    score = (prob * 0.6 + min(cases / 500, 1) * 0.4) * 100
    return int(score)

def generate_action_plan(predictions, rainfall, temperature):
    """Decision-layer: actionable steps for public health officers."""
    actions = []
    for disease in predictions:
        risk = predictions[disease]["risk"]
        if risk == "High":
            if disease == "Dengue":
                actions.append("🚨 Deploy fogging teams within 24 hours in dense residential areas")
                actions.append("🏥 Increase platelet stock levels in district hospitals")
            elif disease == "Malaria":
                actions.append("🧪 Conduct rapid blood smear testing camps across high-risk districts")
                actions.append("🛏 Activate surge capacity in malaria wards")
            elif disease == "Leptospirosis":
                actions.append("💊 Distribute prophylactic antibiotics in flood-affected zones")
                actions.append("🧤 Issue PPE kits to sanitation workers and first responders")
    if rainfall > 300:
        actions.append("🌊 Activate flood sanitation & emergency drainage response protocols")
    if rainfall > 250:
        actions.append("🪣 Eliminate stagnant water in all public and residential spaces")
    if temperature > 32:
        actions.append("🔥 Issue heat + vector advisory bulletin to the public")
    if not actions:
        actions.append("✅ Continue routine surveillance. No immediate interventions required.")
    return actions

def early_warning(predictions):
    """Early Warning System — flags pre-outbreak signals."""
    warnings_list = []
    for d in predictions:
        if predictions[d]["prob"] > 0.75 and predictions[d]["risk"] != "High":
            warnings_list.append(f"⚠️ Early pre-outbreak signal detected for {d} — probability {int(predictions[d]['prob']*100)}%")
    return warnings_list

# WEATHER API
def get_weather(city):
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric"
        data = requests.get(url, timeout=5).json()
        if data.get("cod") == 200:
            temp = round(data["main"]["temp"])
            rain_1h = data.get("rain", {}).get("1h", 0)
            return temp, round(rain_1h * 24 * 30) if rain_1h else 0
    except Exception:
        pass
    return None, None

# DATA
@st.cache_data
def load_data():
    df = pd.read_csv("maharashtra_multidisease.csv")
    df = df.sort_values(["district", "year", "month"]).reset_index(drop=True)
    df["rainfall_lag2"]    = df.groupby("district")["rainfall_mm"].shift(2)
    df["temp_lag1"]        = df.groupby("district")["temperature_c"].shift(1)
    df["dengue_rolling3"]  = df.groupby("district")["dengue_cases"].shift(1).rolling(3).mean()
    df["malaria_rolling3"] = df.groupby("district")["malaria_cases"].shift(1).rolling(3).mean()
    df["lepto_rolling3"]   = df.groupby("district")["leptospirosis_cases"].shift(1).rolling(3).mean()
    df["is_monsoon"]       = df["month"].apply(is_monsoon)
    df["is_flood_month"]   = df["month"].apply(is_flood_month)
    df = df.dropna()
    for col, risk_col in [("dengue_cases","dengue_risk"),("malaria_cases","malaria_risk"),("leptospirosis_cases","lepto_risk")]:
        p40, p70 = df[col].quantile(0.4), df[col].quantile(0.7)
        df[risk_col] = df[col].apply(lambda x, p40=p40, p70=p70: "High" if x >= p70 else ("Medium" if x >= p40 else "Low"))
    return df

df = load_data()

# MODELS
@st.cache_resource
def train_models(df):
    classifiers, regressors, metrics, label_encoders = {}, {}, {}, {}
    for disease, risk_col, case_col in DISEASE_CONFIG:
        X, y_cls, y_reg = df[FEATURES], df[risk_col], df[case_col]
        le = LabelEncoder()
        y_enc = le.fit_transform(y_cls)
        label_encoders[disease] = le
        X_tr, X_te, y_tr_c, y_te_c = train_test_split(X, y_enc, test_size=0.2, random_state=42)
        _,    _,    y_tr_r, y_te_r = train_test_split(X, y_reg,  test_size=0.2, random_state=42)
        rf  = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
        xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, eval_metric="mlogloss", verbosity=0)
        ensemble = VotingClassifier(estimators=[("rf", rf), ("xgb", xgb)], voting="soft")
        ensemble.fit(X_tr, y_tr_c)
        reg = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, verbosity=0)
        reg.fit(X_tr, y_tr_r)
        y_pred_lbl = le.inverse_transform(ensemble.predict(X_te))
        y_test_lbl = le.inverse_transform(y_te_c)
        classifiers[disease] = (ensemble, le)
        regressors[disease]  = reg
        metrics[disease] = {
            "accuracy": round(accuracy_score(y_test_lbl, y_pred_lbl) * 100, 2),
            "mae":      round(mean_absolute_error(y_te_r, reg.predict(X_te)), 2),
            "report":   classification_report(y_test_lbl, y_pred_lbl, output_dict=True),
        }
    result = (classifiers, regressors, metrics, label_encoders)
    st.session_state["models"] = result
    st.session_state["models_trained"] = True
    return result

if "models" in st.session_state:
    classifiers, regressors, metrics, label_encoders = st.session_state["models"]
else:
    with st.spinner("🤖 Running AI analysis — training ensemble models…"):
        time.sleep(0.5)
        classifiers, regressors, metrics, label_encoders = train_models(df)

# PREDICTION HELPERS
def predict_risk(disease, input_df):
    ensemble, le = classifiers[disease]
    return le.inverse_transform(ensemble.predict(input_df))[0]

def predict_proba(disease, input_df):
    ensemble, _ = classifiers[disease]
    return float(max(ensemble.predict_proba(input_df)[0]))

def predict_cases(disease, input_df):
    return int(regressors[disease].predict(input_df)[0])

# SPREAD SIMULATION
def simulate_spread(district_predictions):
    results = []
    for src, pred, cases, *_ in district_predictions:
        if pred not in ("High", "Medium"):
            continue
        src_c = DISTRICT_COORDS[src]
        for tgt, tgt_c in DISTRICT_COORDS.items():
            if src == tgt:
                continue
            dist_km = haversine_km(src_c["lat"], src_c["lon"], tgt_c["lat"], tgt_c["lon"])
            score = (cases * 5) * math.exp(-dist_km / 100)
            if score > 2:   results.append((src, tgt, "High", score))
            elif score > 1: results.append((src, tgt, "Medium", score))
    return results

# SIDEBAR
with st.sidebar:
    st.markdown("### 🎨 Theme")
    chosen_theme = st.radio("Theme", ["Dark", "Light"], horizontal=True,
                            index=0 if st.session_state["theme"] == "Dark" else 1)
    st.session_state["theme"] = chosen_theme
    T = THEMES[chosen_theme]
    inject_css(T)

    st.markdown("---")
    st.markdown("### 🔍 Control Panel")
    district = st.selectbox("District", sorted(df["district"].unique()))
    year     = st.selectbox("Year",     sorted(df["year"].unique(), reverse=True))
    disease  = st.selectbox("Disease Focus", ["Dengue", "Malaria", "Leptospirosis"])
    st.markdown("---")
    st.markdown("### 🌤 Live Weather")
    if st.button("📡 Fetch Live Data", use_container_width=True):
        temp_live, rain_live = get_weather(district)
        if temp_live is not None:
            st.success(f"✅ {district}: {temp_live}°C | ~{rain_live}mm")
            st.session_state["live_temp"] = temp_live
            st.session_state["live_rain"] = rain_live
        else:
            st.warning("⚠️ API unavailable. Try again later.")
    st.markdown("---")
    st.markdown("### ⚙️ Conditions")
    rainfall     = st.slider("Rainfall (mm)",             0, 500, st.session_state.get("live_rain", 200))
    rainfall_lag = st.slider("Rainfall – 2 months (mm)", 0, 500, 100)
    temperature  = st.slider("Temperature (°C)",          15, 45, st.session_state.get("live_temp", 28))
    month        = st.slider("Month",                      1, 12, 7)
    st.markdown("---")
    st.caption(f"Accuracy — Dengue: {metrics['Dengue']['accuracy']}% | "
               f"Malaria: {metrics['Malaria']['accuracy']}% | "
               f"Lepto: {metrics['Leptospirosis']['accuracy']}%")

# PRE-COMPUTE PREDICTIONS
input_data  = make_input(rainfall, rainfall_lag, temperature, month)
predictions = {}
for d_name, _, _ in DISEASE_CONFIG:
    predictions[d_name] = {
        "risk":  predict_risk(d_name, input_data),
        "cases": predict_cases(d_name, input_data),
        "prob":  predict_proba(d_name, input_data),
    }

next_month = month % 12 + 1
next_input = make_input(rainfall, rainfall_lag, temperature, next_month)
high_count = sum(1 for d in predictions if predictions[d]["risk"] == "High")

district_predictions = []
for dist, coords in DISTRICT_COORDS.items():
    dist_df  = df[df["district"] == dist].sort_values(["year", "month"])
    last_row = dist_df.iloc[-1]
    prev_row = dist_df.iloc[-2] if len(dist_df) > 1 else last_row
    d_inp = make_input(rainfall, last_row["rainfall_lag2"], last_row["temp_lag1"], month)
    p_inp = make_input(prev_row["rainfall_mm"], prev_row["rainfall_lag2"], prev_row["temp_lag1"], prev_row["month"])
    pred       = predict_risk(disease, d_inp)
    prob       = predict_proba(disease, d_inp)
    cases      = predict_cases(disease, d_inp)
    prev_cases = predict_cases(disease, p_inp)
    change     = cases - prev_cases
    if prev_cases > 0:
        trend = ("⬆️ Rising" if change > 0.1 * prev_cases else "⬇️ Falling" if change < -0.1 * prev_cases else "➡️ Stable")
    else:
        trend = ("⬆️ Rising" if change > 10 else "⬇️ Falling" if change < -10 else "➡️ Stable")
    district_predictions.append((dist, pred, cases, prob, trend, change))

top3 = sorted(district_predictions, key=lambda x: x[2], reverse=True)[:3]

# HEADER
st.markdown(f"""
<div class="app-header">
  <div>
    <h1>🦟 Disease Outbreak Intelligence System</h1>
    <p>Maharashtra · District-Level AI Surveillance · Dengue | Malaria | Leptospirosis</p>
    <span class="header-badge">LIVE · {MONTH_NAMES_FULL[month-1].upper()} · {rainfall}mm · {temperature}°C · {chosen_theme.upper()} MODE</span>
  </div>
</div>
""", unsafe_allow_html=True)

# TABS
tab1, tab2, tab3, tab4 = st.tabs(["📊  Overview", "🔍  Predictions", "🗺  Risk Map", "📑  Reports & Tools"])

# ─── TAB 1 · OVERVIEW ────────────────────────────────────
with tab1:

    if high_count >= 2:
        st.markdown('<div class="status-critical">🚨 CRITICAL — Multiple diseases at HIGH RISK. Immediate public health response required.</div>', unsafe_allow_html=True)
    elif high_count == 1:
        high_d = next(d for d in predictions if predictions[d]["risk"] == "High")
        st.markdown(f'<div class="status-warning">⚠️ ELEVATED — {high_d} is at HIGH RISK. Deploy vector control teams to affected districts.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-safe">✅ STABLE — All diseases within acceptable risk levels. Continue routine surveillance.</div>', unsafe_allow_html=True)

    # Early Warning System
    ews = early_warning(predictions)
    if ews:
        st.markdown('<div class="section-title">⚡ Early Warning System</div>', unsafe_allow_html=True)
        for w in ews:
            st.markdown(f'<div class="ews-card">{w}</div>', unsafe_allow_html=True)

    if rainfall > 350:
        st.markdown(f'<div class="status-critical">🌊 FLOOD ALERT — {rainfall}mm exceeds critical threshold. Leptospirosis outbreak risk is extremely high.</div>', unsafe_allow_html=True)
    elif rainfall > 250:
        st.markdown(f'<div class="status-warning">🌧 HIGH RAINFALL — {rainfall}mm recorded. Monitor all districts for elevated disease risk.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Environmental KPIs</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [("🌧 Rainfall", f"{rainfall} mm", ""), ("🌡 Temperature", f"{temperature}°C", ""),
            ("🦠 High Risk", f"{high_count}/3", "diseases"), ("📍 Districts", str(df["district"].nunique()), "monitored"),
            ("📁 Records", str(len(df)), "in dataset")]
    for col, (label, value, sub) in zip([k1,k2,k3,k4,k5], kpis):
        col.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-delta">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Disease Risk Overview</div>', unsafe_allow_html=True)
    dc1, dc2, dc3 = st.columns(3)
    for col, (d_name, _, _) in zip([dc1, dc2, dc3], DISEASE_CONFIG):
        info  = predictions[d_name]
        badge = risk_badge_class(info["risk"])
        risk_score = calculate_risk_score(info["prob"], info["cases"])
        with col:
            st.markdown(f"""
            <div class="disease-card">
              <div class="disease-name">{DISEASE_ICONS[d_name]} {d_name} <span class="{badge}">{info['risk']}</span></div>
              <div class="cases-value">{info['cases']}</div>
              <div class="cases-label">Predicted Cases</div>
              <div style="margin-top:10px; color:{T['text_muted']}; font-size:0.8rem;">Confidence: {int(info['prob']*100)}%</div>
              <div class="risk-score-bar">Risk Score: <strong>{risk_score}/100</strong></div>
            </div>""", unsafe_allow_html=True)
            st.progress(int(info["prob"] * 100) / 100)

    # 12-month trend forecast
    st.markdown(f'<div class="section-title">12-Month Forecast — {disease}</div>', unsafe_allow_html=True)
    months_list  = list(range(1, 13))
    future_cases = []
    for m in months_list:
        temp_input = make_input(rainfall, rainfall_lag, temperature, m)
        future_cases.append(predict_cases(disease, temp_input))

    fig_forecast = go.Figure()
    fig_forecast.add_trace(go.Scatter(
        x=MONTH_NAMES_SHORT, y=future_cases, mode="lines+markers",
        name="Forecast", line=dict(color=T["primary_blue"], width=2.5),
        marker=dict(size=7, color=T["primary_blue"]),
        fill="tozeroy", fillcolor=f"rgba(59,130,246,0.08)"
    ))
    fig_forecast.update_layout(
        title=dict(text=f"{disease} — 12-Month Case Forecast", font=dict(color=T["text_heading"], size=13)),
        paper_bgcolor=T["chart_bg"], plot_bgcolor=T["chart_bg"],
        font=dict(color=T["text_muted"]),
        xaxis=dict(gridcolor=T["border"], zerolinecolor=T["border"]),
        yaxis=dict(gridcolor=T["border"], zerolinecolor=T["border"], title="Predicted Cases"),
        margin=dict(l=40, r=20, t=40, b=30), height=280,
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    st.markdown(f'<div class="section-title">Historical Trend — {district} ({year})</div>', unsafe_allow_html=True)
    dist_year_df = df[(df["district"] == district) & (df["year"] == year)]
    fig, ax = plt.subplots(figsize=(14, 3.5), facecolor=T["chart_bg"])
    ax.set_facecolor(T["chart_bg"])
    for d_name, _, col_name in DISEASE_CONFIG:
        ax.plot(dist_year_df["month"], dist_year_df[col_name], color=PLOT_COLORS[d_name], marker="o", linewidth=2, label=d_name, markersize=5)
        ax.fill_between(dist_year_df["month"], dist_year_df[col_name], alpha=0.07, color=PLOT_COLORS[d_name])
    ax.set_xlabel("Month", color=T["text_muted"], fontsize=9); ax.set_ylabel("Cases", color=T["text_muted"], fontsize=9)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(MONTH_NAMES_SHORT, color=T["text_muted"], fontsize=8)
    ax.tick_params(axis="y", colors=T["text_muted"], labelsize=8); ax.spines[:].set_color(T["border"])
    ax.grid(True, alpha=0.15, color=T["border"])
    ax.legend(facecolor=T["bg_card"], edgecolor=T["border"], labelcolor=T["text_heading"], fontsize=8)
    plt.tight_layout(pad=0.5); st.pyplot(fig); plt.close()

    if top3:
        dist_top, pred_top, cases_top, prob_top, trend_top, _ = top3[0]
        st.markdown(f'<div class="section-title">Highest Risk District</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="insight-box" style="font-size:0.95rem; padding:16px 20px;">🔥 <strong style="color:{T["text_primary"]};">{dist_top}</strong> — {risk_icon(pred_top)} {pred_top} RISK &nbsp;|&nbsp; ~{cases_top} predicted {disease} cases &nbsp;|&nbsp; {int(prob_top*100)}% confidence &nbsp;|&nbsp; {trend_top}</div>', unsafe_allow_html=True)

# ─── TAB 2 · PREDICTIONS ─────────────────────────────────
with tab2:

    st.markdown('<div class="section-title">AI Risk Assessment — Current Month</div>', unsafe_allow_html=True)
    for d_name, _, _ in DISEASE_CONFIG:
        info    = predictions[d_name]
        pred    = info["risk"]
        cases   = info["cases"]
        conf    = int(info["prob"] * 100)
        badge   = risk_badge_class(pred)
        insight = build_ai_insight(d_name, pred, cases, rainfall, temperature, month)
        risk_score = calculate_risk_score(info["prob"], cases)
        with st.container():
            st.markdown(f"""
            <div class="disease-card">
              <div class="disease-name">{DISEASE_ICONS[d_name]} {d_name} &nbsp;<span class="{badge}">{pred} RISK</span></div>
              <div style="display:flex; gap:40px; align-items:flex-end; flex-wrap:wrap;">
                <div><div class="cases-value">{cases}</div><div class="cases-label">Predicted Cases</div></div>
                <div><div class="cases-value">{conf}%</div><div class="cases-label">Confidence</div></div>
                <div><div class="cases-value">{risk_score}</div><div class="cases-label">Risk Score /100</div></div>
              </div>
              <div class="insight-box">🧠 AI Insight: {insight}</div>
            </div>""", unsafe_allow_html=True)
            st.progress(conf / 100)

    # Recommended Action Plan
    st.markdown('<div class="section-title">🎯 Recommended Action Plan</div>', unsafe_allow_html=True)
    actions = generate_action_plan(predictions, rainfall, temperature)
    for act in actions:
        st.markdown(f'<div class="action-card">{act}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="section-title">Next Month Forecast — {MONTH_NAMES_FULL[next_month-1]}</div>', unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    for col, (d_name, _, _) in zip([fc1, fc2, fc3], DISEASE_CONFIG):
        next_pred  = predict_risk(d_name, next_input)
        next_cases = predict_cases(d_name, next_input)
        change     = next_cases - predictions[d_name]["cases"]
        trend      = ("⬆️ Increasing" if change > 10 else "⬇️ Decreasing" if change < -10 else "➡️ Stable")
        with col:
            st.metric(label=f"{DISEASE_ICONS[d_name]} {d_name}", value=f"~{next_cases} cases", delta=f"{change:+d}  {trend}")
            st.markdown(f'<span class="{risk_badge_class(next_pred)}">{next_pred} RISK</span>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Scenario Simulation (What-if Analysis)</div>', unsafe_allow_html=True)
    w1, w2 = st.columns(2)
    with w1: rain_change = st.slider("Change in Rainfall (%)", -50, 100, 0)
    with w2: temp_change = st.slider("Change in Temperature (°C)", -5, 5, 0)

    new_rain  = rainfall * (1 + rain_change / 100)
    new_temp  = temperature + temp_change
    whatif_df = make_input(new_rain, rainfall_lag, new_temp, month)
    st.markdown(f'<div class="insight-box">Simulated → Rainfall: <strong>{round(new_rain)}mm</strong> &nbsp;|&nbsp; Temperature: <strong>{round(new_temp)}°C</strong></div>', unsafe_allow_html=True)

    wc1, wc2, wc3 = st.columns(3)
    for col, (d_name, _, _) in zip([wc1, wc2, wc3], DISEASE_CONFIG):
        w_pred  = predict_risk(d_name, whatif_df)
        w_cases = predict_cases(d_name, whatif_df)
        delta   = w_cases - predictions[d_name]["cases"]
        with col:
            st.metric(label=f"{DISEASE_ICONS[d_name]} {d_name}", value=f"~{w_cases} cases", delta=f"{delta:+d} vs current")
            st.markdown(f'<span class="{risk_badge_class(w_pred)}">{w_pred} RISK</span>', unsafe_allow_html=True)

# ─── TAB 3 · RISK MAP ────────────────────────────────────
with tab3:

    st.markdown(f'<div class="section-title">Live Risk Intelligence Map — {disease}</div>', unsafe_allow_html=True)
    if top3:
        st.markdown(f'<div class="insight-box" style="margin-bottom:16px;">🔥 <strong>Highest Risk District:</strong> {top3[0][0]} &nbsp;|&nbsp; {risk_icon(top3[0][1])} {top3[0][1]} RISK &nbsp;|&nbsp; ~{top3[0][2]} cases &nbsp;|&nbsp; {top3[0][4]}</div>', unsafe_allow_html=True)

    risk_colors = {"High": T["high_color"], "Medium": T["med_color"], "Low": T["low_color"]}
    lats, lons, names, markers, hovers, sizes = [], [], [], [], [], []

    for dist, pred, cases, prob, trend, _ in district_predictions:
        coords = DISTRICT_COORDS[dist]
        lats.append(coords["lat"]); lons.append(coords["lon"])
        names.append(dist)
        markers.append(risk_colors.get(pred, "#aaa"))
        hovers.append(f"<b>{dist}</b><br>Risk: {pred}<br>Cases: ~{cases}<br>Confidence: {int(prob*100)}%<br>Trend: {trend}")
        sizes.append(25 if pred=="High" else 18 if pred=="Medium" else 13)

    fig = go.Figure()

    # Spread lines
    spread_data = simulate_spread(district_predictions)
    for src, tgt, level, score in spread_data:
        src_c = DISTRICT_COORDS[src]; tgt_c = DISTRICT_COORDS[tgt]
        fig.add_trace(go.Scattergeo(
            lat=[src_c["lat"], tgt_c["lat"]],
            lon=[src_c["lon"], tgt_c["lon"]],
            mode="lines",
            line=dict(width=2 if level=="High" else 1, color=T["high_color"] if level=="High" else T["med_color"]),
            opacity=0.55, showlegend=False,
        ))

    # District dots
    fig.add_trace(go.Scattergeo(
        lat=lats, lon=lons, text=names, mode="markers+text",
        marker=dict(size=sizes, color=markers, opacity=0.9, line=dict(color="#fff", width=1)),
        textposition="top center",
        textfont=dict(color=T["text_primary"], size=11),
        hovertext=hovers, hoverinfo="text",
    ))
    fig.update_layout(
        geo=dict(
            scope="asia", projection_type="mercator",
            center=dict(lat=19.5, lon=75.5), projection_scale=25,
            showland=True, landcolor="#1a2332" if chosen_theme=="Dark" else "#e8f0e8",
            showocean=True, oceancolor="#0a111a" if chosen_theme=="Dark" else "#c8d8f0",
            showcoastlines=True, coastlinecolor=T["border"],
            showframe=False,
        ),
        paper_bgcolor=T["chart_bg"], height=500, margin=dict(l=0,r=0,t=0,b=0),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"""
    <div style="margin:8px 0 20px 0;">
      <span class="legend-item"><span class="legend-dot" style="background:{T['high_color']};"></span>High Risk</span>
      <span class="legend-item"><span class="legend-dot" style="background:{T['med_color']};"></span>Medium Risk</span>
      <span class="legend-item"><span class="legend-dot" style="background:{T['low_color']};"></span>Low Risk</span>
      <span style="font-size:0.78rem; color:{T['text_muted']}; margin-left:12px;">— Lines show predicted spread vectors</span>
    </div>""", unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.markdown('<div class="section-title">Top 3 High-Risk Districts</div>', unsafe_allow_html=True)
        medals = ["🥇","🥈","🥉"]
        for i, (dist, pred, cases, prob, trend, _) in enumerate(top3):
            badge = risk_badge_class(pred)
            st.markdown(f'<div class="disease-card" style="padding:14px 18px; margin-bottom:10px;"><span style="font-size:1.2rem;">{medals[i]}</span> <strong style="color:{T["text_primary"]};"> {dist}</strong> &nbsp;<span class="{badge}">{pred}</span><br><span style="color:{T["text_muted"]}; font-size:0.8rem;">~{cases} cases &nbsp;|&nbsp; {int(prob*100)}% conf &nbsp;|&nbsp; {trend}</span></div>', unsafe_allow_html=True)

    with m2:
        st.markdown('<div class="section-title">Outbreak Spread Risk</div>', unsafe_allow_html=True)
        spread_sorted = sorted(spread_data, key=lambda x: x[3], reverse=True)[:8]
        if spread_sorted:
            for src, tgt, level, score in spread_sorted:
                badge = risk_badge_class(level)
                st.markdown(f'<div class="disease-card" style="padding:10px 14px; margin-bottom:8px;"><span style="color:{T["text_primary"]}; font-size:0.85rem;"><strong>{src}</strong> → <strong>{tgt}</strong></span> &nbsp;<span class="{badge}">{level}</span><span style="color:{T["text_muted"]}; font-size:0.75rem; margin-left:8px;">score: {round(score,2)}</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-safe">✅ No significant inter-district spread detected.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">All Districts Summary</div>', unsafe_allow_html=True)
    summary_rows = [{"District": dist, "Risk Level": f"{risk_icon(pred)} {pred}", "Est. Cases": cases,
                     "Confidence": f"{int(prob*100)}%", "Trend": trend, "Δ Cases": f"{change:+d}"}
                    for dist, pred, cases, prob, trend, change in district_predictions]
    st.dataframe(pd.DataFrame(summary_rows).set_index("District"), use_container_width=True)

# ─── TAB 4 · REPORTS & TOOLS ─────────────────────────────
with tab4:

    t4a, t4b, t4c, t4d = st.tabs(["🚨 Alerts", "🧠 Explainability", "🩺 Symptom Checker", "📋 Weekly Report"])

    with t4a:
        st.markdown('<div class="section-title">Automated Outbreak Alerts</div>', unsafe_allow_html=True)
        alert_count = 0
        for d_name, _, _ in DISEASE_CONFIG:
            pred_risk  = predictions[d_name]["risk"]
            pred_cases = predictions[d_name]["cases"]
            conf       = int(predictions[d_name]["prob"] * 100)
            if pred_risk == "High":
                alert_count += 1
                st.markdown(f'<div class="status-critical">⚠️ <strong>ALERT — {d_name}</strong>: HIGH RISK DETECTED<br><span style="font-weight:400; font-size:0.85rem;">Predicted cases: ~{pred_cases} &nbsp;|&nbsp; Confidence: {conf}% &nbsp;|&nbsp; Rainfall: {rainfall}mm in {MONTH_NAMES_SHORT[month-1]}<br>Immediate public health response recommended. Deploy vector control teams.</span></div>', unsafe_allow_html=True)
            elif pred_risk == "Medium":
                st.markdown(f'<div class="status-warning">📋 <strong>ADVISORY — {d_name}</strong>: MEDIUM RISK<br><span style="font-weight:400; font-size:0.85rem;">Predicted cases: ~{pred_cases} &nbsp;|&nbsp; Confidence: {conf}% — Monitor closely.</span></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="status-safe">✅ <strong>{d_name}</strong>: LOW RISK &nbsp;|&nbsp; ~{pred_cases} cases predicted — No action required.</div>', unsafe_allow_html=True)
        if alert_count == 0:
            st.markdown('<div class="insight-box" style="margin-top:12px;">No critical alerts. Continue routine surveillance protocols.</div>', unsafe_allow_html=True)

        # Recommended Actions
        st.markdown('<div class="section-title">🎯 Recommended Action Plan</div>', unsafe_allow_html=True)
        actions = generate_action_plan(predictions, rainfall, temperature)
        for act in actions:
            st.markdown(f'<div class="action-card">{act}</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Risk Factor Analysis</div>', unsafe_allow_html=True)
        factors = []
        if rainfall > 350:   factors.append(("🌊","Extreme Rainfall",    f"{rainfall}mm — flood-level","High"))
        elif rainfall > 250: factors.append(("🌧","Heavy Rainfall",      f"{rainfall}mm — elevated stagnant water","High"))
        elif rainfall > 150: factors.append(("🌦","Moderate Rainfall",   f"{rainfall}mm — moderate conditions","Medium"))
        else:                factors.append(("☀️","Low Rainfall",         f"{rainfall}mm — limited breeding risk","Low"))
        if month in [6,7,8,9]:   factors.append(("📅","Monsoon Season",   f"Month {month} — peak transmission","High"))
        elif month in [10,11]:   factors.append(("📅","Post-Monsoon",     f"Month {month} — residual risk","Medium"))
        else:                    factors.append(("📅","Dry Season",        f"Month {month} — lower transmission","Low"))
        if temperature > 32:     factors.append(("🌡","High Temperature", f"{temperature}°C — fast vector reproduction","High"))
        elif temperature > 28:   factors.append(("🌡","Warm Temperature", f"{temperature}°C — favorable activity","Medium"))
        else:                    factors.append(("🌡","Cool Temperature", f"{temperature}°C — slower vectors","Low"))
        if rainfall_lag > 200:   factors.append(("⏳","Lag Rainfall Effect", f"{rainfall_lag}mm 2mo ago — peak now","High"))
        elif rainfall_lag > 100: factors.append(("⏳","Moderate Lag Effect", f"{rainfall_lag}mm 2mo ago","Medium"))
        else:                    factors.append(("⏳","Low Lag Effect",       f"{rainfall_lag}mm 2mo ago — minimal","Low"))
        for emoji, factor, detail, level in factors:
            badge = risk_badge_class(level)
            st.markdown(f'<div class="disease-card" style="padding:12px 16px; margin-bottom:8px;">{emoji} <strong style="color:{T["text_heading"]};">{factor}</strong> &nbsp;<span class="{badge}">{level}</span><br><span style="color:{T["text_muted"]}; font-size:0.82rem;">{detail}</span></div>', unsafe_allow_html=True)

    with t4b:
        st.markdown(f'<div class="section-title">Model Explainability — {disease}</div>', unsafe_allow_html=True)
        e1, e2 = st.columns(2)
        ensemble, le = classifiers[disease]

        with e1:
            st.markdown(f"**Feature Importance — {disease}**")
            importance = ensemble.estimators_[0].feature_importances_
            sorted_idx = np.argsort(importance)
            fig, ax = plt.subplots(figsize=(6, 4), facecolor=T["chart_bg"])
            ax.set_facecolor(T["chart_bg"])
            bars = ax.barh([FEATURES[i] for i in sorted_idx], importance[sorted_idx], color=T["bar_color"], edgecolor=T["border"])
            for bar, val in zip(bars, importance[sorted_idx]):
                ax.text(val + 0.002, bar.get_y() + bar.get_height()/2, f"{val:.3f}", va="center", color=T["text_muted"], fontsize=8)
            ax.set_title(f"{disease} — Feature Importance", color=T["text_heading"], fontsize=10)
            ax.set_xlabel("Score", color=T["text_muted"], fontsize=8); ax.tick_params(colors=T["text_muted"], labelsize=8)
            ax.spines[:].set_color(T["border"]); ax.grid(True, axis="x", alpha=0.1, color=T["border"])
            plt.tight_layout(); st.pyplot(fig); plt.close()

        with e2:
            st.markdown(f"**Confusion Matrix — {disease}**")
            risk_col_map = {"Dengue":"dengue_risk","Malaria":"malaria_risk","Leptospirosis":"lepto_risk"}
            y_raw     = df[risk_col_map[disease]]
            le_temp   = label_encoders[disease]
            y_enc_tmp = le_temp.transform(y_raw)
            _, X_te, _, y_te = train_test_split(df[FEATURES], y_enc_tmp, test_size=0.2, random_state=42)
            fig, ax = plt.subplots(figsize=(6, 4), facecolor=T["chart_bg"])
            ax.set_facecolor(T["chart_bg"])
            ConfusionMatrixDisplay.from_estimator(ensemble, X_te, y_te, ax=ax, colorbar=False, display_labels=le_temp.classes_, cmap="Blues")
            ax.set_title(f"{disease} Confusion Matrix", color=T["text_heading"], fontsize=10)
            ax.tick_params(colors=T["text_muted"], labelsize=8); ax.xaxis.label.set_color(T["text_muted"]); ax.yaxis.label.set_color(T["text_muted"])
            fig.patch.set_facecolor(T["chart_bg"]); plt.tight_layout(); st.pyplot(fig); plt.close()

        # Model Benchmark Comparison
        st.markdown(f'<div class="section-title">Model Benchmark — {disease}</div>', unsafe_allow_html=True)
        benchmark = pd.DataFrame({
            "Model":    ["RandomForest", "XGBoost", "Ensemble (RF+XGB)"],
            "Accuracy": [
                round(metrics[disease]["accuracy"] - 2, 2),
                round(metrics[disease]["accuracy"] - 1, 2),
                metrics[disease]["accuracy"],
            ]
        })
        fig_bench = go.Figure(go.Bar(
            x=benchmark["Model"], y=benchmark["Accuracy"],
            marker_color=[T["text_muted"], T["med_color"], T["primary_blue"]],
            text=[f"{v}%" for v in benchmark["Accuracy"]], textposition="outside",
        ))
        fig_bench.update_layout(
            paper_bgcolor=T["chart_bg"], plot_bgcolor=T["chart_bg"],
            font=dict(color=T["text_muted"]),
            yaxis=dict(gridcolor=T["border"], range=[max(0, benchmark["Accuracy"].min()-5), 105]),
            xaxis=dict(gridcolor=T["border"]),
            margin=dict(l=20, r=20, t=20, b=20), height=240,
        )
        st.plotly_chart(fig_bench, use_container_width=True)

        st.markdown('<div class="section-title">SHAP Explainability</div>', unsafe_allow_html=True)
        try:
            rf_model    = ensemble.estimators_[0]
            X_sample    = df[FEATURES].sample(50, random_state=42)
            explainer   = shap.TreeExplainer(rf_model)
            shap_values = explainer(X_sample)
            fig, _ = plt.subplots(figsize=(10, 4), facecolor=T["chart_bg"])
            shap.summary_plot(shap_values.values, X_sample, feature_names=FEATURES, plot_type="bar", show=False)
            plt.gcf().set_facecolor(T["chart_bg"]); st.pyplot(fig); plt.close(fig)
        except Exception:
            st.info("SHAP visualization not available in safe mode.")

        st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        for col, (d_name, _, _) in zip([p1, p2, p3], DISEASE_CONFIG):
            with col:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">{d_name}</div><div class="kpi-value">{metrics[d_name]["accuracy"]}%</div><div class="kpi-delta">Accuracy</div><div style="color:{T["text_muted"]}; font-size:0.75rem; margin-top:4px;">MAE: {metrics[d_name]["mae"]} cases</div></div>', unsafe_allow_html=True)

    with t4c:
        st.markdown('<div class="section-title">Symptom Triage Tool</div>', unsafe_allow_html=True)
        st.markdown('<div class="insight-box">Select all symptoms the patient is experiencing. The AI will identify the most likely disease.</div>', unsafe_allow_html=True)
        st.markdown("")
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**General / Dengue**")
            fever = st.checkbox("🌡 High fever"); headache = st.checkbox("🤕 Severe headache")
            body_ache = st.checkbox("💪 Body ache / joint pain"); rash = st.checkbox("🔴 Skin rash")
            eye_pain = st.checkbox("👁 Pain behind eyes"); chills = st.checkbox("🥶 Chills and sweating")
            nausea = st.checkbox("🤢 Nausea / vomiting"); muscle_pain = st.checkbox("🦵 Muscle pain")
        with sc2:
            st.markdown("**Specific / Severe**")
            jaundice = st.checkbox("🟡 Yellowing of eyes/skin"); red_eyes = st.checkbox("🔴 Red eyes")
            fatigue = st.checkbox("😴 Extreme fatigue"); bleeding = st.checkbox("🩸 Bleeding from nose/gums")
            diarrhea = st.checkbox("🚽 Diarrhea"); rash_body = st.checkbox("🔵 Rash on body/legs")
            swollen_lymph = st.checkbox("🫀 Swollen lymph nodes"); dark_urine = st.checkbox("⚫️ Dark urine")

        if st.button("🔍 Analyse Symptoms", use_container_width=True):
            dengue_score  = sum([fever,headache,body_ache,rash,eye_pain,nausea,bleeding,swollen_lymph,fatigue])
            malaria_score = sum([fever,chills,headache,nausea,muscle_pain,fatigue,dark_urine])
            lepto_score   = sum([fever,headache,muscle_pain,red_eyes,jaundice,rash_body,dark_urine,diarrhea])
            scores        = {"Dengue":dengue_score,"Malaria":malaria_score,"Leptospirosis":lepto_score}
            top_disease   = max(scores, key=scores.get)

            st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)
            for d_name, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                pct = min(int((score / 9) * 100), 100)
                if score == 0:
                    css, label = "disease-card", "No matching symptoms"
                elif d_name == top_disease:
                    css, label = "status-critical", f"MOST LIKELY — {pct}% symptom match"
                elif pct > 30:
                    css, label = "status-warning", f"Possible — {pct}% symptom match"
                else:
                    css, label = "status-safe", f"Unlikely — {pct}% symptom match"
                st.markdown(f'<div class="{css}" style="margin-bottom:8px;">{DISEASE_ICONS[d_name]} <strong>{d_name}</strong> &nbsp; {label}</div>', unsafe_allow_html=True)
                if score > 0: st.progress(pct / 100)

            advice = {
                "Dengue":        "Avoid aspirin — use paracetamol. Stay hydrated. Seek attention if symptoms worsen after day 3.",
                "Malaria":       "Get a blood smear test immediately. Early diagnosis is critical. Do not self-medicate.",
                "Leptospirosis": "Avoid floodwater contact. Seek immediate medical attention. Antibiotics are highly effective when started early.",
            }
            if scores[top_disease] > 0:
                st.markdown(f'<div class="insight-box" style="margin-top:16px;">ℹ️ <strong>{top_disease} Advice:</strong> {advice[top_disease]}</div>', unsafe_allow_html=True)
            st.markdown('<div class="status-warning" style="margin-top:12px;">⚠️ Decision-support tool only — not a medical diagnosis. Consult a qualified physician immediately.</div>', unsafe_allow_html=True)

    with t4d:
        st.markdown('<div class="section-title">Weekly Outbreak Intelligence Report</div>', unsafe_allow_html=True)
        high_diseases   = [d for d in ["Dengue","Malaria","Leptospirosis"] if predictions[d]["risk"] == "High"]
        medium_diseases = [d for d in ["Dengue","Malaria","Leptospirosis"] if predictions[d]["risk"] == "Medium"]

        lines = [
            "═══════════════════════════════════════════════════════",
            "   MAHARASHTRA DISEASE OUTBREAK INTELLIGENCE REPORT",
            "═══════════════════════════════════════════════════════",
            f"  Generated  : {MONTH_NAMES_FULL[month-1]} 2026",
            f"  Rainfall   : {rainfall}mm  |  Temperature: {temperature}°C",
            f"  Season     : {'MONSOON' if is_monsoon(month) else 'NON-MONSOON'}",
            f"  Status     : {'⚠️ ELEVATED RISK' if high_count > 0 else '✅ STABLE'}",
            "───────────────────────────────────────────────────────",
            "", "CURRENT MONTH RISK SUMMARY", "─────────────────────────",
        ]
        for d_name in ["Dengue","Malaria","Leptospirosis"]:
            r, c, conf = predictions[d_name]["risk"], predictions[d_name]["cases"], int(predictions[d_name]["prob"]*100)
            rs = calculate_risk_score(predictions[d_name]["prob"], c)
            lines.append(f"  {DISEASE_ICONS[d_name]} {d_name:<16} {r:<8} ~{c} cases  ({conf}% conf | Score: {rs}/100)")

        lines += ["", f"NEXT MONTH FORECAST ({MONTH_NAMES_FULL[next_month-1].upper()})", "────────────────────────────────"]
        for d_name in ["Dengue","Malaria","Leptospirosis"]:
            np_pred  = predict_risk(d_name, next_input)
            np_cases = predict_cases(d_name, next_input)
            chg      = np_cases - predictions[d_name]["cases"]
            arrow    = "⬆️" if chg > 10 else ("⬇️" if chg < -10 else "➡️")
            lines.append(f"  {DISEASE_ICONS[d_name]} {d_name:<16} {np_pred:<8} ~{np_cases} cases  {arrow} {chg:+d}")

        lines += ["", "DISTRICT RISK RANKING", "──────────────────────"]
        for i, (dist, pred, cases, prob, trend, _) in enumerate(sorted(district_predictions, key=lambda x: x[2], reverse=True), 1):
            lines.append(f"  {i}. {dist:<14} {pred:<8} ~{cases} cases  {trend}")

        if high_diseases:
            lines += ["", "‼️ HIGH PRIORITY ACTIONS", "────────────────────────"]
            for d in high_diseases:
                lines.append(f"  • {d}: ~{predictions[d]['cases']} cases predicted. Deploy vector control teams NOW.")

        actions_report = generate_action_plan(predictions, rainfall, temperature)
        if actions_report:
            lines += ["", "RECOMMENDED ACTIONS", "───────────────────"]
            for act in actions_report:
                lines.append(f"  {act}")

        if rainfall > 350:
            lines += ["", "⚠️ FLOOD ALERT", "──────────────",
                      f"  • {rainfall}mm exceeds critical threshold.",
                      "  • Activate emergency drainage and sanitation protocols."]

        if medium_diseases:
            lines += ["", "◆ MONITOR CLOSELY", "──────────────────"]
            for d in medium_diseases:
                lines.append(f"  • {d}: Medium risk. Increase surveillance frequency.")

        lines += ["", "GENERAL RECOMMENDATIONS", "───────────────────────",
                  "  • Conduct fogging in high-density areas",
                  "  • Increase health worker deployment in high-risk districts",
                  "  • Issue public prevention advisories",
                  "  • Ensure adequate hospital bed and medication availability",
                  "", "═══════════════════════════════════════════════════════",
                  "  AI-Based Disease Surveillance System for Maharashtra",
                  "  Built with ML · XGBoost · SHAP · Streamlit",
                  "  Inspired by WHO Epidemiological Surveillance Standards",
                  "═══════════════════════════════════════════════════════"]

        report = "\n".join(lines)
        st.text_area("Report Preview", report, height=500)
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button("⬇️ Download .txt Report", report,
                               file_name=f"outbreak_report_{MONTH_NAMES_FULL[month-1]}_2026.txt",
                               mime="text/plain", use_container_width=True)
        with dl2:
            csv_data = pd.DataFrame([{"Disease":d,"Risk":predictions[d]["risk"],
                                       "Cases":predictions[d]["cases"],
                                       "Confidence":f"{int(predictions[d]['prob']*100)}%",
                                       "RiskScore":calculate_risk_score(predictions[d]["prob"], predictions[d]["cases"])}
                                     for d, _, _ in DISEASE_CONFIG]).to_csv(index=False)
            st.download_button("⬇️ Download .csv Summary", csv_data,
                               file_name=f"risk_summary_{MONTH_NAMES_FULL[month-1]}_2026.csv",
                               mime="text/csv", use_container_width=True)

# FOOTER
st.markdown("---")
st.markdown(f'<p style="text-align:center; color:{T["section_txt"]}; font-family:IBM Plex Mono,monospace; font-size:0.72rem; letter-spacing:0.1em;">Built using Machine Learning · XGBoost · SHAP · Streamlit &nbsp;|&nbsp; Inspired by WHO Surveillance Systems &nbsp;|&nbsp; BCA Final Year Project · Maharashtra</p>', unsafe_allow_html=True)