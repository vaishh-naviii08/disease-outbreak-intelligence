import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Page config
st.set_page_config(page_title="Disease Outbreak Predictor", page_icon="🦟", layout="wide")

# Title
st.title("🦟 Regional Disease Outbreak Predictor")
st.subheader("Maharashtra District Risk Forecasting System")

# Load and prepare data
@st.cache_data
def load_data():
    df = pd.read_csv("maharashtra_full.csv")
    df = df.sort_values(["district", "year", "month"]).reset_index(drop=True)
    df["rainfall_lag2"] = df.groupby("district")["rainfall_mm"].shift(2)
    df["cases_rolling3"] = df.groupby("district")["dengue_cases"].shift(1).rolling(3).mean()
    df["is_monsoon"] = df["month"].apply(lambda x: 1 if x in [6,7,8,9] else 0)
    df = df.dropna()
    df["risk_level"] = df["dengue_cases"].apply(
        lambda x: "High" if x >= 120 else ("Medium" if x >= 50 else "Low")
    )
    return df

df = load_data()

# Train model
@st.cache_resource
def train_model(df):
    features = ["rainfall_mm", "rainfall_lag2", "cases_rolling3", "is_monsoon", "month"]
    X = df[features]
    y = df["risk_level"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = train_model(df)
features = ["rainfall_mm", "rainfall_lag2", "cases_rolling3", "is_monsoon", "month"]

# Sidebar
st.sidebar.header("Select District")
district = st.sidebar.selectbox("District", df["district"].unique())

st.sidebar.header("Predict Risk for New Month")
rainfall = st.sidebar.slider("Rainfall (mm)", 0, 500, 200)
rainfall_lag = st.sidebar.slider("Rainfall 2 months ago (mm)", 0, 500, 100)
cases_avg = st.sidebar.slider("Avg cases last 3 months", 0, 200, 50)
month = st.sidebar.slider("Month", 1, 12, 7)

# Main content - two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Dengue Cases Over Time - {district}")
    district_data = df[df["district"] == district]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(district_data)), district_data["dengue_cases"], 
            color="red", marker="o", markersize=3)
    ax.set_xlabel("Months")
    ax.set_ylabel("Dengue Cases")
    ax.grid(True)
    st.pyplot(fig)

with col2:
    st.subheader("Current Risk Levels - All Districts")
    latest = df[df["year"] == df["year"].max()]
    latest = latest[latest["month"] == latest["month"].max()]
    
    for _, row in latest.iterrows():
        risk = row["risk_level"]
        if risk == "High":
            st.error(f"🔴 {row['district']} — HIGH RISK")
        elif risk == "Medium":
            st.warning(f"🟡 {row['district']} — MEDIUM RISK")
        else:
            st.success(f"🟢 {row['district']} — LOW RISK")

# Prediction section
st.subheader("Live Risk Prediction")
is_monsoon = 1 if month in [6, 7, 8, 9] else 0
input_data = pd.DataFrame([[rainfall, rainfall_lag, cases_avg, is_monsoon, month]], 
                           columns=features)
prediction = model.predict(input_data)[0]

if prediction == "High":
    st.error(f"🔴 Predicted Risk Level: HIGH — Immediate attention required!")
elif prediction == "Medium":
    st.warning(f"🟡 Predicted Risk Level: MEDIUM — Monitor closely")
else:
    st.success(f"🟢 Predicted Risk Level: LOW — Situation under control")