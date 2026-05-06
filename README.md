[README (1).md](https://github.com/user-attachments/files/27435024/README.1.md)
# 🦟 Disease Outbreak Intelligence System
### AI-Based Multi-Disease Surveillance for Maharashtra

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square&logo=streamlit)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 📌 About the Project

The **Disease Outbreak Intelligence System** is an AI-powered public health surveillance application built for the state of Maharashtra, India. It predicts the risk of **Dengue, Malaria, and Leptospirosis** outbreaks at the district level using machine learning models trained on historical climate and disease data.

This system is designed to assist public health officers, epidemiologists, and government agencies in making data-driven decisions during monsoon and flood seasons.

---

## 👩‍💻 Project Details

| Field | Details |
|---|---|
| **Student Name** | Vaishnavi Sachin Sonawane |
| **University** | Amity University Online |
| **Program** | Bachelor of Computer Applications (BCA) |
| **Semester** | 6th Semester |
| **Project Guide** | Sanghani Chetankumar Ramjibhai |
| **Academic Year** | 2025–2026 |

---

## ✨ Features

- 🤖 **Ensemble ML Model** — Random Forest + XGBoost Voting Classifier
- 📊 **Risk Prediction** — High / Medium / Low risk classification for 3 diseases
- 🗺 **Interactive Risk Map** — District-level geo visualization with spread vectors
- 📈 **12-Month Forecast** — Monthly case prediction across the year
- ⚡ **Early Warning System** — Pre-outbreak signal detection
- 🧠 **SHAP Explainability** — Feature importance and model transparency
- 🩺 **Symptom Checker** — AI-assisted disease triage tool
- 📋 **Report Generator** — Downloadable .txt and .csv outbreak reports
- 🌤 **Live Weather Integration** — Real-time data via OpenWeatherMap API
- 🌗 **Dark / Light Theme** — Toggle between themes

---

## 🦠 Diseases Covered

| Disease | Vector | Peak Season |
|---|---|---|
| 🦟 Dengue | Aedes Mosquito | Monsoon (Jun–Sep) |
| 🩸 Malaria | Anopheles Mosquito | Monsoon (Jun–Sep) |
| 🌊 Leptospirosis | Floodwater / Rodents | Flood months (Jul–Aug) |

---

## 🛠 Technologies Used

| Category | Tools |
|---|---|
| **Frontend** | Streamlit |
| **ML Models** | Scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Visualization** | Plotly, Matplotlib |
| **Data Processing** | Pandas, NumPy |
| **Weather API** | OpenWeatherMap |
| **Language** | Python 3.10+ |

---

## 📁 Project Structure

```
disease-outbreak-intelligence/
│
├── app.py                          # Main Streamlit application
├── maharashtra_multidisease.csv    # Historical disease & climate dataset
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## ⚙️ How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/vaishh-naviii08/disease-outbreak-intelligence.git
cd disease-outbreak-intelligence
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the application**
```bash
streamlit run app.py
```

**4. Open in browser**
```
http://localhost:8501
```

---

## 📦 Requirements

```
streamlit
pandas
numpy
matplotlib
plotly
scikit-learn
xgboost
shap
requests
```

---

## 📊 Model Performance

| Disease | Accuracy | Algorithm |
|---|---|---|
| Dengue | ~90%+ | RF + XGBoost Ensemble |
| Malaria | ~90%+ | RF + XGBoost Ensemble |
| Leptospirosis | ~90%+ | RF + XGBoost Ensemble |

---

## 🗺 Districts Covered

Aurangabad · Pune · Nagpur · Nashik · Solapur · Kolhapur

---

## 🌐 Live Demo

> Coming soon via Streamlit Cloud

---

## 📜 Inspiration

This project is inspired by **WHO Epidemiological Surveillance Standards** and aims to bring AI-powered tools to grassroots public health decision-making in India.

---

## 📄 License

This project is built for academic purposes under Amity University Online.

---

<p align="center">
  Built with ❤️ by <strong>Vaishnavi Sachin Sonawane</strong> | BCA 6th Semester | Amity University Online
</p>
