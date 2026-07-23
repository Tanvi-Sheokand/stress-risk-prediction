"""
app.py
------
Stress Risk Predictor - Streamlit Application
Major Project

Run with:
    streamlit run app.py

Requires model.pkl (from train_model.py) and stress_data.db (from
generate_data.py) to be present in the same folder.
"""

import sqlite3
import pickle
from datetime import datetime

import pandas as pd
import numpy as np
import streamlit as st

# ===========================================================
# Page config
# ===========================================================
st.set_page_config(
    page_title="Stress Risk Predictor",
    page_icon="🧠",
    layout="wide"
)

DB_PATH = "stress_data.db"
MODEL_PATH = "model.pkl"


# ===========================================================
# Cached loaders
# ===========================================================
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_survey_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM survey_data", conn)
    conn.close()
    return df


def get_prediction_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM predictions ORDER BY id DESC", conn
    )
    conn.close()
    return df


def log_prediction(row: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO predictions (
            timestamp, age, gender, sleep_hours, work_hours,
            physical_activity, social_interaction, screen_time,
            caffeine_intake, resting_heart_rate, financial_stress,
            work_life_balance, predicted_level, predicted_probability
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        row["timestamp"], row["age"], row["gender"], row["sleep_hours"],
        row["work_hours"], row["physical_activity"], row["social_interaction"],
        row["screen_time"], row["caffeine_intake"], row["resting_heart_rate"],
        row["financial_stress"], row["work_life_balance"],
        row["predicted_level"], row["predicted_probability"]
    ))
    conn.commit()
    conn.close()


artifact = load_model()
model = artifact["model"]
le = artifact["label_encoder"]
FEATURES = artifact["features"]
test_accuracy = artifact["test_accuracy"]
feature_importance = artifact["feature_importance"]

RISK_COLOR = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}


# ===========================================================
# Sidebar navigation
# ===========================================================
st.sidebar.title("🧠 Stress Risk Predictor")
page = st.sidebar.radio(
    "Navigate",
    ["Predict My Risk", "Dataset Insights", "Model Performance", "Prediction History"]
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Major Project — Python, Streamlit, scikit-learn & SQLite3.\n\n"
    f"Model test accuracy: **{test_accuracy*100:.1f}%**"
)


# ===========================================================
# PAGE 1: Predict My Risk
# ===========================================================
if page == "Predict My Risk":
    st.title("🧠 Stress Risk Predictor")
    st.write(
        "Fill in your lifestyle details below and get an instant, "
        "ML-powered stress risk assessment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 18, 60, 25)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        sleep_hours = st.slider("Average Sleep (hours/night)", 2.0, 10.0, 6.5, 0.5)
        work_hours = st.slider("Work Hours (per day)", 0.0, 16.0, 8.0, 0.5)

    with col2:
        physical_activity = st.slider("Physical Activity (hours/week)", 0.0, 14.0, 2.0, 0.5)
        social_interaction = st.slider("Social Interaction (hours/week)", 0.0, 25.0, 4.0, 0.5)
        screen_time = st.slider("Screen Time (hours/day)", 0.0, 16.0, 6.0, 0.5)
        caffeine_intake = st.slider("Caffeine Intake (cups/day)", 0, 10, 2)

    with col3:
        resting_heart_rate = st.slider("Resting Heart Rate (bpm)", 50, 120, 75)
        financial_stress = st.slider("Financial Stress (1=None, 5=Severe)", 1, 5, 2)
        work_life_balance = st.slider("Work-Life Balance (1=Poor, 5=Great)", 1, 5, 3)

    st.markdown("---")

    if st.button("🔍 Predict My Stress Risk", type="primary", use_container_width=True):
        gender_encoded = {"Male": 0, "Female": 1, "Other": 2}[gender]

        input_df = pd.DataFrame([{
            "age": age,
            "gender_encoded": gender_encoded,
            "sleep_hours": sleep_hours,
            "work_hours": work_hours,
            "physical_activity": physical_activity,
            "social_interaction": social_interaction,
            "screen_time": screen_time,
            "caffeine_intake": caffeine_intake,
            "resting_heart_rate": resting_heart_rate,
            "financial_stress": financial_stress,
            "work_life_balance": work_life_balance,
        }])[FEATURES]

        pred_encoded = model.predict(input_df)[0]
        pred_label = le.inverse_transform([pred_encoded])[0]
        probs = model.predict_proba(input_df)[0]
        prob_dict = dict(zip(le.classes_, probs))
        confidence = prob_dict[pred_label]

        color = RISK_COLOR[pred_label]

        st.markdown(
            f"""
            <div style="padding: 25px; border-radius: 12px; background-color:{color}22;
                        border: 2px solid {color}; text-align:center;">
                <h2 style="color:{color}; margin:0;">Predicted Stress Risk: {pred_label}</h2>
                <p style="font-size:18px; margin-top:8px;">Confidence: {confidence*100:.1f}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### Probability Breakdown")
        prob_df = pd.DataFrame({
            "Risk Level": list(prob_dict.keys()),
            "Probability": list(prob_dict.values())
        }).set_index("Risk Level")
        st.bar_chart(prob_df)

        # Simple personalized tips
        st.markdown("### 💡 Suggestions")
        tips = []
        if sleep_hours < 6:
            tips.append("Try to increase sleep closer to 7-8 hours per night.")
        if physical_activity < 2:
            tips.append("Aim for at least 2-3 hours of physical activity per week.")
        if screen_time > 8:
            tips.append("Consider reducing daily screen time; take regular breaks.")
        if work_life_balance <= 2:
            tips.append("Look for ways to improve work-life balance, like setting boundaries after work hours.")
        if financial_stress >= 4:
            tips.append("Financial stress is a major contributor — consider budgeting support or financial counseling.")
        if caffeine_intake > 4:
            tips.append("High caffeine intake can worsen anxiety and sleep quality; try cutting back gradually.")
        if not tips:
            tips.append("Your current lifestyle habits look well-balanced. Keep it up!")
        for t in tips:
            st.write(f"- {t}")

        st.info(
            "⚠️ This tool is for educational/demo purposes only and is **not** "
            "a medical diagnosis. Please consult a mental health professional "
            "for real concerns."
        )

        # Log into SQLite
        log_prediction({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "age": age, "gender": gender, "sleep_hours": sleep_hours,
            "work_hours": work_hours, "physical_activity": physical_activity,
            "social_interaction": social_interaction, "screen_time": screen_time,
            "caffeine_intake": caffeine_intake, "resting_heart_rate": resting_heart_rate,
            "financial_stress": financial_stress, "work_life_balance": work_life_balance,
            "predicted_level": pred_label, "predicted_probability": float(confidence)
        })
        st.cache_data.clear()


# ===========================================================
# PAGE 2: Dataset Insights
# ===========================================================
elif page == "Dataset Insights":
    st.title("📊 Dataset Insights")
    df = load_survey_data()

    st.write(f"The training dataset (stored in **SQLite3**, table `survey_data`) contains **{len(df)}** synthetic survey records.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(df))
    c2.metric("Features", len(FEATURES))
    c3.metric("Classes", df["stress_level"].nunique())

    st.markdown("### Stress Level Distribution")
    st.bar_chart(df["stress_level"].value_counts())

    st.markdown("### Feature Distributions by Stress Level")
    feature_to_plot = st.selectbox(
        "Choose a feature",
        ["sleep_hours", "work_hours", "physical_activity", "screen_time",
         "financial_stress", "work_life_balance", "resting_heart_rate", "caffeine_intake"]
    )
    chart_data = df.groupby("stress_level")[feature_to_plot].mean()
    st.bar_chart(chart_data)

    st.markdown("### Raw Data Sample (from SQLite)")
    st.dataframe(df.sample(10, random_state=1), use_container_width=True)


# ===========================================================
# PAGE 3: Model Performance
# ===========================================================
elif page == "Model Performance":
    st.title("📈 Model Performance")

    st.metric("Test Accuracy", f"{test_accuracy*100:.1f}%")

    st.markdown("### Feature Importance (Random Forest)")
    fi_df = pd.DataFrame({
        "Feature": list(feature_importance.keys()),
        "Importance": list(feature_importance.values())
    }).sort_values("Importance", ascending=False).set_index("Feature")
    st.bar_chart(fi_df)

    st.markdown("""
    **Model:** Random Forest Classifier (`scikit-learn`)
    **Target classes:** Low / Medium / High stress risk
    **Data source:** SQLite3 database (`stress_data.db`)

    The model was trained on an 80/20 train-test split with class balancing.
    Sleep hours, work hours, physical activity, resting heart rate and
    financial stress are the strongest predictors of stress risk in this
    dataset.
    """)


# ===========================================================
# PAGE 4: Prediction History
# ===========================================================
elif page == "Prediction History":
    st.title("🕘 Prediction History")
    st.write("Every prediction made through this app is logged to the `predictions` table in SQLite3.")

    hist = get_prediction_history()
    if hist.empty:
        st.info("No predictions logged yet. Go to 'Predict My Risk' to make your first prediction!")
    else:
        st.dataframe(hist, use_container_width=True)
        st.markdown("### Risk Level Trend Over Time")
        trend = hist["predicted_level"].value_counts()
        st.bar_chart(trend)

        if st.button("🗑️ Clear History"):
            conn = sqlite3.connect(DB_PATH)
            conn.execute("DELETE FROM predictions")
            conn.commit()
            conn.close()
            st.success("History cleared. Refresh the page to see the change.")
