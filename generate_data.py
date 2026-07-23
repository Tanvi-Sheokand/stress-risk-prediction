"""
generate_data.py
-----------------
Generates a realistic synthetic dataset for the Stress Risk Predictor
project and stores it inside a SQLite3 database (stress_data.db).

Run this file once before train_model.py.
"""

import sqlite3
import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000  # number of synthetic survey records

# ---------------------------------------------------------
# 1. Generate synthetic lifestyle / physiological features
# ---------------------------------------------------------
age = np.random.randint(18, 60, N)
gender = np.random.choice(["Male", "Female", "Other"], N, p=[0.48, 0.48, 0.04])
sleep_hours = np.round(np.random.normal(6.5, 1.4, N), 1).clip(2, 10)
work_hours = np.round(np.random.normal(8.5, 2.2, N), 1).clip(0, 16)
physical_activity = np.round(np.random.exponential(2.5, N), 1).clip(0, 14)   # hrs/week
social_interaction = np.round(np.random.exponential(4, N), 1).clip(0, 25)    # hrs/week
screen_time = np.round(np.random.normal(6, 2.2, N), 1).clip(0, 16)           # hrs/day
caffeine_intake = np.random.poisson(2.2, N).clip(0, 10)                      # cups/day
resting_heart_rate = np.round(np.random.normal(75, 10, N), 0).clip(50, 120)
financial_stress = np.random.randint(1, 6, N)      # 1 (none) - 5 (severe)
work_life_balance = np.random.randint(1, 6, N)     # 1 (poor) - 5 (great)

# ---------------------------------------------------------
# 2. Build a latent "stress score" from realistic relationships
#    (this is what makes the dataset learnable, not pure noise)
# ---------------------------------------------------------
stress_score = (
    (8 - sleep_hours) * 3.2
    + (work_hours - 8) * 1.8
    - physical_activity * 1.5
    - social_interaction * 0.8
    + screen_time * 1.1
    + caffeine_intake * 0.9
    + (resting_heart_rate - 70) * 0.35
    + financial_stress * 3.0
    - work_life_balance * 2.6
    + np.random.normal(0, 6, N)   # random noise
)

# Normalize to 0-100 scale
stress_score = (stress_score - stress_score.min()) / (stress_score.max() - stress_score.min()) * 100

# Use quantile-based cutoffs so the three classes stay reasonably balanced
q1, q2 = np.quantile(stress_score, [0.33, 0.66])

def bucket(score):
    if score < q1:
        return "Low"
    elif score < q2:
        return "Medium"
    else:
        return "High"

stress_level = np.array([bucket(s) for s in stress_score])

# ---------------------------------------------------------
# 3. Assemble DataFrame
# ---------------------------------------------------------
df = pd.DataFrame({
    "age": age,
    "gender": gender,
    "sleep_hours": sleep_hours,
    "work_hours": work_hours,
    "physical_activity": physical_activity,
    "social_interaction": social_interaction,
    "screen_time": screen_time,
    "caffeine_intake": caffeine_intake,
    "resting_heart_rate": resting_heart_rate,
    "financial_stress": financial_stress,
    "work_life_balance": work_life_balance,
    "stress_score": np.round(stress_score, 2),
    "stress_level": stress_level
})

print("Class balance:\n", df["stress_level"].value_counts())

# ---------------------------------------------------------
# 4. Store in SQLite3
# ---------------------------------------------------------
conn = sqlite3.connect("stress_data.db")
df.to_sql("survey_data", conn, if_exists="replace", index=False)

# Table to log every prediction the Streamlit app makes later
conn.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    age INTEGER,
    gender TEXT,
    sleep_hours REAL,
    work_hours REAL,
    physical_activity REAL,
    social_interaction REAL,
    screen_time REAL,
    caffeine_intake INTEGER,
    resting_heart_rate REAL,
    financial_stress INTEGER,
    work_life_balance INTEGER,
    predicted_level TEXT,
    predicted_probability REAL
)
""")
conn.commit()
conn.close()

print(f"\nSaved {len(df)} rows to stress_data.db -> table 'survey_data'")
print("Created empty 'predictions' table for the Streamlit app to log user history.")
