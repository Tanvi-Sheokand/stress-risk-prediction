"""
train_model.py
---------------
Reads the survey_data table from stress_data.db (SQLite3), trains a
RandomForestClassifier to predict stress_level (Low / Medium / High),
evaluates it, and saves the trained model + label encoder + feature
list to disk (model.pkl) for the Streamlit app to load.

Run this file after generate_data.py.
"""

import sqlite3
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ---------------------------------------------------------
# 1. Load data from SQLite3
# ---------------------------------------------------------
conn = sqlite3.connect("stress_data.db")
df = pd.read_sql_query("SELECT * FROM survey_data", conn)
conn.close()

print(f"Loaded {len(df)} rows from SQLite database.")

# ---------------------------------------------------------
# 2. Prepare features / target
# ---------------------------------------------------------
df["gender_encoded"] = df["gender"].map({"Male": 0, "Female": 1, "Other": 2})

FEATURES = [
    "age", "gender_encoded", "sleep_hours", "work_hours",
    "physical_activity", "social_interaction", "screen_time",
    "caffeine_intake", "resting_heart_rate", "financial_stress",
    "work_life_balance"
]
TARGET = "stress_level"

X = df[FEATURES]
y = df[TARGET]

le = LabelEncoder()
y_encoded = le.fit_transform(y)   # Low=?, Medium=?, High=? (alphabetical by default)
print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ---------------------------------------------------------
# 3. Train model
# ---------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=3,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importance
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nFeature Importances:")
print(importance)

# ---------------------------------------------------------
# 5. Save model + metadata
# ---------------------------------------------------------
artifact = {
    "model": model,
    "label_encoder": le,
    "features": FEATURES,
    "test_accuracy": acc,
    "feature_importance": importance.to_dict()
}

with open("model.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("\nSaved trained model to model.pkl")
