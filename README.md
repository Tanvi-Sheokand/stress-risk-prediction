# 🧠 Stress Risk Predictor — Major Project

A machine-learning powered **Stress Risk Prediction System** built with:
- **Python** — data generation, ML model
- **Streamlit** — interactive web app (no HTML/CSS/JS written manually)
- **SQLite3** — stores the training dataset AND every prediction the app makes
- **scikit-learn** — Random Forest classifier

---

## 📁 Project Structure

```
stress_predictor/
├── generate_data.py     # Creates synthetic dataset -> stores in stress_data.db (SQLite3)
├── train_model.py        # Trains RandomForestClassifier from SQLite data -> model.pkl
├── app.py                 # Streamlit web application (main entry point)
├── requirements.txt
└── README.md
```

Two files are generated automatically the first time you run the setup steps:
- `stress_data.db` — SQLite3 database (created by `generate_data.py`)
- `model.pkl` — trained model + label encoder + metadata (created by `train_model.py`)

---

## ⚙️ Setup & Run Instructions

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the dataset (creates the SQLite3 database)
```bash
python generate_data.py
```
This creates `stress_data.db` with:
- `survey_data` table — 3,000 synthetic lifestyle/stress survey records
- `predictions` table — empty table that logs every prediction made in the app

### 3. Train the model
```bash
python train_model.py
```
This reads from `stress_data.db`, trains a Random Forest model, prints
accuracy/classification report, and saves `model.pkl`.

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```
Your browser will open automatically at `http://localhost:8501`.

---

## 🧩 How It Works

1. **Dataset**: Synthetic but realistically-correlated data is generated
   for features like sleep hours, work hours, physical activity, screen
   time, caffeine intake, resting heart rate, financial stress, and
   work-life balance. A latent "stress score" is computed from a
   weighted combination of these + noise, then bucketed into
   **Low / Medium / High** stress risk using quantile cutoffs (keeps
   classes balanced).

2. **Storage**: All data lives in SQLite3 (`stress_data.db`), not CSV —
   this satisfies the "use SQLite3 for the dataset" requirement and
   makes the project easy to extend (e.g. add a real survey-collection
   feature later).

3. **Model**: A `RandomForestClassifier` (scikit-learn) is trained on an
   80/20 split with `class_weight="balanced"`. Feature importances are
   saved alongside the model so the app can visualize what drives
   stress risk.

4. **App (Streamlit)**: 4 pages, all in pure Python:
   - **Predict My Risk** — sliders/inputs for lifestyle factors, real-time
     prediction with confidence %, probability chart, and personalized
     tips. Each prediction is written back into the `predictions` table
     in SQLite.
   - **Dataset Insights** — class distribution, feature distributions by
     stress level, sample of raw data pulled live from SQLite.
   - **Model Performance** — test accuracy and feature importance chart.
   - **Prediction History** — every prediction ever made through the app,
     read live from the SQLite `predictions` table, with an option to
     clear history.

---

## 📝 Notes for Viva / Submission

- No HTML, CSS, or JavaScript was hand-written — the entire UI is built
  using native Streamlit widgets (sliders, selectboxes, charts, tabs).
- No Java is used anywhere in the stack.
- The dataset is intentionally **synthetic** (for privacy/ethics reasons
  real stress-diagnosis data is sensitive); the relationships between
  features and stress level are grounded in well-known stress research
  (sleep deprivation, overwork, low activity, poor work-life balance,
  and financial pressure are established stress contributors).
- This tool is a **demo/educational project**, not a clinical diagnostic
  tool — the app includes a disclaimer to this effect.

## 🔧 Possible Extensions (for viva bonus points)
- Swap synthetic data for a real anonymized dataset (e.g. Kaggle's
  "Stress and Mental Health" datasets) if permitted.
- Add user authentication so `predictions` history is per-user.
- Deploy on Streamlit Community Cloud for a live demo link.
- Add SHAP-based explainability for individual predictions.
