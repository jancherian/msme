"""
train_model.py — Phase 2
Trains a Random Forest classifier to predict MSME Growth_Category.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "msme_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. Load data ────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows from {DATA_PATH}\n")

# ── 2. Feature & target columns ─────────────────────────────────────────────
FEATURE_COLS = [
    "Years_of_Operation",
    "Annual_Revenue",
    "Revenue_Growth_Rate",
    "Profit_Margin",
    "Debt_Outstanding",
    "Loan_to_Revenue_Ratio",
    "Number_of_Employees",
    "Capacity_Utilization",
    "Export_Percentage",
    "Technology_Level",
    "GST_Compliance_Score",
    "Inspection_Score",
    "Documentation_Readiness_Score",
]

TARGET_COL = "Growth_Category"

# ── 3. Encode target: High=2, Moderate=1, Low=0 ─────────────────────────────
label_map = {"Low": 0, "Moderate": 1, "High": 2}
label_map_inv = {v: k for k, v in label_map.items()}

X = df[FEATURE_COLS]
y = df[TARGET_COL].map(label_map)

# ── 4. Train / test split (80 / 20) ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# ── 5. Train RandomForestClassifier ─────────────────────────────────────────
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# ── 6. Evaluate ─────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}  ({sum(y_pred == y_test)}/{len(y_test)} correct)\n")

# ── 7. Feature importance (top 5) ───────────────────────────────────────────
importances = clf.feature_importances_
feat_imp = (
    pd.DataFrame({"Feature": FEATURE_COLS, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)

print("Top 5 Most Important Features")
print("─" * 40)
for i, row in feat_imp.head(5).iterrows():
    print(f"  {i+1}. {row['Feature']:<35s} {row['Importance']:.4f}")
print()


# ── 8. Prediction helper ────────────────────────────────────────────────────
def predict_growth(msme_dict: dict) -> tuple[str, float]:
    """
    Predict Growth_Category label and a Growth_Score (0-100).

    Parameters
    ----------
    msme_dict : dict
        Dictionary containing values for all feature columns.

    Returns
    -------
    (label, growth_score) : tuple[str, float]
        label        – 'High', 'Moderate', or 'Low'
        growth_score – 0-100 composite score
                       = P(High) * 100  +  P(Moderate) * 50
    """
    row = pd.DataFrame([msme_dict])[FEATURE_COLS]
    pred_label_num = clf.predict(row)[0]
    proba = clf.predict_proba(row)[0]  # [P(Low), P(Moderate), P(High)]

    growth_score = round(proba[2] * 100 + proba[1] * 50, 2)
    label = label_map_inv[pred_label_num]
    return label, growth_score


# ── 9. Save model & feature columns ─────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, "growth_model.pkl")
cols_path = os.path.join(MODEL_DIR, "feature_columns.pkl")

joblib.dump(clf, model_path)
joblib.dump(FEATURE_COLS, cols_path)

print(f"Model saved  → {model_path}")
print(f"Columns saved → {cols_path}")
print("\n✅ Model saved successfully!")
