# scripts/train_models_with_titles.py
import os, joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

# === Paths ===
FEATURE_DIR = "data/processed/features_with_titles"
BASE_DIR = "data/processed/features"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# === Load features and labels ===
X = np.load(os.path.join(FEATURE_DIR, "combined_features_titles.npy"))
y = np.load(os.path.join(BASE_DIR, "y_full.npy"))
print(f"Loaded feature matrix: {X.shape}, labels: {y.shape}")

# === Train/Test split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train size: {len(y_train)}, Test size: {len(y_test)}")

# === Helper function for evaluation ===
def evaluate_model(name, model, X_test, y_test):
    preds = model.predict(X_test)
    print(f"\n{name} report:")
    print(classification_report(y_test, preds, target_names=["Low","Moderate","High"]))
    print("Confusion:\n", confusion_matrix(y_test, preds))
    return preds

# === Model 1: Random Forest ===
rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
evaluate_model("RandomForest", rf, X_test, y_test)
joblib.dump(rf, os.path.join(MODEL_DIR, "rf_with_titles.joblib"))

# === Model 2: HistGradientBoosting ===
hgb = HistGradientBoostingClassifier(max_depth=12, learning_rate=0.08, random_state=42)
hgb.fit(X_train, y_train)
evaluate_model("HistGradientBoosting", hgb, X_test, y_test)
joblib.dump(hgb, os.path.join(MODEL_DIR, "hgb_with_titles.joblib"))

# === Model 3: XGBoost ===
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=10,
    random_state=42,
    eval_metric='mlogloss',
    subsample=0.8,
    colsample_bytree=0.8
)
xgb.fit(X_train, y_train)
evaluate_model("XGBoost", xgb, X_test, y_test)
joblib.dump(xgb, os.path.join(MODEL_DIR, "xgb_with_titles.joblib"))

print("\n✅ Saved all improved models in:", MODEL_DIR)
