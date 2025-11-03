# scripts/feature_importance.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# --- Load model and metadata ---
MODEL_PATH = "models/rf_model.joblib"
FEATURE_INFO_PATH = "data/processed/features/feature_info.json"
FEATURES_PATH = "data/processed/features_with_titles/combined_features_titles.npy"

print("Loading model and metadata...")
rf = joblib.load(MODEL_PATH)

with open(FEATURE_INFO_PATH, "r", encoding="utf-8") as f:
    info = json.load(f)

X = np.load(FEATURES_PATH)
print(f"Feature matrix shape: {X.shape}")

# --- Build feature name list ---
tfidf_feats = [f"tfidf_{w}" for w in info.get("tfidf_features", [])]
cat_feats = [f"cat_{c}" for c in info.get("categorical_columns", [])]
num_feats = info.get("numeric_columns", [])
title_feats = [f"title_component_{i}" for i in range(50)]  # from job title TF-IDF

feature_names = tfidf_feats[:100] + cat_feats + num_feats + title_feats
expected_len = len(feature_names)

# If feature count mismatched, pad with generic names
if len(feature_names) < X.shape[1]:
    diff = X.shape[1] - len(feature_names)
    feature_names += [f"unknown_feature_{i}" for i in range(diff)]

print(f"Total feature names (after fix): {len(feature_names)}")

# --- Feature importance ---
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
top_n = min(20, len(importances))

top_features = [(feature_names[i], importances[i]) for i in indices[:top_n]]

# --- Plot ---
plt.figure(figsize=(10, 6))
plt.barh([f[0] for f in reversed(top_features)], [f[1] for f in reversed(top_features)], color="skyblue")
plt.xlabel("Importance Score")
plt.title("Top Important Features in Random Forest")
plt.tight_layout()

os.makedirs("reports/plots", exist_ok=True)
plt.savefig("reports/plots/feature_importance_rf.png")
plt.show()

# --- Save CSV ---
pd.DataFrame(top_features, columns=["Feature", "Importance"]).to_csv(
    "reports/top_feature_importances.csv", index=False
)

print("\n✅ Saved:")
print("   ➤ reports/plots/feature_importance_rf.png")
print("   ➤ reports/top_feature_importances.csv")
