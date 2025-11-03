# scripts/show_feature_importance.py
import joblib, json, numpy as np
hgb = joblib.load("models/hgb_model.joblib")
svd = joblib.load("data/processed/features/svd_tfidf.joblib")
tfidf = joblib.load("data/processed/features/tfidf_skills.joblib")

# For tree ensemble (HistGradientBoosting), use feature_importances_
fi = hgb.feature_importances_  # length = svd + cat_ohe + num
print("Top 30 feature importances (index, importance):")
top_idx = np.argsort(fi)[-30:][::-1]
print(top_idx, fi[top_idx])

# If top indices fall inside the SVD portion, we can inspect which TF-IDF terms contribute to that SVD component:
with open("data/processed/features/feature_info.json","r",encoding="utf-8") as f:
    info = json.load(f)
print(info)
