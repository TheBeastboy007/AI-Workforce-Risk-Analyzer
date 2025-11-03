import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from joblib import dump

# ========================
# CONFIG
# ========================
INPUT_PATH = "data/processed/master_final_balanced.csv"
OUTPUT_FEATURE_PATH = "data/processed/features_with_titles"
os.makedirs(OUTPUT_FEATURE_PATH, exist_ok=True)

print(f"Loading {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)
print(f"Rows: {len(df)}")

# ========================
# STEP 1 — Clean job_title
# ========================
df['job_title'] = df['job_title'].fillna("").astype(str).str.lower().str.replace(r'[^a-z0-9 ]', ' ', regex=True)

# ========================
# STEP 2 — TF-IDF on job titles
# ========================
print("\nBuilding TF-IDF features from job titles...")
tfidf_title = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
X_title_tfidf = tfidf_title.fit_transform(df['job_title'])
print(f"TF-IDF title shape: {X_title_tfidf.shape}")

# Reduce dimensionality (optional, keeps top patterns)
svd_title = TruncatedSVD(n_components=50, random_state=42)
X_title_svd = svd_title.fit_transform(X_title_tfidf)
print(f"SVD reduced title features shape: {X_title_svd.shape}")

# ========================
# STEP 3 — Load existing features
# ========================
print("\nLoading existing skill-based feature matrix...")
skill_features_path = "data/processed/features/combined_features.npy"
if not os.path.exists(skill_features_path):
    raise FileNotFoundError("⚠️ Combined features not found! Please run build_features.py first.")
X_skills = np.load(skill_features_path)
print(f"Existing skill feature shape: {X_skills.shape}")

# ========================
# STEP 4 — Combine skill + title features
# ========================
X_combined = np.hstack([X_skills, X_title_svd])
print(f"New combined feature shape: {X_combined.shape}")

# ========================
# STEP 5 — Save combined features and transformers
# ========================
np.save(f"{OUTPUT_FEATURE_PATH}/combined_features_titles.npy", X_combined)
dump(tfidf_title, f"{OUTPUT_FEATURE_PATH}/tfidf_title.joblib")
dump(svd_title, f"{OUTPUT_FEATURE_PATH}/svd_title.joblib")

print("\n✅ Saved new combined feature matrix with job title info:")
print(f"   ➤ {OUTPUT_FEATURE_PATH}/combined_features_titles.npy")
print(f"   ➤ TF-IDF + SVD transformers saved.")
