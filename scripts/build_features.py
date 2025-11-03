# scripts/build_features.py
import os, json, ast, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

IN = "data/processed/master_final_balanced.csv"
OUT_DIR = "data/processed/features"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(IN)
print("Loaded", IN, "rows:", len(df))

# --- Parse skills safely ---
def parse_skills(x):
    try:
        if isinstance(x, str):
            lst = ast.literal_eval(x)
            if isinstance(lst, list):
                return [s.lower().strip() for s in lst if isinstance(s, str) and s.strip()]
        return []
    except:
        if pd.isna(x): return []
        parts = re.split(r'[;,/|\n]', str(x))
        return [p.strip().lower() for p in parts if p.strip()]

df['skills_parsed'] = df.get('skills_list_cleaned', df.get('skills_list', '')).apply(parse_skills)
df['skills_text'] = df['skills_parsed'].apply(lambda l: " ".join(l))

# --- 1) TF-IDF on skills ---
tfidf = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b[a-z0-9\+\#\-/]{1,40}\b', sublinear_tf=True)
X_tfidf = tfidf.fit_transform(df['skills_text'].fillna(""))
print("TF-IDF shape:", X_tfidf.shape)
joblib.dump(tfidf, os.path.join(OUT_DIR, "tfidf_skills.joblib"))

# --- 2) Reduce TF-IDF dimensionality (SVD) ---
n_components = 100
svd = TruncatedSVD(n_components=n_components, random_state=42)
X_svd = svd.fit_transform(X_tfidf)
print("SVD -> shape:", X_svd.shape)
joblib.dump(svd, os.path.join(OUT_DIR, "svd_tfidf.joblib"))

# --- 3) Categorical encoding (Industry, Job Status, Required Education) ---
cat_cols = [c for c in ["Industry", "Job Status", "Required Education"] if c in df.columns]
print("Categorical cols:", cat_cols)
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_cat = ohe.fit_transform(df[cat_cols].fillna("UNKNOWN"))
joblib.dump(ohe, os.path.join(OUT_DIR, "ohe_cats.joblib"))
print("OHE shape:", X_cat.shape)

# --- 4) Numeric features ---
num_cols = [c for c in [
    "Median Salary (USD)",
    "Automation Risk (%)",
    "Remote Work Ratio (%)",
    "Experience Required (Years)",
    "Job Openings (2024)",
    "Projected Openings (2030)"
] if c in df.columns]

print("Numeric cols:", num_cols)

# Compute derived feature: openings growth
if "Job Openings (2024)" in df.columns and "Projected Openings (2030)" in df.columns:
    df['openings_growth'] = pd.to_numeric(df["Projected Openings (2030)"], errors='coerce').fillna(0) - \
                             pd.to_numeric(df["Job Openings (2024)"], errors='coerce').fillna(0)
    num_cols.append('openings_growth')

X_num = df[num_cols].apply(pd.to_numeric, errors='coerce').fillna(0).values
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler_num.joblib"))
print("Numeric shape:", X_num_scaled.shape)

# --- 5) Combine features ---
X_combined = np.hstack([X_svd, X_cat, X_num_scaled])
print("Combined feature matrix shape:", X_combined.shape)

# --- 6) Target mapping ---
label_map = {"Low": 0, "Moderate": 1, "Medium": 1, "High": 2}
y = df["AI Impact Level"].map(label_map).fillna(-1).astype(int).values

# --- 7) Save all artifacts ---
np.save(os.path.join(OUT_DIR, "X_full.npy"), X_combined.astype(np.float32))
np.save(os.path.join(OUT_DIR, "y_full.npy"), y.astype(np.int16))
np.save(os.path.join(OUT_DIR, "combined_features.npy"), X_combined.astype(np.float32))  # Added line

df[["job_title", "AI Impact Level"]].to_csv(os.path.join(OUT_DIR, "jobs_and_labels.csv"), index=False)

with open(os.path.join(OUT_DIR, "feature_info.json"), "w", encoding="utf-8") as f:
    json.dump({
        "tfidf_features": tfidf.get_feature_names_out().tolist()[:50],
        "svd_components": n_components,
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols
    }, f, ensure_ascii=False, indent=2)

print("✅ Saved features in", OUT_DIR)
print("✅ Also saved combined_features.npy for downstream use.")
