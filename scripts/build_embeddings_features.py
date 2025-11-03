# scripts/build_embeddings_features.py (Enhanced version)
import os
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =========================
# CONFIG
# =========================
IN = "data/processed/updated_whole_dataset.csv"
OUT_DIR = "data/processed/embeddings_features"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"📘 Loading dataset from {IN} ...")
df = pd.read_csv(IN)
print(f"✅ Rows: {len(df)}")

# =========================
# 1️⃣ Load Transformer Model
# =========================
print("\n🚀 Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# =========================
# 2️⃣ Parse skills column (handle string representation of list)
# =========================
import ast
def parse_skills(skills_str):
    """Parse skills from string representation of list"""
    if pd.isna(skills_str):
        return ""
    try:
        # Try to evaluate as Python list
        skills_list = ast.literal_eval(str(skills_str))
        if isinstance(skills_list, list):
            return ", ".join([str(s).strip() for s in skills_list if s])
        return str(skills_str)
    except (ValueError, SyntaxError):
        # If it's not a valid list, return as is
        return str(skills_str)

# Parse skills column
df['skills_parsed'] = df['skills'].apply(parse_skills)

# =========================
# 3️⃣ Combine textual columns (richer text context)
# =========================
def combine_text(row):
    job = str(row.get("job_title", "")).strip()
    skills = str(row.get("skills_parsed", row.get("skills", ""))).strip()
    edu = str(row.get("Required Education", "")).strip()
    industry = str(row.get("Industry", "")).strip()
    status = str(row.get("Job Status", "")).strip()
    
    # Build text representation
    parts = [f"Job: {job}"]
    if skills and skills.lower() != "nan":
        parts.append(f"Skills: {skills}")
    if edu and edu.lower() != "nan":
        parts.append(f"Education: {edu}")
    if industry and industry.lower() != "nan":
        parts.append(f"Industry: {industry}")
    if status and status.lower() != "nan":
        parts.append(f"Status: {status}")
    
    return ". ".join(parts)

df["text_for_embedding"] = df.apply(combine_text, axis=1)

# =========================
# 4️⃣ Generate mean + max Embeddings
# =========================
print("\n🧠 Encoding text into embeddings (mean + max pooling)...")
emb_list = model.encode(
    df["text_for_embedding"].tolist(),
    show_progress_bar=True,
    batch_size=64,
    convert_to_numpy=True
)

# Mean pooling
emb_mean = emb_list
# Max pooling (approx via abs + max)
emb_max = np.abs(emb_list)

# Combine mean and max
embeddings = np.hstack([emb_mean, emb_max])
print("✅ Embeddings shape (mean+max):", embeddings.shape)

# =========================
# 5️⃣ Add Categorical + Numeric Features
# =========================
cat_cols = [c for c in ["Industry", "Job Status", "Required Education"] if c in df.columns]
print("📊 Categorical columns:", cat_cols)
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_cat = ohe.fit_transform(df[cat_cols].fillna("UNKNOWN"))
joblib.dump(ohe, os.path.join(OUT_DIR, "ohe.joblib"))
print("✅ OHE shape:", X_cat.shape)

num_cols = [c for c in [
    "Median Salary (USD)",
    "Automation Risk (%)",
    "Remote Work Ratio (%)",
    "Experience Required (Years)",
    "Job Openings (2024)",
    "Projected Openings (2030)"
] if c in df.columns]
print("📈 Numeric columns:", num_cols)
X_num = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(X_num)
joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.joblib"))
print("✅ Numeric shape:", X_num_scaled.shape)

# =========================
# 6️⃣ Combine all features
# =========================
X = np.hstack([embeddings, X_cat, X_num_scaled])
print("🔗 Final combined feature shape:", X.shape)

# Map labels
label_map = {"Low": 0, "Moderate": 1, "Medium": 1, "High": 2}
y = df["AI Impact Level"].map(label_map).fillna(-1).astype(int).values

# =========================
# 7️⃣ Save Everything
# =========================
np.save(os.path.join(OUT_DIR, "X_embeddings.npy"), X.astype(np.float32))
np.save(os.path.join(OUT_DIR, "y_embeddings.npy"), y.astype(np.int16))
df[["job_title", "AI Impact Level"]].to_csv(os.path.join(OUT_DIR, "jobs_labels.csv"), index=False)
joblib.dump(model, os.path.join(OUT_DIR, "text_encoder.joblib"))

print("\n✅ Enhanced embedding-based features saved in:", OUT_DIR)
print("   → Richer text context + mean/max embeddings included.")
