# scripts/compute_ars.py

"""
Compute AI Risk Score (ARS) and Adjusted Risk Score (ARS_adj)
for the latest dataset: updated_whole_dataset.csv
"""

import pandas as pd
import numpy as np
import os

# =========================
# CONFIG
# =========================
INPUT = "data/processed/updated_whole_dataset.csv"
OUTPUT = "data/processed/updated_whole_dataset_with_ars.csv"
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

# =========================
# 1️⃣ Load Dataset
# =========================
print(f"📘 Loading dataset from {INPUT} ...")
df = pd.read_csv(INPUT)
print(f"✅ Loaded {len(df)} rows")

# =========================
# 2️⃣ Ensure Required Columns Exist
# =========================
numeric_candidates = [
    "Median Salary (USD)",
    "Automation Risk (%)",
    "Remote Work Ratio (%)",
    "Experience Required (Years)",
    "Job Openings (2024)",
    "Projected Openings (2030)"
]

available_cols = [c for c in numeric_candidates if c in df.columns]
if len(available_cols) < 3:
    raise ValueError(f"❌ Insufficient numeric features found. Available: {available_cols}")

print(f"📊 Using numeric columns: {available_cols}")
df[available_cols] = df[available_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

# =========================
# 3️⃣ Normalize Features (0–1)
# =========================
for c in available_cols:
    df[c + "_norm"] = (df[c] - df[c].min()) / (df[c].max() - df[c].min() + 1e-8)

# =========================
# 4️⃣ Compute AI Risk Score (ARS)
# =========================
# Dynamic weighting based on available columns
weights = {
    "Median Salary (USD)_norm": 0.15,
    "Automation Risk (%)_norm": 0.4,
    "Remote Work Ratio (%)_norm": 0.1,
    "Experience Required (Years)_norm": 0.1,
    "Job Openings (2024)_norm": 0.15,
    "Projected Openings (2030)_norm": 0.1
}

# Use only available weights
weights = {k: v for k, v in weights.items() if k in df.columns}
total_w = sum(weights.values())
weights = {k: v / total_w for k, v in weights.items()}  # normalize weights to sum=1

ars = np.zeros(len(df))
for col, w in weights.items():
    if "Salary" in col or "Remote" in col or "Experience" in col or "Job Openings" in col:
        ars += w * (1 - df[col])  # inverse relationship
    else:
        ars += w * df[col]        # direct risk (e.g. Automation Risk)
df["ARS"] = ars

print("✅ Computed AI Risk Score (ARS)")

# =========================
# 5️⃣ Compute Adaptability Index
# =========================
df["AdaptabilityIndex"] = (1 - df.get("Automation Risk (%)_norm", 0))
if "Required Education" in df.columns:
    df["AdaptabilityIndex"] += 0.1  # small education bonus
df["AdaptabilityIndex"] = np.clip(df["AdaptabilityIndex"], 0, 1)

# =========================
# 6️⃣ Adjusted ARS
# =========================
alpha, beta = 0.8, 0.2
df["ARS_adj"] = alpha * df["ARS"] - beta * df["AdaptabilityIndex"]

# =========================
# 7️⃣ Convert to AI Impact Level
# =========================
bins = [df["ARS_adj"].min(), 0.33, 0.66, df["ARS_adj"].max()]
labels = ["Low", "Moderate", "High"]
df["AI Impact Level"] = pd.cut(df["ARS_adj"], bins=bins, labels=labels, include_lowest=True)

# =========================
# 8️⃣ Save Results
# =========================
df.to_csv(OUTPUT, index=False)
print(f"💾 Saved enriched dataset → {OUTPUT}")

# Preview
print(df[["job_title", "ARS", "AdaptabilityIndex", "ARS_adj", "AI Impact Level"]].head())
print("\n✅ ARS computation complete!")
