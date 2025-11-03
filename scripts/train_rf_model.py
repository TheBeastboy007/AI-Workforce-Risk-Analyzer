# scripts/train_rf_model.py
import pandas as pd
import numpy as np
import ast, re, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from collections import Counter

# --------------------------
# Step 1: Load dataset
# --------------------------
IN = "data/processed/master_final_cleaned_skills_fixed.csv"
df = pd.read_csv(IN)

print("Loaded dataset:", IN)
print("Rows:", len(df))

# --------------------------
# Step 2: Clean & parse skills
# --------------------------
def parse_skills(x):
    try:
        if isinstance(x, str):
            lst = ast.literal_eval(x)
            if isinstance(lst, list):
                return [s.lower().strip() for s in lst if s and isinstance(s,str)]
        return []
    except:
        return []

df["skills_parsed"] = df["skills_list_cleaned"].apply(parse_skills)

# Build vocab of top 500 skills
counter = Counter()
for skills in df["skills_parsed"]:
    counter.update(skills)
vocab = [s for s, c in counter.most_common(500)]
vocab_index = {s:i for i,s in enumerate(vocab)}

# Convert skills to multihot
def to_multihot(skills):
    vec = np.zeros(len(vocab), dtype=int)
    for s in skills:
        if s in vocab_index:
            vec[vocab_index[s]] = 1
    return vec

X_skills = np.vstack(df["skills_parsed"].apply(to_multihot))

# --------------------------
# Step 3: Add numeric features
# --------------------------
num_features = []

if "Automation Risk (%)" in df.columns:
    num_features.append(df["Automation Risk (%)"].fillna(0).astype(float).values.reshape(-1,1))

if "Median Salary (USD)" in df.columns:
    num_features.append(df["Median Salary (USD)"].fillna(0).astype(float).values.reshape(-1,1))

if "Remote Work Ratio (%)" in df.columns:
    num_features.append(df["Remote Work Ratio (%)"].fillna(0).astype(float).values.reshape(-1,1))

X_num = np.hstack(num_features) if num_features else np.empty((len(df),0))

X = np.hstack([X_skills, X_num])

# --------------------------
# Step 4: Target variable
# --------------------------
label_map = {"Low":0, "Moderate":1, "Medium":1, "High":2}
df["ai_risk_numeric"] = df["AI Impact Level"].map(label_map)

mask = df["ai_risk_numeric"].notna()
X = X[mask]
y = df.loc[mask, "ai_risk_numeric"].astype(int).values

print("Final features:", X.shape, " Target size:", y.shape)

# --------------------------
# Step 5: Train/Test split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# --------------------------
# Step 6: Train Random Forest
# --------------------------
clf = RandomForestClassifier(
    n_estimators=400, 
    random_state=42, 
    class_weight="balanced",
    n_jobs=-1
)

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# --------------------------
# Step 7: Evaluation
# --------------------------
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Low","Moderate","High"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------
# Step 8: Save model + vocab
# --------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/rf_ai_risk.joblib")

import json
with open("models/skill_vocab.json","w",encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

print("\nModel + vocab saved in models/")
