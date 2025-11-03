import pandas as pd
import ast
import os

INPUT_PATH = "data/processed/master_final_cleaned_skills_fixed.csv"
OUTPUT_PATH = "data/processed/master_final_balanced.csv"

print(f"Loading {INPUT_PATH} ...")
df = pd.read_csv(INPUT_PATH)
print(f"Rows before cleaning: {len(df)}")

# ---- 1️⃣ Drop useless / redundant columns ----
drop_cols = [
    "Median Salary",
    "Automation Risk",
    "skills_list",
    "skill_count",
    "Job Description",
    "Unnamed: 0"
]
for col in drop_cols:
    if col in df.columns:
        df = df.drop(columns=[col])
        print(f"Dropped column: {col}")

# ---- 2️⃣ Parse skills ----
def parse_skills(x):
    try:
        if isinstance(x, str):
            lst = ast.literal_eval(x)
            if isinstance(lst, list):
                return [s.lower().strip() for s in lst if s and isinstance(s, str)]
        return []
    except:
        return []
df["skills_parsed"] = df.get("skills_list_cleaned", df.get("skills_list", "")).apply(parse_skills)
df["skill_count"] = df["skills_parsed"].apply(len)

# ---- 3️⃣ Filter rows with too few skills ----
df = df[df["skill_count"] >= 5]
print("Rows after removing weak skill entries:", len(df))

# ---- 4️⃣ Drop rows with missing critical fields ----
required = ["Industry", "AI Impact Level", "Median Salary (USD)", "Automation Risk (%)"]
df = df.dropna(subset=[c for c in required if c in df.columns])
print("Rows after dropping missing key fields:", len(df))

# ---- 5️⃣ Balance the target variable ----
if "AI Impact Level" in df.columns:
    counts = df["AI Impact Level"].value_counts()
    min_size = counts.min()
    print("Balancing classes:", counts.to_dict())
    df_balanced = df.groupby("AI Impact Level", group_keys=False).apply(lambda x: x.sample(min_size, random_state=42))
else:
    df_balanced = df

print("Rows after balancing:", len(df_balanced))

# ---- 6️⃣ Save final balanced dataset ----
os.makedirs("data/processed", exist_ok=True)
df_balanced.to_csv(OUTPUT_PATH, index=False)
print(f"✅ Saved cleaned and balanced dataset to: {OUTPUT_PATH}")
print(f"Final shape: {df_balanced.shape}")
