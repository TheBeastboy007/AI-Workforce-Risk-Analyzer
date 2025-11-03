import os, re, pandas as pd
from difflib import get_close_matches

# Load master dataset
master_path = os.path.join("data","processed","master_dataset.csv")
df = pd.read_csv(master_path)

# Reload job->skills mapping from recommender (raw source)
recomm_file = os.path.join("data","raw","career_recommender.csv")
df_recomm = pd.read_csv(recomm_file)

# Normalize job titles
def normalize_job(s):
    if pd.isna(s): return ""
    s = str(s).strip().replace("\n"," ").replace("\r"," ")
    s = re.sub(r"\s+"," ", s)
    return s.title()

df_recomm['job_title'] = df_recomm[df_recomm.columns[0]].apply(normalize_job)

# Extract skills from recommender CSV
def extract_skills_cell(cell):
    if pd.isna(cell): return []
    txt = str(cell)
    parts = re.split(r"[;,/|\n]", txt)
    return [p.strip().lower() for p in parts if p.strip()]

job_skill_map = {}
for c in df_recomm.columns:
    if 'skill' in c.lower() or any(',' in str(v) for v in df_recomm[c].astype(str).head(50)):
        for _, r in df_recomm.iterrows():
            jt = r['job_title']
            skills = extract_skills_cell(r[c])
            if skills:
                job_skill_map.setdefault(jt, set()).update(skills)

all_recomm_jobs = list(job_skill_map.keys())

# Fuzzy matching with lower cutoff (0.5)
def get_skills_for_job(job, cutoff=0.5):
    if not job: return []
    if job in job_skill_map:
        return sorted(job_skill_map[job])
    m = get_close_matches(job, all_recomm_jobs, n=1, cutoff=cutoff)
    if m:
        return sorted(job_skill_map[m[0]])
    return []

# Apply new mapping
df['skills_list'] = df['job_title'].apply(lambda j: get_skills_for_job(j, cutoff=0.5))
df['skill_count'] = df['skills_list'].apply(len)

# Save updated dataset
out_path = os.path.join("data","processed","master_dataset_improved.csv")
df.to_csv(out_path, index=False)

# Coverage stats
non_empty = df[df['skill_count'] > 0]
empty = df[df['skill_count'] == 0]
print("Saved improved dataset to:", out_path)
print("Total rows:", len(df))
print("Non-empty skills:", len(non_empty), f"({len(non_empty)/len(df)*100:.2f}%)")
print("Empty skills:", len(empty), f"({len(empty)/len(df)*100:.2f}%)")
print("\nTop 10 jobs with skills now:")
print(non_empty[['job_title','skill_count']].sort_values(by='skill_count', ascending=False).head(10))