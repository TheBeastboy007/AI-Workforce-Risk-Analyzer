# scripts/build_master_dataset.py
import os, re, pandas as pd
from difflib import get_close_matches

BASE = os.path.join("data","raw")
OUT_DIR = os.path.join("data","processed")
os.makedirs(OUT_DIR, exist_ok=True)

# File names (adjust if your filenames differ)
EXCEL_FILE = os.path.join(BASE, "Dataset Project 404.xlsx")
RECOMM_FILE = os.path.join(BASE, "career_recommender.csv")
AI_FILE = os.path.join(BASE, "ai_job_trends_dataset.csv")
HF_FILE_CANDIDATES = [
    os.path.join(BASE, "career_qa_hf.csv"),
    os.path.join(BASE, "Career QA Dataset.csv"),
    os.path.join(BASE, "Career QA Dataset - train.csv"),
]

# Load files
print("Loading files...")
xls = pd.ExcelFile(EXCEL_FILE)
df_orig = xls.parse("original")
df_map = xls.parse("MAPPING")
df_towork = xls.parse("to work  on")
df_final = xls.parse("FINAL SET ALLOCATION")
df_recomm = pd.read_csv(RECOMM_FILE)
df_ai = pd.read_csv(AI_FILE)

# Find HF file
hf_file = None
for p in HF_FILE_CANDIDATES:
    if os.path.exists(p):
        hf_file = p
        break
if hf_file is None:
    raise FileNotFoundError("HuggingFace CSV not found in data/raw. Put it as career_qa_hf.csv")

df_qa = pd.read_csv(hf_file)
print("Loaded HuggingFace CSV:", hf_file)

# Normalizers
def normalize_job(s):
    if pd.isna(s): return ""
    t = str(s).strip().replace("\n"," ").replace("\r"," ")
    t = re.sub(r"\s+"," ", t)
    return t.title()

def extract_skills_cell(cell):
    if pd.isna(cell): return []
    txt = str(cell)
    parts = re.split(r"[;,/|\n]", txt)
    return [p.strip().lower() for p in parts if p.strip()]

# Canonical jobs from AI dataset
if 'job_title' not in df_ai.columns:
    # attempt to find job-like column
    candidates = [c for c in df_ai.columns if 'job' in c.lower() or 'title' in c.lower()]
    if not candidates:
        raise ValueError("ai_job_trends_dataset.csv needs a job title column.")
    df_ai = df_ai.rename(columns={candidates[0]:'job_title'})
df_ai['job_title'] = df_ai['job_title'].apply(normalize_job)
canon_jobs = sorted(df_ai['job_title'].dropna().unique().tolist())

# Normalize recommender job column
recomm_job_col = None
for c in df_recomm.columns:
    if 'job' in c.lower() or 'title' in c.lower():
        recomm_job_col = c
        break
if recomm_job_col is None:
    recomm_job_col = df_recomm.columns[0]
df_recomm['job_title'] = df_recomm[recomm_job_col].apply(normalize_job)

# Build job -> skills map from mapping sheets + recommender
job_skill_map = {}

# From MAPPING sheet: heuristic columns
for c in df_map.columns:
    if 'skill' in str(c).lower() or 'compet' in str(c).lower() or str(c).strip().lower().startswith('p'):
        for _, r in df_map.iterrows():
            jt = normalize_job(r.get('job_title') or r.iloc[0])
            skills = extract_skills_cell(r.get(c, ""))
            if skills:
                job_skill_map.setdefault(jt, set()).update(skills)

# From recommender CSV
for c in df_recomm.columns:
    # pick columns likely to contain skill lists
    if 'skill' in c.lower() or any(',' in str(v) for v in df_recomm[c].astype(str).head(50)):
        for _, r in df_recomm.iterrows():
            jt = r['job_title']
            skills = extract_skills_cell(r[c])
            if skills:
                job_skill_map.setdefault(jt, set()).update(skills)

# helper fuzzy match
def match_to_canon(job):
    if not job: return ""
    m = get_close_matches(job, canon_jobs, n=1, cutoff=0.7)
    return m[0] if m else job

# Build master DF starting from AI dataset
df_master = df_ai.copy()
df_master['job_title'] = df_master['job_title'].apply(normalize_job)
df_master['job_matched'] = df_master['job_title'].apply(match_to_canon)

# Attach skills_list (try direct mapping then fuzzy match to recommender keys)
recomm_keys = list(job_skill_map.keys())
def get_skills_for_job(jt):
    if not jt: return []
    if jt in job_skill_map:
        return sorted(job_skill_map[jt])
    m = get_close_matches(jt, recomm_keys, n=1, cutoff=0.7)
    if m:
        return sorted(job_skill_map[m[0]])
    return []

df_master['skills_list'] = df_master['job_title'].apply(get_skills_for_job)
df_master['skill_count'] = df_master['skills_list'].apply(len)

# QA text attach: pick first QA containing job title if present
qa_text_col = None
for c in df_qa.columns:
    if 'answer' in c.lower() or 'response' in c.lower() or 'text' in c.lower():
        qa_text_col = c; break
if qa_text_col is None:
    qa_text_col = df_qa.columns[0]
df_qa['qa_text'] = (df_qa[qa_text_col].fillna("").astype(str) + " " + df_qa.get('question',"").fillna("").astype(str)).str[:500]

def find_qa(jt):
    if not jt: return ""
    mask = df_qa['qa_text'].str.lower().str.contains(jt.lower(), na=False)
    if mask.any():
        return df_qa.loc[mask, 'qa_text'].iloc[0]
    return df_qa['qa_text'].iloc[0] if not df_qa.empty else ""

df_master['example_qa'] = df_master['job_title'].apply(find_qa)

# Standardize risk column
risk_col = None
for c in df_master.columns:
    if 'risk' in c.lower() or 'impact' in c.lower() or 'category' in c.lower():
        risk_col = c; break
df_master['ai_risk_category'] = df_master[risk_col] if risk_col else None
df_master['ai_risk_category'] = df_master['ai_risk_category'].astype(str).str.title().replace({'Nan':None})

# Save result
out_path = os.path.join(OUT_DIR, "master_dataset.csv")
df_master.to_csv(out_path, index=False)
print("Saved master dataset to:", out_path)
print("Rows:", len(df_master))
print("Unique jobs:", df_master['job_title'].nunique())
