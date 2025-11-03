# scripts/extract_skills_from_qa.py  (FIXED version)
import os, re, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter
import json

BASE_PROC = os.path.join("data","processed")
BASE_RAW = os.path.join("data","raw")

MASTER_IN = os.path.join(BASE_PROC, "master_dataset_improved.csv")   # result of your last step
QA_CSV = os.path.join(BASE_RAW, "career_qa_hf.csv")                  # HF CSV downloaded earlier

OUT_MASTER = os.path.join(BASE_PROC, "master_with_qa_skills.csv")
REVIEW_CSV = os.path.join(BASE_PROC, "qa_skill_candidates_for_review.csv")
VOCAB_OUT = os.path.join(BASE_PROC, "qa_extracted_skill_vocab.json")

# quick check files exist
for p in [MASTER_IN, QA_CSV]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Required file not found: {p}")

df_master = pd.read_csv(MASTER_IN)
df_qa = pd.read_csv(QA_CSV)

# Find a text column in QA csv
qa_text_col = None
for c in df_qa.columns:
    if 'answer' in c.lower() or 'response' in c.lower() or 'text' in c.lower() or 'desc' in c.lower():
        qa_text_col = c; break
if qa_text_col is None:
    qa_text_col = df_qa.columns[0]
df_qa['qa_text'] = (df_qa[qa_text_col].fillna("").astype(str) + " " + df_qa.get('question',"").fillna("").astype(str)).str.lower()

# Pre-clean function
def clean_text(s):
    s = re.sub(r'[\r\n]+', ' ', str(s))
    s = re.sub(r'[^a-z0-9\+\#\.\s\-]', ' ', s)  # keep + # . for languages (e.g., c#, c++)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

df_qa['qa_text_clean'] = df_qa['qa_text'].apply(clean_text)

# Prepare list of job titles that still have empty skills
empty_mask = (df_master['skill_count'] == 0) | (df_master['skills_list'].isna()) | (df_master['skills_list'].astype(str) == "[]")
jobs_empty = df_master.loc[empty_mask, 'job_title'].unique().tolist()
print("Jobs still missing skills:", len(jobs_empty))

# Small stopword list (extendable)
stopwords = set([
    "the","and","for","with","from","that","this","will","can","job","role","work",
    "use","used","knowledge","experience","skills","skill","ability","abilities",
    "responsibilities","tasks","requirements","include","including"
])

# final skill candidates per job (dict job -> list of (term,count))
job_skill_candidates = {}

# We'll use CountVectorizer to find frequent n-grams in QA texts mentioning the job
vectorizer = CountVectorizer(ngram_range=(1,3), min_df=1, token_pattern=r'(?u)\b[a-z0-9\+\#\.\-]{2,}\b')

for job in jobs_empty:
    if not job or len(job.strip())<2:
        continue
    job_low = job.lower()
    # find QA rows that mention the job (match tokens in QA text)
    mask = df_qa['qa_text_clean'].str.contains(re.escape(job_low), na=False)
    # if none match, also try partial token (split job on spaces and match first token)
    if not mask.any():
        token = job_low.split()[0]
        if len(token)>3:
            mask = df_qa['qa_text_clean'].str.contains(re.escape(token), na=False)
    subset = df_qa.loc[mask, 'qa_text_clean']
    if subset.empty:
        continue
    # Create vectorizer fitted on subset texts
    try:
        X = vectorizer.fit_transform(subset.tolist())
        terms = vectorizer.get_feature_names_out()
        counts = X.sum(axis=0).A1
        term_counts = list(zip(terms, counts))
        # filter out stopwords & very generic tokens and tokens that are substrings of the job title
        filtered = []
        for term, cnt in term_counts:
            if term in stopwords: continue
            if len(term) <= 2: continue
            if str(term).isdigit(): continue
            if job_low.replace(' ','') in term.replace(' ',''): continue
            filtered.append((term,int(cnt)))
        # sort by count
        filtered = sorted(filtered, key=lambda x:-x[1])
        job_skill_candidates[job] = filtered[:30]   # top 30 candidates
    except Exception as e:
        print("Vectorize error for job:", job, e)
        continue

# Convert candidates into simple skill strings by cleaning (take top unigrams & bigrams that look skill-like)
selected_skills_for_jobs = {}
global_vocab = Counter()
for job, cand in job_skill_candidates.items():
    skills = []
    for term, cnt in cand:
        # heuristics to keep likely skills/keywords: contain letters and are not just connectors
        if any(ch.isalpha() for ch in term) and term not in stopwords:
            t = term.strip().strip('-').strip()
            if t in ['years','people','company','role','jobs','industry','level','work','experience']:
                continue
            skills.append(t)
            global_vocab[t] += int(cnt)
    # deduplicate while preserving order
    seen = set()
    dedup = []
    for s in skills:
        if s not in seen:
            dedup.append(s)
            seen.add(s)
    selected_skills_for_jobs[job] = dedup[:20]

# Apply these skills back to master dataset for rows still empty
df_master_out = df_master.copy()
rows_added = 0
candidates_for_review = []

for idx, row in df_master_out.loc[empty_mask].iterrows():
    job = row['job_title']
    candidates = selected_skills_for_jobs.get(job, [])
    if candidates:
        df_master_out.at[idx, 'skills_list'] = str(candidates)
        df_master_out.at[idx, 'skill_count'] = len(candidates)
        rows_added += 1
        candidates_for_review.append({
            "index": int(idx),
            "job_title": job,
            "candidates": ",".join(candidates[:10])
        })

# Save outputs (use try/except for robustness)
try:
    df_master_out.to_csv(OUT_MASTER, index=False)
    print("Saved improved master with QA skills to:", OUT_MASTER)
except Exception as e:
    print("ERROR saving master:", e)

# Save review CSV
try:
    pd.DataFrame(candidates_for_review).to_csv(REVIEW_CSV, index=False)
    print("Saved review CSV for manual inspection:", REVIEW_CSV)
except Exception as e:
    print("ERROR saving review CSV:", e)

# Save JSON vocab with simple int conversion
try:
    vocab_dict = {k:int(v) for k,v in global_vocab.items()}
    with open(VOCAB_OUT,'w',encoding='utf-8') as f:
        json.dump({"vocab": dict(sorted(vocab_dict.items(), key=lambda x:-x[1])[:500])}, f, ensure_ascii=False, indent=2)
    print("Saved QA-extracted vocab to:", VOCAB_OUT)
except Exception as e:
    print("ERROR saving vocab JSON:", e)

print("Rows updated with QA-extracted skills:", rows_added)
