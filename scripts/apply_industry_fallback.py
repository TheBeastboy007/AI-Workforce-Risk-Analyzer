# scripts/apply_industry_fallback.py
import os, re, json, pandas as pd
from collections import defaultdict

BASE_PROC = os.path.join("data","processed")
IN_FILE = os.path.join(BASE_PROC, "master_with_qa_skills.csv")
OUT_FILE = os.path.join(BASE_PROC, "master_final.csv")
VOC_OUT = os.path.join(BASE_PROC, "skill_vocab_final.json")

# Safety: check input exists
if not os.path.exists(IN_FILE):
    raise FileNotFoundError(f"Input file not found: {IN_FILE}")

df = pd.read_csv(IN_FILE)

# standard parser for skills_list column
def parse_skills_cell(x):
    try:
        if pd.isna(x): return []
        if isinstance(x, list): return x
        s = str(x).strip()
        if s == "" or s == "[]": return []
        # if stored like "['a', 'b']" try to parse
        if s.startswith('[') and s.endswith(']'):
            items = [i.strip().strip("\"' ") for i in s[1:-1].split(',') if i.strip()]
            return [it.lower() for it in items]
        # otherwise split on delimiters
        parts = re.split(r"[;,/|\n]", s)
        return [p.strip().lower() for p in parts if p.strip()]
    except Exception:
        return []

df['skills_parsed'] = df['skills_list'].apply(parse_skills_cell)
df['skill_count'] = df['skills_parsed'].apply(lambda x: len(x) if isinstance(x, list) else 0)

# Industry fallback mapping (editable)
industry_skill_map = {
    "it": ["programming", "software development", "databases", "cloud computing", "devops", "cybersecurity", "systems design", "api development"],
    "healthcare": ["patient care", "clinical knowledge", "medical terminology", "lab techniques", "diagnosis", "empathy", "regulatory compliance"],
    "education": ["teaching", "curriculum design", "assessment", "classroom management", "instructional design", "communication", "mentoring"],
    "manufacturing": ["process improvement", "quality control", "safety standards", "production planning", "maintenance", "supply chain"],
    "finance": ["financial analysis", "accounting", "risk management", "excel", "data analysis", "compliance"],
    "entertainment": ["media production", "storytelling", "editing", "direction", "scriptwriting", "public speaking"],
    "retail": ["customer service", "sales", "inventory management", "point of sale", "merchandising"],
    "construction": ["site management", "project planning", "safety", "blueprint reading", "materials management"],
    "transportation": ["logistics", "fleet management", "route planning", "maintenance"],
    "agriculture": ["crop management", "animal husbandry", "machinery operation", "soil management"],
    "government": ["policy analysis", "public administration", "regulatory knowledge", "stakeholder engagement"],
    "energy": ["energy systems", "renewables", "plant operation", "safety compliance"],
    "telecom": ["networking", "telecommunications", "network security", "protocols"],
    "legal": ["legal research", "case management", "compliance", "document drafting"],
    # Generic fallback (used when industry not present or no mapping)
    "_generic": ["communication", "critical thinking", "problem solving", "teamwork", "digital literacy"]
}

# normalize industry values to keys in mapping
def norm_industry(s):
    if pd.isna(s): return ""
    t = str(s).strip().lower()
    # quick simplifications
    if "it" in t or "information" in t or "technology" in t: return "it"
    if "health" in t or "medical" in t or "clinic" in t: return "healthcare"
    if "educ" in t or "school" in t or "teacher" in t: return "education"
    if "manufact" in t or "factory" in t or "industrial" in t: return "manufacturing"
    if "finance" in t or "bank" in t or "account" in t: return "finance"
    if "entertain" in t or "media" in t: return "entertainment"
    if "retail" in t or "shop" in t: return "retail"
    if "construct" in t or "building" in t: return "construction"
    if "transport" in t or "logistics" in t or "fleet" in t: return "transportation"
    if "agri" in t or "farm" in t: return "agriculture"
    if "energy" in t or "oil" in t or "renew" in t: return "energy"
    if "tele" in t or "network" in t: return "telecom"
    if "legal" in t or "law" in t or "court" in t: return "legal"
    if "gov" in t or "public" in t: return "government"
    return ""

# For any row with empty skills_parsed, fill from industry mapping
rows_filled = 0
max_skills_per_job = 20  # cap to avoid huge lists
for idx, row in df.iterrows():
    if not isinstance(row['skills_parsed'], list) or len(row['skills_parsed']) == 0:
        ind = norm_industry(row.get('Industry',''))
        skills = []
        if ind and ind in industry_skill_map:
            skills = industry_skill_map[ind]
        else:
            skills = industry_skill_map.get('_generic', [])
        # ensure lowercased, unique and capped
        final = []
        for s in skills:
            sl = s.strip().lower()
            if sl and sl not in final:
                final.append(sl)
            if len(final) >= max_skills_per_job:
                break
        if final:
            df.at[idx, 'skills_parsed'] = final
            df.at[idx, 'skill_count'] = len(final)
            rows_filled += 1

# Recalculate overall skill coverage stats
total_rows = len(df)
non_empty = df[df['skill_count'] > 0].shape[0]
empty_left = total_rows - non_empty

# Build final skills_list text and save
df['skills_list_final'] = df['skills_parsed'].apply(lambda x: x if isinstance(x, list) else [])
# Write final CSV
df_out = df.copy()
df_out = df_out.drop(columns=['skills_parsed'])
df_out.rename(columns={'skills_list_final':'skills_list'}, inplace=True)
df_out.to_csv(OUT_FILE, index=False)

# Build final vocab from skills_list
vocab = defaultdict(int)
for s in df_out['skills_list']:
    try:
        if isinstance(s, str) and s.startswith('[') and s.endswith(']'):
            items = [i.strip().strip("\"' ") for i in s[1:-1].split(',') if i.strip()]
            items = [it.lower() for it in items]
        elif isinstance(s, list):
            items = s
        else:
            # fallback: split on commas
            items = [i.strip().lower() for i in str(s).split(",") if i.strip()]
    except Exception:
        items = []
    for it in items:
        vocab[it] += 1

# Save vocab
with open(VOC_OUT, "w", encoding="utf-8") as f:
    json.dump(dict(sorted(vocab.items(), key=lambda x:-x[1])), f, ensure_ascii=False, indent=2)

print("Saved final master to:", OUT_FILE)
print("Rows filled with industry fallback:", rows_filled)
print("Total rows:", total_rows)
print("Rows now with skills:", non_empty, f"({non_empty/total_rows*100:.2f}%)")
print("Rows still empty:", empty_left)
print("Saved final skill vocab to:", VOC_OUT)