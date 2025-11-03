# scripts/clean_skill_list.py
import os, re, json, ast, pandas as pd
from collections import Counter

IN = os.path.join("data","processed","master_final.csv")
OUT = os.path.join("data","processed","master_final_clean.csv")
VOC = os.path.join("data","processed","skill_vocab_clean.json")

if not os.path.exists(IN):
    raise FileNotFoundError("Input not found: " + IN)

df = pd.read_csv(IN)

# 1) Identify possible skill columns (common names created earlier)
skill_cols_candidates = [c for c in df.columns if 'skill' in c.lower() or 'skills' in c.lower()]
print("Skill-like columns found:", skill_cols_candidates)

# We'll merge them into a single canonical column "skills_list"
def parse_maybe_list(x):
    """Parse a string that might be a Python list literal or comma-separated string."""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    s = str(x).strip()
    if s == "" or s.lower() in ["nan","none","[]"]:
        return []
    # if looks like Python list literal, safe eval using ast.literal_eval
    if s.startswith('[') and s.endswith(']'):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(i).strip() for i in parsed if str(i).strip()]
        except Exception:
            pass
    # fallback: split on common delimiters
    parts = re.split(r"[;,/|\n]", s)
    parts = [p.strip() for p in parts if p.strip()]
    return parts

# Combine values from candidate columns into one list per row (prefer earlier columns)
def combine_skill_columns(row, cols):
    combined = []
    for c in cols:
        if c in row and pd.notna(row[c]) and str(row[c]).strip() not in ["[]", "nan", "None"]:
            parts = parse_maybe_list(row[c])
            if parts:
                combined.extend(parts)
    # final fallback: if there is a 'example_qa' that contains obvious skills, we ignore here; QA extraction already applied
    # deduplicate preserve order
    seen = set(); out = []
    for p in combined:
        if p is None: continue
        pp = str(p).strip()
        if pp and pp not in seen:
            out.append(pp)
            seen.add(pp)
    return out

# If no candidate column found, use 'skills_list' if present else try 'skills_list_final' etc.
preferred = []
if 'skills_list' in df.columns:
    preferred.append('skills_list')
for alt in ['skills_list_final','skills_parsed','skills_list_final','skills']:
    if alt in df.columns and alt not in preferred:
        preferred.append(alt)
# fallback to any skill-like columns found
for c in skill_cols_candidates:
    if c not in preferred:
        preferred.append(c)

if not preferred:
    raise ValueError("No skill-like columns found in dataframe. Columns: " + ", ".join(df.columns))

print("Columns to combine into canonical skills_list:", preferred[:10])

# normalization helpers
SHORT_VALID = set(["c++","c#","r","go","js","sql","nosql","aws","gcp","ml","ai","nlp","ux","ui","aws-s3"])
# canonical replacements (synonyms -> normalized)
canon_map = {
    "machine learning": "machine learning",
    "ml": "machine learning",
    "data scientist": "data science",
    "data scientist ": "data science",
    "data analytics": "data analytics",
    "data analyst": "data analytics",
    "excel skills": "excel",
    "python programming": "python",
    "python3": "python",
    "python 3": "python",
    "c sharp":"c#",
    "c sharp ":"c#",
}

# minimal blacklist of garbage tokens common from QA extraction
BLACKLIST = set([
    "what","how","no","yes","are","the","and","for","in","is","of","to","a","an","what is","what are",
    "typically", "may", "who", "which", "do", "does", "does the", "this", "that", "these", "those",
    "not", "none", "n/a", "na", "no.", "no", "no..", "i", "we", "you"
])
# extend with a few noisy tokens observed
BLACKLIST.update(["what is the","what is","what does","what are the","what are","how to","how do"])

def normalize_token(tok):
    if tok is None:
        return None
    s = str(tok).strip()
    s = s.lower()
    # remove surrounding punctuation
    s = s.strip(" .:;\"'()[]{}")
    # collapse multiple spaces
    s = re.sub(r'\s+', ' ', s)
    # replace multiple dashes
    s = s.replace("--","-")
    s = s.replace("&", " and ")
    # replace synonyms (simple)
    if s in canon_map:
        s = canon_map[s]
    # small clean: remove leading 'an ' or 'the ' if present
    s = re.sub(r'^(an|the)\s+', '', s)
    return s

def is_valid_skill(tok):
    if not tok or not isinstance(tok, str):
        return False
    s = tok.strip()
    if not s: return False
    s_low = s.lower()
    if s_low in BLACKLIST:
        return False
    # allow short tokens if in whitelist
    if s_low in SHORT_VALID:
        return True
    # allow programming languages / tokens with +,#,.,numbers
    if re.match(r'^[a-z0-9\+\#\.\-\s]{1,40}$', s_low) is None:
        return False
    # token length rules: allow length 1 if it's a letter and valid (rare)
    # but normally require at least 2 characters unless contains + or # (for c++)
    if len(s_low) < 2:
        return False
    # reject pure stopwords or numbers
    if s_low.isdigit():
        return False
    # filter out tokens that are too generic like 'what' or 'why'
    if len(s_low) <= 3 and s_low.isalpha() and s_low not in SHORT_VALID:
        # allow 'r' and 'go' checked above; but disallow other small words
        return False
    # pass
    return True

# combine
combined_lists = []
for idx, row in df.iterrows():
    merged = combine_skill_columns(row, preferred)
    # normalize each token
    cleaned = []
    for t in merged:
        nt = normalize_token(t)
        if not nt:
            continue
        # split some weird long phrases into smaller candidates if they contain ' and ' or ' & '
        if " and " in nt and len(nt.split())>2:
            parts = [p.strip() for p in nt.split(" and ") if p.strip()]
            for p in parts:
                if is_valid_skill(p):
                    cleaned.append(p)
            continue
        # sometimes token contains '(' or other annotations, strip inner parentheses
        nt = re.sub(r'\(.*?\)', '', nt).strip()
        # final validation
        if is_valid_skill(nt):
            cleaned.append(nt)
    # dedupe preserving order
    seen = set(); final = []
    for s in cleaned:
        if s not in seen:
            seen.add(s); final.append(s)
    # cap size
    MAX_SKILLS = 40
    final = final[:MAX_SKILLS]
    combined_lists.append(final)

# put back to df
df['skills_list_clean'] = combined_lists
df['skill_count'] = df['skills_list_clean'].apply(lambda x: len(x))

# quick statistics
total = len(df)
non_empty = df[df['skill_count']>0].shape[0]
print("Total rows:", total)
print("Rows with >0 skills after cleaning:", non_empty, f"({non_empty/total*100:.2f}%)")

# build vocab
vocab = Counter()
for skills in df['skills_list_clean']:
    vocab.update(skills)
top_skills = vocab.most_common(200)

# Save outputs
df_out = df.copy()
# replace / drop intermediate skill columns and keep only canonical
df_out = df_out.drop(columns=[c for c in preferred if c in df_out.columns], errors='ignore')
df_out = df_out.rename(columns={'skills_list_clean':'skills_list'})
df_out.to_csv(OUT, index=False)

with open(VOC, 'w', encoding='utf-8') as f:
    json.dump([s for s,c in vocab.most_common(500)], f, ensure_ascii=False, indent=2)

print("Saved cleaned master to:", OUT)
print("Saved cleaned vocab to:", VOC)
print("Top 30 skills sample:")
for k,v in top_skills[:30]:
    print(k, v)
# show some problematic examples for manual inspection
print("\nSample rows with small or empty skill lists (first 20):")
print(df[df['skill_count']<=3][['job_title','Industry','skill_count','skills_list']].head(20).to_string(index=False))
