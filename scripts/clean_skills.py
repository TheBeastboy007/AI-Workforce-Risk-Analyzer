import pandas as pd
import ast
import re

IN = "data/processed/master_final_clean.csv"
OUT = "data/processed/master_final_cleaned_skills.csv"

# Load
df = pd.read_csv(IN)

# Junk words to remove
junk_words = {"no","what","are","is","assistant","junior","manager","basis","does","typically","for","an","and"}

# Synonym mapping
synonyms = {
    "python programming":"python",
    "microsoft excel":"excel",
    "excel skills":"excel",
    "python language":"python",
    "c++ programming":"c++",
    "java programming":"java",
    "artificial intelligence":"ai",
    "data science and artificial intelligence":"data science / ai",
    "data scientist":"data science / ai",
    "machine learning skills":"machine learning",
    "programming language skills":"programming",
    "communication skills":"communication"
}

def clean_skill_list(skill_str):
    try:
        skills = ast.literal_eval(skill_str) if isinstance(skill_str,str) else []
        cleaned = []
        for s in skills:
            s = s.lower().strip()
            s = re.sub(r"[^a-z0-9+# ]","",s)  # keep alphanum, +, #
            if not s or s in junk_words:
                continue
            if s in synonyms:
                s = synonyms[s]
            cleaned.append(s)
        return list(sorted(set(cleaned)))
    except:
        return []

df["skills_list_cleaned"] = df["skills_list"].apply(clean_skill_list)
df["skill_count_cleaned"] = df["skills_list_cleaned"].apply(len)

df.to_csv(OUT,index=False)
print("Saved cleaned skills to",OUT)
print("Before cleaning, avg skill count:", df["skills_list"].apply(lambda x: len(ast.literal_eval(x)) if isinstance(x,str) else 0).mean())
print("After cleaning, avg skill count:", df["skill_count_cleaned"].mean())
print("Example Surgeon row:")
print(df[df["job_title"].str.contains("Surgeon",case=False)].head(3)[["job_title","skills_list","skills_list_cleaned"]])