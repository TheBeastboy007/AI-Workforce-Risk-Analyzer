import pandas as pd

# Load the file
df = pd.read_csv("data/processed/master_final.csv")
total = len(df)

# Count non-empty skills (not NaN and not equal to "[]")
non_empty = df[df['skills_list'].notna() & (df['skills_list'].astype(str) != "[]")].shape[0]

print("File used: data/processed/master_final.csv")
print("Total rows:", total)
print("Rows with skills:", non_empty, f"({non_empty/total*100:.2f}%)")

# How many unique job titles are still empty
empty_titles = df[df['skills_list'].astype(str) == "[]"]['job_title'].nunique()
print("Unique job titles still empty:", empty_titles)

# Show some sample rows (first 30)
sample = df.head(30)[['job_title', 'Industry', 'skill_count', 'skills_list']]
print("\nSample rows (first 30):")
print(sample.to_string(index=False))
