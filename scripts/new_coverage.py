# import pandas as pd

# df = pd.read_csv("data/processed/master_with_qa_skills.csv")
# total = len(df)
# non_empty = df[df['skill_count']>0].shape[0]
# print("Total rows:", total)
# print("Rows with skills:", non_empty, f"({non_empty/total*100:.2f}%)")

# print("\nTop 20 jobs by skill_count:")
# print(df[['job_title','skill_count']].sort_values(by='skill_count', ascending=False).head(20).to_string(index=False))

# print("\nUnique job titles still with 0 skills:", df[df['skill_count']==0]['job_title'].nunique())

# print("\nSample rows with empty skills (10):")
# print(df[df['skill_count']==0][['job_title','Industry','AI Impact Level']].drop_duplicates().head(10).to_string(index=False))


import pandas as pd

df = pd.read_csv("data/processed/master_final.csv")
total = len(df)
non_empty = df[df['skills_list'].notna() & (df['skills_list'].astype(str) != "[]")].shape[0]
print("Total rows:", total)
print("Rows with skills:", non_empty, f"({non_empty/total*100:.2f}%)")
print("Unique job titles still empty:", df[df['skills_list'].astype(str) == "[]"]['job_title'].nunique())
