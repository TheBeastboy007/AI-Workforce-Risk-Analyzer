import pandas as pd

# Load with correct encoding
df = pd.read_csv("data/processed/master_final_cleaned_skills.csv", encoding="utf-8")

# Fix common bad characters
df = df.replace({r'â€™':"'", r'Ã©':'é'}, regex=True)

# Save cleaned version
df.to_csv("data/processed/master_final_cleaned_skills_fixed.csv", index=False, encoding="utf-8")
print("Encoding issues fixed and saved!")
