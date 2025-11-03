import pandas as pd
import os

# --- 1. Load the original dataset ---
# Locate the data file relative to the repository root (scripts/ is one level down)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
data_path = os.path.join(project_root, "data", "processed", "final_dataset.csv")

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Expected data file not found: {data_path}")

df = pd.read_csv(data_path)

# --- 2. Define the corrected skills for 10 frequent roles ---
corrected_skills_map = {
    'Surveyor, Insurance': [
        'Insurance Principles', 'Risk Assessment', 'Effective Communication', 
        'Negotiation', 'Claims Management', 'Attention to Detail', 
        'Analytical Skills', 'Report Writing', 'Compliance Knowledge', 'Customer Service'
    ],
    'Counselling Psychologist': [
        'Active Listening', 'Empathy', 'Communication', 'Questioning Techniques',
        'Reflective Listening', 'Ethical Practice', 'Problem Solving', 'Goal Setting',
        'Confidentiality', 'Building Rapport'
    ],
    'Charity Officer': [
        'Written & Oral Communication', 'Interpersonal Skills', 'Teamwork',
        'Fundraising', 'Donor Relationship Management', 'Organizational Skills',
        'Financial Acumen', 'Strategic Planning', 'Commercial Awareness', 'Adaptability'
    ],
    'Surveyor, Land/Geomatics': [
        'GPS/Total Station', 'CAD Software (AutoCAD/GIS)', 'Boundary Retracement',
        'Topographic Mapping', 'Field Data Collection', 'Legal Surveying Standards',
        'Calculation & Data Analysis', 'Problem Solving', 'Project Management', 'Attention to Detail'
    ],
    'Hydrogeologist': [
        'Groundwater Modeling', 'GIS', 'Water Quality Analysis', 'Aquifer Testing',
        'Geologic Mapping', 'Field Data Collection & Analysis', 'Technical Report Writing',
        'Environmental Compliance', 'Project Management', 'Critical Thinking'
    ],
    'Insurance Claims Handler': [
        'Insurance Policy Knowledge', 'Customer Service', 'Attention to Detail',
        'Problem-Solving', 'Decision-Making', 'Negotiation',
        'Time Management', 'Legal & Regulatory Compliance', 'Documentation', 'Investigation'
    ],
    'Tax Inspector': [
        'Tax Law Knowledge', 'Financial Analysis', 'Attention to Detail',
        'Analytical Skills', 'Problem Solving', 'Communication', 'Time Management',
        'Ethical Judgment', 'Audit Techniques', 'Data Interpretation'
    ],
    'Engineer, Production': [
        'Manufacturing Process Knowledge', 'Lean Manufacturing', 'Quality Control',
        'CAD Software', 'Project Management', 'Process Optimization', 'Data Analysis',
        'Troubleshooting', 'Cross-Functional Communication', 'Supply Chain Management'
    ],
    'International Aid/Development Worker': [
        'Cross-Cultural Communication', 'Resilience', 'Empathy', 'Project Management',
        'Needs Assessment', 'Ethical Practice', 'Report Writing', 'Monitoring & Evaluation',
        'Fundraising/Grant Writing', 'Security & Risk Management'
    ],
    'Television Production Assistant': [
        'Organizational Skills', 'Adaptability', 'Technical Proficiency', 'Scheduling',
        'Budgeting', 'Communication', 'Attention to Detail', 'Problem Solving',
        'Time Management', 'Teamwork'
    ]
}

# --- 3. Apply the correction to the DataFrame ---
for job_title, new_skills_list in corrected_skills_map.items():
    mask = df['job_title'] == job_title
    num_rows = mask.sum()

    if num_rows > 0:
        # The 'skills' column must be updated with the string representation of the list.
        new_skills_str = str(new_skills_list)
        
        # Update the 'skills' column using .loc with the mask
        df.loc[mask, 'skills'] = new_skills_str

        # Update the 'skill_count' column
        df.loc[mask, 'skill_count'] = len(new_skills_list)

# --- 4. Save the updated dataset ---
updated_file_name = os.path.join(project_root, "data", "processed", "updated_whole_dataset.csv")
df.to_csv(updated_file_name, index=False)

print(f"Successfully updated and saved the file: {updated_file_name}")