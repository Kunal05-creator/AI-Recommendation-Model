import pandas as pd
import ast
from collections import defaultdict

# ------------------------------------------------------------
# Load raw MIMIC-III CSV files
# ------------------------------------------------------------
admissions = pd.read_csv("data/ADMISSIONS.csv")
diagnoses = pd.read_csv("data/DIAGNOSES_ICD.csv")
procedures = pd.read_csv("data/PROCEDURES_ICD.csv")
prescriptions = pd.read_csv("data/PRESCRIPTIONS.csv")
patients = pd.read_csv("data/PATIENTS.csv")

# ------------------------------------------------------------
# Map each admission to its diagnoses, procedures, prescriptions
# ------------------------------------------------------------
# Diagnoses per admission
diag_per_admission = defaultdict(list)
for _, row in diagnoses.iterrows():
    hadm_id = row['HADM_ID']
    icd_code = row['ICD9_CODE']
    if pd.notna(icd_code):
        diag_per_admission[hadm_id].append(str(icd_code))

# Procedures per admission
proc_per_admission = defaultdict(list)
for _, row in procedures.iterrows():
    hadm_id = row['HADM_ID']
    icd_code = row['ICD9_CODE']
    if pd.notna(icd_code):
        proc_per_admission[hadm_id].append(str(icd_code))

# Medications per admission (unique drug names)
drug_per_admission = defaultdict(list)
for _, row in prescriptions.iterrows():
    hadm_id = row['HADM_ID']
    drug = row['DRUG']
    if pd.notna(drug) and drug.strip():
        drug_per_admission[hadm_id].append(drug.strip())

# ------------------------------------------------------------
# Build patient visits (admissions) with age and gender
# ------------------------------------------------------------
# Correct age calculation: map DOB from patients to admissions
admissions['DOB'] = admissions['SUBJECT_ID'].map(patients.set_index('SUBJECT_ID')['DOB'])
admissions['DOB'] = pd.to_datetime(admissions['DOB'])
admissions['ADMITTIME'] = pd.to_datetime(admissions['ADMITTIME'])
admissions['AGE'] = (admissions['ADMITTIME'] - admissions['DOB']).dt.days / 365.25
admissions['AGE'] = admissions['AGE'].fillna(30).astype(int)   # fallback to 30 if missing

# Merge gender (already in admissions, but ensure it's there)
admissions = admissions.merge(patients[['SUBJECT_ID', 'GENDER']], on='SUBJECT_ID', how='left')

# Create visit dataset
visit_data = []
for _, row in admissions.iterrows():
    hadm_id = row['HADM_ID']
    subject_id = row['SUBJECT_ID']
    age = row['AGE']
    gender = row['GENDER']
    diag_codes = diag_per_admission.get(hadm_id, [])
    proc_codes = proc_per_admission.get(hadm_id, [])
    drug_names = drug_per_admission.get(hadm_id, [])
    # Remove duplicates while preserving order
    drug_names = list(dict.fromkeys(drug_names))
    visit_data.append({
        'SUBJECT_ID': subject_id,
        'AGE': age,
        'GENDER': gender,
        'DIAGNOSES': diag_codes,
        'PROCEDURES': proc_codes,
        'MEDICATIONS': drug_names
    })

# Create DataFrame
visit_df = pd.DataFrame(visit_data)

# ------------------------------------------------------------
# Save to CSV
# ------------------------------------------------------------
visit_df.to_csv("data/visit_dataset.csv", index=False)
print(f"Created visit_dataset.csv with {len(visit_df)} visits.")
print(f"Average medications per visit: {visit_df['MEDICATIONS'].apply(len).mean():.2f}")