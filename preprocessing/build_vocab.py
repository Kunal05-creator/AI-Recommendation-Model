import pandas as pd
import ast
import pickle
from collections import Counter

print("Loading visit dataset...")
data = pd.read_csv("data/visit_dataset.csv")

def safe_parse(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

data["DIAGNOSES"] = data["DIAGNOSES"].apply(safe_parse)
data["PROCEDURES"] = data["PROCEDURES"].apply(safe_parse)
data["MEDICATIONS"] = data["MEDICATIONS"].apply(safe_parse)

print("Building vocabularies...")

# Count all diagnosis codes
diag_counter = Counter()
for dlist in data["DIAGNOSES"]:
    diag_counter.update(dlist)

# Count all procedure codes
proc_counter = Counter()
for plist in data["PROCEDURES"]:
    if isinstance(plist, list):
        proc_counter.update(plist)

# Count drug frequencies (handle both tuple and string)
drug_counter = Counter()
for meds in data["MEDICATIONS"]:
    for med in meds:
        if isinstance(med, (list, tuple)):
            drug = med[0]   # (drug, dose) format
        else:
            drug = med      # plain string format
        drug_counter[drug] += 1

# Keep top K codes
TOP_K_DIAG = 1958  
TOP_K_PROC = 1430   
TOP_K_DRUGS = 20

top_diags = diag_counter.most_common(TOP_K_DIAG)
top_procs = proc_counter.most_common(TOP_K_PROC)
top_drugs = drug_counter.most_common(TOP_K_DRUGS)

diag_vocab = {code: idx for idx, (code, _) in enumerate(top_diags)}
proc_vocab = {code: idx for idx, (code, _) in enumerate(top_procs)}
drug_vocab = {drug: idx for idx, (drug, _) in enumerate(top_drugs)}

print(f"Original diagnosis count: {len(diag_counter)}")
print(f"Diagnosis count (top {TOP_K_DIAG}): {len(diag_vocab)}")
print(f"Original procedure count: {len(proc_counter)}")
print(f"Procedure count (top {TOP_K_PROC}): {len(proc_vocab)}")
print(f"Original drug count: {len(drug_counter)}")
print(f"Drug count (top {TOP_K_DRUGS}): {len(drug_vocab)}")

# Save vocabularies
with open("data/diag_vocab.pkl", "wb") as f:
    pickle.dump(diag_vocab, f)
with open("data/proc_vocab.pkl", "wb") as f:
    pickle.dump(proc_vocab, f)
with open("data/drug_vocab.pkl", "wb") as f:
    pickle.dump(drug_vocab, f)

print("Vocabularies saved successfully.")