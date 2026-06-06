import pandas as pd
import pickle
import ast
import random
import numpy as np

print("Loading dataset...")
data = pd.read_csv("data/visit_dataset.csv")

def safe_parse(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

data["DIAGNOSES"] = data["DIAGNOSES"].apply(safe_parse)
data["PROCEDURES"] = data["PROCEDURES"].apply(safe_parse)
data["MEDICATIONS"] = data["MEDICATIONS"].apply(safe_parse)

# Load existing vocabularies (filtered to top‑K)
with open("data/diag_vocab.pkl", "rb") as f:
    diag_vocab = pickle.load(f)
with open("data/proc_vocab.pkl", "rb") as f:
    proc_vocab = pickle.load(f)
with open("data/drug_vocab.pkl", "rb") as f:
    drug_vocab = pickle.load(f)

print(f"Diagnosis vocab size: {len(diag_vocab)}")
print(f"Procedure vocab size: {len(proc_vocab)}")
print(f"Drug vocab size: {len(drug_vocab)}")

def map_codes(codes, vocab):
    return [vocab[c] for c in codes if c in vocab]

def map_drugs(med_list):
    """
    Convert a list of drug entries (each can be a string or (drug, dose) tuple)
    into a list of drug indices using the vocabulary.
    """
    drugs = []
    for med in med_list:
        if isinstance(med, (list, tuple)):
            drug = med[0]          # (drug, dose) format
        else:
            drug = med             # plain string format
        if drug in drug_vocab:
            drugs.append(drug_vocab[drug])
    return drugs

# Build patient visits
patients = {}
for row in data.itertuples():
    pid = row.SUBJECT_ID
    diag = map_codes(row.DIAGNOSES, diag_vocab)
    proc = map_codes(row.PROCEDURES, proc_vocab)
    drugs = map_drugs(row.MEDICATIONS)
    age = row.AGE
    gender = 1 if row.GENDER == "M" else 0
    visit = {"diag": diag, "proc": proc, "drugs": drugs, "age": age, "gender": gender}
    patients.setdefault(pid, []).append(visit)

print("Patients processed:", len(patients))

# Split patients (no leakage)
patient_ids = list(patients.keys())
random.shuffle(patient_ids)

n_patients = len(patient_ids)
train_patients = patient_ids[:int(0.7 * n_patients)]
val_patients = patient_ids[int(0.7 * n_patients):int(0.8 * n_patients)]
test_patients = patient_ids[int(0.8 * n_patients):]

print(f"Train patients: {len(train_patients)}")
print(f"Val patients:   {len(val_patients)}")
print(f"Test patients:  {len(test_patients)}")

def build_sequences_for_patients(patient_list):
    seqs = []
    for pid in patient_list:
        visits = patients[pid]
        if len(visits) < 2:
            continue
        for i in range(1, len(visits)):
            history = visits[:i]
            target = visits[i]["drugs"]
            if len(target) == 0:
                continue
            seqs.append({"history": history, "target_drugs": target})
    return seqs

train_sequences = build_sequences_for_patients(train_patients)
val_sequences   = build_sequences_for_patients(val_patients)
test_sequences  = build_sequences_for_patients(test_patients)

print(f"Train sequences: {len(train_sequences)}")
print(f"Val sequences:   {len(val_sequences)}")
print(f"Test sequences:  {len(test_sequences)}")

# Sanity check and warning if no sequences
def avg_target_drugs(seqs, name):
    if not seqs:
        print(f"WARNING: No sequences for {name} set.")
        print("Possible reasons:")
        print("  - Drug vocabulary does not match drug names in visit_dataset.csv")
        print("  - Very few patients have multiple visits with valid drugs")
        print("  - Run build_vocab.py first to rebuild vocabulary from current visit_dataset.csv")
        return 0
    lens = [len(s["target_drugs"]) for s in seqs]
    avg = np.mean(lens)
    print(f"Average target drugs per {name} sequence: {avg:.2f}")
    return avg

avg_train = avg_target_drugs(train_sequences, "train")
avg_val   = avg_target_drugs(val_sequences, "val")
avg_test  = avg_target_drugs(test_sequences, "test")

# Save
with open("data/train_sequences.pkl", "wb") as f:
    pickle.dump(train_sequences, f)
with open("data/val_sequences.pkl", "wb") as f:
    pickle.dump(val_sequences, f)
with open("data/test_sequences.pkl", "wb") as f:
    pickle.dump(test_sequences, f)

print("Datasets saved successfully (patient‑wise split).")
