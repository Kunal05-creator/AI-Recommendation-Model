import pickle
import numpy as np
import pandas as pd
import os
from collections import defaultdict

# Paths
DRUG_VOCAB_PATH = "data/drug_vocab.pkl"
OUTPUT_DDI = "data/ddi_matrix.npy"
OUTPUT_GRAPH = "data/drug_graph.npy"
# If you have the external files, uncomment the lines below.
# EXTERNAL_DIR = "external_data/"
# DDI_CSV = "drug-DDI.csv"   # from SafeDrug Google Drive

print("Loading drug vocabulary...")
with open(DRUG_VOCAB_PATH, "rb") as f:
    drug_vocab = pickle.load(f)
drug_names = list(drug_vocab.keys())
drug_size = len(drug_names)
print(f"Drug size: {drug_size}")

# ---------- Build DDI matrix ----------
# Since you don't have the external DDI file yet, we create a dummy matrix (all zeros).
# This will not improve performance, but will allow your code to run without errors.
# When you obtain the real DDI file, replace this block.
print("No DDI file found. Creating dummy DDI matrix (all zeros).")
ddi_matrix = np.zeros((drug_size, drug_size), dtype=np.float32)

# ---------- Build drug co‑occurrence graph from training data ----------
print("Building drug co‑occurrence graph from training sequences...")
train_path = "data/train_sequences.pkl"
if os.path.exists(train_path):
    with open(train_path, "rb") as f:
        train_seq = pickle.load(f)
    co_occur = np.zeros((drug_size, drug_size), dtype=np.float32)
    for sample in train_seq:
        drugs = sample["target_drugs"]
        for i in range(len(drugs)):
            for j in range(i+1, len(drugs)):
                d1, d2 = drugs[i], drugs[j]
                co_occur[d1, d2] += 1
                co_occur[d2, d1] += 1
    # Normalise? Not needed – the model uses it as is.
    drug_graph = co_occur
    print("Drug graph built from co‑occurrence.")
else:
    drug_graph = np.zeros((drug_size, drug_size))
    print("No training sequences found – graph set to zeros.")

# Save matrices
np.save(OUTPUT_DDI, ddi_matrix)
np.save(OUTPUT_GRAPH, drug_graph)
print(f"DDI matrix saved to {OUTPUT_DDI}")
print(f"Drug graph saved to {OUTPUT_GRAPH}")