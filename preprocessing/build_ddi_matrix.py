import pandas as pd
import ast
import numpy as np
import pickle
from itertools import combinations

print("Loading visit dataset...")

data = pd.read_csv("data/visit_dataset.csv")

# safe parser
def safe_parse(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

data["MEDICATIONS"] = data["MEDICATIONS"].apply(safe_parse)

print("Loading drug vocabulary...")

with open("data/drug_vocab.pkl","rb") as f:
    drug_vocab = pickle.load(f)

drug_size = len(drug_vocab)

print("Drug size:",drug_size)

ddi_matrix = np.zeros((drug_size, drug_size))

print("Building DDI interaction matrix...")

for meds in data["MEDICATIONS"]:

    drugs = []

    for drug, _ in meds:
        if drug in drug_vocab:
            drugs.append(drug_vocab[drug])

    drugs = list(set(drugs))

    for d1, d2 in combinations(drugs,2):

        ddi_matrix[d1][d2] += 1
        ddi_matrix[d2][d1] += 1

print("Normalizing DDI matrix...")

ddi_matrix = ddi_matrix / (ddi_matrix.sum(axis=1, keepdims=True) + 1e-8)

np.save("data/ddi_matrix.npy", ddi_matrix)

print("DDI matrix saved → data/ddi_matrix.npy")