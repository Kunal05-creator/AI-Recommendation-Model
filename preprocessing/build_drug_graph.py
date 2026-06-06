import pandas as pd
import pickle
import ast
import numpy as np
from collections import defaultdict

print("Loading visit dataset...")

data = pd.read_csv("data/visit_dataset.csv")

# safe parsing
def safe_eval(x):
    try:
        return ast.literal_eval(x)
    except:
        return []

data["MEDICATIONS"] = data["MEDICATIONS"].apply(safe_eval)

print("Loading drug vocabulary...")

with open("data/drug_vocab.pkl","rb") as f:
    drug_vocab = pickle.load(f)

drug_size = len(drug_vocab)

print("Drug size:",drug_size)

# reverse vocab
drug_to_id = drug_vocab

# initialize matrix
co_matrix = np.zeros((drug_size,drug_size))

print("Building co-occurrence matrix...")

for meds in data["MEDICATIONS"]:

    drugs = []

    for drug,dose in meds:
        if drug in drug_to_id:
            drugs.append(drug_to_id[drug])

    drugs = list(set(drugs))

    for i in range(len(drugs)):
        for j in range(len(drugs)):

            if i != j:
                d1 = drugs[i]
                d2 = drugs[j]

                co_matrix[d1][d2] += 1

print("Normalizing matrix...")

co_matrix = co_matrix / (co_matrix.sum(axis=1,keepdims=True) + 1e-8)

np.save("data/drug_graph.npy",co_matrix)

print("Drug graph saved → data/drug_graph.npy")