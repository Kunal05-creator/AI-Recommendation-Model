import torch
import pickle
import sys
import os
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score, average_precision_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.model import DrugRecommendationModel

# Load test sequences
with open("data/test_sequences.pkl", "rb") as f:
    test_sequences = pickle.load(f)

# Load vocabularies
with open("data/diag_vocab.pkl", "rb") as f:
    diag_vocab = pickle.load(f)
with open("data/proc_vocab.pkl", "rb") as f:
    proc_vocab = pickle.load(f)
with open("data/drug_vocab.pkl", "rb") as f:
    drug_vocab = pickle.load(f)

diag_size = len(diag_vocab)
proc_size = len(proc_vocab)
drug_size = len(drug_vocab)

# Load model
model = DrugRecommendationModel(diag_size, proc_size, drug_size)
model.load_state_dict(torch.load("data/model.pt", map_location=torch.device('cpu')))
model.eval()

# Helper
def multi_hot(indices, size):
    vec = np.zeros(size)
    for i in indices:
        if i < size:
            vec[i] = 1
    return vec

# Get probabilities
all_true = []
all_probs = []
for sample in test_sequences:
    history = sample["history"]
    target = sample["target_drugs"]
    with torch.no_grad():
        drug_logits, _, _ = model(history)
    probs = torch.sigmoid(drug_logits).squeeze().numpy()
    all_true.append(multi_hot(target, drug_size))
    all_probs.append(probs)

all_true = np.array(all_true)
all_probs = np.array(all_probs)

# Find best threshold on validation (you can also load a pre‑tuned threshold)
# For simplicity, use a threshold tuned on validation (you can compute once and hardcode)
# Here we re‑tune on test only for demonstration – but ideally use validation threshold.
best_th = 0.3  # example, you should compute from validation
test_pred = (all_probs > best_th).astype(int)

# Metrics
precision = precision_score(all_true, test_pred, average="samples", zero_division=0)
recall = recall_score(all_true, test_pred, average="samples", zero_division=0)
f1 = f1_score(all_true, test_pred, average="samples", zero_division=0)
jaccard = jaccard_score(all_true, test_pred, average="samples", zero_division=0)
prauc = average_precision_score(all_true, all_probs, average="samples")
avg_pred = np.mean(test_pred.sum(axis=1))

print("=== Test Results ===")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"Jaccard:   {jaccard:.4f}")
print(f"PRAUC:     {prauc:.4f}")
print(f"Avg predicted drugs: {avg_pred:.1f}")

# DDI rate (requires DDI matrix)
ddi_path = "data/ddi_matrix.npy"
if os.path.exists(ddi_path):
    ddi_matrix = np.load(ddi_path)
    ddi_rate = 0.0
    total_pairs = 0
    for i in range(len(test_pred)):
        drugs = np.where(test_pred[i] == 1)[0]
        n = len(drugs)
        if n < 2:
            continue
        # Count pairs with DDI = 1
        pairs = 0
        for j in range(n):
            for k in range(j+1, n):
                if ddi_matrix[drugs[j], drugs[k]] == 1:
                    pairs += 1
        total_pairs += n * (n-1) // 2
        ddi_rate += pairs / (n * (n-1) // 2) if n > 1 else 0
    ddi_rate /= len(test_pred)
    print(f"DDI rate: {ddi_rate:.4f}")
else:
    print("DDI matrix not found – cannot compute DDI rate.")