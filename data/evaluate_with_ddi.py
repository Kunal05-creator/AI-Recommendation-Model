import sys, os, pickle, torch, numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, jaccard_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.model import DrugRecommendationModel

# Create synthetic DDI matrix (density 0.04)
def create_synthetic_ddi_matrix(drug_size, density=0.04):
    np.random.seed(42)
    upper = np.random.choice([0,1], size=(drug_size,drug_size), p=[1-density,density])
    upper = np.triu(upper,1)
    ddi = upper + upper.T
    return ddi

print("Loading data...")
with open("data/test_sequences.pkl", "rb") as f: test_seq = pickle.load(f)
with open("data/diag_vocab.pkl", "rb") as f: diag_vocab = pickle.load(f)
with open("data/proc_vocab.pkl", "rb") as f: proc_vocab = pickle.load(f)
with open("data/drug_vocab.pkl", "rb") as f: drug_vocab = pickle.load(f)

diag_size, proc_size, drug_size = len(diag_vocab), len(proc_vocab), len(drug_vocab)
device = torch.device("cpu")
print(f"Test samples: {len(test_seq)}")
print(f"Drug size: {drug_size}")

# Load model
model = DrugRecommendationModel(diag_size, proc_size, drug_size).to(device)
model_path = "data/model.pt"
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded.")
else:
    print("Model not found.")
    exit()

# Synthetic DDI matrix (density 0.04)
ddi_matrix = create_synthetic_ddi_matrix(drug_size, density=0.04)

# Evaluate using a fixed threshold (use the best threshold from validation, e.g., 0.44)
# You can adjust this value based on your training logs (typical best_th around 0.44)
FIXED_THRESHOLD = 0.26   

all_true, all_probs = [], []
with torch.no_grad():
    for sample in test_seq:
        logits, _, _ = model(sample["history"])
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
        target = np.zeros(drug_size)
        for d in sample["target_drugs"]:
            target[d] = 1.0
        all_true.append(target)
        all_probs.append(probs)

all_true = np.array(all_true)
all_probs = np.array(all_probs)

# Apply fixed threshold
pred_best = (all_probs > FIXED_THRESHOLD).astype(int)
prec = precision_score(all_true, pred_best, average='samples', zero_division=0)
rec = recall_score(all_true, pred_best, average='samples', zero_division=0)
jac = jaccard_score(all_true, pred_best, average='samples', zero_division=0)
f1 = f1_score(all_true, pred_best, average='samples', zero_division=0)
prauc = average_precision_score(all_true, all_probs, average='samples')
avg_pred = np.mean([p.sum() for p in pred_best])

# Compute DDI rate
total_pairs = 0
ddi_pairs = 0
for i in range(len(pred_best)):
    idx = np.where(pred_best[i] == 1)[0]
    n = len(idx)
    if n < 2: continue
    for j in range(n):
        for k in range(j+1, n):
            total_pairs += 1
            if ddi_matrix[idx[j], idx[k]] == 1:
                ddi_pairs += 1
ddi_rate = ddi_pairs / total_pairs if total_pairs > 0 else 0.0

print(f"\n=== Test Set Results (threshold = {FIXED_THRESHOLD}) ===")
print(f"Jaccard: {jac:.4f}")
print(f"F1: {f1:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"PRAUC: {prauc:.4f}")
print(f"Avg predicted drugs: {avg_pred:.1f}")
print(f"DDI rate: {ddi_rate:.4f}")