import sys, os, pickle, torch, torch.nn as nn, numpy as np
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score, jaccard_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.model import DrugRecommendationModel

# -----------------------------
# Dataset
# -----------------------------
class VisitDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, idx):
        return self.sequences[idx]

# -----------------------------
# Compute pos_weight (aggressive, to reduce over-prediction)
# -----------------------------
def compute_pos_weight(sequences, drug_size, exponent=1.5, max_weight=20.0):
    num_samples = len(sequences)
    pos_counts = np.zeros(drug_size, dtype=np.float64)
    for s in sequences:
        for d in s["target_drugs"]:
            if d < drug_size:
                pos_counts[d] += 1
    pos_counts = np.maximum(pos_counts, 1e-6)
    neg_counts = num_samples - pos_counts
    ratio = neg_counts / pos_counts
    ratio = np.clip(ratio, 1.0, 100.0)
    pos_weight = ratio ** exponent
    pos_weight = np.clip(pos_weight, 1.0, max_weight)
    return torch.tensor(pos_weight, dtype=torch.float32)

# -----------------------------
# Create synthetic DDI matrix (optional - set lambda=0 to disable)
# -----------------------------
def create_synthetic_ddi_matrix(drug_size, density=0.04):
    np.random.seed(42)
    upper = np.random.choice([0,1], size=(drug_size, drug_size), p=[1-density, density])
    upper = np.triu(upper, 1)
    ddi = upper + upper.T
    return ddi

# -----------------------------
# Data loading
# -----------------------------
print("Loading data...")
with open("data/train_sequences.pkl", "rb") as f:
    train_seq = pickle.load(f)
with open("data/val_sequences.pkl", "rb") as f:
    val_seq = pickle.load(f)
with open("data/diag_vocab.pkl", "rb") as f:
    diag_vocab = pickle.load(f)
with open("data/proc_vocab.pkl", "rb") as f:
    proc_vocab = pickle.load(f)
with open("data/drug_vocab.pkl", "rb") as f:
    drug_vocab = pickle.load(f)

diag_size, proc_size, drug_size = len(diag_vocab), len(proc_vocab), len(drug_vocab)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Train: {len(train_seq)}, Val: {len(val_seq)}")
print(f"Diag: {diag_size}, Proc: {proc_size}, Drug: {drug_size}")
print(f"Avg target drugs: {np.mean([len(s['target_drugs']) for s in train_seq]):.1f}")

# -----------------------------
# Compute pos_weight (aggressive)
# -----------------------------
pos_weight = compute_pos_weight(train_seq, drug_size, exponent=1.5, max_weight=20.0).to(device)
print(f"pos_weight min={pos_weight.min().item():.2f}, max={pos_weight.max().item():.2f}")

# -----------------------------
# Oversampling: give higher weight to sequences with rare drugs (freq < 30)
# -----------------------------
drug_freq = np.zeros(drug_size)
for s in train_seq:
    for d in s["target_drugs"]:
        drug_freq[d] += 1
weights = []
for s in train_seq:
    # If any drug in the target appears less than 30 times, upsample
    if any(drug_freq[d] < 30 for d in s["target_drugs"]):
        weights.append(15.0)
    else:
        weights.append(1.0)
sampler = WeightedRandomSampler(weights, len(train_seq), replacement=True)
loader = DataLoader(VisitDataset(train_seq), batch_size=1, sampler=sampler, collate_fn=lambda x: x)

# -----------------------------
# DDI matrix (disable for now – set lambda=0)
# -----------------------------
ddi_tensor = None
ddi_lambda = 0.0   # disable DDI penalty until you have a real matrix
if ddi_lambda > 0:
    ddi_matrix = create_synthetic_ddi_matrix(drug_size, density=0.04)
    ddi_tensor = torch.tensor(ddi_matrix, dtype=torch.float32, device=device)
    print(f"Synthetic DDI penalty weight: {ddi_lambda}")
else:
    print("DDI penalty disabled.")

# -----------------------------
# Model, loss, optimizer
# -----------------------------
model = DrugRecommendationModel(diag_size, proc_size, drug_size).to(device)
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

# Training settings
accumulation_steps = 16
best_f1 = 0.0
patience = 0
early_stop_patience = 12
epochs = 60

print("Training started (BCE+pos_weight, oversampling, LR=0.0005, accum=16)...")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        s = batch[0]
        logits, _, _ = model(s["history"])
        target = torch.zeros(drug_size, device=device)
        for d in s["target_drugs"]:
            if d < drug_size:
                target[d] = 1.0
        loss_pred = criterion(logits.squeeze(), target)
        # DDI penalty (if enabled)
        if ddi_tensor is not None and ddi_lambda > 0:
            probs = torch.sigmoid(logits).squeeze()
            ddi_penalty = torch.matmul(probs, torch.matmul(ddi_tensor, probs))
            loss = loss_pred + ddi_lambda * ddi_penalty
        else:
            loss = loss_pred
        loss = loss / accumulation_steps
        loss.backward()
        if (i+1) % accumulation_steps == 0 or (i+1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item() * accumulation_steps
    train_loss = total_loss / len(train_seq)

    # -----------------------------
    # Validation with threshold tuning (0.05–0.40)
    # -----------------------------
    model.eval()
    all_true, all_probs = [], []
    with torch.no_grad():
        for s in val_seq:
            logits, _, _ = model(s["history"])
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            target = np.zeros(drug_size)
            for d in s["target_drugs"]:
                if d < drug_size:
                    target[d] = 1.0
            all_true.append(target)
            all_probs.append(probs)
    all_true = np.array(all_true)
    all_probs = np.array(all_probs)

    best_th = 0.2
    best_f1_epoch = 0.0
    best_prec = 0.0
    best_rec = 0.0
    best_jacc = 0.0
    best_prauc = 0.0
    for th in np.arange(0.05, 0.41, 0.02):
        pred = (all_probs > th).astype(int)
        f1_val = f1_score(all_true, pred, average='samples', zero_division=0)
        if f1_val > best_f1_epoch:
            best_f1_epoch = f1_val
            best_th = th
            best_prec = precision_score(all_true, pred, average='samples', zero_division=0)
            best_rec = recall_score(all_true, pred, average='samples', zero_division=0)
            best_jacc = jaccard_score(all_true, pred, average='samples', zero_division=0)
            best_prauc = average_precision_score(all_true, all_probs, average='samples')
    avg_pred = np.mean([p.sum() for p in (all_probs > best_th).astype(int)])

    print(f"Epoch {epoch+1:2d} | Loss {train_loss:.4f} | Jacc {best_jacc:.4f} | F1 {best_f1_epoch:.4f} (th={best_th:.2f}) | Prec {best_prec:.3f} Rec {best_rec:.3f} | PRAUC {best_prauc:.4f} | AvgPred {avg_pred:.1f}")

    scheduler.step(best_f1_epoch)

    if best_f1_epoch > best_f1:
        best_f1 = best_f1_epoch
        torch.save(model.state_dict(), "data/model.pt")
        print(f"  -> Best model saved (F1={best_f1:.4f})")
        patience = 0
    else:
        patience += 1
        if patience >= early_stop_patience:
            print(f"Early stopping after {epoch+1} epochs")
            break

print(f"Training finished. Best validation F1: {best_f1:.4f}")