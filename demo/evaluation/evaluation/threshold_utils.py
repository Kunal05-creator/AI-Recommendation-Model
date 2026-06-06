# evaluation/threshold_utils.py
from sklearn.metrics import f1_score
import numpy as np

def optimize_thresholds(val_probs, val_labels, method='per_drug'):
    """
    Per-drug threshold optimization on validation set.
    Can improve F1 by 3-8% with zero architectural change.
    """
    n_drugs = val_probs.shape[1]
    thresholds = np.zeros(n_drugs)
    
    if method == 'per_drug':
        for drug_idx in range(n_drugs):
            best_t, best_f1 = 0.5, 0.0
            for t in np.arange(0.1, 0.9, 0.02):
                preds = (val_probs[:, drug_idx] >= t).astype(int)
                f1 = f1_score(val_labels[:, drug_idx], preds, zero_division=0)
                if f1 > best_f1:
                    best_f1, best_t = f1, t
            thresholds[drug_idx] = best_t
    
    elif method == 'global_f1':
        best_f1 = 0.0
        best_t = 0.5
        for t in np.arange(0.1, 0.9, 0.01):
            preds = (val_probs >= t).astype(int)
            f1 = f1_score(val_labels, preds, average='macro', zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[:] = best_t
    
    return thresholds