# utils/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ClinicalAwareLoss(nn.Module):
    def __init__(self, ddi_matrix, drug_freq, alpha=0.3, beta=0.1, gamma=2.0):
        super().__init__()
        self.ddi_matrix = ddi_matrix  # expects (num_drugs, num_drugs) binary tensor
        self.drug_weights = 1.0 / (drug_freq.clamp(min=1) ** 0.5)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def focal_bce(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        weighted = focal_weight * bce * self.drug_weights.unsqueeze(0)
        return weighted.mean()

    def ddi_loss(self, probs):
        co_prob = torch.einsum('bi,bj->bij', probs, probs)
        return (co_prob * self.ddi_matrix.unsqueeze(0)).mean()

    def forward(self, logits, targets):
        smooth_targets = targets * (1 - self.beta) + self.beta / targets.shape[-1]
        main_loss = self.focal_bce(logits, smooth_targets)
        safety_loss = self.ddi_loss(torch.sigmoid(logits))
        return main_loss + self.alpha * safety_loss