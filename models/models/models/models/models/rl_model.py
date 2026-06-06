# models/rl_model.py
import torch
import torch.nn as nn

class DrugRecommendationRL(nn.Module):
    """
    Conservative Q-Learning (CQL) for offline drug recommendation.
    State: patient embedding, Action: drug set, 
    Reward: clinical outcome proxy (mortality, readmission)
    """
    def __init__(self, state_dim, num_drugs, hidden=256):
        super().__init__()
        # Q-network: estimates value of adding each drug
        self.q_net = nn.Sequential(
            nn.Linear(state_dim + num_drugs, hidden),
            nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, num_drugs)
        )
        # Safety critic: penalizes DDI-violating actions
        self.safety_critic = nn.Sequential(
            nn.Linear(state_dim + num_drugs, hidden),
            nn.GELU(), nn.Linear(hidden, 1)
        )
    
    def reward_shaping(self, recommended, ground_truth, ddi_matrix, alpha=0.3):
        """
        Composite reward:
        +1.0  for each correctly recommended drug (TP)
        -0.5  for each missed drug (FN) 
        -0.3  for each unnecessary drug (FP)
        -2.0  for each DDI violation (safety penalty)
        """
        tp = (recommended & ground_truth).sum(dim=-1).float()
        fp = (recommended & ~ground_truth).sum(dim=-1).float()
        fn = (~recommended & ground_truth).sum(dim=-1).float()
        
        # DDI penalty: check recommended pairs against DDI matrix
        ddi_penalty = self._compute_ddi_penalty(recommended, ddi_matrix)
        
        return tp - 0.5 * fp - 0.3 * fn - alpha * ddi_penalty
    
    def _compute_ddi_penalty(self, rec, ddi_matrix):
        # Vectorized DDI check across batch
        rec_f = rec.float()
        co_prescribed = torch.einsum('bi,bj->bij', rec_f, rec_f)
        return (co_prescribed * ddi_matrix.unsqueeze(0)).sum(dim=[-1,-2])