import torch
import torch.nn as nn

class DrugRecommendationModel(nn.Module):
    def __init__(self, diag_size, proc_size, drug_size, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.drug_size = drug_size

        # Embeddings
        self.diag_embed = nn.Embedding(diag_size, embed_dim, padding_idx=0)
        self.proc_embed = nn.Embedding(proc_size, embed_dim, padding_idx=0)
        self.drug_embed = nn.Embedding(drug_size, embed_dim, padding_idx=0)
        self.age_embed = nn.Linear(1, embed_dim)
        self.gender_embed = nn.Embedding(2, embed_dim)

        # Project visit features to embed_dim
        self.visit_proj = nn.Linear(embed_dim * 5, embed_dim)

        # GRU (bidirectional, 2 layers, dropout)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True,
                          bidirectional=True, num_layers=2, dropout=0.3)

        # Attention over visits (RETAIN style)
        self.attn = nn.Linear(hidden_dim * 2, 1)

        # Output layer
        self.drug_out = nn.Linear(hidden_dim * 2, drug_size)
        self.dropout = nn.Dropout(0.3)

    def encode_visit(self, diag, proc, drugs, age, gender):
        device = next(self.parameters()).device
        if len(diag) == 0: diag = [0]
        if len(proc) == 0: proc = [0]
        if len(drugs) == 0: drugs = [0]

        diag_t = torch.tensor(diag, dtype=torch.long, device=device)
        diag_emb = self.diag_embed(diag_t).mean(0)
        proc_t = torch.tensor(proc, dtype=torch.long, device=device)
        proc_emb = self.proc_embed(proc_t).mean(0)
        drug_t = torch.tensor(drugs, dtype=torch.long, device=device)
        drug_emb = self.drug_embed(drug_t).mean(0)
        age_t = torch.tensor([[age]], dtype=torch.float32, device=device)
        age_emb = self.age_embed(age_t).squeeze(0)
        gender_t = torch.tensor([gender], dtype=torch.long, device=device)
        gender_emb = self.gender_embed(gender_t).squeeze(0)

        visit = torch.cat([diag_emb, proc_emb, drug_emb, age_emb, gender_emb])
        return self.dropout(self.visit_proj(visit))

    def forward(self, history):
        device = next(self.parameters()).device
        visits = []
        for v in history:
            visits.append(self.encode_visit(v["diag"], v["proc"], v["drugs"], v["age"], v["gender"]))
        visits = torch.stack(visits).unsqueeze(0)  # (1, seq_len, embed_dim)

        # Reverse sequence (RETAIN style)
        rev = torch.flip(visits, dims=[1])
        out_rev, _ = self.gru(rev)
        out = torch.flip(out_rev, dims=[1])        # (1, seq_len, hidden*2)

        # Attention over visits
        attn_weights = torch.softmax(self.attn(out).squeeze(-1), dim=1)
        patient_repr = torch.sum(attn_weights.unsqueeze(-1) * out, dim=1)

        # Drug logits
        logits = self.drug_out(patient_repr)
        return logits, None, attn_weights