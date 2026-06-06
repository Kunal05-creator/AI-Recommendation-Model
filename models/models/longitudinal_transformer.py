# models/longitudinal_transformer.py
import torch.nn as nn

class LongitudinalTransformer(nn.Module):
    def __init__(self, vocab_sizes, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        self.diag_embed = nn.EmbeddingBag(vocab_sizes['diag'], d_model)
        self.proc_embed = nn.EmbeddingBag(vocab_sizes['proc'], d_model)
        self.lab_embed  = nn.Linear(vocab_sizes['lab'], d_model)
        self.time_encoder = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=512, dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, diag_seq, proc_seq, lab_seq, time_gaps, mask):
        visit_repr = (
            self.diag_embed(diag_seq) +
            self.proc_embed(proc_seq) +
            self.lab_embed(lab_seq) +
            self.time_encoder(time_gaps.unsqueeze(-1))
        )
        out = self.transformer(visit_repr, src_key_padding_mask=mask)
        return self.norm(out[:, -1, :])