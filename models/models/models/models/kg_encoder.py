# models/kg_encoder.py
import torch
import torch.nn as nn

class MedicalKGEncoder(nn.Module):
    """
    Embeds entities from a medical KG using TransE/RotatE-style 
    relational learning. Relations: treats, contraindicates, 
    interacts_with, is_a, has_side_effect
    """
    def __init__(self, num_entities, num_relations, embed_dim=128):
        super().__init__()
        self.ent_embed = nn.Embedding(num_entities, embed_dim)
        self.rel_embed = nn.Embedding(num_relations, embed_dim)
        nn.init.uniform_(self.ent_embed.weight, -6/embed_dim**0.5, 6/embed_dim**0.5)
    
    def score(self, h, r, t):
        """RotatE scoring for better relation modeling"""
        h_e = self.ent_embed(h)
        r_e = self.rel_embed(r)
        t_e = self.ent_embed(t)
        # Phase-based rotation in complex space
        h_re, h_im = h_e.chunk(2, dim=-1)
        r_re, r_im = torch.cos(r_e), torch.sin(r_e)
        t_re, t_im = t_e.chunk(2, dim=-1)
        score = (h_re * r_re - h_im * r_im - t_re).norm(dim=-1) + \
                (h_re * r_im + h_im * r_re - t_im).norm(dim=-1)
        return -score
    
    def get_drug_context(self, drug_ids):
        """Retrieve KG-enriched drug representations"""
        return self.ent_embed(drug_ids)