# models/graph_encoders.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn

class DualGraphDrugEncoder(nn.Module):
    def __init__(self, num_drugs, num_diseases, embed_dim=128):
        super().__init__()
        self.drug_embed = nn.Embedding(num_drugs, embed_dim)
        
        # DDI graph: learns to suppress co‑prescribing unsafe pairs
        self.ddi_conv1 = pyg_nn.GATConv(embed_dim, embed_dim, heads=4, concat=False)
        self.ddi_conv2 = pyg_nn.GATConv(embed_dim, embed_dim, heads=4, concat=False)
        
        # Drug‑Disease graph: learns indication patterns
        self.indication_conv = pyg_nn.HeteroConv({
            ('drug', 'treats', 'disease'): pyg_nn.SAGEConv(embed_dim, embed_dim),
            ('disease', 'treated_by', 'drug'): pyg_nn.SAGEConv(embed_dim, embed_dim),
        })
        
        self.fusion = nn.Linear(embed_dim * 2, embed_dim)
    
    def forward(self, ddi_edge_index, indication_data):
        x = self.drug_embed.weight
        
        # DDI‑aware embeddings
        x_ddi = F.elu(self.ddi_conv1(x, ddi_edge_index))
        x_ddi = self.ddi_conv2(x_ddi, ddi_edge_index)
        
        # Indication‑aware embeddings
        x_ind = self.indication_conv(indication_data.x_dict, indication_data.edge_index_dict)['drug']
        
        return self.fusion(torch.cat([x_ddi, x_ind], dim=-1))