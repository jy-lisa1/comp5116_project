import torch
from torch import nn


class BeePlantMultiLabelNN(nn.Module):
    def __init__(
        self,
        num_species: int,
        num_genera: int,
        num_families: int,
        num_numeric: int,
        num_labels: int,
        sp_emb_dim: int = 32,
        gen_emb_dim: int = 16,
        fam_emb_dim: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        #map categorical IDs to dense embeddings
        self.sp_emb = nn.Embedding(num_species, sp_emb_dim, padding_idx=0)
        self.gen_emb = nn.Embedding(num_genera, gen_emb_dim, padding_idx=0)
        self.fam_emb = nn.Embedding(num_families, fam_emb_dim, padding_idx=0)

        in_dim = sp_emb_dim + gen_emb_dim + fam_emb_dim + num_numeric
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    #forward pass of the model, takes in species, genus, family IDs and numeric features, concatenates their embeddings and passes through MLP to get logits for each label(each ID tensor produces an embedding of shape (batch_size, 1210)
    def forward(self, sp_id, gen_id, fam_id, num_x):
        x = torch.cat(
            [
                self.sp_emb(sp_id),
                self.gen_emb(gen_id),
                self.fam_emb(fam_id),
                num_x,
            ],
            dim=-1,
        )
        return self.mlp(x) #Runs 2 Linear -> ReLU -> Dropout blocks

