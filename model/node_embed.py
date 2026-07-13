import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

def get_type_embedding(types: torch.Tensor, embed_size: int = 21) -> torch.Tensor:
    """Creates a one-hot embedding of the types."""
    return F.one_hot(types, num_classes=embed_size).float()


def get_index_embedding(indices: torch.Tensor, embed_size: int, max_len: int = 2056) -> torch.Tensor:
    """Creates sine / cosine positional embeddings from indices."""
    device = indices.device
    K = torch.arange(embed_size // 2, device=device)

    # Calculate frequencies
    denom = max_len ** (2 * K / embed_size)
    args = indices.unsqueeze(-1) * math.pi / denom

    pos_embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return pos_embedding


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int, max_positions: int = 10000) -> torch.Tensor:
    """Creates sinusoidal timestep embeddings."""
    assert len(timesteps.shape) == 1
    timesteps = timesteps * max_positions
    half_dim = embedding_dim // 2

    emb_scale = math.log(max_positions) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb_scale)

    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

    if embedding_dim % 2 == 1:  # zero pad if odd dimension
        emb = F.pad(emb, (0, 1), mode="constant")

    return emb


class NodeEmbedder(nn.Module):
    def __init__(self, prot_embed_cfg):
        super().__init__()
        self.cfg = prot_embed_cfg

        # Hyperparameters
        self.feat_dim = self.cfg.feat_dim
        self.esm_dim = 2560  # Explicitly naming the magic number
        input_dim = self.cfg.node_input_dim + self.esm_dim
        # input_dim = self.cfg.node_input_dim
        hidden_dim = self.cfg.node_hidden_dim
        output_dim = self.cfg.node_output_dim

        # --- Embeddings ---
        self.hotspots_embed = nn.Embedding(2, self.feat_dim)
        self.chain_embed = nn.Embedding(2, self.feat_dim)
        self.aatype_embedding = nn.Embedding(21, hidden_dim)

        # --- Functional Embedders (Partial functions) ---
        self.timestep_embedder = partial(
            get_timestep_embedding, embedding_dim=self.cfg.time_embed_size
        )
        self.index_embedder = partial(
            get_index_embedding, embed_size=self.cfg.index_embed_size, max_len=2048
        )
        self.type_embedder = partial(
            get_type_embedding, embed_size=self.cfg.type_embed_size
        )

        # --- MLP Network ---
        self.node_embedder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, output_dim * 2),
            nn.ReLU(),
            nn.Linear(output_dim * 2, output_dim),
        )

    def forward(
            self,
            aatypes_t: torch.Tensor,
            aatypes_sc: torch.Tensor,
            ss_type: torch.Tensor,
            res_idx: torch.Tensor,
            chain_idx: torch.Tensor,
            so3_t: torch.Tensor,
            r3_t: torch.Tensor,
            cat_t: torch.Tensor,
            node_mask: torch.Tensor,
            hotspots: torch.Tensor,
            fixed_mask: torch.Tensor,
            esm_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            aatypes_t: (N, L)
            aatypes_sc: (N, L, Type_Dim) One-hot encoded or similar features
            res_idx: (N, L)
            chain_idx: (N, L)
            so3_t, r3_t, cat_t: (N, 1) Timesteps
            node_mask: (N, L)
            hotspots: (N) or (N, L)
            fixed_mask: (N, L)
            esm_embedding: (N, L, 2560)
        """
        batch_size, num_res = fixed_mask.size()

        # 1. Expand masks and indices for concatenation
        fixed_mask_expanded = fixed_mask.unsqueeze(-1)  # (N, L, 1)

        # 2. Process Timestep Embeddings
        # Expand time embeddings from (N, D) to (N, L, D)
        so3_embed = self.timestep_embedder(so3_t.squeeze(-1)).unsqueeze(1).expand(-1, num_res, -1)
        r3_embed = self.timestep_embedder(r3_t.squeeze(-1)).unsqueeze(1).expand(-1, num_res, -1)
        cat_embed = self.timestep_embedder(cat_t.squeeze(-1)).unsqueeze(1).expand(-1, num_res, -1)

        # 3. Process Feature Embeddings
        prot_seq_embed_t = self.aatype_embedding(aatypes_t.long())  # (N, L, D)
        chain_embed = self.chain_embed(chain_idx.long())            # (N, L, D)

        # Hotspots processing: Assuming hotspots input is (N,), expand to (N, L, D)
        # If hotspots is already (N, L), remove the unsqueeze/expand logic.


        hotspot_feat = self.hotspots_embed(hotspots.long())         # (N, D)
        if hotspot_feat.dim() == 2:
            hotspot_feat = hotspot_feat.unsqueeze(1).expand(-1, num_res, -1)

        # 4. Construct Node Features
        # Combine all features. Note: aatypes_sc and esm_embedding are assumed to be ready for cat.
        prot_node_embed = torch.cat(
            [
                prot_seq_embed_t,   # Token embedding
                aatypes_sc,         # Sidechain/Type features
                esm_embedding,      # ESM features
                so3_embed,          # Time embeddings
                r3_embed,
                cat_embed,
                chain_embed,        # Chain ID
                fixed_mask_expanded,# Fixed mask
                hotspot_feat,       # Hotspots
            ],
            dim=-1
        )

        # 5. Add Positional Embeddings
        pos_embed = self.index_embedder(res_idx)

        # Final Concatenation
        node_embed = torch.cat([prot_node_embed, pos_embed], dim=-1).float()

        # 6. MLP Projection
        node_embed = self.node_embedder(node_embed)

        # 7. Apply Mask
        node_embed = node_embed * node_mask.unsqueeze(-1)

        return node_embed
