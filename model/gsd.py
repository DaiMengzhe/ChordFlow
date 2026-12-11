"""Geometry-conditioned sequence decoder (GSD) for ChordFlow.

Edges encode 25 ordered N/CA/C/O/virtual-CB distances, relative residue
positions and receptor/binder boundaries.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
from model.gsd_graph import GSDGraphNetwork

class PositionalEncodings(nn.Module):
    def __init__(self, num_embeddings, max_relative_feature=32):
        super(PositionalEncodings, self).__init__()
        self.num_embeddings = num_embeddings
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2*max_relative_feature+1+1, num_embeddings)

    def forward(self, offset, mask):
        d = torch.clip(offset + self.max_relative_feature, 0, 2*self.max_relative_feature)*mask + (1-mask)*(2*self.max_relative_feature+1)
        d_onehot = torch.nn.functional.one_hot(d, 2*self.max_relative_feature+1+1)
        E = self.linear(d_onehot.float())
        return E

def gather_edges(edges, neighbor_idx):

    neighbors = neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    edge_features = torch.gather(edges, 2, neighbors)
    return edge_features

def knn_to_sparse_graph(
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        knn_indices: torch.Tensor,
        mask: torch.Tensor = None
):
    """
    Converts graph data from k-NN format to sparse format for GNN libraries.
    This version assumes knn_indices already points to valid nodes within the original L length.
    It properly handles masking and batching.
    """
    B, L, D_node = node_feats.shape
    _B, _L, K, D_edge = edge_feats.shape
    device = node_feats.device

    if mask is None:
        mask = torch.ones(B, L, dtype=torch.bool, device=device)
    nodes_per_graph = mask.sum(dim=1)
    offset_per_graph = torch.zeros_like(nodes_per_graph)
    offset_per_graph[1:] = torch.cumsum(nodes_per_graph, dim=0)[:-1]

    num_total_nodes = mask.sum()
    global_node_indices = torch.arange(num_total_nodes, device=device)
    global_idx_map = torch.full((B, L), -1, dtype=torch.long, device=device)
    global_idx_map[mask] = global_node_indices

    src_local = torch.arange(L, device=device).view(1, L, 1).expand(B, L, K)
    dst_local = knn_indices
    valid_edge_mask_src = mask.unsqueeze(-1).expand(B, L, K)

    batch_idx_for_edges = torch.arange(B, device=device).view(B, 1, 1).expand(B, L, K)

    src_global = global_idx_map[batch_idx_for_edges[valid_edge_mask_src], src_local[valid_edge_mask_src]]
    dst_global = global_idx_map[batch_idx_for_edges[valid_edge_mask_src], dst_local[valid_edge_mask_src]]

    final_valid_edge_mask = (dst_global != -1)

    src_final = src_global[final_valid_edge_mask]
    dst_final = dst_global[final_valid_edge_mask]

    edge_index = torch.stack([src_final, dst_final], dim=0)
    x = node_feats[mask]

    edge_attr_intermediate = edge_feats[valid_edge_mask_src]
    edge_attr = edge_attr_intermediate[final_valid_edge_mask]

    batch_map_flat = torch.arange(B, device=device).view(B, 1).expand(B, L)
    batch_map = batch_map_flat[mask]

    return x, edge_index, edge_attr, batch_map

class ProteinFeatures(nn.Module):
    def __init__(self, edge_features, num_positional_embeddings=16,
                 num_rbf=16, top_k=30, augment_eps=0.,
                 num_boundary_features=3):
        """ Extract protein features """
        super(ProteinFeatures, self).__init__()
        self.edge_features = edge_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings
        self.num_boundary_features = num_boundary_features

        self.embeddings = PositionalEncodings(num_positional_embeddings)

        edge_in = num_positional_embeddings + num_rbf * 25 + self.num_boundary_features

        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X, mask, eps=1E-10):
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_adjust = D.masked_fill(~mask_2D.bool(), torch.finfo(D.dtype).max)

        k = min(self.top_k, X.shape[1])
        D_neighbors, E_idx = torch.topk(D_adjust, k, dim=-1, largest=False)
        return D_neighbors, E_idx

    def _rbf(self, D):
        device = D.device
        D_min, D_max, D_count = 2., 22., self.num_rbf
        D_mu = torch.linspace(D_min, D_max, D_count, device=device)
        D_mu = D_mu.view([1, 1, 1, -1])
        D_sigma = (D_max - D_min) / D_count
        D_expand = torch.unsqueeze(D, -1)
        RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
        return RBF

    def _get_rbf(self, A, B, E_idx):
        D_A_B = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)
        D_A_B_neighbors = gather_edges(D_A_B[:, :, :, None], E_idx)[:, :, :, 0]
        RBF_A_B = self._rbf(D_A_B_neighbors)
        return RBF_A_B

    def _create_boundary_features(self, fixed_mask, knn_indices):
        """
        Creates one-hot encoded boundary features for edges.
        [1,0,0] for rec-rec, [0,1,0] for interface, [0,0,1] for bind-bind.
        """
        B, L, K = knn_indices.shape

        src_types = fixed_mask.unsqueeze(-1).expand(-1, -1, K)
        input_for_gather = fixed_mask.unsqueeze(2).expand(-1, -1, K)

        dst_types = torch.gather(input_for_gather, 1, knn_indices)

        type_sum = src_types + dst_types

        edge_categories = torch.zeros_like(type_sum)
        edge_categories[type_sum == 2] = 2
        edge_categories[type_sum == 1] = 1
        edge_categories[type_sum == 0] = 0

        boundary_feats = F.one_hot(edge_categories.long(), num_classes=self.num_boundary_features).float()
        return boundary_feats

    def forward(self, X, mask, residue_idx, chain_labels, fixed_mask):
        if self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X)

        b = X[:, :, 1, :] - X[:, :, 0, :]
        c = X[:, :, 2, :] - X[:, :, 1, :]
        a = torch.cross(b, c, dim=-1)
        Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X[:, :, 1, :]
        Ca = X[:, :, 1, :]
        N = X[:, :, 0, :]
        C = X[:, :, 2, :]
        O = X[:, :, 3, :]

        D_neighbors, E_idx = self._dist(Ca, mask)

        E_boundary = self._create_boundary_features(fixed_mask, E_idx)

        RBF_all = []
        RBF_all.append(self._rbf(D_neighbors))
        RBF_all.append(self._get_rbf(N, N, E_idx))
        RBF_all.append(self._get_rbf(C, C, E_idx))
        RBF_all.append(self._get_rbf(O, O, E_idx))
        RBF_all.append(self._get_rbf(Cb, Cb, E_idx))
        RBF_all.append(self._get_rbf(Ca, N, E_idx))
        RBF_all.append(self._get_rbf(Ca, C, E_idx))
        RBF_all.append(self._get_rbf(Ca, O, E_idx))
        RBF_all.append(self._get_rbf(Ca, Cb, E_idx))
        RBF_all.append(self._get_rbf(N, C, E_idx))
        RBF_all.append(self._get_rbf(N, O, E_idx))
        RBF_all.append(self._get_rbf(N, Cb, E_idx))
        RBF_all.append(self._get_rbf(Cb, C, E_idx))
        RBF_all.append(self._get_rbf(Cb, O, E_idx))
        RBF_all.append(self._get_rbf(O, C, E_idx))
        RBF_all.append(self._get_rbf(N, Ca, E_idx))
        RBF_all.append(self._get_rbf(C, Ca, E_idx))
        RBF_all.append(self._get_rbf(O, Ca, E_idx))
        RBF_all.append(self._get_rbf(Cb, Ca, E_idx))
        RBF_all.append(self._get_rbf(C, N, E_idx))
        RBF_all.append(self._get_rbf(O, N, E_idx))
        RBF_all.append(self._get_rbf(Cb, N, E_idx))
        RBF_all.append(self._get_rbf(C, Cb, E_idx))
        RBF_all.append(self._get_rbf(O, Cb, E_idx))
        RBF_all.append(self._get_rbf(C, O, E_idx))
        RBF_all = torch.cat(tuple(RBF_all), dim=-1)

        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]

        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        E_chains = gather_edges(d_chains[:, :, :, None], E_idx)[:, :, :, 0]
        E_positional = self.embeddings(offset.long(), E_chains)

        E = torch.cat((E_positional, RBF_all, E_boundary), -1)

        E = self.edge_embedding(E)
        E = self.norm_edges(E)
        return E, E_idx

class GeometryConditionedSequenceDecoder(nn.Module):
    def __init__(self, node_dim, edge_dim, num_classes=21, num_layers=10):
        """
        Decode amino-acid identities from residue features and backbone geometry.

        Args:
            node_dim (int): Dimension of the input node_embed and internal embeddings.
            edge_dim (int): Dimension of the internal edge embeddings.
            num_classes (int): Number of amino acid types to predict (20 amino acids plus the mask token).
        """
        super().__init__()

        self.geometry_feature_extractor = ProteinFeatures(
            edge_features=edge_dim,
        )

        self.node_embed_projection = nn.Linear(node_dim, edge_dim)

        self.geometry_edge_projection = nn.Linear(edge_dim, edge_dim)

        self.refinement_gnn = GSDGraphNetwork(
            num_layers=num_layers,
            d_emb=edge_dim,
            n_heads=4,
            dropout=0.1
        )

        self.classification_head = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU(),
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, num_classes)
        )

    def forward(self, node_embed, atom4, node_mask, res_idx, chain_idx,
            fixed_mask):
        """Return [B, L, 21] logits; fixed_mask is 0 for target, 1 for design.

        atom4 contains N, CA, C and O coordinates in angstroms. node_mask
        marks valid residues; padded positions receive zero logits.
        """

        B, L, D_node = node_embed.shape
        initial_node_features = self.node_embed_projection(node_embed)

        geometry_edge_features, edge_indices = self.geometry_feature_extractor(
            atom4, node_mask, residue_idx=res_idx, chain_labels=chain_idx, fixed_mask=fixed_mask
        )
        x, edge_index, edge_attr, batch_map = knn_to_sparse_graph(
            node_feats=initial_node_features,
            edge_feats=geometry_edge_features,
            knn_indices=edge_indices,
            mask=node_mask.bool(),
        )

        final_edge_features = self.geometry_edge_projection(edge_attr)

        refined_node_embeddings, _ = self.refinement_gnn(
            node=x,
            edge=final_edge_features,
            edge_index=edge_index,
            batch_idx=batch_map,

        )
        dense_embeddings = refined_node_embeddings.new_zeros(
            B, L, refined_node_embeddings.shape[-1]
        )
        dense_embeddings[node_mask.bool()] = refined_node_embeddings
        refined_node_embeddings = dense_embeddings

        aatype_logits = self.classification_head(refined_node_embeddings)

        return aatype_logits * node_mask[..., None]
