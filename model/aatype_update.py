
import torch
import torch.nn as nn



class ProteinFeatures_ori(nn.Module):
    def __init__(self, edge_features, num_positional_embeddings=16,
                 num_rbf=16, top_k=30, augment_eps=0.,):
        """ Extract protein features """
        super(ProteinFeatures, self).__init__()
        self.edge_features = edge_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings

        self.embeddings = PositionalEncodings(num_positional_embeddings)
        edge_in = num_positional_embeddings + num_rbf * 25
        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X, mask, eps=1E-6):
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1. - mask_2D) * D_max
        D_neighbors, E_idx = torch.topk(D_adjust, np.minimum(self.top_k, X.shape[1]), dim=-1, largest=False)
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
        D_A_B = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)  # [B, L, L]
        D_A_B_neighbors = gather_edges(D_A_B[:, :, :, None], E_idx)[:, :, :, 0]  # [B,L,K]
        RBF_A_B = self._rbf(D_A_B_neighbors)
        return RBF_A_B

    def forward(self, X, mask, residue_idx, chain_labels):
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

        RBF_all = []
        RBF_all.append(self._rbf(D_neighbors))  # Ca-Ca
        RBF_all.append(self._get_rbf(N, N, E_idx))  # N-N
        RBF_all.append(self._get_rbf(C, C, E_idx))  # C-C
        RBF_all.append(self._get_rbf(O, O, E_idx))  # O-O
        RBF_all.append(self._get_rbf(Cb, Cb, E_idx))  # Cb-Cb
        RBF_all.append(self._get_rbf(Ca, N, E_idx))  # Ca-N
        RBF_all.append(self._get_rbf(Ca, C, E_idx))  # Ca-C
        RBF_all.append(self._get_rbf(Ca, O, E_idx))  # Ca-O
        RBF_all.append(self._get_rbf(Ca, Cb, E_idx))  # Ca-Cb
        RBF_all.append(self._get_rbf(N, C, E_idx))  # N-C
        RBF_all.append(self._get_rbf(N, O, E_idx))  # N-O
        RBF_all.append(self._get_rbf(N, Cb, E_idx))  # N-Cb
        RBF_all.append(self._get_rbf(Cb, C, E_idx))  # Cb-C
        RBF_all.append(self._get_rbf(Cb, O, E_idx))  # Cb-O
        RBF_all.append(self._get_rbf(O, C, E_idx))  # O-C
        RBF_all.append(self._get_rbf(N, Ca, E_idx))  # N-Ca
        RBF_all.append(self._get_rbf(C, Ca, E_idx))  # C-Ca
        RBF_all.append(self._get_rbf(O, Ca, E_idx))  # O-Ca
        RBF_all.append(self._get_rbf(Cb, Ca, E_idx))  # Cb-Ca
        RBF_all.append(self._get_rbf(C, N, E_idx))  # C-N
        RBF_all.append(self._get_rbf(O, N, E_idx))  # O-N
        RBF_all.append(self._get_rbf(Cb, N, E_idx))  # Cb-N
        RBF_all.append(self._get_rbf(C, Cb, E_idx))  # C-Cb
        RBF_all.append(self._get_rbf(O, Cb, E_idx))  # O-Cb
        RBF_all.append(self._get_rbf(C, O, E_idx))  # C-O
        RBF_all = torch.cat(tuple(RBF_all), dim=-1)

        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]  # [B, L, K]

        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None,
                                                :]) == 0).long()  # find self vs non-self interaction
        E_chains = gather_edges(d_chains[:, :, :, None], E_idx)[:, :, :, 0]
        E_positional = self.embeddings(offset.long(), E_chains)
        E = torch.cat((E_positional, RBF_all), -1)
        E = self.edge_embedding(E)
        E = self.norm_edges(E)
        return E, E_idx



# class AATypePredict(nn.Module):
#     def __init__(self, aa_pred_cfg):
#         super().__init__()
#         # self.model_cfg = model_cfg
#         self.aa_pred_cfg = aa_pred_cfg
#
#         edge_embed_dim = self.aa_pred_cfg.edge_embed_dim
#
#         num_heads = self.aa_pred_cfg.num_heads
#         dropout = self.aa_pred_cfg.dropout
#         node_embed_dim = self.aa_pred_cfg.node_embed_dim + 20
#         hidden_dim = self.aa_pred_cfg.hidden_dim
#         self.chunk_size = self.aa_pred_cfg.chunk_size
#
#         self.edge2node_embed_dim = Linear(edge_embed_dim, node_embed_dim, init='relu', bias=True)
#         # nn.init.xavier_uniform_(self.edge2node_embed_dim.weight)
#         # nn.init.zeros_(self.edge2node_embed_dim.bias)
#
#         self.cross_attention = FlashCrossAttention(dim=node_embed_dim, hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
#         # self.conv1 = ConvTransform(embed_dim, 1)
#         self.aatype_pred_se = nn.Sequential(
#             Linear(node_embed_dim, edge_embed_dim, init='relu'),
#             nn.LayerNorm(edge_embed_dim),
#             Linear(edge_embed_dim, edge_embed_dim // 2, init='relu'),
#         )
#
#         self.aatype_pred = nn.Linear(edge_embed_dim // 2, 21)
#         nn.init.xavier_uniform_(self.aatype_pred.weight)
#         nn.init.zeros_(self.aatype_pred.bias)
#
#     @torch.jit.ignore
#     def _chunk(self,
#                seq: torch.Tensor,
#                context: torch.Tensor,
#                chunk_size: int,
#                ) -> torch.Tensor:
#         return chunk_layer(
#             self.cross_attention,
#             {"seq": seq, "context": context},
#             chunk_size=chunk_size,
#             no_batch_dims=1,
#         )
#
#
#     def _process_embeddings(self, pred_logits, node_embed, edge_embed, chunk_size):
#
#         # pred_logits  [B nres 20]
#
#         node_embed = torch.cat([node_embed, pred_logits], dim=-1)
#         edge_embed = self.edge2node_embed_dim(edge_embed)
#
#
#         if chunk_size is not None:
#             node_embed = self._chunk(node_embed, edge_embed, chunk_size)
#         else:
#             node_embed = self.cross_attention(node_embed, edge_embed)
#
#         node_embed_tmp = self.aatype_pred_se(node_embed)
#         pred_logits = self.aatype_pred(node_embed_tmp)
#         pred_aatypes = pred_logits.clone()
#         pred_aatypes[:, :, -1] = 1e-7
#         final_aatypes = torch.argmax(pred_aatypes, dim=-1)
#         final_aatypes = torch.clamp(final_aatypes, min=0, max=19)
#
#         return final_aatypes, pred_aatypes[..., :-1]
#
#     def forward(self, pred_logits, node_embed, edge_embed, chunk_size):
#         batch_size, n_res, _, edge_dim = edge_embed.shape
#         edge_embed = edge_embed.reshape(batch_size, n_res * n_res, edge_dim)
#         return self._process_embeddings(pred_logits, node_embed, edge_embed, chunk_size)
#
#
# if __name__ == '__main__':
#     class ModelConfig:
#         class AAPredConfig:
#             edge_embed_dim = 64
#             num_heads = 4
#             dropout = 0.1
#             node_embed_dim = 32
#             hidden_dim = 32
#             chunk_size = 16
#
#         aa_pred_cfg = AAPredConfig()
#
#     model_cfg = ModelConfig()
#
#     aatype_model = AATypePredict(model_cfg).to('cuda:0')
#
#     batch_size = 16
#     n_res = 384
#     node_dim = 32
#     edge_dim = 64
#     node_embed = torch.randn(batch_size, n_res, node_dim).to('cuda:0')
#     edge_embed = torch.randn(batch_size, n_res, n_res, edge_dim).to('cuda:0')
#     chunk_size = 16
#
#     final_aatypes, pred_aatypes = aatype_model(node_embed, edge_embed, chunk_size)
#     print(final_aatypes)
#     print(final_aatypes.shape)
#     print(pred_aatypes.shape)
#
#
#
#
# class ConvTransform(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=1):
#         super(ConvTransform, self).__init__()
#         self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
#
#     def forward(self, x):
#         # x: [batch_size, n_res, n_atoms, dim]
#         batch_size, n_res, n_atoms, dim = x.shape
#         x = x.view(batch_size * n_res, n_atoms, dim)  # [batch_size * n_res, n_atoms, dim]
#         x = x.permute(0, 2, 1)  # [batch_size * n_res, dim, n_atoms]
#         x = self.conv(x)  # [batch_size * n_res, dim, 1]
#         x = x.squeeze(-1)  # [batch_size * n_res, dim]
#         x = x.view(batch_size, n_res, dim)  # [batch_size, n_res, dim]
#         return x

import numpy as np
from torch.nn import functional as F
from model.LightGNN import ComposableGNN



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
    # Features [B,N,N,C] at Neighbor indices [B,N,K] => Neighbor features [B,N,K,C]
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
                 num_boundary_features=3):  # <--- MODIFICATION: 添加新参数
        """ Extract protein features """
        super(ProteinFeatures, self).__init__()
        self.edge_features = edge_features
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.num_rbf = num_rbf
        self.num_positional_embeddings = num_positional_embeddings
        self.num_boundary_features = num_boundary_features  # <--- MODIFICATION: 保存参数

        self.embeddings = PositionalEncodings(num_positional_embeddings)

        # <--- MODIFICATION: 更新输入维度以包含边界特征
        edge_in = num_positional_embeddings + num_rbf * 25 + self.num_boundary_features

        self.edge_embedding = nn.Linear(edge_in, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, X, mask, eps=1E-10):
        mask_2D = torch.unsqueeze(mask, 1) * torch.unsqueeze(mask, 2)
        dX = torch.unsqueeze(X, 1) - torch.unsqueeze(X, 2)
        D = mask_2D * torch.sqrt(torch.sum(dX ** 2, 3) + eps)
        D_max, _ = torch.max(D, -1, keepdim=True)
        D_adjust = D + (1. - mask_2D) * D_max
        # 确保 top_k 不超过序列长度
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
        D_A_B = torch.sqrt(torch.sum((A[:, :, None, :] - B[:, None, :, :]) ** 2, -1) + 1e-6)  # [B, L, L]
        D_A_B_neighbors = gather_edges(D_A_B[:, :, :, None], E_idx)[:, :, :, 0]  # [B,L,K]
        RBF_A_B = self._rbf(D_A_B_neighbors)
        return RBF_A_B

    # <--- MODIFICATION: 添加新的私有方法来创建边界特征
    def _create_boundary_features(self, fixed_mask, knn_indices):
        """
        Creates one-hot encoded boundary features for edges.
        [1,0,0] for rec-rec, [0,1,0] for interface, [0,0,1] for bind-bind.
        """
        B, L, K = knn_indices.shape

        #
        src_types = fixed_mask.unsqueeze(-1).expand(-1, -1, K)
        input_for_gather = fixed_mask.unsqueeze(2).expand(-1, -1, K)

        # 目标节点类型
        dst_types = torch.gather(input_for_gather, 1, knn_indices)

        # 类型求和: rec-rec=2, interface=1, bind-bind=0
        type_sum = src_types + dst_types

        edge_categories = torch.zeros_like(type_sum)
        edge_categories[type_sum == 2] = 2
        edge_categories[type_sum == 1] = 1
        edge_categories[type_sum == 0] = 0

        # One-hot编码
        boundary_feats = F.one_hot(edge_categories.long(), num_classes=self.num_boundary_features).float()
        return boundary_feats

    # <--- MODIFICATION: 更新 forward 签名以接收 fixed_mask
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

        # <--- MODIFICATION: 在这里调用新方法创建边界特征
        # E_idx 计算出来后，就可以立即生成边界特征
        E_boundary = self._create_boundary_features(fixed_mask, E_idx)

        # ... (RBF计算部分保持不变)
        RBF_all = []
        RBF_all.append(self._rbf(D_neighbors))  # Ca-Ca
        RBF_all.append(self._get_rbf(N, N, E_idx))  # N-N
        RBF_all.append(self._get_rbf(C, C, E_idx))  # C-C
        RBF_all.append(self._get_rbf(O, O, E_idx))  # O-O
        RBF_all.append(self._get_rbf(Cb, Cb, E_idx))  # Cb-Cb
        RBF_all.append(self._get_rbf(Ca, N, E_idx))  # Ca-N
        RBF_all.append(self._get_rbf(Ca, C, E_idx))  # Ca-C
        RBF_all.append(self._get_rbf(Ca, O, E_idx))  # Ca-O
        RBF_all.append(self._get_rbf(Ca, Cb, E_idx))  # Ca-Cb
        RBF_all.append(self._get_rbf(N, C, E_idx))  # N-C
        RBF_all.append(self._get_rbf(N, O, E_idx))  # N-O
        RBF_all.append(self._get_rbf(N, Cb, E_idx))  # N-Cb
        RBF_all.append(self._get_rbf(Cb, C, E_idx))  # Cb-C
        RBF_all.append(self._get_rbf(Cb, O, E_idx))  # Cb-O
        RBF_all.append(self._get_rbf(O, C, E_idx))  # O-C
        RBF_all.append(self._get_rbf(N, Ca, E_idx))  # N-Ca
        RBF_all.append(self._get_rbf(C, Ca, E_idx))  # C-Ca
        RBF_all.append(self._get_rbf(O, Ca, E_idx))  # O-Ca
        RBF_all.append(self._get_rbf(Cb, Ca, E_idx))  # Cb-Ca
        RBF_all.append(self._get_rbf(C, N, E_idx))  # C-N
        RBF_all.append(self._get_rbf(O, N, E_idx))  # O-N
        RBF_all.append(self._get_rbf(Cb, N, E_idx))  # Cb-N
        RBF_all.append(self._get_rbf(C, Cb, E_idx))  # C-Cb
        RBF_all.append(self._get_rbf(O, Cb, E_idx))  # O-Cb
        RBF_all.append(self._get_rbf(C, O, E_idx))  # C-O
        RBF_all = torch.cat(tuple(RBF_all), dim=-1)


        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset = gather_edges(offset[:, :, :, None], E_idx)[:, :, :, 0]

        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        E_chains = gather_edges(d_chains[:, :, :, None], E_idx)[:, :, :, 0]
        E_positional = self.embeddings(offset.long(), E_chains)

        # <--- MODIFICATION: 将边界特征拼接到总的边特征张量中
        E = torch.cat((E_positional, RBF_all, E_boundary), -1)

        E = self.edge_embedding(E)
        E = self.norm_edges(E)
        return E, E_idx


def scatter_mean(x, batch_idx):
    l, bsz = len(batch_idx), batch_idx.max().item() + 1
    d = x.size(-1)
    batch_idx = batch_idx.unsqueeze(0).T

    mask = (
        torch.zeros(l, bsz)
        .to(x.device)
        .scatter_(
            dim=1, index=batch_idx, src=torch.ones_like(batch_idx, dtype=torch.float32)
        )
    )
    bcount = mask.sum(dim=0)
    mask = mask.unsqueeze(-1).expand(-1, -1, d)  # i, bsz, d
    # masking
    x = x.unsqueeze(1).expand(-1, bsz, -1) * mask
    # average
    x = x.sum(dim=0) / bcount.unsqueeze(1)
    return x

class StructureAwareSequenceHead(nn.Module):
    def __init__(self, node_dim, edge_dim, num_classes=21):
        """
        A specialized head for predicting amino acid types.

        Args:
            node_dim (int): Dimension of the input node_embed and internal embeddings.
            edge_dim (int): Dimension of the internal edge embeddings.
            gnn_layers (int): Number of layers in the refinement GNN.
            num_classes (int): Number of amino acid types to predict (usually 20).
        """
        super().__init__()


        self.geometry_feature_extractor = ProteinFeatures(
            edge_features=edge_dim,
        )


        self.node_embed_projection = nn.Linear(node_dim, edge_dim)

        self.geometry_edge_projection = nn.Linear(edge_dim, edge_dim)

        self.refinement_gnn = ComposableGNN(
            num_layers=10,
            d_emb=edge_dim,
            n_heads=4,
            dropout=0.1
        )

        # 4. 最终的分类头
        self.classification_head = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU(),
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, num_classes)
        )

    def forward(self, node_embed, atom4, node_mask, res_idx, chain_idx,
            fixed_mask):
        """
        Args:
            node_embed (Tensor): [B, L, D_node], a high-level embedding from the main model.
            final_frames (Tensor): The most up-to-date frame information.
            receptor_mask (Tensor): [B, L], boolean mask for receptor residues.
            binder_mask (Tensor): [B, L], boolean mask for binder residues.

        Returns:
            Tensor: [B, L, 20], logits for amino acid types.
        """



        # 1. 准备初始节点特征
        # 直接使用主干网络的高层语义信息，并进行投影
        B, L, D_node = node_embed.shape
        initial_node_features = self.node_embed_projection(node_embed)


        # b. 提取显式的几何边特征和图连接性 (近邻索引)
        # 这里的mask应该是receptor和binder的总和，表示所有有效的残基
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


        # 将准备好的节点和边特征送入专门的GNN
        # GNN的作用是让每个节点基于其精确的几何环境和高层语义来更新自身状态
        refined_node_embeddings, _ = self.refinement_gnn(
            node=x,
            edge=final_edge_features,
            edge_index=edge_index,
            batch_idx=batch_map,
            # mask=node_mask
        )
        refined_node_embeddings = refined_node_embeddings.reshape(B, L, -1) * node_mask[:, :, None]  # 保持与输入mask一致

        # 在经过GNN精修后的节点嵌入上进行最终的氨基酸类型预测
        aatype_logits = self.classification_head(refined_node_embeddings)

        return aatype_logits
