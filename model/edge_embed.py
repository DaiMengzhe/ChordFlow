import torch
import torch.nn as nn
from functools import partial
from model.node_embed import get_index_embedding


def rbf_encode_dist(
        dists,
        min_bin: float = 2.0,
        max_bin: float = 22.0,
        num_bins: int = 33,
) -> torch.Tensor:
    """
    Applies Radial Basis Function encoding to a distance tensor.

    Args:
        dists (torch.Tensor): Tensor of distances, e.g., of shape [B, L, L].
        min_bin (float): The center of the first RBF kernel.
        max_bin (float): The center of the last RBF kernel.
        num_bins (int): The number of RBF kernels.

    Returns:
        torch.Tensor: RBF encoded distances, shape [B, L, L, num_bins].
    """
    device = dists.device
    # 确定RBF核的中心 (mu)
    centers = torch.linspace(min_bin, max_bin, num_bins, device=device)
    centers = centers.view(1, 1, 1, -1)  # Reshape for broadcasting

    # 确定RBF核的宽度 (sigma) - 一个常用的策略
    sigma = (max_bin - min_bin) / (num_bins - 1) if num_bins > 1 else 1.0

    # 扩展输入距离以便进行广播
    dists_expanded = dists.unsqueeze(-1)

    # 应用高斯核函数
    rbf = torch.exp(-((dists_expanded - centers) ** 2) / (2 * sigma ** 2))

    return rbf


def calculate_pair_distances(coords: torch.Tensor) -> torch.Tensor:
    """
    Calculates pairwise distances from a coordinate tensor.

    Args:
        coords (torch.Tensor): Coordinates of shape [B, L, 3].

    Returns:
        torch.Tensor: Pairwise distance matrix of shape [B, L, L].
    """
    # 使用 torch.cdist 是最高效的方式
    # return torch.cdist(coords, coords, p=2)

    # 或者手动计算，这在某些情况下更灵活
    # [B, L, 1, 3] - [B, 1, L, 3] -> [B, L, L, 3]
    delta = coords.unsqueeze(2) - coords.unsqueeze(1)
    dists = torch.sqrt(torch.sum(delta ** 2, dim=-1) + 1e-8)  # 加一个小的eps防止梯度问题
    return dists


class EdgeEmbedder2(nn.Module):

    def __init__(self, prot_edge_embed_cfg):
        super().__init__()

        self.prot_edge_embed_cfg = prot_edge_embed_cfg


        self.projection = nn.Linear(self.prot_edge_embed_cfg.edge_hidden_dim * 2, self.prot_edge_embed_cfg.edge_hidden_dim)
        # self.edge_linear = nn.Linear(self.prot_edge_embed_cfg.edge_input_dim, self.prot_edge_embed_cfg.edge_hidden_dim)

        self.edge_embedder = nn.Sequential(
            nn.Linear(self.prot_edge_embed_cfg.edge_input_dim, self.prot_edge_embed_cfg.edge_hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(self.prot_edge_embed_cfg.edge_hidden_dim * 2, self.prot_edge_embed_cfg.edge_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.prot_edge_embed_cfg.edge_hidden_dim, self.prot_edge_embed_cfg.edge_output_dim),
        )

        # self.ln = nn.LayerNorm(self.prot_edge_embed_cfg.edge_output_dim)

        self.linear_relpos = nn.Linear(self.prot_edge_embed_cfg.edge_hidden_dim, self.prot_edge_embed_cfg.edge_hidden_dim)

        self.index_embedder = partial(
            get_index_embedding, embed_size=self.prot_edge_embed_cfg.edge_index_embed_size
        )


    def _cross_concat(self, feats_1d, num_batch, num_res):
        return (
            torch.cat(
                [
                    torch.tile(feats_1d[:, :, None, :], (1, 1, num_res, 1)),
                    torch.tile(feats_1d[:, None, :, :], (1, num_res, 1, 1)),
                ],
                dim=-1,
            )
            .float()
            .reshape([num_batch, num_res ** 2, -1])
        )


    def forward(self,
                prot_node_embed,
                trans_t, trans_sc, chain_nb,
                ss_type,

                res_idx, edge_mask, fixed_mask=None):
        """
        Args:
            aa: (N, L).
            res_nb: (N, L).
            chain_nb: (N, L).
            pos_atoms:  (N, L, A, 3)
            mask_atoms: (N, L, A)
            trans, sc_trans: (N,L,3)
            structure_mask: (N, L)
            sequence_mask:  (N, L), mask out unknown amino acids to generate.

        Returns:
            (N, L, L, node_dim)
        """
        batch_size, num_res,  = res_idx.size()

        proj_node = self.projection(prot_node_embed)
        pair_feats = [self._cross_concat(proj_node, batch_size, num_res)]


        rel_seq_offset = res_idx[:, :, None] - res_idx[:, None, :]
        rel_seq_offset = rel_seq_offset.reshape([batch_size, num_res ** 2])
        pair_feats.append(self.linear_relpos(self.index_embedder(rel_seq_offset)))

        if self.prot_edge_embed_cfg.embed_self_conditioning:
            dists_t = calculate_pair_distances(trans_t)
            dists_sc = calculate_pair_distances(trans_sc)

            t_dgram_rbf = rbf_encode_dist(
                dists_t,
                self.prot_edge_embed_cfg.min_bin,
                self.prot_edge_embed_cfg.max_bin,
                self.prot_edge_embed_cfg.num_bins,
            )
            sc_dgram_rbf = rbf_encode_dist(
                dists_sc,
                self.prot_edge_embed_cfg.min_bin,
                self.prot_edge_embed_cfg.max_bin,
                self.prot_edge_embed_cfg.num_bins,
            )

            pair_feats.append(t_dgram_rbf.reshape([batch_size, num_res ** 2, -1]))
            pair_feats.append(sc_dgram_rbf.reshape([batch_size, num_res ** 2, -1]))

        # TODO: How to do mask??????
        # pair_feats.append(self._cross_concat(fixed_mask[..., None], batch_size, num_res))

        fixed_feats = self._cross_concat(fixed_mask[..., None], batch_size, num_res)
        pair_feats.append(fixed_feats)
        rel_chain = (chain_nb[:, :, None] == chain_nb[:, None, :]).float()
        pair_feats.append(rel_chain[..., None].reshape([batch_size, num_res ** 2, -1]))

        # ss_type_one_hot = F.one_hot(ss_type.long(), num_classes=3).float()

        # pair_feats.append(self._cross_concat(ss_type_one_hot, batch_size, num_res))

        edge_embed = torch.concat(pair_feats, dim=-1)
        # edge_embed = self.edge_linear(edge_embed)

        edge_embed = self.edge_embedder(edge_embed)
        # edge_embed = self.ln(edge_embed)

        edge_embed = edge_embed.reshape([batch_size, num_res, num_res, -1])
        edge_embed = edge_embed * edge_mask.unsqueeze(-1)

        return edge_embed
