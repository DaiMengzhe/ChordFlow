import math
from typing import List

import torch
import torch.nn as nn

from data.common.rigid_utils import Rigid
from model.base_layers import Linear


def permute_final_dims(tensor: torch.Tensor, inds: List[int]):
    zero_index = -1 * len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])


def flatten_final_dims(tensor: torch.Tensor, no_dims: int):
    return tensor.reshape(tensor.shape[:-no_dims] + (-1,))


def ipa_point_weights_init_(weights):
    with torch.no_grad():
        weights.fill_(0.541324854612918)


def radial_gaussian(x, mean, scale):
    return torch.exp(-0.5 * (((x - mean) / scale) ** 2))


def apply_residual_update(base, update, training):
    if training:
        return update + base
    base += update
    return base


class RadialBasisLayer(nn.Module):
    def __init__(self, num_points, output_dim, num_kernels=3):
        super().__init__()

        if num_kernels != 3:
            raise ValueError("RadialBasisLayer currently expects exactly 3 kernels.")

        spacing_power = 2.0
        max_dist = 120
        max_anchor = max_dist ** (1 / spacing_power)
        anchors = torch.linspace(0, max_anchor, num_kernels + 1) ** spacing_power
        kernel_scales = (anchors[1:] - anchors[:-1]) / 2.2
        kernel_means = anchors[1:] / 2

        self.kernel_means = nn.Parameter(
            kernel_means[None].repeat(num_points, 1),
            requires_grad=True,
        )
        self.kernel_scales = nn.Parameter(
            kernel_scales[None].repeat(num_points, 1),
            requires_grad=True,
        )
        self.proj = Linear(num_points * num_kernels, output_dim, bias=False)

    def forward(self, distances):
        mean = self.kernel_means[None, None, None].abs()
        scale = self.kernel_scales[None, None, None].abs() + 0.5
        radial_features = (
            radial_gaussian(distances[..., None], mean, scale).flatten(-2) - 0.5
        ) * math.sqrt(9)
        return self.proj(radial_features)


class GeometryPointMixer(nn.Module):
    def __init__(self, num_points_in, num_points_out, bias=False):
        super().__init__()

        self.num_points_in = num_points_in
        self.num_points_out = num_points_out
        self.use_bias = bias

        if num_points_in == num_points_out:
            self.proj = Linear(num_points_in, num_points_in, bias=False, init="final")
        else:
            self.proj = Linear(num_points_in, num_points_out, bias=False)

        if self.use_bias:
            self.bias = nn.Parameter(torch.zeros(num_points_out, 3))

    def forward(self, points):
        if self.num_points_in == self.num_points_out:
            point_update = self.proj(points.transpose(-2, -1)).transpose(-2, -1)
            if self.use_bias:
                point_update = point_update + self.bias[None]
            return apply_residual_update(points, point_update, self.training)

        mixed_points = self.proj(points.transpose(-2, -1)).transpose(-2, -1)
        if self.use_bias:
            mixed_points = mixed_points + self.bias[None]
        return mixed_points


class GeometryEnhancedInvariantPointAttention(nn.Module):
    def __init__(self, ipa_conf, inf: float = 1e5, eps: float = 1e-8):
        super().__init__()

        self.c_s = ipa_conf.c_s
        self.c_z = ipa_conf.c_z
        self.c_hidden = ipa_conf.c_hidden
        self.no_heads = ipa_conf.no_heads
        self.inf = inf
        self.eps = eps

        hc = self.c_hidden * self.no_heads
        self.linear_q = Linear(self.c_s, hc)
        self.linear_kv = Linear(self.c_s, 2 * hc)
        self.linear_b = Linear(self.c_z, self.no_heads)

        self.no_qk_points = ipa_conf.no_qk_points
        self.no_v_points = ipa_conf.no_v_points
        hpq = self.no_heads * self.no_qk_points * 3
        hpkv = self.no_heads * (self.no_qk_points + self.no_v_points) * 3
        self.linear_q_points = Linear(self.c_s, hpq)
        self.linear_kv_points = Linear(self.c_s, hpkv)

        self.head_weights = nn.Parameter(torch.zeros(self.no_heads))
        ipa_point_weights_init_(self.head_weights)

        self.no_direction_points = getattr(ipa_conf, "no_direction_points", 4)
        hpv = self.no_heads * self.no_direction_points * 3
        self.linear_q_direction = Linear(self.c_s, hpv)
        self.linear_k_direction = Linear(self.c_s, hpv)

        self.no_geometry_points = ipa_conf.no_qk_points * 2
        self.radial_basis_k = 3
        self.g_dim = ipa_conf.c_z
        self.linear_geo_query_points = Linear(self.c_s, self.no_geometry_points * 3)
        self.linear_geo_value_points = Linear(self.c_s, self.no_geometry_points * 3)
        self.geo_point_mixer = GeometryPointMixer(
            self.no_geometry_points * 2,
            self.no_geometry_points,
        )
        self.radial_basis = RadialBasisLayer(
            self.no_geometry_points,
            self.g_dim,
            num_kernels=self.radial_basis_k,
        )
        self.s_pt_layer_norm = nn.LayerNorm(self.c_s)

        self.geometric_feature_dim = self.g_dim + 4
        self.geometric_mlp = nn.Sequential(
            Linear(self.geometric_feature_dim, self.c_hidden),
            nn.ReLU(),
            Linear(self.c_hidden, self.no_heads),
        )

        self.down_z = Linear(self.c_z, self.c_z // 4)
        concat_out_dim = self.c_z // 4 + self.c_hidden + self.no_v_points * 4
        self.linear_out = Linear(
            self.no_heads * concat_out_dim,
            self.c_s,
            init="final",
        )

        self.softmax = nn.Softmax(dim=-1)
        self.softplus = nn.Softplus()

    def forward(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        r: Rigid,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.linear_q(s).view(*s.shape[:-1], self.no_heads, self.c_hidden)
        kv = self.linear_kv(s)
        k, v = torch.split(kv, kv.shape[-1] // 2, dim=-1)
        k = k.view(*s.shape[:-1], self.no_heads, self.c_hidden)
        v = v.view(*s.shape[:-1], self.no_heads, self.c_hidden)

        q_pts_local = self.linear_q_points(s).view(
            *s.shape[:-1],
            self.no_heads,
            self.no_qk_points,
            3,
        )
        q_pts = r[..., None, None].apply(q_pts_local)

        kv_pts_local = self.linear_kv_points(s).view(*s.shape[:-1], self.no_heads, -1, 3)
        kv_pts = r[..., None, None].apply(kv_pts_local)
        k_pts, v_pts = torch.split(
            kv_pts,
            [self.no_qk_points, self.no_v_points],
            dim=-2,
        )

        rot_mats = r.get_rots().get_rot_mats()
        q_direction_local = self.linear_q_direction(s).view(
            *s.shape[:-1],
            self.no_heads,
            self.no_direction_points,
            3,
        )
        k_direction_local = self.linear_k_direction(s).view(
            *s.shape[:-1],
            self.no_heads,
            self.no_direction_points,
            3,
        )
        # Rotate learned local directions into the global frame, as Rigid.apply does.
        q_direction = torch.einsum("...ij,...hvj->...hvi", rot_mats, q_direction_local)
        k_direction = torch.einsum("...ij,...hvj->...hvi", rot_mats, k_direction_local)

        pt_displacement = q_pts.unsqueeze(-4) - k_pts.unsqueeze(-5)
        pt_dist_sq = torch.sum(pt_displacement**2, dim=-1)
        head_weights = self.softplus(self.head_weights)
        pt_scale = math.sqrt(1.0 / (4 * self.no_qk_points * 9.0 / 2))
        pt_att = -0.5 * torch.sum(
            pt_dist_sq * (head_weights * pt_scale).view(1, 1, 1, -1, 1),
            dim=-1,
        )

        s_pt_normed = self.s_pt_layer_norm(s)
        query_geometry_points = self.linear_geo_query_points(s_pt_normed).view(
            *s.shape[:-1],
            self.no_geometry_points,
            3,
        )
        value_geometry_points = self.linear_geo_value_points(s_pt_normed).view(
            *s.shape[:-1],
            self.no_geometry_points,
            3,
        )

        paired_rigids = r[:, :, None].decompose(r[:, None, :])
        paired_value_points = paired_rigids[:, :, :, None].apply(
            value_geometry_points[:, None],
        )
        geometry_point_input = torch.cat(
            [
                paired_value_points,
                query_geometry_points[:, :, None].expand(-1, -1, s.shape[1], -1, -1),
            ],
            dim=-2,
        )
        geometry_field = self.geo_point_mixer(geometry_point_input) + paired_value_points
        geometry_distance = geometry_field.norm(dim=-1)
        geometry_context = self.radial_basis(geometry_distance)

        q_direction_mean = q_direction.mean(dim=-2)
        k_direction_mean = k_direction.mean(dim=-2)
        translations = r.get_trans()
        backbone_displacement = translations.unsqueeze(-2) - translations.unsqueeze(-3)

        displacement_by_head = backbone_displacement.unsqueeze(-2)
        q_direction_by_head = q_direction_mean.unsqueeze(2)
        k_direction_by_head = k_direction_mean.unsqueeze(1)

        dist_sq = torch.sum(displacement_by_head**2, dim=-1).expand(
            -1,
            -1,
            -1,
            self.no_heads,
        )
        dot_disp_q = torch.sum(displacement_by_head * q_direction_by_head, dim=-1)
        dot_disp_k = torch.sum(displacement_by_head * k_direction_by_head, dim=-1)
        dot_q_k = torch.sum(q_direction_by_head * k_direction_by_head, dim=-1)

        direction_invariant_features = torch.stack(
            [dist_sq, dot_disp_q, dot_disp_k, dot_q_k],
            dim=-1,
        )

        geometry_context = geometry_context.unsqueeze(-2).expand(
            *geometry_context.shape[:-1],
            self.no_heads,
            -1,
        )
        fused_features = torch.cat(
            [geometry_context, direction_invariant_features],
            dim=-1,
        )
        geometric_bias = self.geometric_mlp(fused_features)

        a = torch.einsum("bihc,bjhc->bhij", q, k) * (1 / math.sqrt(self.c_hidden))
        pair_bias = self.linear_b(z)
        a += permute_final_dims(pair_bias, (2, 0, 1))
        a += permute_final_dims(pt_att, (2, 0, 1))
        a += permute_final_dims(torch.mean(geometric_bias, dim=-1), (2, 0, 1))

        square_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)
        square_mask = self.inf * (square_mask.float() - 1)
        a += square_mask.unsqueeze(-3)
        a = self.softmax(a)

        o = torch.einsum("bhij,bjhc->bihc", a, v)
        o_pt_einsum = torch.einsum("bhij,bjhpc->bihpc", a, v_pts)
        o_pt = r[..., None, None].invert_apply(o_pt_einsum)
        o_pt_dists = torch.sqrt(torch.sum(o_pt**2, dim=-1) + self.eps)
        o_pt_norm_feats = flatten_final_dims(o_pt_dists, 2)
        pair_z_down = self.down_z(z)
        o_pair = torch.einsum("bhij,bijc->bihc", a, pair_z_down)
        o_pt_flat = o_pt.reshape(*o_pt.shape[:-3], -1, 3)

        o_feats = [
            flatten_final_dims(o, 2),
            *torch.unbind(o_pt_flat, dim=-1),
            o_pt_norm_feats,
            flatten_final_dims(o_pair, 2),
        ]
        return self.linear_out(torch.cat(o_feats, dim=-1))


class InvariantPointAttention(nn.Module):
    """Standard IPA in the attention ablation, with its trained point layout."""

    def __init__(self, ipa_conf):
        super().__init__()
        c = ipa_conf
        self.heads, self.hidden = c.no_heads, c.c_hidden
        self.query_points, self.value_points = c.no_qk_points, c.no_v_points
        self.linear_q = Linear(c.c_s, self.heads * self.hidden)
        self.linear_kv = Linear(c.c_s, self.heads * self.hidden * 2)
        self.linear_q_points = Linear(c.c_s, self.heads * self.query_points * 3)
        self.linear_kv_points = Linear(c.c_s, self.heads * (self.query_points + self.value_points) * 3)
        self.linear_b = Linear(c.c_z, self.heads)
        self.down_z = Linear(c.c_z, c.c_z // 4)
        self.head_weights = nn.Parameter(torch.zeros(self.heads))
        ipa_point_weights_init_(self.head_weights)
        width = self.hidden + 4 * self.value_points + c.c_z // 4
        self.linear_out = Linear(self.heads * width, c.c_s, init="final")

    def forward(self, s, z, r, mask):
        batch, length = s.shape[:2]
        shape = (batch, length, self.heads)
        q = self.linear_q(s).view(*shape, self.hidden)
        k, v = self.linear_kv(s).view(*shape, 2 * self.hidden).chunk(2, dim=-1)

        def points(projection):
            # The standard IPA checkpoint stores separate x, y and z blocks.
            local = torch.stack(projection(s).chunk(3, dim=-1), dim=-1)
            return r[..., None].apply(local).reshape(*shape, -1, 3)

        qp = points(self.linear_q_points)
        kp, vp = points(self.linear_kv_points).split([self.query_points, self.value_points], dim=-2)
        distance = (qp[:, :, None] - kp[:, None]).square().sum(dim=(-1, -2))
        scale = nn.functional.softplus(self.head_weights) / math.sqrt(3 * self.query_points * 4.5)
        logits = torch.einsum("bihd,bjhd->bijh", q, k) / math.sqrt(3 * self.hidden)
        logits = logits + self.linear_b(z) / math.sqrt(3) - 0.5 * distance * scale
        valid = mask[:, :, None] * mask[:, None]
        weights = (logits + 1e5 * (valid[..., None] - 1)).softmax(dim=2)
        scalar = torch.einsum("bijh,bjhd->bihd", weights, v)
        local = r[..., None, None].invert_apply(torch.einsum("bijh,bjhpc->bihpc", weights, vp))
        norms = (local.square().sum(-1) + 1e-8).sqrt()
        pair = torch.einsum("bijh,bijc->bihc", weights, self.down_z(z))
        return self.linear_out(torch.cat([
            scalar.flatten(2), *local.flatten(2, 3).unbind(-1), norms.flatten(2), pair.flatten(2)
        ], dim=-1))


class StructureModuleTransition(nn.Module):
    def __init__(self, c):
        super().__init__()

        self.linear_1 = Linear(c, c, init="relu")
        self.linear_2 = Linear(c, c, init="relu")
        self.linear_3 = Linear(c, c, init="final")
        self.relu = nn.ReLU()
        self.ln = nn.LayerNorm(c)

    def forward(self, s):
        s_initial = s
        s = self.linear_1(s)
        s = self.relu(s)
        s = self.linear_2(s)
        s = self.relu(s)
        s = self.linear_3(s)
        s = self.ln(s + s_initial)
        return s


class EdgeTransition(nn.Module):
    def __init__(
        self,
        *,
        node_embed_size: int,
        edge_embed_in: int,
        edge_embed_out: int,
        num_layers: int = 2,
        node_dilation: int = 2,
    ):
        super().__init__()

        bias_embed_size = node_embed_size // node_dilation
        self.initial_embed = Linear(node_embed_size, bias_embed_size, init="relu")
        hidden_size = bias_embed_size * 2 + edge_embed_in

        trunk_layers = []
        for _ in range(num_layers):
            trunk_layers.append(Linear(hidden_size, hidden_size, init="relu"))
            trunk_layers.append(nn.ReLU())
        self.trunk = nn.Sequential(*trunk_layers)

        self.final_layer = Linear(hidden_size, edge_embed_out, init="final")
        self.layer_norm = nn.LayerNorm(edge_embed_out)

    def forward(self, node_embed: torch.Tensor, edge_embed: torch.Tensor) -> torch.Tensor:
        projected_node_embed = self.initial_embed(node_embed)
        batch_size, num_res, _ = projected_node_embed.shape

        left_node_embed = projected_node_embed[:, :, None, :].expand(
            -1,
            -1,
            num_res,
            -1,
        )
        right_node_embed = projected_node_embed[:, None, :, :].expand(
            -1,
            num_res,
            -1,
            -1,
        )
        pairwise_node_features = torch.cat([left_node_embed, right_node_embed], dim=-1)
        merged_input = torch.cat([edge_embed, pairwise_node_features], dim=-1)

        batch, num_nodes, _, hidden_dim = merged_input.shape
        merged_input_flat = merged_input.view(-1, hidden_dim)
        trunk_output = self.trunk(merged_input_flat)
        final_output_flat = self.final_layer(trunk_output + merged_input_flat)
        return self.layer_norm(final_output_flat).view(batch, num_nodes, num_nodes, -1)


class BackboneUpdate(nn.Module):
    def __init__(self, c_s, use_rot_updates):
        super().__init__()

        update_dim = 6 if use_rot_updates else 3
        self.linear = Linear(c_s, update_dim, init="final")

    def forward(self, s: torch.Tensor):
        return self.linear(s)


__all__ = [
    "BackboneUpdate",
    "EdgeTransition",
    "GeometryEnhancedInvariantPointAttention",
    "GeometryPointMixer",
    "InvariantPointAttention",
    "RadialBasisLayer",
    "StructureModuleTransition",
]
