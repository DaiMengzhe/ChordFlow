
import copy
import abc
import torch
import torch.nn as nn
# from torch.xpu import device
import torch.nn.functional as F
from data.common import so3_utils
from data.common import utils as cu
from scipy.spatial.transform import Rotation as R
from data.common.residue_constants import (restype_rigid_group_default_frame,
                                           restype_atom14_to_rigid_group,
                                           restype_atom14_mask,
                                           restype_atom14_rigid_group_positions,
                                           residue_dict,
                                           atom14_to_atom37_map)
from typing import Optional, Tuple
from torch import Tensor






# Flags required to enable jit fusion kernels
torch._C._jit_set_profiling_mode(False)
torch._C._jit_set_profiling_executor(False)
torch._C._jit_override_can_fuse_on_cpu(True)
torch._C._jit_override_can_fuse_on_gpu(True)


def _sample_categorical(probs: Tensor) -> Tensor:

    original_shape = probs.shape
    if len(original_shape) > 2:
        probs = probs.view(-1, original_shape[-1])

    probs = torch.clamp(probs, min=0)
    probs = probs / probs.sum(dim=-1, keepdim=True)

    sampled_indices = torch.multinomial(probs, num_samples=1)

    if len(original_shape) > 2:
        sampled_indices = sampled_indices.view(*original_shape[:-1])

    return sampled_indices.squeeze(-1)



def get_noise(config, dtype=torch.float32):
    if config.noise.type == 'geometric':
        return GeometricNoise(config.noise.sigma_min,
                              config.noise.sigma_max)
    elif config.noise.type == 'loglinear':
        return LogLinearNoise()
    elif config.noise.type == 'cosine':
        return CosineNoise()
    elif config.noise.type == 'cosinesqr':
        return CosineSqrNoise()
    elif config.noise.type == 'linear':
        return Linear(config.noise.sigma_min,
                      config.noise.sigma_max,
                      dtype)
    else:
        raise ValueError(f'{config.noise.type} is not a valid noise')


def binary_discretization(z):
    z_hard = torch.sign(z)
    z_soft = z / torch.norm(z, dim=-1, keepdim=True)
    return z_soft + (z_hard - z_soft).detach()


class Noise(abc.ABC, nn.Module):
    """
    Baseline forward method to get the total + rate of noise at a timestep
    """

    def forward(self, t):
        # Assume time goes from 0 to 1
        return self.total_noise(t), self.rate_noise(t)

    @abc.abstractmethod
    def rate_noise(self, t):
        """
        Rate of change of noise ie g(t)
        """
        pass

    @abc.abstractmethod
    def total_noise(self, t):
        r"""
        Total noise ie \int_0^t g(t) dt + g(0)
        """
        pass


class CosineNoise(Noise):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def rate_noise(self, t):
        cos = (1 - self.eps) * torch.cos(t * torch.pi / 2)
        sin = (1 - self.eps) * torch.sin(t * torch.pi / 2)
        scale = torch.pi / 2
        return scale * sin / (cos + self.eps)

    def total_noise(self, t):
        cos = torch.cos(t * torch.pi / 2)
        return - torch.log(self.eps + (1 - self.eps) * cos)


class CosineSqrNoise(Noise):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def rate_noise(self, t):
        cos = (1 - self.eps) * (
                torch.cos(t * torch.pi / 2) ** 2)
        sin = (1 - self.eps) * torch.sin(t * torch.pi)
        scale = torch.pi / 2
        return scale * sin / (cos + self.eps)

    def total_noise(self, t):
        cos = torch.cos(t * torch.pi / 2) ** 2
        return - torch.log(self.eps + (1 - self.eps) * cos)


class Linear(Noise):
    def __init__(self, sigma_min=0, sigma_max=10, dtype=torch.float32):
        super().__init__()
        self.sigma_min = torch.tensor(sigma_min, dtype=dtype)
        self.sigma_max = torch.tensor(sigma_max, dtype=dtype)

    def rate_noise(self, t):
        return self.sigma_max - self.sigma_min

    def total_noise(self, t):
        return self.sigma_min + t * (self.sigma_max - self.sigma_min)

    def importance_sampling_transformation(self, t):
        f_T = torch.log1p(- torch.exp(- self.sigma_max))
        f_0 = torch.log1p(- torch.exp(- self.sigma_min))
        sigma_t = - torch.log1p(- torch.exp(t * f_T + (1 - t) * f_0))
        return (sigma_t - self.sigma_min) / (
                self.sigma_max - self.sigma_min)


class GeometricNoise(Noise):
    def __init__(self, sigma_min=1e-3, sigma_max=1):
        super().__init__()
        self.sigmas = 1.0 * torch.tensor([sigma_min, sigma_max])

    def rate_noise(self, t):
        return self.sigmas[0] ** (1 - t) * self.sigmas[1] ** t * (
                self.sigmas[1].log() - self.sigmas[0].log())

    def total_noise(self, t):
        return self.sigmas[0] ** (1 - t) * self.sigmas[1] ** t


class LogLinearNoise(Noise):
    """Log Linear noise schedule.

    Built such that 1 - 1/e^(n(t)) interpolates between 0 and
    ~1 when t varies from 0 to 1. Total noise is
    -log(1 - (1 - eps) * t), so the sigma will be
    (1 - eps) * t.
    """

    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.sigma_max = self.total_noise(torch.tensor(1.0))
        self.sigma_min = self.eps + self.total_noise(torch.tensor(0.0))

    def rate_noise(self, t):
        return (1 - self.eps) / (1 - (1 - self.eps) * t)

    def total_noise(self, t):
        return -torch.log1p(-(1 - self.eps) * t)

    def importance_sampling_transformation(self, t):
        f_T = torch.log1p(- torch.exp(- self.sigma_max))
        f_0 = torch.log1p(- torch.exp(- self.sigma_min))
        sigma_t = - torch.log1p(- torch.exp(t * f_T + (1 - t) * f_0))
        t = - torch.expm1(- sigma_t) / (1 - self.eps)
        return t




# import math
# import torch
# import torch.nn.functional as F
#
#
# def get_init_launch_pos(receptor_coords, hotspot_indices, device, push_dist=10.0):
#     """
#     计算 receptor 热点外侧参考点。
#     在当前方案里，这个点不是 binder 的目标点，
#     而是 receptor 整体要对准原点的“外侧参考点”。
#     """
#     if isinstance(hotspot_indices, list):
#         hotspot_indices = torch.tensor(hotspot_indices, device=device)
#
#     hotspot_coords = receptor_coords[hotspot_indices]  # [K,3]
#     hotspot_center = torch.mean(hotspot_coords, dim=0)  # [3]
#
#     dists = torch.norm(receptor_coords - hotspot_center, dim=-1)
#     local_mask = dists < 12.0
#
#     if local_mask.sum() > 0:
#         context_center = torch.mean(receptor_coords[local_mask], dim=0)
#     else:
#         context_center = torch.mean(receptor_coords, dim=0)
#
#     outward_vec = hotspot_center - context_center
#     dist = torch.norm(outward_vec)
#
#     if dist < 1e-3:
#         outward_dir = torch.tensor([1.0, 0.0, 0.0], device=device)
#     else:
#         outward_dir = outward_vec / dist
#
#     launch_pos = hotspot_center + outward_dir * push_dist
#     return launch_pos
#
#
# def build_receptor_ss_template(length, ss_kind, device):
#     """
#     生成短肽 receptor 的 CA-level 初始二级结构模板
#     返回 [L, 3]
#     ss_kind:
#       alpha / helix / h / 1
#       beta / strand / e / 2
#       loop / coil / c / 3
#     """
#     ss_kind = str(ss_kind).lower()
#     coords = []
#
#     if ss_kind in ["alpha", "helix", "h", "1"]:
#         radius = 2.3
#         angle = math.radians(100.0)
#         rise = 1.5
#         for i in range(length):
#             theta = i * angle
#             x = radius * math.cos(theta)
#             y = radius * math.sin(theta)
#             z = i * rise
#             coords.append([x, y, z])
#
#     elif ss_kind in ["beta", "strand", "e", "2"]:
#         for i in range(length):
#             x = i * 3.3
#             y = 1.2 if i % 2 == 0 else -1.2
#             z = 0.0
#             coords.append([x, y, z])
#
#     elif ss_kind in ["loop", "coil", "c", "3"]:
#         for i in range(length):
#             t = i / max(1, length - 1)
#             x = i * 3.0
#             y = 1.5 * math.sin(math.pi * t)
#             z = 1.0 * math.sin(2.0 * math.pi * t)
#             coords.append([x, y, z])
#     else:
#         raise ValueError(f"Unknown ss_kind: {ss_kind}")
#
#     return torch.tensor(coords, dtype=torch.float32, device=device)
#
#
# def center_template_at(template_xyz, center, noise_std=0.2):
#     """
#     template_xyz: [L,3]
#     center: [3]
#     """
#     xyz = template_xyz - template_xyz.mean(dim=0, keepdim=True)
#     xyz = xyz + center[None, :]
#     if noise_std > 0:
#         xyz = xyz + torch.randn_like(xyz) * noise_std
#     return xyz
#
#
# def make_identity_rotmats(length, device):
#     return torch.eye(3, device=device).unsqueeze(0).repeat(length, 1, 1)
#
#
# def expand_receptor_ss_type(ss_type, receptor_len, num_res_all, batch_size, device):
#     """
#     生成 full ss_type tensor: [B, N]
#     receptor 部分按给定类型，binder 默认 loop(3)
#     """
#     ss_map = {
#         "alpha": 1, "helix": 1, "h": 1,
#         "beta": 2, "strand": 2, "e": 2,
#         "loop": 3, "coil": 3, "c": 3,
#         1: 1, 2: 2, 3: 3,
#     }
#     ss_id = ss_map.get(ss_type, 3)
#
#     full_ss = torch.zeros(batch_size, num_res_all, dtype=torch.long, device=device)
#     full_ss[:, :receptor_len] = ss_id
#     full_ss[:, receptor_len:] = 3
#     return full_ss
#
#
# def compute_interface_hotspots(trans, receptor_mask, binder_mask, topk=8):
#     """
#     根据当前复合物界面动态更新 receptor hotspots
#     trans: [B, N, 3]
#     receptor_mask/binder_mask: [B, N] bool
#     return: [B, N] float, 只在 receptor 部分置 1
#     """
#     B, N, _ = trans.shape
#     hotspots = torch.zeros(B, N, device=trans.device, dtype=torch.float32)
#
#     for i in range(B):
#         rec_idx = torch.nonzero(receptor_mask[i]).squeeze(-1)
#         bnd_idx = torch.nonzero(binder_mask[i]).squeeze(-1)
#         if len(rec_idx) == 0 or len(bnd_idx) == 0:
#             continue
#
#         rec_xyz = trans[i, rec_idx]
#         bnd_xyz = trans[i, bnd_idx]
#
#         dist = torch.cdist(rec_xyz, bnd_xyz)  # [Nr, Nb]
#         min_dist, _ = dist.min(dim=1)
#
#         k = min(topk, min_dist.shape[0])
#         chosen_local = torch.topk(-min_dist, k=k).indices
#         chosen_global = rec_idx[chosen_local]
#         hotspots[i, chosen_global] = 1.0
#
#     return hotspots
#
#
# def recenter_complex_by_receptor_com(trans, receptor_mask):
#     """
#     对整个复合物做刚体平移，把 receptor COM 挪到原点。
#     trans: [B, N, 3]
#     receptor_mask: [B, N] bool
#     return:
#       trans_centered: [B, N, 3]
#       rec_com: [B, 1, 3]
#     """
#     receptor_mask_f = receptor_mask.float()
#     rec_com = (trans * receptor_mask_f[..., None]).sum(dim=1, keepdim=True) / (
#             receptor_mask_f.sum(dim=1, keepdim=True).unsqueeze(-1) + 1e-6
#     )
#     return trans - rec_com, rec_com
#
#
# def maybe_recenter_sc(trans_sc, rec_com):
#     """
#     self-conditioning 的 trans_sc 也同步平移。
#     trans_sc: [B, N, 3]
#     rec_com: [B, 1, 3]
#     """
#     return trans_sc - rec_com
#
#
#
#


def centered_gaussian(batch_size, num_res, device):
    # Create a centered gaussian with a standard deviation of 1
    # The gaussian is centered at the origin
    # The gaussian is normalized so that the sum of all values is
    # equal to 1
    noise = torch.randn(batch_size, num_res, 3, device=device)
    return noise - noise.mean(dim=1, keepdim=True)

def centered_gaussian2(num_res, device):
    noise = torch.randn(num_res, 3, device=device)
    return noise - noise.mean(dim=0, keepdim=True)


def uniform_so3(batch_size, num_res, device):
    return torch.tensor(
        R.random(batch_size * num_res).as_matrix(),
        device=device,
        dtype=torch.float32,
    ).reshape(batch_size, num_res, 3, 3)


def trans_fixed_mask(trans_t, trans_1, fixed_mask):

    fixed_mask = fixed_mask.float()
    return trans_t * fixed_mask[..., None] + trans_1 * (1 - fixed_mask[..., None])

def aatypes_fixed_mask(aatypes_t, aatypes_1, fixed_mask):
    fixed_mask = fixed_mask.float()
    return aatypes_t * fixed_mask + aatypes_1 * (1 - fixed_mask)


def rots_fixed_mask(rotmats_t, rotmats_1, fixed_mask):

    fixed_mask = fixed_mask.float()

    return (
        rotmats_t * fixed_mask[..., None, None]
        + rotmats_1 * (1 - fixed_mask[..., None, None])
    )

def compute_leading_zeros_length_optimized(tensor):
    mask = (tensor != 0)
    first_nonzero = mask.int().argmax(dim=-1)
    if mask.any():
        return first_nonzero.item()
    else:
        return tensor.size(0)

class FlowMatcher:

    def __init__(self, config):

        self.config = config
        self.rots_cfg = config.rots
        self.trans_cfg = config.trans
        self.sample_cfg = config.sampling
        self.igso3 = None

        self.n_tokens = self.config.n_token
        self.mask_token_id = self.config.mask_token_id

    @property
    def calc_igso3(self):
        if self.igso3 is None:
            sigma_grid = torch.linspace(0.1, 1.5, 1000)
            self.igso3 = so3_utils.SampleIGSO3(
                1000, sigma_grid, cache_dir='.cache'
            )
        return self.igso3


    def set_device(self, device):
        self.device = device

    def _original_sampling(self,
                           probs: Tensor,  # 原始模型预测概率 (B, L, V)
                           mask_positions: Tensor,  # 布尔张量，标记 MASK 位置 (B, L)
                           aatypes_noisy: Tensor,  # 当前的含噪序列 (B, L)
                           step_size: float,
                           noise_strength: float = 0.0) -> Tensor:  # 噪声通常在更高级的采样器中处理
        """
        一个更清晰的原始采样策略。
        它决定 unmask 一部分 token，并从模型预测中为这些位置采样。
        """
        # 1. 确定要更新（unmask）的位置
        num_masked = mask_positions.sum()
        if num_masked == 0:
            return aatypes_noisy  # 没有 MASK，无需操作

        # 根据 step_size 决定本次要 unmask 的数量
        # 确保至少 unmask 一个，以驱动采样过程
        num_to_unmask = max(1, int(num_masked * step_size))

        # 2. 从所有 MASK 位置中随机选择要 unmask 的子集
        masked_indices = torch.where(mask_positions)
        choice = torch.randperm(num_masked, device=probs.device)[:num_to_unmask]
        unmask_indices = (masked_indices[0][choice], masked_indices[1][choice])

        # 3. 为这些选定的位置进行采样
        # 直接使用模型预测的原始概率分布
        probs_for_unmask = probs[unmask_indices]

        # (可选) 添加均匀噪声以鼓励探索
        if noise_strength > 0:
            uniform_dist = torch.full_like(probs_for_unmask, 1.0 / self.n_tokens)
            probs_for_unmask = (1.0 - noise_strength) * probs_for_unmask + noise_strength * uniform_dist

        sampled_tokens = _sample_categorical(probs_for_unmask)

        # 4. 更新序列
        aatypes_step = aatypes_noisy.clone()
        aatypes_step[unmask_indices] = sampled_tokens

        return aatypes_step

    def _sample_t(self, n, device):
        _eps_t = torch.rand(n, device=device)
        if self.config.antithetic_sampling:
            offset = torch.arange(n, device=device) / n
            _eps_t = (_eps_t / n + offset) % 1
        t = (1 - self.config.sampling_eps) * _eps_t + self.config.sampling_eps
        if self.config.importance_sampling:
            return self.importance_sampling_transformation(t)
        return t

    def importance_sampling_transformation(self, t):
        f_T = torch.log1p(- torch.exp(- self.config.sigma_max))
        f_0 = torch.log1p(- torch.exp(- self.config.sigma_min))
        sigma_t = - torch.log1p(- torch.exp(t * f_T + (1 - t) * f_0))
        return (sigma_t - self.config.sigma_min) / (
                self.config.sigma_max - self.config.sigma_min)

    def sample_aatypes(self, aatypes_1, move_chance, res_mask, fixed_mask):
        """Computes the noisy sample aatypes_t.

            Args:
                aatypes_0: int torch.Tensor with shape (batch_size, num_res), input.
                move_chance: float torch.Tensor with shape (batch_size, 1).
        """
        move_indices = torch.rand(
            *aatypes_1.shape, device=aatypes_1.device
        ) < (1 - move_chance)

        # mask_token_id means 20
        aatypes_t = torch.where(move_indices, self.mask_token_id, aatypes_1)

        aatypes_t = aatypes_fixed_mask(aatypes_t, aatypes_1, fixed_mask)

        return aatypes_t * res_mask

    def _sample_piror(self, *batch_dims):
        return self.mask_token_id * torch.ones(
            *batch_dims, dtype=torch.int64)



    def sample_trans2(self, trans_1, t, res_mask, fixed_mask):
        """
            trans_t = (1 - t) * trans_0 + trans_1 * t
        """
        # sample trans_0 from gaussian noise
        batch_size, num_res = fixed_mask.shape
        trans_0 = []
        for i in range(batch_size):
            binder_num_res = torch.sum(fixed_mask[i]).item()
            trans_nm_0_i = centered_gaussian2(binder_num_res, self.device)
            trans_0_i_tmp = trans_nm_0_i * cu.NM_TO_ANG_SCALE
            trans_0_i = torch.cat([torch.zeros_like(trans_1)[i][:-binder_num_res, :], trans_0_i_tmp], dim=-2)
            trans_0.append(trans_0_i)
        trans_0 = torch.stack(trans_0, dim=0)


        trans_t = (1 - t[..., None]) * trans_0 + t[..., None] * trans_1
        trans_t = trans_fixed_mask(trans_t, trans_1, fixed_mask)

        return trans_t * res_mask[..., None]

    def sample_trans2_optimized(self, trans_1, t, res_mask, fixed_mask):
        """
            trans_t = (1 - t) * trans_0 + trans_1 * t
            (Optimized version)
        """
        batch_size, num_res = fixed_mask.shape
        device = self.device

        # 1. 一次性生成所有可能需要的噪声 (B, N, 3)
        # 原始代码是为每个样本的 binder_num_res 生成噪声，这里我们为所有位置生成
        # trans_nm_0 = centered_gaussian2(batch_size * num_res, device).view(batch_size, num_res, 3)
        noise = torch.randn(batch_size, num_res, 3, device=device)
        # 2. 在 dim=1 (Residue) 维度去均值，确保每个样本独立归零
        trans_nm_0 = noise - noise.mean(dim=1, keepdim=True)
        # 2. 缩放噪声
        trans_0_tmp = trans_nm_0 * cu.NM_TO_ANG_SCALE

        # 3. 使用 fixed_mask 直接屏蔽掉非 binder 部分的噪声
        # fixed_mask (B, N) -> fixed_mask[..., None] (B, N, 1)
        # (B, N, 1) * (B, N, 3) -> (B, N, 3)，利用广播特性
        # fixed_mask 中为 False (或 0) 的位置，其对应的噪声会被置零。
        trans_0 = trans_0_tmp * fixed_mask.float().unsqueeze(-1)

        # 后续操作保持不变，它们已经是向量化的
        trans_t = (1 - t[..., None]) * trans_0 + t[..., None] * trans_1
        trans_t = trans_fixed_mask(trans_t, trans_1, fixed_mask)

        # 去中心化
        # TODO: I don't Know
        # trans_center = torch.sum(trans_t, dim=1) / num_res
        # trans_t = trans_t - trans_center[:, None, :]

        return trans_t * res_mask[..., None]



    def sample_rotmats2(self, rotmats_1, t, res_mask, fixed_mask):

        """
            rotmats_t = (1 - t) * rotmats_0 + rotmats_1 * t
        """
        # sample rotmats_0 from uniform SO3
        batch_size, num_res = res_mask.shape
        rotmats_0 = []
        for i in range(batch_size):
            binder_num_res = torch.sum(fixed_mask[i]).item()

            noisy_rotmats_i = self.calc_igso3.sample(
                torch.tensor([1.5]),
                binder_num_res,
            ).to(self.device)
            noisy_rotmats_i = noisy_rotmats_i.reshape(binder_num_res, 3, 3)
            identity = torch.eye(3, device=self.device)
            noisy_identity_i = identity.repeat(num_res - binder_num_res, 1, 1)
            noisy_rotmats_i = torch.cat([noisy_identity_i, noisy_rotmats_i], dim=0)
            rotmats_0_i = torch.einsum(
                "...ij,...jk->...ik",
                rotmats_1[i],
                noisy_rotmats_i,
            )
            rotmats_0.append(rotmats_0_i)
        rotmats_0 = torch.stack(rotmats_0, dim=0)


        so3_schedule = self.rots_cfg.train_schedule
        if so3_schedule == "exp":
            so3_t = 1 - torch.exp(-t * self.rots_cfg.exp_rate)
        elif so3_schedule == "linear":
            so3_t = t

        rotmats_t = so3_utils.geodesic_t(
            so3_t[..., None],
            rotmats_1,
            rotmats_0,
        )
        identity = torch.eye(3, device=self.device)
        res_mask = res_mask.float()
        rotmats_t = (
                rotmats_t * res_mask[..., None, None]
                + identity[None, None] * (1 - res_mask[..., None, None])
        )

        return rots_fixed_mask(rotmats_t, rotmats_1, fixed_mask)

    def sample_rotmats2_optimized(self, rotmats_1, t, res_mask, fixed_mask):
        """
            rotmats_t = (1 - t) * rotmats_0 + rotmats_1 * t
            (Optimized version)
        """
        batch_size, num_res = res_mask.shape
        device = self.device

        # 1. 一次性为所有 (B, N) 位置采样旋转矩阵
        num_samples = batch_size * num_res
        noisy_rotmats_all = self.calc_igso3.sample(
            torch.tensor([1.5]),  # 假设参数固定
            num_samples,
        ).to(device)
        noisy_rotmats_all = noisy_rotmats_all.view(batch_size, num_res, 3, 3)

        # 2. 创建一个 (B, N, 3, 3) 的单位矩阵张量
        identity = torch.eye(3, device=device).reshape(1, 1, 3, 3)
        identity_batch = identity.expand(batch_size, num_res, -1, -1)

        # 3. 使用 torch.where 根据 fixed_mask 选择
        # fixed_mask (B, N) -> (B, N, 1, 1) 以便广播
        # 条件为 True (是 binder) 的位置，使用采样的 noisy_rotmats_all
        # 条件为 False (不是 binder) 的位置，使用单位矩阵
        mask_expanded = fixed_mask.unsqueeze(-1).unsqueeze(-1)
        noisy_rotmats = torch.where(mask_expanded, noisy_rotmats_all, identity_batch)

        # 4. 一次性应用所有旋转 (使用批处理矩阵乘法)
        # (B, N, 3, 3) @ (B, N, 3, 3) -> (B, N, 3, 3)
        rotmats_0 = torch.matmul(rotmats_1, noisy_rotmats)

        # 后续操作保持不变
        so3_schedule = self.rots_cfg.train_schedule
        if so3_schedule == "exp":
            so3_t = 1 - torch.exp(-t * self.rots_cfg.exp_rate)
        elif so3_schedule == "linear":
            so3_t = t

        rotmats_t = so3_utils.geodesic_t(
            so3_t[..., None],
            rotmats_1,
            rotmats_0,
        )
        identity_const = torch.eye(3, device=device)
        res_mask_float = res_mask.float()
        rotmats_t = (
                rotmats_t * res_mask_float[..., None, None]
                + identity_const[None, None] * (1 - res_mask_float[..., None, None])
        )

        return rots_fixed_mask(rotmats_t, rotmats_1, fixed_mask)

    def sample_t(self, num_batch):
        t = torch.rand(num_batch, device=self.device)
        return t * (1 - 2 * self.config.min_t) + self.config.min_t

    def sample_batch(self, batch):
        noisy_batch = copy.deepcopy(batch)

        # [batch_size n_res 3]
        trans_1 = batch['trans_1']

        # [batch_size n_res 3 3]
        rotmats_1 = batch['rotmats_1']

        aatypes_1 = batch['aatypes_1']

        # [batch_size n_res]
        res_mask = batch['res_mask']
        fixed_mask = batch['fixed_mask']
        batch_size, num_res = res_mask.shape

        # [batch_size, 1]

        separate_t = self.config.separate_t
        if separate_t:
            u = torch.rand((batch_size,), device=self.device)
            forward_fold_mask = (u < 0.1).float()
            inverse_fold_mask = (u < 0.5).float() * \
                (u >= 0.1).float()

            normal_structure_t = self.sample_t(batch_size)
            inverse_fold_structure_t = torch.ones((batch_size,), device=self.device)
            normal_cat_t = self.sample_t(batch_size)
            forward_fold_cat_t = torch.ones((batch_size,), device=self.device)

            # If we are forward folding, then cat_t should be 1
            # If we are inverse folding or codesign then cat_t should be uniform
            cat_t = forward_fold_mask * forward_fold_cat_t + (1 - forward_fold_mask) * normal_cat_t
            # cat_t = self.sample_t(batch_size)

            # If we are inverse folding, then structure_t should be 1
            # If we are forward folding or codesign then structure_t should be uniform
            structure_t = inverse_fold_mask * inverse_fold_structure_t + (1 - inverse_fold_mask) * normal_structure_t
            # for inverse folding
            # structure_t = torch.ones((batch_size,), device=self.device)

            so3_t = structure_t[:, None]
            r3_t = structure_t[:, None]
            cat_t = cat_t[:, None]
        else:
            t = self._sample_t(batch_size, device=self.device)[:, None]

            so3_t = t
            r3_t = t
            cat_t = t
        noisy_batch['so3_t'] = so3_t
        noisy_batch['r3_t'] = r3_t
        noisy_batch['cat_t'] = cat_t

        # noisy_batch['dsigma'] = dsigma

        fixed_mask_bool = fixed_mask.bool()
        if self.trans_cfg.sampling:
            trans_t = self.sample_trans2_optimized(
                trans_1, r3_t, res_mask, fixed_mask_bool
            )
        else:
            trans_t = trans_1

        if torch.any(torch.isnan(trans_t)):
            raise ValueError('NaN in trans_t during sampling')
        noisy_batch['trans_t'] = trans_t

        if self.rots_cfg.sampling:
            rotmats_t = self.sample_rotmats2_optimized(
                rotmats_1, so3_t, res_mask, fixed_mask_bool
            )
        else:
            rotmats_t = rotmats_1

        if torch.any(torch.isnan(rotmats_t)):
            raise ValueError('NaN in rotmats_t during sampling')
        noisy_batch['rotmats_t'] = rotmats_t

        if self.sample_cfg.sample_aatypes:
            aatypes_t = self.sample_aatypes(
                aatypes_1, cat_t, res_mask, fixed_mask_bool
            )
        else:
            aatypes_t = aatypes_1

        noisy_batch['aatypes_t'] = aatypes_t

        aatypes_sc = torch.zeros_like(
            aatypes_1)[..., None].repeat(1, 1, self.n_tokens)
        aatypes_sc[..., -1] = 1.
        logits = torch.nn.functional.one_hot(
            aatypes_1.long(),
            num_classes=self.n_tokens
        )
        noisy_batch['aatypes_sc'] = torch.where(
            fixed_mask_bool[..., None], aatypes_sc, logits
        )

        trans_sc = torch.zeros_like(trans_1)
        noisy_batch['trans_sc'] = torch.where(fixed_mask_bool[..., None], trans_sc, trans_1)

        return noisy_batch


    def trans_vector_field(self, t, trans_1, trans_t):
        return (trans_1 - trans_t) / (1 - t)


    def reverse_trans(self, delta_t, t, trans_1, trans_t):
        assert delta_t > 0

        # trans_1 = torch.where(fixed_mask[..., None], trans_1, trans_0)

        trans_vf = self.trans_vector_field(t, trans_1, trans_t)
        return trans_t + trans_vf * delta_t


    def reverse_rots(self, delta_t, t, rotmats_1, rotmats_t):
        so3_schedule = self.rots_cfg.sample_schedule
        if so3_schedule == "exp":
            scaling = self.rots_cfg.exp_rate
        elif so3_schedule == "linear":
            scaling = 1 / (1 - t)
        else:
            raise ValueError(f"Unknown schedule {so3_schedule}")

        # rotmats_1 = torch.where(fixed_mask[..., None, None], rotmats_1, rotmats_0)

        return so3_utils.geodesic_t(
            delta_t * scaling, rotmats_1, rotmats_t
        )


    def _purity_step_sampler(self, aatypes_noisy, model_logits, step_size, current_time):
        # 同样，将参数对应起来
        d_t = step_size
        t = current_time[0].item()
        logits_1 = model_logits
        aatypes_t = aatypes_noisy

        # --- 以下是代码一的完整实现 ---
        batch_size, num_res, S = logits_1.shape
        assert aatypes_t.shape == (batch_size, num_res)
        assert S == 21
        # assert self._aatypes_cfg.interpolant_type == "masking"
        device = logits_1.device

        logits_1_wo_mask = logits_1[:, :, 0:-1] # (B, D, S-1)
        pt_x1_probs = F.softmax(logits_1_wo_mask / self.config.temp, dim=-1) # (B, D, S-1)
        # step_probs = (d_t * pt_x1_probs * (1/(1-t))).clamp(max=1) # (B, D, S-1)
        max_logprob = torch.max(torch.log(pt_x1_probs), dim=-1)[0] # (B, D)
        # bias so that only currently masked positions get chosen to be unmasked
        max_logprob = max_logprob - (aatypes_t != 20).float() * 1e9
        sorted_max_logprobs_idcs = torch.argsort(max_logprob, dim=-1, descending=True) # (B, D)

        unmask_probs = (d_t * torch.tensor((1 + 20 * t) / (1-t), device=device)).clamp(max=1)

        number_to_unmask = torch.binomial(count=torch.count_nonzero(aatypes_t == 20, dim=-1).float(),
                                          prob=unmask_probs)
        unmasked_samples = torch.multinomial(pt_x1_probs.view(-1, S-1), num_samples=1).view(batch_size, num_res)

        # Vectorized version of:
        # for b in range(B):
        #     for d in range(D):
        #         if d < number_to_unmask[b]:
        #             aatypes_t[b, sorted_max_logprobs_idcs[b, d]] = unmasked_samples[b, sorted_max_logprobs_idcs[b, d]]

        D_grid = torch.arange(num_res, device=device).view(1, -1).repeat(batch_size, 1)
        mask1 = (D_grid < number_to_unmask.view(-1, 1)).float()
        inital_val_max_logprob_idcs = sorted_max_logprobs_idcs[:, 0].view(-1, 1).repeat(1, num_res)
        masked_sorted_max_logprobs_idcs = (mask1 * sorted_max_logprobs_idcs + (1-mask1) * inital_val_max_logprob_idcs).long()
        mask2 = torch.zeros((batch_size, num_res), device=device)
        mask2.scatter_(dim=1, index=masked_sorted_max_logprobs_idcs, src=torch.ones((batch_size, num_res), device=device))
        unmask_zero_row = (number_to_unmask == 0).view(-1, 1).repeat(1, num_res).float()
        mask2 = mask2 * (1 - unmask_zero_row)
        aatypes_t = aatypes_t * (1 - mask2) + unmasked_samples * mask2

        # re-mask
        u = torch.rand(batch_size, num_res, device=self.device)
        re_mask_mask = (u < d_t * 20).float()
        aatypes_t = aatypes_t * (1 - re_mask_mask) + 20 * re_mask_mask

        return aatypes_t.long() # aatypes_t 在函数内部被原地修改或重新赋值



    def reverse_aatypes_refactored2(
            self,
            aatypes_noisy: Tensor,  # 当前时间步的含噪（或masked）序列 x_t1
            model_logits: Tensor,  # 模型对 x_1 的预测 logits (B, L, V)
            step_size: float,  # 时间步长 (dt > 0)
            current_time: Tensor,  # 当前时间 t_1 (从0到1)
            confident_score: Tensor,
            # noise_strength 主要用于 'original' 采样器
            noise_strength: float = 0.1,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        基于流匹配统一时间步的反向过程，集成了多种采样策略。
        - Diffusion-based samplers (mdlm, remdm-*, forward-backward) 使用概率转移公式。
        - 'original' sampler 使用经典的掩码-替换策略。
        """
        # 1. 设置时间和信号/噪声率 (用于 Diffusion-based samplers)
        # -----------------------------------------------------------------
        if current_time.ndim > 1:
            current_time = current_time.squeeze(-1)
        assert current_time.ndim == 1, "current_time 必须是一维张量。"

        t_1 = current_time.view(-1, 1, 1)
        t_2 = (current_time + step_size).clamp(max=1.0).view(-1, 1, 1)

        alpha_t = t_1
        alpha_s = t_2
        noise_rate_t = 1.0 - alpha_t
        noise_rate_s = 1.0 - alpha_s

        aatypes_0_prob = F.softmax(model_logits, dim=-1)
        sampler = self.config.sampling.sampler
        eta = self.config.sampling.eta


        if sampler == 'purity':
            return self._purity_step_sampler(
                aatypes_noisy, model_logits, step_size, current_time
            ), confident_score

        if sampler == 'flow_matching':
            # --- Flow Matching 采样逻辑 ---
            stochasticity = self.config.sampling.get('stochasticity', 0.3)
            temperature = self.config.sampling.get('temperature', 1.0)

            relative_t = current_time.view(-1, 1)  # (B, 1)
            relative_dt = torch.tensor(step_size, device=aatypes_noisy.device)

            is_last_step = (relative_t + relative_dt).max() >= 1.0

            denominator = (1.0 - relative_t).clamp(min=1e-9)
            unmask_threshold = (relative_dt / denominator).clamp(max=1.0)

            if stochasticity > 0:
                unmask_threshold *= 1 + stochasticity * (1 - relative_t)
                unmask_threshold = unmask_threshold.clamp(max=1.0)

            candidate_samples = torch.distributions.Categorical(
                logits=model_logits / temperature
            ).sample()  # (B, L)

            was_masked = (aatypes_noisy == self.mask_token_id)
            rand_matrix_unmask = torch.rand_like(aatypes_noisy, dtype=torch.float32)
            will_unmask = (rand_matrix_unmask < unmask_threshold) & was_masked

            aatypes_step = aatypes_noisy.clone()
            aatypes_step[will_unmask] = candidate_samples[will_unmask]

            # 执行 Remasking
            if stochasticity > 0 and not is_last_step:
                remask_threshold = relative_dt * stochasticity
                rand_matrix_remask = torch.rand_like(aatypes_noisy, dtype=torch.float32)
                # 注意：~was_masked 是在 unmasking *之前* 的状态，这是正确的，
                # 因为我们想在那些本来不是 mask 的位置上引入 remasking。
                will_remask = (rand_matrix_remask < remask_threshold) & (~was_masked)
                aatypes_step[will_remask] = self.mask_token_id

            # Flow Matching 不更新 confident_score，直接返回
            return aatypes_step.long(), confident_score

        # 2. 根据采样器类型选择执行路径
        # -----------------------------------------------------------------
        if sampler == 'original':
            # 调用经典的掩码-替换采样器
            is_masked_pos = (aatypes_noisy == self.mask_token_id)
            aatypes_step = self._original_sampling(
                probs=aatypes_0_prob,
                mask_positions=is_masked_pos,
                aatypes_noisy=aatypes_noisy,
                step_size=step_size,
                noise_strength=noise_strength
            )
            # 此采样器不更新置信度分数，直接返回
            return aatypes_step.long(), confident_score

        # --- 以下为 Diffusion-based samplers 的逻辑 ---

        # 3. 计算 sigma (重新掩码概率)
        # -----------------------------------------------------------------
        sigma = None
        if sampler == 'forward-backward':
            sigma = (alpha_s - alpha_t) / (alpha_t + 1e-9)
            sigma = torch.where(alpha_t < 1e-5, torch.ones_like(sigma), sigma)

        elif sampler in ['remdm-cap', 'remdm-rescale', 'remdm-conf']:
            sigma_max = noise_rate_s / (alpha_t + 1e-9)
            sigma_max = torch.where(alpha_t < 1e-5, torch.ones_like(sigma_max), sigma_max).clamp(max=1.0)

            if sampler == 'remdm-cap':
                sigma = torch.minimum(torch.tensor(eta, device=aatypes_noisy.device), sigma_max)
            elif sampler == 'remdm-rescale':
                sigma = eta * sigma_max
            elif sampler == 'remdm-conf':
                conf_eta = confident_score.softmax(dim=-1)
                masked_flag = (aatypes_noisy == self.mask_token_id)
                conf_eta[masked_flag] = 0.0
                sigma = conf_eta.unsqueeze(-1) * sigma_max

        # 4. 计算转移概率 p(x_{t_2} | x_{t_1}, x_0_pred) 并采样
        # -----------------------------------------------------------------
        is_masked_pos = (aatypes_noisy == self.mask_token_id)

        if sampler == 'mdlm':
            prob_increase = alpha_s - alpha_t
            prob_for_masked_pos = aatypes_0_prob * prob_increase
            prob_for_masked_pos[..., self.mask_token_id] += noise_rate_s.squeeze(-1)
            new_tokens_for_masked = _sample_categorical(prob_for_masked_pos)
            aatypes_step = torch.where(is_masked_pos, new_tokens_for_masked, aatypes_noisy)

        elif sigma is not None:  # for remdm-*, forward-backward
            # 情况 1: x_{t_1} != MASK
            prob_from_non_mask = aatypes_0_prob * (1.0 - sigma)
            prob_from_non_mask[..., self.mask_token_id] += sigma.squeeze(-1)

            # 情况 2: x_{t_1} == MASK
            denominator = noise_rate_t + 1e-9
            prob_from_mask_to_aa = aatypes_0_prob * ((alpha_s - (1.0 - sigma) * alpha_t) / denominator)
            prob_from_mask_to_mask = ((noise_rate_s - sigma * alpha_t) / denominator)
            prob_from_mask = prob_from_mask_to_aa
            prob_from_mask[..., self.mask_token_id] += prob_from_mask_to_mask.squeeze(-1)

            final_probs = torch.where(is_masked_pos.unsqueeze(-1), prob_from_mask, prob_from_non_mask)
            aatypes_step = _sample_categorical(final_probs)

            # 更新 remdm-conf 的置信度分数
            if sampler == 'remdm-conf':
                unmask_mask = is_masked_pos & (aatypes_step != self.mask_token_id)
                conf_values = -torch.gather(aatypes_0_prob, -1, aatypes_step.unsqueeze(-1)).squeeze(-1)
                confident_score[unmask_mask] = conf_values[unmask_mask]
                remask_mask = ~is_masked_pos & (aatypes_step == self.mask_token_id)
                confident_score[remask_mask] = -torch.inf

        else:
            raise NotImplementedError(f"Sampler '{sampler}' is not implemented.")

        return aatypes_step.long(), confident_score


    def compute_ss_grad(self, pred_trans, m_binder, dist_thresh_3=6.0, dist_thresh_4=7.0):
        """
        [新增功能] 计算促使生成紧凑二级结构（减少Loop）的势能梯度。
        通过惩罚 i 到 i+3 和 i+4 过长的 C_alpha 距离来实现。
        （使用了极其稳定的 PyTorch 求导模式，完美防止计算图断裂报错）

        参数:
        - pred_trans: 预测的当前干净结构坐标 [Batch, N, 3]
        - m_binder: Binder的掩码，确保只修改生成的序列而不破坏Receptor [Batch, N]
        - dist_thresh_3: i和i+3的最大容忍距离 (典型 alpha 螺旋为 5.2A)
        - dist_thresh_4: i和i+4的最大容忍距离 (典型 alpha 螺旋为 6.2A)
        """
        # 强制开启梯度计算环境，跳出外层的 no_grad 限制
        with torch.enable_grad():
            # 断开原有计算图，创建新的叶子节点以求导
            x = pred_trans.detach().clone().requires_grad_(True)

            # 1. 计算 i 到 i+3 的距离 (加上 1e-8 防止距离极小时产生 NaN 梯度)
            diff_vec_3 = x[:, :-3, :] - x[:, 3:, :]
            dist_3 = torch.norm(diff_vec_3 + 1e-8, dim=-1)

            # 2. 计算 i 到 i+4 的距离
            diff_vec_4 = x[:, :-4, :] - x[:, 4:, :]
            dist_4 = torch.norm(diff_vec_4 + 1e-8, dim=-1)

            # 3. 构造有效交互 Mask (只有当两端残基都是 Binder 时，才施加惩罚)
            mask_3 = m_binder[:, :-3].bool() & m_binder[:, 3:].bool()
            mask_4 = m_binder[:, :-4].bool() & m_binder[:, 4:].bool()

            # 4. 计算超出阈值的部分 (diff > 0 表示距离拉得过长了，即 Loop 变得松散)
            excess_3 = dist_3 - dist_thresh_3
            excess_4 = dist_4 - dist_thresh_4

            # 5. 使用 torch.where 安全计算惩罚势能 (保证计算图绝对连续)
            penalty_3 = torch.where(
                mask_3 & (excess_3 > 0),
                excess_3 ** 2,
                torch.zeros_like(excess_3)
            )

            penalty_4 = torch.where(
                mask_4 & (excess_4 > 0),
                excess_4 ** 2,
                torch.zeros_like(excess_4)
            )

            # 汇总总能量
            energy = penalty_3.sum() + penalty_4.sum()

            # ========================================================
            # 【核心修复点】完美防御机制，如果能量为0或没有梯度流，直接拦截
            # ========================================================
            if energy.item() <= 0 or energy.grad_fn is None:
                return torch.zeros_like(pred_trans)

            # 6. 计算梯度，allow_unused=True 增加极端情况下的鲁棒性
            grad = torch.autograd.grad(
                energy,
                x,
                retain_graph=False,
                create_graph=False,
                allow_unused=True
            )[0]

            if grad is None:
                return torch.zeros_like(pred_trans)

        return grad.detach()

    def compute_internal_clash_grad(self, pred_trans, m_binder, clash_thresh=4.0, seq_sep=3):
        # 1. 强制转为 float32 且开启梯度
        # 使用 .data 重新创建张量是确保它是“纯净叶子节点”的最稳妥办法
        x = torch.tensor(pred_trans.data, device=pred_trans.device, dtype=torch.float32, requires_grad=True)

        with torch.enable_grad():
            # 2. 手动计算距离矩阵（有时 cdist 会在特定版本下丢失梯度）
            # (a-b)^2 = a^2 + b^2 - 2ab
            dist_sq = torch.sum(x**2, dim=-1, keepdim=True) + \
                      torch.sum(x**2, dim=-1, keepdim=True).transpose(1, 2) - \
                      2 * torch.matmul(x, x.transpose(1, 2))

            # 加上极小值防止 sqrt(0) 导致 NaN，然后开方
            dist = torch.sqrt(torch.clamp(dist_sq, min=1e-8))

            # 3. 构造 Mask
            mask_binder_pair = m_binder.unsqueeze(-1) * m_binder.unsqueeze(1) # [B, N, N]
            idx = torch.arange(x.shape[1], device=x.device)
            mask_seq = (torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)) > seq_sep).float().unsqueeze(0)
            valid_mask = mask_binder_pair * mask_seq

            # 4. 计算惩罚 (摒弃 torch.where，改用乘法逻辑，这对梯度更友好)
            diff = clash_thresh - dist
            # 只有 diff > 0 的地方才保留值
            clash_mask = (diff > 0).float()
            penalty = (diff ** 2) * valid_mask * clash_mask

            energy = torch.sum(penalty) / 2.0

            # --- 关键 Debug ---
            if True:
                print(f"DEBUG: x.requires_grad = {x.requires_grad}")
                print(f"DEBUG: dist.grad_fn = {dist.grad_fn}")
                print(f"DEBUG: energy.grad_fn = {energy.grad_fn}")
                print(f"DEBUG: energy value = {energy.item()}")

            # 5. 安全求导
            if energy.grad_fn is not None and energy.item() > 0:
                grad = torch.autograd.grad(energy, x)[0]
                return grad.detach()
            else:
                return torch.zeros_like(pred_trans)

    # def compute_internal_clash_grad(self, pred_trans, m_binder, clash_thresh=4.0, seq_sep=3):
    #     """
    #     计算 Binder 内部的防碰撞斥力梯度。
    #     使用与外部斥力相同的安全梯度求导逻辑，防止 grad_fn 丢失。
    #     """
    #     with torch.enable_grad():
    #         # 1. 创建临时可求导坐标
    #         x = pred_trans.detach().clone().requires_grad_(True)
    #         batch_size, num_res, _ = x.shape
    #
    #         # 2. 使用更稳定快速的 cdist 计算全矩阵欧式距离 [B, N, N]
    #         dists = torch.cdist(x, x)
    #
    #         # 3. 构造交互掩码 (Mask)
    #         # Mask A: 只考虑 Binder 内部
    #         mask_binder_pair = m_binder.unsqueeze(-1) * m_binder.unsqueeze(1)
    #
    #         # Mask B: 忽略序列上挨得太近的残基 (防止撕裂骨架)
    #         idx = torch.arange(num_res, device=x.device)
    #         mask_seq = (torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)) > seq_sep)
    #         mask_seq = mask_seq.unsqueeze(0) # [1, N, N]
    #
    #         # 综合 Mask (只有两个都是 Binder，且序列距离大于 seq_sep 才是 True)
    #         valid_mask = mask_binder_pair.bool() & mask_seq.bool()
    #
    #         # 4. 计算斥力
    #         # diff > 0 表示发生了碰撞（距离小于阈值）
    #         diff = clash_thresh - dists
    #
    #         # 【关键修复】：使用 torch.where 确保计算图的连续性和安全性
    #         penalty = torch.where(
    #             valid_mask & (diff > 0),
    #             diff**2,
    #             torch.zeros_like(diff)
    #         )
    #
    #         # 考虑到矩阵是对称的，总能量除以2
    #         energy = torch.sum(penalty) / 2.0
    #
    #
    #         # ================= [注入 Debug 代码] =================
    #         print("\n--- Debug Internal Clash ---")
    #         print(f"1. 内部距离矩阵 dists: 平均={dists.mean().item():.2f}, 最小={dists[dists>0].min().item():.2f}")
    #         print(f"2. 发生碰撞的原子对数量 (diff > 0 且有效): {(valid_mask & (diff > 0)).sum().item()}")
    #         print(f"3. 计算出的总能量 energy: {energy.item():.4f}")
    #         print(energy.grad_fn)
    #         print("----------------------------\n")
    #         # ===================================================
    #
    #         # ========================================================
    #         # 【核心修复点】完美对齐你的 compute_clash_grad 防御机制
    #         # ========================================================
    #         if energy.item() <= 0 or energy.grad_fn is None:
    #             return torch.zeros_like(pred_trans)
    #
    #         # 5. 计算梯度 (加上 allow_unused=True 增加鲁棒性)
    #         grad = torch.autograd.grad(
    #             energy,
    #             x,
    #             retain_graph=False,
    #             create_graph=False,
    #             allow_unused=True
    #         )[0]
    #
    #         if grad is None:
    #             return torch.zeros_like(pred_trans)
    #
    #     return grad.detach()

    # def compute_clash_grad(self, pred_coords, fixed_coords, mask_binder, mask_receptor, threshold=4.0):
    #     """
    #     计算 Binder 相对于 Receptor 的斥力梯度
    #     """
    #     # 1. 显式开启梯度计算环境
    #     with torch.enable_grad():
    #         # 2. 必须对输入进行 detach 并设置 requires_grad=True
    #         # 创建一个临时的、可求导的坐标副本
    #         x = pred_coords.detach().clone().requires_grad_(True)
    #
    #         # 3. 性能优化：只计算 Binder 和 Receptor 之间的距离
    #         # 假设 batch size = 1 处理逻辑（代码兼容多 batch）
    #         # 我们只需要知道 Binder 原子距离最近的 Receptor 原子有多远
    #
    #         # 使用 mask 提取 Binder 坐标 [B, N_binder, 3]
    #         # 注意：由于每个 batch 长度一样，这里直接计算全矩阵比较安全
    #         dists = torch.cdist(x, fixed_coords) # [B, N, N]
    #
    #         # 4. 构建交互掩码：只关心 (行=Binder) 和 (列=Receptor)
    #         # inter_mask [B, N, N] -> True 表示这是一个 Binder-Receptor 原子对
    #         inter_mask = mask_binder.unsqueeze(-1) * mask_receptor.unsqueeze(1)
    #
    #         # 5. 计算斥力
    #         # diff > 0 表示发生碰撞
    #         diff = threshold - dists
    #
    #         # 关键：我们只对那些 [是交互对] 且 [diff > 0] 的部分求和
    #         clash_energy = torch.where(
    #             inter_mask.bool() & (diff > 0),
    #             diff**2,
    #             torch.zeros_like(diff)
    #         )
    #
    #         loss = torch.sum(clash_energy)
    #
    #         # ========================================================
    #         # 【核心修复点】
    #         # 只有当 loss 确实包含梯度信息（即发生了碰撞）时，才调用 grad
    #         # 如果没有碰撞，loss.grad_fn 会是 None 或者 loss.requires_grad 是 False
    #         # ========================================================
    #         if loss.item() <= 0 or loss.grad_fn is None:
    #             return torch.zeros_like(pred_coords)
    #
    #         # 6. 计算梯度
    #         # allow_unused=True 增加鲁棒性
    #         grad = torch.autograd.grad(
    #             loss,
    #             x,
    #             retain_graph=False,
    #             create_graph=False,
    #             allow_unused=True
    #         )[0]
    #
    #         if grad is None:
    #             return torch.zeros_like(pred_coords)
    #
    #     # 7. 返回脱离计算图的梯度值
    #     return grad.detach()
    def compute_clash_grad(self, pred_coords, fixed_coords, mask_binder, mask_receptor, threshold=4.0):
        """
        计算 Binder 相对于 Receptor 的斥力梯度
        """
        # 1. 强制转为 float32 且开启梯度
        # 使用 .data 重新创建张量是确保它是“纯净叶子节点”的最稳妥办法
        x = torch.tensor(pred_coords.data, device=pred_coords.device, dtype=torch.float32, requires_grad=True)

        with torch.enable_grad():
            # 2. 手动计算两组坐标间的距离矩阵（避免 cdist 丢失梯度）
            # (x-y)^2 = x^2 + y^2 - 2xy
            x_sq = torch.sum(x**2, dim=-1, keepdim=True)             # [B, N, 1]
            y_sq = torch.sum(fixed_coords**2, dim=-1, keepdim=True)  # [B, M, 1]

            # 利用广播机制生成 [B, N, M] 的距离平方矩阵
            dist_sq = x_sq + y_sq.transpose(1, 2) - 2 * torch.matmul(x, fixed_coords.transpose(1, 2))

            # 加上极小值防止 sqrt(0) 导致 NaN，然后开方
            dists = torch.sqrt(torch.clamp(dist_sq, min=1e-8))

            # 3. 构造 Mask
            # 生成 Binder 和 Receptor 之间的交互 Mask [B, N, M]
            inter_mask = mask_binder.unsqueeze(-1) * mask_receptor.unsqueeze(1)

            # 4. 计算惩罚 (摒弃 torch.where，改用乘法逻辑，这对梯度更友好)
            diff = threshold - dists
            # 只有 diff > 0 的地方才保留值
            clash_mask = (diff > 0).float()

            # 相加前过滤无效区域
            clash_energy = (diff ** 2) * inter_mask * clash_mask
            loss = torch.sum(clash_energy)

            # --- 关键 Debug ---
            if True:
                print(f"DEBUG: x.requires_grad = {x.requires_grad}")
                print(f"DEBUG: dists.grad_fn = {dists.grad_fn}")
                print(f"DEBUG: loss.grad_fn = {loss.grad_fn}")
                print(f"DEBUG: loss value = {loss.item()}")

            # 5. 安全求导
            if loss.grad_fn is not None and loss.item() > 0:
                grad = torch.autograd.grad(loss, x)[0]
                return grad.detach()
            else:
                return torch.zeros_like(pred_coords)

    def inference_sample(
            self,
            receptor_len,
            model,
            fixed_mask,
            num_timesteps=None,
            trans_1=None,
            rotmats_1=None,
            aatypes_1=None,
            trans_0=None,
            rotmats_0=None,
            aatypes_0=None,
            residue_idx=None,
            chain_idx=None,
            esm_embedding=None,
            hotspots=None,
            ss_type=None,
            debugging=False,
            # 新增参数
            forward_predict=False,
            inverse_design=False,
            binder_design=False,
            separate_t=False,
    ):
        batch_size, num_res_all = fixed_mask.shape
        device = self.device
        fixed_mask_bool = fixed_mask.bool() # 0=Fixed(Receptor), 1=Mobile(Binder)
        res_mask = torch.ones(batch_size, num_res_all, device=device)

        # 1. 初始噪声生成 (Binder 将在原点附近生成)
        is_binder = fixed_mask.bool()
        is_receptor = ~is_binder

        # ==========================================
        # 1. 噪声生成 (仅计算 Binder 部分)
        # ==========================================
        # 生成原始高斯噪声 [B, N, 3]
        raw_noise = torch.randn(batch_size, num_res_all, 3, device=device)

        # Mask: Receptor 部分强制为 0
        binder_noise = raw_noise * fixed_mask[..., None]

        # === 关键修正：仅对 Binder 部分去中心化 ===
        # 计算 Binder 的质心 (CoM)
        # sum(noise) / N_binder
        n_binder = fixed_mask.sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-6
        noise_com = binder_noise.sum(dim=1, keepdim=True) / n_binder

        # 移除质心，并再次应用 Mask (防止广播导致 Receptor 部分变成非0)
        binder_noise = (binder_noise - noise_com) * fixed_mask[..., None]

        # 缩放噪声 (nm -> Angstrom)
        # 这里的 trans_noise 现在只包含 Binder 的数据，Receptor 处全是 0
        trans_noise = binder_noise * cu.NM_TO_ANG_SCALE

        # 旋转噪声同理，Receptor 保持 Identity 或 0 (取决于后续处理，通常 rotmats 需要是合法的旋转矩阵)
        # 这里简单起见，先生成随机旋转，然后用 where 覆盖
        rotmats_noise = uniform_so3(batch_size, num_res_all, device)

        # ==========================================
        # 2. 计算 Receptor 的平移 (推开逻辑)
        # ==========================================
        shifts = []
        for i in range(batch_size):
            # 获取当前样本的热点
            curr_hotspots = hotspots[i] if hotspots is not None else None

            # 找到 Receptor 上的热点索引
            if curr_hotspots is not None and curr_hotspots.sum() > 0:
                # 确保只选 Receptor 上的点
                valid_hs_idx = torch.nonzero((curr_hotspots == 1) & is_receptor[i]).squeeze(-1)
            else:
                valid_hs_idx = torch.tensor([], device=device)

            # 计算发射点 (Launch Pos) - 即新的坐标原点
            if len(valid_hs_idx) > 0:
                # 使用上一轮定义的"向外推"函数
                # launch_pos = get_init_launch_pos(trans_1[i], valid_hs_idx, device, push_dist=12.0)
                launch_pos = get_init_launch_pos_idp(trans_1[i], valid_hs_idx, device, push_dist=12.0)
            else:
                # Fallback: 找不到热点时，使用 Receptor 表面随机推开
                rec_coords = trans_1[i, is_receptor[i]]
                rec_center = rec_coords.mean(dim=0)
                # 简单沿 Z 轴推开，或者随机方向
                launch_pos = rec_center + torch.tensor([10.0, 10.0, 10.0], device=device)

            shifts.append(launch_pos)

        # 堆叠平移向量 [B, 1, 3]
        shifts = torch.stack(shifts).unsqueeze(1)

        # ==========================================
        # 3. 组装 t=T 的初始状态
        # ==========================================

        # Receptor (Fixed): 原始坐标 - 发射点平移
        # 这样 Receptor 的结合口袋就会正对着原点 (0,0,0)
        shifted_receptor = trans_1 - shifts

        # 组装 trans_0:
        # Binder 位置 = trans_noise (它已经在原点附近，且 CoM=0)
        # Receptor 位置 = shifted_receptor
        trans_0 = torch.where(is_binder[..., None], trans_noise, shifted_receptor)
        trans_1 = shifted_receptor.clone()
        # 组装 rotmats_0:
        rotmats_0 = torch.where(is_binder[..., None, None], rotmats_noise, rotmats_1)


        # 4. 旋转矩阵处理
        # 旋转通常是基于局部系的，Receptor 保持原始旋转即可
        # rotmats_0 = torch.where(fixed_mask_bool[..., None, None], rotmats_noise, rotmats_1)

        # get_init_launch_pos
        # trans_noise = centered_gaussian(batch_size, num_res_all, device) * cu.NM_TO_ANG_SCALE
        # rotmats_noise = uniform_so3(batch_size, num_res_all, device)
        #
        # trans_0 = torch.where(fixed_mask_bool[..., None], trans_noise, trans_1)
        # rotmats_0 = torch.where(fixed_mask_bool[..., None, None], rotmats_noise, rotmats_1)
        #
        #
        #
        # if hotspots is not None:
        #     # 确保 hotspot_mask 维度正确 [B, N] -> [B, N, 1]
        #     if hotspots.dim() == 2:
        #         h_mask = hotspots.float().unsqueeze(-1)
        #     else:
        #         h_mask = hotspots.float()
        #
        #     # 计算加权中心
        #     # trans_1 [B, N, 3] * h_mask [B, N, 1] -> 只保留 hotspot 坐标
        #     masked_coords = trans_1 * h_mask
        #
        #     # [B, 1, 3]
        #     sum_coords = masked_coords.sum(dim=1, keepdim=True)
        #     counts = h_mask.sum(dim=1, keepdim=True).clamp(min=1.0) # 防止除以0
        #
        #     target_center = sum_coords / counts
        #
        #     # 如果某个样本没有 hotspot (count=0)，则回退到 Receptor 几何中心
        #     # 这种情况在 Blind Docking 时可能发生
        #     if (counts == 0).any():
        #         # 取反找到 Receptor Mask (假设 fixed_mask=0 是 Receptor)
        #         rec_mask = (~fixed_mask_bool).float().unsqueeze(-1)
        #         rec_center = (trans_1 * rec_mask).sum(dim=1, keepdim=True) / rec_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        #         # 使用 where 进行条件替换
        #         target_center = torch.where(counts > 0, target_center, rec_center)
        #
        # else:
        #     # 如果完全没传 hotspots，默认使用 Receptor 几何中心
        #     rec_mask = (~fixed_mask_bool).float().unsqueeze(-1)
        #     target_center = (trans_1 * rec_mask).sum(dim=1, keepdim=True) / rec_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        #
        #     # =====================================================================
        #     # 2. 生成结构噪声 (Structure Noise) - 对应训练中的 / 5.0
        #     # =====================================================================
        # raw_noise = torch.randn(batch_size, num_res_all, 3, device=device)
        #
        # # 去均值 + 缩放 (Scale=2.0A)
        # structure_noise = (raw_noise - raw_noise.mean(dim=1, keepdim=True)) * (cu.NM_TO_ANG_SCALE / 2.0)
        #
        # # =====================================================================
        # # 3. 生成位置偏移 (Off-center Offset)
        # # =====================================================================
        # # 在推理时，我们通常希望 Binder 出现在"黄金区" (5-15A)，而不是冲突区
        # rand_dir = torch.randn(batch_size, 1, 3, device=device)
        # rand_dir = rand_dir / (torch.norm(rand_dir, dim=-1, keepdim=True) + 1e-6)
        #
        # # 推理策略：均匀覆盖 5.0 到 15.0 埃
        # rand_dist = torch.rand(batch_size, 1, 1, device=device) * 5.0
        # #
        # offset = rand_dir * rand_dist
        #
        # # =====================================================================
        # # 4. 组装 trans_0
        # # =====================================================================
        # # Binder 位置 = 靶心 + 随机偏移 + 结构噪声
        # # 注意广播: [B, 1, 3] + [B, 1, 3] + [B, N, 3] -> [B, N, 3]
        # binder_pos_0 =  structure_noise + offset + target_center
        #
        # # 组合：Binder 部分用噪声，Receptor 部分用 GT (trans_1)
        # # trans_0 = torch.where(fixed_mask_bool[..., None], binder_pos_0, trans_1)
        # # 上面这行等价于：
        # trans_0 = binder_pos_0 * fixed_mask_bool[..., None].float() + trans_1 * (~fixed_mask_bool[..., None]).float()
        #
        # # =====================================================================
        # # 5. 旋转矩阵 (SO3) - 保持均匀分布
        # # =====================================================================
        # rotmats_noise = uniform_so3(batch_size, num_res_all, device)
        # rotmats_0 = torch.where(fixed_mask_bool[..., None, None], rotmats_noise, rotmats_1)



        # trans_noise = centered_gaussian(batch_size, num_res_all, device) * cu.NM_TO_ANG_SCALE
        # rotmats_noise = uniform_so3(batch_size, num_res_all, device)
        #
        # trans_0 = torch.where(fixed_mask_bool[..., None], trans_noise, trans_1)
        # rotmats_0 = torch.where(fixed_mask_bool[..., None, None], rotmats_noise, rotmats_1)



        # receptor_mask = (~fixed_mask_bool).float().unsqueeze(-1) # (B, N, 1)
        #
        # # 计算 Receptor 质心 (sum / count)
        # # 注意防止除以 0 (虽然一般会有 Receptor)
        # rec_center = (trans_1 * receptor_mask).sum(dim=1, keepdim=True) / (receptor_mask.sum(dim=1, keepdim=True) + 1e-9)
        #
        # # 将整个 Complex (包括 GT Binder) 移到以 Receptor 为原点的坐标系
        # trans_1 = trans_1 - rec_center
        #
        # # 2. 生成 Binder 噪声：Sample-wise Centering
        # # (B, N, 3)
        # raw_noise = torch.randn(batch_size, num_res_all, 3, device=device)
        # raw_noise = raw_noise * fixed_mask[..., None]  # 仅为 Binder 部分保留噪声
        #
        # # 强制每个样本的噪声重心为 0
        # # 这样 Binder 的初始位置就会重叠在 Receptor 的原点上
        # trans_noise = (raw_noise - raw_noise.mean(dim=1, keepdim=True)) * cu.NM_TO_ANG_SCALE
        #
        # # 旋转矩阵保持均匀采样，不需要去中心化
        # rotmats_noise = uniform_so3(batch_size, num_res_all, device)
        #
        # # 3. 组装 t=0 时刻的状态
        # # Receptor 部分使用归零后的 trans_1 (GT)
        # # Binder 部分使用归零后的 trans_noise
        # trans_0 = torch.where(fixed_mask_bool[..., None], trans_noise, trans_1)
        #
        # # 旋转同理
        # rotmats_0 = torch.where(fixed_mask_bool[..., None, None], rotmats_noise, rotmats_1)


        #
        # 1. 像方法 B 一样，先把 Receptor 移到原点 (这步是对的，必须做)
        # receptor_mask = (~fixed_mask_bool).float().unsqueeze(-1)
        # rec_center = (trans_1 * receptor_mask).sum(dim=1, keepdim=True) / (receptor_mask.sum(dim=1, keepdim=True) + 1e-9)
        # trans_1 = trans_1 - rec_center  # Receptor 现在位于 (0,0,0)
        #
        # # 2. 生成 Binder 噪声 (关键修改)
        # # 不要强制 Binder 的 mean 为 0，而是让它自然分布，或者给一个随机的偏移
        # raw_noise = torch.randn(batch_size, num_res_all, 3, device=device)
        #
        # # 关键点：给 Binder 一个初始的平移偏移，让它稍微离开 Receptor 的中心
        # # 假设我们希望 Binder 在距离原点一定范围内初始化
        # translation_offset = torch.randn(batch_size, 1, 3, device=device) * 0.0  # 20埃的随机偏移
        # # 或者更高级的：随机选取 Receptor 表面的一点作为 Binder 的中心
        #
        # # 生成 Binder 内部的结构噪声 (相对紧凑)
        # binder_structure_noise = (raw_noise - raw_noise.mean(dim=1, keepdim=True)) * (cu.NM_TO_ANG_SCALE) # 使用较小的方差 (/5) 保持结构紧凑
        #
        # # 组合：Binder 位置 = 随机偏移 + 结构噪声
        # trans_noise_final = translation_offset + binder_structure_noise
        #
        # # 3. 旋转矩阵 (保持不变)
        # rotmats_noise = uniform_so3(batch_size, num_res_all, device)
        #
        # # 4. 组装
        # trans_0 = torch.where(fixed_mask_bool[..., None], trans_noise_final, trans_1)
        # rotmats_0 = torch.where(fixed_mask_bool[..., None, None], rotmats_noise, rotmats_1)

        #   #
        aatypes_noisy = self._sample_piror(batch_size, num_res_all).to(device)
        aatypes_0 = torch.where(fixed_mask_bool,  aatypes_noisy, aatypes_1,)


        if forward_predict:
            assert aatypes_1 is not None, "Forward folding requires aatypes_1"
            if separate_t:
                aatypes_0 = aatypes_1

        if inverse_design:
            assert trans_1 is not None, "Inverse folding requires trans_1"
            if separate_t:
                trans_0 = trans_1
                rotmats_0 = rotmats_1


        logits_1 = torch.nn.functional.one_hot(aatypes_1, num_classes=self.n_tokens).float()

        trans_sc = torch.zeros_like(trans_1)
        trans_sc = torch.where(fixed_mask_bool[..., None],  trans_sc, trans_1,)

        aatypes_sc = torch.zeros(batch_size, num_res_all, self.n_tokens, device=device)
        aatypes_sc[..., -1] = 1.0 # Default mask token
        if binder_design or inverse_design:

            aatypes_sc = torch.where(fixed_mask_bool[..., None],  aatypes_sc, logits_1,)
        if forward_predict:
            aatypes_sc = logits_1



        if residue_idx is None:
            residue_idx = torch.arange(num_res_all)
            residue_idx[receptor_len:] += 200
            residue_idx = residue_idx[None].repeat(batch_size, 1).to(self.device)

        if chain_idx is None:
            chain_idx = torch.zeros(batch_size, num_res_all, device=self.device)
            chain_idx[:, receptor_len:] = 1

        batch = {
            'res_mask': res_mask,
            'fixed_mask': fixed_mask,
            'residue_idx': residue_idx,
            'chain_idx': chain_idx,
            'trans_sc': trans_sc,
            'aatypes_sc': aatypes_sc,
            'hotspots': hotspots,
            'ss_type': ss_type,
            'esm2_embedding': esm_embedding
        }

        confident_score_t_0 = - torch.ones_like(aatypes_0, device=device).float() * torch.inf
        if num_timesteps is None:
            num_timesteps = self.sample_cfg.num_timesteps
        ts = torch.linspace(self.config.min_t, 1, num_timesteps, device=device)
        t_1 = ts[0]

        frames_to_atom37 = lambda x, y: atom37_from_trans_rots(x, y, res_mask).detach().cpu()

        trans_t_1, rotmats_t_1, aatypes_t_1 = trans_0, rotmats_0, aatypes_0
        confident_score_t_1 = confident_score_t_0

        prot_traj = [(frames_to_atom37(rotmats_0, trans_0))]
        clean_traj = []
        aatypes_traj = [aatypes_t_1.detach().cpu()]
        clean_aatypes_traj = []

        for i, t_2 in enumerate(ts[1:]):
            if debugging:
                print(f"Step {i + 1} of {num_timesteps}")
            # print(f"step {i + 1} / {num_timesteps} sampling t: {t_1:.4f} -> {t_2:.4f}")
            batch['trans_t'] = trans_t_1
            batch['rotmats_t'] = rotmats_t_1
            batch['aatypes_t'] = aatypes_t_1
            batch['t'] = torch.ones((batch_size, 1), device=device) * t_1


            batch['so3_t'] = batch['t']
            batch['r3_t'] = batch['t']
            batch['cat_t'] = batch['t']

            if forward_predict and separate_t:
                batch['cat_t'] = (1 - self.config.min_t) * torch.ones_like(batch['cat_t'])
            if inverse_design and separate_t:
                batch['r3_t'] = (1 - self.config.min_t) * torch.ones_like(batch['r3_t'])
                batch['so3_t'] = (1 - self.config.min_t) * torch.ones_like(batch['so3_t'])

            delta_t = t_2 - t_1
            with torch.no_grad():
                model_out = model(batch)

            pred_trans_1 = model_out['pred_trans']
            pred_rotmats_1 = model_out['pred_rotmats']
            pred_logits_1 = model_out['pred_logits']

            if forward_predict:
                pred_logits_1 = logits_1  #100.0 * logits_1

            if inverse_design:
                pred_trans_1 = trans_1
                pred_rotmats_1 = rotmats_1


            if binder_design:
                pass
                # grad = self.compute_clash_grad(
                #     pred_trans_1,
                #     trans_1,
                #     m_binder,
                #     m_receptor,
                #     threshold=clash_threshold
                # )
                # print(torch.sum(grad, dim=[1,2]))
                # pred_trans_1 = pred_trans_1 - clash_scale * grad


                # use_internal_clash = True
                # internal_clash_scale = 1.0  # 内部斥力强度 (可调参数)
                #
                # if use_internal_clash:
                #     grad_clash_int = self.compute_internal_clash_grad(
                #         pred_trans_1,
                #         m_binder,
                #         clash_thresh=3.8,  # C_alpha 之间安全距离一般在 3.8A 以上
                #         seq_sep=3          # 忽略相邻 3 个氨基酸
                #     )
                #     # 减去梯度，把重叠的原子推开
                #     # print(torch.sum(grad_clash_int, dim=[1,2]))
                #     pred_trans_1 = pred_trans_1 - internal_clash_scale * grad_clash_int

                # 2. 新增：减少 Loop 的紧凑度引导 (Secondary Structure Guidance)
                # use_ss_guidance = True
                # ss_scale_base = 0.5  # 基础强度，可以调节 (建议 0.1 - 1.0)
                #
                # if use_ss_guidance:
                #     # 【重要】时间调度：在纯噪声阶段(t接近0)预测的x_1极不准确，此时加引导会破坏生成
                #     # 我们让引导强度随着去噪过程(t_1 接近 1)逐渐增强
                #     current_t_val = t_1.item() # t_1 是从 min_t 到 1 递增的
                #
                #     # 只有在去噪的中后期（比如 t > 0.3）才开始施加减少 Loop 的约束
                #     if current_t_val > 0.3:
                #         # 强度随时间动态缩放 (越到后面管得越严)
                #         dynamic_ss_scale = ss_scale_base * (current_t_val ** 2)
                #
                #         grad_ss = self.compute_ss_grad(
                #             pred_trans_1,
                #             m_binder,
                #             dist_thresh_3=6.5, # 阈值越小，结构越紧凑，Loop越少
                #             dist_thresh_4=7.5
                #         )
                #         # 注意：是要降低能量，所以是减去梯度
                #         pred_trans_1 = pred_trans_1 - dynamic_ss_scale * grad_ss

                # pred_trans_1 = pred_trans_1

            pred_logits_for_input = pred_logits_1.clone()
            pred_logits_for_input[:, :, 20] = -1e9
            temp = self.config.temp
            probs = F.softmax(pred_logits_for_input / temp, dim=-1)
            clean_aatypes = torch.multinomial(probs.view(-1, 21), num_samples=1).view(batch_size, num_res_all)



            clean_traj.append(frames_to_atom37(pred_rotmats_1, pred_trans_1))
            clean_aatypes_traj.append(clean_aatypes.detach().cpu())

            if self.config.is_self_condition:
                sc_trans_update = torch.where(fixed_mask_bool[..., None],  pred_trans_1, trans_1,)
                batch['trans_sc'] = sc_trans_update

                sc_logits_update = torch.where(fixed_mask_bool[..., None], pred_logits_1, logits_1,)
                batch['aatypes_sc'] = sc_logits_update

            trans_t_2 = self.reverse_trans(delta_t, t_1, pred_trans_1, trans_t_1)
            rotmats_t_2 = self.reverse_rots(delta_t, t_1, pred_rotmats_1, rotmats_t_1)

            current_time = t_1 * torch.ones(batch_size, 1, device=device)
            aatypes_t_2, confident_score_t_2 = self.reverse_aatypes_refactored2(
                aatypes_noisy=aatypes_t_1,
                model_logits=pred_logits_1,
                step_size=delta_t,
                current_time=current_time,
                confident_score=confident_score_t_1,
                noise_strength=0.1,
            )


            if binder_design:
                trans_t_2 = torch.where(fixed_mask_bool[..., None], trans_t_2, trans_1, )
                rotmats_t_2 = torch.where(fixed_mask_bool[..., None, None], rotmats_t_2, rotmats_1, )
                aatypes_t_2 = torch.where(fixed_mask_bool, aatypes_t_2, aatypes_1, )
            if inverse_design:
                trans_t_2 = trans_1
                rotmats_t_2 = rotmats_1
                aatypes_t_2 = torch.where(fixed_mask_bool, aatypes_t_2, aatypes_1, )

            if forward_predict:
                trans_t_2 = torch.where(fixed_mask_bool[..., None], trans_t_2, trans_1, )
                rotmats_t_2 = torch.where(fixed_mask_bool[..., None, None], rotmats_t_2, rotmats_1, )
                aatypes_t_2 = aatypes_1

            trans_t_1, rotmats_t_1, aatypes_t_1 = trans_t_2, rotmats_t_2, aatypes_t_2
            confident_score_t_1 = confident_score_t_2
            t_1 = t_2

            aatypes_traj.append(aatypes_t_2.detach().cpu())
            prot_traj.append(frames_to_atom37(rotmats_t_2, trans_t_2))

        t_1 = ts[-1]
        batch['trans_t'] = trans_t_1
        batch['rotmats_t'] = rotmats_t_1
        batch['aatypes_t'] = aatypes_t_1
        batch['t'] = torch.ones((batch_size, 1), device=device) * t_1

        batch['so3_t'] = batch['t']
        batch['r3_t'] = batch['t']
        batch['cat_t'] = batch['t']

        if forward_predict and separate_t:
            batch['cat_t'] = (1 - self.config.min_t) * torch.ones_like(batch['cat_t'])
        if inverse_design and separate_t:
            batch['r3_t'] = (1 - self.config.min_t) * torch.ones_like(batch['r3_t'])
            batch['so3_t'] = (1 - self.config.min_t) * torch.ones_like(batch['so3_t'])

        with torch.no_grad():
            model_out = model(batch)

        final_trans = model_out['pred_trans']
        final_rots = model_out['pred_rotmats']
        final_logits = model_out['pred_logits']

        if forward_predict:
            final_aatypes = aatypes_1
        else:
            pred_logits_wo_mask = final_logits.clone()
            pred_logits_wo_mask[:, :, 20] = -1e9
            temp = self.config.temp
            probs = F.softmax(pred_logits_wo_mask / temp, dim=-1)
            final_aatypes = torch.multinomial(probs.view(-1, 21), num_samples=1).view(batch_size, num_res_all)
            # final_aatypes = torch.argmax(pred_logits_wo_mask, dim=-1)

        if inverse_design:
            final_trans = trans_1
            final_rots = rotmats_1
            final_aatypes = torch.where(fixed_mask_bool, final_aatypes, aatypes_1, )

            matches = (final_aatypes == aatypes_1)
            valid_matches = matches * fixed_mask_bool
            num_correct = valid_matches.sum(dim=-1).float()
            num_total = fixed_mask_bool.sum(dim=-1).float()
            _ = (num_correct / (num_total + 1e-9)) * 100.0
            # print(f"Sequence Identity (Recovery): {seq_id.mean().item():.2f}%")


            # score = compute_reverse_design_loss_score(
            #     pred_logits_wo_mask,
            #     final_aatypes,
            #     fixed_mask_bool.float()
            # )
            # print(f"Inverse Design Loss Score: {score.mean().item():.4f}")



        if binder_design:
            final_trans = torch.where(fixed_mask_bool[..., None], final_trans, trans_1, )
            final_rots = torch.where(fixed_mask_bool[..., None, None], final_rots, rotmats_1, )
            final_aatypes = torch.where(fixed_mask_bool, final_aatypes, aatypes_1, )

        if forward_predict:
            final_trans = torch.where(fixed_mask_bool[..., None], final_trans, trans_1, )
            final_rots = torch.where(fixed_mask_bool[..., None, None], final_rots, rotmats_1, )
            final_aatypes = aatypes_1


        aatypes_traj.append(final_aatypes.detach().cpu())
        clean_aatypes_traj.append(final_aatypes.detach().cpu())
        clean_traj.append(frames_to_atom37(final_rots, final_trans))
        prot_traj.append(frames_to_atom37(final_rots, final_trans))


        return prot_traj, clean_traj, aatypes_traj, clean_aatypes_traj


    # def compute_clash_grad(self, pred_coords, fixed_coords, mask_binder, mask_receptor, threshold=4.0):
    #     """
    #     计算 Binder 相对于 Receptor 的斥力梯度
    #     """
    #     with torch.enable_grad():
    #         x = pred_coords.detach().clone().requires_grad_(True)
    #         dists = torch.cdist(x, fixed_coords)
    #
    #         inter_mask = mask_binder.unsqueeze(-1) * mask_receptor.unsqueeze(1)
    #
    #         diff = threshold - dists
    #         clash_energy = torch.where(
    #             inter_mask.bool(),
    #             torch.clamp(diff, min=0.0)**2,
    #             torch.zeros_like(diff)
    #         )
    #
    #         loss = torch.sum(clash_energy)
    #         if loss <= 0.0:
    #             return torch.zeros_like(pred_coords)
    #         grad = torch.autograd.grad(loss, x)[0]
    #         grad = torch.nan_to_num(grad)
    #     return grad.detach()

    # def compute_clash_grad(self, pred_coords, fixed_coords, mask_binder, mask_receptor, threshold=4.0):
    #     """
    #     Args:
    #         pred_coords: [B, N, 3] 预测的坐标 (包含 Binder 和 Receptor)
    #         fixed_coords: [B, N, 3] 真实的 Receptor 坐标 (Reference)
    #         mask_binder: [B, N] 1 for Binder
    #         mask_receptor: [B, N] 1 for Receptor
    #     """
    #     with torch.enable_grad():
    #         x = pred_coords.detach().clone().requires_grad_(True)
    #
    #         dists = torch.cdist(x, fixed_coords) # [B, N_all, N_all]
    #
    #         # 构建 Clash Mask: 距离 < threshold
    #         collision_mask = dists < threshold
    #         inter_mask = mask_binder.unsqueeze(-1) * mask_receptor.unsqueeze(1)
    #
    #         valid_clash = collision_mask & inter_mask.bool()
    #
    #         if not valid_clash.any():
    #             return torch.zeros_like(pred_coords)
    #
    #         dists_valid = dists[valid_clash]
    #
    #         loss = torch.sum((threshold - dists_valid) ** 2)
    #         grad = torch.autograd.grad(loss, x)[0]
    #         grad = grad * mask_binder.unsqueeze(-1)
    #         grad = torch.clamp(grad, min=-10.0, max=10.0)
    #
    #         return grad


import torch

def get_init_launch_pos_idp(receptor_coords, hotspot_indices, device, push_dist=10.0):
    """
    针对多肽/片层优化的 Binder 发射点计算。
    逻辑：
    1. 找到 Hotspot 中心。
    2. 计算 Context 中心（判断哪个方向是受体内部）。
    3. 【关键新增】计算 Hotspot 的主轴（Peptide Backbone Axis）。
    4. 构建发射向量，并强制去除沿主轴的分量（确保从侧面接近，而不是从端点）。
    """

    # 1. 基础数据准备
    if isinstance(hotspot_indices, list):
        hotspot_indices = torch.tensor(hotspot_indices, device=device)

    hotspot_coords = receptor_coords[hotspot_indices] # (K, 3)
    hotspot_center = torch.mean(hotspot_coords, dim=0) # (3,)

    # 2. 计算 Context (受体内部方向)
    # 找到距离 Hotspot 中心 12A 以内的受体原子
    dists = torch.norm(receptor_coords - hotspot_center, dim=-1)
    local_mask = dists < 12.0

    if local_mask.sum() > 0:
        context_center = torch.mean(receptor_coords[local_mask], dim=0)
    else:
        # 极端情况：受体本身就是这个肽，没别的了
        context_center = torch.mean(receptor_coords, dim=0)

    # 3. 原始向外向量 (Context -> Hotspot)
    raw_vec = hotspot_center - context_center

    # ========================================================
    # 【新增】多肽几何修正逻辑 (PCA / SVD)
    # ========================================================
    # 如果 Hotspot 原子数足够(比如>3)，我们可以分析它的形状方向
    if len(hotspot_indices) >= 3:
        # 去中心化进行 SVD
        hs_centered = hotspot_coords - hotspot_center
        # SVD: U, S, V = torch.linalg.svd(A)
        # V 的行向量 (V[0], V[1], V[2]) 是主成分轴
        # V[0] 是最大方差方向 (通常是多肽的 N-C 轴向)
        try:
            # full_matrices=False 加快计算
            _, _, V = torch.linalg.svd(hs_centered, full_matrices=False)
            principal_axis = V[0] # (3,) 多肽的骨架方向

            # 4. 正交化：去除 raw_vec 在骨架方向上的分量
            # 这样剩下的向量就必然垂直于骨架 (指向侧面)
            # Projection = (raw . axis) * axis
            projection = torch.dot(raw_vec, principal_axis) * principal_axis
            corrected_vec = raw_vec - projection

            # 如果修正后向量太短 (说明原始向量本来就是沿着骨架指的)
            # 这种情况下，我们直接用第二主成分 (V[1] 或 V[2]) 作为方向
            if torch.norm(corrected_vec) < 1e-3:
                # 选取 V[1] 或 V[2] 中更远离 Context 的那个方向
                # 简单起见，使用 raw_vec 本身 (回退) 或者 V[2] (法线方向)
                # 这里我们尝试使用"最垂直"的轴 V[2] (通常是 Sheet 的法线)
                # 需判断正负号：使其指向远离 Context 的方向
                if torch.dot(V[2], raw_vec) > 0:
                    corrected_vec = V[2]
                else:
                    corrected_vec = -V[2]

            outward_vec = corrected_vec

        except RuntimeError:
            # SVD 失败回退到原始向量
            outward_vec = raw_vec
    else:
        # 原子数太少，无法确定轴向，使用原始向量
        outward_vec = raw_vec

    # 5. 归一化并计算最终位置
    dist = torch.norm(outward_vec)
    if dist < 1e-3:
        outward_dir = torch.tensor([1.0, 0.0, 0.0], device=device)
    else:
        outward_dir = outward_vec / dist

    # 6. 生成发射点
    launch_pos = hotspot_center + outward_dir * push_dist

    return launch_pos


def get_init_launch_pos(receptor_coords, hotspot_indices, device, push_dist=10.0):
    """
    计算 Binder 发射点 (Launch Position)，仅基于局部几何特征。

    逻辑参考 RFdiffusion3 Section 3.2:
    1. 计算 Hotspot 的几何中心 (Hotspot Center)。
    2. 找到所有距离 Hotspot 中心 12 Angstrom 以内的受体原子 (Context Atoms)。
    3. 计算 Context Atoms 的中心 (Context Center)。
    4. 构建向量: Context Center -> Hotspot Center (即从局部内部指向表面)。
    5. 沿该向量向外延伸 push_dist (默认 10A)。
    """

    # 1. 获取 Hotspot 原子坐标并计算中心
    # hotspot_indices 可能是 list 或 tensor，统一转为 tensor 处理
    if isinstance(hotspot_indices, list):
        hotspot_indices = torch.tensor(hotspot_indices, device=device)

    hotspot_coords = receptor_coords[hotspot_indices] # (K, 3)
    hotspot_center = torch.mean(hotspot_coords, dim=0) # (3,)

    # 2. 定义局部 Context (12A 范围内的受体原子)
    # 计算受体所有原子到 hotspot_center 的距离
    dists = torch.norm(receptor_coords - hotspot_center, dim=-1)

    # 筛选出 < 12A 的原子作为"局部环境"
    # 这里的 mask 自动排除了远离结合位点的受体部分
    local_mask = dists < 12.0

    # 3. 计算 Context Center (局部内部中心)
    if local_mask.sum() > 0:
        context_center = torch.mean(receptor_coords[local_mask], dim=0)
    else:
        # Fallback (极罕见): 如果除了 hotspot 自己周围没有任何原子
        # 这种情况下很难定义"向外"，只能回退到整体质心或随机方向
        context_center = torch.mean(receptor_coords, dim=0)

    # 4. 构建方向向量 (从内部指向表面)
    # Vector = Surface(Hotspot) - Interior(Context)
    outward_vec = hotspot_center - context_center
    dist = torch.norm(outward_vec)

    # 5. 处理向量归一化
    if dist < 1e-3:
        # 如果 Context Center 和 Hotspot Center 重合 (例如受体非常小或对称)
        # 此时方向未定义，给一个默认的随机方向或 Z 轴方向
        outward_dir = torch.tensor([1.0, 0.0, 0.0], device=device)
    else:
        outward_dir = outward_vec / dist

    # 6. 计算最终发射点
    # RFdiffusion3 文档中提到: "extended an additional 10 A from the mean position of the hotspots"
    launch_pos = hotspot_center + outward_dir * push_dist

    return launch_pos

def get_init_launch_pos3(receptor_coords, hotspot_indices, device, push_dist=10.0):
    """
    计算发射点位置。
    这个点将成为新的坐标原点 (0,0,0)。
    为了把 Receptor 推开，这个点应该位于 Receptor 结合口袋的'外部前方'。

    Args:
        push_dist (float): 向外推的距离 (Angstroms).
                           RFdiffusion3 建议 10A 左右，给 Binder 留出空间。
    """
    # 1. 提取口袋原子坐标
    hotspot_coords = receptor_coords[hotspot_indices]

    # 2. 计算口袋表面的中心 (Surface Center)
    pocket_center = torch.mean(hotspot_coords, dim=0)

    # 3. 计算受体整体的质心 (Body Center)
    # 注意：这里用整个 receptor_coords 计算，代表蛋白的"肚子"
    body_center = torch.mean(receptor_coords, dim=0)

    # 4. 计算向外的方向向量 (从肚子指向口袋)
    outward_vec = pocket_center - body_center
    dist = torch.norm(outward_vec)

    if dist < 1e-3:
        # 极罕见情况：口袋就在质心（可能是个球壳蛋白？），随便给个方向
        outward_dir = torch.tensor([1.0, 0.0, 0.0], device=device)
    else:
        outward_dir = outward_vec / dist

    # 5. 计算最终的发射点 (Launch Position)
    # 这是我们希望 Binder 生成的中心点
    # 它位于口袋中心沿着法线向外 push_dist 的位置
    launch_pos = pocket_center + outward_dir * push_dist

    return launch_pos


def get_init_launch_pos2(receptor_coords, hotspot_indices, device):
    """
    计算  Binder 初始质心 (Launch Position)。
    逻辑: 从 Context 中心指向 Hotspot 中心，向外延伸 10 Angstrom。
    """
    # receptor_coords: (N, 3) - 单个样本的 receptor 坐标
    # hotspot_indices: list or tensor - receptor 上 hotspot 的残基索引

    if hotspot_indices is None or len(hotspot_indices) == 0:
        # 如果没有指定 hotspot，退化为使用受体质心并在随机方向延伸（或者直接放在受体质心附近）
        # 这里为了简单，返回受体质心 (不推荐，建议必须指定 hotspot)
        return receptor_coords.mean(dim=0)

    # 1. 获取 Hotspot 原子坐标
    hotspot_coords = receptor_coords[hotspot_indices] # (K, 3)
    hotspot_center = hotspot_coords.mean(dim=0)       # (3,)

    # 2. 获取 Context 原子 (距离 Hotspot 中心 12A 以内的受体原子)
    # 用来确定受体“内部”在哪里
    dists = torch.norm(receptor_coords - hotspot_center, dim=-1)
    context_mask = dists < 12.0
    if context_mask.sum() == 0:
        context_center = receptor_coords.mean(dim=0) # Fallback
    else:
        context_center = receptor_coords[context_mask].mean(dim=0) # (3,)

    # 3. 构建方向向量: Context -> Hotspot (指向口袋外部)
    vector = hotspot_center - context_center
    norm = torch.norm(vector)
    if norm < 1e-6:
        direction = torch.tensor([1.0, 0.0, 0.0], device=device) # Fallback direction
    else:
        direction = vector / norm

    # 4. 外推 10A
    launch_pos = hotspot_center + direction * 10.0
    return launch_pos


def generate_random_walk_noise(batch_size, num_res, device, scale=3.8):
    """
    生成随机游走噪声 (Random Walk Noise)
    核心作用：强制原子之间保持连续性，防止"散沙"状的包裹效应。
    """
    # 1. 生成随机的键向量 (Bond Vectors)
    # [B, N, 3]
    bond_vectors = torch.randn(batch_size, num_res, 3, device=device)

    # 2. 归一化并设定键长 (Bond Length)
    # 蛋白质 Ca-Ca 间距约为 3.8 埃
    bond_vectors = bond_vectors / (torch.norm(bond_vectors, dim=-1, keepdim=True) + 1e-6) * scale

    # 3. 累加得到坐标 (Integration) -> 形成一条链
    # [B, N, 3]
    chain = torch.cumsum(bond_vectors, dim=1)

    # 4. 去中心化 (Centering)
    # 这一步非常重要，把链的几何中心移到 (0,0,0)
    centered_chain = chain - chain.mean(dim=1, keepdim=True)

    # 5. (可选) 引入一点点高斯扰动，防止链条过于僵硬
    # centered_chain += torch.randn_like(centered_chain) * 0.5

    return centered_chain

def debug_score(logits, target_seq, mask):
    print(f"Logits range: {logits.min().item():.2f} to {logits.max().item():.2f}")

    log_probs = F.log_softmax(logits, dim=-1)

    pred_indices = torch.argmax(logits, dim=-1)
    print(f"Model prediction (first 10): {pred_indices[0, :10].tolist()}")
    print(f"Target sequence  (first 10): {target_seq[0, :10].tolist()}")

    matches = (pred_indices == target_seq) * mask
    acc = matches.sum() / mask.sum()
    print(f"Accuracy (Seq Recovery): {acc.item():.2%}")

    seq_idx = target_seq.unsqueeze(-1)
    selected_log_probs = torch.gather(log_probs, -1, seq_idx).squeeze(-1)

    print(f"Log Probs (first 10): {selected_log_probs[0, :10].tolist()}")
    mean_score = -(selected_log_probs * mask).sum() / mask.sum()
    print(f"Final Score: {mean_score.item():.4f}")



def compute_reverse_design_loss_score(logits, sampled_seq, mask):

    log_probs = F.log_softmax(logits, dim=-1)
    seq_idx = sampled_seq.unsqueeze(-1) # [Batch, Length, 1]
    selected_log_probs = torch.gather(log_probs, -1, seq_idx).squeeze(-1) # [Batch, Length]
    masked_log_probs = selected_log_probs * mask
    mean_log_prob = masked_log_probs.sum(dim=-1) / (mask.sum(dim=-1) + 1e-9)
    score = -mean_log_prob
    return score

def atom37_from_trans_rots(rots, trans, res_mask=None):
    if res_mask is None:
        res_mask = torch.ones([*trans.shape[:-1]], device=trans.device)

    # rigids = cu.create_rigid(rots, trans)
    torsion_angles = torch.zeros(
            trans.shape[0],
            trans.shape[1],
            2,
            device=trans.device
        )
    atom37_bb_pos = rta_to_atom37_without_aatype(rots, trans, torsion_angles)
    batch_atom37 = []
    batch_size = res_mask.shape[0]
    for i in range(batch_size):
        batch_atom37.append(
            cu.adjust_oxygen_pos(atom37_bb_pos[i], res_mask[i])
        )
    return torch.stack(batch_atom37)



def rta_to_atom37(rotmats, trans, torsion_angles, aatypes):
    """
    r: rigids
    t: torsion_angles
    a: aatypes
    """
    rigids = cu.create_rigid(rotmats, trans)


    all_frames_to_global = torsion_angles_to_frames(
        rigids=rigids,
        torsion_angles=torsion_angles,
        aatypes=aatypes,
    )
    atom14_pos = frames_and_literature_positions_to_atom14_pos(
        all_frames_to_global=all_frames_to_global,
        aatypes=aatypes,
    )
    atom37_pos = convert_atom14_to_atom37(atom14_pos, aatypes)

    return atom37_pos


def rta_to_atom37_without_aatype(rotmats, trans, torsion_angles):
    rigids = cu.create_rigid(rotmats, trans)

    torsion_angles = torch.tile(
        torsion_angles[..., None, :],
        tuple([1 for _ in range(len(rigids.shape))]) + (7, 1),
    ).to(rigids.device)

    aatypes = torch.zeros(rigids.shape, device=rigids.device).long()

    all_frames_to_global = torsion_angles_to_frames(
        rigids=rigids,
        torsion_angles=torsion_angles,
        aatypes=aatypes,
    )
    atom14_pos = frames_and_literature_positions_to_atom14_pos(
        all_frames_to_global=all_frames_to_global,
        aatypes=aatypes,
    )

    atom37_bb_pos = torch.zeros(rigids.shape + (37, 3), device=rigids.device)
    # atom14 bb order = ['N', 'CA', 'C', 'O', 'CB']
    # atom37 bb order = ['N', 'CA', 'C', 'CB', 'O']
    atom37_bb_pos[..., :3, :] = atom14_pos[..., :3, :]
    atom37_bb_pos[..., 3, :] = atom14_pos[..., 4, :]
    atom37_bb_pos[..., 4, :] = atom14_pos[..., 3, :]
    return atom37_bb_pos


def rta_to_atom14_without_aatype(rotmats, trans, torsion_angles):
    rigids = cu.create_rigid(rotmats, trans)

    torsion_angles = torch.tile(
        torsion_angles[..., None, :],
        tuple([1 for _ in range(len(rigids.shape))]) + (7, 1),
    ).to(rigids.device)

    aatypes = torch.zeros(rigids.shape, device=rigids.device).long()

    all_frames_to_global = torsion_angles_to_frames(
        rigids=rigids,
        torsion_angles=torsion_angles,
        aatypes=aatypes,
    )
    atom14_pos = frames_and_literature_positions_to_atom14_pos(
        all_frames_to_global=all_frames_to_global,
        aatypes=aatypes,
    )

    return atom14_pos


def torsion_angles_to_frames(rigids, torsion_angles, aatypes, default_frames=None):

    if default_frames is None:
        default_frames = torch.tensor(restype_rigid_group_default_frame, device=rigids.device)

    # rigid_type = type(rigids)

    # [*, N, 8, 4, 4]
    default_4x4 = default_frames[aatypes, ...]

    # [*, N, 8] transformations, i.e.
    #   One [*, N, 8, 3, 3] rotation matrix and
    #   One [*, N, 8, 3]    translation matrix
    default_r = rigids.from_tensor_4x4(default_4x4)

    bb_rot = torsion_angles.new_zeros((*((1,) * len(torsion_angles.shape[:-1])), 2))
    bb_rot[..., 1] = 1

    # [*, N, 8, 2]
    torsion_angles = torch.cat(
        [bb_rot.expand(*torsion_angles.shape[:-2], -1, -1), torsion_angles], dim=-2
    )

    # [*, N, 8, 3, 3]
    # Produces rotation matrices of the form:
    # [
    #   [1, 0  , 0  ],
    #   [0, a_2,-a_1],
    #   [0, a_1, a_2]
    # ]
    # This follows the original code rather than the supplement, which uses
    # different indices.

    all_rots = torsion_angles.new_zeros(default_r.shape + (4, 4))
    all_rots[..., 0, 0] = 1
    all_rots[..., 1, 1] = torsion_angles[..., 1]
    all_rots[..., 1, 2] = -torsion_angles[..., 0]
    all_rots[..., 2, 1:3] = torsion_angles

    all_rots = rigids.from_tensor_4x4(all_rots)
    all_frames = default_r.compose(all_rots)

    chi2_frame_to_frame = all_frames[..., 5]
    chi3_frame_to_frame = all_frames[..., 6]
    chi4_frame_to_frame = all_frames[..., 7]

    chi1_frame_to_bb = all_frames[..., 4]
    chi2_frame_to_bb = chi1_frame_to_bb.compose(chi2_frame_to_frame)
    chi3_frame_to_bb = chi2_frame_to_bb.compose(chi3_frame_to_frame)
    chi4_frame_to_bb = chi3_frame_to_bb.compose(chi4_frame_to_frame)

    all_frames_to_bb = cu.Rigid.cat(
        [
            all_frames[..., :5],
            chi2_frame_to_bb.unsqueeze(-1),
            chi3_frame_to_bb.unsqueeze(-1),
            chi4_frame_to_bb.unsqueeze(-1),
        ],
        dim=-1,
    )

    all_frames_to_global = rigids[..., None].compose(all_frames_to_bb)

    return all_frames_to_global


def frames_and_literature_positions_to_atom14_pos(
        all_frames_to_global,
        aatypes,
        default_frames=None,
        group_idx=None,
        atom_mask=None,
        lit_positions=None,
):
    if default_frames is None:
        default_frames = torch.tensor(restype_rigid_group_default_frame, device=all_frames_to_global.device)

    if group_idx is None:
        group_idx = torch.tensor(restype_atom14_to_rigid_group, device=all_frames_to_global.device)

    if atom_mask is None:
        atom_mask = torch.tensor(restype_atom14_mask, device=all_frames_to_global.device)

    if lit_positions is None:
        lit_positions = torch.tensor(restype_atom14_rigid_group_positions, device=all_frames_to_global.device)

    # [*, N, 14]
    group_mask = group_idx[aatypes, ...]

    # [*, N, 14, 8]
    group_mask = nn.functional.one_hot(
        group_mask,
        num_classes=default_frames.shape[-3],
    )

    # [*, N, 14, 8]
    t_atoms_to_global = all_frames_to_global[..., None, :] * group_mask

    # [*, N, 14]
    t_atoms_to_global = t_atoms_to_global.map_tensor_fn(
        lambda x: torch.sum(x, dim=-1)
    )

    # [*, N, 14]
    atom_mask = atom_mask[aatypes, ...].unsqueeze(-1)

    # [*, N, 14, 3]
    lit_positions = lit_positions[aatypes, ...]
    pred_positions = t_atoms_to_global.apply(lit_positions)
    pred_positions = pred_positions * atom_mask

    return pred_positions





def convert_atom14_to_atom37(atom14_pos, res_types):
    batch_size, num_res = atom14_pos.shape[:2]
    atom37_pos = torch.zeros((batch_size, num_res, 37, 3), device=atom14_pos.device)
    # print(res_types)
    # print(atom14_pos.shape)
    for i in range(batch_size):
        for j in range(num_res):
            # res_type = res_types[i, j]
            res_type = residue_dict[res_types[i, j].item()]
            mapping = atom14_to_atom37_map[res_type]
            for k, atom37_idx in enumerate(mapping):
                if atom37_idx != -1:
                    atom37_pos[i, j, atom37_idx] = atom14_pos[i, j, k]
    return atom37_pos
