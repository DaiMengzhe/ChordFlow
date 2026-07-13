import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable
import math
from scipy.stats import truncnorm
import numpy as np


def mask_zero(mask, value):
    return torch.where(mask, value, torch.zeros_like(value))


def clampped_one_hot(x, num_classes):
    mask = (x >= 0) & (x < num_classes)  # (N, L)
    x = x.clamp(min=0, max=num_classes - 1)
    y = F.one_hot(x, num_classes) * mask[..., None]  # (N, L, C)
    return y


def sample_from(c):
    """sample from c"""
    N, L, K = c.size()
    c = c.view(N * L, K) + 1e-8
    x = torch.multinomial(c, 1).view(N, L)
    return x


def _prod(nums):
    out = 1
    for n in nums:
        out = out * n
    return out


def _calculate_fan(linear_weight_shape, fan="fan_in"):
    fan_out, fan_in = linear_weight_shape

    if fan == "fan_in":
        f = fan_in
    elif fan == "fan_out":
        f = fan_out
    elif fan == "fan_avg":
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError("Invalid fan option")

    return f


def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    std = math.sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)
    size = _prod(shape)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
    samples = np.reshape(samples, shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device))


def lecun_normal_init_(weights):
    trunc_normal_init_(weights, scale=1.0)


def he_normal_init_(weights):
    trunc_normal_init_(weights, scale=2.0)


def glorot_uniform_init_(weights):
    nn.init.xavier_uniform_(weights, gain=1)


def final_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def gating_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def normal_init_(weights):
    torch.nn.init.kaiming_normal_(weights, nonlinearity="linear")



from einops import rearrange

# 建议：torch.compile 可以显著加速这个模块
# model = FlashCrossAttention(...)
# compiled_model = torch.compile(model)

class FlashCrossAttention(nn.Module):
    """
    一个高效的交叉注意力模块，使用了 PyTorch 2.0 的 scaled_dot_product_attention (Flash Attention)。

    这个模块计算 query (来自 seq) 和 key/value (来自 context) 之间的注意力。
    它还支持一个可选的门控机制，用于调节注意力输出。

    Args:
        dim (int): 输入和输出序列的特征维度。
        hidden_dim (int): 注意力内部的隐藏维度，通常等于 num_heads * head_dim。
        num_heads (int): 注意力头的数量。
        dropout (float, optional): Attention a-propos 的 dropout 概率。默认为 0.0。
        q_bias (bool, optional): 是否为 query 线性层添加偏置。默认为 False。
        kv_bias (bool, optional): 是否为 key/value 线性层添加偏置。默认为 False。
        is_gated (bool, optional): 是否启用门控机制。默认为 False。
    """
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        q_bias: bool = False,
        kv_bias: bool = False,
        is_gated: bool = False,
    ):
        super().__init__()

        # 确保 hidden_dim 可以被 num_heads 整除
        assert hidden_dim % num_heads == 0, "hidden_dim 必须能被 num_heads 整除"

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads  # 明确计算 head_dim
        self.dropout = dropout
        self.is_gated = is_gated

        self.to_q = nn.Linear(dim, hidden_dim, bias=q_bias)
        self.to_kv = nn.Linear(dim, hidden_dim * 2, bias=kv_bias)
        self.to_o = nn.Linear(hidden_dim, dim, bias=False)

        if self.is_gated:
            self.gate = nn.Linear(dim, hidden_dim)
            # 良好的初始化：初始时 gate 接近 1，让信息自由通过
            nn.init.constant_(self.gate.weight, 0.)
            nn.init.constant_(self.gate.bias, 1.)

    def forward(
        self,
        seq: torch.Tensor,
        context: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            seq (torch.Tensor): 查询序列，形状为 (batch, seq_len_q, dim)。
            context (torch.Tensor): 键/值序列，形状为 (batch, seq_len_kv, dim)。
            attn_mask (torch.Tensor, optional):
                注意力掩码，用于防止注意力关注到某些位置。
                它应该是一个布尔张量，True 表示保留，False 表示屏蔽。
                形状应可广播至 (batch, num_heads, seq_len_q, seq_len_kv)。
                默认为 None。

        Returns:
            torch.Tensor: 输出张量，形状为 (batch, seq_len_q, dim)。
        """
        # 1. 线性投影
        q = self.to_q(seq)
        # to_kv 输出 hidden_dim*2，然后用 chunk 分成 k 和 v
        k, v = self.to_kv(context).chunk(2, dim=-1)

        # 2. 将 q, k, v 重排为多头注意力格式 (batch, num_heads, seq_len, head_dim)
        # 使用函数式 API rearrange，更简洁
        q, k, v = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
            (q, k, v)
        )

        # 3. 高效的点积注意力计算 (Flash Attention)
        # is_causal=False 表示这不是一个因果掩码（解码器场景），适用于交叉注意力
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0, # dropout 只在训练时生效
            is_causal=False,
        )

        # 4. 合并多头
        out = rearrange(out, 'b h n d -> b n (h d)')

        # 5. 可选的门控机制
        if self.is_gated:
            # 计算门控值并应用
            gate_values = torch.sigmoid(self.gate(seq))
            out = out * gate_values

        # 6. 最终的线性输出
        return self.to_o(out)


class Linear(nn.Linear):
    """
    A Linear layer with built-in nonstandard initializations. Called just
    like torch.nn.Linear.

    Implements the initializers in 1.11.4, plus some additional ones found
    in the code.
    """

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            bias: bool = True,
            init: str = "default",
            init_fn: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
    ):
        """
        Args:
            in_dim:
                The final dimension of inputs to the layer
            out_dim:
                The final dimension of layer outputs
            bias:
                Whether to learn an additive bias. True by default
            init:
                The initializer to use. Choose from:

                "default": LeCun fan-in truncated normal initialization
                "relu": He initialization w/ truncated normal distribution
                "glorot": Fan-average Glorot uniform initialization
                "gating": Weights=0, Bias=1
                "normal": Normal initialization with std=1/sqrt(fan_in)
                "final": Weights=0, Bias=0

                Overridden by init_fn if the latter is not None.
            init_fn:
                A custom initializer taking weight and bias as inputs.
                Overrides init if not None.
        """
        super(Linear, self).__init__(in_dim, out_dim, bias=bias)

        if bias:
            with torch.no_grad():
                self.bias.fill_(0)

        if init_fn is not None:
            init_fn(self.weight, self.bias)
        else:
            if init == "default":
                lecun_normal_init_(self.weight)
            elif init == "relu":
                he_normal_init_(self.weight)
            elif init == "glorot":
                glorot_uniform_init_(self.weight)
            elif init == "gating":
                gating_init_(self.weight)
                if bias:
                    with torch.no_grad():
                        self.bias.fill_(1.0)
            elif init == "normal":
                normal_init_(self.weight)
            elif init == "final":
                final_init_(self.weight)

            else:
                raise ValueError("Invalid init string.")


class DistanceToBins(nn.Module):

    def __init__(self, dist_min=0.0, dist_max=20.0, num_bins=64, use_onehot=False):
        super().__init__()
        self.dist_min = dist_min
        self.dist_max = dist_max
        self.num_bins = num_bins
        self.use_onehot = use_onehot

        if use_onehot:
            offset = torch.linspace(dist_min, dist_max, self.num_bins)
        else:
            offset = torch.linspace(dist_min, dist_max, self.num_bins - 1)  # 1 overflow flag
            self.coeff = -0.5 / ((offset[1] - offset[0]) * 0.2).item() ** 2  # `*0.2`: makes it not too blurred
        self.register_buffer('offset', offset)

    @property
    def out_channels(self):
        return self.num_bins

    def forward(self, dist, dim, normalize=True):
        """
        Args:
            dist:   (N, *, 1, *)
        Returns:
            (N, *, num_bins, *)
        """
        assert dist.size()[dim] == 1
        offset_shape = [1] * len(dist.size())
        offset_shape[dim] = -1

        if self.use_onehot:
            diff = torch.abs(dist - self.offset.view(*offset_shape))  # (N, *, num_bins, *)
            bin_idx = torch.argmin(diff, dim=dim, keepdim=True)  # (N, *, 1, *)
            y = torch.zeros_like(diff).scatter_(dim=dim, index=bin_idx, value=1.0)
        else:
            overflow_symb = (dist >= self.dist_max).float()  # (N, *, 1, *)
            y = dist - self.offset.view(*offset_shape)  # (N, *, num_bins-1, *)
            y = torch.exp(self.coeff * torch.pow(y, 2))  # (N, *, num_bins-1, *)
            y = torch.cat([y, overflow_symb], dim=dim)  # (N, *, num_bins, *)
            if normalize:
                y = y / y.sum(dim=dim, keepdim=True)

        return y


class PositionalEncoding(nn.Module):

    def __init__(self, num_funcs=6):
        super().__init__()
        self.num_funcs = num_funcs
        self.register_buffer('freq_bands', 2.0 ** torch.linspace(0.0, num_funcs - 1, num_funcs))

    def get_out_dim(self, in_dim):
        return in_dim * (2 * self.num_funcs + 1)

    def forward(self, x):
        """
        Args:
            x:  (..., d).
        """
        shape = list(x.shape[:-1]) + [-1]
        x = x.unsqueeze(-1)  # (..., d, 1)
        code = torch.cat([x, torch.sin(x * self.freq_bands), torch.cos(x * self.freq_bands)], dim=-1)  # (..., d, 2f+1)
        code = code.reshape(shape)
        return code


class AngularEncoding(nn.Module):

    def __init__(self, num_funcs=3):
        super().__init__()
        self.num_funcs = num_funcs
        self.register_buffer('freq_bands', torch.FloatTensor([i + 1 for i in range(num_funcs)] + [1. / (i + 1) for i in range(num_funcs)]))

    def get_out_dim(self, in_dim):
        return in_dim * (1 + 2 * 2 * self.num_funcs)

    def forward(self, x):
        """
        Args:
            x:  (..., d).
        """
        shape = list(x.shape[:-1]) + [-1]
        x = x.unsqueeze(-1)  # (..., d, 1)
        code = torch.cat([x, torch.sin(x * self.freq_bands), torch.cos(x * self.freq_bands)], dim=-1)  # (..., d, 2f+1)
        code = code.reshape(shape)
        return code


class LayerNorm(nn.Module):

    def __init__(self, normal_shape, gamma=True, beta=True, epsilon=1e-10):
        """Layer normalization layer
        See: [Layer Normalization](https://arxiv.org/pdf/1607.06450.pdf)
        :param normal_shape: The shape of the input tensor or the last dimension of the input tensor.
        :param gamma: Add a scale parameter if it is True.
        :param beta: Add an offset parameter if it is True.
        :param epsilon: Epsilon for calculating variance.
        """
        super().__init__()
        if isinstance(normal_shape, int):
            normal_shape = (normal_shape,)
        else:
            normal_shape = (normal_shape[-1],)
        self.normal_shape = torch.Size(normal_shape)
        self.epsilon = epsilon
        if gamma:
            self.gamma = nn.Parameter(torch.Tensor(*normal_shape))
        else:
            self.register_parameter('gamma', None)
        if beta:
            self.beta = nn.Parameter(torch.Tensor(*normal_shape))
        else:
            self.register_parameter('beta', None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.gamma is not None:
            self.gamma.data.fill_(1)
        if self.beta is not None:
            self.beta.data.zero_()

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        std = (var + self.epsilon).sqrt()
        y = (x - mean) / std
        if self.gamma is not None:
            y *= self.gamma
        if self.beta is not None:
            y += self.beta
        return y

    def extra_repr(self):
        return 'normal_shape={}, gamma={}, beta={}, epsilon={}'.format(self.normal_shape, self.gamma is not None, self.beta is not None, self.epsilon, )
