"""CUDA device selection with an optional GPUtil fast path."""

from __future__ import annotations

import torch

try:
    import GPUtil
except ImportError:
    GPUtil = None


def available_cuda_device_indices(limit: int) -> list[int]:
    limit = max(0, int(limit))
    if GPUtil is not None:
        return GPUtil.getAvailable(order='memory', limit=limit)
    return list(range(min(limit, torch.cuda.device_count())))
