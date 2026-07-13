"""Geometry-derived conditioning features used by training and inference."""

from __future__ import annotations

import math
from numbers import Integral
from typing import Iterable

import torch


def _validate_coordinates(translations: torch.Tensor) -> torch.Tensor:
    coords = torch.as_tensor(translations)
    if coords.ndim != 2 or coords.shape[-1] != 3:
        raise ValueError(
            "translations must have shape [num_residues, 3], "
            f"got {tuple(coords.shape)}"
        )
    if not torch.is_floating_point(coords):
        coords = coords.float()
    if not torch.isfinite(coords).all():
        raise ValueError("translations contain NaN or infinite coordinates")
    return coords


def _validate_receptor_length(receptor_len: int, total_len: int) -> int:
    receptor_len = int(receptor_len)
    if receptor_len <= 0 or receptor_len > total_len:
        raise ValueError(
            f"receptor_len must be in [1, {total_len}], got {receptor_len}"
        )
    return receptor_len


def interface_hotspot_mask(
    translations: torch.Tensor,
    receptor_len: int,
    *,
    distance_threshold: float = 8.0,
    max_hotspots: int | None = 8,
) -> torch.Tensor:
    """Derive receptor hotspots from receptor--binder C-alpha distances.

    Receptor residues within ``distance_threshold`` of the binder are selected.
    If the complex has no contact under that cutoff, the closest receptor
    residue is retained so downstream sampling always has a usable launch site.
    """

    coords = _validate_coordinates(translations)
    receptor_len = _validate_receptor_length(receptor_len, coords.shape[0])
    mask = torch.zeros(coords.shape[0], dtype=torch.long, device=coords.device)

    if receptor_len == coords.shape[0]:
        return mask
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be positive")

    receptor_coords = coords[:receptor_len].float()
    binder_coords = coords[receptor_len:].float()
    min_distances = torch.cdist(receptor_coords, binder_coords).amin(dim=1)

    selected = torch.nonzero(
        min_distances <= float(distance_threshold), as_tuple=False
    ).flatten()
    if selected.numel() == 0:
        selected = torch.argmin(min_distances).reshape(1)

    if max_hotspots is not None:
        max_hotspots = int(max_hotspots)
        if max_hotspots <= 0:
            raise ValueError("max_hotspots must be positive or None")
        if selected.numel() > max_hotspots:
            order = torch.argsort(min_distances[selected])
            selected = selected[order[:max_hotspots]]

    mask[selected] = 1
    return mask


def hotspot_mask_from_positions(
    positions: int | Iterable[int] | torch.Tensor | None,
    total_len: int,
    *,
    receptor_len: int | None = None,
    max_hotspots: int | None = 8,
) -> torch.Tensor:
    """Create a hotspot mask from one-based receptor sequence positions."""

    total_len = int(total_len)
    if total_len <= 0:
        raise ValueError("total_len must be positive")
    if receptor_len is None:
        receptor_len = total_len
    receptor_len = _validate_receptor_length(receptor_len, total_len)

    mask = torch.zeros(total_len, dtype=torch.long)
    if positions is None:
        return mask

    if isinstance(positions, Integral):
        values = [int(positions)]
    elif isinstance(positions, torch.Tensor):
        values = positions.detach().cpu().reshape(-1).tolist()
    else:
        values = list(positions)

    normalized: list[int] = []
    seen: set[int] = set()
    for value in values:
        position = int(value)
        if position < 1 or position > receptor_len:
            raise ValueError(
                "Hotspot positions are one-based receptor positions; "
                f"expected values in [1, {receptor_len}], got {position}"
            )
        index = position - 1
        if index not in seen:
            normalized.append(index)
            seen.add(index)

    if max_hotspots is not None:
        max_hotspots = int(max_hotspots)
        if max_hotspots <= 0:
            raise ValueError("max_hotspots must be positive or None")
        normalized = normalized[:max_hotspots]

    if normalized:
        mask[torch.tensor(normalized, dtype=torch.long)] = 1
    return mask


def exposed_hotspot_mask(
    translations: torch.Tensor,
    receptor_len: int | None = None,
    *,
    num_hotspots: int = 1,
    exposed_fraction: float = 0.25,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select automatic binder-design hotspots without a surface file.

    The outermost receptor residues by distance from the receptor centroid form
    a lightweight exposed-residue proxy. Hotspots are sampled from that set so
    repeated seeded runs can explore different receptor regions without a mesh.
    """

    coords = _validate_coordinates(translations)
    if receptor_len is None:
        receptor_len = coords.shape[0]
    receptor_len = _validate_receptor_length(receptor_len, coords.shape[0])
    num_hotspots = int(num_hotspots)
    if num_hotspots <= 0:
        raise ValueError("num_hotspots must be positive")
    if not 0 < exposed_fraction <= 1:
        raise ValueError("exposed_fraction must be in (0, 1]")

    receptor_coords = coords[:receptor_len].float()
    center = receptor_coords.mean(dim=0, keepdim=True)
    radial_distance = torch.linalg.vector_norm(receptor_coords - center, dim=-1)

    candidate_count = max(
        num_hotspots,
        int(math.ceil(receptor_len * float(exposed_fraction))),
    )
    candidate_count = min(candidate_count, receptor_len)
    candidates = torch.topk(radial_distance, k=candidate_count).indices

    if candidate_count > num_hotspots:
        order = torch.randperm(candidate_count, generator=generator)
        selected = candidates[order[:num_hotspots].to(candidates.device)]
    else:
        selected = candidates

    mask = torch.zeros(coords.shape[0], dtype=torch.long, device=coords.device)
    mask[selected] = 1
    return mask
