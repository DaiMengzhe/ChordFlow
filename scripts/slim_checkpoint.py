#!/usr/bin/env python3
"""Extract inference weights from a Lightning checkpoint into a compact state dict."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


def load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def select_weights(checkpoint: dict) -> tuple[dict, str]:
    if isinstance(checkpoint.get("ema_weights"), dict):
        return checkpoint["ema_weights"], "ema_weights"
    if isinstance(checkpoint.get("state_dict"), dict):
        return checkpoint["state_dict"], "state_dict"
    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint, "weights-only state dict"
    raise ValueError("No model weights found in checkpoint")


def validate_weights(weights: dict) -> None:
    if not weights:
        raise ValueError("Checkpoint weight map is empty")
    non_tensors = [key for key, value in weights.items() if not isinstance(value, torch.Tensor)]
    if non_tensors:
        raise TypeError(f"Non-tensor values found in weight map: {non_tensors[:5]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.source)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")

    weights, source_key = select_weights(checkpoint)
    validate_weights(weights)

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.destination.with_name(f".{args.destination.name}.tmp")
    temporary.unlink(missing_ok=True)
    torch.save(weights, temporary)

    reloaded = torch.load(temporary, map_location="cpu", weights_only=True, mmap=True)
    validate_weights(reloaded)
    if list(reloaded) != list(weights):
        raise RuntimeError("Saved checkpoint keys differ from source weights")
    for key in weights:
        if reloaded[key].shape != weights[key].shape or reloaded[key].dtype != weights[key].dtype:
            raise RuntimeError(f"Saved tensor metadata differs for key: {key}")

    os.replace(temporary, args.destination)
    size_mb = args.destination.stat().st_size / (1024 * 1024)
    print(
        f"Saved {len(weights)} tensors from {source_key} to {args.destination} "
        f"({size_mb:.1f} MiB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
