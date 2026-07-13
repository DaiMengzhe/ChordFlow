import argparse
from pathlib import Path

import torch


CKPT_KEY_RENAMES = (
    ("binder_flow.", "chord_flow."),
    ("binder_model.", "chordflow_model."),
    ("chord_flow.binder_model.", "chord_flow.chordflow_model."),
    ("binder_flow.binder_model.", "chord_flow.chordflow_model."),
    ("linear_q_vec", "linear_q_direction"),
    ("linear_k_vec", "linear_k_direction"),
    ("linear_vfn_q_pts", "linear_geo_query_points"),
    ("linear_vfn_v_pts", "linear_geo_value_points"),
    ("vfn_vlinear", "geo_point_mixer"),
    (".gbf.", ".radial_basis."),
    (".radial_basis.anchor_means", ".radial_basis.kernel_means"),
    (".radial_basis.anchor_var", ".radial_basis.kernel_scales"),
    (".radial_basis.Linear.", ".radial_basis.proj."),
    (".geo_point_mixer.Linear.", ".geo_point_mixer.proj."),
    ("vec_pool", "direction_pool"),
)


def remap_checkpoint_key(key: str) -> str:
    new_key = key
    for old, new in CKPT_KEY_RENAMES:
        new_key = new_key.replace(old, new)
    return new_key


def remap_state_dict_keys(state_dict: dict) -> tuple[dict, int]:
    remapped = state_dict.__class__()
    changed = 0
    for key, value in state_dict.items():
        new_key = remap_checkpoint_key(key)
        if new_key != key:
            changed += 1
        remapped[new_key] = value
    return remapped, changed


def convert_checkpoint(in_path: Path, out_path: Path):
    try:
        checkpoint = torch.load(in_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(in_path, map_location="cpu")

    state_changes = 0
    ema_changes = 0

    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        checkpoint["state_dict"], state_changes = remap_state_dict_keys(checkpoint["state_dict"])

    if "ema_weights" in checkpoint and isinstance(checkpoint["ema_weights"], dict):
        checkpoint["ema_weights"], ema_changes = remap_state_dict_keys(checkpoint["ema_weights"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)

    print(f"Saved: {out_path}")
    print(f"state_dict remapped keys: {state_changes}")
    print(f"ema_weights remapped keys: {ema_changes}")


def main():
    parser = argparse.ArgumentParser(description="Convert Binder-style checkpoint keys to ChordFlow naming.")
    parser.add_argument("--input", required=True, help="Input checkpoint path.")
    parser.add_argument("--output", default=None, help="Output checkpoint path. Defaults to <input>_chordflow.ckpt")
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        out_path = in_path.with_name(f"{in_path.stem}_chordflow{in_path.suffix}")

    convert_checkpoint(in_path, out_path)


if __name__ == "__main__":
    main()
