"""Build tensor-only release assets from the five hash-pinned training sources.

This offline release tool is separate from inference. It never imports code from
the bundle or loads optimizers, Lightning callbacks or serialized configurations.
"""
import argparse
import hashlib
from pathlib import Path
import pickletools
import shutil
import sys
import tempfile
from zipfile import ZipFile

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.weights import WEIGHTS

BUNDLE_SHA256 = "629d7edc654ed0231ee6af323c695ce183939d75956b852a68d02358aadaf18c"
SOURCES = {
    "binder": ("ChordFlow.ckpt", "8db99599ccdb3ebd33f17f1d2417a1b25f55515909518f4e873317c31c68fa49"),
    "peptide": ("InduceFlow.ckpt", "95c6a43abc23875338df4ac557ef979ce6f5e45e81ac083a29628f389616b2d1"),
    "monomer": ("multiflow_full", "91db101e3150eb91ec675cab0e0aa2167c26bb0145ed5e8053c65d28d36fa2b7"),
    "monomer_ipa": ("multiflow_reverse", "96ccc9ad9da4c9853c952a2b61b5091cd98769f2b4e8e44c48bc6b490375afa9"),
    "monomer_mlp": ("multiflow_ipa", "324bf81bde46cc5f8a9da5172e84a4d3a9996b7066d1273ae3e0fb793025bd61"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_state(path, work_dir):
    # The three verified Lightning archives use pickle protocol 2. The model
    # precedes "loops" in the root dict. Close the dict there so torch's
    # restricted loader never encounters the training-only OmegaConf objects.
    trimmed = work_dir / "model-only.pt"
    with ZipFile(path) as source, ZipFile(trimmed, "w") as target:
        data = source.read("archive/data.pkl")
        end = next(pos for op, value, pos in pickletools.genops(data)
                   if op.name == "BINUNICODE" and value == "loops")
        target.writestr("archive/data.pkl", data[:end] + b"u.")
        for member in source.namelist():
            if member.startswith("archive/data/") or member in ("archive/version", "archive/byteorder"):
                with source.open(member) as src, target.open(member, "w") as dst:
                    shutil.copyfileobj(src, dst)
    return torch.load(trimmed, weights_only=True, map_location="cpu")["state_dict"]


def release_key(key, spec):
    if not spec.monomer:
        return key.replace(".aatypes_recovery.", ".gsd.")
    if not key.startswith("model."):
        raise ValueError(f"Unexpected model key {key}")
    key = "chord_flow." + key.removeprefix("model.")
    replacements = {
        ".node_feature_net.": ".node_embedder.",
        ".edge_feature_net.": ".edge_embedder.",
        ".aatype_pred_net.": f".chordflow_model.{spec.decoder}.",
        "chord_flow.trunk.": "chord_flow.chordflow_model.docker.",
        ".seq_tfmr_": ".ipa_transformer_",
        ".post_tfmr_": ".ipa_linear_",
        ".node_transition_": ".seq_transition_",
        ".bb_update_": ".backbone_update_",
        ".linear_q_vec.": ".linear_q_direction.",
        ".linear_k_vec.": ".linear_k_direction.",
        ".linear_vfn_q_pts.": ".linear_geo_query_points.",
        ".linear_vfn_v_pts.": ".linear_geo_value_points.",
        ".vfn_vlinear.Linear.": ".geo_point_mixer.proj.",
        ".gbf.anchor_means": ".radial_basis.kernel_means",
        ".gbf.anchor_var": ".radial_basis.kernel_scales",
        ".gbf.Linear.": ".radial_basis.proj.",
    }
    for old, new in replacements.items():
        key = key.replace(old, new)
    return key


def package(name, source, output_dir, work_dir):
    spec = WEIGHTS[name]
    if sha256(source) != SOURCES[name][1]:
        raise ValueError(f"Source checksum mismatch for {name}")
    state = (training_state(source, work_dir) if spec.monomer
             else torch.load(source, weights_only=True, map_location="cpu"))
    weights = {release_key(k, spec): v for k, v in state.items()}
    if len(weights) != len(state) or not weights or not all(
        k.startswith("chord_flow.") and torch.is_tensor(v) and torch.isfinite(v).all()
        for k, v in weights.items()
    ):
        raise ValueError(f"Invalid tensor map for {name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / spec.filename
    temporary = target.with_suffix(".partial")
    save_file(weights, str(temporary))
    check = load_file(str(temporary))
    if check.keys() != weights.keys() or any(
        check[k].dtype != v.dtype or not torch.equal(check[k], v) for k, v in weights.items()
    ):
        raise ValueError(f"Tensor verification failed for {name}")
    temporary.replace(target)
    print(f"{name}: {len(weights)} tensors, {sha256(target)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("ckpt"))
    args = parser.parse_args()
    if sha256(args.bundle) != BUNDLE_SHA256:
        raise ValueError("Monomer bundle checksum mismatch")
    with ZipFile(args.bundle) as bundle, tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, (label, _) in SOURCES.items():
            if WEIGHTS[name].monomer:
                [member] = [p for p in bundle.namelist()
                            if f"/{label}/weights/" in p and p.endswith(".ckpt")]
                source = work / "source.ckpt"
                with bundle.open(member) as src, source.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                source = args.source_dir / label
            package(name, source, args.output_dir, work)


if __name__ == "__main__":
    main()
