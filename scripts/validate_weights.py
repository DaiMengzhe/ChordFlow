"""Verify every release asset and exercise both conditioning modes for monomers."""
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.monomer import sample_monomer
from model.chordflow_module import ChordFlowModule
from model.weights import WEIGHTS, configure_inference
from scripts.download_weights import install


def validate(name, directory):
    cfg = compose(config_name="inference", overrides=[
        f"weights={name}", "inference.use_gpu=false", "flowmatcher.sampling.num_timesteps=4",
    ])
    cfg.inference.weights_dir = str(directory)
    spec = configure_inference(cfg)
    install(name, directory, verify_only=True)
    with safe_open(cfg.inference.ckpt_path, framework="pt") as f:
        if f.metadata() or not all(k.startswith("chord_flow.") for k in f.keys()):
            raise ValueError(f"Unexpected training state for {name}")
    model = ChordFlowModule.load_weights_from_checkpoint(cfg.inference.ckpt_path, cfg).eval()
    print(f"{name} loaded strictly, {sum(p.numel() for p in model.parameters()):,} parameters")
    if spec.monomer:
        generated = sample_monomer(model.chord_flow, cfg.flowmatcher, 16, "cpu")
        fixed = sample_monomer(model.chord_flow, cfg.flowmatcher, 16, "cpu", backbone=generated[:2])
        for old, new in zip(generated[:2], fixed[:2]):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        for _, _, aa in (generated, fixed):
            if aa.shape != (1, 16) or not ((aa >= 0) & (aa < 20)).all():
                raise ValueError("Invalid sequence")


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "ckpt"
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        for name in WEIGHTS:
            validate(name, directory)
