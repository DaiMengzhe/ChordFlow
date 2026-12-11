import hashlib
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
import torch
from safetensors.torch import save_file, load_file

from model.weights import WEIGHTS, configure_inference
from scripts.download_weights import MANIFEST, install
from scripts.package_weights import release_key


@pytest.fixture
def config():
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "config")):
        yield lambda *args: compose(config_name="inference", overrides=list(args))


@pytest.mark.parametrize("name,attention,head,generation,inverse", [
    ("monomer", "ge_ipa", "gsd", 500, 100),
    ("monomer_ipa", "ipa", "gsd", 100, 100),
    ("monomer_mlp", "ge_ipa", "mlp", 100, 500),
    ("binder", "ge_ipa", "gsd", 100, 100),
    ("peptide", "ge_ipa", "gsd", 100, 100),
])
def test_preset_selects_architecture_and_task(config, name, attention, head, generation, inverse):
    for task, steps in [("auto", generation), ("inverse_design", inverse)]:
        cfg = config(f"weights={name}", f"task={task}")
        spec = configure_inference(cfg)
        assert (spec.attention, spec.decoder) == (attention, head)
        assert cfg.model.variant == name
        assert cfg.task == cfg.flowmatcher.task == cfg.inference.task
        expected = "monomer_design" if name.startswith("monomer") else "binder_design"
        assert cfg.task == (expected if task == "auto" else task)
        assert cfg.flowmatcher.sampling.num_timesteps == steps
        assert Path(cfg.inference.ckpt_path).name == spec.filename
        assert spec.filename in MANIFEST["sha256"]
        assert "epoch" not in spec.filename


def test_mismatch_is_reported_before_loading(config):
    with pytest.raises(ValueError, match="supports"):
        configure_inference(config("weights=peptide", "task=monomer_design"))
    with pytest.raises(ValueError, match="expects"):
        configure_inference(config("weights=binder", "inference.ckpt_path=ckpt/ChordFlow-PEP.safetensors"))
    with pytest.raises(ValueError, match="Unknown weights"):
        configure_inference(config("weights=unknown"))


def test_offline_install_is_atomic(tmp_path, monkeypatch):
    filename = WEIGHTS["monomer"].filename
    source = tmp_path / filename
    tensor = torch.randn(3)
    save_file({"chord_flow.test": tensor}, str(source))
    monkeypatch.setitem(MANIFEST["sha256"], filename, hashlib.sha256(source.read_bytes()).hexdigest())
    output = tmp_path / "installed"
    install("monomer", output, tmp_path)
    install("monomer", output, verify_only=True)
    torch.testing.assert_close(load_file(str(output / filename))["chord_flow.test"], tensor)
    (output / filename).write_bytes(b"previous")
    source.write_bytes(b"bad download")
    with pytest.raises(ValueError, match="checksum"):
        install("monomer", output, tmp_path)
    assert (output / filename).read_bytes() == b"previous"


def test_training_names_only_change_at_packaging():
    key = "model.aatype_pred_net.0.weight"
    for name, head in [("monomer", "gsd"), ("monomer_mlp", "mlp")]:
        assert release_key(key, WEIGHTS[name]) == f"chord_flow.chordflow_model.{head}.0.weight"
