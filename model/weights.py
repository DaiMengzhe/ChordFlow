"""Named inference weights shared by the CLI, installer and release checks."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Weights:
    filename: str
    monomer: bool = False
    attention: str = "ge_ipa"
    decoder: str = "gsd"
    generation_steps: int = 100
    inverse_steps: int = 100
    inverse_noise: float = 20.0

    def task(self, requested: str) -> str:
        generation = "monomer_design" if self.monomer else "binder_design"
        if requested == "auto":
            return generation
        if requested not in (generation, "inverse_design"):
            raise ValueError(f"{self.filename} supports {generation} and inverse_design, got {requested}")
        return requested


WEIGHTS = {
    "binder": Weights("ChordFlow.safetensors"),
    "peptide": Weights("ChordFlow-PEP.safetensors"),
    "monomer": Weights("ChordFlow-Monomer.safetensors", True, generation_steps=500),
    "monomer_ipa": Weights("ChordFlow-Monomer-IPA.safetensors", True, attention="ipa"),
    "monomer_mlp": Weights("ChordFlow-Monomer-MLP.safetensors", True, decoder="mlp",
                           inverse_steps=500, inverse_noise=0.0),
}


def get_weights(name):
    if name not in WEIGHTS:
        raise ValueError(f"Unknown weights {name!r}. Choose one of {', '.join(WEIGHTS)}")
    return WEIGHTS[name]


def configure_inference(cfg):
    """Resolve a single preset before building the model or reading any inputs."""
    name = cfg.get("weights", "binder")
    spec = get_weights(name)
    task = spec.task(cfg.get("task", "auto"))
    cfg.task = task
    cfg.model.variant = name
    cfg.inference.task = task
    cfg.flowmatcher.task = task
    if cfg.inference.num_designs is None:
        cfg.inference.num_designs = 1 if spec.monomer else 24
    if cfg.inference.num_designs < 1:
        raise ValueError("inference.num_designs must be positive")
    if cfg.flowmatcher.sampling.num_timesteps is None:
        cfg.flowmatcher.sampling.num_timesteps = (
            spec.inverse_steps if task == "inverse_design" else spec.generation_steps
        )
    if cfg.flowmatcher.sampling.num_timesteps < 2:
        raise ValueError("Use at least two sampling steps")
    if cfg.inference.ckpt_path is None:
        cfg.inference.ckpt_path = str(Path(cfg.inference.weights_dir) / spec.filename)
    path = Path(cfg.inference.ckpt_path)
    known_names = {preset.filename for preset in WEIGHTS.values()}
    if path.name in known_names and path.name != spec.filename:
        raise ValueError(f"weights={name} expects {spec.filename}, got {path.name}")
    return spec
