from types import SimpleNamespace

from safetensors import safe_open
import torch

from chordflow_train import ExportWeights


def test_training_export_replaces_one_named_tensor_file(tmp_path):
    module = torch.nn.Linear(2, 1)
    target = tmp_path / "ChordFlow.safetensors"
    module.train_cfg = SimpleNamespace(checkpointer=SimpleNamespace(dirpath=tmp_path, filename=target.name))
    callback = ExportWeights()
    callback.on_train_epoch_end(SimpleNamespace(is_global_zero=False), module)
    assert not target.exists()
    for value in [0.0, 1.0]:
        with torch.no_grad():
            module.weight.fill_(value)
        callback.on_train_epoch_end(SimpleNamespace(is_global_zero=True), module)
        assert list(tmp_path.iterdir()) == [target]
        with safe_open(str(target), framework="pt") as source:
            assert not source.metadata()
            assert set(source.keys()) == {"weight", "bias"}
            assert torch.equal(source.get_tensor("weight"), module.weight)
