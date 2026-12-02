import hashlib
import pytest
import torch
from scripts.download_weights import install


def test_install_preserves_values_and_writes_current_names(tmp_path):
    source = tmp_path / 'source.ckpt'
    weights = {'chord_flow.chordflow_model.aatypes_recovery.weight': torch.randn(2, 3)}
    torch.save(weights, source)
    output = tmp_path / 'installed.ckpt'
    install(source, output, hashlib.sha256(source.read_bytes()).hexdigest())
    current = torch.load(output, weights_only=True)
    assert list(current) == ['chord_flow.chordflow_model.gsd.weight']
    torch.testing.assert_close(next(iter(current.values())), next(iter(weights.values())), rtol=0, atol=0)


def test_install_rejects_wrong_checksum_before_writing(tmp_path):
    source = tmp_path / 'source.ckpt'
    source.write_bytes(b'unexpected download')
    output = tmp_path / 'installed.ckpt'
    with pytest.raises(ValueError, match='checksum'):
        install(source, output, '0' * 64)
    assert not output.exists()
