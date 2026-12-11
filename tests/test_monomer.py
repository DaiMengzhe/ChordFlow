from types import SimpleNamespace

import pytest
import torch

from data.monomer import read_backbone, sample_monomer, unmask, write_sample


def test_inverse_conditions_on_fixed_frames_without_native_tokens():
    backbone = (torch.randn(1, 8, 3), torch.eye(3).repeat(1, 8, 1, 1))
    cfg = SimpleNamespace(min_t=0.01, is_self_condition=True, sampling=SimpleNamespace(num_timesteps=4))
    calls = []

    def network(batch):
        assert batch["freeze_backbone"]
        assert (batch["r3_t"] == 1).all() and (batch["so3_t"] == 1).all()
        assert torch.equal(batch["trans_t"], backbone[0])
        assert torch.equal(batch["rotmats_t"], backbone[1])
        if not calls:
            assert (batch["aatypes_t"] == 20).all()
        else:
            assert torch.equal(batch["trans_sc"], backbone[0])
        calls.append(batch["cat_t"].item())
        logits = torch.zeros(1, 8, 21)
        logits[..., 20] = 100
        logits[..., 7] = 10
        return {"pred_logits": logits, "pred_trans": backbone[0] + 10, "pred_rotmats": -backbone[1]}

    trans, rots, tokens = sample_monomer(network, cfg, 8, "cpu", backbone=backbone)
    assert len(calls) == 4 and calls == sorted(calls) and calls[-1] == 1
    assert torch.equal(trans, backbone[0]) and torch.equal(rots, backbone[1])
    assert (tokens == 7).all()


def test_unmask_never_samples_special_token_as_an_amino_acid():
    logits = torch.zeros(1, 12, 21)
    logits[..., -1] = 1000
    masked = torch.full((1, 12), 20)
    assert (unmask(masked, logits, 0.5, 0.5, 0.1, 0) < 20).all()
    assert (unmask(masked, logits, 0.5, 0.5, 0.1, 2) == 20).all()


def test_generated_backbone_round_trips(tmp_path):
    trans = torch.zeros(1, 8, 3)
    trans[0, :, 0] = torch.arange(8) * 3.8
    rots = torch.eye(3).repeat(1, 8, 1, 1)
    aa = torch.arange(8)[None]
    result = write_sample(tmp_path, "test", (trans, rots, aa))
    x, r = read_backbone(result["pdb_path"], "cpu")
    torch.testing.assert_close(x, trans - trans.mean(dim=1, keepdim=True), atol=1e-3, rtol=0)
    torch.testing.assert_close(r, rots, atol=1e-3, rtol=0)
    assert result["sequence"] == "ARNDCQEG"


def test_bad_temperature_is_rejected():
    with pytest.raises(ValueError, match="temperature"):
        sample_monomer(None, None, 8, "cpu", temperature=0)
