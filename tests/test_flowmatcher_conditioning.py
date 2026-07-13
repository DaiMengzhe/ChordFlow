import torch
from hydra import compose, initialize

from data.flow_matcher import FlowMatcher


class DummyModel(torch.nn.Module):
    def forward(self, batch):
        batch_size, num_res = batch['trans_t'].shape[:2]
        return {
            'pred_trans': batch['trans_t'],
            'pred_rotmats': batch['rotmats_t'],
            'pred_logits': torch.zeros(batch_size, num_res, 21),
        }


def test_inference_sampler_needs_hotspots_but_no_secondary_structure():
    with initialize(version_base=None, config_path='../config'):
        cfg = compose(config_name='inference')

    flowmatcher = FlowMatcher(cfg.flowmatcher)
    flowmatcher.set_device(torch.device('cpu'))

    num_res = 6
    output = flowmatcher.inference_sample(
        receptor_len=3,
        model=DummyModel(),
        fixed_mask=torch.tensor(
            [[0, 0, 0, 1, 1, 1]], dtype=torch.float32
        ),
        num_timesteps=2,
        trans_1=torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0],
                    [8.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ]
        ),
        rotmats_1=torch.eye(3).view(1, 1, 3, 3).repeat(1, num_res, 1, 1),
        aatypes_1=torch.zeros(1, num_res, dtype=torch.long),
        residue_idx=torch.tensor([[0, 1, 2, 203, 204, 205]]),
        chain_idx=torch.tensor([[0, 0, 0, 1, 1, 1]]),
        esm_embedding=torch.zeros(1, num_res, 2560),
        hotspots=torch.tensor([[0, 1, 0, 0, 0, 0]]),
        binder_design=True,
        separate_t=True,
    )

    assert len(output) == 4
    assert output[0][-1].shape == (1, num_res, 37, 3)
    assert output[2][-1].shape == (1, num_res)
