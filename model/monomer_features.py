"""Single-chain features for the models trained on the MultiFlow collection."""
import torch
from torch import nn

from model.node_embed import get_index_embedding, get_timestep_embedding


def _projection(in_features, width):
    return nn.Sequential(
        nn.Linear(in_features, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, width), nn.LayerNorm(width),
    )


class MonomerNodeEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.aatype_embedding = nn.Embedding(21, 256)
        # Position, design mask, three times, residue token and previous logits.
        self.linear = _projection(128 + 1 + 3 * 128 + 256 + 21, 256)

    def forward(self, batch):
        pos = batch["residue_idx"]

        def time_feature(name):
            t = get_timestep_embedding(batch[name][:, 0], 128, max_positions=2056)
            return t[:, None].expand(-1, pos.shape[1], -1)

        return self.linear(torch.cat([
            get_index_embedding(pos, 128), batch["fixed_mask"][..., None],
            time_feature("so3_t"), time_feature("r3_t"),
            self.aatype_embedding(batch["aatypes_t"]), time_feature("cat_t"),
            batch["aatypes_sc"],
        ], dim=-1))


def _pairs(x):
    n = x.shape[1]
    return torch.cat((x[:, :, None].expand(-1, -1, n, -1),
                      x[:, None].expand(-1, n, -1, -1)), dim=-1)


def _distogram(x):
    d = (x[:, :, None] - x[:, None]).norm(dim=-1, keepdim=True)
    lo = torch.linspace(1e-3, 20, 22, device=x.device)
    hi = torch.cat((lo[1:], lo.new_tensor([1e8])))
    return ((d > lo) & (d < hi)).to(x.dtype)


class MonomerEdgeEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_s_p = nn.Linear(256, 64)
        self.linear_relpos = nn.Linear(64, 64)
        self.edge_embedder = _projection(3 * 64 + 2 * 22 + 2, 128)

    def forward(self, node, batch):
        pos = batch["residue_idx"]
        offsets = pos[:, :, None] - pos[:, None]
        return self.edge_embedder(torch.cat([
            _pairs(self.linear_s_p(node)),
            self.linear_relpos(get_index_embedding(offsets, 64)),
            _distogram(batch["trans_t"]), _distogram(batch["trans_sc"]),
            _pairs(batch["fixed_mask"][..., None]),
        ], dim=-1))
