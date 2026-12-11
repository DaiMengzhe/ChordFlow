import torch
import torch.nn as nn

from model.chordflow_model import ChordFlowModel
from model.edge_embed import EdgeEmbedder2
from model.node_embed import NodeEmbedder
from model.monomer_features import MonomerNodeEmbedder, MonomerEdgeEmbedder
from model.weights import get_weights


class ChordFlow(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.spec = get_weights(cfg.variant)
        if self.spec.monomer:
            self.node_embedder = MonomerNodeEmbedder()
            self.edge_embedder = MonomerEdgeEmbedder()
        else:
            self.node_embedder = NodeEmbedder(cfg.node_embed)
            self.edge_embedder = EdgeEmbedder2(cfg.edge_embed)
        self.chordflow_model = ChordFlowModel(cfg.binder_design, self.spec)

    def forward(self, input_feats):
        node_mask = input_feats['res_mask']
        edge_mask = node_mask[:, None] * node_mask[:, :, None]
        fixed_mask = input_feats['fixed_mask']
        chain_idx = input_feats['chain_idx']
        res_idx = input_feats['residue_idx']

        if self.spec.monomer:
            node = self.node_embedder(input_feats)
            edge = self.edge_embedder(node, input_feats)
            return self.chordflow_model(
                node * node_mask[..., None], edge * edge_mask[..., None],
                input_feats['trans_t'], input_feats['rotmats_t'], fixed_mask,
                node_mask, edge_mask, res_idx, chain_idx,
                freeze_backbone=input_feats.get('freeze_backbone', False),
            )

        hotspots = input_feats.get('hotspots')
        if hotspots is None:
            hotspots = torch.zeros_like(fixed_mask, dtype=torch.long)
        if hotspots.shape != fixed_mask.shape:
            raise ValueError(
                'hotspots must have the same [batch, residue] shape as fixed_mask; '
                f'got {tuple(hotspots.shape)} and {tuple(fixed_mask.shape)}'
            )

        node_feats = self.node_embedder(
            aatypes_t=input_feats['aatypes_t'],
            aatypes_sc=input_feats['aatypes_sc'],
            chain_idx=chain_idx,
            res_idx=res_idx,
            fixed_mask=fixed_mask,
            node_mask=node_mask,
            so3_t=input_feats['so3_t'],
            r3_t=input_feats['r3_t'],
            cat_t=input_feats['cat_t'],
            hotspots=hotspots,
            esm_embedding=input_feats['esm2_embedding'],
        )

        edge_feats = self.edge_embedder(
            prot_node_embed=node_feats,
            trans_t=input_feats['trans_t'],
            trans_sc=input_feats['trans_sc'],
            chain_nb=chain_idx,
            res_idx=res_idx,
            fixed_mask=fixed_mask,
            edge_mask=edge_mask,
        )

        return self.chordflow_model(
            node_feats=node_feats * node_mask[..., None],
            edge_feats=edge_feats * edge_mask[..., None],
            trans_t=input_feats['trans_t'],
            rotmats_t=input_feats['rotmats_t'],
            fixed_mask=fixed_mask,
            node_mask=node_mask,
            edge_mask=edge_mask,
            chain_idx=chain_idx,
            res_idx=res_idx,
        )
