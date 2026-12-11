import torch
import torch.nn as nn
from model.geometry_enhanced_ipa import (
    GeometryEnhancedInvariantPointAttention, InvariantPointAttention,
    StructureModuleTransition, BackboneUpdate, EdgeTransition,
)
from model.weights import WEIGHTS
from model.base_layers import Linear, FlashCrossAttention
from data.common import utils as cu

from data.flow_matcher import rta_to_atom14_without_aatype
from model.gsd import GeometryConditionedSequenceDecoder

class ChordFlowModel(nn.Module):

    def __init__(self, binder_cfg, spec=WEIGHTS["binder"]):
        super().__init__()
        self.binder_cfg = binder_cfg

        self.rigids_ang_to_nm = lambda x: x.apply_trans_fn(lambda x: x * cu.ANG_TO_NM_SCALE)
        self.rigids_nm_to_ang = lambda x: x.apply_trans_fn(lambda x: x * cu.NM_TO_ANG_SCALE)

        self.depth = binder_cfg.depth


        node_embed_size = self.binder_cfg.ipa_cfg.c_s

        self.spec = spec
        if not spec.monomer:
            self.aatype_attn = FlashCrossAttention(
                dim=node_embed_size,
                hidden_dim=node_embed_size // 4,
                num_heads=binder_cfg.ipa_cfg.seq_nhead,
            )
            self.aatype_pred = nn.Sequential(
                nn.Linear(node_embed_size, node_embed_size), nn.ReLU(), nn.LayerNorm(node_embed_size),
                nn.Linear(node_embed_size, node_embed_size), nn.ReLU(), nn.LayerNorm(node_embed_size),
            )

        if spec.decoder == "gsd":
            self.gsd = GeometryConditionedSequenceDecoder(
                node_embed_size, node_embed_size // 2, num_layers=8 if spec.monomer else 10,
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(node_embed_size, node_embed_size), nn.ReLU(),
                nn.Linear(node_embed_size, node_embed_size), nn.ReLU(),
                nn.Linear(node_embed_size, 21),
            )

        attention = InvariantPointAttention if spec.attention == "ipa" else GeometryEnhancedInvariantPointAttention
        self.docker = nn.ModuleDict()
        transformer_in = self.binder_cfg.ipa_cfg.c_s
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=transformer_in,
            nhead=self.binder_cfg.ipa_cfg.seq_nhead,
            dim_feedforward=self.binder_cfg.ipa_cfg.dim_feedforward,
            dropout=0.2 if spec.monomer else self.binder_cfg.ipa_cfg.dropout,
            batch_first=True,
            norm_first=False,
        )


        for i in range(self.depth):

            self.docker[f'ipa_{i}'] = attention(
                ipa_conf=self.binder_cfg.ipa_cfg,
            )
            self.docker[f'ipa_ln_{i}'] = nn.LayerNorm(
                self.binder_cfg.ipa_cfg.c_s
            )
            self.docker[f'ipa_transformer_{i}'] = nn.TransformerEncoder(
                transformer_layer,
                num_layers=4 if spec.monomer else self.binder_cfg.ipa_cfg.seq_layers,
                enable_nested_tensor=False,
            )

            self.docker[f'ipa_linear_{i}'] = Linear(
                transformer_in,
                self.binder_cfg.ipa_cfg.c_s,
                init='final'
            )
            self.docker[f'seq_transition_{i}'] = StructureModuleTransition(
                c=self.binder_cfg.ipa_cfg.c_s,
            )
            self.docker[f'backbone_update_{i}'] = BackboneUpdate(
                self.binder_cfg.ipa_cfg.c_s,
                use_rot_updates=True,
            )

            if i < self.depth - 1:
                edge_embed = self.binder_cfg.edge_embed_size
                self.docker[f'edge_transition_{i}'] = EdgeTransition(
                    node_embed_size=self.binder_cfg.ipa_cfg.c_s,
                    edge_embed_in=edge_embed,
                    edge_embed_out=edge_embed,
                )


    def forward(self, node_feats, edge_feats, trans_t, rotmats_t, fixed_mask, node_mask, edge_mask, res_idx, chain_idx,
                freeze_backbone=False):

        node_mask = node_mask.float()
        current_rigids = cu.create_rigid(rotmats_t, trans_t)
        current_rigids = self.rigids_ang_to_nm(current_rigids)

        for i in range(self.depth):


            ipa_update = self.docker[f'ipa_{i}'](
                s=node_feats,
                z=edge_feats,
                r=current_rigids,
                mask=node_mask,
            )
            ipa_update *= node_mask[..., None]
            node_feats = self.docker[f'ipa_ln_{i}'](ipa_update + node_feats)
            node_feats_tfmr_out = self.docker[f'ipa_transformer_{i}'](
                node_feats,
                src_key_padding_mask=(1 - node_mask).bool(),
            )
            node_feats = self.docker[f'ipa_linear_{i}'](node_feats_tfmr_out) + node_feats
            node_feats = self.docker[f'seq_transition_{i}'](node_feats)
            node_feats *= node_mask[..., None]
            if not freeze_backbone:
                rigid_update = self.docker[f'backbone_update_{i}'](node_feats)
                current_rigids = current_rigids.compose_q_update_vec(
                    rigid_update, (fixed_mask * node_mask)[..., None],
                )

            if i < self.depth - 1:
                edge_feats = self.docker[f'edge_transition_{i}'](
                    node_feats,
                    edge_feats,
                )
                edge_feats *= edge_mask[..., None]


        current_rigids = self.rigids_nm_to_ang(current_rigids)
        pred_trans = current_rigids.get_trans()
        pred_rotmats = current_rigids.get_rots().get_rot_mats()

        if freeze_backbone:
            pred_trans, pred_rotmats = trans_t, rotmats_t
        if not self.spec.monomer:
            node_feats = self.aatype_pred(self.aatype_attn(node_feats, node_feats) + node_feats)

        if self.spec.decoder == "mlp":
            pred_logits = self.mlp(node_feats)
        else:
            atom14 = rta_to_atom14_without_aatype(
                rotmats=pred_rotmats, trans=pred_trans,
                torsion_angles=pred_trans.new_zeros(*pred_trans.shape[:2], 2),
            )
            pred_logits = self.gsd(node_feats, atom14[:, :, :4], node_mask,
                                   res_idx, chain_idx, fixed_mask)

        return {
            'pred_logits': pred_logits,
            'pred_trans': pred_trans,
            'pred_rotmats': pred_rotmats,
        }
