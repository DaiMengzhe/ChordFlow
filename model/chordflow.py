import torch
import torch.nn as nn
from model.node_embed import NodeEmbedder
from model.edge_embed import EdgeEmbedder2
from model.chordflow_model import ChordFlowModel


def _rbf(D, num_rbf, D_min=0., D_max=20.):
    D_mu = torch.linspace(D_min, D_max, num_rbf).to(D.device)
    D_mu = D_mu.view([1, 1, 1, -1])
    D_sigma = (D_max - D_min) / num_rbf
    D_expand = torch.unsqueeze(D, -1)
    RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    return RBF


class ChordFlow(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.interact_cfg = cfg.interact  # hotspot surface -> embedding
        self.node_embedding = cfg.node_embed
        self.edge_embedding = cfg.edge_embed
        self.binder_design = cfg.binder_design
        task = cfg.task

        # feats 对于一些特殊位点的embedding
        # surface records
        # self.feats = nn.ModuleList()

        # 等于一个hotspot  embedding  但是如何cat回去？
        # 根据位点进行一个pad操作，首先是创建一个tensor，然后将对应位点的embedding放到对应的位置

        # interact surface
        # self.surf_prot = GNN_Encoder(self.interact_cfg)



        # 位点的embedding
        self.node_embedder = NodeEmbedder(self.node_embedding)
        self.edge_embedder = EdgeEmbedder2(self.edge_embedding)
        # #

        # self.surf_sidechain_gnn = ProteinGNN(
        #     atom_in_dim=44,
        #     residue_in_dim=25,
        #     hidden_dim=128,
        #     num_blocks=8,
        #     # residue_continuous_dim=24,  # 14 torsion 5 acid/basic/neutral 2 hydrophobic 3 ca coord
        #     # num_residue_types=20,
        #     # residue_embed_dim=16,
        #     heads=4
        # )
        #
        #
        # self.surf_attn = FlashCrossAttention(
        #     dim=256,
        #     hidden_dim=128,
        #     num_heads=8,
        # )


        # TODO:
        # self.surf_feats_embedder = nn.Sequential(
        #     nn.Linear(2, 32),
        #     # Linear(2, 16),
        #     nn.ReLU(),
        #     nn.Linear(32, 64),
        #     nn.ReLU(),
        #     nn.Linear(64, 128),
        # )
        # self.hotspots_embedder = nn.Sequential(
        #     nn.Linear(self.binder_design.ipa_cfg.c_s, self.binder_design.ipa_cfg.c_z),
        #     nn.ReLU(),
        #     nn.Linear(self.binder_design.ipa_cfg.c_z, 128),
        # )
        # #
        # self.surf_proj = nn.Linear(128, self.binder_design.ipa_cfg.c_s)
        # #
        # self.feature_fusion = nn.Sequential(
        #     nn.Linear(self.binder_design.ipa_cfg.c_s * 2, self.node_embedding.hidden_size),
        #     nn.ReLU(),
        #     nn.Linear(self.node_embedding.hidden_size, self.node_embedding.hidden_size),
        # )
        # self.normalize = nn.Sequential(
        #     nn.LayerNorm(self.node_embedding.hidden_size),
        #     nn.Linear(self.node_embedding.hidden_size, self.node_embedding.hidden_size),
        #     nn.ReLU(),
        #     nn.Linear(self.node_embedding.hidden_size, self.node_embedding.hidden_size),
        # )
        # TODO:
        if task == 'binder_design':
            self.chordflow_model = ChordFlowModel(self.binder_design)

        # elif task == 'hallucination':
        #     pass

        else:
            raise ValueError(f'Invalid task: {task}')

    def forward(self, input_feats):


        node_mask = input_feats['res_mask']
        edge_mask = node_mask[:, None] * node_mask[:, :, None]
        fixed_mask = input_feats['fixed_mask']
        chain_idx = input_feats['chain_idx']
        res_idx = input_feats['residue_idx']
        so3_t = input_feats['so3_t']
        r3_t = input_feats['r3_t']
        cat_t = input_feats['cat_t']

        hotspots = input_feats['hotspots']

        rotmats_t = input_feats['rotmats_t']
        trans_t = input_feats['trans_t']
        trans_sc = input_feats['trans_sc']
        aatypes_t = input_feats['aatypes_t']
        aatypes_sc = input_feats['aatypes_sc']
        ss_type = input_feats['ss_type']

        esm_embedding = input_feats['esm2_embedding']
        # atom37 = input_feats['atom37_pos']
        # torsion_angles_sin_cos = input_feats['torsion_angles_sin_cos']
        # receptor_len = input_feats['length_receptor']

        """
        selected_slices = [atom37[i, :length] for i, length in enumerate(indices)]
        combined_tensor = torch.cat(selected_slices, dim=0)
        batch_ids = torch.arange(len(indices))
        batch_vector_efficient = torch.repeat_interleave(batch_ids, repeats=indices)
        """




        # batch = surface_graph['residue'].batch
        # receptor_out = self.surf_sidechain_gnn(
        #     surface_graph
        # )
        # ptr = surface_graph['residue'].ptr
        # opt_ptr = ptr[1:] - ptr[:-1]
        # N = opt_ptr.max().item()  # max number of nodes in the batch
        # receptor_out_padded, receptor_out_mask = to_dense_batch(receptor_out, batch, max_num_nodes=N)




        # surface, surf_rec_edges = surface_graph['surface'], surface_graph[
        #     'receptor', 'inter', 'surface'].edge_index  # 从0开始
        # receptor_ptr = surface_graph['receptor']['ptr']

        # surf_rec_edges = surf_rec_edges[[1, 0]]
        # surf_feats_1 = surface['hp']
        # surf_feats_2 = surface['hbond']

        # surface_feats = torch.cat([surf_feats_1[..., None], surf_feats_2[..., None]], dim=-1)
        # surface_feats_embed = self.surf_feats_embedder(surface_feats)  #
        #
        # surf_pos = surface['pos']

        # pro_name = input_feats['path_basename']

        # 位点的embedding
        node_feats = self.node_embedder(
            aatypes_t=aatypes_t,
            aatypes_sc=aatypes_sc,
            ss_type=ss_type,
            chain_idx=chain_idx,
            res_idx=res_idx,
            fixed_mask=fixed_mask,
            node_mask=node_mask,
            so3_t=so3_t,
            r3_t=r3_t,
            cat_t=cat_t,
            hotspots=hotspots,
            esm_embedding=esm_embedding,
        )


        # edge embedding
        edge_feats = self.edge_embedder(
            prot_node_embed=node_feats,
            trans_t=trans_t,
            trans_sc=trans_sc,
            ss_type=ss_type,
            chain_nb=chain_idx,
            res_idx=res_idx,
            fixed_mask=fixed_mask,
            edge_mask=edge_mask,
        )

        # hotspots_bool = hotspots.bool()

        #
        # attn_mask_bool = ~receptor_out_mask
        # node_feats = self.surf_attn(
        #     seq=node_feats,
        #     context=receptor_out_padded,
        #     attn_mask=receptor_out_mask.unsqueeze(1).unsqueeze(2),
        # ) + node_feats

        # #
        # # # surface data
        # #
        # node_feats_new = torch.zeros_like(node_feats)
        # #
        # node_feats_new[hotspots_bool] = node_feats[hotspots_bool]
        # #
        # #
        # hotspots_embed = self.hotspots_embedder(node_feats_new)


        # hotspots_embed = node_feats[hotspots_bool]
        # hotspots_embed = self.hotspots_embedder(hotspots_embed)

        # edge_attr = _rbf(torch.norm(trans_t[hotspots_bool][surf_rec_edges[1]] - surf_pos[surf_rec_edges[0]], dim=-1),
        #                  D_max=self.interact_cfg.D_max, num_rbf=self.interact_cfg.num_rbf)


        # assert len(hotspots_embed) == receptor_ptr[-1], f'{len(hotspots_embed)} != {receptor_ptr[-1]}'


        # surface_data = {'receptor': hotspots_embed, 'surface': surface_feats_embed}
        #
        # edge_index = {('surface', 'inter', 'receptor'): surf_rec_edges}
        # edge_attr = {('surface', 'inter', 'receptor'): edge_attr}

        # # hotspot surface
        # surf_feats = self.surf_prot(
        #     data=surface_data,
        #     edge_index_dict=edge_index,
        #     edge_attr_dict=edge_attr,
        # )

        # 编码进node_feats中
        # hotspots [B, N,]
        # surf_feats_zeros = torch.zeros(node_feats.shape[0], node_feats.shape[1], 128, dtype=surf_feats.dtype).to(node_feats.device)

        # surf_feats = surf_feats.bfloat16()  # ensure float type for compatibility
        # surf_feats_zeros[hotspots_bool] = surf_feats
        #
        # surf_feats_zeros = self.surf_proj(surf_feats_zeros)

        # node_embed_tmp = torch.cat([node_feats, surf_feats_zeros], dim=-1)

        # init_node_embed = self.feature_fusion(node_embed_tmp) + node_feats # residue
        #
        # init_node_embed = self.normalize(init_node_embed)


        # init_rigids = cu.create_rigid(rotmats_t, trans_t)
        # curr_rigids = cu.create_rigid(rotmats_t, trans_t)

        init_node_embed = node_feats * node_mask[..., None]
        init_edge_embed = edge_feats * edge_mask[..., None]

        # res_edge_mask = res_mask[:, None] * res_mask[:, :, None]

        if self.binder_design:
            binder_out = self.chordflow_model(
                node_feats=init_node_embed,
                edge_feats=init_edge_embed,
                trans_t=trans_t,
                rotmats_t=rotmats_t,
                fixed_mask=fixed_mask,
                node_mask=node_mask,
                edge_mask=edge_mask,
                chain_idx=chain_idx,
                res_idx=res_idx,
            )
        else:
            raise ValueError(f'Invalid task: {self.binder_design}')


        return binder_out
