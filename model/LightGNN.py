# import math
# import torch
# import torch.nn as nn
# from torch_geometric.nn import MessagePassing
# # 导入 torch_geometric.utils.softmax 来在边上执行节点维度的 softmax
# from torch_geometric.utils import softmax
# from torch_scatter import scatter_mean
# from einops import rearrange
# from einops.layers.torch import Rearrange
#
#
# class FeedForwardBlock(nn.Module):
#     def __init__(self, d_emb, expansion_factor=4, dropout=0.1):
#         super().__init__()
#         self.norm = nn.LayerNorm(d_emb)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_emb, d_emb * expansion_factor),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_emb * expansion_factor, d_emb)
#         )
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, x, residual):
#         return residual + self.dropout(self.ffn(self.norm(x)))
#
#
# class AttentionMessagePassing(MessagePassing):
#
#
#     def __init__(self, d_emb, n_heads, dropout=0.1):
#         # 修正 #4: node_dim 应该是 0，代表节点在第0维
#         super().__init__(aggr='add', node_dim=0)
#
#         assert d_emb % n_heads == 0, "Embedding dimension must be divisible by number of heads."
#         self.n_heads = n_heads
#         self.d_head = d_emb // n_heads
#
#         self.attention_mlp = nn.Sequential(
#             nn.Linear(3 * d_emb, d_emb), nn.ReLU(),
#             nn.Linear(d_emb, self.n_heads),
#         )
#
#         self.value_mlp = nn.Sequential(
#             nn.Linear(2 * d_emb, d_emb), nn.GELU(),
#             nn.Linear(d_emb, d_emb)
#         )
#
#         self.norm = nn.LayerNorm(d_emb)
#         self.output_proj = nn.Linear(d_emb, d_emb)
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, x, edge_index, edge_attr):
#         residual = x
#         x_norm = self.norm(x)
#
#         aggregated_message = self.propagate(edge_index, x=x_norm, edge_attr=edge_attr, size=None)
#
#         aggregated_message = rearrange(aggregated_message, 'n h d -> n (h d)', h=self.n_heads)
#
#         update_delta = self.output_proj(aggregated_message)
#
#         return residual + self.dropout(update_delta)
#
#     def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
#
#
#         attention_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
#         attention_logits = self.attention_mlp(attention_input)  # 形状: [num_edges, n_heads]
#         attention_logits = attention_logits / math.sqrt(self.d_head)
#
#         alpha = softmax(attention_logits, index, ptr, size_i)
#
#         value_input = torch.cat([x_j, edge_attr], dim=-1)
#         message = self.value_mlp(value_input)
#         message = rearrange(message, 'e (h d) -> e h d', h=self.n_heads)
#
#         weighted_message = message * alpha.view(-1, self.n_heads, 1)
#
#         return weighted_message
#
#
# class EdgeUpdateModule(nn.Module):
#     def __init__(self, d_emb, dropout=0.1):
#         super().__init__()
#         self.edge_mlp = nn.Sequential(
#             nn.Linear(3 * d_emb, d_emb), nn.GELU(),
#             nn.Linear(d_emb, d_emb), nn.GELU(),
#             nn.Linear(d_emb, d_emb),
#         )
#         self.norm = nn.LayerNorm(d_emb)
#         self.dropout = nn.Dropout(dropout)
#
#     def forward(self, edge_attr, x, edge_index):
#         x_i, x_j = x[edge_index[0]], x[edge_index[1]]
#         update_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
#         update_delta = self.edge_mlp(update_input)
#         return self.norm(edge_attr + self.dropout(update_delta))
#
#
# class GlobalContextGating(nn.Module):
#     def __init__(self, d_emb):
#         super().__init__()
#         self.gate_mlp = nn.Sequential(
#             nn.Linear(d_emb, d_emb), nn.ReLU(),
#             nn.Linear(d_emb, d_emb)
#         )
#
#     def forward(self, x, batch_idx):
#         global_context = scatter_mean(x, batch_idx, dim=0)
#         gates = torch.sigmoid(self.gate_mlp(global_context))
#         return x * gates[batch_idx]
#
#
# class RefactoredGNNLayer(nn.Module):
#     def __init__(self, d_emb, n_heads, dropout=0.1):
#         super().__init__()
#         self.message_passing = AttentionMessagePassing(d_emb, n_heads, dropout)
#         self.ff_block = FeedForwardBlock(d_emb, expansion_factor=4, dropout=dropout)
#         self.edge_updater = EdgeUpdateModule(d_emb, dropout)
#         self.global_gating = GlobalContextGating(d_emb)
#
#     def forward(self, node_feats, edge_feats, edge_index, batch_idx, is_last_layer):
#         h_after_mp = self.message_passing(x=node_feats, edge_index=edge_index, edge_attr=edge_feats)
#         h_after_ff = self.ff_block(x=h_after_mp, residual=node_feats)
#
#         if is_last_layer:
#             e_updated = self.edge_updater(edge_attr=edge_feats, x=h_after_ff, edge_index=edge_index)
#         else:
#             e_updated = edge_feats
#
#         # e_updated = self.edge_updater(edge_attr=edge_feats, x=h_after_ff, edge_index=edge_index)
#         h_final = self.global_gating(x=h_after_ff, batch_idx=batch_idx)
#         return h_final, e_updated
#
#
# class ComposableGNN(nn.Module):
#     def __init__(self, num_layers, d_emb, n_heads, dropout=0.1):
#         super().__init__()
#         self.num_layers = num_layers
#         self.layers = nn.ModuleList(
#             [RefactoredGNNLayer(d_emb, n_heads, dropout) for _ in range(num_layers)]
#         )
#
#     def forward(self, node, edge, edge_index, batch_idx):
#
#         is_last_layer = lambda i: i == self.num_layers - 1
#
#         for layer in self.layers:
#             node, edge = layer(node, edge, edge_index, batch_idx, is_last_layer(layer))
#         return node, edge
#
#
# import torch
#
#
# def run_test():
#     """
#     为修正后的 GNN 模型提供一个测试用例。
#     """
#     # 1. 设置模型和数据参数
#     d_emb = 64
#     n_heads = 4
#     num_layers = 2
#     num_nodes = 20
#     num_edges = 50
#
#     # 2. 模拟一个包含两个图的批处理数据
#     # 图 1: 节点 0-9
#     # 图 2: 节点 10-19
#     node_feats = torch.randn(num_nodes, d_emb)
#
#     # 创建随机边，确保边索引在节点范围内
#     edge_index = torch.randint(0, num_nodes, (2, num_edges), dtype=torch.long)
#     edge_feats = torch.randn(num_edges, d_emb)
#
#     # 创建批处理索引
#     batch_idx = torch.zeros(num_nodes, dtype=torch.long)
#     batch_idx[10:] = 1  # 第二个图的节点
#
#     print("--- 输入数据形状 ---")
#     print(f"节点特征 (node_feats): {node_feats.shape}")
#     print(f"边索引 (edge_index):   {edge_index.shape}")
#     print(f"边特征 (edge_feats):   {edge_feats.shape}")
#     print(f"批次索引 (batch_idx):   {batch_idx.shape}")
#     print("-" * 20)
#
#     # 3. 实例化模型
#     # 使用修正后的 ComposableGNN
#     model = ComposableGNN(num_layers=num_layers, d_emb=d_emb, n_heads=n_heads, dropout=0.1)
#     model.eval()  # 设置为评估模式
#
#     # 4. 执行前向传播
#     try:
#         with torch.no_grad():  # 在测试时不需要计算梯度
#             updated_node_feats, updated_edge_feats = model(
#                 node=node_feats,
#                 edge=edge_feats,
#                 edge_index=edge_index,
#                 batch_idx=batch_idx
#             )
#
#         print("\n--- 模型运行成功 ---")
#         print("--- 输出数据形状 ---")
#         print(f"更新后节点特征: {updated_node_feats.shape}")
#         print(f"更新后边特征:   {updated_edge_feats.shape}")
#
#         # 5. 验证输出形状是否正确
#         assert updated_node_feats.shape == (num_nodes, d_emb)
#         assert updated_edge_feats.shape == (num_edges, d_emb)
#
#         print("\n✅ 输出形状验证通过！")
#
#     except Exception as e:
#         print(f"\n❌ 模型运行时出错: {e}")
#         import traceback
#         traceback.print_exc()
#
#
# if __name__ == '__main__':
#     run_test()



import math
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
# 导入 torch_geometric.utils.softmax 来在边上执行节点维度的 softmax
from torch_geometric.utils import softmax
from torch_scatter import scatter_mean
from einops import rearrange


class FeedForwardBlock(nn.Module):
    def __init__(self, d_emb, expansion_factor=4, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_emb)
        self.ffn = nn.Sequential(
            nn.Linear(d_emb, d_emb * expansion_factor),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_emb * expansion_factor, d_emb)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, residual):
        return residual + self.dropout(self.ffn(self.norm(x)))


class AttentionMessagePassing(MessagePassing):

    def __init__(self, d_emb, n_heads, dropout=0.1):
        # 修正 #4: node_dim 应该是 0，代表节点在第0维
        super().__init__(aggr='add', node_dim=0)

        assert d_emb % n_heads == 0, "Embedding dimension must be divisible by number of heads."
        self.n_heads = n_heads
        self.d_head = d_emb // n_heads

        self.attention_mlp = nn.Sequential(
            nn.Linear(3 * d_emb, d_emb), nn.ReLU(),
            nn.Linear(d_emb, self.n_heads),
        )

        self.value_mlp = nn.Sequential(
            nn.Linear(2 * d_emb, d_emb), nn.GELU(),
            nn.Linear(d_emb, d_emb)
        )

        self.norm = nn.LayerNorm(d_emb)
        self.output_proj = nn.Linear(d_emb, d_emb)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        residual = x
        x_norm = self.norm(x)

        aggregated_message = self.propagate(edge_index, x=x_norm, edge_attr=edge_attr, size=None)

        aggregated_message = rearrange(aggregated_message, 'n h d -> n (h d)', h=self.n_heads)

        update_delta = self.output_proj(aggregated_message)

        return residual + self.dropout(update_delta)

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        attention_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        attention_logits = self.attention_mlp(attention_input)  # 形状: [num_edges, n_heads]
        attention_logits = attention_logits / math.sqrt(self.d_head)

        alpha = softmax(attention_logits, index, ptr, size_i)

        value_input = torch.cat([x_j, edge_attr], dim=-1)
        message = self.value_mlp(value_input)
        message = rearrange(message, 'e (h d) -> e h d', h=self.n_heads)

        weighted_message = message * alpha.view(-1, self.n_heads, 1)

        return weighted_message


class EdgeUpdateModule(nn.Module):
    def __init__(self, d_emb, dropout=0.1):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * d_emb, d_emb), nn.GELU(),
            nn.Linear(d_emb, d_emb), nn.GELU(),
            nn.Linear(d_emb, d_emb),
        )
        self.norm = nn.LayerNorm(d_emb)
        self.dropout = nn.Dropout(dropout)

    def forward(self, edge_attr, x, edge_index):
        x_i, x_j = x[edge_index[0]], x[edge_index[1]]
        update_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        update_delta = self.edge_mlp(update_input)
        return self.norm(edge_attr + self.dropout(update_delta))


class GlobalContextGating(nn.Module):
    def __init__(self, d_emb):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_emb, d_emb), nn.ReLU(),
            nn.Linear(d_emb, d_emb)
        )

    def forward(self, x, batch_idx):
        global_context = scatter_mean(x, batch_idx, dim=0)
        gates = torch.sigmoid(self.gate_mlp(global_context))
        return x * gates[batch_idx]


class RefactoredGNNLayer(nn.Module):
    def __init__(self, d_emb, n_heads, dropout=0.1):
        super().__init__()
        self.message_passing = AttentionMessagePassing(d_emb, n_heads, dropout)
        self.ff_block = FeedForwardBlock(d_emb, expansion_factor=4, dropout=dropout)
        # self.edge_updater = EdgeUpdateModule(d_emb, dropout)
        self.global_gating = GlobalContextGating(d_emb)

    def forward(self, node_feats, edge_feats, edge_index, batch_idx, update_edges=True):
        h_after_mp = self.message_passing(x=node_feats, edge_index=edge_index, edge_attr=edge_feats)
        h_after_ff = self.ff_block(x=h_after_mp, residual=node_feats)

        # if update_edges:
        #     e_updated = self.edge_updater(edge_attr=edge_feats, x=h_after_ff, edge_index=edge_index)
        # else:
        #     e_updated = edge_feats  # 如果不更新，直接返回原有的边特征
        e_updated = edge_feats
        h_final = self.global_gating(x=h_after_ff, batch_idx=batch_idx)
        return h_final, e_updated


# class ComposableGNN(nn.Module):
#     def __init__(self, num_layers, d_emb, n_heads, dropout=0.1):
#         super().__init__()
#         self.num_layers = num_layers
#         self.layers = nn.ModuleList(
#             [RefactoredGNNLayer(d_emb, n_heads, dropout) for _ in range(num_layers)]
#         )
#
#     def forward(self, node, edge, edge_index, batch_idx):
#         # print("--- Entering ComposableGNN forward ---")  # 确认进入了新的方法
#         for i, layer in enumerate(self.layers):
#             is_last_layer = (i == self.num_layers - 1)
#             # 打印每一层的状态
#             # print(f"Processing Layer {i}, is_last_layer: {is_last_layer}, update_edges: {not is_last_layer}")
#
#             node, edge = layer(node, edge, edge_index, batch_idx, update_edges=not is_last_layer)
#         # print("--- Exiting ComposableGNN forward ---")
#         return node, edge
class ComposableGNN(nn.Module):
    def __init__(self, num_layers, d_emb, n_heads, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers

        # 使用 ModuleDict 来存储每一层的不同组件
        self.layers = nn.ModuleDict()

        for i in range(self.num_layers):
            # --- 每一层都需要的模块 ---
            self.layers[f'message_passing_{i}'] = AttentionMessagePassing(d_emb, n_heads, dropout)
            self.layers[f'ff_block_{i}'] = FeedForwardBlock(d_emb, expansion_factor=4, dropout=dropout)
            self.layers[f'global_gating_{i}'] = GlobalContextGating(d_emb)

            # --- 关键修改：只为非最后一层创建 edge_updater ---
            if i < self.num_layers - 1:
                self.layers[f'edge_updater_{i}'] = EdgeUpdateModule(d_emb, dropout)

    def forward(self, node, edge, edge_index, batch_idx):
        # 循环遍历每一层
        for i in range(self.num_layers):
            # 从 ModuleDict 中获取当前层的模块
            message_passing_layer = self.layers[f'message_passing_{i}']
            ff_block_layer = self.layers[f'ff_block_{i}']
            global_gating_layer = self.layers[f'global_gating_{i}']

            h_after_mp = message_passing_layer(x=node, edge_index=edge_index, edge_attr=edge)

            h_after_ff = ff_block_layer(x=h_after_mp, residual=node)

            if f'edge_updater_{i}' in self.layers:
                edge_updater_layer = self.layers[f'edge_updater_{i}']
                edge_updated = edge_updater_layer(edge_attr=edge, x=h_after_ff, edge_index=edge_index)
            else:
                edge_updated = edge

            h_final = global_gating_layer(x=h_after_ff, batch_idx=batch_idx)

            node = h_final
            edge = edge_updated

        return node, edge
