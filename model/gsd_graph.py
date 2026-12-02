"""Graph message passing used by the geometry-conditioned sequence decoder."""

import math
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax, scatter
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
        attention_logits = self.attention_mlp(attention_input)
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
        global_context = scatter(x, batch_idx, dim=0, reduce="mean")
        gates = torch.sigmoid(self.gate_mlp(global_context))
        return x * gates[batch_idx]

class GSDGraphNetwork(nn.Module):
    def __init__(self, num_layers, d_emb, n_heads, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers

        self.layers = nn.ModuleDict()

        for i in range(self.num_layers):

            self.layers[f'message_passing_{i}'] = AttentionMessagePassing(d_emb, n_heads, dropout)
            self.layers[f'ff_block_{i}'] = FeedForwardBlock(d_emb, expansion_factor=4, dropout=dropout)
            self.layers[f'global_gating_{i}'] = GlobalContextGating(d_emb)

            if i < self.num_layers - 1:
                self.layers[f'edge_updater_{i}'] = EdgeUpdateModule(d_emb, dropout)

    def forward(self, node, edge, edge_index, batch_idx):

        for i in range(self.num_layers):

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
