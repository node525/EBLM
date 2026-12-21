"""GLAN local CNN/reply attention plus global post-user graph attention.
Ported from upstream/model/GLAN.py; PyG GAT replaces the old custom GAT API.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from utils.layers import TextCNN, output


class Model(nn.Module):
    def __init__(self, config, context):
        super().__init__()
        h = config.hidden_dim
        self.source_cnn = TextCNN(config.text_dim, h)
        self.reply_cnn = TextCNN(config.text_dim, h)
        self.reply_attention = nn.MultiheadAttention(h, config.heads, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(2*h, h), nn.ReLU(), nn.Linear(h, 1))
        self.fuse = nn.Linear(2*h, 1)
        self.register_buffer('node_features', context['x'])
        self.register_buffer('edges', context['edge_index'])
        self.post_ids = context['post_ids']
        self.node_embedding = nn.Parameter(context['x'].clone())
        self.global_gat1 = GATConv(config.text_dim, h//config.heads, heads=config.heads, dropout=config.dropout)
        self.global_gat2 = GATConv(h, h, heads=1, concat=False, dropout=config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Sequential(nn.Linear(2*h, h), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(h, 2))

    def forward(self, batch):
        local = []
        for s in batch:
            tokens = s['tokens'].float()*s['token_mask'][..., None]
            source = self.source_cnn(tokens[:1])
            if len(tokens) > 1:
                replies = self.reply_cnn(tokens[1:])[None]
                replies = self.reply_attention(replies, replies, replies, need_weights=False)[0][0]
                scores = self.attention(torch.cat((source.expand(len(replies), -1), replies), -1)).softmax(0)
                reply = (scores*replies).sum(0, keepdim=True)
            else:
                reply = torch.zeros_like(source)
            alpha = self.fuse(torch.cat((source, reply), -1)).sigmoid()
            local.append(alpha*source + (1-alpha)*reply)
        global_nodes = self.global_gat2(F.elu(self.global_gat1(self.dropout(self.node_embedding), self.edges)), self.edges)
        indices = torch.tensor([self.post_ids[s['id']] for s in batch], device=global_nodes.device)
        return output(self.classifier(torch.cat((torch.cat(local), global_nodes[indices]), -1)), batch)
