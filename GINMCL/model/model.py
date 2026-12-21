"""Adapt the recovered author source (0434cdf), fixing its batch-dependent pooling.
Three GIN layers, six-way MFAN fusion, alignment, author margin loss and PGD.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv
from utils.tri_modal import TriModalFusion


class Model(TriModalFusion):
    def __init__(self, config, context):
        super().__init__(config)
        h = config.hidden_dim
        self.node_embedding = nn.Parameter(context['x'].clone())
        self.node_projection = nn.Linear(config.text_dim, h)
        self.register_buffer('edges', context['edge_index'])
        self.post_ids = context['post_ids']
        self.gin_layers = nn.ModuleList(GINConv(nn.Sequential(nn.Linear(h, h), nn.ReLU(),
                                                             nn.Linear(h, h), nn.BatchNorm1d(h))) for _ in range(3))

    def forward(self, batch):
        nodes = self.node_projection(self.node_embedding)
        for layer in self.gin_layers:
            nodes = F.relu(layer(nodes, self.edges))
        # Author code pools arbitrary contiguous chunks depending on batch size.
        # Index the corresponding post in the real social graph instead.
        indices = torch.tensor([self.post_ids[s['id']] for s in batch], device=nodes.device)
        return self.classify(batch, nodes[indices], contrastive=True)
