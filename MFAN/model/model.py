"""MFAN: latent social links, sparse signed GAT, alignment and author fusion/PGD."""
import torch
from torch import nn
from torch.nn import functional as F
from utils.tri_modal import TriModalFusion
from utils.social import SignedAttention, latent_edges


class Model(TriModalFusion):
    def __init__(self, config, context):
        super().__init__(config)
        self.node_projection = nn.Linear(config.text_dim, config.hidden_dim)
        self.node_embedding = nn.Parameter(context['x'].clone())
        self.register_buffer('edges', latent_edges(context['x'], context['edge_index']))
        self.post_ids = context['post_ids']
        self.signed_gat1 = SignedAttention(config.hidden_dim)
        self.signed_gat2 = SignedAttention(config.hidden_dim)

    def forward(self, batch):
        nodes = self.node_projection(self.node_embedding)
        nodes = self.signed_gat2(F.elu(self.signed_gat1(nodes, self.edges)), self.edges).sigmoid()
        indices = torch.tensor([self.post_ids[s['id']] for s in batch], device=nodes.device)
        return self.classify(batch, nodes[indices], classification_weight=1.8, alignment_weight=2.4)
