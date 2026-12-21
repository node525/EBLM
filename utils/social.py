"""Sparse MFAN signed attention and cosine-threshold latent links."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import softmax, add_self_loops, coalesce


def latent_edges(features, edges, threshold=.5):
    x = F.normalize(features.float(), dim=-1)
    result = [edges]
    for start in range(0, len(x), 256):
        row, col = (x[start:start+256] @ x.T > threshold).nonzero(as_tuple=True)
        result.append(torch.stack((col, row+start)))
    return coalesce(torch.cat(result, 1), num_nodes=len(x))


class SignedAttention(nn.Module):
    """Sparse equivalent of MFAN GraphAttentionLayer (positive and negative softmax)."""
    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(dim, dim, bias=False)
        self.left = nn.Parameter(torch.randn(dim)*.05)
        self.right = nn.Parameter(torch.randn(dim)*.05)
        self.combine = nn.Linear(2*dim, dim, bias=False)

    def forward(self, x, edges):
        edges, _ = add_self_loops(edges, num_nodes=len(x))
        source, target = edges
        hidden = self.projection(x)
        score = F.leaky_relu((hidden[target]*self.left).sum(-1)+(hidden[source]*self.right).sum(-1), .3)
        positive = softmax(score, target, num_nodes=len(x))
        negative = -softmax(-score, target, num_nodes=len(x))
        pos, neg = torch.zeros_like(x), torch.zeros_like(x)
        pos.index_add_(0, target, positive[:, None]*x[source])
        neg.index_add_(0, target, negative[:, None]*x[source])
        return self.combine(torch.cat((pos, neg), -1))
