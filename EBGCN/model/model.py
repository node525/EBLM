"""Use the author's bidirectional EBGCN; adapt zero-based edges and eval sampling."""
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from utils.layers import load_module, output

author = load_module(Path(__file__).resolve().parents[1] / 'upstream/model/EBGCN.py', 'author_ebgcn')


def edge_infer(self, x, edge_index):
    if edge_index.shape[1] == 0:
        return x.sum()*0, x.new_empty(0)
    row, col = edge_index
    differences = (x[row].unsqueeze(2) - x[col].unsqueeze(1)).abs()
    similarity = self.sim_network(differences)
    predicted = torch.sigmoid(self.fc1(similarity))
    mean = self.W_mean(differences)*similarity + self.B_mean(differences)
    logvar = torch.log(similarity.square()*self.W_bias(differences).clamp(-15, 10).exp()
                       + self.B_bias(differences).clamp(-15, 10).exp() + 1e-8)
    sampled = mean + torch.exp(.5*logvar)*torch.randn_like(mean) if self.training else mean
    target = self.fc2(sampled.sigmoid())
    consistency = F.kl_div(F.log_softmax(predicted, -1), F.softmax(target, -1), reduction='batchmean')
    return consistency, predicted.mean(-1).squeeze(1)


class SafeBatchNorm(nn.BatchNorm1d):
    def forward(self, x):
        if self.training and x.numel() // x.shape[1] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, self.momentum, self.eps)
        return super().forward(x)


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        args = SimpleNamespace(input_features=config.text_dim, hidden_features=config.hidden_dim,
                               output_features=config.hidden_dim, edge_num=2, dropout=config.dropout,
                               device='cpu', edge_infer_td=True, edge_infer_bu=True, num_class=2)
        self.network = author.EBGCN(args)
        for branch in (self.network.TDrumorGCN, self.network.BUrumorGCN):
            branch.edge_infer = edge_infer.__get__(branch)
            branch.bn1 = SafeBatchNorm(config.text_dim + config.hidden_dim)

    def forward(self, batch):
        logits, consistency = [], []
        for s in batch:
            x = s['text_global'].float()
            children = torch.arange(1, len(x), device=x.device)
            edges = torch.stack((s['parents'][1:], children))
            data = Data(x=x, edge_index=edges, BU_edge_index=edges.flip(0),
                        rootindex=torch.zeros(1, device=x.device, dtype=torch.long),
                        batch=torch.zeros(len(x), device=x.device, dtype=torch.long))
            self.network.TDrumorGCN.device = self.network.BUrumorGCN.device = x.device
            logit, td_loss, bu_loss = self.network(data)
            logits.append(logit)
            consistency.append(td_loss + bu_loss)
        return output(torch.cat(logits), batch, {'edge_consistency': .1*torch.stack(consistency).mean()})
