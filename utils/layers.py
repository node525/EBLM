"""Small shared layers; method-specific computation lives in each model folder."""
import importlib.util
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_tokens(sample):
    x = sample['tokens'][0].float()
    mask = sample['token_mask'][0]
    return x[mask] if mask.any() else x[:1]


class TextCNN(nn.Module):
    def __init__(self, input_dim, output_dim, kernels=(3, 4, 5)):
        super().__init__()
        channels = max(1, output_dim // len(kernels))
        self.convs = nn.ModuleList(nn.Conv1d(input_dim, channels, k) for k in kernels)
        self.out = nn.Linear(channels * len(kernels), output_dim)

    def forward(self, tokens):
        # tokens: [N,L,D], each row is one source/reply.
        x = tokens.transpose(1, 2)
        x = F.pad(x, (0, max(0, max(c.kernel_size[0] for c in self.convs) - x.shape[-1])))
        return self.out(torch.cat([F.relu(c(x)).amax(-1) for c in self.convs], -1))


class CrossBlock(nn.Module):
    def __init__(self, dim, heads=4, dropout=.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))

    def forward(self, query, context, mask=None):
        x = self.norm1(query + self.attention(query, context, context, key_padding_mask=mask, need_weights=False)[0])
        return self.norm2(x + self.ff(x))


def position(x):
    pos = torch.arange(x.shape[-2], device=x.device).float()[:, None]
    freq = torch.exp(torch.arange(0, x.shape[-1], 2, device=x.device).float() * (-math.log(10000) / x.shape[-1]))
    pe = torch.zeros_like(x)
    pe[..., 0::2] = torch.sin(pos * freq)
    pe[..., 1::2] = torch.cos(pos * freq)
    return x + pe


def labels(batch, device):
    return torch.tensor([s['label'] for s in batch], device=device)


def output(logits, batch, losses=None):
    losses = dict(losses or {})
    losses['classification'] = F.cross_entropy(logits, labels(batch, logits.device))
    return dict(logits=logits, loss=sum(losses.values()), losses=losses)
