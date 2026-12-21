"""QSAN equations 7--13 and rank-one semantic measurement, implemented from paper.
https://arxiv.org/html/2009.03823; EBLM BERT replaces word embeddings.
"""
import torch
from torch import nn
from torch.nn import functional as F
from utils.layers import output


class ComplexLinear(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.real = nn.Linear(inputs, outputs, bias=False)
        self.imag = nn.Linear(inputs, outputs, bias=False)

    def forward(self, x):
        return torch.complex(self.real(x.real)-self.imag(x.imag), self.real(x.imag)+self.imag(x.real))


def ctanh(x):
    return torch.complex(x.real.tanh(), x.imag.tanh())


def csoftmax(x):
    return torch.complex(x.real.softmax(0), x.imag.softmax(0))


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        self.dim = d = min(config.hidden_dim, 32)
        self.amplitude = nn.GRU(config.text_dim, d, batch_first=True)
        self.phase = nn.GRU(config.text_dim, d, batch_first=True)
        self.word_weights = nn.Linear(config.text_dim, 1)
        self.sentence_map = ComplexLinear(d*d, d)
        self.comment_map = ComplexLinear(d*d, d)
        self.attentions = nn.ModuleList(ComplexLinear(d, 1) for _ in range(4))
        self.measure_real = nn.Parameter(torch.randn(d, d)*.1)
        self.measure_imag = nn.Parameter(torch.randn(d, d)*.1)
        self.classifier = nn.Linear(4*d, 2)

    def density(self, tokens):
        tokens = tokens.float()[None]
        amplitude, _ = self.amplitude(tokens)
        phase, _ = self.phase(tokens)
        amplitude = F.normalize(amplitude[0], dim=-1)
        words = torch.complex(amplitude*phase[0].cos(), amplitude*phase[0].sin())
        weights = self.word_weights(tokens[0]).softmax(0).squeeze(-1)
        return torch.einsum('l,ld,le->de', weights.to(words.dtype), words, words.conj())

    def forward(self, batch):
        features = []
        for sample in batch:
            sentences = torch.stack([self.density(t) for t in sample['sentences']])
            comments = []
            for tokens, mask in zip(sample['tokens'][1:], sample['token_mask'][1:]):
                comments.append(self.density(tokens[mask] if mask.any() else tokens[:1]))
            # No comment evidence: zero matrices, with no artificial copied source.
            comments = torch.stack(comments) if comments else torch.zeros_like(sentences[:1])
            affinity = torch.einsum('nij,mji->nm', sentences, comments).real.tanh()
            smap = self.sentence_map(sentences.flatten(1))
            cmap = self.comment_map(comments.flatten(1))
            hs = ctanh(smap + affinity.to(cmap.dtype) @ cmap)
            hc = ctanh(cmap + affinity.T.to(smap.dtype) @ smap)
            states = []
            for index, (rho, hidden) in enumerate(((sentences, hs), (comments, hc), (sentences, hs), (comments, hc))):
                scores = self.attentions[index](hidden).squeeze(-1)
                weight = csoftmax(scores) if index < 2 else -csoftmax(-scores)
                states.append(torch.einsum('n,nij->ij', weight, rho))
            vectors = torch.complex(self.measure_real, self.measure_imag)
            vectors = vectors / vectors.abs().square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
            measurements = [torch.einsum('zi,ij,zj->z', vectors.conj(), rho, vectors).real for rho in states]
            features.append(torch.cat(measurements))
        return output(self.classifier(torch.stack(features)), batch)
