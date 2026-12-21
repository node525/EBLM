"""BMR port: iMMoE, three views, consistency head and score bootstrapping.
Based on upstream/models/UAMFD_Net.py. Semantic backbones use EBLM outputs;
the author's trainable Bayar/Inception image-pattern branch is retained.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.vision_transformer import Block
from utils.layers import load_module, output, labels, position, source_tokens

pattern_module = load_module(Path(__file__).with_name('pattern_encoder.py'), 'bmr_pattern')


class SimpleGate(nn.Module):
    def forward(self, x):
        left, right = x.chunk(2, dim=-1)
        return left*right


class TokenAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, dim), SimpleGate(), nn.Linear(dim//2, 1))

    def forward(self, tokens):
        # Author TokenAttention intentionally uses unnormalized scores.
        return (self.attention(tokens)*tokens).sum(1)


class IMMoE(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.pool = TokenAttention(dim)
        self.gate = nn.Sequential(nn.Linear(dim, dim), SimpleGate(), nn.LayerNorm(dim//2), nn.Linear(dim//2, 3))
        self.experts = nn.ModuleList(Block(dim, heads) for _ in range(3))

    def forward(self, tokens):
        gates = self.gate(self.pool(tokens))
        return sum(expert(position(tokens))[:, 0]*gates[:, i:i+1] for i, expert in enumerate(self.experts))


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        if h % 2:
            raise ValueError('BMR SimpleGate requires an even hidden dimension')
        self.text = nn.Linear(config.text_dim, h)
        self.image = nn.Linear(config.image_dim, h)
        self.pattern_encoder = pattern_module.GoogLeNet(num_classes=h, use_SRM=True)
        self.text_experts = IMMoE(h, config.heads)
        self.image_experts = IMMoE(h, config.heads)
        self.multimodal_experts = IMMoE(h, config.heads)
        self.final_experts = IMMoE(h, config.heads)
        self.view_heads = nn.ModuleList(nn.Sequential(nn.Linear(h, 128), SimpleGate(), nn.LayerNorm(64), nn.Linear(64, 2)) for _ in range(3))
        self.consistency_head = nn.Sequential(nn.Linear(h, 128), SimpleGate(), nn.LayerNorm(64), nn.Linear(64, 2))
        self.score_maps = nn.ModuleList(nn.Sequential(nn.Linear(1, 128), SimpleGate(), nn.LayerNorm(64),
                                                     nn.Linear(64, 64), SimpleGate(), nn.LayerNorm(32), nn.Linear(32, 1)) for _ in range(4))
        self.irrelevant_token = nn.Parameter(torch.ones(h))
        self.classifier = nn.Sequential(nn.Linear(h, 128), SimpleGate(), nn.LayerNorm(64), nn.Linear(64, 2))

    def forward(self, batch):
        # iMMoE reads the first token. Preserve a global readout token after
        # replacing BERT/MAE with EBLM token and patch features.
        text_sequences = [self.text(torch.cat((s['text_global'][:1].float(), source_tokens(s)))) for s in batch]
        image_sequences = [self.image(torch.cat((s['image_global'].float()[None], s['patches'].float()))) for s in batch]
        texts, images, multimodal = [], [], []
        for text, image in zip(text_sequences, image_sequences):
            texts.append(self.text_experts(text[None]))
            images.append(self.image_experts(image[None]))
            multimodal.append(self.multimodal_experts(torch.cat((image, text))[None]))
        text, image, mm = torch.cat(texts), torch.cat(images), torch.cat(multimodal)
        pixels = torch.stack([s['pixels'].float() for s in batch])
        pattern = self.pattern_encoder(pixels)
        views = (image, text, pattern)
        predictions = [head(view) for head, view in zip(self.view_heads, views)]
        consistency = self.consistency_head(mm)
        weighted = [view*mapper(pred.softmax(-1)[:, 1:2].detach()) for view, pred, mapper in zip(views, predictions, self.score_maps)]
        irrelevance = self.irrelevant_token[None]*self.score_maps[3](consistency.softmax(-1)[:, :1].detach())
        all_views = torch.stack((weighted[0], weighted[1], mm, weighted[2], irrelevance), 1)
        target = labels(batch, mm.device)
        losses = {'unimodal': sum(F.cross_entropy(pred, target) for pred in predictions)/3}
        if self.training and len(batch) > 1:
            # Matched and shifted image-text pairs from TRAIN only.
            mismatched = []
            for index, text_seq in enumerate(text_sequences):
                mismatched.append(self.multimodal_experts(torch.cat((image_sequences[(index+1) % len(batch)], text_seq))[None]))
            mismatch_logits = self.consistency_head(torch.cat(mismatched))
            valid = torch.tensor([s['image_mask'] for s in batch], device=mm.device)
            if valid.any():
                losses['cross_modal_consistency'] = F.cross_entropy(consistency[valid], torch.zeros(int(valid.sum()), dtype=torch.long, device=mm.device))
                shifted = valid & valid.roll(-1)
                if shifted.any():
                    losses['cross_modal_consistency'] += F.cross_entropy(mismatch_logits[shifted], torch.ones(int(shifted.sum()), dtype=torch.long, device=mm.device))
        return output(self.classifier(self.final_experts(all_views)), batch, losses)
