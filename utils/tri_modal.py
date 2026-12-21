"""MFAN/GINMCL shared six-direction fusion and three-step adversarial training."""
import torch
from torch import nn
from torch.nn import functional as F
from utils.layers import TextCNN, labels, output
from utils.mfan_attention import TransformerBlock


class TriModalFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = config.hidden_dim
        self.token_projection = nn.Linear(config.text_dim, h)
        self.image_projection = nn.Linear(config.image_dim, h)
        self.text_cnn = TextCNN(h, h)
        self.attention = TransformerBlock(h, n_heads=config.heads, attn_dropout=0)
        self.align_text = nn.Linear(h, h)
        self.align_graph = nn.Linear(h, h)
        self.classifier = nn.Sequential(nn.Linear(6*h, 3*h), nn.ReLU(), nn.Dropout(config.dropout),
                                        nn.Linear(3*h, 2*h), nn.ReLU(), nn.Linear(2*h, h), nn.ReLU(),
                                        nn.Dropout(config.dropout), nn.Linear(h, 2))

    def modalities(self, batch, graph):
        seq = [self.token_projection(s['tokens'][0].float()) * s['token_mask'][0, :, None] for s in batch]
        tokens = nn.utils.rnn.pad_sequence(seq, batch_first=True)
        image = self.image_projection(torch.stack([s['image_global'].float() for s in batch]))
        return tokens, graph, image

    def fuse(self, tokens, graph, image):
        tokens = self.attention(tokens, tokens, tokens)
        text = self.text_cnn(tokens)[:, None]
        graph, image = graph[:, None], image[:, None]
        text = self.attention(text, text, text)
        graph = self.attention(graph, graph, graph)
        image = self.attention(image, image, image)
        text = self.attention(image, text, text)
        aligned_text = self.align_text(text[:, 0])
        aligned_graph = self.align_graph(graph[:, 0])
        pairs = [(text, graph), (graph, text), (text, image), (image, text), (graph, image), (image, graph)]
        fused = torch.cat([self.attention(a, b, b)[:, 0] for a, b in pairs], -1)
        return self.classifier(fused), aligned_text, aligned_graph, image[:, 0]

    def adversarial_loss(self, tokens, graph, image, target):
        # EBLM embeddings are frozen. Perturb their trainable projected token view.
        base = tokens.detach()
        delta = torch.zeros_like(base)
        for _ in range(3):
            delta.requires_grad_(True)
            logits = self.fuse(base+delta, graph.detach(), image.detach())[0]
            gradient = torch.autograd.grad(F.cross_entropy(logits, target), delta)[0]
            delta = (delta + 1.8*gradient/gradient.norm().clamp_min(1e-8)).detach()
            delta = delta * min(1., 6./delta.norm().clamp_min(1e-8).item())
        return F.cross_entropy(self.fuse(tokens+delta, graph, image)[0], target)

    def classify(self, batch, graph, classification_weight=1., alignment_weight=1., contrastive=False):
        tokens, graph, image = self.modalities(batch, graph)
        logits, text_align, graph_align, image_feature = self.fuse(tokens, graph, image)
        losses = {'modality_alignment': alignment_weight*F.mse_loss(text_align, graph_align)}
        if contrastive:
            # Exactly the historical author compute_contrastive_loss: graph positive,
            # image negative and margin=1 (not an invented InfoNCE substitute).
            pos = F.cosine_similarity(text_align, graph_align)
            neg = F.cosine_similarity(text_align, image_feature)
            losses['contrastive_margin'] = F.relu(neg-pos+1.).mean()
        if self.training:
            losses['adversarial'] = self.adversarial_loss(tokens, graph, image, labels(batch, logits.device))
        result = output(logits, batch, losses)
        result['losses']['classification'] *= classification_weight
        result['loss'] = sum(result['losses'].values())
        return result
