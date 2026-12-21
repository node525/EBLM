"""Port of upstream/src/EANN.py with EBLM token/image features and modern GRL."""
import torch
from torch import nn
from torch.nn import functional as F
from utils.layers import TextCNN, source_tokens, output, labels


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -grad


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        self.text_cnn = TextCNN(config.text_dim, h, (1, 2, 3, 4))
        self.image_fc = nn.Linear(config.image_dim, h)
        self.classifier = nn.Linear(2*h, 2)
        self.event_classifier = nn.Sequential(nn.Linear(2*h, h), nn.LeakyReLU(), nn.Linear(h, config.events))

    def forward(self, batch):
        text = torch.cat([self.text_cnn(source_tokens(s)[None]) for s in batch])
        image = F.leaky_relu(self.image_fc(torch.stack([s['image_global'].float() for s in batch])))
        fused = torch.cat((text, image), -1)
        events = torch.tensor([s['event'] for s in batch], device=fused.device)
        valid = events >= 0
        losses = {}
        if self.training and valid.any():
            losses['event_adversarial'] = F.cross_entropy(self.event_classifier(Reverse.apply(fused))[valid], events[valid])
        return output(self.classifier(fused), batch, losses)
