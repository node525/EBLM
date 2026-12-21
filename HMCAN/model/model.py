"""Author contextual transformers with EBLM hierarchical BERT and SigLIP patches."""
from pathlib import Path
import torch
from torch import nn
from easydict import EasyDict
from utils.layers import load_module, output

author = load_module(Path(__file__).resolve().parents[1] / 'upstream/model/HMCAN.py', 'author_hmcan')


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        ct = EasyDict(dropout=config.dropout, num_layers=2, num_heads=config.heads,
                      use_context=True, atn_ct_num_layers=2, atn_ct_num_heads=config.heads)
        self.text = nn.Linear(config.text_dim, h)
        self.image = nn.Linear(config.image_dim, h)
        self.text_image = author.TextImage_Transformer(ct, h)
        self.image_text = author.TextImage_Transformer(ct, h)
        self.classifier = nn.Sequential(nn.Linear(6*h, 256), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(256, 2))

    def forward(self, batch):
        features = []
        for s in batch:
            image = self.image(s['patches'].float())[None]
            groups = []
            mask = s['source_mask']
            for layer in s['hierarchy']:
                text = self.text(layer.float()[mask] if mask.any() else layer.float()[:1])[None]
                tmask, imask = text.new_ones(1, text.shape[1]), image.new_ones(1, image.shape[1])
                forward = self.text_image(text, tmask, image)
                reverse = self.image_text(image, imask, text)
                groups.append(.7*forward + .3*reverse)
            features.append(torch.cat(groups, -1))
        return output(self.classifier(torch.cat(features)), batch)
