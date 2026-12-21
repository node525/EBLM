"""MCAN author DCT CNN and feature-coordinate co-attention with EBLM backbones."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from utils.layers import load_module, output

author = load_module(Path(__file__).with_name('author_layers.py'), 'mcan_author_layers')


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        self.text = nn.Linear(config.text_dim, h)
        self.image = nn.Linear(config.image_dim, h)
        self.dct_cnn = author.DctCNN(h, config.dropout, [3, 3, 3], [32, 64, 128])
        self.frequency = nn.Linear(4096, h)
        # Author scales attention using (dim_per_head // heads)**-.5.
        # At smaller hidden sizes use a valid head count for that expression.
        heads = min(config.heads, int(h**.5))
        while h % heads:
            heads -= 1
        self.fusion = author.multimodal_fusion_layer(h, heads, 4*h, config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Sequential(nn.Linear(h, 35), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(35, 2))

    def forward(self, batch):
        text = self.dropout(F.relu(self.text(torch.stack([s['text_global'][0].float() for s in batch]))))
        image = self.dropout(F.relu(self.image(torch.stack([s['image_global'].float() for s in batch]))))
        frequency = self.dropout(F.relu(self.frequency(self.dct_cnn(torch.stack([s['dct'].float() for s in batch])))))
        fused = self.fusion(image, frequency)
        fused = self.fusion(fused, text)
        return output(self.classifier(fused), batch)
