"""SpotFake fusion head; BERT/VGG encoders replaced by the requested EBLM encoders.
Author implementation: ../upstream/{Weibo,Twitter}_SpotFake.ipynb.
"""
import torch
from torch import nn
from utils.layers import output


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        self.text = nn.Sequential(nn.Linear(config.text_dim, h), nn.ReLU(), nn.Dropout(.4))
        self.image = nn.Sequential(nn.Linear(config.image_dim, h), nn.ReLU(), nn.Dropout(.4))
        self.classifier = nn.Sequential(nn.Linear(2*h, h), nn.ReLU(), nn.Dropout(.4), nn.Linear(h, 2))

    def forward(self, batch):
        text = torch.stack([s['text_global'][0].float() for s in batch])
        image = torch.stack([s['image_global'].float() for s in batch])
        return output(self.classifier(torch.cat((self.text(text), self.image(image)), -1)), batch)
