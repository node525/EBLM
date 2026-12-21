"""PyTorch port of upstream/mvae.py; EBLM BERT tokens and SigLIP image input.
Text decoder reconstructs the original BERT token IDs (categorical likelihood).
"""
import torch
from torch import nn
from torch.nn import functional as F
from utils.layers import source_tokens, output


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        self.text_lstm = nn.LSTM(config.text_dim, 32, num_layers=2, bidirectional=True, batch_first=True)
        self.text_fc = nn.Sequential(nn.Linear(64, 32), nn.Tanh())
        self.image_fc = nn.Sequential(nn.Linear(config.image_dim, 1024), nn.Tanh(), nn.Linear(1024, 32), nn.Tanh())
        self.shared = nn.Sequential(nn.Linear(64, 64), nn.Tanh())
        self.mean = nn.Linear(64, h)
        self.logvar = nn.Linear(64, h)
        self.decoder_text_fc = nn.Sequential(nn.Linear(h, 32), nn.Tanh())
        self.decoder_lstm = nn.LSTM(32, 32, num_layers=2, batch_first=True)
        self.decoder_vocab = nn.Linear(32, config.vocab_size)
        self.decoder_image = nn.Sequential(nn.Linear(h, 32), nn.Tanh(), nn.Linear(32, 1024), nn.Tanh(), nn.Linear(1024, config.image_dim))
        self.classifier = nn.Sequential(nn.Linear(h, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, batch):
        text = []
        for s in batch:
            _, (hidden, _) = self.text_lstm(source_tokens(s)[None])
            text.append(self.text_fc(torch.cat((hidden[-2], hidden[-1]), -1)))
        image = torch.stack([s['image_global'].float() for s in batch])
        joint = self.shared(torch.cat((torch.cat(text), self.image_fc(image)), -1))
        mean, logvar = self.mean(joint), self.logvar(joint).clamp(-15, 10)
        z = mean + .01 * torch.exp(.5*logvar) * torch.randn_like(mean) if self.training else mean
        image_mask = torch.tensor([s['image_mask'] for s in batch], device=z.device)
        losses = {'kl': -.5*(1 + logvar - mean.square() - logvar.exp()).mean()}
        if image_mask.any():
            losses['image_reconstruction'] = F.mse_loss(self.decoder_image(z)[image_mask], image[image_mask])
        text_loss = []
        for i, s in enumerate(batch):
            ids = s['input_ids']
            context = self.decoder_text_fc(z[i:i+1])[:, None].expand(1, len(ids), -1)
            decoded, _ = self.decoder_lstm(context)
            text_loss.append(F.cross_entropy(self.decoder_vocab(decoded[0]), ids, ignore_index=0))
        losses['text_reconstruction'] = torch.stack(text_loss).mean()
        return output(self.classifier(z), batch, losses)
