"""Port of upstream/cnn.py: three CNN branches and similarity objective.
Microblogs have no headline/body distinction: source is used for both text views.
EBLM SigLIP patch vectors replace the original image-to-text features.
"""
import torch
from torch import nn
from torch.nn import functional as F
from utils.layers import TextCNN, source_tokens, output, labels


class Model(nn.Module):
    def __init__(self, config, context=None):
        super().__init__()
        h = config.hidden_dim
        self.headline = TextCNN(config.text_dim, h, (3, 4))
        self.body = TextCNN(config.text_dim, h, (3, 4))
        self.image = TextCNN(config.image_dim, h, (3, 4))
        self.classifier = nn.Linear(3*h, 2)

    def forward(self, batch):
        head = torch.cat([self.headline(source_tokens(s)[None]) for s in batch])
        body = torch.cat([self.body(source_tokens(s)[None]) for s in batch])
        image = torch.cat([self.image(s['patches'].float()[None]) for s in batch])
        similarity = (1 + F.cosine_similarity(torch.cat((head, body), -1), torch.cat((image, image), -1))) / 2
        similarity = similarity.clamp(1e-6, 1-1e-6)
        # Original SAFE: y=0 fake, y=1 real; supplied EBLM labels have the reverse meaning.
        valid = torch.tensor([s['image_mask'] for s in batch], device=image.device)
        loss_sim = F.binary_cross_entropy(similarity[valid], 1-labels(batch, image.device)[valid].float()) if valid.any() else similarity.sum()*0
        result = output(self.classifier(torch.cat((head, body, image), -1)), batch, {'similarity': .4*loss_sim})
        result['losses']['classification'] = .6*result['losses']['classification']
        result['loss'] = sum(result['losses'].values())
        return result
