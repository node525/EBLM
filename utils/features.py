"""Inference-only frozen-backbone feature extraction shared by the baselines."""
from collections import OrderedDict
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer
from utils.backbones import text_backbone, vision_backbone


class FrozenBackbones:
    def __init__(self, text_path, image_path, device, max_length, batch_size,
                 text_pooling="cls", text_adapter=None, vision_adapter=None, idf_weights=None):
        if any(value is not None for value in (text_adapter, vision_adapter, idf_weights)):
            raise ValueError("Baseline source package uses frozen backbone features only")
        self.device, self.max_length, self.batch_size = device, max_length, batch_size
        self.text_pooling = text_pooling
        self.tokenizer = AutoTokenizer.from_pretrained(text_path, local_files_only=True)
        self.text, _ = text_backbone(text_path, None, device)
        self.text.eval()
        self.vision = vision_backbone(image_path, None, device).eval()
        self.processor = AutoImageProcessor.from_pretrained(image_path, local_files_only=True, use_fast=False)
        self.cache = OrderedDict()

    @torch.no_grad()
    def encode(self, thread):
        texts = thread["texts"]
        unique = list(dict.fromkeys(texts))
        encoded = {text: self.cache[text] for text in unique if text in self.cache}
        missing = [text for text in unique if text not in encoded]
        for begin in range(0, len(missing), self.batch_size):
            names = missing[begin:begin + self.batch_size]
            batch = self.tokenizer(names, padding="max_length", truncation=True, max_length=self.max_length,
                                   return_tensors="pt", return_special_tokens_mask=True)
            special = batch.pop("special_tokens_mask")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                output = self.text(**{key: value.to(self.device) for key, value in batch.items()})
                hidden = output.last_hidden_state
            masks = batch["attention_mask"].bool() & ~special.bool()
            mask = masks.to(self.device)
            means = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            pooled = hidden[:, 0].float() if self.text_pooling == "cls" else means
            if self.text_pooling == "cls_mean":
                pooled = .5 * (means + hidden[:, 0].float())
            hidden, pooled = hidden.cpu().half(), pooled.cpu().half()
            for index, name in enumerate(names):
                length = int(batch["attention_mask"][index].sum())
                item = (pooled[index].clone(), hidden[index, :length].clone(), masks[index, :length].clone())
                encoded[name] = item
                self.cache[name] = item
                if len(self.cache) > 4096:
                    self.cache.popitem(last=False)
        image_dim = self.vision.config.hidden_size
        if thread["image"]:
            with Image.open(thread["image"]) as handle:
                inputs = self.processor(images=handle.convert("RGB"), return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                output = self.vision(**{key: value.to(self.device) for key, value in inputs.items()})
            image, patches = output.pooler_output[0].cpu().half(), output.last_hidden_state[0].cpu().half()
        else:
            image = torch.zeros(image_dim, dtype=torch.float16)
            patches = torch.zeros(1, image_dim, dtype=torch.float16)
        lookup = {text: index for index, text in enumerate(unique)}
        lengths = torch.tensor([len(encoded[text][1]) for text in unique])
        return {
            "text_global": torch.stack([encoded[text][0] for text in texts]),
            "tokens": torch.cat([encoded[text][1] for text in unique]),
            "token_mask": torch.cat([encoded[text][2] for text in unique]),
            "token_offsets": torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0))),
            "token_indices": torch.tensor([lookup[text] for text in texts]),
            "text_valid": torch.tensor([bool(text.strip()) for text in thread["texts"]]),
            "image_global": image,
            "patches": patches,
            "image_mask": bool(thread["image"]),
        }
