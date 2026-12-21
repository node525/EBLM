"""Inference-only loaders for the shared text and vision backbones."""
import re
import torch
from transformers import AutoModel, SiglipVisionModel


def clean_backbone_text(text):
    text = re.sub(r"https?://\S+", "http", text)
    text = re.sub(r"@[^\s:：,，。!！?？@]+", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


def text_backbone(path, adapter=None, device="cpu"):
    if adapter is not None:
        raise ValueError("Baseline source package supports frozen backbones only")
    model = AutoModel.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
    model.requires_grad_(False)
    return model.to(device), {}


def vision_backbone(path, adapter=None, device="cpu"):
    if adapter is not None:
        raise ValueError("Baseline source package supports frozen backbones only")
    model = SiglipVisionModel.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
    model.requires_grad_(False)
    return model.to(device)
