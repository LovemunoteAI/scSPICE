
from __future__ import annotations
import torch

def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if logits.ndim == 1 or logits.shape[1] == 1:
        pred = (logits.squeeze(1) > 0).long()
    else:
        pred = logits.argmax(dim=1)
    return (pred == labels).float().mean().item()
