
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: Tensor, labels: Tensor) -> Tensor:
        z = F.normalize(features, dim=1)
        sim = torch.matmul(z, z.T) / self.temperature  # (B,B)
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.T).float()
        logits_mask = torch.ones_like(mask) - torch.eye(mask.shape[0], device=mask.device)
        mask = mask * logits_mask
        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)
        mean_log_prob = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-12)
        return -mean_log_prob.mean()

def intra_class_variance_loss(latent: Tensor, labels: Tensor) -> Tensor:
    loss = latent.new_zeros(())
    for c in labels.unique():
        idx = (labels == c).nonzero(as_tuple=True)[0]
        if idx.numel() < 2:
            continue
        cluster = latent.index_select(0, idx)
        center = cluster.mean(dim=0, keepdim=True)
        loss = loss + ((cluster - center) ** 2).mean()
    return loss

def spatial_smoothness_loss(coords: Tensor, emb: Tensor, k: int = 8) -> Tensor:
    if emb.shape[0] < 3:
        return emb.new_zeros(())
    with torch.no_grad():
        d = torch.cdist(coords, coords)  # (B,B)
        k_eff = min(k + 1, d.shape[1])
        nn_idx = torch.topk(d, k=k_eff, largest=False).indices[:, 1:]  # (B,k)
    neigh = emb[nn_idx]  # (B,k,H)
    diff = (emb.unsqueeze(1) - neigh).pow(2).mean()
    return diff
