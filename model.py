
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .losses import SupConLoss, intra_class_variance_loss, spatial_smoothness_loss

class GeneTokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, pad_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
    def forward(self, token_ids: Tensor) -> Tensor:
        return self.embed(token_ids)

class ValueEncoder(nn.Module):
    def __init__(self, d_model: int, hidden: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        hidden = hidden or max(64, d_model // 2)
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
    def forward(self, values: Tensor) -> Tensor:
        return self.net(values.unsqueeze(-1))

class TinyTransformer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, nlayers: int, dropout: float = 0.1, freeze: bool = False):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
        if freeze:
            for p in self.enc.parameters():
                p.requires_grad = False
    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        return self.enc(x, src_key_padding_mask=key_padding_mask)

class GaussianFourierFeatures(nn.Module):
    def __init__(self, in_dims: int = 2, out_dim: int = 64, sigma: float = 10.0):
        super().__init__()
        self.B = nn.Parameter(torch.randn(in_dims, out_dim // 2) / sigma, requires_grad=False)
    def forward(self, x: Tensor) -> Tensor:
        proj = 2 * math.pi * x @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class SpatialBackbone(nn.Module):
    def __init__(
        self,
        coord_in_dims: int = 2,
        coord_feat_dim: int = 64,
        extra_dim: int = 0,
        hidden: int = 256,
        knn_k: int = 8,
        use_neighbor_attn: bool = True,
    ):
        super().__init__()
        self.knn_k = knn_k
        self.use_neighbor_attn = use_neighbor_attn
        self.fourier = GaussianFourierFeatures(coord_in_dims, coord_feat_dim)
        in_dim = coord_feat_dim + (extra_dim if extra_dim > 0 else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        if use_neighbor_attn:
            self.q = nn.Linear(hidden, hidden, bias=False)
            self.k = nn.Linear(hidden, hidden, bias=False)
            self.v = nn.Linear(hidden, hidden, bias=False)
            self.scale = hidden ** -0.5
    def forward(self, coords: Tensor, extra: Optional[Tensor] = None) -> Tensor:
        feat = self.fourier(coords)
        if extra is not None:
            feat = torch.cat([feat, extra], dim=-1)
        x = self.mlp(feat)
        if self.use_neighbor_attn and x.shape[0] > 1 and self.knn_k > 0:
            with torch.no_grad():
                d = torch.cdist(coords, coords)
                k_eff = min(self.knn_k + 1, d.shape[1])
                idx = torch.topk(d, k=k_eff, largest=False).indices[:, 1:]
            q = self.q(x).unsqueeze(1)
            k = self.k(x)[idx]
            v = self.v(x)[idx]
            attn = (q * k).sum(-1) * self.scale
            attn = attn.softmax(dim=-1)
            agg = (attn.unsqueeze(-1) * v).sum(1)
            x = x + agg
        return x

class CrossModalGatingFiLM(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.film = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim * 2),
        )
    def forward(self, expr: Tensor, spa: Tensor) -> tuple[Tensor, Tensor]:
        g = torch.sigmoid(self.gate(torch.cat([expr, spa], dim=-1)))
        z = g * expr + (1 - g) * spa
        gamma, beta = self.film(torch.cat([expr, spa], dim=-1)).chunk(2, dim=-1)
        z = z * (1 + torch.tanh(gamma)) + torch.tanh(beta)
        return z, g.squeeze(-1)

from dataclasses import dataclass
@dataclass
class SCSPICEConfig:
    vocab_size: int
    d_model: int = 256
    nhead: int = 8
    dim_ff: int = 512
    nlayers: int = 4
    pad_idx: int = 0
    dropout: float = 0.1
    freeze_backbone: bool = False
    coord_in_dims: int = 2
    coord_feat_dim: int = 64
    extra_spatial_dim: int = 0
    spatial_hidden: int = 256
    knn_k: int = 8
    use_neighbor_attn: bool = True
    num_classes: int = 0
    num_batches: int = 0
    refine_steps: int = 3
    use_batch_correction: bool = True
    lambda_ce: float = 1.0
    lambda_supcon: float = 1.0
    lambda_align: float = 0.5
    lambda_intra: float = 1.0
    lambda_spatial: float = 0.1

class BatchCorrection(nn.Module):
    def __init__(self, embed_dim: int, num_batches: int):
        super().__init__()
        self.batch_embed = nn.Embedding(num_batches, embed_dim)
    def forward(self, x: Tensor, batch_labels: Tensor) -> Tensor:
        return x - self.batch_embed(batch_labels)

class IterativeRefinement(nn.Module):
    def __init__(self, embed_dim: int, steps: int = 3, p: float = 0.1):
        super().__init__()
        self.steps = steps
        self.refine = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(embed_dim, embed_dim),
        )
    def forward(self, x: Tensor) -> Tensor:
        for _ in range(self.steps):
            x = x + self.refine(x)
        return x

class Classifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)
    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x)

class SCSPICE(nn.Module):
    def __init__(self, cfg: SCSPICEConfig):
        super().__init__()
        self.cfg = cfg
        self.gene_tok = GeneTokenEmbedding(cfg.vocab_size, cfg.d_model, pad_idx=cfg.pad_idx)
        self.val_enc  = ValueEncoder(cfg.d_model, dropout=cfg.dropout)
        self.tok_norm = nn.LayerNorm(cfg.d_model)
        self.backbone = TinyTransformer(cfg.d_model, cfg.nhead, cfg.dim_ff, cfg.nlayers, cfg.dropout, cfg.freeze_backbone)
        self.spa = SpatialBackbone(cfg.coord_in_dims, cfg.coord_feat_dim, cfg.extra_spatial_dim,
                                   cfg.spatial_hidden if cfg.spatial_hidden>0 else cfg.d_model,
                                   cfg.knn_k, cfg.use_neighbor_attn)
        self.spa_proj = nn.Linear(cfg.spatial_hidden, cfg.d_model) if cfg.spatial_hidden not in (0, cfg.d_model) else nn.Identity()
        self.fuse = CrossModalGatingFiLM(cfg.d_model)
        self.classifier = Classifier(cfg.d_model, cfg.num_classes) if cfg.num_classes > 0 else None
        self.batch_corr = BatchCorrection(cfg.d_model, cfg.num_batches) if (cfg.num_batches > 0 and cfg.use_batch_correction) else None
        self.refiner = IterativeRefinement(cfg.d_model, steps=cfg.refine_steps)
        self.supcon = SupConLoss()
        self.ce = nn.CrossEntropyLoss()
        self.align = nn.MSELoss()

    def _mean_pool(self, x: Tensor, key_padding_mask: Optional[Tensor]) -> Tensor:
        if key_padding_mask is None:
            return x.mean(1)
        mask = (~key_padding_mask).float().unsqueeze(-1)
        s = (x * mask).sum(1); c = mask.sum(1).clamp_min(1.0)
        return s / c

    def encode_expression(self, token_ids: Tensor, values: Tensor, key_padding_mask: Optional[Tensor]) -> Tensor:
        tok = self.gene_tok(token_ids)
        val = self.val_enc(values)
        x = self.tok_norm(tok + val)
        return self.backbone(x, key_padding_mask)

    def encode_spatial(self, coords: Tensor, extra_spatial: Optional[Tensor] = None) -> Tensor:
        z = self.spa(coords, extra_spatial)
        return self.spa_proj(z)

    def forward(self, inputs: List[Tensor], labels: Optional[Tensor] = None, batch_labels: Optional[Tensor] = None):
        token_ids, values, coords = inputs[0], inputs[1], inputs[2]
        extra = inputs[3] if len(inputs)>3 and inputs[3] is not None else None
        pad_mask = inputs[4] if len(inputs)>4 and inputs[4] is not None else None

        enc_out = self.encode_expression(token_ids, values, pad_mask)
        expr_cell = self._mean_pool(enc_out, pad_mask)

        spa_cell = self.encode_spatial(coords, extra)
        fused, gate = self.fuse(expr_cell, spa_cell)

        if self.batch_corr is not None and batch_labels is not None:
            fused = self.batch_corr(fused, batch_labels)
        fused = self.refiner(fused)

        logits = self.classifier(fused) if self.classifier is not None else fused.new_zeros((fused.shape[0], 1))
        modality_embeddings = [expr_cell, spa_cell]

        losses = {}
        if labels is not None:
            losses['ce'] = self.ce(logits, labels) if self.classifier is not None else fused.new_zeros(())
            losses['supcon'] = self.supcon(fused, labels)
            losses['align'] = self.align(F.normalize(expr_cell, dim=1), F.normalize(spa_cell, dim=1))
            losses['intra_var'] = intra_class_variance_loss(fused, labels)
            losses['spatial'] = spatial_smoothness_loss(coords, fused, k=self.cfg.knn_k)
            losses['total'] = (
                self.cfg.lambda_ce * losses['ce']
                + self.cfg.lambda_supcon * losses['supcon']
                + self.cfg.lambda_align * losses['align']
                + self.cfg.lambda_intra * losses['intra_var']
                + self.cfg.lambda_spatial * losses['spatial']
            )

        return logits, fused, modality_embeddings, losses
