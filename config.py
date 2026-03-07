
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class SCSPICEConfig:
    # expression
    vocab_size: int
    d_model: int = 256
    nhead: int = 8
    dim_ff: int = 512
    nlayers: int = 4
    pad_idx: int = 0
    dropout: float = 0.1
    freeze_backbone: bool = False

    # spatial
    coord_in_dims: int = 2
    coord_feat_dim: int = 64
    extra_spatial_dim: int = 0
    spatial_hidden: int = 256
    knn_k: int = 8
    use_neighbor_attn: bool = True

    # heads / training
    num_classes: int = 0
    num_batches: int = 0
    refine_steps: int = 3
    use_batch_correction: bool = True
    lambda_ce: float = 1.0
    lambda_supcon: float = 1.0
    lambda_align: float = 0.5
    lambda_intra: float = 1.0
    lambda_spatial: float = 0.1

@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    grad_clip: float = 1.0
    amp: bool = True
    save_dir: str = "./checkpoints"
    log_interval: int = 20
    num_workers: int = 0
