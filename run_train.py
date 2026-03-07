
from __future__ import annotations
import argparse, torch
from torch.utils.data import DataLoader, random_split
from .config import SCSPICEConfig, TrainConfig
from .model import SCSPICE
from .datasets import SCSPICEDataset, collate_fn
from .train import Trainer
from .utils import seed_everything

def build_synth_dataset(N=1024, S=128, vocab=2048, Cextra=3, Batches=5, Classes=6):
    torch.manual_seed(0)
    token_ids = torch.randint(0, vocab, (N, S))
    values    = torch.rand(N, S)
    coords    = torch.rand(N, 2) * 512.0
    extra     = torch.randn(N, Cextra) if Cextra>0 else None
    pad_mask  = torch.zeros(N, S, dtype=torch.bool)
    labels        = torch.randint(0, Classes, (N,))
    batch_labels  = torch.randint(0, Batches, (N,))
    return SCSPICEDataset(token_ids, values, coords, extra, pad_mask, labels, batch_labels)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="run a quick synthetic demo")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    args = parser.parse_args()

    seed_everything(42)

    dataset = build_synth_dataset(N=512 if args.demo else 1024)
    cfg = SCSPICEConfig(
        vocab_size=2048, d_model=256, nhead=8, dim_ff=512, nlayers=4,
        coord_in_dims=2, extra_spatial_dim=3,
        num_classes=6, num_batches=5, use_batch_correction=True, refine_steps=2
    )

    n_train = int(len(dataset) * 0.9)
    n_valid = len(dataset) - n_train
    train_ds, valid_ds = random_split(dataset, [n_train, n_valid])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    train_cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, save_dir=args.save_dir)
    model = SCSPICE(cfg)
    trainer = Trainer(model, train_cfg)
    trainer.fit(train_loader, valid_loader)

if __name__ == "__main__":
    main()
