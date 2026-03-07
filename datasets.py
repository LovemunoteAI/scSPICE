
from __future__ import annotations
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset

class SCSPICEDataset(Dataset):
    def __init__(
        self,
        token_ids: torch.Tensor,      
        values: torch.Tensor,         
        coords: torch.Tensor,         
        extra: Optional[torch.Tensor],
        pad_mask: torch.Tensor,       
        labels: torch.Tensor,         
        batch_labels: torch.Tensor    
    ):
        self.token_ids = token_ids
        self.values = values
        self.coords = coords
        self.extra = extra
        self.pad_mask = pad_mask
        self.labels = labels
        self.batch_labels = batch_labels

    def __len__(self):
        return self.token_ids.shape[0]

    def __getitem__(self, idx):
        item = {
            "token_ids": self.token_ids[idx],
            "values": self.values[idx],
            "coords": self.coords[idx],
            "pad_mask": self.pad_mask[idx],
            "labels": self.labels[idx],
            "batch_labels": self.batch_labels[idx],
        }
        item["extra"] = None if self.extra is None else self.extra[idx]
        return item

def collate_fn(batch: List[Dict]):
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if batch[0][k] is None:
            out[k] = None
            continue
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out
