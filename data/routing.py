from __future__ import annotations

from dataclasses import dataclass

import torch

from data.embeddings import collate_embedding_pairs


def route_items(items, keep):
    if len(items) != len(keep):
        raise ValueError("Structure keep mask length must match the batch")
    routed = []
    selected = []
    for item, requested in zip(items, keep):
        sample = dict(item)
        present = (
            sample.get("protein_structure") is not None
            and sample.get("ligand_structure") is not None
        )
        use_structure = bool(requested) and present
        if not use_structure:
            sample["protein_structure"] = None
            sample["ligand_structure"] = None
        routed.append(sample)
        selected.append(use_structure)
    batch = collate_embedding_pairs(routed)
    batch["dta_mode"] = torch.tensor(selected, dtype=torch.bool)
    return batch


@dataclass
class JointCollator:
    mode: str = "train"
    structure_dropout: float = 0.5

    def __call__(self, items):
        if not 0 <= self.structure_dropout <= 1:
            raise ValueError("structure_dropout must be in [0, 1]")
        if self.mode == "train":
            keep = (torch.rand(len(items)) >= self.structure_dropout).tolist()
        elif self.mode == "dti":
            keep = [False] * len(items)
        elif self.mode == "dta":
            keep = [True] * len(items)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return route_items(items, keep)
