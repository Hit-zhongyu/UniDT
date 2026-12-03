from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.embeddings import EmbeddingPairDataset, move_batch_to_device
from data.routing import JointCollator
from utils.checkpoints import load_model
from utils.config import load_config
from utils.io import write_rows
from utils.paths import PROJECT_ROOT


@torch.inference_mode()
def predict(model, batches, task, device):
    if task not in {"dti", "dta"}:
        raise ValueError("task must be dti or dta")
    model.eval()
    rows = []
    for cpu_batch in batches:
        batch = move_batch_to_device(cpu_batch, device)
        if task == "dta" and not bool(batch["dta_mode"].all()):
            raise ValueError(
                "DTA prediction requires both protein and ligand structures"
            )
        output = model(batch)
        for i, pair_id in enumerate(cpu_batch["pair_ids"]):
            row = {"pair_id": pair_id}
            if task == "dti":
                row.update(
                    positive_probability=float(output["dti_probabilities"][i, 1]),
                    prediction=int(output["dti_prediction"][i]),
                    uncertainty=float(output["dti_uncertainty"][i]),
                )
            else:
                row["predicted_affinity"] = float(output["dta_prediction"][i])
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/joint.yaml"))
    parser.add_argument(
        "--table", required=True, help="Prepared interaction TSV with feature paths"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", choices=["dti", "dta"], default="dti")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    config = load_config(args.config)
    data = dict(config["data"], interactions=str(Path(args.table).resolve()))
    if args.task == "dti":
        for key in ("protein_structure_index", "ligand_structure_index"):
            data.pop(key, None)
        for key in (
            "load_protein_structure",
            "load_ligand_structure",
            "load_structure_coordinates",
        ):
            data[key] = False
    dataset = EmbeddingPairDataset(data, PROJECT_ROOT)
    batches = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=JointCollator(args.task),
    )
    device = torch.device(args.device)
    model = load_model(args.checkpoint, device=device)
    rows = predict(model, batches, args.task, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.output, rows)
    print(f"Saved {len(rows)} {args.task} predictions to {args.output}")


if __name__ == "__main__":
    main()
