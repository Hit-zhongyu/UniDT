from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.embeddings import move_batch_to_device
from data.pdbbind import datasets
from data.routing import JointCollator
from models.uncertainty import EvidenceStrengthCalibrator, frozen_forward
from training.losses import strength_loss
from training.metrics import classification_metrics, uncertain_metrics
from utils.checkpoints import load_base
from utils.config import load_uncertainty_config as load_config
from utils.io import save_json, sha256, state_digest
from utils.paths import PROJECT_ROOT
from utils.random import seed_everything

ROOT = PROJECT_ROOT


def save_checkpoint(path, calibrator, optimizer, config, base, epoch, validation):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "checkpoint_format": "frozen_dti_strength_v1",
            "calibrator_state_dict": calibrator.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "base": base,
            "epoch": epoch,
            "validation": validation,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
        },
        temporary,
    )
    temporary.replace(path)


def extract(base, dataset, config, device, split, workers=0):
    batches = DataLoader(
        dataset,
        batch_size=config["training"]["extraction_batch_size"],
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        collate_fn=JointCollator("dti"),
    )
    tensors = {
        key: []
        for key in (
            "features",
            "alpha",
            "uncertainty",
            "probabilities",
            "prediction",
            "labels",
        )
    }
    pair_ids = []
    started = time.monotonic()
    for step, cpu_batch in enumerate(batches, 1):
        batch = move_batch_to_device(cpu_batch, device)
        if batch["dta_mode"].any():
            raise RuntimeError(
                "Uncertainty training must use only the no-structure DTI path"
            )
        output, features = frozen_forward(base, batch)
        current = {
            "features": features,
            "alpha": output["dti_alpha"],
            "uncertainty": output["dti_uncertainty"],
            "probabilities": output["dti_probabilities"],
            "prediction": output["dti_prediction"],
            "labels": (batch["labels"] >= config["label_threshold"]).long(),
        }
        for key, value in current.items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite {split} {key}")
            tensors[key].append(value.detach().cpu())
        pair_ids.extend(cpu_batch["pair_ids"])
        if step % 25 == 0 or step == len(batches):
            print(
                f"Extract {split}: batch {step}/{len(batches)}, {len(pair_ids)} samples, "
                f"{time.monotonic() - started:.1f}s",
                flush=True,
            )
    cache = {key: torch.cat(value).to(device) for key, value in tensors.items()}
    cache["pair_ids"] = pair_ids
    if len(pair_ids) != len(dataset):
        raise RuntimeError("Incomplete frozen-feature extraction")
    return cache


@torch.no_grad()
def evaluate(calibrator, cache, config, base_epoch, epoch):
    calibrator.eval()
    losses, strength, uncertainty = [], [], []
    for start in range(0, len(cache["labels"]), 1024):
        index = slice(start, start + 1024)
        output = calibrator(
            cache["features"][index], cache["alpha"][index], cache["uncertainty"][index]
        )
        loss = strength_loss(
            output, cache["labels"][index], base_epoch, epoch, **config["loss"]
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        if not torch.allclose(
            output["dti_alpha"] / output["dti_alpha"].sum(-1, keepdim=True),
            cache["probabilities"][index].double(),
            rtol=2e-7,
            atol=2e-8,
        ):
            raise RuntimeError("Evidence scaling changed classification probabilities")
        if (output["dti_alpha"] < 1 - 1e-12).any():
            raise RuntimeError("Evidence must remain nonnegative")
        losses.append(float(loss) * len(cache["labels"][index]))
        uncertainty.append(output["dti_uncertainty"].cpu())
        strength.append(output["evidence_scale"].cpu())
    values = torch.cat(uncertainty).numpy()
    labels = cache["labels"].cpu().numpy()
    prediction = cache["prediction"].cpu().numpy()
    probabilities = cache["probabilities"].cpu().numpy()
    metrics = uncertain_metrics(labels, prediction, values)
    metrics["evidential_loss"] = sum(losses) / len(labels)
    metrics["classification"] = classification_metrics(
        labels, probabilities[:, 1], prediction
    )
    metrics["samples"] = len(labels)
    return metrics, values, torch.cat(strength).numpy()


def train(config, args):
    if not torch.cuda.is_available():
        raise RuntimeError("Full training requires a PBS GPU allocation")
    device = torch.device("cuda:0")
    seed_everything(config["seed"])
    run = Path(config["output_dir"])
    run.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "initializing",
        "completed_epochs": 0,
        "config": config,
        "pbs_job_id": os.environ.get("PBS_JOBID"),
    }
    save_json(run / "results.json", state)
    try:
        sets = datasets(config)
        save_json(
            run / "dataset_summary.json",
            {key: value.summary() for key, value in sets.items()},
        )
        state["split_sha256"] = {
            key: sha256(path) for key, path in config["splits"].items()
        }
        state["precision"] = {
            "amp": False,
            "backbone_dtype": "float32",
            "calibrator_dtype": "float32",
            "dirichlet_loss_dtype": "float64",
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        }
        base, metadata = load_base(config, device)
        initial_digest = state_digest(base)
        save_json(run / "base_checkpoint.json", metadata)
        caches = {}
        state.update(status="extracting_frozen_features", base=metadata)
        save_json(run / "results.json", state)
        for split in ("train", "valid"):
            caches[split] = extract(
                base, sets[split], config, device, split, args.num_workers
            )
        calibrator = EvidenceStrengthCalibrator(**config["calibrator"]).to(device)
        optimizer = torch.optim.AdamW(
            calibrator.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
        )
        best_metrics, baseline_u, baseline_scale = evaluate(
            calibrator, caches["valid"], config, metadata["epoch"], 0
        )
        if not np.array_equal(baseline_u, caches["valid"]["uncertainty"].cpu().numpy()):
            raise RuntimeError("Zero-initialized calibrator is not the identity")
        baseline_valid = best_metrics
        best_epoch, stale = 0, 0
        save_checkpoint(
            run / "best_uncertainty.pt",
            calibrator,
            optimizer,
            config,
            metadata,
            0,
            best_metrics,
        )
        state.update(
            status="training",
            baseline_valid=baseline_valid,
            trainable_parameters=sum(p.numel() for p in calibrator.parameters()),
            frozen_parameters=metadata["parameters"],
        )
        save_json(run / "results.json", state)
        history = []
        print(
            f"Trainable uncertainty parameters: {state['trainable_parameters']:,}; "
            f"frozen predictor: {metadata['parameters']:,}; baseline valid error AUROC "
            f"{best_metrics['error_auroc']:.6f}",
            flush=True,
        )
        train_cache = caches["train"]
        for epoch in range(1, config["training"]["epochs"] + 1):
            calibrator.train()
            started = time.monotonic()
            order = torch.randperm(len(train_cache["labels"]), device=device)
            total = 0.0
            used_lr = optimizer.param_groups[0]["lr"]
            for index in order.split(config["training"]["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                output = calibrator(
                    train_cache["features"][index],
                    train_cache["alpha"][index],
                    train_cache["uncertainty"][index],
                )
                loss = strength_loss(
                    output,
                    train_cache["labels"][index],
                    metadata["epoch"],
                    epoch,
                    **config["loss"],
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    calibrator.parameters(), config["training"]["gradient_clip"]
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite uncertainty gradients")
                optimizer.step()
                total += float(loss.detach()) * len(index)
            metrics, _, _ = evaluate(
                calibrator, caches["valid"], config, metadata["epoch"], epoch
            )
            improved = metrics["error_auroc"] > best_metrics["error_auroc"]
            if improved:
                best_metrics, best_epoch, stale = metrics, epoch, 0
                save_checkpoint(
                    run / "best_uncertainty.pt",
                    calibrator,
                    optimizer,
                    config,
                    metadata,
                    epoch,
                    metrics,
                )
            else:
                stale += 1
            if stale >= config["training"]["lr_patience"]:
                for group in optimizer.param_groups:
                    group["lr"] = max(
                        group["lr"] * config["training"]["lr_factor"],
                        config["training"]["minimum_lr"],
                    )
                stale = 0
            row = {
                "epoch": epoch,
                "train_loss": total / len(order),
                "validation": metrics,
                "learning_rate_used": used_lr,
                "learning_rate_next": optimizer.param_groups[0]["lr"],
                "epochs_without_improvement": stale,
                "best_epoch": best_epoch,
                "seconds": time.monotonic() - started,
            }
            history.append(row)
            save_checkpoint(
                run / "last_uncertainty.pt",
                calibrator,
                optimizer,
                config,
                metadata,
                epoch,
                metrics,
            )
            state.update(
                completed_epochs=epoch,
                latest_validation=metrics,
                best_epoch=best_epoch,
                best_validation=best_metrics,
                learning_rate=optimizer.param_groups[0]["lr"],
            )
            save_json(run / "history.json", history)
            save_json(run / "results.json", state)
            print(
                f"Epoch {epoch:03d}/{config['training']['epochs']} loss {row['train_loss']:.6f} "
                f"valid error AUROC {metrics['error_auroc']:.6f} AURC {metrics['aurc']:.6f} "
                f"best {best_epoch} LR {optimizer.param_groups[0]['lr']:.2g}",
                flush=True,
            )
        if any(p.grad is not None or p.requires_grad for p in base.parameters()):
            raise RuntimeError("Frozen predictor received gradients")
        final_digest = state_digest(base)
        if (
            final_digest != initial_digest
            or sha256(config["base_checkpoint"]) != metadata["sha256"]
        ):
            raise RuntimeError("Frozen predictor or original PT changed")
        state.update(
            status="finalizing",
            freeze_verification={
                "state_sha256_before": initial_digest,
                "state_sha256_after": final_digest,
                "base_pt_unchanged": True,
                "base_gradients": "none",
            },
        )
        save_json(run / "results.json", state)
        state.update(
            status="complete",
            selected_epoch=best_epoch,
            selected_checkpoint=str(run / "best_uncertainty.pt"),
        )
        save_json(run / "results.json", state)
        print(json.dumps(state["best_validation"], indent=2), flush=True)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_json(run / "results.json", state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--checkpoint", help="Override the source PT path (SHA remains checked)"
    )
    parser.add_argument("--output-dir")
    for split in ("train", "valid"):
        parser.add_argument(f"--{split}-table")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.checkpoint:
        config["base_checkpoint"] = args.checkpoint
    if args.output_dir:
        config["output_dir"] = args.output_dir
    for split in ("train", "valid"):
        if getattr(args, f"{split}_table"):
            config["splits"][split] = getattr(args, f"{split}_table")
    train(config, args)
