from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.embeddings import move_batch_to_device
from data.pdbbind import dataset_for
from data.routing import JointCollator
from models.forward import model_forward
from models.joint import UniDTJointModel
from training.metrics import classification_metrics, regression_metrics
from training.objectives import combined_loss, task_losses
from training.optimizers import optimizer_parameter_groups
from training.runtime import checked_training_forward
from training.schedulers import JointPlateauScheduler
from utils.config import load_config
from utils.io import save_json
from utils.numerical import nonfinite_fields, resolve_amp_dtype
from utils.paths import PROJECT_ROOT
from utils.random import seed_everything

ROOT = PROJECT_ROOT


def loader(dataset, config, mode, workers):
    training = config["training"]
    return DataLoader(
        dataset,
        batch_size=training["batch_size"]
        if mode == "train"
        else training["evaluation_batch_size"],
        shuffle=mode == "train",
        num_workers=workers,
        pin_memory=True,
        persistent_workers=mode == "train" and workers > 0,
        collate_fn=JointCollator(mode, training["structure_dropout"]),
    )


def save_checkpoint(path, model, optimizer, scheduler, scaler, config, epoch, metrics):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_class": "models.joint.UniDTJointModel",
            "checkpoint_format": "dti_evidential_dta_point_v2",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": config,
            "epoch": epoch,
            "validation": metrics,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "training_strategy": "joint_structure_dropout_task_routing",
        },
        temporary,
    )
    temporary.replace(path)


@torch.inference_mode()
def evaluate(model, batches, config, mode, device, epoch):
    model.eval()
    rows, total_loss, samples = [], 0.0, 0
    for cpu_batch in batches:
        batch = move_batch_to_device(cpu_batch, device)
        output = model_forward(model, batch)
        mask = batch["dta_mode"] if mode == "dta" else ~batch["dta_mode"]
        if not bool(mask.any()):
            continue
        loss = task_losses(output, batch, config, epoch)[mode]
        bad = nonfinite_fields(output, loss)
        if bad:
            raise FloatingPointError(f"Non-finite {mode} evaluation: {bad}")
        indices = mask.nonzero(as_tuple=False).flatten().tolist()
        total_loss += loss.item() * len(indices)
        samples += len(indices)
        for i in indices:
            affinity = float(batch["labels"][i])
            row = {
                "row_index": int(batch["row_indices"][i]),
                "pair_id": batch["pair_ids"][i],
                "protein_id": batch["protein_ids"][i],
                "molecule_id": batch["molecule_ids"][i],
                "p_affinity": affinity,
                "label": int(affinity >= config["label_threshold"])
                if mode == "dti"
                else affinity,
                "prediction": int(output["dti_prediction"][i])
                if mode == "dti"
                else float(output["dta_prediction"][i]),
            }
            if mode == "dti":
                row["positive_probability"] = float(output["dti_probabilities"][i, 1])
                row["uncertainty"] = float(output["dti_uncertainty"][i])
            rows.append(row)
    if not rows:
        raise ValueError(f"No {mode} evaluation samples")
    y = np.asarray([r["label"] for r in rows])
    pred = np.asarray([r["prediction"] for r in rows])
    metrics = (
        classification_metrics(
            y, np.asarray([r["positive_probability"] for r in rows]), pred
        )
        if mode == "dti"
        else regression_metrics(y, pred)
    )
    metrics.update(loss=total_loss / samples, samples=samples)
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"Non-finite {mode} metrics: {metrics}")
    return metrics, rows


def train(config, args):
    if not torch.cuda.is_available():
        raise RuntimeError("Submit full training to a PBS GPU compute node")
    device = torch.device("cuda:0")
    training = config["training"]
    seed_everything(config["experiment"]["seed"])
    run = (
        Path(config["experiment"]["output_dir"])
        / config["experiment"]["name"]
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run}", flush=True)
    state = {
        "status": "initializing",
        "completed_epochs": 0,
        "config": config,
        "pbs_job_id": __import__("os").environ.get("PBS_JOBID"),
    }
    save_json(run / "results.json", state)
    try:
        train_set = dataset_for(config, "train")
        valid_set = dataset_for(config, "pdbbind_valid")
        train_pairs = {(r.protein_id, r.molecule_id) for r in train_set.records}
        if any((r.protein_id, r.molecule_id) in train_pairs for r in valid_set.records):
            raise ValueError("Train/validation pair overlap")
        batches = loader(train_set, config, "train", args.num_workers)
        validation = {
            mode: loader(valid_set, config, mode, 0) for mode in ("dti", "dta")
        }
        save_json(
            run / "dataset_summary.json",
            {"train": train_set.summary(), "valid": valid_set.summary()},
        )
        model = UniDTJointModel(config["model"]).to(device)
        optimizer = torch.optim.AdamW(
            optimizer_parameter_groups(model, training, training["learning_rate"]),
            lr=training["learning_rate"],
            weight_decay=training["weight_decay"],
        )
        scheduler = JointPlateauScheduler(
            optimizer,
            patience=training["lr_patience"],
            factor=training["lr_factor"],
            min_lr=training["minimum_lr"],
        )
        dtype = resolve_amp_dtype(training, device)
        amp = training["amp"]
        scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
        history = []
        selections = {
            "dti": {"epoch": 0, "score": -float("inf")},
            "dta": {"epoch": 0, "score": float("inf")},
        }
        state.update(
            status="training",
            initialization="random_downstream_weights",
            selection_policy=training["checkpoint_selection"],
        )
        print(
            f"Joint model: {sum(p.numel() for p in model.parameters()):,} parameters; decoder input {model.decoder_fc1.in_features}",
            flush=True,
        )
        print(
            "p(drop)=0.5: dropped -> DTI only; retained -> DTA only; losses weighted 1:1",
            flush=True,
        )
        for epoch in range(1, training["epochs"] + 1):
            model.train()
            epoch_lrs = [group["lr"] for group in optimizer.param_groups]
            counts = {"dti": 0, "dta": 0}
            sums = {"dti": 0.0, "dta": 0.0}
            skipped = 0
            fp32_retries = 0
            started = time.monotonic()
            for step, cpu_batch in enumerate(batches, 1):
                batch = move_batch_to_device(cpu_batch, device)
                optimizer.zero_grad(set_to_none=True)

                def compute():
                    output = model_forward(model, batch)
                    losses = task_losses(output, batch, config, epoch)
                    loss = combined_loss(losses, config)
                    return output, losses, loss

                output, losses, loss, retry = checked_training_forward(
                    model, compute, device=device, amp_dtype=dtype, amp=amp, batch=batch
                )
                if retry:
                    fp32_retries += 1
                    event = {"epoch": epoch, "batch": step, **retry}
                    with (run / "numeric_retries.jsonl").open("a") as handle:
                        handle.write(json.dumps(event, allow_nan=False) + "\n")
                    print(
                        "FP32 retry recovered the same batch: " + json.dumps(event),
                        flush=True,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    training["gradient_clip"],
                )
                if not scaler.is_enabled() and not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite gradients")
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped += int(scaler.get_scale() < scale)
                n_dta = int(batch["dta_mode"].sum())
                n_dti = len(batch["labels"]) - n_dta
                for mode, n in (("dti", n_dti), ("dta", n_dta)):
                    counts[mode] += n
                    if mode in losses:
                        sums[mode] += losses[mode].item() * n
                if step % training["log_interval"] == 0 or step == len(batches):
                    seen = sum(counts.values())
                    rate = seen / (time.monotonic() - started)
                    print(
                        f"Epoch {epoch:03d}/{training['epochs']} batch {step}/{len(batches)} | DTI {counts['dti']} DTA {counts['dta']} | loss {loss.item():.4f} | {rate:.1f} samples/s",
                        flush=True,
                    )
            if sum(counts.values()) != len(train_set):
                raise RuntimeError("Training did not cover all samples")
            metrics = {
                mode: evaluate(model, validation[mode], config, mode, device, epoch)[0]
                for mode in ("dti", "dta")
            }
            row = {
                "epoch": epoch,
                "train_counts": counts,
                "train_losses": {
                    mode: sums[mode] / max(counts[mode], 1) for mode in counts
                },
                "amp_skipped_steps": skipped,
                "fp32_retries": fp32_retries,
                "validation": metrics,
                "seconds": time.monotonic() - started,
            }
            history.append(row)
            scheduling = scheduler.step(
                metrics["dti"]["pr_auc"], metrics["dta"]["rmse"]
            )
            row.update(
                learning_rates_used=epoch_lrs,
                learning_rates_next=scheduling["next_lrs"],
                lr_scheduler=scheduling,
            )
            if scheduling["reduced"]:
                print(
                    f"LR reduced after {training['lr_patience']} epochs without improvement in either task: {scheduling['previous_lrs']} -> {scheduling['next_lrs']}",
                    flush=True,
                )
            for mode, key in (("dti", "pr_auc"), ("dta", "rmse")):
                score = metrics[mode][key]
                improved = (
                    score > selections[mode]["score"]
                    if mode == "dti"
                    else score < selections[mode]["score"]
                )
                if improved:
                    selections[mode] = {"epoch": epoch, "score": score}
                    save_checkpoint(
                        run / f"best_{mode}.pt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        config,
                        epoch,
                        metrics,
                    )
            save_checkpoint(
                run / "last.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                epoch,
                metrics,
            )
            state.update(
                status="training",
                completed_epochs=epoch,
                selections=selections,
                latest_validation=metrics,
                lr_scheduler=scheduling,
            )
            save_json(run / "history.json", history)
            save_json(run / "results.json", state)
            print(
                f"Validation {epoch:03d}: DTI PR-AUC {metrics['dti']['pr_auc']:.4f} ROC-AUC {metrics['dti']['roc_auc']:.4f} | DTA RMSE {metrics['dta']['rmse']:.4f} PCC {metrics['dta']['pearson']:.4f} | best DTI epoch {selections['dti']['epoch']}, best DTA epoch {selections['dta']['epoch']}",
                flush=True,
            )
        state.update(
            status="complete",
            completed_epochs=len(history),
            selected_checkpoints={
                task: {
                    "epoch": selection["epoch"],
                    "checkpoint": str(run / f"best_{task}.pt"),
                }
                for task, selection in selections.items()
            },
        )
        save_json(run / "results.json", state)
        print(json.dumps(state["selected_checkpoints"], indent=2), flush=True)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_json(run / "results.json", state)
        if hasattr(error, "details"):
            save_json(run / "numerical_failure.json", error.details)
        if "batch" in locals():
            torch.save(
                {"batch": batch, "epoch": epoch, "step": step}, run / "failure_batch.pt"
            )
        raise
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    train(load_config(args.config), args)
