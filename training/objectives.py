from __future__ import annotations

import torch

from training.losses import evidential_classification_loss, point_regression_loss


def task_losses(output, batch, config, epoch):
    structure = batch["dta_mode"]
    for key in ("protein_structure_available", "ligand_structure_available"):
        if key not in batch or not torch.equal(batch[key], structure):
            raise ValueError("Task routing and structure availability disagree")
    loss_config = config["loss"]
    losses = {}
    if bool(structure.any()):
        if loss_config.get("dta_loss", "mse") != "mse":
            raise ValueError("DTA uses point regression with MSE")
        losses["dta"] = point_regression_loss(
            {"prediction": output["dta_prediction"][structure]},
            batch["labels"][structure],
        )
    if bool((~structure).any()):
        losses["dti"] = evidential_classification_loss(
            output["dti_alpha"][~structure],
            (batch["labels"][~structure] >= config["label_threshold"]).long(),
            epoch=epoch,
            annealing_epochs=loss_config["annealing_epochs"],
            kl_weight=loss_config["kl_weight"],
        )
    return losses


def combined_loss(losses, config):
    return sum(
        config["training"][f"{task}_loss_weight"] * value
        for task, value in losses.items()
    )
