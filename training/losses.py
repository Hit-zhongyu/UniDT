from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    if alpha.dtype in (torch.float16, torch.bfloat16):
        alpha = alpha.float()
    classes = alpha.shape[-1]
    strength = alpha.sum(dim=-1)
    log_normalizer_ratio = (
        torch.lgamma(strength)
        - torch.lgamma(alpha).sum(dim=-1)
        - torch.lgamma(
            torch.tensor(float(classes), device=alpha.device, dtype=alpha.dtype)
        )
    )
    digamma_difference = torch.digamma(alpha) - torch.digamma(strength).unsqueeze(-1)
    return log_normalizer_ratio + ((alpha - 1.0) * digamma_difference).sum(dim=-1)


def evidential_classification_loss(
    alpha: torch.Tensor,
    target: torch.Tensor,
    epoch: int = 1,
    annealing_epochs: int = 10,
    kl_weight: float = 0.1,
) -> torch.Tensor:
    if target.ndim != 1:
        target = target.reshape(-1)
    if alpha.dtype in (torch.float16, torch.bfloat16):
        alpha = alpha.float()
    one_hot = F.one_hot(target.long(), num_classes=alpha.shape[-1]).to(alpha.dtype)
    strength = alpha.sum(dim=-1, keepdim=True)
    probabilities = alpha / strength
    squared_error = ((one_hot - probabilities) ** 2).sum(dim=-1)
    variance = (probabilities * (1.0 - probabilities) / (strength + 1.0)).sum(dim=-1)
    alpha_without_correct_evidence = one_hot + (1.0 - one_hot) * alpha
    annealing = min(1.0, max(0.0, float(epoch) / max(1, annealing_epochs)))
    regularizer = (
        annealing
        * float(kl_weight)
        * dirichlet_kl_to_uniform(alpha_without_correct_evidence)
    )
    return (squared_error + variance + regularizer).mean()


def point_regression_loss(
    output: Mapping[str, torch.Tensor],
    target: torch.Tensor,
) -> torch.Tensor:
    prediction = output["prediction"]
    target = target.to(dtype=prediction.dtype).reshape_as(prediction)
    return F.mse_loss(prediction, target)


def strength_loss(
    output, labels, base_epoch, epoch, annealing_epochs=10, kl_weight=0.1
):
    return evidential_classification_loss(
        output["dti_alpha"],
        labels,
        epoch=(annealing_epochs if base_epoch is None else base_epoch) + epoch,
        annealing_epochs=annealing_epochs,
        kl_weight=kl_weight,
    )
