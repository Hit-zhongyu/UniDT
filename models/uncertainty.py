from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models.forward import model_forward


class EvidenceStrengthCalibrator(nn.Module):
    def __init__(self, feature_dim=512, hidden_dim=64, dropout=0.1, max_log_scale=4.0):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_log_scale = float(max_log_scale)
        self.norm = nn.LayerNorm(feature_dim)
        self.hidden = nn.Linear(feature_dim + 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, base_alpha, base_uncertainty):
        if (
            features.requires_grad
            or base_alpha.requires_grad
            or base_uncertainty.requires_grad
        ):
            raise ValueError("Predictor features and evidence must be frozen")
        hidden = torch.cat(
            (self.norm(features.float()), torch.log1p(base_alpha.float())), -1
        )
        raw = self.output(self.dropout(F.relu(self.hidden(hidden)))).squeeze(-1)
        delta = self.max_log_scale * torch.tanh(raw / self.max_log_scale)
        alpha = base_alpha.double()
        minimum_scale = alpha.amin(-1).reciprocal()
        scale = torch.maximum(delta.double().exp(), minimum_scale)
        calibrated = alpha * scale.unsqueeze(-1)
        uncertainty = (base_uncertainty.double() / scale).to(base_uncertainty.dtype)
        return {
            "dti_alpha": calibrated,
            "dti_uncertainty": uncertainty,
            "evidence_scale": scale,
            "evidence_log_scale": delta,
        }


def frozen_forward(base, batch):
    if any(parameter.requires_grad for parameter in base.parameters()) or base.training:
        raise ValueError("The entire predictor must be frozen and in eval mode")
    captured = []

    def hook(module, inputs, output):
        captured.append(
            F.leaky_relu(
                output, negative_slope=base.decoder_activation.negative_slope
            ).detach()
        )

    handle = base.decoder_fc3.register_forward_hook(hook)
    try:
        with torch.no_grad():
            output = model_forward(base, batch)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one decoder feature tensor")
    return output, captured[0]
