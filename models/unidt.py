from __future__ import annotations

from torch import nn

from models.uncertainty import frozen_forward


class UniDTModel(nn.Module):
    def __init__(self, base, calibrator):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.calibrator = calibrator

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, batch):
        output, features = frozen_forward(self.base, batch)
        result = dict(output)
        result["original_dti_uncertainty"] = output["dti_uncertainty"]
        result.update(
            self.calibrator(features, output["dti_alpha"], output["dti_uncertainty"])
        )
        result["dti_probabilities"] = output["dti_probabilities"]
        result["dti_prediction"] = output["dti_prediction"]
        return result
