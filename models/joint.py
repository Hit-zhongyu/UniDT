from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models.backbone import UniDTEmbeddingModel


class UniDTJointModel(UniDTEmbeddingModel):
    def __init__(self, config):
        super().__init__(config, task="regression")
        if not self.use_sequence_branches:
            raise ValueError("Joint training requires sequence branches")
        self.dti_head = nn.Linear(self.head.in_features, 2)

    def _decode(self, decoder_first):
        hidden = self.decoder_dropout(self.decoder_activation(decoder_first))
        hidden = self.decoder_dropout(self.decoder_activation(self.decoder_fc2(hidden)))
        hidden = self.decoder_activation(self.decoder_fc3(hidden))
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            dta = self.head(hidden.float())
            dti_alpha = F.softplus(self.dti_head(hidden.float())) + 1.0
            prediction = dta[:, 0]
            strength = dti_alpha.sum(dim=-1, keepdim=True)
        return {
            "dta_prediction": prediction,
            "prediction": prediction,
            "dti_alpha": dti_alpha,
            "dti_probabilities": dti_alpha / strength,
            "dti_uncertainty": 2.0 / strength.squeeze(-1),
            "dti_prediction": dti_alpha.argmax(dim=-1),
        }
