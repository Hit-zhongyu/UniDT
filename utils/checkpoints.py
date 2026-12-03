from __future__ import annotations

from pathlib import Path

import torch

from models.joint import UniDTJointModel
from models.uncertainty import EvidenceStrengthCalibrator
from models.unidt import UniDTModel
from utils.io import sha256


def base_checkpoint_components(checkpoint):
    if checkpoint.get("checkpoint_format") == "joint_dti_dta_calibrated_uncertainty_v1":
        state = {
            name.removeprefix("base."): value
            for name, value in checkpoint["model_state_dict"].items()
            if name.startswith("base.")
        }
        if not state:
            raise ValueError("Combined checkpoint contains no base-model weights")
        epoch = checkpoint.get("source_epochs", {}).get("dti_dta")
    else:
        state = checkpoint["model_state_dict"]
        epoch = int(checkpoint["epoch"])
    return checkpoint["config"]["model"], state, epoch


def load_model(checkpoint_path, device="cpu"):
    from models.joint import UniDTJointModel

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_format") != "joint_dti_dta_calibrated_uncertainty_v1":
        raise ValueError("Expected a combined DTI/DTA/DTI-uncertainty checkpoint")
    config = checkpoint["config"]
    base = UniDTJointModel(config["model"])
    calibrator = EvidenceStrengthCalibrator(**config["calibrator"])
    model = UniDTModel(base, calibrator)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def load_base(config, device):
    path = Path(config["base_checkpoint"])
    actual = sha256(path)
    expected = config.get("base_checkpoint_sha256")
    if expected and actual != expected:
        raise ValueError(f"Base checkpoint SHA mismatch: {actual}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config, state, epoch = base_checkpoint_components(checkpoint)
    model = UniDTJointModel(model_config)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().to(device)
    metadata = {
        "path": str(path.resolve()),
        "sha256": actual,
        "epoch": epoch,
        "model_config": model_config,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, metadata


load_combined_model = load_model
