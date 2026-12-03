from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import torch

from models.joint import UniDTJointModel
from models.uncertainty import EvidenceStrengthCalibrator
from models.unidt import UniDTModel
from utils.checkpoints import base_checkpoint_components


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge(base_path, uncertainty_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Destination already exists: {output_path}")
    if output_path.resolve() in {
        Path(base_path).resolve(),
        Path(uncertainty_path).resolve(),
    }:
        raise ValueError("Export must not overwrite either source PT")
    base_digest = sha256(base_path)
    uncertainty = torch.load(uncertainty_path, map_location="cpu", weights_only=False)
    if uncertainty.get("checkpoint_format") != "frozen_dti_strength_v1":
        raise ValueError("Unexpected uncertainty checkpoint format")
    if base_digest != uncertainty["base"]["sha256"]:
        raise ValueError("The uncertainty module belongs to a different base model")
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    base_config, base_state, _ = base_checkpoint_components(base)
    if base_config != uncertainty["base"]["model_config"]:
        raise ValueError("Base model configuration mismatch")
    if base_config.get("regression_output") != "point":
        raise ValueError("DTA must retain only its point prediction head")
    state = OrderedDict((f"base.{name}", value) for name, value in base_state.items())
    state.update(
        (f"calibrator.{name}", value)
        for name, value in uncertainty["calibrator_state_dict"].items()
    )
    config = {
        "model": base_config,
        "calibrator": uncertainty["config"]["calibrator"],
        "label_threshold": uncertainty["config"]["label_threshold"],
    }
    model = UniDTModel(
        UniDTJointModel(config["model"]),
        EvidenceStrengthCalibrator(**config["calibrator"]),
    )
    model.load_state_dict(state, strict=True)
    payload = {
        "checkpoint_format": "joint_dti_dta_calibrated_uncertainty_v1",
        "model_class": "models.unidt.UniDTModel",
        "model_state_dict": state,
        "config": config,
        "outputs": {
            "dti": "original probabilities and classes",
            "dta": "original point affinity prediction",
            "dti_uncertainty": "trained Dirichlet evidence-strength calibration",
            "dta_uncertainty": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(output_path)
    return {
        "checkpoint": str(output_path.resolve()),
        "bytes": output_path.stat().st_size,
        "sha256": sha256(output_path),
        "base_state_tensors": len(base_state),
        "uncertainty_state_tensors": len(uncertainty["calibrator_state_dict"]),
        "total_state_tensors": len(state),
        "parameter_mapping_strict": True,
        "requires_external_pt": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--uncertainty", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(merge(args.base, args.uncertainty, args.output), indent=2))
