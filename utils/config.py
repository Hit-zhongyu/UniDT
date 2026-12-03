from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML object: {config_path}")
    for section in ("experiment", "data", "model", "training"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Config is missing object-valued section: {section}")
    config["_config_path"] = str(config_path)
    return config


def load_uncertainty_config(path):
    config = yaml.safe_load(Path(path).read_text())
    for key in ("splits", "data", "calibrator", "loss", "training"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"Missing uncertainty config section: {key}")
    return config
