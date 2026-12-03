from __future__ import annotations

from data.embeddings import EmbeddingPairDataset
from utils.paths import PROJECT_ROOT as ROOT


def datasets(config):
    result = {}
    for split, path in config["splits"].items():
        data = dict(config["data"], interactions=path)
        for key in ("protein_structure_index", "ligand_structure_index"):
            data.pop(key, None)
        for key in (
            "load_protein_structure",
            "load_ligand_structure",
            "load_structure_coordinates",
        ):
            data[key] = False
        result[split] = EmbeddingPairDataset(data, ROOT)
        expected = config.get("expected_samples", {}).get(split)
        if expected is not None and len(result[split]) != expected:
            raise ValueError(
                f"{split}: expected {expected} samples, got {len(result[split])}"
            )
    memberships = {
        key: {(r.protein_id, r.molecule_id) for r in value.records}
        for key, value in result.items()
    }
    for i, left in enumerate(memberships):
        for right in list(memberships)[i + 1 :]:
            if memberships[left] & memberships[right]:
                raise ValueError(f"Pair overlap between {left} and {right}")
    return result


def dataset_for(config, name):
    data = dict(config["data"])
    if name != "train":
        data.update(config["validation_sets"][name]["data"])
    return EmbeddingPairDataset(data, ROOT)
