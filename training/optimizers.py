from __future__ import annotations

from typing import Any, Mapping

import torch

STRUCTURE_BRANCH_PREFIXES = (
    "protein_structure_encoder.",
    "ligand_structure_encoder.",
    "pocket_to_query.",
    "ligand_to_query.",
    "structure_type_embedding.",
    "protein_structure_query.",
    "molecule_structure_query.",
    "protein_structure_to_hidden.",
    "ligand_structure_to_hidden.",
    "complex_interaction.",
    "complex_to_hidden.",
)


def _is_structure_fusion_parameter(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    if name.startswith(("protein_structure_query.", "molecule_structure_query.")):
        return leaf in ("gate", "ffn_gate")
    return name.startswith(
        (
            "protein_structure_to_hidden.",
            "ligand_structure_to_hidden.",
            "complex_to_hidden.",
        )
    )


def _is_global_semantic_parameter(name: str) -> bool:
    return name.startswith("global_semantic_anchor.")


def optimizer_parameter_groups(
    model: torch.nn.Module,
    training_config: Mapping[str, Any],
    learning_rate: float,
) -> Any:
    semantic_rate = training_config.get("global_semantic_learning_rate")
    fusion_rate = training_config.get("structure_fusion_learning_rate")
    branch_rate = training_config.get("structure_branch_learning_rate")
    if semantic_rate is None and fusion_rate is None and branch_rate is None:
        return model.parameters()

    base, semantic, fusion, branch = [], [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if semantic_rate is not None and _is_global_semantic_parameter(name):
            semantic.append(parameter)
        elif fusion_rate is not None and _is_structure_fusion_parameter(name):
            fusion.append(parameter)
        elif branch_rate is not None and name.startswith(STRUCTURE_BRANCH_PREFIXES):
            branch.append(parameter)
        else:
            base.append(parameter)

    groups = [{"params": base, "lr": learning_rate, "name": "base"}]
    if semantic_rate is not None:
        if not semantic:
            raise ValueError(
                "training.global_semantic_learning_rate needs an enabled global semantic anchor"
            )
        groups.append(
            {"params": semantic, "lr": float(semantic_rate), "name": "global_semantic"}
        )
    if fusion_rate is not None:
        if not fusion:
            raise ValueError(
                "training.structure_fusion_learning_rate needs structure query gates "
                "or structure fusion layers in the model"
            )
        groups.append(
            {"params": fusion, "lr": float(fusion_rate), "name": "structure_fusion"}
        )
    if branch_rate is not None:
        if not branch:
            raise ValueError(
                "training.structure_branch_learning_rate needs a structure branch in the model"
            )
        groups.append(
            {"params": branch, "lr": float(branch_rate), "name": "structure_branch"}
        )

    parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]
    trainable_ids = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    if (
        len(parameter_ids) != len(set(parameter_ids))
        or set(parameter_ids) != trainable_ids
    ):
        raise RuntimeError(
            "Optimizer groups contain duplicate or missing trainable parameters"
        )
    return groups
