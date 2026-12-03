from __future__ import annotations

from typing import Any, Dict, Mapping

import torch

from models.backbone import UniDTEmbeddingModel


def model_forward(
    model: UniDTEmbeddingModel,
    batch: Mapping[str, Any],
    return_attention: bool = False,
) -> Dict[str, torch.Tensor]:
    return model(
        protein_embeddings=batch["protein_embeddings"],
        protein_mask=batch["protein_mask"],
        molecule_embeddings=batch["molecule_embeddings"],
        molecule_mask=batch["molecule_mask"],
        return_attention=return_attention,
        molecule_atom_features=batch.get("molecule_atom_features"),
        molecule_edge_index=batch.get("molecule_edge_index"),
        molecule_edge_attr=batch.get("molecule_edge_attr"),
        graphormer_atom_type=batch.get("graphormer_atom_type"),
        graphormer_degree=batch.get("graphormer_degree"),
        graphormer_spatial=batch.get("graphormer_spatial"),
        graphormer_path_bonds=batch.get("graphormer_path_bonds"),
        protein_structure_residue_type=batch.get("protein_structure_residue_type"),
        protein_structure_node_s=batch.get("protein_structure_node_s"),
        protein_structure_seq_emb=batch.get("protein_structure_seq_emb"),
        protein_structure_edge_index=batch.get("protein_structure_edge_index"),
        protein_structure_edge_s=batch.get("protein_structure_edge_s"),
        protein_structure_batch=batch.get("protein_structure_batch"),
        protein_structure_sample_index=batch.get("protein_structure_sample_index"),
        protein_structure_available=batch.get("protein_structure_available"),
        ligand_structure_node_s=batch.get("ligand_structure_node_s"),
        ligand_structure_node_v=batch.get("ligand_structure_node_v"),
        ligand_structure_edge_index=batch.get("ligand_structure_edge_index"),
        ligand_structure_edge_s=batch.get("ligand_structure_edge_s"),
        ligand_structure_edge_v=batch.get("ligand_structure_edge_v"),
        ligand_structure_batch=batch.get("ligand_structure_batch"),
        ligand_structure_sample_index=batch.get("ligand_structure_sample_index"),
        ligand_structure_available=batch.get("ligand_structure_available"),
        protein_structure_coordinates=batch.get("protein_structure_coordinates"),
        ligand_structure_coordinates=batch.get("ligand_structure_coordinates"),
    )
