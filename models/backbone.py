from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(tokens.dtype)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def masked_max_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return tokens.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)


def make_branch_norm(width: int, kind: str) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm1d(width)
    if kind == "layer":
        return nn.LayerNorm(width)
    raise ValueError("model.branch_norm must be 'batch' or 'layer'")


class CategoricalFeatureEncoder(nn.Module):
    def __init__(self, feature_dims: Sequence[int], output_dim: int) -> None:
        super().__init__()
        dimensions = tuple(int(value) for value in feature_dims)
        if not dimensions or any(value <= 0 for value in dimensions):
            raise ValueError("Categorical feature dimensions must be positive")
        self.feature_dims = dimensions
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, output_dim) for cardinality in dimensions
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != len(self.embeddings):
            raise ValueError(
                f"Expected categorical features [items, {len(self.embeddings)}], "
                f"got {tuple(features.shape)}"
            )
        encoded = self.embeddings[0](features[:, 0])
        for column, embedding in enumerate(self.embeddings[1:], start=1):
            encoded = encoded + embedding(features[:, column])
        return encoded


class EdgeAwareMeanGraphConv(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edge_index: torch.Tensor,
        edge_embeddings: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm(nodes)
        self_update = self.self_projection(normalized)
        aggregate = torch.zeros_like(self_update)
        degree = torch.zeros(
            (nodes.shape[0], 1), dtype=self_update.dtype, device=nodes.device
        )
        if edge_index.shape[1] > 0:
            source, target = edge_index
            messages = F.gelu(
                self.neighbor_projection(normalized[source])
                + self.edge_projection(edge_embeddings)
            )
            aggregate.index_add_(0, target, messages)
            degree.index_add_(
                0,
                target,
                torch.ones(
                    (target.shape[0], 1), dtype=self_update.dtype, device=nodes.device
                ),
            )
        update = self_update + aggregate / degree.clamp_min(1.0)
        nodes = nodes.to(update.dtype) + self.output(update)
        return nodes * node_mask.unsqueeze(-1).to(nodes.dtype)


class Molecule2DGraphEncoder(nn.Module):
    DEFAULT_ATOM_FEATURE_DIMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)
    DEFAULT_BOND_FEATURE_DIMS = (5, 6, 2)

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        atom_feature_dims: Sequence[int] = DEFAULT_ATOM_FEATURE_DIMS,
        bond_feature_dims: Sequence[int] = DEFAULT_BOND_FEATURE_DIMS,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("model.molecule_graph_dim must be positive")
        if num_layers <= 0:
            raise ValueError("model.molecule_graph_layers must be positive")
        self.atom_encoder = CategoricalFeatureEncoder(atom_feature_dims, hidden_dim)
        self.bond_encoder = CategoricalFeatureEncoder(bond_feature_dims, hidden_dim)
        self.layers = nn.ModuleList(
            EdgeAwareMeanGraphConv(hidden_dim, dropout) for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        atom_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, max_atoms, feature_width = atom_features.shape
        flat_mask = atom_mask.reshape(-1)
        nodes = self.atom_encoder(atom_features.reshape(-1, feature_width))
        nodes = nodes * flat_mask.unsqueeze(-1).to(nodes.dtype)
        edges = self.bond_encoder(edge_attr)
        for layer in self.layers:
            nodes = layer(nodes, edge_index, edges, flat_mask)
        nodes = self.output_norm(nodes)
        nodes = nodes * flat_mask.unsqueeze(-1).to(nodes.dtype)
        return nodes.reshape(batch_size, max_atoms, -1)


class UniDTProteinLightAttention(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        dropout: float,
        norm: str = "batch",
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("model.protein_kernel_size must be odd")
        padding = kernel_size // 2
        self.feature_convolution = nn.Conv1d(
            input_dim, input_dim, kernel_size, padding=padding
        )
        self.attention_convolution = nn.Conv1d(
            input_dim, input_dim, kernel_size, padding=padding
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Sequential(
            nn.Linear(2 * input_dim, output_dim),
            nn.Dropout(dropout),
            nn.ReLU(),
            make_branch_norm(output_dim, norm),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        channel_first = tokens.transpose(1, 2)
        features = self.dropout(self.feature_convolution(channel_first))
        scores = self.attention_convolution(channel_first)
        channel_mask = mask.unsqueeze(1)
        scores = scores.masked_fill(~channel_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weighted = torch.sum(features * weights, dim=-1)
        maximum = features.masked_fill(~channel_mask, -torch.inf).amax(dim=-1)
        vector = self.output(torch.cat((weighted, maximum), dim=-1))
        return vector, weights.mean(dim=1)


class UniDTMoleculeCNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        kernel_size: int,
        dropout: float,
        norm: str = "batch",
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("model.molecule_cnn_kernel_size must be odd")
        if input_dim < 4:
            raise ValueError(
                "MoleculeSDE graph vector must contain at least four values"
            )
        padding = kernel_size // 2
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size, padding=padding),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(8, 16, kernel_size, padding=padding),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        flattened_dim = 16 * (input_dim // 4)
        self.fc1 = nn.Sequential(
            nn.Linear(flattened_dim, hidden_dim),
            nn.Dropout(dropout),
            nn.ReLU(),
            make_branch_norm(hidden_dim, norm),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.Dropout(dropout),
            nn.ReLU(),
            make_branch_norm(output_dim, norm),
        )

    def forward(self, graph_vector: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(graph_vector.unsqueeze(1))
        hidden = self.conv2(hidden).flatten(start_dim=1)
        return self.fc2(self.fc1(hidden))


class UniDTGraphReadout(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, norm: str = "batch"
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = make_branch_norm(hidden_dim, norm)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.bn2 = make_branch_norm(output_dim, norm)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = masked_max_pool(tokens, mask)
        return self.bn2(self.fc2(self.bn1(self.fc1(pooled))))


class UniDTPooledShortcut(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, dropout: float, norm: str = "batch"
    ) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.Dropout(dropout),
            nn.ReLU(),
            make_branch_norm(output_dim, norm),
        )

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.projection(pooled)


class GatedLowRankPairInteraction(nn.Module):
    def __init__(
        self,
        protein_dim: int,
        molecule_dim: int,
        interaction_dim: int,
        output_dim: int,
        dropout: float,
        initial_gate_logit: float,
    ) -> None:
        super().__init__()
        if interaction_dim <= 0:
            raise ValueError("model.pair_interaction_dim must be positive")
        if output_dim <= 0:
            raise ValueError("model.pair_interaction_output_dim must be positive")
        self.interaction_dim = interaction_dim
        self.protein_projection = nn.Sequential(
            nn.LayerNorm(protein_dim),
            nn.Linear(protein_dim, interaction_dim, bias=False),
        )
        self.molecule_projection = nn.Sequential(
            nn.LayerNorm(molecule_dim),
            nn.Linear(molecule_dim, interaction_dim, bias=False),
        )
        matching_dim = 4 * interaction_dim
        self.output = nn.Sequential(
            nn.LayerNorm(matching_dim),
            nn.Linear(matching_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )
        self.gate_logit = nn.Parameter(torch.tensor(float(initial_gate_logit)))

    def forward(
        self,
        protein_tokens: torch.Tensor,
        protein_mask: torch.Tensor,
        molecule_tokens: torch.Tensor,
        molecule_mask: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        protein_latent = self.protein_projection(protein_tokens)
        molecule_latent = self.molecule_projection(molecule_tokens)
        scores = torch.bmm(protein_latent, molecule_latent.transpose(1, 2)) / math.sqrt(
            self.interaction_dim
        )

        pair_mask = protein_mask.unsqueeze(2) & molecule_mask.unsqueeze(1)
        masked_scores = scores.masked_fill(~pair_mask, torch.finfo(scores.dtype).min)

        protein_logits = torch.logsumexp(masked_scores, dim=2).masked_fill(
            ~protein_mask, torch.finfo(scores.dtype).min
        )
        molecule_logits = torch.logsumexp(masked_scores, dim=1).masked_fill(
            ~molecule_mask, torch.finfo(scores.dtype).min
        )
        protein_attention = torch.softmax(protein_logits, dim=1)
        molecule_attention = torch.softmax(molecule_logits, dim=1)

        protein_summary = torch.sum(
            protein_latent * protein_attention.unsqueeze(-1), dim=1
        )
        molecule_summary = torch.sum(
            molecule_latent * molecule_attention.unsqueeze(-1), dim=1
        )
        matching_features = torch.cat(
            (
                protein_summary,
                molecule_summary,
                protein_summary * molecule_summary,
                torch.abs(protein_summary - molecule_summary),
            ),
            dim=1,
        )
        interaction_vector = self.output(matching_features)
        gate = torch.sigmoid(self.gate_logit)
        gated_vector = gate * interaction_vector
        visible_scores = scores.masked_fill(~pair_mask, 0.0)
        return (
            gated_vector,
            visible_scores,
            protein_attention,
            molecule_attention,
            gate,
        )


def _masked_batch_norm(
    values: torch.Tensor, mask: torch.Tensor, normalization: nn.BatchNorm1d
) -> torch.Tensor:
    flat_values = values.reshape(-1, values.shape[-1])
    flat_mask = mask.reshape(-1)
    output = torch.zeros_like(flat_values)
    if flat_mask.any():
        output[flat_mask] = normalization(flat_values[flat_mask])
    return output.view_as(values)


class GraphormerDenseGraphTransformerLayer(nn.Module):
    def __init__(
        self, hidden_dim: int, num_heads: int, *, update_edges: bool = True
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("Graphormer hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.update_edges = bool(update_edges)
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.node_output = nn.Linear(hidden_dim, hidden_dim)
        self.edge_output = nn.Linear(hidden_dim, hidden_dim)
        self.node_norm1 = nn.BatchNorm1d(hidden_dim)
        self.edge_norm1 = nn.BatchNorm1d(hidden_dim)
        self.node_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.edge_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.node_norm2 = nn.BatchNorm1d(hidden_dim)
        self.edge_norm2 = nn.BatchNorm1d(hidden_dim)
        if not self.update_edges:
            for module in (
                self.edge_output,
                self.edge_norm1,
                self.edge_ffn,
                self.edge_norm2,
            ):
                module.requires_grad_(False)

    def _heads(self, values: torch.Tensor, projection: nn.Linear) -> torch.Tensor:
        batch_size, item_count, _ = values.shape
        return (
            projection(values)
            .view(batch_size, item_count, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        spatial: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, node_count, _ = nodes.shape
        query = self._heads(nodes, self.query)
        key = self._heads(nodes, self.key)
        value = self._heads(nodes, self.value)
        score_vectors = (
            query.float().unsqueeze(3)
            * key.float().unsqueeze(2)
            / math.sqrt(self.head_dim)
        )
        edge_heads = edges.view(
            batch_size,
            node_count,
            node_count,
            self.num_heads,
            self.head_dim,
        ).permute(0, 3, 1, 2, 4)
        spatial_heads = spatial.view(
            batch_size,
            node_count,
            node_count,
            self.num_heads,
            self.head_dim,
        ).permute(0, 3, 1, 2, 4)
        score_vectors = score_vectors + edge_heads + spatial_heads
        scores = score_vectors.sum(dim=-1).clamp(-5, 5)
        scores = scores.masked_fill(~edge_mask[:, None], -1e4)
        attention = scores.softmax(dim=-1) * edge_mask[:, None]
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        node_update = torch.einsum("bhij,bhjd->bhid", attention, value)
        node_update = node_update.permute(0, 2, 1, 3).reshape(
            batch_size, node_count, self.hidden_dim
        )
        nodes = _masked_batch_norm(
            nodes + self.node_output(node_update), node_mask, self.node_norm1
        )
        if self.update_edges:
            edge_update = score_vectors.permute(0, 2, 3, 1, 4).reshape_as(edges)
            edges = _masked_batch_norm(
                edges + self.edge_output(edge_update), edge_mask, self.edge_norm1
            )
        nodes = _masked_batch_norm(
            nodes + self.node_ffn(nodes), node_mask, self.node_norm2
        )
        if self.update_edges:
            edges = _masked_batch_norm(
                edges + self.edge_ffn(edges), edge_mask, self.edge_norm2
            )
        return nodes, edges


class GraphormerMoleculeEncoder(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.atom_embedding = nn.Embedding(118, hidden_dim)
        self.in_degree_embedding = nn.Embedding(10, hidden_dim)
        self.out_degree_embedding = nn.Embedding(10, hidden_dim)
        self.bond_embedding = nn.Embedding(5, hidden_dim, padding_idx=0)
        self.spatial_embedding = nn.Embedding(4, hidden_dim, padding_idx=0)
        self.layers = nn.ModuleList(
            GraphormerDenseGraphTransformerLayer(
                hidden_dim, num_heads, update_edges=index < num_layers - 1
            )
            for index in range(num_layers)
        )

    def forward(
        self,
        atom_type: torch.Tensor,
        degree: torch.Tensor,
        spatial_positions: torch.Tensor,
        path_bonds: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        nodes = self.atom_embedding(atom_type)
        nodes = (
            nodes + self.in_degree_embedding(degree) + self.out_degree_embedding(degree)
        )
        path_indices = path_bonds + 1
        edges = self.bond_embedding(path_indices).sum(dim=-2)
        edges = edges / spatial_positions.clamp_min(1).unsqueeze(-1)
        spatial = self.spatial_embedding(spatial_positions)
        edge_mask = spatial_positions > 0
        nodes = nodes * atom_mask.unsqueeze(-1).to(nodes.dtype)
        edges = edges * edge_mask.unsqueeze(-1).to(edges.dtype)
        for layer in self.layers:
            nodes, edges = layer(nodes, edges, spatial, atom_mask, edge_mask)
        return nodes


class GraphormerProteinCNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        kernels: Sequence[int] = (4, 8, 12),
    ) -> None:
        super().__init__()
        if len(kernels) != 3 or any(int(value) <= 0 for value in kernels):
            raise ValueError("model.graphormer_protein_kernels needs 3 positive values")
        first, second, third = (int(value) for value in kernels)
        middle_dim = hidden_dim // 2
        first_dim = hidden_dim // 4
        self.length_reduction = first + second + third - 3
        self.convolutions = nn.Sequential(
            nn.Conv1d(input_dim, first_dim, first),
            nn.ReLU(),
            nn.Conv1d(first_dim, middle_dim, second),
            nn.ReLU(),
            nn.Conv1d(middle_dim, hidden_dim, third),
            nn.ReLU(),
        )

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if tokens.shape[1] <= self.length_reduction:
            raise ValueError(
                "Protein sequence is too short for GraphormerDTI's three CNNs"
            )
        features = self.convolutions(tokens.transpose(1, 2)).transpose(1, 2)
        lengths = mask.sum(dim=1) - self.length_reduction
        if (lengths <= 0).any():
            raise ValueError(
                "At least one protein is too short for GraphormerDTI's three CNNs"
            )
        output_mask = (
            torch.arange(features.shape[1], device=tokens.device)[None, :]
            < lengths[:, None]
        )
        return (
            features * output_mask.unsqueeze(-1).to(features.dtype),
            output_mask,
            None,
        )


class GraphormerProteinLightAttentionTokens(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("model.protein_kernel_size must be odd")
        padding = kernel_size // 2
        self.feature_convolution = nn.Conv1d(
            input_dim, input_dim, kernel_size, padding=padding
        )
        self.attention_convolution = nn.Conv1d(
            input_dim, input_dim, kernel_size, padding=padding
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(input_dim, output_dim)

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        channel_first = tokens.transpose(1, 2)
        features = self.dropout(self.feature_convolution(channel_first))
        scores = self.attention_convolution(channel_first)
        scores = scores.masked_fill(~mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        lengths = mask.sum(dim=1).clamp_min(1).to(weights.dtype)
        token_gates = weights * lengths[:, None, None]
        attended = (features * token_gates).transpose(1, 2)
        projected = F.relu(self.projection(attended))
        projected = projected * mask.unsqueeze(-1).to(projected.dtype)
        return projected, mask, weights.mean(dim=1)


class GraphormerExactInteractionAttention(nn.Module):
    def __init__(self, hidden_dim: int, chunk_size: int) -> None:
        super().__init__()
        if chunk_size <= 0:
            raise ValueError("model.graphormer_interaction_chunk_size must be positive")
        self.chunk_size = int(chunk_size)
        self.drug_attention_layer = nn.Linear(hidden_dim, hidden_dim)
        self.protein_attention_layer = nn.Linear(hidden_dim, hidden_dim)
        self.attention_layer = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        drug_tokens: torch.Tensor,
        drug_mask: torch.Tensor,
        protein_tokens: torch.Tensor,
        protein_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        drug_attention = self.drug_attention_layer(drug_tokens)
        protein_attention = self.protein_attention_layer(protein_tokens)
        drug_attention = drug_attention * drug_mask.unsqueeze(-1).to(
            drug_attention.dtype
        )
        protein_attention = protein_attention * protein_mask.unsqueeze(-1).to(
            protein_attention.dtype
        )
        drug_sums = torch.zeros_like(drug_attention, dtype=torch.float32)
        protein_sums = []
        for start in range(0, protein_tokens.shape[1], self.chunk_size):
            stop = min(protein_tokens.shape[1], start + self.chunk_size)
            pair_mask = drug_mask.unsqueeze(2) & protein_mask[:, None, start:stop]
            interaction = self.attention_layer(
                F.relu(
                    drug_attention.unsqueeze(2) + protein_attention[:, None, start:stop]
                )
            )
            interaction = interaction.masked_fill(~pair_mask.unsqueeze(-1), 0)
            drug_sums = drug_sums + interaction.sum(dim=2, dtype=torch.float32)
            protein_sums.append(interaction.sum(dim=1, dtype=torch.float32))
        protein_counts = protein_mask.sum(dim=1).clamp_min(1).float()
        drug_counts = drug_mask.sum(dim=1).clamp_min(1).float()
        drug_gate = torch.sigmoid(drug_sums / protein_counts[:, None, None])
        protein_gate = torch.sigmoid(
            torch.cat(protein_sums, dim=1) / drug_counts[:, None, None]
        )
        drug_gate = drug_gate * drug_mask.unsqueeze(-1).to(drug_gate.dtype)
        protein_gate = protein_gate * protein_mask.unsqueeze(-1).to(protein_gate.dtype)
        conditioned_drug = drug_tokens * (0.5 + drug_gate)
        conditioned_protein = protein_tokens * (0.5 + protein_gate)
        return conditioned_drug, conditioned_protein, drug_gate, protein_gate


class SumProductFeatureFusion(nn.Module):
    def __init__(
        self,
        protein_dim: int,
        molecule_cnn_dim: int,
        molecule_graph_dim: int,
        fusion_dim: int,
    ) -> None:
        super().__init__()
        if fusion_dim <= 0:
            raise ValueError("model.sum_product_dim must be positive")
        self.protein_projection = nn.Sequential(
            nn.Linear(protein_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.molecule_cnn_projection = nn.Sequential(
            nn.Linear(molecule_cnn_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.molecule_graph_projection = nn.Sequential(
            nn.Linear(molecule_graph_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.sum_norm = nn.LayerNorm(fusion_dim)
        self.protein_cnn_norm = nn.LayerNorm(fusion_dim)
        self.protein_graph_norm = nn.LayerNorm(fusion_dim)
        self.cnn_graph_norm = nn.LayerNorm(fusion_dim)

    def forward(
        self,
        protein_vector: torch.Tensor,
        molecule_cnn_vector: torch.Tensor,
        molecule_graph_vector: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        protein_projected = self.protein_projection(protein_vector)
        molecule_cnn_projected = self.molecule_cnn_projection(molecule_cnn_vector)
        molecule_graph_projected = self.molecule_graph_projection(molecule_graph_vector)
        return {
            "sum_vector": self.sum_norm(
                protein_projected + molecule_cnn_projected + molecule_graph_projected
            ),
            "protein_cnn_product": self.protein_cnn_norm(
                protein_projected * molecule_cnn_projected
            ),
            "protein_graph_product": self.protein_graph_norm(
                protein_projected * molecule_graph_projected
            ),
            "cnn_graph_product": self.cnn_graph_norm(
                molecule_cnn_projected * molecule_graph_projected
            ),
            "protein_projected": protein_projected,
            "molecule_cnn_projected": molecule_cnn_projected,
            "molecule_graph_projected": molecule_graph_projected,
        }


class KDBNetProteinStructureEncoder(nn.Module):
    def __init__(
        self,
        pretrained_dim: int = 1280,
        residue_embedding_dim: int = 20,
        node_scalar_dim: int = 6,
        edge_scalar_dim: int = 39,
        hidden_dims: Sequence[int] = (128, 256, 256),
    ) -> None:
        super().__init__()
        dimensions = tuple(int(value) for value in hidden_dims)
        if dimensions != (128, 256, 256):
            raise ValueError(
                "KDBNet-compatible protein_structure_hidden_dims must be "
                "[128, 256, 256]"
            )
        try:
            from torch_geometric.nn import TransformerConv
        except ImportError as error:
            raise ImportError(
                "The optional KDBNet structure branch requires torch-geometric"
            ) from error

        first_dim = dimensions[0]
        self.output_dim = dimensions[-1]
        self.pretrained_dim = int(pretrained_dim)
        self.node_scalar_dim = int(node_scalar_dim)
        self.edge_scalar_dim = int(edge_scalar_dim)
        self.residue_embedding = nn.Embedding(21, residue_embedding_dim)
        self.node_projection = nn.Linear(
            residue_embedding_dim + node_scalar_dim + pretrained_dim, first_dim
        )
        self.edge_projection = nn.Linear(edge_scalar_dim, first_dim)
        layer_dims = (first_dim, *dimensions)
        self.layers = nn.ModuleList(
            TransformerConv(
                layer_dims[index],
                layer_dims[index + 1],
                edge_dim=first_dim,
            )
            for index in range(len(layer_dims) - 1)
        )
        self.activation = nn.LeakyReLU()

    def forward(
        self,
        residue_type: torch.Tensor,
        node_s: torch.Tensor,
        seq_emb: torch.Tensor,
        edge_index: torch.Tensor,
        edge_s: torch.Tensor,
        graph_batch: torch.Tensor,
        graph_count: int,
        return_nodes: bool = False,
    ):
        nodes = torch.cat(
            (self.residue_embedding(residue_type), node_s, seq_emb), dim=-1
        )
        nodes = self.node_projection(nodes)
        edges = self.edge_projection(edge_s)
        for layer in self.layers:
            nodes = self.activation(layer(nodes, edge_index, edges))

        pooled = torch.zeros(
            (graph_count, nodes.shape[-1]), dtype=nodes.dtype, device=nodes.device
        )
        pooled.index_add_(0, graph_batch, nodes)
        counts = torch.zeros((graph_count, 1), dtype=nodes.dtype, device=nodes.device)
        counts.index_add_(
            0,
            graph_batch,
            torch.ones((nodes.shape[0], 1), dtype=nodes.dtype, device=nodes.device),
        )
        pooled = pooled / counts.clamp_min(1)
        return (pooled, nodes) if return_nodes else pooled


class KDBNetLigandStructureEncoder(nn.Module):
    def __init__(
        self,
        node_in_dims: Sequence[int] = (66, 1),
        node_hidden_dims: Sequence[int] = (128, 64),
        edge_in_dims: Sequence[int] = (16, 1),
        edge_hidden_dims: Sequence[int] = (32, 1),
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        try:
            from models.gvp import GVP, GVPConvLayer
            from models.gvp import LayerNorm as GVPLayerNorm
        except ImportError as error:
            raise ImportError(
                "The KDBNet ligand branch requires torch-geometric and torch-scatter"
            ) from error
        dims = [
            tuple(int(v) for v in d)
            for d in (node_in_dims, node_hidden_dims, edge_in_dims, edge_hidden_dims)
        ]
        if any(len(d) != 2 for d in dims):
            raise ValueError("KDBNet ligand dimensions must be (scalar, vector) pairs")
        node_in, node_hidden, edge_in, edge_hidden = dims
        self.node_scalar_dim, self.node_vector_dim = node_in
        self.edge_scalar_dim, self.edge_vector_dim = edge_in
        self.output_dim = node_hidden[0]
        self.W_v = nn.Sequential(
            GVPLayerNorm(node_in), GVP(node_in, node_hidden, activations=(None, None))
        )
        self.W_e = nn.Sequential(
            GVPLayerNorm(edge_in), GVP(edge_in, edge_hidden, activations=(None, None))
        )
        self.layers = nn.ModuleList(
            GVPConvLayer(node_hidden, edge_hidden, drop_rate=dropout)
            for _ in range(int(num_layers))
        )
        self.W_out = nn.Sequential(
            GVPLayerNorm(node_hidden), GVP(node_hidden, (node_hidden[0], 0))
        )

    def forward(
        self,
        node_s: torch.Tensor,
        node_v: torch.Tensor,
        edge_index: torch.Tensor,
        edge_s: torch.Tensor,
        edge_v: torch.Tensor,
        graph_batch: torch.Tensor,
        graph_count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=node_s.device.type, enabled=False):
            h_v = self.W_v((node_s.float(), node_v.float()))
            h_e = self.W_e((edge_s.float(), edge_v.float()))
            for layer in self.layers:
                h_v = layer(h_v, edge_index, h_e)
            nodes = self.W_out(h_v)
            pooled = nodes.new_zeros((graph_count, nodes.shape[-1]))
            pooled.index_add_(0, graph_batch, nodes)
        return pooled, nodes


class StructureQueryAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        gate_init: float = 0.0,
        ffn: bool = False,
        ffn_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_heads < 1 or hidden_dim % num_heads:
            raise ValueError("structure_query_heads must divide graphormer_hidden_dim")
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // self.num_heads
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        self.ffn_norm: Optional[nn.LayerNorm] = None
        self.ffn: Optional[nn.Sequential] = None
        self.ffn_gate: Optional[nn.Parameter] = None
        if ffn:
            width = int(ffn_dim or 4 * hidden_dim)
            self.ffn_norm = nn.LayerNorm(hidden_dim)
            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width, hidden_dim),
            )
            self.ffn_gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (memory is None) != (memory_mask is None):
            raise ValueError("Structure memory and its mask must be supplied together")
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            values = tokens.float()
            batch, length, width = values.shape
            if memory is None:
                memory_values, key_mask = values, token_mask
            else:
                assert memory_mask is not None
                if memory.shape[0] != batch or memory.shape[2] != width:
                    raise ValueError(
                        "Structure memory must match the token batch and width"
                    )
                if (
                    memory_mask.shape != memory.shape[:2]
                    or memory_mask.dtype != torch.bool
                ):
                    raise ValueError(
                        "Structure memory mask must be boolean [batch, nodes]"
                    )
                has_structure = memory_mask.any(dim=1, keepdim=True)
                if not bool(has_structure.any()):
                    memory_values, key_mask = values, token_mask
                elif bool(has_structure.all()):
                    memory_values, key_mask = memory.float(), memory_mask
                else:
                    memory_values = torch.cat((memory.float(), values), dim=1)
                    key_mask = torch.cat(
                        (memory_mask, token_mask & ~has_structure), dim=1
                    )
            memory_values = self.memory_norm(memory_values)
            query = (
                self.query(self.query_norm(values))
                .view(batch, length, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            key = (
                self.key(memory_values)
                .view(batch, -1, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            value = (
                self.value(memory_values)
                .view(batch, -1, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            attended = (
                F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=key_mask[:, None, None, :],
                    dropout_p=self.attention_dropout.p if self.training else 0.0,
                )
                .transpose(1, 2)
                .reshape(batch, length, width)
            )
            keep = token_mask
            update = self.output(attended) * keep.unsqueeze(-1).to(attended.dtype)
            result = values + torch.tanh(self.gate) * update
            if self.ffn is not None:
                assert self.ffn_norm is not None and self.ffn_gate is not None
                ffn_update = self.ffn(self.ffn_norm(result)) * keep.unsqueeze(-1).to(
                    result.dtype
                )
                result = result + torch.tanh(self.ffn_gate) * ffn_update
        return result.to(tokens.dtype)


class StructureQueryStack(nn.Module):
    def __init__(self, layers: Sequence[StructureQueryAttention]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            tokens = layer(tokens, token_mask, memory, memory_mask)
        return tokens


def make_structure_query(
    hidden_dim: int,
    num_heads: int,
    dropout: float,
    gate_init: float,
    layers: int = 1,
    ffn: bool = False,
) -> nn.Module:
    if layers < 1:
        raise ValueError("model.structure_query_layers must be >= 1")
    blocks = [
        StructureQueryAttention(hidden_dim, num_heads, dropout, gate_init, ffn=ffn)
        for _ in range(int(layers))
    ]
    return blocks[0] if layers == 1 else StructureQueryStack(blocks)


def structure_query_gate_values(module: nn.Module) -> Dict[str, float]:
    return {
        name.replace(".", "_"): float(torch.tanh(parameter).detach().cpu())
        for name, parameter in module.named_parameters()
        if name.rsplit(".", 1)[-1] in ("gate", "ffn_gate")
    }


def make_structure_fusion(
    config: Mapping[str, Any], input_dim: int, output_dim: int, init_std: float
) -> nn.Module:
    kind = str(config.get("structure_fusion", "linear")).lower()
    if kind == "linear":
        layer = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.normal_(layer.weight, mean=0.0, std=init_std)
        return layer
    if kind == "mlp":
        hidden = int(config.get("structure_fusion_hidden_dim", 512))
        block = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, output_dim, bias=False),
        )
        nn.init.normal_(block[-1].weight, mean=0.0, std=init_std)
        return block
    raise ValueError("model.structure_fusion must be 'linear' or 'mlp'")


def pad_by_sample(
    features: torch.Tensor, sample: torch.Tensor, batch_size: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = sample.device
    counts = torch.bincount(sample, minlength=batch_size)
    starts = torch.cumsum(counts, dim=0) - counts
    order = torch.argsort(sample, stable=True)
    position = torch.empty_like(sample)
    position[order] = (
        torch.arange(sample.shape[0], device=device) - starts[sample[order]]
    )
    width = int(counts.max().item()) if counts.numel() else 0
    padded = features.new_zeros((batch_size, width, *features.shape[1:]))
    mask = torch.zeros((batch_size, width), dtype=torch.bool, device=device)
    padded[sample, position] = features
    mask[sample, position] = True
    return padded, mask, position


class ComplexInteractionLayer(nn.Module):
    def __init__(self, dim: int, heads: int, num_rbf: int, dropout: float) -> None:
        super().__init__()
        if heads < 1 or dim % heads:
            raise ValueError(
                "complex_interaction_heads must divide complex_interaction_dim"
            )
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.pocket_norm = nn.LayerNorm(dim)
        self.ligand_norm = nn.LayerNorm(dim)
        self.pocket_qkv = nn.Linear(dim, 3 * dim)
        self.ligand_qkv = nn.Linear(dim, 3 * dim)
        self.pocket_bias = nn.Linear(num_rbf, self.heads)
        self.ligand_bias = nn.Linear(num_rbf, self.heads)
        self.pocket_out = nn.Linear(dim, dim)
        self.ligand_out = nn.Linear(dim, dim)
        self.pocket_ffn_norm = nn.LayerNorm(dim)
        self.ligand_ffn_norm = nn.LayerNorm(dim)
        self.pocket_ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.ligand_ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def _split(self, values: torch.Tensor) -> torch.Tensor:
        batch, length, _ = values.shape
        return values.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bias: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.head_dim**-0.5 + bias
        valid = pair_mask.unsqueeze(1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = self.dropout(torch.softmax(scores, dim=-1) * valid)
        attended = torch.matmul(weights, value)
        return attended.transpose(1, 2).reshape(
            query.shape[0],
            query.shape[2],
            self.heads * self.head_dim,
        )

    def forward(
        self,
        pocket: torch.Tensor,
        pocket_mask: torch.Tensor,
        ligand: torch.Tensor,
        ligand_mask: torch.Tensor,
        rbf: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pocket_query, pocket_key, pocket_value = self.pocket_qkv(
            self.pocket_norm(pocket)
        ).chunk(3, dim=-1)
        ligand_query, ligand_key, ligand_value = self.ligand_qkv(
            self.ligand_norm(ligand)
        ).chunk(3, dim=-1)
        pocket_to_ligand = self.pocket_bias(rbf).permute(0, 3, 1, 2)
        ligand_to_pocket = self.ligand_bias(rbf).permute(0, 3, 2, 1)
        pocket_update = self.pocket_out(
            self._attend(
                self._split(pocket_query),
                self._split(ligand_key),
                self._split(ligand_value),
                pocket_to_ligand,
                pair_mask,
            )
        )
        ligand_update = self.ligand_out(
            self._attend(
                self._split(ligand_query),
                self._split(pocket_key),
                self._split(pocket_value),
                ligand_to_pocket,
                pair_mask.transpose(1, 2),
            )
        )
        pocket_keep = pocket_mask.unsqueeze(-1).to(pocket.dtype)
        ligand_keep = ligand_mask.unsqueeze(-1).to(ligand.dtype)
        pocket = pocket + self.dropout(pocket_update) * pocket_keep
        ligand = ligand + self.dropout(ligand_update) * ligand_keep
        pocket = (
            pocket
            + self.dropout(self.pocket_ffn(self.pocket_ffn_norm(pocket))) * pocket_keep
        )
        ligand = (
            ligand
            + self.dropout(self.ligand_ffn(self.ligand_ffn_norm(ligand))) * ligand_keep
        )
        return pocket, ligand


class ComplexInteraction(nn.Module):
    def __init__(
        self,
        pocket_dim: int,
        ligand_dim: int,
        dim: int = 128,
        heads: int = 8,
        layers: int = 2,
        num_rbf: int = 16,
        max_distance: float = 12.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if layers < 1 or num_rbf < 2 or max_distance <= 0:
            raise ValueError("Invalid complex interaction settings")
        self.dim = int(dim)
        self.output_dim = 2 * self.dim
        self.pocket_in = nn.Linear(pocket_dim, self.dim)
        self.ligand_in = nn.Linear(ligand_dim, self.dim)
        self.register_buffer(
            "rbf_centers", torch.linspace(0.0, float(max_distance), int(num_rbf))
        )
        self.rbf_gamma = (float(num_rbf) / float(max_distance)) ** 2
        self.layers = nn.ModuleList(
            ComplexInteractionLayer(self.dim, heads, int(num_rbf), dropout)
            for _ in range(int(layers))
        )
        self.pocket_norm = nn.LayerNorm(self.dim)
        self.ligand_norm = nn.LayerNorm(self.dim)

    def forward(
        self,
        batch_size: int,
        pocket_nodes: torch.Tensor,
        pocket_sample: torch.Tensor,
        pocket_coordinates: torch.Tensor,
        ligand_nodes: torch.Tensor,
        ligand_sample: torch.Tensor,
        ligand_coordinates: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=pocket_nodes.device.type, enabled=False):
            pocket, pocket_mask, pocket_position = pad_by_sample(
                self.pocket_in(pocket_nodes.float()), pocket_sample, batch_size
            )
            ligand, ligand_mask, ligand_position = pad_by_sample(
                self.ligand_in(ligand_nodes.float()), ligand_sample, batch_size
            )
            pocket_xyz, _, _ = pad_by_sample(
                pocket_coordinates.float(), pocket_sample, batch_size
            )
            ligand_xyz, _, _ = pad_by_sample(
                ligand_coordinates.float(), ligand_sample, batch_size
            )
            distance = torch.cdist(pocket_xyz, ligand_xyz)
            rbf = torch.exp(
                -self.rbf_gamma * (distance.unsqueeze(-1) - self.rbf_centers) ** 2
            )
            pair_mask = pocket_mask.unsqueeze(2) & ligand_mask.unsqueeze(1)
            for layer in self.layers:
                pocket, ligand = layer(
                    pocket, pocket_mask, ligand, ligand_mask, rbf, pair_mask
                )
            pocket = self.pocket_norm(pocket)
            ligand = self.ligand_norm(ligand)
            both = pocket_mask.any(dim=1) & ligand_mask.any(dim=1)
            pooled = torch.cat(
                (
                    masked_mean_pool(pocket, pocket_mask),
                    masked_mean_pool(ligand, ligand_mask),
                ),
                dim=-1,
            )
            pooled = pooled * both.unsqueeze(-1).to(pooled.dtype)
            pocket_out = pocket[pocket_sample, pocket_position]
            ligand_out = ligand[ligand_sample, ligand_position]
        return pocket_out, ligand_out, pooled, both


class GlobalSemanticAnchor(nn.Module):
    def __init__(
        self,
        protein_input_dim: int = 1280,
        molecule_input_dim: int = 300,
        semantic_dim: int = 256,
        pair_hidden_dim: int = 512,
        decoder_hidden_dim: int = 1024,
        dropout: float = 0.1,
        gate_init: float = 0.25,
    ) -> None:
        super().__init__()
        if not 0.0 < gate_init < 1.0:
            raise ValueError("global_semantic_gate_init must be in (0, 1)")
        self.protein_adapter = nn.Sequential(
            nn.LayerNorm(protein_input_dim),
            nn.Linear(protein_input_dim, semantic_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.molecule_adapter = nn.Sequential(
            nn.LayerNorm(2 * molecule_input_dim),
            nn.Linear(2 * molecule_input_dim, semantic_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pair_adapter = nn.Sequential(
            nn.LayerNorm(4 * semantic_dim),
            nn.Linear(4 * semantic_dim, pair_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, decoder_hidden_dim, bias=False),
        )
        self.gate_logit = nn.Parameter(
            torch.tensor(math.log(gate_init / (1.0 - gate_init)), dtype=torch.float32)
        )

    def forward(
        self,
        protein_embeddings: torch.Tensor,
        protein_mask: torch.Tensor,
        molecule_embeddings: torch.Tensor,
        molecule_mask: torch.Tensor,
        base_hidden: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if protein_embeddings.ndim != 3 or molecule_embeddings.ndim != 3:
            raise ValueError(
                "Global semantic embeddings must be [batch, tokens, channels]"
            )
        if protein_mask.ndim != 2 or protein_mask.shape != protein_embeddings.shape[:2]:
            raise ValueError(
                "protein_mask must match protein embeddings [batch, tokens]"
            )
        if (
            molecule_mask.ndim != 2
            or molecule_mask.shape != molecule_embeddings.shape[:2]
        ):
            raise ValueError(
                "molecule_mask must match molecule embeddings [batch, tokens]"
            )
        if base_hidden.ndim != 2 or base_hidden.shape[0] != protein_embeddings.shape[0]:
            raise ValueError("base_hidden must be [batch, decoder_hidden_dim]")
        valid_protein = protein_mask.any(dim=1)
        valid_molecule = molecule_mask.any(dim=1)
        if not bool((valid_protein & valid_molecule).all()):
            if not bool(valid_protein.all()):
                raise ValueError(
                    "Global semantic protein input contains an empty sequence"
                )
            raise ValueError(
                "Global semantic molecule input contains an empty molecule"
            )

        protein_global_raw = masked_mean_pool(protein_embeddings, protein_mask)
        protein_semantic = self.protein_adapter(protein_global_raw)
        molecule_global_raw = torch.cat(
            (
                masked_mean_pool(molecule_embeddings, molecule_mask),
                masked_max_pool(molecule_embeddings, molecule_mask),
            ),
            dim=-1,
        )
        molecule_semantic = self.molecule_adapter(molecule_global_raw)
        pair_features = torch.cat(
            (
                protein_semantic,
                molecule_semantic,
                protein_semantic * molecule_semantic,
                torch.abs(protein_semantic - molecule_semantic),
            ),
            dim=-1,
        )
        delta_raw = self.pair_adapter(pair_features)
        with torch.autocast(device_type=base_hidden.device.type, enabled=False):
            base_rms = torch.sqrt(
                base_hidden.float().square().mean(dim=-1, keepdim=True) + 1e-6
            ).detach()
            delta_rms = torch.sqrt(
                delta_raw.float().square().mean(dim=-1, keepdim=True) + 1e-6
            )
            delta_scaled = (
                delta_raw / delta_rms.to(delta_raw.dtype) * base_rms.to(delta_raw.dtype)
            )
        gate = torch.sigmoid(self.gate_logit)
        delta = gate.to(delta_scaled.dtype) * delta_scaled
        return {
            "delta": delta,
            "delta_raw": delta_raw,
            "protein_semantic": protein_semantic,
            "molecule_semantic": molecule_semantic,
            "protein_global_raw": protein_global_raw,
            "molecule_global_raw": molecule_global_raw,
            "pair_features": pair_features,
            "gate": gate,
        }


class UniDTEmbeddingModel(nn.Module):
    def __init__(self, config: Mapping[str, Any], task: str) -> None:
        super().__init__()
        self.task = str(task).lower()
        if self.task not in {"classification", "regression"}:
            raise ValueError("task must be 'classification' or 'regression'")

        protein_dim = int(config.get("protein_input_dim", 1280))
        molecule_dim = int(config.get("molecule_input_dim", 300))
        protein_output_dim = int(config.get("protein_output_dim", 256))
        molecule_cnn_output_dim = int(config.get("molecule_cnn_output_dim", 128))
        molecule_graph_dim = int(config.get("molecule_graph_dim", 64))
        molecule_graph_output_dim = int(config.get("molecule_graph_output_dim", 128))
        protein_pool_output_dim = int(config.get("protein_pool_output_dim", 256))
        molecule_pool_output_dim = int(config.get("molecule_pool_output_dim", 128))
        pair_interaction_dim = int(config.get("pair_interaction_dim", 64))
        pair_interaction_output_dim = int(
            config.get("pair_interaction_output_dim", 128)
        )
        graphormer_hidden_dim = int(config.get("graphormer_hidden_dim", 160))
        sum_product_dim = int(config.get("sum_product_dim", 128))
        branch_hidden_dim = int(config.get("branch_hidden_dim", 1024))
        decoder_hidden_dims = tuple(
            int(value) for value in config.get("decoder_hidden_dims", (1024, 1024, 512))
        )
        if len(decoder_hidden_dims) != 3:
            raise ValueError(
                "model.decoder_hidden_dims must contain exactly three values"
            )
        dropout = float(config.get("dropout", 0.2))
        branch_norm = str(config.get("branch_norm", "batch")).lower()
        if branch_norm not in ("batch", "layer"):
            raise ValueError("model.branch_norm must be 'batch' or 'layer'")
        self.num_classes = int(config.get("num_classes", 2))
        self.use_molecule_2d_graph = bool(config.get("use_molecule_2d_graph", True))
        self.use_molecule_3d_graph = bool(config.get("use_molecule_3d_graph", False))
        self.use_direct_pooling = bool(config.get("use_direct_pooling", False))
        self.use_protein_pooling = bool(config.get("use_protein_pooling", False))
        self.use_structure_availability_features = bool(
            config.get("use_structure_availability_features", False)
        )
        self.use_pair_interaction = bool(config.get("use_pair_interaction", False))
        self.use_graphormer_strict_attention = bool(
            config.get("use_graphormer_strict_attention", False)
        )
        self.use_sum_product_fusion = bool(config.get("use_sum_product_fusion", False))
        self.use_kdbnet_protein_structure = bool(
            config.get("use_kdbnet_protein_structure", False)
        )
        self.use_kdbnet_ligand_structure = bool(
            config.get("use_kdbnet_ligand_structure", False)
        )
        self.use_structure_query = bool(config.get("use_structure_query", False))
        self.use_complex_interaction = bool(
            config.get("use_complex_interaction", False)
        )
        self.use_global_semantic_anchor = bool(
            config.get("use_global_semantic_anchor", False)
        )
        self.global_semantic_anchor: Optional[GlobalSemanticAnchor] = None
        if self.use_complex_interaction and not (
            self.use_kdbnet_protein_structure and self.use_kdbnet_ligand_structure
        ):
            raise ValueError(
                "model.use_complex_interaction needs both the protein pocket and the ligand "
                "structure branch (and data.load_structure_coordinates=true)"
            )
        if self.use_structure_query and not self.use_graphormer_strict_attention:
            raise ValueError(
                "model.use_structure_query queries the post-interaction Graphormer "
                "tokens and requires use_graphormer_strict_attention=true"
            )
        if self.use_molecule_3d_graph:
            raise ValueError(
                "The replacement-embedding training path has no 3D tensors. "
                "Set model.use_molecule_3d_graph=false; the original GeoGNN "
                "implementation remains preserved in the legacy model files."
            )
        if self.use_graphormer_strict_attention and not self.use_molecule_2d_graph:
            raise ValueError(
                "Strict GraphormerDTI attention requires "
                "model.use_molecule_2d_graph=true"
            )
        if self.task == "classification" and self.num_classes < 2:
            raise ValueError("Classification requires model.num_classes >= 2")
        self.use_sequence_branches = bool(config.get("use_sequence_branches", True))
        if self.use_global_semantic_anchor and not self.use_sequence_branches:
            raise ValueError(
                "Global semantic anchor requires model.use_sequence_branches=true"
            )
        if not self.use_sequence_branches:
            self._build_structure_only(
                config, protein_dim, decoder_hidden_dims, dropout
            )
            return

        if self.use_graphormer_strict_attention:
            self.protein_encoder: Optional[UniDTProteinLightAttention] = None
            graphormer_protein_encoder_type = str(
                config.get("graphormer_protein_encoder", "cnn")
            ).lower()
            if graphormer_protein_encoder_type == "cnn":
                self.graphormer_protein_encoder: Optional[nn.Module] = (
                    GraphormerProteinCNN(
                        input_dim=protein_dim,
                        hidden_dim=graphormer_hidden_dim,
                        kernels=config.get("graphormer_protein_kernels", (4, 8, 12)),
                    )
                )
            elif graphormer_protein_encoder_type == "light_attention":
                self.graphormer_protein_encoder = GraphormerProteinLightAttentionTokens(
                    input_dim=protein_dim,
                    output_dim=graphormer_hidden_dim,
                    kernel_size=int(config.get("protein_kernel_size", 9)),
                    dropout=dropout,
                )
            else:
                raise ValueError(
                    "model.graphormer_protein_encoder must be cnn or light_attention"
                )
            self.graphormer_protein_readout: Optional[UniDTPooledShortcut] = (
                UniDTPooledShortcut(
                    graphormer_hidden_dim, protein_output_dim, dropout, norm=branch_norm
                )
            )
        else:
            self.protein_encoder = UniDTProteinLightAttention(
                input_dim=protein_dim,
                output_dim=protein_output_dim,
                kernel_size=int(config.get("protein_kernel_size", 9)),
                dropout=dropout,
                norm=branch_norm,
            )
            self.graphormer_protein_encoder = None
            self.graphormer_protein_readout = None
        self.molecule_cnn = UniDTMoleculeCNN(
            input_dim=molecule_dim,
            hidden_dim=branch_hidden_dim,
            output_dim=molecule_cnn_output_dim,
            kernel_size=int(config.get("molecule_cnn_kernel_size", 3)),
            dropout=dropout,
            norm=branch_norm,
        )
        if self.use_direct_pooling or self.use_protein_pooling:
            self.protein_pool_shortcut: Optional[UniDTPooledShortcut] = (
                UniDTPooledShortcut(
                    protein_dim, protein_pool_output_dim, dropout, norm=branch_norm
                )
            )
        else:
            self.protein_pool_shortcut = None
        if self.use_direct_pooling:
            self.molecule_pool_shortcut: Optional[UniDTPooledShortcut] = (
                UniDTPooledShortcut(
                    molecule_dim, molecule_pool_output_dim, dropout, norm=branch_norm
                )
            )
        else:
            self.molecule_pool_shortcut = None

        if self.use_molecule_2d_graph:
            if self.use_graphormer_strict_attention:
                self.molecule_graph_encoder: Optional[Molecule2DGraphEncoder] = None
                self.graphormer_molecule_encoder: Optional[
                    GraphormerMoleculeEncoder
                ] = GraphormerMoleculeEncoder(
                    hidden_dim=graphormer_hidden_dim,
                    num_heads=int(config.get("graphormer_num_heads", 8)),
                    num_layers=int(config.get("graphormer_num_layers", 12)),
                )
                graph_readout_dim = graphormer_hidden_dim
            else:
                self.molecule_graph_encoder = Molecule2DGraphEncoder(
                    hidden_dim=molecule_graph_dim,
                    num_layers=int(config.get("molecule_graph_layers", 2)),
                    dropout=dropout,
                    atom_feature_dims=config.get(
                        "molecule_atom_feature_dims",
                        Molecule2DGraphEncoder.DEFAULT_ATOM_FEATURE_DIMS,
                    ),
                    bond_feature_dims=config.get(
                        "molecule_bond_feature_dims",
                        Molecule2DGraphEncoder.DEFAULT_BOND_FEATURE_DIMS,
                    ),
                )
                self.graphormer_molecule_encoder = None
                graph_readout_dim = molecule_graph_dim
            self.molecule_graph_readout: Optional[UniDTGraphReadout] = (
                UniDTGraphReadout(
                    graph_readout_dim,
                    branch_hidden_dim,
                    molecule_graph_output_dim,
                    norm=branch_norm,
                )
            )
            decoder_input_dim = (
                protein_output_dim + molecule_cnn_output_dim + molecule_graph_output_dim
            )
        else:
            self.molecule_graph_encoder = None
            self.graphormer_molecule_encoder = None
            self.molecule_graph_readout = None
            decoder_input_dim = protein_output_dim + molecule_cnn_output_dim

        if self.use_graphormer_strict_attention:
            self.graphormer_interaction_attention: Optional[
                GraphormerExactInteractionAttention
            ] = GraphormerExactInteractionAttention(
                hidden_dim=graphormer_hidden_dim,
                chunk_size=int(config.get("graphormer_interaction_chunk_size", 64)),
            )
        else:
            self.graphormer_interaction_attention = None

        if self.use_direct_pooling or self.use_protein_pooling:
            decoder_input_dim += protein_pool_output_dim
        if self.use_direct_pooling:
            decoder_input_dim += molecule_pool_output_dim
        if self.use_structure_availability_features:
            decoder_input_dim += 2

        if self.use_sum_product_fusion:
            if not self.use_molecule_2d_graph:
                raise ValueError(
                    "Sum/product fusion requires model.use_molecule_2d_graph=true"
                )
            self.sum_product_fusion: Optional[SumProductFeatureFusion] = (
                SumProductFeatureFusion(
                    protein_dim=protein_output_dim,
                    molecule_cnn_dim=molecule_cnn_output_dim,
                    molecule_graph_dim=molecule_graph_output_dim,
                    fusion_dim=sum_product_dim,
                )
            )
            decoder_input_dim += 4 * sum_product_dim
        else:
            self.sum_product_fusion = None

        if self.use_pair_interaction:
            self.pair_interaction: Optional[GatedLowRankPairInteraction] = (
                GatedLowRankPairInteraction(
                    protein_dim=protein_dim,
                    molecule_dim=molecule_dim,
                    interaction_dim=pair_interaction_dim,
                    output_dim=pair_interaction_output_dim,
                    dropout=dropout,
                    initial_gate_logit=float(
                        config.get("pair_interaction_initial_gate_logit", -3.0)
                    ),
                )
            )
            decoder_input_dim += pair_interaction_output_dim
        else:
            self.pair_interaction = None

        self.decoder_fc1 = nn.Linear(decoder_input_dim, decoder_hidden_dims[0])
        if self.use_kdbnet_protein_structure:
            self.protein_structure_encoder: Optional[KDBNetProteinStructureEncoder] = (
                self._make_protein_structure_encoder(config, protein_dim)
            )
            self.protein_structure_to_hidden: Optional[nn.Module] = (
                make_structure_fusion(
                    config,
                    self.protein_structure_encoder.output_dim,
                    decoder_hidden_dims[0],
                    float(config.get("protein_structure_fusion_init_std", 1e-3)),
                )
            )
        else:
            self.protein_structure_encoder = None
            self.protein_structure_to_hidden = None
        if self.use_kdbnet_ligand_structure:
            self.ligand_structure_encoder: Optional[KDBNetLigandStructureEncoder] = (
                self._make_ligand_structure_encoder(config)
            )
            self.ligand_structure_to_hidden: Optional[nn.Module] = (
                make_structure_fusion(
                    config,
                    self.ligand_structure_encoder.output_dim,
                    decoder_hidden_dims[0],
                    float(config.get("ligand_structure_fusion_init_std", 1e-3)),
                )
            )
        else:
            self.ligand_structure_encoder = None
            self.ligand_structure_to_hidden = None
        self.complex_interaction: Optional[ComplexInteraction] = None
        self.complex_to_hidden: Optional[nn.Module] = None
        if self.use_complex_interaction:
            self.complex_interaction = self._make_complex_interaction(config, dropout)
            self.complex_to_hidden = make_structure_fusion(
                config,
                self.complex_interaction.output_dim,
                decoder_hidden_dims[0],
                float(config.get("complex_fusion_init_std", 1e-3)),
            )
        if self.use_structure_query:
            query_heads = int(config.get("structure_query_heads", 8))
            query_dropout = float(config.get("structure_query_dropout", dropout))
            query_gate = float(config.get("structure_query_gate_init", 0.0))
            self.structure_type_embedding: Optional[nn.Embedding] = (
                nn.Embedding(2, graphormer_hidden_dim)
                if self.protein_structure_encoder is not None
                or self.ligand_structure_encoder is not None
                else None
            )
            pocket_memory_dim, ligand_memory_dim = self._structure_node_dims()
            self.pocket_to_query: Optional[nn.Linear] = (
                nn.Linear(pocket_memory_dim, graphormer_hidden_dim)
                if self.protein_structure_encoder is not None
                else None
            )
            self.ligand_to_query: Optional[nn.Linear] = (
                nn.Linear(ligand_memory_dim, graphormer_hidden_dim)
                if self.ligand_structure_encoder is not None
                else None
            )
            query_layers = int(config.get("structure_query_layers", 1))
            query_ffn = bool(config.get("structure_query_ffn", False))
            self.protein_structure_query: Optional[nn.Module] = make_structure_query(
                graphormer_hidden_dim,
                query_heads,
                query_dropout,
                query_gate,
                query_layers,
                query_ffn,
            )
            self.molecule_structure_query: Optional[nn.Module] = make_structure_query(
                graphormer_hidden_dim,
                query_heads,
                query_dropout,
                query_gate,
                query_layers,
                query_ffn,
            )
        else:
            self.structure_type_embedding = None
            self.pocket_to_query = None
            self.ligand_to_query = None
            self.protein_structure_query = None
            self.molecule_structure_query = None
        self.decoder_fc2 = nn.Linear(decoder_hidden_dims[0], decoder_hidden_dims[1])
        self.decoder_fc3 = nn.Linear(decoder_hidden_dims[1], decoder_hidden_dims[2])
        output_dim = self.num_classes if self.task == "classification" else 1
        self.head = nn.Linear(decoder_hidden_dims[2], output_dim)
        self.decoder_dropout = nn.Dropout(dropout)
        self.decoder_activation = nn.LeakyReLU()
        if self.use_global_semantic_anchor:
            self.global_semantic_anchor = GlobalSemanticAnchor(
                protein_input_dim=protein_dim,
                molecule_input_dim=molecule_dim,
                semantic_dim=int(config.get("global_semantic_dim", 256)),
                pair_hidden_dim=int(config.get("global_semantic_pair_hidden_dim", 512)),
                decoder_hidden_dim=decoder_hidden_dims[0],
                dropout=float(config.get("global_semantic_dropout", dropout)),
                gate_init=float(config.get("global_semantic_gate_init", 0.25)),
            )

    def forward(
        self,
        protein_embeddings: torch.Tensor,
        protein_mask: torch.Tensor,
        molecule_embeddings: torch.Tensor,
        molecule_mask: torch.Tensor,
        return_attention: bool = False,
        molecule_atom_features: Optional[torch.Tensor] = None,
        molecule_edge_index: Optional[torch.Tensor] = None,
        molecule_edge_attr: Optional[torch.Tensor] = None,
        graphormer_atom_type: Optional[torch.Tensor] = None,
        graphormer_degree: Optional[torch.Tensor] = None,
        graphormer_spatial: Optional[torch.Tensor] = None,
        graphormer_path_bonds: Optional[torch.Tensor] = None,
        protein_structure_residue_type: Optional[torch.Tensor] = None,
        protein_structure_node_s: Optional[torch.Tensor] = None,
        protein_structure_seq_emb: Optional[torch.Tensor] = None,
        protein_structure_edge_index: Optional[torch.Tensor] = None,
        protein_structure_edge_s: Optional[torch.Tensor] = None,
        protein_structure_batch: Optional[torch.Tensor] = None,
        protein_structure_sample_index: Optional[torch.Tensor] = None,
        protein_structure_available: Optional[torch.Tensor] = None,
        ligand_structure_node_s: Optional[torch.Tensor] = None,
        ligand_structure_node_v: Optional[torch.Tensor] = None,
        ligand_structure_edge_index: Optional[torch.Tensor] = None,
        ligand_structure_edge_s: Optional[torch.Tensor] = None,
        ligand_structure_edge_v: Optional[torch.Tensor] = None,
        ligand_structure_batch: Optional[torch.Tensor] = None,
        ligand_structure_sample_index: Optional[torch.Tensor] = None,
        ligand_structure_available: Optional[torch.Tensor] = None,
        protein_structure_coordinates: Optional[torch.Tensor] = None,
        ligand_structure_coordinates: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        self._validate_inputs(
            protein_embeddings,
            protein_mask,
            molecule_embeddings,
            molecule_mask,
            molecule_atom_features,
            molecule_edge_index,
            molecule_edge_attr,
            graphormer_atom_type,
            graphormer_degree,
            graphormer_spatial,
            graphormer_path_bonds,
        )
        self._validate_structure_inputs(
            batch_size=protein_embeddings.shape[0],
            residue_type=protein_structure_residue_type,
            node_s=protein_structure_node_s,
            seq_emb=protein_structure_seq_emb,
            edge_index=protein_structure_edge_index,
            edge_s=protein_structure_edge_s,
            graph_batch=protein_structure_batch,
            sample_index=protein_structure_sample_index,
            available=protein_structure_available,
        )
        self._validate_coordinates(
            "protein_structure",
            protein_structure_coordinates,
            protein_structure_residue_type,
        )
        self._validate_ligand_structure_inputs(
            batch_size=protein_embeddings.shape[0],
            node_s=ligand_structure_node_s,
            node_v=ligand_structure_node_v,
            edge_index=ligand_structure_edge_index,
            edge_s=ligand_structure_edge_s,
            edge_v=ligand_structure_edge_v,
            graph_batch=ligand_structure_batch,
            sample_index=ligand_structure_sample_index,
            available=ligand_structure_available,
        )
        self._validate_coordinates(
            "ligand_structure", ligand_structure_coordinates, ligand_structure_node_s
        )
        if self.use_kdbnet_protein_structure and protein_structure_available is None:
            protein_structure_available = torch.zeros(
                protein_embeddings.shape[0],
                dtype=torch.bool,
                device=protein_embeddings.device,
            )
        if self.use_kdbnet_ligand_structure and ligand_structure_available is None:
            ligand_structure_available = torch.zeros(
                protein_embeddings.shape[0],
                dtype=torch.bool,
                device=protein_embeddings.device,
            )
        protein_args = (
            protein_structure_residue_type,
            protein_structure_node_s,
            protein_structure_seq_emb,
            protein_structure_edge_index,
            protein_structure_edge_s,
            protein_structure_batch,
            protein_structure_sample_index,
        )
        ligand_args = (
            ligand_structure_node_s,
            ligand_structure_node_v,
            ligand_structure_edge_index,
            ligand_structure_edge_s,
            ligand_structure_edge_v,
            ligand_structure_batch,
            ligand_structure_sample_index,
        )
        encoded: Optional[Dict[str, Any]] = None
        if not self.use_sequence_branches:
            like = protein_embeddings.new_zeros(
                (protein_embeddings.shape[0], 1), dtype=torch.float32
            )
            if self.protein_structure_encoder is not None and (
                protein_structure_available is None
                or not bool(protein_structure_available.all())
            ):
                raise ValueError(
                    "The structure-only model needs a pocket graph for every sample"
                )
            if self.ligand_structure_encoder is not None and (
                ligand_structure_available is None
                or not bool(ligand_structure_available.all())
            ):
                raise ValueError(
                    "The structure-only model needs a ligand graph for every sample"
                )
            encoded = self._encode_structures(
                like,
                False,
                protein_args,
                ligand_args,
                protein_structure_coordinates,
                ligand_structure_coordinates,
            )
            structure_vectors: Dict[str, torch.Tensor] = {}
            if encoded["protein_vector"] is not None:
                structure_vectors["protein_structure_vector"] = encoded[
                    "protein_vector"
                ]
            if encoded["ligand_vector"] is not None:
                structure_vectors["ligand_structure_vector"] = encoded["ligand_vector"]
            if encoded["complex_vector"] is not None:
                structure_vectors["complex_vector"] = encoded["complex_vector"]
            fused_vector = torch.cat(
                [vector.float() for vector in structure_vectors.values()], dim=1
            )
            output = self._decode(self.decoder_fc1(fused_vector))
            if return_attention:
                output.update(structure_vectors)
                output["fused_vector"] = fused_vector
            return output
        protein_structure_vector: Optional[torch.Tensor] = None
        ligand_structure_vector: Optional[torch.Tensor] = None
        molecule_sde_vector = masked_mean_pool(molecule_embeddings, molecule_mask)
        molecule_cnn_vector = self.molecule_cnn(molecule_sde_vector)

        molecule_graph_tokens: Optional[torch.Tensor] = None
        molecule_graph_vector: Optional[torch.Tensor] = None
        protein_vector: torch.Tensor
        protein_attention: torch.Tensor
        interaction_protein_gate: Optional[torch.Tensor] = None
        interaction_molecule_gate: Optional[torch.Tensor] = None
        interaction_protein_mask: Optional[torch.Tensor] = None
        light_protein_attention: Optional[torch.Tensor] = None

        if self.graphormer_molecule_encoder is not None:
            assert graphormer_atom_type is not None
            assert graphormer_degree is not None
            assert graphormer_spatial is not None
            assert graphormer_path_bonds is not None
            assert self.graphormer_protein_encoder is not None
            assert self.graphormer_protein_readout is not None
            assert self.graphormer_interaction_attention is not None
            assert self.molecule_graph_readout is not None
            molecule_graph_tokens = self.graphormer_molecule_encoder(
                graphormer_atom_type,
                graphormer_degree,
                graphormer_spatial,
                graphormer_path_bonds,
                molecule_mask,
            )
            protein_tokens, interaction_protein_mask, light_protein_attention = (
                self.graphormer_protein_encoder(protein_embeddings, protein_mask)
            )
            (
                molecule_graph_tokens,
                protein_tokens,
                interaction_molecule_gate,
                interaction_protein_gate,
            ) = self.graphormer_interaction_attention(
                molecule_graph_tokens,
                molecule_mask,
                protein_tokens,
                interaction_protein_mask,
            )
            if self.use_structure_query:
                assert self.protein_structure_query is not None
                assert self.molecule_structure_query is not None
                encoded = self._encode_structures(
                    protein_tokens,
                    True,
                    protein_args,
                    ligand_args,
                    protein_structure_coordinates,
                    ligand_structure_coordinates,
                )
                protein_structure_vector = encoded["protein_vector"]
                ligand_structure_vector = encoded["ligand_vector"]
                memory, memory_mask = self._structure_memory(
                    protein_tokens.shape[0],
                    encoded["protein_nodes"],
                    encoded["protein_node_sample"],
                    encoded["ligand_nodes"],
                    encoded["ligand_node_sample"],
                )
                protein_tokens = self.protein_structure_query(
                    protein_tokens, interaction_protein_mask, memory, memory_mask
                )
                molecule_graph_tokens = self.molecule_structure_query(
                    molecule_graph_tokens, molecule_mask, memory, memory_mask
                )
            protein_vector = self.graphormer_protein_readout(
                masked_max_pool(protein_tokens, interaction_protein_mask)
            )
            protein_attention = (
                light_protein_attention
                if light_protein_attention is not None
                else interaction_protein_gate.mean(dim=-1)
            )
            molecule_graph_vector = self.molecule_graph_readout(
                molecule_graph_tokens, molecule_mask
            )
        else:
            assert self.protein_encoder is not None
            protein_vector, protein_attention = self.protein_encoder(
                protein_embeddings, protein_mask
            )

        if self.molecule_graph_encoder is not None:
            assert molecule_atom_features is not None
            assert molecule_edge_index is not None
            assert molecule_edge_attr is not None
            assert self.molecule_graph_readout is not None
            molecule_graph_tokens = self.molecule_graph_encoder(
                molecule_atom_features,
                molecule_edge_index,
                molecule_edge_attr,
                molecule_mask,
            )
        branch_vectors = [protein_vector, molecule_cnn_vector]
        if molecule_graph_tokens is not None and molecule_graph_vector is None:
            assert self.molecule_graph_readout is not None
            molecule_graph_vector = self.molecule_graph_readout(
                molecule_graph_tokens, molecule_mask
            )
        if molecule_graph_vector is not None:
            branch_vectors.append(molecule_graph_vector)

        protein_pool_vector: Optional[torch.Tensor] = None
        molecule_pool_vector: Optional[torch.Tensor] = None
        if self.use_direct_pooling or self.use_protein_pooling:
            assert self.protein_pool_shortcut is not None
            protein_pool_vector = self.protein_pool_shortcut(
                masked_mean_pool(protein_embeddings, protein_mask)
            )
            branch_vectors.append(protein_pool_vector)
        if self.use_direct_pooling:
            assert self.molecule_pool_shortcut is not None
            molecule_pool_vector = self.molecule_pool_shortcut(
                masked_max_pool(molecule_embeddings, molecule_mask)
            )
            branch_vectors.append(molecule_pool_vector)

        sum_product_vectors: Optional[Dict[str, torch.Tensor]] = None
        if self.sum_product_fusion is not None:
            assert molecule_graph_vector is not None
            sum_product_vectors = self.sum_product_fusion(
                protein_vector,
                molecule_cnn_vector,
                molecule_graph_vector,
            )
            branch_vectors.extend(
                (
                    sum_product_vectors["sum_vector"],
                    sum_product_vectors["protein_cnn_product"],
                    sum_product_vectors["protein_graph_product"],
                    sum_product_vectors["cnn_graph_product"],
                )
            )

        pair_interaction_vector: Optional[torch.Tensor] = None
        pair_interaction_map: Optional[torch.Tensor] = None
        pair_protein_attention: Optional[torch.Tensor] = None
        pair_molecule_attention: Optional[torch.Tensor] = None
        pair_interaction_gate: Optional[torch.Tensor] = None
        if self.pair_interaction is not None:
            (
                pair_interaction_vector,
                pair_interaction_map,
                pair_protein_attention,
                pair_molecule_attention,
                pair_interaction_gate,
            ) = self.pair_interaction(
                protein_embeddings,
                protein_mask,
                molecule_embeddings,
                molecule_mask,
            )
            branch_vectors.append(pair_interaction_vector)

        availability_features: Optional[torch.Tensor] = None
        if self.use_structure_availability_features:
            missing = torch.zeros(
                protein_embeddings.shape[0],
                dtype=torch.bool,
                device=protein_embeddings.device,
            )
            availability_features = torch.stack(
                (
                    protein_structure_available
                    if protein_structure_available is not None
                    else missing,
                    ligand_structure_available
                    if ligand_structure_available is not None
                    else missing,
                ),
                dim=-1,
            ).to(branch_vectors[0].dtype)
            branch_vectors.append(availability_features)
        fused_vector = torch.cat(branch_vectors, dim=1)
        if encoded is None and (
            self.protein_structure_encoder is not None
            or self.ligand_structure_encoder is not None
        ):
            encoded = self._encode_structures(
                fused_vector,
                False,
                protein_args,
                ligand_args,
                protein_structure_coordinates,
                ligand_structure_coordinates,
            )
            protein_structure_vector = encoded["protein_vector"]
            ligand_structure_vector = encoded["ligand_vector"]

        protein_structure_hidden_delta: Optional[torch.Tensor] = None
        if self.protein_structure_encoder is not None:
            assert self.protein_structure_to_hidden is not None
            assert protein_structure_vector is not None
            protein_structure_hidden_delta = self.protein_structure_to_hidden(
                protein_structure_vector
            )
            if protein_structure_available is not None:
                protein_structure_hidden_delta = (
                    protein_structure_hidden_delta
                    * protein_structure_available.unsqueeze(-1).to(
                        protein_structure_hidden_delta.dtype
                    )
                )

        ligand_structure_hidden_delta: Optional[torch.Tensor] = None
        if self.ligand_structure_encoder is not None:
            assert self.ligand_structure_to_hidden is not None
            assert ligand_structure_vector is not None
            ligand_structure_hidden_delta = self.ligand_structure_to_hidden(
                ligand_structure_vector
            )
            if ligand_structure_available is not None:
                ligand_structure_hidden_delta = (
                    ligand_structure_hidden_delta
                    * ligand_structure_available.unsqueeze(-1).to(
                        ligand_structure_hidden_delta.dtype
                    )
                )

        complex_hidden_delta: Optional[torch.Tensor] = None
        if self.complex_to_hidden is not None:
            assert encoded is not None and encoded["complex_vector"] is not None
            complex_hidden_delta = self.complex_to_hidden(encoded["complex_vector"])
            complex_hidden_delta = complex_hidden_delta * encoded[
                "complex_available"
            ].unsqueeze(-1).to(complex_hidden_delta.dtype)

        base_hidden = self.decoder_fc1(fused_vector)
        semantic_output: Optional[Dict[str, torch.Tensor]] = None
        if self.global_semantic_anchor is not None:
            semantic_output = self.global_semantic_anchor(
                protein_embeddings=protein_embeddings,
                protein_mask=protein_mask,
                molecule_embeddings=molecule_embeddings,
                molecule_mask=molecule_mask,
                base_hidden=base_hidden,
            )

        decoder_first = base_hidden
        if semantic_output is not None:
            decoder_first = decoder_first + semantic_output["delta"]
        if protein_structure_hidden_delta is not None:
            decoder_first = decoder_first + protein_structure_hidden_delta
        if ligand_structure_hidden_delta is not None:
            decoder_first = decoder_first + ligand_structure_hidden_delta
        if complex_hidden_delta is not None:
            decoder_first = decoder_first + complex_hidden_delta
        output = self._decode(decoder_first)

        if return_attention:
            if availability_features is not None:
                output["structure_availability_features"] = availability_features
            if semantic_output is not None:
                output["global_protein_semantic"] = semantic_output["protein_semantic"]
                output["global_molecule_semantic"] = semantic_output[
                    "molecule_semantic"
                ]
                output["decoder_base_hidden"] = base_hidden
                output["global_semantic_gate"] = semantic_output["gate"]
                output["global_semantic_delta"] = semantic_output["delta"]
                output["global_semantic_delta_raw"] = semantic_output["delta_raw"]
            output["protein_attention"] = protein_attention
            output["protein_vector"] = protein_vector
            output["molecule_cnn_vector"] = molecule_cnn_vector
            if molecule_graph_vector is not None:
                output["molecule_graph_vector"] = molecule_graph_vector
            if protein_pool_vector is not None:
                output["protein_pool_vector"] = protein_pool_vector
            if molecule_pool_vector is not None:
                output["molecule_pool_vector"] = molecule_pool_vector
            if sum_product_vectors is not None:
                output.update(
                    {
                        f"sum_product_{key}": value
                        for key, value in sum_product_vectors.items()
                    }
                )
            if pair_interaction_vector is not None:
                assert pair_interaction_map is not None
                assert pair_protein_attention is not None
                assert pair_molecule_attention is not None
                assert pair_interaction_gate is not None
                output["pair_interaction_vector"] = pair_interaction_vector
                output["pair_interaction_map"] = pair_interaction_map
                output["pair_protein_attention"] = pair_protein_attention
                output["pair_molecule_attention"] = pair_molecule_attention
                output["pair_interaction_gate"] = pair_interaction_gate
            if interaction_protein_gate is not None:
                assert interaction_protein_gate is not None
                assert interaction_molecule_gate is not None
                assert interaction_protein_mask is not None
                output["interaction_protein_attention"] = interaction_protein_gate.mean(
                    dim=-1
                )
                output["interaction_molecule_attention"] = (
                    interaction_molecule_gate.mean(dim=-1)
                )
                output["interaction_protein_gate"] = interaction_protein_gate
                output["interaction_molecule_gate"] = interaction_molecule_gate
                output["interaction_protein_mask"] = interaction_protein_mask
            if light_protein_attention is not None:
                output["light_protein_attention"] = light_protein_attention
            if protein_structure_vector is not None:
                assert protein_structure_available is not None
                output["protein_structure_vector"] = protein_structure_vector
                if protein_structure_hidden_delta is not None:
                    output["protein_structure_hidden_delta"] = (
                        protein_structure_hidden_delta
                    )
                output["protein_structure_available"] = protein_structure_available
            if ligand_structure_vector is not None:
                assert ligand_structure_available is not None
                output["ligand_structure_vector"] = ligand_structure_vector
                if ligand_structure_hidden_delta is not None:
                    output["ligand_structure_hidden_delta"] = (
                        ligand_structure_hidden_delta
                    )
                output["ligand_structure_available"] = ligand_structure_available
            if complex_hidden_delta is not None:
                assert encoded is not None
                output["complex_vector"] = encoded["complex_vector"]
                output["complex_hidden_delta"] = complex_hidden_delta
                output["complex_available"] = encoded["complex_available"]
            output["fused_vector"] = fused_vector
        return output

    def _decode(self, decoder_first: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self.decoder_dropout(self.decoder_activation(decoder_first))
        hidden = self.decoder_dropout(self.decoder_activation(self.decoder_fc2(hidden)))
        hidden = self.decoder_activation(self.decoder_fc3(hidden))
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            raw_output = self.head(hidden.float())
        if self.task == "classification":
            alpha = F.softplus(raw_output) + 1.0
            strength = alpha.sum(dim=-1, keepdim=True)
            return {
                "alpha": alpha,
                "probabilities": alpha / strength,
                "uncertainty": self.num_classes / strength.squeeze(-1),
                "prediction": alpha.argmax(dim=-1),
            }
        return {"prediction": raw_output[:, 0]}

    def _make_protein_structure_encoder(
        self, config: Mapping[str, Any], protein_dim: int
    ) -> KDBNetProteinStructureEncoder:
        return KDBNetProteinStructureEncoder(
            pretrained_dim=int(
                config.get("protein_structure_embedding_dim", protein_dim)
            ),
            residue_embedding_dim=int(
                config.get("protein_structure_residue_embedding_dim", 20)
            ),
            node_scalar_dim=int(config.get("protein_structure_node_scalar_dim", 6)),
            edge_scalar_dim=int(config.get("protein_structure_edge_scalar_dim", 39)),
            hidden_dims=config.get("protein_structure_hidden_dims", (128, 256, 256)),
        )

    def _make_complex_interaction(
        self, config: Mapping[str, Any], dropout: float
    ) -> ComplexInteraction:
        assert self.protein_structure_encoder is not None
        assert self.ligand_structure_encoder is not None
        return ComplexInteraction(
            pocket_dim=self.protein_structure_encoder.output_dim,
            ligand_dim=self.ligand_structure_encoder.output_dim,
            dim=int(config.get("complex_interaction_dim", 128)),
            heads=int(config.get("complex_interaction_heads", 8)),
            layers=int(config.get("complex_interaction_layers", 2)),
            num_rbf=int(config.get("complex_interaction_rbf", 16)),
            max_distance=float(config.get("complex_interaction_max_distance", 12.0)),
            dropout=float(config.get("complex_interaction_dropout", dropout)),
        )

    def _structure_node_dims(self) -> Tuple[int, int]:
        if self.complex_interaction is not None:
            return self.complex_interaction.dim, self.complex_interaction.dim
        return (
            self.protein_structure_encoder.output_dim
            if self.protein_structure_encoder
            else 0,
            self.ligand_structure_encoder.output_dim
            if self.ligand_structure_encoder
            else 0,
        )

    def _encode_structures(
        self,
        like: torch.Tensor,
        need_nodes: bool,
        protein_args: Sequence[Optional[torch.Tensor]],
        ligand_args: Sequence[Optional[torch.Tensor]],
        protein_coordinates: Optional[torch.Tensor],
        ligand_coordinates: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "protein_vector": None,
            "protein_nodes": None,
            "protein_node_sample": None,
            "ligand_vector": None,
            "ligand_nodes": None,
            "ligand_node_sample": None,
            "complex_vector": None,
            "complex_available": None,
        }
        want_nodes = need_nodes or self.complex_interaction is not None
        if self.protein_structure_encoder is not None:
            (
                result["protein_vector"],
                result["protein_nodes"],
                result["protein_node_sample"],
            ) = self._encode_protein_structure(
                like, *protein_args, need_nodes=want_nodes
            )
        if self.ligand_structure_encoder is not None:
            (
                result["ligand_vector"],
                result["ligand_nodes"],
                result["ligand_node_sample"],
            ) = self._encode_ligand_structure(like, *ligand_args)
        if self.complex_interaction is not None:
            batch_size = int(like.shape[0])
            empty_index = torch.zeros((0,), dtype=torch.long, device=like.device)
            pocket_nodes = result["protein_nodes"]
            if pocket_nodes is None:
                pocket_nodes = like.new_zeros(
                    (0, self.protein_structure_encoder.output_dim)
                )
            ligand_nodes = result["ligand_nodes"]
            if ligand_nodes is None:
                ligand_nodes = like.new_zeros(
                    (0, self.ligand_structure_encoder.output_dim)
                )
            pocket_sample = result["protein_node_sample"]
            ligand_sample = result["ligand_node_sample"]
            pocket_out, ligand_out, complex_vector, both = self.complex_interaction(
                batch_size,
                pocket_nodes,
                pocket_sample if pocket_sample is not None else empty_index,
                protein_coordinates
                if protein_coordinates is not None
                else like.new_zeros((0, 3)),
                ligand_nodes,
                ligand_sample if ligand_sample is not None else empty_index,
                ligand_coordinates
                if ligand_coordinates is not None
                else like.new_zeros((0, 3)),
            )
            result.update(
                {
                    "protein_nodes": pocket_out,
                    "protein_node_sample": pocket_sample
                    if pocket_sample is not None
                    else empty_index,
                    "ligand_nodes": ligand_out,
                    "ligand_node_sample": ligand_sample
                    if ligand_sample is not None
                    else empty_index,
                    "complex_vector": complex_vector,
                    "complex_available": both,
                }
            )
        return result

    def _make_ligand_structure_encoder(
        self, config: Mapping[str, Any]
    ) -> KDBNetLigandStructureEncoder:
        return KDBNetLigandStructureEncoder(
            node_in_dims=config.get("ligand_structure_node_in_dims", (66, 1)),
            node_hidden_dims=config.get("ligand_structure_node_hidden_dims", (128, 64)),
            edge_in_dims=config.get("ligand_structure_edge_in_dims", (16, 1)),
            edge_hidden_dims=config.get("ligand_structure_edge_hidden_dims", (32, 1)),
            num_layers=int(config.get("ligand_structure_layers", 3)),
            dropout=float(config.get("ligand_structure_dropout", 0.1)),
        )

    def _build_structure_only(
        self,
        config: Mapping[str, Any],
        protein_dim: int,
        decoder_hidden_dims: Sequence[int],
        dropout: float,
    ) -> None:
        sequence_flags = [
            name
            for name in (
                "use_molecule_2d_graph",
                "use_graphormer_strict_attention",
                "use_direct_pooling",
                "use_protein_pooling",
                "use_structure_availability_features",
                "use_pair_interaction",
                "use_sum_product_fusion",
                "use_structure_query",
            )
            if getattr(self, name)
        ]
        if sequence_flags:
            raise ValueError(
                "model.use_sequence_branches=false needs "
                + ", ".join(sequence_flags)
                + " set to false"
            )
        if not (self.use_kdbnet_protein_structure or self.use_kdbnet_ligand_structure):
            raise ValueError(
                "model.use_sequence_branches=false needs the protein and/or ligand "
                "structure branch"
            )
        for name in (
            "protein_encoder",
            "graphormer_protein_encoder",
            "graphormer_protein_readout",
            "molecule_cnn",
            "protein_pool_shortcut",
            "molecule_pool_shortcut",
            "molecule_graph_encoder",
            "graphormer_molecule_encoder",
            "molecule_graph_readout",
            "graphormer_interaction_attention",
            "sum_product_fusion",
            "pair_interaction",
            "protein_structure_to_hidden",
            "ligand_structure_to_hidden",
            "structure_type_embedding",
            "pocket_to_query",
            "ligand_to_query",
            "protein_structure_query",
            "molecule_structure_query",
            "complex_to_hidden",
        ):
            setattr(self, name, None)
        self.protein_structure_encoder = (
            self._make_protein_structure_encoder(config, protein_dim)
            if self.use_kdbnet_protein_structure
            else None
        )
        self.ligand_structure_encoder = (
            self._make_ligand_structure_encoder(config)
            if self.use_kdbnet_ligand_structure
            else None
        )
        decoder_input_dim = sum(
            encoder.output_dim
            for encoder in (
                self.protein_structure_encoder,
                self.ligand_structure_encoder,
            )
            if encoder is not None
        )
        self.complex_interaction = (
            self._make_complex_interaction(config, dropout)
            if self.use_complex_interaction
            else None
        )
        if self.complex_interaction is not None:
            decoder_input_dim += self.complex_interaction.output_dim
        self.decoder_fc1 = nn.Linear(decoder_input_dim, decoder_hidden_dims[0])
        self.decoder_fc2 = nn.Linear(decoder_hidden_dims[0], decoder_hidden_dims[1])
        self.decoder_fc3 = nn.Linear(decoder_hidden_dims[1], decoder_hidden_dims[2])
        output_dim = self.num_classes if self.task == "classification" else 1
        self.head = nn.Linear(decoder_hidden_dims[2], output_dim)
        self.decoder_dropout = nn.Dropout(dropout)
        self.decoder_activation = nn.LeakyReLU()

    def _encode_protein_structure(
        self,
        like: torch.Tensor,
        residue_type: Optional[torch.Tensor],
        node_s: Optional[torch.Tensor],
        seq_emb: Optional[torch.Tensor],
        edge_index: Optional[torch.Tensor],
        edge_s: Optional[torch.Tensor],
        graph_batch: Optional[torch.Tensor],
        sample_index: Optional[torch.Tensor],
        need_nodes: bool,
    ):
        assert self.protein_structure_encoder is not None
        vector = like.new_zeros(
            (like.shape[0], self.protein_structure_encoder.output_dim)
        )
        nodes = node_sample = None
        if sample_index is not None and sample_index.numel():
            assert (
                residue_type is not None and node_s is not None and seq_emb is not None
            )
            assert (
                edge_index is not None
                and edge_s is not None
                and graph_batch is not None
            )
            encoded = self.protein_structure_encoder(
                residue_type,
                node_s,
                seq_emb,
                edge_index,
                edge_s,
                graph_batch,
                graph_count=int(sample_index.shape[0]),
                return_nodes=need_nodes,
            )
            if need_nodes:
                encoded, nodes = encoded
                node_sample = sample_index[graph_batch]
            vector.index_copy_(0, sample_index, encoded.to(dtype=vector.dtype))
        return vector, nodes, node_sample

    def _encode_ligand_structure(
        self,
        like: torch.Tensor,
        node_s: Optional[torch.Tensor],
        node_v: Optional[torch.Tensor],
        edge_index: Optional[torch.Tensor],
        edge_s: Optional[torch.Tensor],
        edge_v: Optional[torch.Tensor],
        graph_batch: Optional[torch.Tensor],
        sample_index: Optional[torch.Tensor],
    ):
        assert self.ligand_structure_encoder is not None
        vector = torch.zeros(
            (like.shape[0], self.ligand_structure_encoder.output_dim),
            dtype=torch.float32,
            device=like.device,
        )
        nodes = node_sample = None
        if sample_index is not None and sample_index.numel():
            assert node_s is not None and node_v is not None and edge_index is not None
            assert edge_s is not None and edge_v is not None and graph_batch is not None
            pooled, nodes = self.ligand_structure_encoder(
                node_s,
                node_v,
                edge_index,
                edge_s,
                edge_v,
                graph_batch,
                graph_count=int(sample_index.shape[0]),
            )
            vector.index_copy_(0, sample_index, pooled.float())
            node_sample = sample_index[graph_batch]
        return vector, nodes, node_sample

    def _structure_memory(
        self,
        batch_size: int,
        protein_nodes: Optional[torch.Tensor],
        protein_node_sample: Optional[torch.Tensor],
        ligand_nodes: Optional[torch.Tensor],
        ligand_node_sample: Optional[torch.Tensor],
    ):
        features, samples, kinds = [], [], []
        if protein_nodes is not None and protein_nodes.shape[0]:
            assert self.pocket_to_query is not None and protein_node_sample is not None
            features.append((self.pocket_to_query, protein_nodes))
            samples.append(protein_node_sample)
            kinds.append(torch.zeros_like(protein_node_sample))
        if ligand_nodes is not None and ligand_nodes.shape[0]:
            assert self.ligand_to_query is not None and ligand_node_sample is not None
            features.append((self.ligand_to_query, ligand_nodes))
            samples.append(ligand_node_sample)
            kinds.append(torch.ones_like(ligand_node_sample))
        if not features:
            return None, None
        assert self.structure_type_embedding is not None
        device = samples[0].device
        with torch.autocast(device_type=device.type, enabled=False):
            kind = torch.cat(kinds)
            sample = torch.cat(samples)
            feature = torch.cat([layer(nodes.float()) for layer, nodes in features])
            feature = feature + self.structure_type_embedding(kind)
            order = torch.argsort(sample * 2 + kind, stable=True)
            feature, sample = feature[order], sample[order]
            counts = torch.bincount(sample, minlength=batch_size)
            starts = torch.cumsum(counts, dim=0) - counts
            position = torch.arange(sample.shape[0], device=device) - starts[sample]
            width = int(counts.max().item())
            memory = feature.new_zeros((batch_size, width, feature.shape[-1]))
            mask = torch.zeros((batch_size, width), dtype=torch.bool, device=device)
            memory[sample, position] = feature
            mask[sample, position] = True
        return memory, mask

    def _validate_coordinates(
        self,
        prefix: str,
        coordinates: Optional[torch.Tensor],
        nodes: Optional[torch.Tensor],
    ) -> None:
        if coordinates is None:
            if self.use_complex_interaction and nodes is not None:
                raise ValueError(
                    f"model.use_complex_interaction needs {prefix}_coordinates "
                    "(data.load_structure_coordinates=true)"
                )
            return
        if nodes is None:
            raise ValueError(f"{prefix}_coordinates were supplied without graph nodes")
        if (
            coordinates.shape != (int(nodes.shape[0]), 3)
            or not coordinates.dtype.is_floating_point
        ):
            raise ValueError(f"{prefix}_coordinates must be float [nodes, 3]")
        if not torch.isfinite(coordinates).all():
            raise ValueError(f"{prefix}_coordinates contain non-finite values")

    def _validate_ligand_structure_inputs(
        self,
        *,
        batch_size: int,
        node_s: Optional[torch.Tensor],
        node_v: Optional[torch.Tensor],
        edge_index: Optional[torch.Tensor],
        edge_s: Optional[torch.Tensor],
        edge_v: Optional[torch.Tensor],
        graph_batch: Optional[torch.Tensor],
        sample_index: Optional[torch.Tensor],
        available: Optional[torch.Tensor],
    ) -> None:
        graph_values = (
            node_s,
            node_v,
            edge_index,
            edge_s,
            edge_v,
            graph_batch,
            sample_index,
        )
        if not self.use_kdbnet_ligand_structure:
            if available is not None or any(
                value is not None for value in graph_values
            ):
                raise ValueError(
                    "Ligand structure tensors were supplied while "
                    "use_kdbnet_ligand_structure=false"
                )
            return
        if available is None and all(value is None for value in graph_values):
            return
        if (
            available is None
            or available.shape != (batch_size,)
            or available.dtype != torch.bool
        ):
            raise ValueError(
                "The KDBNet ligand branch requires boolean ligand_structure_available [batch]"
            )
        present = int(available.sum().item())
        if present == 0:
            if any(value is not None for value in graph_values):
                raise ValueError(
                    "An all-missing ligand structure batch contains graph tensors"
                )
            return
        if any(value is None for value in graph_values):
            raise ValueError("One or more KDBNet ligand structure tensors are missing")
        assert node_s is not None and node_v is not None and edge_index is not None
        assert edge_s is not None and edge_v is not None
        assert graph_batch is not None and sample_index is not None
        encoder = self.ligand_structure_encoder
        assert encoder is not None
        nodes = int(node_s.shape[0])
        if nodes == 0 or node_s.shape != (nodes, encoder.node_scalar_dim):
            raise ValueError("ligand_structure_node_s has the wrong shape")
        if node_v.shape != (nodes, encoder.node_vector_dim, 3):
            raise ValueError("ligand_structure_node_v has the wrong shape")
        if graph_batch.shape != (nodes,) or graph_batch.dtype != torch.long:
            raise ValueError("ligand_structure_batch must be torch.long [nodes]")
        if (
            edge_index.ndim != 2
            or edge_index.shape[0] != 2
            or edge_index.dtype != torch.long
        ):
            raise ValueError(
                "ligand_structure_edge_index must be torch.long [2, edges]"
            )
        edges = int(edge_index.shape[1])
        if edge_s.shape != (edges, encoder.edge_scalar_dim):
            raise ValueError("ligand_structure_edge_s has the wrong shape")
        if edge_v.shape != (edges, encoder.edge_vector_dim, 3):
            raise ValueError("ligand_structure_edge_v has the wrong shape")
        if sample_index.shape != (present,) or sample_index.dtype != torch.long:
            raise ValueError(
                "ligand_structure_sample_index must contain one index per available graph"
            )
        if not torch.equal(
            sample_index, torch.nonzero(available, as_tuple=False).flatten()
        ):
            raise ValueError(
                "ligand_structure_sample_index must match the availability mask in batch order"
            )
        if int(graph_batch.min()) < 0 or int(graph_batch.max()) >= present:
            raise ValueError("ligand_structure_batch refers to a missing graph")
        if edges and (int(edge_index.min()) < 0 or int(edge_index.max()) >= nodes):
            raise ValueError("ligand_structure_edge_index refers to a missing node")

    def _validate_structure_inputs(
        self,
        *,
        batch_size: int,
        residue_type: Optional[torch.Tensor],
        node_s: Optional[torch.Tensor],
        seq_emb: Optional[torch.Tensor],
        edge_index: Optional[torch.Tensor],
        edge_s: Optional[torch.Tensor],
        graph_batch: Optional[torch.Tensor],
        sample_index: Optional[torch.Tensor],
        available: Optional[torch.Tensor],
    ) -> None:
        graph_values = (
            residue_type,
            node_s,
            seq_emb,
            edge_index,
            edge_s,
            graph_batch,
            sample_index,
        )
        if not self.use_kdbnet_protein_structure:
            if available is not None or any(
                value is not None for value in graph_values
            ):
                raise ValueError(
                    "Protein structure tensors were supplied while "
                    "use_kdbnet_protein_structure=false"
                )
            return
        if available is None and all(value is None for value in graph_values):
            return
        if (
            available is None
            or available.shape != (batch_size,)
            or available.dtype != torch.bool
        ):
            raise ValueError(
                "The KDBNet structure branch requires boolean "
                "protein_structure_available [batch]"
            )
        present = int(available.sum().item())
        if present == 0:
            if any(value is not None for value in graph_values):
                raise ValueError(
                    "An all-missing structure batch contains graph tensors"
                )
            return
        if any(value is None for value in graph_values):
            raise ValueError("One or more KDBNet protein structure tensors are missing")
        assert residue_type is not None
        assert node_s is not None
        assert seq_emb is not None
        assert edge_index is not None
        assert edge_s is not None
        assert graph_batch is not None
        assert sample_index is not None
        nodes = int(residue_type.shape[0])
        if residue_type.ndim != 1 or residue_type.dtype != torch.long or nodes == 0:
            raise ValueError(
                "protein_structure_residue_type must be non-empty torch.long [nodes]"
            )
        assert self.protein_structure_encoder is not None
        if node_s.shape != (nodes, self.protein_structure_encoder.node_scalar_dim):
            raise ValueError("protein_structure_node_s has the wrong node scalar width")
        if seq_emb.shape != (nodes, self.protein_structure_encoder.pretrained_dim):
            raise ValueError(
                "protein_structure_seq_emb has the wrong sequence feature width"
            )
        if graph_batch.shape != (nodes,) or graph_batch.dtype != torch.long:
            raise ValueError("protein_structure_batch must be torch.long [nodes]")
        if (
            edge_index.ndim != 2
            or edge_index.shape[0] != 2
            or edge_index.dtype != torch.long
        ):
            raise ValueError(
                "protein_structure_edge_index must be torch.long [2, edges]"
            )
        if edge_s.shape != (
            edge_index.shape[1],
            self.protein_structure_encoder.edge_scalar_dim,
        ):
            raise ValueError("protein_structure_edge_s has the wrong edge scalar width")
        if sample_index.shape != (present,) or sample_index.dtype != torch.long:
            raise ValueError(
                "protein_structure_sample_index must contain one index per available graph"
            )
        expected_samples = torch.nonzero(available, as_tuple=False).flatten()
        if not torch.equal(sample_index, expected_samples):
            raise ValueError(
                "protein_structure_sample_index must match the availability mask in batch order"
            )
        if graph_batch.numel() and (
            int(graph_batch.min()) < 0 or int(graph_batch.max()) >= present
        ):
            raise ValueError("protein_structure_batch contains an invalid graph index")
        if edge_index.numel() and (
            int(edge_index.min()) < 0 or int(edge_index.max()) >= nodes
        ):
            raise ValueError(
                "protein_structure_edge_index contains an invalid node index"
            )

    def _validate_inputs(
        self,
        protein: torch.Tensor,
        protein_mask: torch.Tensor,
        molecule: torch.Tensor,
        molecule_mask: torch.Tensor,
        molecule_atom_features: Optional[torch.Tensor],
        molecule_edge_index: Optional[torch.Tensor],
        molecule_edge_attr: Optional[torch.Tensor],
        graphormer_atom_type: Optional[torch.Tensor],
        graphormer_degree: Optional[torch.Tensor],
        graphormer_spatial: Optional[torch.Tensor],
        graphormer_path_bonds: Optional[torch.Tensor],
    ) -> None:
        if protein.ndim != 3 or molecule.ndim != 3:
            raise ValueError(
                "Protein and molecule inputs must be rank-3 padded token tensors"
            )
        if protein_mask.shape != protein.shape[:2]:
            raise ValueError("protein_mask shape does not match protein_embeddings")
        if molecule_mask.shape != molecule.shape[:2]:
            raise ValueError("molecule_mask shape does not match molecule_embeddings")
        if protein.shape[0] != molecule.shape[0]:
            raise ValueError("Protein and molecule batch sizes differ")
        if protein_mask.dtype != torch.bool or molecule_mask.dtype != torch.bool:
            raise ValueError("Padding masks must be boolean")
        if not protein_mask.any(dim=1).all() or not molecule_mask.any(dim=1).all():
            raise ValueError(
                "Every protein and molecule must contain at least one token"
            )
        graph_tensors = (
            molecule_atom_features,
            molecule_edge_index,
            molecule_edge_attr,
        )
        if self.use_molecule_2d_graph and any(value is None for value in graph_tensors):
            raise ValueError(
                "The model is configured for molecule 2D graphs, but graph tensors are missing"
            )
        if not self.use_molecule_2d_graph and any(
            value is not None for value in graph_tensors
        ):
            raise ValueError(
                "Molecule graph tensors were supplied while use_molecule_2d_graph is false"
            )
        if not self.use_molecule_2d_graph:
            return

        assert molecule_atom_features is not None
        assert molecule_edge_index is not None
        assert molecule_edge_attr is not None
        if molecule_atom_features.ndim != 3:
            raise ValueError("molecule_atom_features must be [batch, atoms, fields]")
        if molecule_atom_features.shape[:2] != molecule.shape[:2]:
            raise ValueError("Molecule graph batch does not match molecule batch shape")
        if molecule_atom_features.dtype != torch.long:
            raise ValueError(
                "Molecule atom graph features must be integer categorical IDs"
            )
        if molecule_edge_index.ndim != 2 or molecule_edge_index.shape[0] != 2:
            raise ValueError("molecule_edge_index must be [2, edges]")
        if molecule_edge_index.dtype != torch.long:
            raise ValueError("molecule_edge_index must use torch.long indices")
        topology_tensors = (
            graphormer_atom_type,
            graphormer_degree,
            graphormer_spatial,
            graphormer_path_bonds,
        )
        if self.use_graphormer_strict_attention and any(
            value is None for value in topology_tensors
        ):
            raise ValueError(
                "Strict GraphormerDTI attention requires atom type, degree, "
                "spatial-position, and path-bond tensors"
            )
        if not self.use_graphormer_strict_attention and any(
            value is not None for value in topology_tensors
        ):
            raise ValueError(
                "Graphormer topology was supplied while strict attention is false"
            )
        if self.use_graphormer_strict_attention:
            assert graphormer_atom_type is not None
            assert graphormer_degree is not None
            assert graphormer_spatial is not None
            assert graphormer_path_bonds is not None
            batch_atoms = molecule.shape[:2]
            if graphormer_atom_type.shape != batch_atoms:
                raise ValueError("graphormer_atom_type shape does not match molecule")
            if graphormer_degree.shape != batch_atoms:
                raise ValueError("graphormer_degree shape does not match molecule")
            expected_pairs = (*batch_atoms, batch_atoms[1])
            if graphormer_spatial.shape != expected_pairs:
                raise ValueError("graphormer_spatial must be [batch, atoms, atoms]")
            if graphormer_path_bonds.shape != (*expected_pairs, 3):
                raise ValueError(
                    "graphormer_path_bonds must be [batch, atoms, atoms, 3]"
                )
            if any(value.dtype != torch.long for value in topology_tensors):
                raise ValueError("Graphormer topology tensors must use torch.long")
        if molecule_edge_attr.ndim != 2:
            raise ValueError("molecule_edge_attr must be [edges, fields]")
        if molecule_edge_attr.shape[0] != molecule_edge_index.shape[1]:
            raise ValueError("Molecule edge attributes are not aligned to edge_index")
        if molecule_edge_attr.dtype != torch.long:
            raise ValueError(
                "Molecule bond graph features must be integer categorical IDs"
            )
        if molecule_edge_index.numel() and (
            int(molecule_edge_index.min()) < 0
            or int(molecule_edge_index.max()) >= molecule.shape[0] * molecule.shape[1]
        ):
            raise ValueError(
                "molecule_edge_index contains an out-of-range padded-batch index"
            )


LightAttention = UniDTEmbeddingModel
