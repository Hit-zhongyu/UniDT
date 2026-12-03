from __future__ import annotations

import csv
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

PROTEIN_PAYLOAD_KEY = "residue_embeddings"
MOLECULE_PAYLOAD_KEY = "atom_embeddings"


def _resolve_path(path: str | Path, root: Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else root / value


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _normalise_shape(value: Any) -> Optional[Tuple[int, int]]:
    if value in (None, ""):
        return None
    if isinstance(value, str):
        pieces = value.lower().split("x")
        if len(pieces) != 2:
            raise ValueError(f"Invalid tensor shape string: {value!r}")
        return int(pieces[0]), int(pieces[1])
    if isinstance(value, Sequence) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"Invalid tensor shape: {value!r}")


@dataclass(frozen=True)
class FeatureRecord:
    row_index: int
    pair_id: str
    protein_id: str
    molecule_id: str
    metric_group_id: str
    label: float | int
    protein_path: Path
    molecule_path: Path
    protein_shape: Optional[Tuple[int, int]] = None
    molecule_shape: Optional[Tuple[int, int]] = None
    protein_structure_path: Optional[Path] = None
    protein_structure_embedding_path: Optional[Path] = None
    protein_structure_nodes: Optional[int] = None
    ligand_structure_path: Optional[Path] = None
    ligand_structure_nodes: Optional[int] = None


class _TensorCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(0, int(capacity))
        self.values: MutableMapping[str, Any] = OrderedDict()

    def get(self, path: Path) -> Optional[Any]:
        if self.capacity == 0:
            return None
        key = str(path)
        value = self.values.pop(key, None)
        if value is not None:
            self.values[key] = value
        return value

    def put(self, path: Path, value: Any) -> None:
        if self.capacity == 0:
            return
        key = str(path)
        self.values.pop(key, None)
        self.values[key] = value
        while len(self.values) > self.capacity:
            self.values.popitem(last=False)


class EmbeddingPairDataset(Dataset):
    def __init__(self, config: Mapping[str, Any], repo_root: str | Path) -> None:
        super().__init__()
        self.config = dict(config)
        self.repo_root = Path(repo_root).resolve()
        self.task = str(self.config.get("task", "classification")).lower()
        if self.task not in {"classification", "regression"}:
            raise ValueError("data.task must be 'classification' or 'regression'")

        self.protein_dim = int(self.config.get("protein_dim", 1280))
        self.molecule_dim = int(self.config.get("molecule_dim", 300))
        self.load_molecule_2d_graph = bool(
            self.config.get("load_molecule_2d_graph", False)
        )
        self.load_graphormer_topology = bool(
            self.config.get("load_graphormer_topology", False)
        )
        self.load_protein_structure = bool(
            self.config.get("load_protein_structure", False)
        )
        self.load_ligand_structure = bool(
            self.config.get("load_ligand_structure", False)
        )
        if self.load_graphormer_topology and not self.load_molecule_2d_graph:
            raise ValueError(
                "data.load_graphormer_topology requires "
                "data.load_molecule_2d_graph=true"
            )
        self.molecule_atom_feature_width = int(
            self.config.get("molecule_atom_feature_width", 9)
        )
        self.molecule_bond_feature_width = int(
            self.config.get("molecule_bond_feature_width", 3)
        )
        self.protein_structure_embedding_dim = int(
            self.config.get("protein_structure_embedding_dim", self.protein_dim)
        )
        self.protein_structure_node_scalar_dim = int(
            self.config.get("protein_structure_node_scalar_dim", 6)
        )
        self.protein_structure_edge_scalar_dim = int(
            self.config.get("protein_structure_edge_scalar_dim", 39)
        )
        self.ligand_structure_node_scalar_dim = int(
            self.config.get("ligand_structure_node_scalar_dim", 66)
        )
        self.ligand_structure_node_vector_dim = int(
            self.config.get("ligand_structure_node_vector_dim", 1)
        )
        self.load_structure_coordinates = bool(
            self.config.get("load_structure_coordinates", False)
        )
        self.ligand_structure_edge_scalar_dim = int(
            self.config.get("ligand_structure_edge_scalar_dim", 16)
        )
        self.ligand_structure_edge_vector_dim = int(
            self.config.get("ligand_structure_edge_vector_dim", 1)
        )
        self.max_protein_tokens = self._optional_positive_int(
            self.config.get("max_protein_tokens")
        )
        self.max_molecule_tokens = self._optional_positive_int(
            self.config.get("max_molecule_tokens")
        )
        self.strict = bool(self.config.get("strict", True))
        self.protein_cache = _TensorCache(self.config.get("protein_cache_size", 8))
        self.molecule_cache = _TensorCache(self.config.get("molecule_cache_size", 256))
        self.protein_structure_cache = _TensorCache(
            self.config.get("protein_structure_cache_size", 256)
        )
        self.ligand_structure_cache = _TensorCache(
            self.config.get("ligand_structure_cache_size", 256)
        )
        self._file_existence: Dict[str, bool] = {}

        self.interactions_path = _resolve_path(
            self._required("interactions"), self.repo_root
        )
        if not self.interactions_path.is_file():
            raise FileNotFoundError(
                f"Interaction table not found: {self.interactions_path}"
            )

        self.protein_index = self._load_entity_index("protein_index")
        self.molecule_index = self._load_entity_index("molecule_index")
        self.protein_structure_index = self._load_protein_structure_index()
        self.ligand_structure_index = self._load_ligand_structure_index()
        self.records, self.skipped_rows = self._build_records()
        if not self.records:
            raise ValueError(
                f"No usable interactions found in {self.interactions_path}"
            )

    @staticmethod
    def _optional_positive_int(value: Any) -> Optional[int]:
        if value in (None, "", 0, "0"):
            return None
        parsed = int(value)
        if parsed <= 0:
            raise ValueError(f"Expected a positive integer, got {value!r}")
        return parsed

    def _required(self, key: str) -> Any:
        if key not in self.config or self.config[key] in (None, ""):
            raise ValueError(f"Missing required data config key: {key}")
        return self.config[key]

    def _load_entity_index(
        self, key: str
    ) -> Optional[Dict[str, Tuple[Path, Optional[Tuple[int, int]]]]]:
        configured = self.config.get(key)
        if not configured:
            return None
        index_path = _resolve_path(configured, self.repo_root)
        payload = _read_json(index_path)
        if payload.get("pooled") is True or payload.get("pooling") is True:
            raise ValueError(f"Refusing pooled features from {index_path}")
        items = payload.get("items")
        if not isinstance(items, dict):
            raise ValueError(
                f"Feature index has no object-valued 'items': {index_path}"
            )
        resolved: Dict[str, Tuple[Path, Optional[Tuple[int, int]]]] = {}
        for identifier, entry in items.items():
            if not isinstance(entry, Mapping):
                raise TypeError(f"Feature entry for {identifier!r} is not an object")
            feature_file = entry.get("feature_file", entry.get("file"))
            if not feature_file:
                raise KeyError(f"Feature entry for {identifier!r} has no feature_file")
            resolved[str(identifier)] = (
                _resolve_path(feature_file, self.repo_root),
                _normalise_shape(entry.get("shape")),
            )
        return resolved

    def _load_protein_structure_index(
        self,
    ) -> Optional[Dict[str, Tuple[Path, Path, Optional[int]]]]:
        configured = self.config.get("protein_structure_index")
        if not self.load_protein_structure:
            if configured:
                raise ValueError(
                    "data.protein_structure_index was set while "
                    "data.load_protein_structure=false"
                )
            return None
        if not configured:
            raise ValueError(
                "data.load_protein_structure=true requires data.protein_structure_index"
            )
        index_path = _resolve_path(configured, self.repo_root)
        payload = _read_json(index_path)
        items = payload.get("items")
        if not isinstance(items, dict):
            raise ValueError(
                f"Protein structure index has no object-valued 'items': {index_path}"
            )
        resolved: Dict[str, Tuple[Path, Path, Optional[int]]] = {}
        for identifier, entry in items.items():
            if not isinstance(entry, Mapping):
                raise TypeError(
                    f"Protein structure entry for {identifier!r} is not an object"
                )
            graph_file = entry.get("graph_file")
            embedding_file = entry.get("sequence_feature_file")
            if not graph_file or not embedding_file:
                raise KeyError(
                    f"Protein structure entry for {identifier!r} needs graph_file "
                    "and sequence_feature_file"
                )
            nodes = entry.get("nodes")
            if nodes is not None and int(nodes) <= 0:
                raise ValueError(
                    f"Protein structure entry for {identifier!r} has invalid nodes={nodes}"
                )
            resolved[str(identifier)] = (
                _resolve_path(graph_file, self.repo_root),
                _resolve_path(embedding_file, self.repo_root),
                int(nodes) if nodes is not None else None,
            )
        return resolved

    def _load_ligand_structure_index(
        self,
    ) -> Optional[Dict[str, Tuple[Path, Optional[int]]]]:
        configured = self.config.get("ligand_structure_index")
        if not self.load_ligand_structure:
            if configured:
                raise ValueError(
                    "data.ligand_structure_index was set while "
                    "data.load_ligand_structure=false"
                )
            return None
        if not configured:
            raise ValueError(
                "data.load_ligand_structure=true requires data.ligand_structure_index"
            )
        index_path = _resolve_path(configured, self.repo_root)
        payload = _read_json(index_path)
        items = payload.get("items")
        if not isinstance(items, dict):
            raise ValueError(
                f"Ligand structure index has no object-valued 'items': {index_path}"
            )
        resolved: Dict[str, Tuple[Path, Optional[int]]] = {}
        for identifier, entry in items.items():
            if not isinstance(entry, Mapping) or not entry.get("graph_file"):
                raise KeyError(
                    f"Ligand structure entry for {identifier!r} needs graph_file"
                )
            nodes = entry.get("nodes")
            if nodes is not None and int(nodes) <= 0:
                raise ValueError(
                    f"Ligand structure entry for {identifier!r} has invalid nodes={nodes}"
                )
            resolved[str(identifier)] = (
                _resolve_path(entry["graph_file"], self.repo_root),
                int(nodes) if nodes is not None else None,
            )
        return resolved

    def _is_file(self, path: Path) -> bool:
        key = str(path)
        if key not in self._file_existence:
            self._file_existence[key] = path.is_file()
        return self._file_existence[key]

    def _build_records(self) -> Tuple[List[FeatureRecord], List[Dict[str, str]]]:
        delimiter = self.config.get("delimiter", "\t")
        if delimiter == "\\t":
            delimiter = "\t"
        protein_id_column = str(self._required("protein_id_column"))
        molecule_id_column = str(self._required("molecule_id_column"))
        label_column = str(self._required("label_column"))
        pair_id_column = self.config.get("pair_id_column")
        metric_group_column = self.config.get("metric_group_column")
        protein_path_column = self.config.get("protein_feature_column")
        molecule_path_column = self.config.get("molecule_feature_column")
        protein_shape_column = self.config.get("protein_shape_column")
        molecule_shape_column = self.config.get("molecule_shape_column")
        structure_key = str(
            self.config.get("protein_structure_key", "protein_id")
        ).lower()
        if structure_key not in {"protein_id", "pair_id"}:
            raise ValueError(
                "data.protein_structure_key must be 'protein_id' or 'pair_id'"
            )
        ligand_structure_key = str(
            self.config.get("ligand_structure_key", "pair_id")
        ).lower()
        if ligand_structure_key not in {"pair_id", "molecule_id"}:
            raise ValueError(
                "data.ligand_structure_key must be 'pair_id' or 'molecule_id'"
            )

        if self.protein_index is None and not protein_path_column:
            raise ValueError("Set data.protein_index or data.protein_feature_column")
        if self.molecule_index is None and not molecule_path_column:
            raise ValueError("Set data.molecule_index or data.molecule_feature_column")

        records: List[FeatureRecord] = []
        skipped: List[Dict[str, str]] = []
        with self.interactions_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=str(delimiter))
            if reader.fieldnames is None:
                raise ValueError(
                    f"Interaction table has no header: {self.interactions_path}"
                )
            required_columns = {protein_id_column, molecule_id_column, label_column}
            if pair_id_column:
                required_columns.add(str(pair_id_column))
            if metric_group_column:
                required_columns.add(str(metric_group_column))
            if protein_path_column:
                required_columns.add(str(protein_path_column))
            if molecule_path_column:
                required_columns.add(str(molecule_path_column))
            missing_columns = required_columns.difference(reader.fieldnames)
            if missing_columns:
                raise ValueError(
                    f"Missing columns in {self.interactions_path}: {sorted(missing_columns)}"
                )

            for row_index, row in enumerate(reader):
                protein_id = str(row[protein_id_column]).strip()
                molecule_id = str(row[molecule_id_column]).strip()
                pair_id = (
                    str(row[str(pair_id_column)]).strip()
                    if pair_id_column
                    else f"{molecule_id}::{protein_id}::{row_index}"
                )
                metric_group_id = (
                    str(row[str(metric_group_column)]).strip()
                    if metric_group_column
                    else protein_id
                )
                try:
                    protein_path, protein_shape = self._feature_location(
                        identifier=protein_id,
                        row=row,
                        index=self.protein_index,
                        path_column=protein_path_column,
                        shape_column=protein_shape_column,
                    )
                    molecule_path, molecule_shape = self._feature_location(
                        identifier=molecule_id,
                        row=row,
                        index=self.molecule_index,
                        path_column=molecule_path_column,
                        shape_column=molecule_shape_column,
                    )
                    label = self._parse_label(row[label_column])
                    self._validate_declared_shape(
                        protein_shape,
                        self.protein_dim,
                        self.max_protein_tokens,
                        "protein",
                    )
                    self._validate_declared_shape(
                        molecule_shape,
                        self.molecule_dim,
                        self.max_molecule_tokens,
                        "molecule",
                    )
                    if not self._is_file(protein_path):
                        raise FileNotFoundError(str(protein_path))
                    if not self._is_file(molecule_path):
                        raise FileNotFoundError(str(molecule_path))
                    structure_path: Optional[Path] = None
                    structure_embedding_path: Optional[Path] = None
                    structure_nodes: Optional[int] = None
                    if self.protein_structure_index is not None:
                        lookup_key = (
                            protein_id if structure_key == "protein_id" else pair_id
                        )
                        structure_entry = self.protein_structure_index.get(lookup_key)
                        if structure_entry is not None:
                            (
                                structure_path,
                                structure_embedding_path,
                                structure_nodes,
                            ) = structure_entry
                            if not self._is_file(structure_path):
                                raise FileNotFoundError(str(structure_path))
                            if not self._is_file(structure_embedding_path):
                                raise FileNotFoundError(str(structure_embedding_path))
                    ligand_structure_path: Optional[Path] = None
                    ligand_structure_nodes: Optional[int] = None
                    if self.ligand_structure_index is not None:
                        ligand_lookup = (
                            pair_id
                            if ligand_structure_key == "pair_id"
                            else molecule_id
                        )
                        ligand_entry = self.ligand_structure_index.get(ligand_lookup)
                        if ligand_entry is not None:
                            ligand_structure_path, ligand_structure_nodes = ligand_entry
                            if not self._is_file(ligand_structure_path):
                                raise FileNotFoundError(str(ligand_structure_path))
                except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
                    detail = {
                        "row_index": str(row_index),
                        "pair_id": pair_id,
                        "reason": str(error),
                    }
                    if self.strict:
                        raise ValueError(
                            f"Invalid interaction row {row_index} ({pair_id}): {error}"
                        ) from error
                    skipped.append(detail)
                    continue

                records.append(
                    FeatureRecord(
                        row_index=row_index,
                        pair_id=pair_id,
                        protein_id=protein_id,
                        molecule_id=molecule_id,
                        metric_group_id=metric_group_id,
                        label=label,
                        protein_path=protein_path,
                        molecule_path=molecule_path,
                        protein_shape=protein_shape,
                        molecule_shape=molecule_shape,
                        protein_structure_path=structure_path,
                        protein_structure_embedding_path=structure_embedding_path,
                        protein_structure_nodes=structure_nodes,
                        ligand_structure_path=ligand_structure_path,
                        ligand_structure_nodes=ligand_structure_nodes,
                    )
                )
        return records, skipped

    def _feature_location(
        self,
        identifier: str,
        row: Mapping[str, str],
        index: Optional[Mapping[str, Tuple[Path, Optional[Tuple[int, int]]]]],
        path_column: Optional[str],
        shape_column: Optional[str],
    ) -> Tuple[Path, Optional[Tuple[int, int]]]:
        if path_column:
            path = _resolve_path(row[str(path_column)], self.repo_root)
            shape = (
                _normalise_shape(row.get(str(shape_column))) if shape_column else None
            )
            return path, shape

        assert index is not None
        if identifier not in index:
            raise KeyError(f"No feature index entry for {identifier!r}")
        return index[identifier]

    def _parse_label(self, value: str) -> float | int:
        if self.task == "classification":
            parsed = float(value)
            if parsed not in (0.0, 1.0):
                raise ValueError(f"Classification label must be 0/1, got {value!r}")
            return int(parsed)
        parsed = float(value)
        if not torch.isfinite(torch.tensor(parsed)):
            raise ValueError(f"Regression label is not finite: {value!r}")
        return parsed

    @staticmethod
    def _validate_declared_shape(
        shape: Optional[Tuple[int, int]],
        expected_dim: int,
        max_tokens: Optional[int],
        name: str,
    ) -> None:
        if shape is None:
            return
        length, width = shape
        if length <= 0 or width != expected_dim:
            raise ValueError(
                f"Declared {name} shape {shape} is incompatible with (*, {expected_dim})"
            )
        if max_tokens is not None and length > max_tokens:
            raise ValueError(
                f"Declared {name} length {length} exceeds the configured limit {max_tokens}"
            )

    def _load_tensor(
        self,
        path: Path,
        payload_key: str,
        expected_dim: int,
        max_tokens: Optional[int],
        expected_shape: Optional[Tuple[int, int]],
        cache: _TensorCache,
        name: str,
    ) -> torch.Tensor:
        cached = cache.get(path)
        if cached is not None:
            return cached

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, Mapping):
            if payload.get("pooled") is True:
                raise ValueError(f"Refusing pooled {name} tensor: {path}")
            if payload_key not in payload:
                raise KeyError(f"Missing {payload_key!r} in {path}")
            tensor = payload[payload_key]
        else:
            tensor = payload
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(tensor)
        tensor = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if tensor.ndim != 2 or tensor.shape[1] != expected_dim or tensor.shape[0] == 0:
            raise ValueError(
                f"Invalid {name} tensor {tuple(tensor.shape)} in {path}; "
                f"expected [tokens, {expected_dim}]"
            )
        if expected_shape is not None and tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"{name.capitalize()} tensor shape {tuple(tensor.shape)} does not match "
                f"index shape {expected_shape}: {path}"
            )
        if max_tokens is not None and tensor.shape[0] > max_tokens:
            raise ValueError(
                f"{name.capitalize()} length {tensor.shape[0]} exceeds {max_tokens}: {path}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values in {name} tensor: {path}")
        cache.put(path, tensor)
        return tensor

    def _load_molecule_features(
        self,
        path: Path,
        expected_shape: Optional[Tuple[int, int]],
    ) -> Tuple[Any, ...]:
        if not self.load_molecule_2d_graph:
            return (
                self._load_tensor(
                    path,
                    MOLECULE_PAYLOAD_KEY,
                    self.molecule_dim,
                    self.max_molecule_tokens,
                    expected_shape,
                    self.molecule_cache,
                    "molecule",
                ),
                None,
                None,
                None,
            )

        cached = self.molecule_cache.get(path)
        if cached is not None:
            return cached

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Molecule 2D graph mode requires a dictionary payload in {path}"
            )
        if payload.get("pooled") is True:
            raise ValueError(f"Refusing pooled molecule tensor: {path}")
        required = {MOLECULE_PAYLOAD_KEY, "x", "edge_index", "edge_attr"}
        missing = required.difference(payload)
        if missing:
            raise KeyError(f"Missing molecule graph fields {sorted(missing)} in {path}")

        molecule = payload[MOLECULE_PAYLOAD_KEY]
        if not isinstance(molecule, torch.Tensor):
            molecule = torch.as_tensor(molecule)
        molecule = molecule.detach().to(dtype=torch.float32, device="cpu").contiguous()
        if (
            molecule.ndim != 2
            or molecule.shape[0] == 0
            or molecule.shape[1] != self.molecule_dim
        ):
            raise ValueError(
                f"Invalid molecule tensor {tuple(molecule.shape)} in {path}; "
                f"expected [atoms, {self.molecule_dim}]"
            )
        if expected_shape is not None and tuple(molecule.shape) != expected_shape:
            raise ValueError(
                f"Molecule tensor shape {tuple(molecule.shape)} does not match "
                f"index shape {expected_shape}: {path}"
            )
        if (
            self.max_molecule_tokens is not None
            and molecule.shape[0] > self.max_molecule_tokens
        ):
            raise ValueError(
                f"Molecule length {molecule.shape[0]} exceeds "
                f"{self.max_molecule_tokens}: {path}"
            )
        if not torch.isfinite(molecule).all():
            raise ValueError(f"Non-finite values in molecule tensor: {path}")

        atom_features = (
            torch.as_tensor(payload["x"]).detach().to(dtype=torch.long).contiguous()
        )
        edge_index = (
            torch.as_tensor(payload["edge_index"])
            .detach()
            .to(dtype=torch.long)
            .contiguous()
        )
        edge_attr = (
            torch.as_tensor(payload["edge_attr"])
            .detach()
            .to(dtype=torch.long)
            .contiguous()
        )
        if atom_features.shape != (
            molecule.shape[0],
            self.molecule_atom_feature_width,
        ):
            raise ValueError(
                f"Invalid molecule atom features {tuple(atom_features.shape)} in {path}; "
                f"expected ({molecule.shape[0]}, {self.molecule_atom_feature_width})"
            )
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(
                f"Invalid molecule edge_index {tuple(edge_index.shape)} in {path}; "
                "expected [2, edges]"
            )
        if edge_attr.shape != (
            edge_index.shape[1],
            self.molecule_bond_feature_width,
        ):
            raise ValueError(
                f"Invalid molecule edge_attr {tuple(edge_attr.shape)} in {path}; "
                f"expected ({edge_index.shape[1]}, {self.molecule_bond_feature_width})"
            )
        if atom_features.numel() and int(atom_features.min()) < 0:
            raise ValueError(f"Negative categorical atom feature in {path}")
        if edge_attr.numel() and int(edge_attr.min()) < 0:
            raise ValueError(f"Negative categorical bond feature in {path}")
        if edge_index.numel():
            if int(edge_index.min()) < 0 or int(edge_index.max()) >= molecule.shape[0]:
                raise ValueError(f"Molecule edge_index is out of bounds in {path}")

        graphormer_topology: Optional[Dict[str, torch.Tensor]] = None
        if self.load_graphormer_topology:
            smiles = payload.get("smiles")
            if not isinstance(smiles, str) or not smiles:
                raise ValueError(
                    f"Graphormer topology requires a non-empty SMILES in {path}"
                )
            graphormer_topology = self._graphormer_topology(
                smiles, molecule.shape[0], path
            )

        features = (
            molecule,
            atom_features,
            edge_index,
            edge_attr,
            graphormer_topology,
        )
        self.molecule_cache.put(path, features)
        return features

    def _load_protein_structure(self, record: FeatureRecord) -> Dict[str, torch.Tensor]:
        graph_path = record.protein_structure_path
        embedding_path = record.protein_structure_embedding_path
        if graph_path is None or embedding_path is None:
            raise ValueError("Protein structure paths are incomplete")
        cached = self.protein_structure_cache.get(graph_path)
        if cached is not None:
            return cached

        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        embedding_payload = torch.load(
            embedding_path, map_location="cpu", weights_only=False
        )
        if not isinstance(graph, Mapping):
            raise TypeError(
                f"Protein structure graph is not a dictionary: {graph_path}"
            )
        required = {"residue_type", "node_s", "edge_index", "edge_s"}
        missing = required.difference(graph)
        if missing:
            raise KeyError(
                f"Missing protein structure fields {sorted(missing)} in {graph_path}"
            )
        if not isinstance(embedding_payload, Mapping):
            raise TypeError(
                f"Protein structure sequence feature is not a dictionary: {embedding_path}"
            )
        if embedding_payload.get("pooled") is True:
            raise ValueError(
                f"Refusing pooled protein structure embedding: {embedding_path}"
            )
        if PROTEIN_PAYLOAD_KEY not in embedding_payload:
            raise KeyError(f"Missing {PROTEIN_PAYLOAD_KEY!r} in {embedding_path}")

        residue_type = (
            torch.as_tensor(graph["residue_type"]).detach().long().contiguous()
        )
        node_s = torch.as_tensor(graph["node_s"]).detach().float().contiguous()
        edge_index = torch.as_tensor(graph["edge_index"]).detach().long().contiguous()
        edge_s = torch.as_tensor(graph["edge_s"]).detach().float().contiguous()
        seq_emb = (
            torch.as_tensor(embedding_payload[PROTEIN_PAYLOAD_KEY])
            .detach()
            .float()
            .contiguous()
        )
        nodes = int(residue_type.shape[0])
        if residue_type.ndim != 1 or nodes == 0:
            raise ValueError(f"Invalid residue_type in {graph_path}")
        if node_s.shape != (nodes, self.protein_structure_node_scalar_dim):
            raise ValueError(
                f"Invalid node_s {tuple(node_s.shape)} in {graph_path}; expected "
                f"({nodes}, {self.protein_structure_node_scalar_dim})"
            )
        if seq_emb.shape != (nodes, self.protein_structure_embedding_dim):
            raise ValueError(
                f"Invalid structure sequence embedding {tuple(seq_emb.shape)} in "
                f"{embedding_path}; expected ({nodes}, "
                f"{self.protein_structure_embedding_dim})"
            )
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Invalid edge_index in {graph_path}")
        if edge_s.shape != (
            edge_index.shape[1],
            self.protein_structure_edge_scalar_dim,
        ):
            raise ValueError(
                f"Invalid edge_s {tuple(edge_s.shape)} in {graph_path}; expected "
                f"({edge_index.shape[1]}, {self.protein_structure_edge_scalar_dim})"
            )
        if edge_index.numel() and (
            int(edge_index.min()) < 0 or int(edge_index.max()) >= nodes
        ):
            raise ValueError(f"Out-of-range protein structure edge in {graph_path}")
        if (
            record.protein_structure_nodes is not None
            and nodes != record.protein_structure_nodes
        ):
            raise ValueError(
                f"Protein structure node count {nodes} does not match index value "
                f"{record.protein_structure_nodes}: {graph_path}"
            )
        if not torch.isfinite(node_s).all() or not torch.isfinite(edge_s).all():
            raise ValueError(f"Non-finite geometry features in {graph_path}")
        if not torch.isfinite(seq_emb).all():
            raise ValueError(f"Non-finite sequence embeddings in {embedding_path}")
        sequence = graph.get("sequence")
        embedded_sequence = embedding_payload.get("sequence")
        if (
            sequence is not None
            and embedded_sequence is not None
            and sequence != embedded_sequence
        ):
            raise ValueError(
                f"Structure and embedding sequences differ: {graph_path}, {embedding_path}"
            )
        result = {
            "residue_type": residue_type,
            "node_s": node_s,
            "seq_emb": seq_emb,
            "edge_index": edge_index,
            "edge_s": edge_s,
        }
        if self.load_structure_coordinates:
            if "backbone_coordinates" not in graph:
                raise KeyError(
                    f"data.load_structure_coordinates needs backbone_coordinates in {graph_path}"
                )
            backbone = torch.as_tensor(graph["backbone_coordinates"]).detach().float()
            if backbone.shape != (nodes, 4, 3):
                raise ValueError(
                    f"Invalid backbone_coordinates {tuple(backbone.shape)} in {graph_path}"
                )
            result["coordinates"] = residue_reference_points(backbone)
        self.protein_structure_cache.put(graph_path, result)
        return result

    def _load_ligand_structure(self, record: FeatureRecord) -> Dict[str, torch.Tensor]:
        path = record.ligand_structure_path
        if path is None:
            raise ValueError("Ligand structure path is missing")
        cached = self.ligand_structure_cache.get(path)
        if cached is not None:
            return cached
        graph = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(graph, Mapping):
            raise TypeError(f"Ligand structure graph is not a dictionary: {path}")
        missing = {"node_s", "node_v", "edge_index", "edge_s", "edge_v"}.difference(
            graph
        )
        if missing:
            raise KeyError(
                f"Missing ligand structure fields {sorted(missing)} in {path}"
            )
        node_s = torch.as_tensor(graph["node_s"]).detach().float().contiguous()
        node_v = torch.as_tensor(graph["node_v"]).detach().float().contiguous()
        edge_index = torch.as_tensor(graph["edge_index"]).detach().long().contiguous()
        edge_s = torch.as_tensor(graph["edge_s"]).detach().float().contiguous()
        edge_v = torch.as_tensor(graph["edge_v"]).detach().float().contiguous()
        nodes = int(node_s.shape[0])
        if nodes == 0 or node_s.shape != (nodes, self.ligand_structure_node_scalar_dim):
            raise ValueError(f"Invalid ligand node_s {tuple(node_s.shape)} in {path}")
        if node_v.shape != (nodes, self.ligand_structure_node_vector_dim, 3):
            raise ValueError(f"Invalid ligand node_v {tuple(node_v.shape)} in {path}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Invalid ligand edge_index in {path}")
        edges = int(edge_index.shape[1])
        if edge_s.shape != (edges, self.ligand_structure_edge_scalar_dim):
            raise ValueError(f"Invalid ligand edge_s {tuple(edge_s.shape)} in {path}")
        if edge_v.shape != (edges, self.ligand_structure_edge_vector_dim, 3):
            raise ValueError(f"Invalid ligand edge_v {tuple(edge_v.shape)} in {path}")
        if edges and (int(edge_index.min()) < 0 or int(edge_index.max()) >= nodes):
            raise ValueError(f"Out-of-range ligand structure edge in {path}")
        if (
            record.ligand_structure_nodes is not None
            and nodes != record.ligand_structure_nodes
        ):
            raise ValueError(
                f"Ligand structure node count {nodes} does not match index value "
                f"{record.ligand_structure_nodes}: {path}"
            )
        for name, tensor in (
            ("node_s", node_s),
            ("node_v", node_v),
            ("edge_s", edge_s),
            ("edge_v", edge_v),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite ligand {name} in {path}")
        result = {
            "node_s": node_s,
            "node_v": node_v,
            "edge_index": edge_index,
            "edge_s": edge_s,
            "edge_v": edge_v,
        }
        if self.load_structure_coordinates:
            if "coordinates" not in graph:
                raise KeyError(
                    f"data.load_structure_coordinates needs coordinates in {path}"
                )
            coordinates = (
                torch.as_tensor(graph["coordinates"]).detach().float().contiguous()
            )
            if coordinates.shape != (nodes, 3) or not torch.isfinite(coordinates).all():
                raise ValueError(f"Invalid ligand coordinates in {path}")
            result["coordinates"] = coordinates
        self.ligand_structure_cache.put(path, result)
        return result

    @staticmethod
    def _graphormer_topology(
        smiles: str, expected_atoms: int, path: Path
    ) -> Dict[str, torch.Tensor]:
        from rdkit import Chem

        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"RDKit cannot parse Graphormer SMILES in {path}")
        if molecule.GetNumAtoms() != expected_atoms:
            raise ValueError(
                f"Graphormer atom count {molecule.GetNumAtoms()} does not match "
                f"MoleculeSDE atom count {expected_atoms} in {path}"
            )

        atom_type = torch.tensor(
            [max(0, min(117, atom.GetAtomicNum() - 1)) for atom in molecule.GetAtoms()],
            dtype=torch.long,
        )
        degree = torch.tensor(
            [min(9, int(atom.GetTotalDegree())) for atom in molecule.GetAtoms()],
            dtype=torch.long,
        )
        distances = Chem.GetDistanceMatrix(molecule)
        spatial = torch.zeros((expected_atoms, expected_atoms), dtype=torch.long)
        path_bonds = torch.full(
            (expected_atoms, expected_atoms, 3), -1, dtype=torch.long
        )

        def bond_index(bond: Any) -> int:
            if bond.GetIsAromatic():
                return 3
            return {
                Chem.rdchem.BondType.SINGLE: 0,
                Chem.rdchem.BondType.DOUBLE: 1,
                Chem.rdchem.BondType.TRIPLE: 2,
            }.get(bond.GetBondType(), 0)

        for source in range(expected_atoms):
            for target in range(expected_atoms):
                distance = int(distances[source, target])
                if source == target or distance < 1 or distance > 3:
                    continue
                shortest_path = Chem.rdmolops.GetShortestPath(molecule, source, target)
                spatial[source, target] = distance
                for hop, (left, right) in enumerate(
                    zip(shortest_path, shortest_path[1:])
                ):
                    bond = molecule.GetBondBetweenAtoms(int(left), int(right))
                    if bond is None:
                        raise RuntimeError(
                            f"Missing bond on RDKit shortest path in {path}"
                        )
                    path_bonds[source, target, hop] = bond_index(bond)
        return {
            "atom_type": atom_type,
            "degree": degree,
            "spatial": spatial,
            "path_bonds": path_bonds,
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        protein = self._load_tensor(
            record.protein_path,
            PROTEIN_PAYLOAD_KEY,
            self.protein_dim,
            self.max_protein_tokens,
            record.protein_shape,
            self.protein_cache,
            "protein",
        )
        loaded_molecule = self._load_molecule_features(
            record.molecule_path, record.molecule_shape
        )
        molecule, atom_features, edge_index, edge_attr = loaded_molecule[:4]
        graphormer_topology = loaded_molecule[4] if len(loaded_molecule) > 4 else None
        item = {
            "protein_embeddings": protein,
            "molecule_embeddings": molecule,
            "label": record.label,
            "pair_id": record.pair_id,
            "protein_id": record.protein_id,
            "molecule_id": record.molecule_id,
            "metric_group_id": record.metric_group_id,
            "row_index": record.row_index,
        }
        if self.load_molecule_2d_graph:
            item.update(
                {
                    "molecule_atom_features": atom_features,
                    "molecule_edge_index": edge_index,
                    "molecule_edge_attr": edge_attr,
                }
            )
        if graphormer_topology is not None:
            item.update(
                {
                    "graphormer_atom_type": graphormer_topology["atom_type"],
                    "graphormer_degree": graphormer_topology["degree"],
                    "graphormer_spatial": graphormer_topology["spatial"],
                    "graphormer_path_bonds": graphormer_topology["path_bonds"],
                }
            )
        if self.load_protein_structure:
            item["protein_structure"] = (
                self._load_protein_structure(record)
                if record.protein_structure_path is not None
                else None
            )
        if self.load_ligand_structure:
            item["ligand_structure"] = (
                self._load_ligand_structure(record)
                if record.ligand_structure_path is not None
                else None
            )
        return item

    @property
    def labels(self) -> List[float | int]:
        return [record.label for record in self.records]

    def summary(self) -> Dict[str, Any]:
        protein_lengths = [
            record.protein_shape[0]
            for record in self.records
            if record.protein_shape is not None
        ]
        molecule_lengths = [
            record.molecule_shape[0]
            for record in self.records
            if record.molecule_shape is not None
        ]
        return {
            "interactions": len(self.records),
            "skipped_rows": len(self.skipped_rows),
            "unique_proteins": len({record.protein_id for record in self.records}),
            "unique_molecules": len({record.molecule_id for record in self.records}),
            "protein_dim": self.protein_dim,
            "molecule_dim": self.molecule_dim,
            "load_molecule_2d_graph": self.load_molecule_2d_graph,
            "load_graphormer_topology": self.load_graphormer_topology,
            "load_protein_structure": self.load_protein_structure,
            "protein_structure_interactions": sum(
                record.protein_structure_path is not None for record in self.records
            ),
            "protein_structure_entities": len(
                {
                    str(record.protein_structure_path)
                    for record in self.records
                    if record.protein_structure_path is not None
                }
            ),
            "load_ligand_structure": self.load_ligand_structure,
            "ligand_structure_interactions": sum(
                record.ligand_structure_path is not None for record in self.records
            ),
            "molecule_atom_feature_width": self.molecule_atom_feature_width,
            "molecule_bond_feature_width": self.molecule_bond_feature_width,
            "max_declared_protein_length": max(protein_lengths, default=None),
            "max_declared_molecule_length": max(molecule_lengths, default=None),
            "task": self.task,
        }


def residue_reference_points(backbone: torch.Tensor) -> torch.Tensor:
    if backbone.ndim != 3 or backbone.shape[1:] != (4, 3):
        raise ValueError(
            f"backbone coordinates must be [residues, 4, 3], got {tuple(backbone.shape)}"
        )
    points = backbone[:, 1].clone()
    missing = torch.isnan(points).any(dim=1)
    if missing.any():
        finite = torch.isfinite(backbone).all(dim=2)
        counts = finite.sum(dim=1)
        residue_mean = torch.nan_to_num(backbone).sum(dim=1) / counts.clamp_min(
            1
        ).unsqueeze(-1)
        fill = missing & (counts > 0)
        points[fill] = residue_mean[fill]
        still = torch.isnan(points).any(dim=1)
        if still.any():
            if still.all():
                raise ValueError("No resolved backbone atom in the pocket")
            points[still] = points[~still].mean(dim=0)
    return points.contiguous()


def collate_embedding_pairs(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty batch")
    proteins = [item["protein_embeddings"] for item in items]
    molecules = [item["molecule_embeddings"] for item in items]
    protein_lengths = torch.tensor(
        [value.shape[0] for value in proteins], dtype=torch.long
    )
    molecule_lengths = torch.tensor(
        [value.shape[0] for value in molecules], dtype=torch.long
    )
    protein_embeddings = pad_sequence(proteins, batch_first=True, padding_value=0.0)
    molecule_embeddings = pad_sequence(molecules, batch_first=True, padding_value=0.0)
    protein_mask = torch.arange(protein_embeddings.shape[1]).unsqueeze(
        0
    ) < protein_lengths.unsqueeze(1)
    molecule_mask = torch.arange(molecule_embeddings.shape[1]).unsqueeze(
        0
    ) < molecule_lengths.unsqueeze(1)

    labels = [item["label"] for item in items]
    label_dtype = torch.long if isinstance(labels[0], int) else torch.float32
    batch: Dict[str, Any] = {
        "protein_embeddings": protein_embeddings,
        "protein_mask": protein_mask,
        "protein_lengths": protein_lengths,
        "molecule_embeddings": molecule_embeddings,
        "molecule_mask": molecule_mask,
        "molecule_lengths": molecule_lengths,
        "labels": torch.tensor(labels, dtype=label_dtype),
        "pair_ids": [str(item["pair_id"]) for item in items],
        "protein_ids": [str(item["protein_id"]) for item in items],
        "molecule_ids": [str(item["molecule_id"]) for item in items],
        "metric_group_ids": [str(item["metric_group_id"]) for item in items],
        "row_indices": torch.tensor([int(item["row_index"]) for item in items]),
    }

    graph_flags = ["molecule_atom_features" in item for item in items]
    if any(graph_flags) and not all(graph_flags):
        raise ValueError("A mini-batch cannot mix molecules with and without 2D graphs")
    if all(graph_flags):
        atom_features = [item["molecule_atom_features"] for item in items]
        if any(
            value.shape[0] != molecules[index].shape[0]
            for index, value in enumerate(atom_features)
        ):
            raise ValueError(
                "Molecule atom features are not aligned to atom embeddings"
            )
        padded_atom_features = pad_sequence(
            atom_features, batch_first=True, padding_value=0
        )
        max_atoms = molecule_embeddings.shape[1]
        shifted_edges = []
        edge_attributes = []
        for batch_index, item in enumerate(items):
            edge_index = item["molecule_edge_index"]
            edge_attr = item["molecule_edge_attr"]
            if edge_attr.shape[0] != edge_index.shape[1]:
                raise ValueError(
                    "Molecule edge attributes are not aligned to edge_index"
                )
            shifted_edges.append(edge_index + batch_index * max_atoms)
            edge_attributes.append(edge_attr)
        batch.update(
            {
                "molecule_atom_features": padded_atom_features,
                "molecule_edge_index": torch.cat(shifted_edges, dim=1),
                "molecule_edge_attr": torch.cat(edge_attributes, dim=0),
            }
        )

    graphormer_flags = ["graphormer_atom_type" in item for item in items]
    if any(graphormer_flags) and not all(graphormer_flags):
        raise ValueError(
            "A mini-batch cannot mix molecules with and without Graphormer topology"
        )
    if all(graphormer_flags):
        batch_size = len(items)
        max_atoms = molecule_embeddings.shape[1]
        atom_type = torch.zeros((batch_size, max_atoms), dtype=torch.long)
        degree = torch.zeros((batch_size, max_atoms), dtype=torch.long)
        spatial = torch.zeros((batch_size, max_atoms, max_atoms), dtype=torch.long)
        path_bonds = torch.full(
            (batch_size, max_atoms, max_atoms, 3), -1, dtype=torch.long
        )
        for batch_index, item in enumerate(items):
            atom_count = int(item["graphormer_atom_type"].shape[0])
            if atom_count != molecules[batch_index].shape[0]:
                raise ValueError("Graphormer topology is not aligned to molecule atoms")
            atom_type[batch_index, :atom_count] = item["graphormer_atom_type"]
            degree[batch_index, :atom_count] = item["graphormer_degree"]
            spatial[batch_index, :atom_count, :atom_count] = item["graphormer_spatial"]
            path_bonds[batch_index, :atom_count, :atom_count] = item[
                "graphormer_path_bonds"
            ]
        batch.update(
            {
                "graphormer_atom_type": atom_type,
                "graphormer_degree": degree,
                "graphormer_spatial": spatial,
                "graphormer_path_bonds": path_bonds,
            }
        )

    structure_flags = ["protein_structure" in item for item in items]
    if any(structure_flags) and not all(structure_flags):
        raise ValueError(
            "A mini-batch cannot mix structure-enabled and structure-disabled datasets"
        )
    if all(structure_flags):
        available = torch.tensor(
            [item["protein_structure"] is not None for item in items],
            dtype=torch.bool,
        )
        batch["protein_structure_available"] = available
        structured = [
            (sample_index, item["protein_structure"])
            for sample_index, item in enumerate(items)
            if item["protein_structure"] is not None
        ]
        if structured:
            residue_types = []
            node_scalars = []
            sequence_embeddings = []
            edge_indices = []
            edge_scalars = []
            graph_batches = []
            sample_indices = []
            coordinates = []
            node_offset = 0
            for graph_index, (sample_index, graph) in enumerate(structured):
                assert graph is not None
                node_count = int(graph["residue_type"].shape[0])
                residue_types.append(graph["residue_type"])
                node_scalars.append(graph["node_s"])
                sequence_embeddings.append(graph["seq_emb"])
                edge_indices.append(graph["edge_index"] + node_offset)
                edge_scalars.append(graph["edge_s"])
                if "coordinates" in graph:
                    coordinates.append(graph["coordinates"])
                graph_batches.append(
                    torch.full((node_count,), graph_index, dtype=torch.long)
                )
                sample_indices.append(sample_index)
                node_offset += node_count
            batch.update(
                {
                    "protein_structure_residue_type": torch.cat(residue_types),
                    "protein_structure_node_s": torch.cat(node_scalars),
                    "protein_structure_seq_emb": torch.cat(sequence_embeddings),
                    "protein_structure_edge_index": torch.cat(edge_indices, dim=1),
                    "protein_structure_edge_s": torch.cat(edge_scalars),
                    "protein_structure_batch": torch.cat(graph_batches),
                    "protein_structure_sample_index": torch.tensor(
                        sample_indices, dtype=torch.long
                    ),
                }
            )
            if coordinates:
                if len(coordinates) != len(structured):
                    raise ValueError(
                        "Protein structure coordinates are present for only some graphs"
                    )
                batch["protein_structure_coordinates"] = torch.cat(coordinates)
    ligand_flags = ["ligand_structure" in item for item in items]
    if any(ligand_flags) and not all(ligand_flags):
        raise ValueError(
            "A mini-batch cannot mix ligand-structure-enabled and -disabled datasets"
        )
    if all(ligand_flags):
        batch["ligand_structure_available"] = torch.tensor(
            [item["ligand_structure"] is not None for item in items], dtype=torch.bool
        )
        ligands = [
            (sample_index, item["ligand_structure"])
            for sample_index, item in enumerate(items)
            if item["ligand_structure"] is not None
        ]
        if ligands:
            parts: Dict[str, List[torch.Tensor]] = {
                key: []
                for key in (
                    "node_s",
                    "node_v",
                    "edge_index",
                    "edge_s",
                    "edge_v",
                    "batch",
                )
            }
            ligand_samples = []
            node_offset = 0
            for graph_index, (sample_index, graph) in enumerate(ligands):
                node_count = int(graph["node_s"].shape[0])
                parts["node_s"].append(graph["node_s"])
                parts["node_v"].append(graph["node_v"])
                parts["edge_index"].append(graph["edge_index"] + node_offset)
                parts["edge_s"].append(graph["edge_s"])
                parts["edge_v"].append(graph["edge_v"])
                if "coordinates" in graph:
                    parts.setdefault("coordinates", []).append(graph["coordinates"])
                parts["batch"].append(
                    torch.full((node_count,), graph_index, dtype=torch.long)
                )
                ligand_samples.append(sample_index)
                node_offset += node_count
            batch.update(
                {
                    "ligand_structure_node_s": torch.cat(parts["node_s"]),
                    "ligand_structure_node_v": torch.cat(parts["node_v"]),
                    "ligand_structure_edge_index": torch.cat(
                        parts["edge_index"], dim=1
                    ),
                    "ligand_structure_edge_s": torch.cat(parts["edge_s"]),
                    "ligand_structure_edge_v": torch.cat(parts["edge_v"]),
                    "ligand_structure_batch": torch.cat(parts["batch"]),
                    "ligand_structure_sample_index": torch.tensor(
                        ligand_samples, dtype=torch.long
                    ),
                }
            )
            if "coordinates" in parts:
                if len(parts["coordinates"]) != len(ligands):
                    raise ValueError(
                        "Ligand structure coordinates are present for only some graphs"
                    )
                batch["ligand_structure_coordinates"] = torch.cat(parts["coordinates"])

    return batch


def move_batch_to_device(
    batch: Mapping[str, Any], device: torch.device
) -> Dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }
