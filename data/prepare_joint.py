from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from data.prepare_pdbbind import digest, prepare
from utils.paths import PROJECT_ROOT


def prepare_joint(source_root, output):
    manifest = prepare(source_root, output)
    source_root = source_root.resolve()
    feature_root = (source_root / "features").resolve()
    roles = {}
    for role in manifest["splits"]:
        with (output / f"{role}.tsv").open(newline="") as handle:
            roles[role] = [
                row["pair_id"] for row in csv.DictReader(handle, delimiter="\t")
            ]
    selected = set().union(*map(set, roles.values()))
    manifest["structure_indexes"] = {}
    for kind, filename in (
        ("protein", "protein_structure_graphs_5A_by_pair.json"),
        ("ligand", "ligand_structure_graphs_by_pair.json"),
    ):
        source = source_root / "dataset/pdbbind2020r1" / filename
        data = json.loads(source.read_text())
        entries = {
            name: dict(entry)
            for name, entry in data["items"].items()
            if name in selected
        }
        files = set()
        for entry in entries.values():
            for key in ("graph_file", "sequence_feature_file"):
                if key in entry:
                    path = Path(entry[key])
                    path = (
                        path
                        if path.is_absolute()
                        else feature_root / path.relative_to("features")
                    )
                    entry[key] = str(path)
                    files.add(path)
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{kind}: {len(missing)} missing structure files; first: {missing[:3]}"
            )
        data["items"] = entries
        destination = output / f"{kind}_structure_index.json"
        destination.write_text(json.dumps(data) + "\n")
        coverage = {
            role: sum(name in entries for name in names)
            for role, names in roles.items()
        }
        if any(coverage[role] != len(names) for role, names in roles.items()):
            raise ValueError(f"Incomplete {kind} structure coverage: {coverage}")
        manifest["structure_indexes"][kind] = {
            "source": str(source),
            "source_sha256": digest(source),
            "prepared_file": destination.name,
            "prepared_sha256": digest(destination),
            "feature_files_verified": len(files),
            "coverage": coverage,
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT.parent)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "inputs")
    args = parser.parse_args()
    print(json.dumps(prepare_joint(args.source_root, args.output), indent=2))
