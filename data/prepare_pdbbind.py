from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from utils.paths import PROJECT_ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source_root, output):
    source_root = source_root.resolve()
    feature_root = (source_root / "features").resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "label_definition": "p_affinity >= 7.0",
        "membership": "unchanged_historical_complex_pair_split",
        "splits": {},
    }
    pairs = {}
    for name in ("train", "valid", "casf2016_test"):
        source = source_root / "dataset/pdbbind2020r1/splits" / f"{name}.tsv"
        with source.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)
        identifiers = [row["pair_id"] for row in rows]
        if not rows or len(set(identifiers)) != len(identifiers):
            raise ValueError(f"Empty split or duplicate sample IDs: {name}")
        for row in rows:
            if int(row["label"]) != int(float(row["p_affinity"]) >= 7.0):
                raise ValueError(
                    f"Unexpected historical label: {name}/{row['pair_id']}"
                )
            for field in ("protein_feature_file", "molecule_feature_file"):
                path = Path(row[field])
                row[field] = str(
                    path
                    if path.is_absolute()
                    else feature_root / path.relative_to("features")
                )
        destination = output / f"{name}.tsv"
        with destination.open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        pairs[name] = {(row["protein_id"], row["molecule_id"]) for row in rows}
        manifest["splits"][name] = {
            "source": str(source),
            "source_sha256": digest(source),
            "prepared_file": destination.name,
            "prepared_sha256": digest(destination),
            "samples": len(rows),
            "positive": sum(int(row["label"]) for row in rows),
            "membership_and_labels_unchanged": True,
        }
    for name in ("valid", "casf2016_test"):
        if pairs["train"] & pairs[name]:
            raise ValueError(f"Training pair overlap with {name}")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT.parent)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "inputs")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_root, args.output), indent=2))
