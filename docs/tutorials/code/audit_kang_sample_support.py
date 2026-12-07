"""Audit sample support before condition DE on the refined Kang partition."""

import json
import argparse
from pathlib import Path

import pandas as pd

from check_kang_annotation_input import read_mapping, sha256, validate
from scomnom import load_dataset


LIBRARY_MINIMUM = 20


def audit(source, filtered_path, mapping_path, output, round_id, min_complete_pairs=3):
    adata, filtered = load_dataset(source), load_dataset(filtered_path)
    mapping = read_mapping(mapping_path)
    contract = validate(adata, filtered, mapping, round_id)
    metadata = adata.obs[["sample_id", "donor_id", "condition"]].astype(str).copy()
    sample_map = metadata.drop_duplicates()
    if (not sample_map["sample_id"].is_unique or len(sample_map) != 16
            or len(sample_map["donor_id"].unique()) != 8
            or set(sample_map["condition"]) != {"ctrl", "stim"}
            or sample_map.duplicated(["donor_id", "condition"]).any()
            or adata.obs[["sample_id", "donor_id", "condition"]].isna().any().any()):
        raise ValueError("Expected one sample per condition for each of eight donors")
    info = adata.uns["cluster_rounds"][round_id]
    codes = {str(label): f"C{i:02d}" for i, label in enumerate(info["cluster_order"])}
    metadata["state"] = adata.obs[info["labels_obs_key"]].astype(str).map(codes)
    if set(metadata["state"]) != set(mapping):
        raise ValueError("Display labels differ from the reviewed mapping")
    metadata["lineage"] = metadata["state"].map(mapping)

    library_tables, support_tables = [], []
    for level in ("state", "lineage"):
        cells = pd.crosstab(metadata[level], metadata["sample_id"])
        library = cells.stack().rename("n_cells").reset_index().rename(columns={level: "group"})
        library = library.merge(sample_map, on="sample_id", validate="many_to_one")
        library.insert(0, "level", level)
        library["eligible_library"] = library["n_cells"] >= LIBRARY_MINIMUM
        library_tables.append(library)

        total_cells = library.groupby(["group", "condition"])["n_cells"].sum().unstack()
        eligible = library.groupby(["group", "condition"])["eligible_library"].sum().unstack()
        by_donor = library.pivot(index=["group", "donor_id"], columns="condition",
                                 values="eligible_library")
        pairs = by_donor.all(axis=1).groupby(level="group").sum()
        support_tables.append(pd.DataFrame({
            "level": level, "ctrl_cells": total_cells["ctrl"], "stim_cells": total_cells["stim"],
            "ctrl_libraries_ge20": eligible["ctrl"], "stim_libraries_ge20": eligible["stim"],
            "complete_pairs_ge20": pairs, "passes_library_gate": eligible.min(axis=1) >= 2,
            "selected_by_pair_gate": pairs >= min_complete_pairs,
        }).reset_index())

    output.mkdir(parents=True, exist_ok=True)
    pd.concat(library_tables, ignore_index=True).to_csv(output / "sample_counts.tsv", sep="\t", index=False)
    pd.concat(support_tables, ignore_index=True).to_csv(output / "support_summary.tsv", sep="\t", index=False)
    contract.update(input_sha256=sha256(source), filtered_sha256=sha256(filtered_path),
                    mapping_sha256=sha256(mapping_path), samples=16, donors=8,
                    cells_per_library=LIBRARY_MINIMUM, minimum_complete_pairs=min_complete_pairs,
                    mapping_review="user_reviewed")
    (output / "annotation_preflight.json").write_text(json.dumps(contract, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "filtered", "mapping", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--min-complete-pairs", type=int, default=3)
    args = parser.parse_args()
    if args.min_complete_pairs < 1:
        parser.error("--min-complete-pairs must be positive")
    audit(args.source, args.filtered, args.mapping, args.output, args.round_id, args.min_complete_pairs)
