"""Combine condition-specific LIANA discovery candidates for paired rescoring."""

import csv
import sys
from pathlib import Path


def prepare(source, output):
    events = {}
    for condition in ("ctrl", "stim"):
        path = source / condition / "liana_rank_aggregate_top.tsv"
        with path.open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if len(rows) != 250:
            raise ValueError(f"Expected 250 discovery candidates for {condition}")
        for row in rows:
            key = tuple(row[column] for column in ("source", "target", "ligand_complex", "receptor_complex"))
            if key not in events or float(row["magnitude_rank"]) < float(events[key]["magnitude_rank"]):
                events[key] = row
    selected = sorted(events.values(), key=lambda row: (
        float(row["magnitude_rank"]), row["source"], row["target"],
        row["ligand_complex"], row["receptor_complex"],
    ))
    with output.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    print(f"{len(selected)} unique candidates from the union of both top-250 tables.")


if __name__ == "__main__":
    prepare(*(Path(argument) for argument in sys.argv[1:]))
