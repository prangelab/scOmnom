"""Prepare public PBMC10k raw counts and run CellBender 0.3.0 with Singularity.

Run --download to acquire the raw matrix. Add --pull-image to acquire the
pinned container, and --run-cellbender inside an allocated NVIDIA GPU job.
An existing reviewed SIF can instead be supplied with --image.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request


SAMPLE = "pbmc_10k_v3"
RAW_URL = "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_raw_feature_bc_matrix.tar.gz"
RAW_BYTES = 151047538
RAW_SHA256 = "d534356646e968a6f7c8886eeac48cc6108685ff7fe02b71d631d3516d84cb90"
IMAGE_URI = "docker://us.gcr.io/broad-dsde-methods/cellbender@sha256:3963bdd8f7bee97b790743ad5642faf04c6edab84fe19f3acaebb5c28af75467"
REVIEWED_SIF_SHA256 = "743fcd09a65e1889d06361aeada22afcbeca40a9878f69b1f557ca46b4e8fe17"
FILES = ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz")
RAW_RELATIVE = f"raw/{SAMPLE}.raw_feature_bc_matrix"
CB_RELATIVE = f"cellbender/{SAMPLE}.cellbender_filtered.output"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)


def acquire(source_dir, download):
    source_dir.mkdir(parents=True, exist_ok=True)
    path = source_dir / RAW_URL.rsplit("/", 1)[1]
    if path.is_symlink():
        raise ValueError(f"Source must be a regular file: {path}")
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}. Use --download to fetch the public matrix.")
        partial = path.with_name(path.name + ".partial")
        request = urllib.request.Request(RAW_URL, headers={"User-Agent": "Mozilla/5.0 scOmnom-tutorial/1.0"})
        created = False
        try:
            with partial.open("xb") as output:
                created = True
                with urllib.request.urlopen(request, timeout=120) as response:
                    written = 0
                    while block := response.read(8 * 1024 * 1024):
                        written += len(block)
                        if written > RAW_BYTES:
                            raise ValueError("Raw download exceeds the pinned file size")
                        output.write(block)
            verify_archive(partial)
            os.link(partial, path)
        finally:
            if created:
                partial.unlink(missing_ok=True)
    verify_archive(path)
    return path


def verify_archive(path):
    if path.stat().st_size != RAW_BYTES or sha256(path) != RAW_SHA256:
        raise ValueError(f"PBMC10k source size or SHA256 mismatch: {path}")


def extract_raw(path, target):
    prefix = "raw_feature_bc_matrix/"
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        regular = [member for member in members if member.isfile()]
        if sorted(m.name for m in regular) != sorted(prefix + name for name in FILES):
            raise ValueError("Unexpected or duplicate raw-matrix archive entries")
        if any(not (m.isfile() or (m.isdir() and m.name.rstrip("/") == prefix.rstrip("/"))) for m in members):
            raise ValueError("Unexpected archive directory, link or special entry")
        target.mkdir(parents=True)
        for name in FILES:
            with archive.extractfile(prefix + name) as source, (target / name).open("xb") as output:
                shutil.copyfileobj(source, output)
    with gzip.open(target / "matrix.mtx.gz", "rt") as stream:
        if stream.readline().strip() != "%%MatrixMarket matrix coordinate integer general":
            raise ValueError("Expected an integer Matrix Market count matrix")
        genes, barcodes, nonzeros = map(int, next(line for line in stream if not line.startswith("%")).split())
    for name, expected in (("features.tsv.gz", genes), ("barcodes.tsv.gz", barcodes)):
        with gzip.open(target / name, "rt") as stream:
            if sum(1 for _ in stream) != expected:
                raise ValueError(f"Matrix axis length mismatch: {name}")
    return {"n_features": genes, "n_barcodes": barcodes, "nonzeros_header": nonzeros}


def inventory(root):
    return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "staging_manifest.json"]


def verify_prepared(root):
    manifest = json.loads((root / "staging_manifest.json").read_text())
    if manifest["dataset"] != SAMPLE or manifest["raw_source"]["sha256"] != RAW_SHA256:
        raise ValueError("Prepared input belongs to a different source")
    for record in manifest["output_files"]:
        relative = Path(record["path"])
        path = root / relative
        if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid prepared-file reference")
        if path.is_symlink() or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Prepared input changed: {relative}")
    required = {f"{RAW_RELATIVE}/{name}" for name in FILES} | {"metadata/pbmc_10k_v3.metadata.tsv"}
    if manifest["cellbender_performed"]:
        required.add(f"{CB_RELATIVE}/{SAMPLE}.cellbender_out_filtered.h5")
    recorded = [record["path"] for record in manifest["output_files"]]
    if len(recorded) != len(set(recorded)) or not required.issubset(recorded):
        raise ValueError("Prepared manifest omits a required file or contains duplicate records")
    return manifest


def prepare(source_dir, output_dir, *, download=False):
    if output_dir.exists():
        return verify_prepared(output_dir)
    archive = acquire(source_dir, download)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    try:
        dimensions = extract_raw(archive, staging / RAW_RELATIVE)
        metadata = staging / "metadata/pbmc_10k_v3.metadata.tsv"
        metadata.parent.mkdir()
        metadata.write_text("sample_id\tdataset_id\tspecies\ttissue\n"
                            "pbmc_10k_v3\tpbmc_10k_v3\thuman\tpbmc\n")
        manifest = {"dataset": SAMPLE, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "raw_source": {"url": RAW_URL, "bytes": RAW_BYTES, "sha256": RAW_SHA256},
                    "raw_matrix_dir": RAW_RELATIVE, "metadata_tsv": str(metadata.relative_to(staging)),
                    "raw_dimensions": dimensions, "cellbender_performed": False,
                    "preparation_script_sha256": sha256(Path(__file__)),
                    "output_files": inventory(staging)}
        write_json(staging / "staging_manifest.json", manifest)
        if output_dir.exists():
            raise FileExistsError(output_dir)
        staging.rename(output_dir)
        return manifest
    except BaseException:
        shutil.rmtree(staging)
        raise


def image_identity(image, runtime, *, pull=False):
    receipt = image.with_name(image.name + ".provenance.json")
    if not image.exists():
        if not pull:
            raise FileNotFoundError(f"Missing image: {image}. Prepare it with --pull-image.")
        image.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".cellbender-image-", dir=image.parent) as directory:
            candidate = Path(directory) / "cellbender.sif"
            subprocess.run([runtime, "pull", str(candidate), IMAGE_URI], check=True)
            record = {"uri": IMAGE_URI, "sha256": sha256(candidate)}
            if receipt.exists():
                raise FileExistsError(receipt)
            os.link(candidate, image)
            write_json(receipt, record)
    digest = sha256(image)
    if digest == REVIEWED_SIF_SHA256:
        return {"sha256": digest, "source": "Previously reviewed CellBender 0.3.0 SIF"}
    if receipt.is_file():
        record = json.loads(receipt.read_text())
        if record.get("uri") == IMAGE_URI and record.get("sha256") == digest:
            return record
    raise ValueError("Image differs from the reviewed SIF and has no matching pinned-source receipt")


def validate_cellbender(path, raw_dir):
    import h5py
    import numpy as np

    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        genes, cells = map(int, matrix["shape"][:])
        barcodes = matrix["barcodes"].asstr()[:].tolist()
        ids = matrix["features/id"].asstr()[:].tolist()
        names = matrix["features/name"].asstr()[:].tolist()
        types = matrix["features/feature_type"].asstr()[:].tolist()
        values = matrix["data"][:]
        pointers = matrix["indptr"][:]
        indices = matrix["indices"][:]
    with gzip.open(raw_dir / "features.tsv.gz", "rt") as stream:
        features = list(csv.reader(stream, delimiter="\t"))
    if (genes != len(ids) or len(ids) != len(set(ids))
            or list(zip(ids, names, types)) != [tuple(row) for row in features]):
        raise ValueError("CellBender feature identities differ from the raw matrix")
    if cells != len(barcodes) or not cells or len(barcodes) != len(set(barcodes)):
        raise ValueError("Invalid CellBender barcode axis")
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.equal(values, np.rint(values)).all()):
        raise ValueError("CellBender output contains invalid count values")
    if (len(pointers) != cells + 1 or pointers[0] != 0 or pointers[-1] != len(values)
            or (np.diff(pointers) < 0).any() or len(indices) != len(values)
            or (indices < 0).any() or (indices >= genes).any()):
        raise ValueError("Invalid CellBender sparse matrix structure")
    missing = set(barcodes)
    with gzip.open(raw_dir / "barcodes.tsv.gz", "rt") as stream:
        for line in stream:
            missing.discard(line.rstrip("\r\n"))
    if missing:
        raise ValueError("CellBender called a barcode absent from the raw matrix")
    barcode_hash = hashlib.sha256(("\n".join(sorted(barcodes)) + "\n").encode()).hexdigest()
    return {"n_cells": cells, "n_features": genes, "total_counts": int(values.sum()),
            "barcode_set_sha256": barcode_hash}


def run_cellbender(root, image, runtime="singularity"):
    manifest = verify_prepared(root)
    if manifest["cellbender_performed"]:
        return manifest
    identity = image_identity(image, runtime)
    run = root / "cellbender_run"
    run.mkdir()
    prefix = [runtime, "exec", "--nv", "--cleanenv", "--no-home",
              "--bind", f"{root / RAW_RELATIVE}:/input:ro", "--bind", f"{run}:/output"]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        prefix += ["--env", "CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"]]
    prefix += [str(image)]
    commands = [prefix + ["cellbender", "--version"],
                prefix + ["python", "-c", "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"],
                prefix + ["cellbender", "remove-background", "--cuda", "--input", "/input",
                          "--output", f"/output/{SAMPLE}.cellbender_out.h5"]]
    write_json(run / "execution.json", {"image": identity, "commands": commands,
                                        "runner_sha256": sha256(Path(__file__)),
                                        "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        for number, command in enumerate(commands):
            with (run / f"command_{number}.stdout.log").open("xb") as stdout, \
                    (run / f"command_{number}.stderr.log").open("xb") as stderr:
                subprocess.run(command, cwd=run, stdout=stdout, stderr=stderr, check=True)
            if number == 0 and (run / "command_0.stdout.log").read_text().strip() != "0.3.0":
                raise ValueError("Expected CellBender 0.3.0")
        for suffix in (".h5", "_filtered.h5", "_cell_barcodes.csv", "_metrics.csv", "_report.html", ".log"):
            if not (run / f"{SAMPLE}.cellbender_out{suffix}").is_file():
                raise ValueError(f"Missing CellBender output: {suffix}")
        filtered = run / f"{SAMPLE}.cellbender_out_filtered.h5"
        summary = validate_cellbender(filtered, root / RAW_RELATIVE)
        called = (run / f"{SAMPLE}.cellbender_out_cell_barcodes.csv").read_text().splitlines()
        called_hash = hashlib.sha256(("\n".join(sorted(called)) + "\n").encode()).hexdigest()
        if (len(called) != summary["n_cells"] or len(called) != len(set(called))
                or called_hash != summary["barcode_set_sha256"]):
            raise ValueError("CellBender called-barcode file differs from its matrix")
        verify_prepared(root)
        if image_identity(image, runtime) != identity:
            raise ValueError("CellBender image changed during execution")
        target = root / CB_RELATIVE
        target.mkdir(parents=True)
        shutil.copyfile(filtered, target / filtered.name)
        if sha256(target / filtered.name) != sha256(filtered):
            raise ValueError("Staged CellBender output differs")
        manifest.update(cellbender_performed=True, cellbender_summary=summary,
                        cellbender_dir=CB_RELATIVE, cellbender_image=identity,
                        cellbender_runner_sha256=sha256(Path(__file__)),
                        cellbender_output_review="Native report and convergence require review before analysis")
        manifest["output_files"] = inventory(root)
        write_json(root / "staging_manifest.json", manifest)
        return manifest
    except BaseException as error:
        write_json(run / "failure.json", {"type": type(error).__name__, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("source_10x"))
    parser.add_argument("--output-dir", type=Path, default=Path("input"))
    parser.add_argument("--download", action="store_true", help="Download the pinned public raw matrix")
    parser.add_argument("--image", type=Path, help="Existing reviewed SIF or a SIF created with --pull-image")
    parser.add_argument("--pull-image", action="store_true", help="Acquire the pinned Broad image as a separate setup action")
    parser.add_argument("--run-cellbender", action="store_true", help="Run CellBender inside an allocated NVIDIA GPU job")
    parser.add_argument("--runtime", default="singularity", help="Container executable, e.g. singularity or apptainer")
    args = parser.parse_args()
    source, output = args.source_dir.expanduser().resolve(), args.output_dir.expanduser().resolve()
    image = args.image.expanduser().resolve() if args.image else source / "cellbender_0.3.0.sif"
    if args.pull_image:
        identity = image_identity(image, args.runtime, pull=True)
        if not args.download and not args.run_cellbender:
            print(json.dumps(identity, indent=2))
            return
    manifest = prepare(source, output, download=args.download)
    if args.run_cellbender:
        manifest = run_cellbender(output, image, args.runtime)
    print(json.dumps({key: manifest[key] for key in ("dataset", "raw_dimensions", "cellbender_performed")}, indent=2))


if __name__ == "__main__":
    main()
