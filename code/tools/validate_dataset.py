"""Validate the common ECGDuo preprocessed-dataset contract."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


SUBJECT_RE = re.compile(r"sub_(\d+)\.npy$")


def _subject_files(sub_dir: Path) -> list[Path]:
    indexed: list[tuple[int, Path]] = []
    for path in sub_dir.iterdir():
        match = SUBJECT_RE.fullmatch(path.name)
        if match:
            indexed.append((int(match.group(1)), path))
        elif path.is_file():
            raise ValueError(f"Unexpected file in {sub_dir}: {path.name}")
    indexed.sort()
    expected = list(range(1, len(indexed) + 1))
    observed = [index for index, _ in indexed]
    if observed != expected:
        raise ValueError(f"Subject files must be contiguous and 1-based; got {observed[:10]}")
    return [path for _, path in indexed]


def validate_dataset(root: str | Path, *, full_finite_check: bool = False) -> dict:
    root = Path(root).expanduser().resolve()
    label_path = root / "label" / "label.npy"
    meta_path = root / "meta.csv"
    sub_dir = root / "sub"
    for path in (label_path, meta_path, sub_dir):
        if not path.exists():
            raise FileNotFoundError(f"Missing required dataset artifact: {path}")

    labels = np.load(label_path, allow_pickle=False)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"label.npy must be a one-dimensional integer array, got {labels.shape} {labels.dtype}")
    files = _subject_files(sub_dir)
    if len(files) != len(labels):
        raise ValueError(f"Found {len(files)} subject files but {len(labels)} labels")

    window_lengths: set[int] = set()
    total_windows = 0
    for path in files:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 3 or (array.shape[1] != 12 and array.shape[2] != 12):
            raise ValueError(f"{path.name} must be [M,T,12] or [M,12,T], got {array.shape}")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError(f"{path.name} must contain numeric ECG samples, got {array.dtype}")
        if array.shape[0] == 0:
            raise ValueError(f"{path.name} contains no ECG windows")
        total_windows += int(array.shape[0])
        window_lengths.add(int(array.shape[2] if array.shape[1] == 12 else array.shape[1]))
        if full_finite_check and not np.isfinite(array).all():
            raise ValueError(f"{path.name} contains NaN or Inf values")

    with meta_path.open("r", encoding="utf-8-sig", newline="") as handle:
        meta_rows = list(csv.DictReader(handle))
    required_meta = {"label_id", "label_abbr", "label_name", "fs_hz", "segment_sec"}
    if not meta_rows or not required_meta.issubset(meta_rows[0]):
        raise ValueError(f"meta.csv must include {sorted(required_meta)}")
    meta_ids = sorted(int(row["label_id"]) for row in meta_rows)
    if meta_ids != list(range(len(meta_ids))):
        raise ValueError(f"meta.csv label_id values must be contiguous from zero, got {meta_ids}")
    unknown = sorted(set(int(x) for x in labels) - set(meta_ids))
    if unknown:
        raise ValueError(f"label.npy contains ids absent from meta.csv: {unknown}")
    sampling_values = {float(row["fs_hz"]) for row in meta_rows}
    segment_values = {float(row["segment_sec"]) for row in meta_rows}
    if len(sampling_values) != 1 or len(segment_values) != 1:
        raise ValueError("meta.csv must define one sampling rate and one segment length for all classes")
    sampling_hz = next(iter(sampling_values))
    segment_sec = next(iter(segment_values))
    expected_length_float = sampling_hz * segment_sec
    expected_length = int(round(expected_length_float))
    if sampling_hz <= 0 or segment_sec <= 0 or abs(expected_length_float - expected_length) > 1e-9:
        raise ValueError(f"Invalid sampling/segment contract: fs_hz={sampling_hz}, segment_sec={segment_sec}")
    if window_lengths != {expected_length}:
        raise ValueError(f"ECG windows must contain exactly fs_hz*segment_sec={expected_length} samples, got {sorted(window_lengths)}")

    return {
        "root": str(root),
        "subjects": len(files),
        "windows": total_windows,
        "classes": len(set(int(x) for x in labels)),
        "sampling_hz": sampling_hz,
        "segment_sec": segment_sec,
        "window_lengths": sorted(window_lengths),
        "finite_check": "full" if full_finite_check else "shape-only",
    }


def validate_against_contract(report: dict, contract_path: str | Path, dataset: str) -> None:
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8"))
    if dataset not in contract.get("datasets", {}):
        raise KeyError(f"Dataset {dataset!r} is absent from {contract_path}")
    expected = contract["datasets"][dataset]
    comparisons = {
        "subjects": (report["subjects"], expected["subjects"]),
        "ecgs/windows": (report["windows"], expected["ecgs"]),
        "sampling_hz": (report["sampling_hz"], expected["sampling_hz"]),
        "segment_sec": (report["segment_sec"], contract["window_seconds"]),
    }
    if "classes" in expected:
        comparisons["classes"] = (report["classes"], expected["classes"])
    mismatches = [f"{name}: observed={observed}, expected={target}" for name, (observed, target) in comparisons.items() if observed != target]
    if mismatches:
        raise ValueError(f"{dataset} does not match the locked paper data contract:\n- " + "\n- ".join(mismatches))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--full_finite_check", action="store_true")
    parser.add_argument("--contract", help="Optional locked dataset-contract JSON")
    parser.add_argument("--dataset", help="Dataset key used with --contract")
    args = parser.parse_args()
    if bool(args.contract) != bool(args.dataset):
        parser.error("--contract and --dataset must be supplied together")
    report = validate_dataset(args.data_root, full_finite_check=args.full_finite_check)
    if args.contract:
        validate_against_contract(report, args.contract, args.dataset)
        report["paper_contract"] = "matched"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
