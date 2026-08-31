"""Validate window-level teacher features and emit a reproducibility manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _optional(path: str | None) -> Path | None:
    return Path(path).expanduser().resolve() if path else None


def _inspect_feature(path: Path, expected_windows: int, *, full_finite_check: bool) -> tuple[int, str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing teacher feature: {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2 or array.shape[0] != expected_windows or array.shape[1] <= 0:
        raise ValueError(f"{path} must be [{expected_windows},D], got {array.shape}")
    if full_finite_check and not np.isfinite(array).all():
        raise ValueError(f"{path} contains NaN or Inf values")
    return int(array.shape[1]), str(array.dtype)


def build_manifest(
    data_root: str | Path,
    *,
    tsfm_dir: str | None = None,
    ecgfm_dir: str | None = None,
    full_finite_check: bool = False,
    expected_dtype: str | None = None,
) -> dict:
    data_root = Path(data_root).expanduser().resolve()
    teacher_dirs = {"tsfm": _optional(tsfm_dir), "ecgfm": _optional(ecgfm_dir)}
    teacher_dirs = {name: path for name, path in teacher_dirs.items() if path is not None}
    if not teacher_dirs:
        raise ValueError("Provide at least one of --tsfm_dir or --ecgfm_dir")

    labels = np.load(data_root / "label" / "label.npy", allow_pickle=False).reshape(-1)
    dimensions: dict[str, int] = {}
    dtypes: dict[str, str] = {}
    total_windows = 0
    for subject_id in range(1, len(labels) + 1):
        raw_path = data_root / "sub" / f"sub_{subject_id}.npy"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing raw ECG: {raw_path}")
        raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 3 or (raw.shape[1] != 12 and raw.shape[2] != 12):
            raise ValueError(f"{raw_path} must be [M,T,12] or [M,12,T], got {raw.shape}")
        windows = int(raw.shape[0])
        total_windows += windows
        for name, directory in teacher_dirs.items():
            dim, dtype = _inspect_feature(directory / f"sub_{subject_id}.npy", windows, full_finite_check=full_finite_check)
            if expected_dtype is not None and dtype != expected_dtype:
                raise ValueError(f"{name} feature dtype must be {expected_dtype}, got {dtype} at subject {subject_id}")
            if name in dimensions and dimensions[name] != dim:
                raise ValueError(f"Inconsistent {name} dimension: {dimensions[name]} vs {dim} at subject {subject_id}")
            if name in dtypes and dtypes[name] != dtype:
                raise ValueError(f"Inconsistent {name} dtype: {dtypes[name]} vs {dtype} at subject {subject_id}")
            dimensions[name] = dim
            dtypes[name] = dtype

    return {
        "schema_version": 1,
        "data_root": str(data_root),
        "subjects": int(len(labels)),
        "windows": total_windows,
        "teachers": {
            name: {"directory": str(directory), "dimension": dimensions[name], "dtype": dtypes[name]}
            for name, directory in teacher_dirs.items()
        },
        "finite_check": "full" if full_finite_check else "shape-only",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--tsfm_dir")
    parser.add_argument("--ecgfm_dir")
    parser.add_argument("--output")
    parser.add_argument("--full_finite_check", action="store_true")
    parser.add_argument("--expected_dtype", choices=["float32", "float16"])
    args = parser.parse_args()
    manifest = build_manifest(
        args.data_root,
        tsfm_dir=args.tsfm_dir,
        ecgfm_dir=args.ecgfm_dir,
        full_finite_check=args.full_finite_check,
        expected_dtype=args.expected_dtype,
    )
    text = json.dumps(manifest, indent=2) + "\n"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
