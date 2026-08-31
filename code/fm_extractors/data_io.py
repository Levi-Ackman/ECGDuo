from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .utils import numeric_suffix, sorted_sub_files
from utils.npy_io import read_npy_shape

N_LEADS_DEFAULT = 12


@dataclass(frozen=True)
class SubjectRecord:
    subject_id: int
    path: Path
    label: int
    num_windows: int


def load_labels(data_root: str | Path) -> np.ndarray:
    label_path = Path(data_root) / "label" / "label.npy"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")
    labels = np.load(label_path, allow_pickle=False)
    labels = np.asarray(labels).reshape(-1)
    if labels.ndim != 1:
        raise ValueError(f"label.npy must be 1D after reshape, got shape={labels.shape}")
    return labels.astype(np.int64)


def discover_subjects(data_root: str | Path, quick_count: bool = False) -> List[SubjectRecord]:
    data_root = Path(data_root)
    sub_dir = data_root / "sub"
    files = sorted_sub_files(sub_dir)
    labels = load_labels(data_root)

    id_to_path: dict[int, Path] = {}
    for path in files:
        sid = numeric_suffix(path)
        if sid in id_to_path:
            raise ValueError(f"Duplicate subject id {sid}: {id_to_path[sid]} and {path}")
        id_to_path[sid] = path
    expected_ids = set(range(1, len(labels) + 1))
    actual_ids = set(id_to_path.keys())
    missing = sorted(expected_ids - actual_ids)
    extra = sorted(actual_ids - expected_ids)
    if missing or extra:
        msg = []
        if missing:
            msg.append(f"missing sub files for subject IDs first={missing[:20]} total={len(missing)}")
        if extra:
            msg.append(f"extra sub files beyond label.npy first={extra[:20]} total={len(extra)}")
        raise ValueError("sub/*.npy and label/label.npy are not aligned under " f"{data_root}: " + "; ".join(msg))

    records: List[SubjectRecord] = []
    for sid in range(1, len(labels) + 1):
        path = id_to_path[sid]
        shape = read_npy_shape(path)
        nwin = int(shape[0]) if len(shape) >= 3 else 1
        records.append(SubjectRecord(subject_id=sid, path=path, label=int(labels[sid - 1]), num_windows=nwin))
    return records


def normalize_subject_array(arr: np.ndarray, n_leads: int = N_LEADS_DEFAULT) -> np.ndarray:
    """Convert a subject array to float32 [W, 12, T] without cropping, padding, or resampling."""
    x = np.asarray(arr)
    if x.ndim == 2:
        if x.shape[0] == n_leads:
            x = x[None, :, :]
        elif x.shape[1] == n_leads:
            x = np.transpose(x, (1, 0))[None, :, :]
        else:
            raise ValueError(f"2D ECG array must contain {n_leads} leads, got shape={x.shape}")
    elif x.ndim == 3:
        if x.shape[1] == n_leads:
            pass
        elif x.shape[2] == n_leads:
            x = np.transpose(x, (0, 2, 1))
        else:
            raise ValueError(f"3D ECG array must have a lead dimension of {n_leads}, got shape={x.shape}")
    else:
        raise ValueError(f"ECG subject array must be 2D or 3D, got shape={x.shape}")
    x = x.astype(np.float32, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_subject_windows(path: str | Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    return normalize_subject_array(arr)


def inspect_dataset(data_root: str | Path, max_subjects: int = 8) -> Dict:
    records = discover_subjects(data_root, quick_count=True)
    labels = np.array([r.label for r in records], dtype=np.int64)
    examples = []
    for r in records[:max_subjects]:
        raw_shape = read_npy_shape(r.path)
        try:
            raw = np.load(r.path, mmap_mode="r", allow_pickle=False)
            norm = normalize_subject_array(raw)
            norm_shape = list(norm.shape)
        except Exception as e:
            norm_shape = f"ERROR: {e}"
        examples.append({
            "subject_id": r.subject_id,
            "file": str(r.path),
            "raw_shape": list(raw_shape),
            "normalized_shape": norm_shape,
            "label": int(r.label),
            "num_windows": int(r.num_windows),
        })
    return {
        "data_root": str(data_root),
        "num_subjects": len(records),
        "num_windows": int(sum(r.num_windows for r in records)),
        "class_counts_subject": {str(int(k)): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
        "examples": examples,
    }
