from __future__ import annotations
from pathlib import Path

import numpy as np
from numpy.lib import format as npy_format


def read_npy_shape(path: str | Path) -> tuple[int, ...]:
    """Read a .npy shape from the header without mmaping/loading the array body."""
    path = Path(path)
    with path.open("rb") as f:
        version = npy_format.read_magic(f)
        if version == (1, 0):
            shape, _, _ = npy_format.read_array_header_1_0(f)
        elif version in {(2, 0), (3, 0)}:
            shape, _, _ = npy_format.read_array_header_2_0(f)
        else:
            raise ValueError(f"Unsupported .npy version {version} for {path}")
    return tuple(int(x) for x in shape)


def pool_leads_to_2d(feat: np.ndarray, *, n_leads: int = 12) -> np.ndarray:
    """Average the ECG lead axis if present; keep the native feature dimension."""
    x = np.asarray(feat)
    if x.ndim == 2:
        return np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim != 3:
        raise ValueError(f"Feature must be [M,D], [M,12,D], or [M,D,12], got {x.shape}")
    if x.shape[1] == n_leads:
        x = x.mean(axis=1)
    elif x.shape[2] == n_leads:
        x = x.mean(axis=2)
    else:
        raise ValueError(f"Cannot locate {n_leads}-lead axis in feature shape {x.shape}")
    return np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)


def atomic_save_npy(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    if tmp.exists():
        tmp.unlink()
    np.save(tmp, arr)
    tmp.replace(path)
