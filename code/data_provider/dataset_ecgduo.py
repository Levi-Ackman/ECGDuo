from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from utils.npy_io import read_npy_shape

N_LEADS = 12
CACHE_SUBJECTS = 4



def _shape(path: Path) -> tuple[int, ...]:
    return read_npy_shape(path)


def _to_bcl_window(x: np.ndarray) -> np.ndarray:
    """Return a single ECG window as float32 [12,T]."""
    if x.ndim != 2:
        raise ValueError(f"ECG window must be 2D, got {x.shape}")
    if x.shape[0] == N_LEADS:
        out = x
    elif x.shape[1] == N_LEADS:
        out = x.T
    else:
        raise ValueError(f"ECG window must be [12,T] or [T,12], got {x.shape}")
    out = np.nan_to_num(out.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    # Always return a writable contiguous array; memmap slices can be read-only and
    # would trigger PyTorch non-writable NumPy array warnings.
    return np.array(out, dtype=np.float32, copy=True, order="C")


class RawECGDataset(Dataset):
    """Raw ECG + label dataset for frozen-encoder classifier-head tuning."""

    def __init__(self, data_root: str, split: str, split_dir: str):
        self.data_root = Path(data_root).resolve()
        self.split = str(split)
        self.split_dir = Path(split_dir).resolve()
        subject_path = self.split_dir / f"{split}_subjects.npy"
        label_path = self.data_root / "label" / "label.npy"
        if not subject_path.exists():
            raise FileNotFoundError(f"Missing split file: {subject_path}")
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label file: {label_path}")
        self.subjects = np.load(subject_path, allow_pickle=False).astype(int).tolist()
        self.labels = np.load(label_path, allow_pickle=False).astype(int).reshape(-1)
        self.raw_paths: dict[int, Path] = {}
        self.index: list[tuple[int, int]] = []
        for sid in self.subjects:
            raw_path = self.data_root / "sub" / f"sub_{sid}.npy"
            if not raw_path.exists():
                raise FileNotFoundError(f"Missing raw file for sub_{sid}: {raw_path}")
            raw_shape = _shape(raw_path)
            if len(raw_shape) != 3 or (raw_shape[1] != N_LEADS and raw_shape[2] != N_LEADS):
                raise ValueError(f"{raw_path} must be [M,T,12] or [M,12,T], got {raw_shape}")
            if sid < 1 or sid > len(self.labels):
                raise ValueError(f"Subject id {sid} is out of label range 1..{len(self.labels)}")
            self.raw_paths[sid] = raw_path
            for wid in range(raw_shape[0]):
                self.index.append((sid, wid))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.index)

    def _raw(self, sid: int):
        if sid in self._cache:
            self._cache.move_to_end(sid)
            return self._cache[sid]
        arr = np.load(self.raw_paths[sid], mmap_mode="r", allow_pickle=False)
        self._cache[sid] = arr
        while len(self._cache) > CACHE_SUBJECTS:
            self._cache.popitem(last=False)
        return arr

    def __getitem__(self, idx: int):
        sid, wid = self.index[idx]
        raw = self._raw(sid)
        return {
            "x": torch.from_numpy(_to_bcl_window(raw[wid])),
            "y": torch.tensor(int(self.labels[sid - 1]), dtype=torch.long),
            "sid": torch.tensor(sid, dtype=torch.long),
            "wid": torch.tensor(wid, dtype=torch.long),
        }


def ecgduo_collate(batch: list[dict]):
    max_len = max(int(b["x"].shape[-1]) for b in batch)
    xs = []
    for b in batch:
        x = b["x"]
        pad = max_len - int(x.shape[-1])
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, pad))
        xs.append(x)
    out = {"x": torch.stack(xs, dim=0)}
    for key in ("y", "sid", "wid"):
        if key in batch[0]:
            out[key] = torch.stack([b[key] for b in batch], dim=0)
    for key in ("h_t", "h_e"):
        vals = [b[key] for b in batch if key in b]
        if vals:
            out[key] = torch.stack(vals, dim=0)
    return out
