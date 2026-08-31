from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from data_provider.dataset_ecgduo import CACHE_SUBJECTS, N_LEADS, _shape, _to_bcl_window


def _optional_dir(s: str | None) -> Path | None:
    if s is None or str(s).strip().lower() in {"", "none"}:
        return None
    return Path(s).resolve()


class AlignmentPretrainDataset(Dataset):
    """Merged raw ECG dataset with optional native-dimensional teacher features.

    Teacher features are never projected during extraction. TSFM features are saved
    as [M, D_tsfm] and ECGFM features as [M, D_ecgfm]. This dataset only validates
    native dimensions and exposes them for learnable student-side projection heads.
    """

    def __init__(self, data_roots: list[str], ts_dirs: list[str], ecgfm_dirs: list[str]):
        if not data_roots:
            raise ValueError("At least one data_root is required.")
        self.subjects: list[tuple[Path, Path | None, Path | None]] = []
        self.records: list[tuple[int, int]] = []
        self.ts_dim: int | None = None
        self.ecgfm_dim: int | None = None
        self._raw_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._ts_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._ecg_cache: OrderedDict[int, np.ndarray] = OrderedDict()

        for dataset_id, root_text in enumerate(data_roots):
            root = Path(root_text).resolve()
            label_path = root / "label" / "label.npy"
            if not label_path.exists():
                raise FileNotFoundError(f"Missing label file used only to enumerate subjects: {label_path}")
            n_subjects = int(_shape(label_path)[0])
            ts_dir = _optional_dir(ts_dirs[dataset_id] if dataset_id < len(ts_dirs) else None)
            ecg_dir = _optional_dir(ecgfm_dirs[dataset_id] if dataset_id < len(ecgfm_dirs) else None)
            if ts_dir is None and ecg_dir is None:
                raise ValueError("At least one teacher feature directory is required for each pretraining dataset.")

            for sid in range(1, n_subjects + 1):
                raw_path = root / "sub" / f"sub_{sid}.npy"
                if not raw_path.exists():
                    raise FileNotFoundError(f"Missing raw file: {raw_path}")
                raw_shape = _shape(raw_path)
                if len(raw_shape) != 3 or (raw_shape[1] != N_LEADS and raw_shape[2] != N_LEADS):
                    raise ValueError(f"{raw_path} must be [M,T,{N_LEADS}] or [M,{N_LEADS},T], got {raw_shape}")

                ts_path = ts_dir / f"sub_{sid}.npy" if ts_dir is not None else None
                ecg_path = ecg_dir / f"sub_{sid}.npy" if ecg_dir is not None else None
                for feat_path, name in ((ts_path, "TSFM"), (ecg_path, "ECGFM")):
                    if feat_path is None:
                        continue
                    if not feat_path.exists():
                        raise FileNotFoundError(f"Missing {name} feature: {feat_path}")
                    shp = _shape(feat_path)
                    if len(shp) != 2 or shp[0] != raw_shape[0]:
                        raise ValueError(f"{feat_path} must be native [M,D] aligned to raw {raw_shape}, got {shp}")
                    dim = int(shp[1])
                    if dim <= 0:
                        raise ValueError(f"Invalid {name} feature dim for {feat_path}: {dim}")
                    if name == "TSFM":
                        if self.ts_dim is None:
                            self.ts_dim = dim
                        elif self.ts_dim != dim:
                            raise ValueError(f"Inconsistent TSFM native dims: {self.ts_dim} vs {dim} at {feat_path}")
                    else:
                        if self.ecgfm_dim is None:
                            self.ecgfm_dim = dim
                        elif self.ecgfm_dim != dim:
                            raise ValueError(f"Inconsistent ECGFM native dims: {self.ecgfm_dim} vs {dim} at {feat_path}")

                subj_idx = len(self.subjects)
                self.subjects.append((raw_path, ts_path, ecg_path))
                for wid in range(raw_shape[0]):
                    self.records.append((subj_idx, wid))

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _cached(cache: OrderedDict[int, np.ndarray], key: int, path: Path) -> np.ndarray:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        cache[key] = arr
        while len(cache) > CACHE_SUBJECTS:
            cache.popitem(last=False)
        return arr

    def __getitem__(self, idx: int):
        subj_idx, wid = self.records[idx]
        raw_path, ts_path, ecg_path = self.subjects[subj_idx]
        raw = self._cached(self._raw_cache, subj_idx, raw_path)
        item = {"x": torch.from_numpy(_to_bcl_window(raw[wid]))}
        if ts_path is not None:
            ts = self._cached(self._ts_cache, subj_idx, ts_path)
            item["h_t"] = torch.from_numpy(np.asarray(ts[wid], dtype=np.float32).copy())
        if ecg_path is not None:
            ecg = self._cached(self._ecg_cache, subj_idx, ecg_path)
            item["h_e"] = torch.from_numpy(np.asarray(ecg[wid], dtype=np.float32).copy())
        return item
