from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Iterable, List

import numpy as np


def ensure_dir(path: os.PathLike | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def numeric_suffix(path: os.PathLike | str) -> int:
    stem = Path(path).stem
    m = re.search(r"(\d+)$", stem)
    if not m:
        raise ValueError(f"Cannot parse numeric suffix from file name: {path}")
    return int(m.group(1))


def sorted_sub_files(sub_dir: os.PathLike | str) -> List[Path]:
    files = list(Path(sub_dir).glob("sub_*.npy"))
    if not files:
        raise FileNotFoundError(f"No sub_*.npy files found under {sub_dir}")
    return sorted(files, key=numeric_suffix)


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    except Exception:
        pass


def assert_not_within(child: os.PathLike | str, parent: os.PathLike | str, name: str = "output path") -> None:
    child_p = Path(child).expanduser().resolve()
    parent_p = Path(parent).expanduser().resolve()
    try:
        child_p.relative_to(parent_p)
    except ValueError:
        return
    raise ValueError(f"{name} must not be inside source data_root. Got {child_p} under {parent_p}")
