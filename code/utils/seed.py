import os
import random

import numpy as np
import torch


def assert_reproducible_env(strict: bool = True):
    """Validate deterministic process env before CUDA work starts."""
    if not strict:
        return
    required = {
        "PYTHONHASHSEED": None,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "ALLOW_TF32": "0",
        "NVIDIA_TF32_OVERRIDE": "0",
    }
    bad = []
    for key, expected in required.items():
        val = os.environ.get(key)
        if val is None:
            bad.append(f"{key}=<missing>")
        elif expected is not None and val != expected:
            bad.append(f"{key}={val!r}, expected {expected!r}")
    if bad:
        raise RuntimeError(
            "Strict reproducibility check failed: " + ", ".join(bad) +
            ". Launch the paper workflow through `python ecgduo.py <stage>` or set these variables before Python starts."
        )


def seed_worker(worker_id: int):
    """Deterministic DataLoader worker init.

    PyTorch assigns each worker a reproducible initial seed when the DataLoader
    receives a fixed generator. We mirror that seed to numpy/random so any
    Python-side sampling in workers remains deterministic.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_torch_generator(seed: int):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


def set_seed(seed: int = 2026, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        # Must be present before CUDA/CuBLAS kernels are first used. Entry scripts
        # also export it before Python starts.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("ALLOW_TF32", "0")
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        assert_reproducible_env(strict=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:
            pass
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True
