from __future__ import annotations

import contextlib
import os
import sys
import warnings
from typing import Iterator


def configure_runtime() -> None:
    """Quiet and fast defaults shared by extraction/training scripts."""
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("ALLOW_TF32", "0")
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    warnings.simplefilter("ignore")
    for category in (FutureWarning, DeprecationWarning, UserWarning, RuntimeWarning, ResourceWarning):
        warnings.filterwarnings("ignore", category=category)

    try:
        import logging
        for name in (
            "transformers",
            "huggingface_hub",
            "fairseq",
            "fairseq_signals",
            "matplotlib",
            "urllib3",
        ):
            logging.getLogger(name).setLevel(logging.ERROR)
            logging.getLogger(name).propagate = False
    except Exception:
        pass

    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass

    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:
        pass

    try:
        import numpy as np
        np.seterr(all="ignore")
    except Exception:
        pass

    try:
        import torch
        allow_tf32 = os.environ.get("ALLOW_TF32", "0") == "1"
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        try:
            torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(max(1, int(os.environ.get("TORCH_INTEROP_THREADS", "1"))))
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("highest" if not allow_tf32 else "high")
        except Exception:
            pass
    except Exception:
        pass


@contextlib.contextmanager
def suppress_external_output(enabled: bool = True) -> Iterator[None]:
    """Silence noisy third-party stdout/stderr, including fd-level C/Python prints.

    Use this only around external model/download loaders. Project-owned progress
    and metric tables should be printed outside this context.
    """
    if not enabled:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout_fd, 1)
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)
