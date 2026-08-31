#!/usr/bin/env python
"""Download/check the Sundial TSFM backbone for ECGDuo.

Clean weight layout:
  WEIGHT_ROOT/sundial-base-128m/...
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.runtime import configure_runtime
configure_runtime()

from models.backbone_registry import NUMERICAL_BACKBONES, canonical_nb_model  # noqa: E402
from utils.console import ok, warn, kv  # noqa: E402

_WEIGHT_PATTERNS = (
    "model.safetensors",
    "pytorch_model.safetensors",
    "pytorch_model.bin",
    "model-*.safetensors",
    "pytorch_model-*.safetensors",
    "pytorch_model-*.bin",
)
_REMOTE_CODE_PREFIXES = ("modeling_", "configuration_")


@contextlib.contextmanager
def _quiet_external_download_logs(enabled: bool = True):
    if not enabled:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    with open(os.devnull, "w") as devnull:
        saved_stdout_fd = os.dup(1)
        saved_stderr_fd = os.dup(2)
        try:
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


def _has_weight_file(path: Path) -> bool:
    if not path.exists():
        return False
    return any(p.is_file() and p.stat().st_size > 0 for pat in _WEIGHT_PATTERNS for p in path.glob(pat))


def _has_remote_code_file(path: Path) -> bool:
    if not path.exists():
        return False
    return any(p.name.startswith(_REMOTE_CODE_PREFIXES) and p.stat().st_size > 0 for p in path.rglob("*.py"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_ready(
    local_dir: Path,
    *,
    expected_weight_file: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[bool, list[str]]:
    missing: list[str] = []
    if not local_dir.exists():
        return False, ["directory"]
    config = local_dir / "config.json"
    if not config.is_file() or config.stat().st_size <= 0:
        missing.append("config.json")
    else:
        try:
            payload = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("config root is not an object")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            missing.append("valid config.json")
    if not _has_weight_file(local_dir):
        missing.append("model weights")
    if expected_weight_file is not None and expected_sha256 is not None:
        expected_weight = local_dir / expected_weight_file
        if not expected_weight.is_file() or expected_weight.stat().st_size <= 0:
            missing.append(expected_weight_file)
        elif file_sha256(expected_weight) != expected_sha256.lower():
            missing.append(f"{expected_weight_file} SHA-256")
    if not _has_remote_code_file(local_dir):
        missing.append("trust_remote_code *.py files")
    return len(missing) == 0, missing


def _snapshot_download(
    repo_id: str,
    local_dir: Path,
    *,
    revision: str | None,
    force: bool,
    verbose: bool,
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError("Install huggingface_hub before downloading Sundial.") from e

    local_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(repo_id=repo_id, local_dir=str(local_dir), revision=revision, force_download=force)
    sig = inspect.signature(snapshot_download)
    kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    with _quiet_external_download_logs(enabled=not verbose):
        snapshot_download(**kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Download/check the Sundial backbone")
    parser.add_argument("--weight_root", type=str, default="./weights")
    parser.add_argument("--nb_model", type=str, default="sundial", choices=["sundial"])
    parser.add_argument("--revision", default=None, help="Immutable Hugging Face revision")
    parser.add_argument("--expected_sha256", default=None, help="Expected SHA-256 of model.safetensors")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nb_model = canonical_nb_model(args.nb_model)
    weight_root = Path(args.weight_root).expanduser().resolve()
    weight_root.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(os.environ.get("ECGDUO_TMP_ROOT", tempfile.gettempdir())).expanduser()
    tmp_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(tmp_root / "hf_cache"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    verbose = args.verbose or os.environ.get("VERBOSE_DOWNLOAD", "0") == "1"
    if not verbose:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("RUST_LOG", "error")

    nb = NUMERICAL_BACKBONES[nb_model]
    out_dir = weight_root / nb.local_dir

    print(f"==> Download/check TSFM backbone: nb={nb.name}, weight_root={weight_root}", flush=True)
    if verbose:
        kv([("HF_HOME", os.environ.get("HF_HOME")), ("nb_model", f"{nb.name} -> {nb.hf_id}")])

    ready, missing = snapshot_ready(
        out_dir,
        expected_weight_file="model.safetensors" if args.expected_sha256 else None,
        expected_sha256=args.expected_sha256,
    )
    if ready and not args.force:
        ok(f"Sundial snapshot ready: {out_dir}")
        return
    if out_dir.exists() and not args.force:
        warn(f"incomplete Sundial snapshot at {out_dir}; missing {missing}. Repairing.")

    repair_checksum = any("SHA-256" in item for item in missing)
    _snapshot_download(
        nb.hf_id,
        out_dir,
        revision=args.revision,
        force=args.force or repair_checksum,
        verbose=verbose,
    )
    ready, missing = snapshot_ready(
        out_dir,
        expected_weight_file="model.safetensors" if args.expected_sha256 else None,
        expected_sha256=args.expected_sha256,
    )
    if not ready:
        raise FileNotFoundError(f"Sundial snapshot is incomplete at {out_dir}; missing {missing}")
    ok(f"Sundial snapshot ready: {out_dir}")


if __name__ == "__main__":
    main()
