#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.runtime import configure_runtime
configure_runtime()

from fm_extractors.fm_backbones import canonical_fm_name


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepend_pythonpath(path: Path) -> None:
    path = path.expanduser().resolve()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    old = os.environ.get("PYTHONPATH", "")
    if str(path) not in old.split(os.pathsep):
        os.environ["PYTHONPATH"] = str(path) + (os.pathsep + old if old else "")


def _subprocess_can_import(module: str, extra_path: Path | None = None) -> bool:
    env = os.environ.copy()
    if extra_path is not None:
        old = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(extra_path) + (os.pathsep + old if old else "")
    code = f"import {module}; print('ok')"
    proc = subprocess.run([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.returncode == 0


def _ensure_ecgfm_runtime(weight_root: Path) -> None:
    lib_root = weight_root / "Lib"
    repo_dir = lib_root / "fairseq-signals"

    if repo_dir.exists() and (repo_dir / "fairseq_signals").exists():
        _prepend_pythonpath(repo_dir)
        if _subprocess_can_import("fairseq_signals", repo_dir):
            print(f"[OK] fairseq_signals runtime ready: {repo_dir}")
            return

    if _subprocess_can_import("fairseq_signals"):
        print("[OK] fairseq_signals runtime ready")
        return

    lib_root.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        print(f"[INFO] fairseq_signals not found; cloning runtime to {repo_dir}")
        subprocess.run([
            "git", "clone", "--depth", "1",
            "https://github.com/Jwoo5/fairseq-signals.git",
            str(repo_dir),
        ], check=True)
    else:
        print(f"[INFO] reuse fairseq-signals source: {repo_dir}")

    _prepend_pythonpath(repo_dir)
    if _subprocess_can_import("fairseq_signals", repo_dir):
        print(f"[OK] fairseq_signals runtime ready via PYTHONPATH: {repo_dir}")
        return

    print("[INFO] installing fairseq_signals into the current Python environment")
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(repo_dir)], check=True)
    if not _subprocess_can_import("fairseq_signals", repo_dir):
        raise RuntimeError(
            "fairseq_signals could not be imported after cloning/installing. "
            f"Python: {sys.executable}; source: {repo_dir}"
        )
    print(f"[OK] fairseq_signals runtime ready: {repo_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Download/check ECG foundation-model weights for ECGDuo")
    p.add_argument("--model", required=True, choices=["ecgfm", "ecgfounder"])
    p.add_argument("--weight_root", default="./weights")
    p.add_argument("--revision", default=None, help="Immutable Hugging Face revision")
    p.add_argument("--expected_sha256", default=None, help="Expected checkpoint SHA-256")
    args = p.parse_args()

    model = canonical_fm_name(args.model)
    weight_root = Path(args.weight_root).expanduser().resolve()
    os.environ["ECG_WEIGHT_ROOT"] = str(weight_root)
    weight_root.mkdir(parents=True, exist_ok=True)

    if model == "ecgfm":
        out = weight_root / "ecgfm-base"
        ckpt = out / "mimic_iv_ecg_physionet_pretrained.pt"
        yaml = out / "mimic_iv_ecg_physionet_pretrained.yaml"
        if not ckpt.is_file() or ckpt.stat().st_size <= 0:
            from huggingface_hub import hf_hub_download
            out.mkdir(parents=True, exist_ok=True)
            hf_hub_download(repo_id="wanglab/ecg-fm", filename=ckpt.name, local_dir=str(out))
            try:
                hf_hub_download(repo_id="wanglab/ecg-fm", filename=yaml.name, local_dir=str(out))
            except Exception:
                pass
        if not ckpt.is_file() or ckpt.stat().st_size <= 0:
            raise FileNotFoundError(f"ECG-FM checkpoint is missing or empty: {ckpt}")
        print(f"[OK] ECG-FM checkpoint ready: {ckpt}")
        _ensure_ecgfm_runtime(weight_root)
        return

    if model == "ecgfounder":
        out = weight_root / "ecgfounder-base"
        ckpt = out / "12_lead_ECGFounder.pth"
        checksum_ok = (
            ckpt.is_file()
            and ckpt.stat().st_size > 0
            and (args.expected_sha256 is None or _file_sha256(ckpt) == args.expected_sha256.lower())
        )
        if checksum_ok:
            print(f"[OK] ECGFounder checkpoint ready: {ckpt}")
            return
        from huggingface_hub import hf_hub_download
        out.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id="PKUDigitalHealth/ECGFounder",
            filename=ckpt.name,
            revision=args.revision,
            local_dir=str(out),
            force_download=ckpt.is_file(),
        )
        if not ckpt.is_file() or ckpt.stat().st_size <= 0:
            raise FileNotFoundError(f"ECGFounder checkpoint is missing or empty after download: {ckpt}")
        if args.expected_sha256 is not None and _file_sha256(ckpt) != args.expected_sha256.lower():
            raise ValueError(f"ECGFounder checkpoint SHA-256 mismatch: {ckpt}")
        print(f"[OK] ECGFounder checkpoint ready: {ckpt}")
        return

    raise ValueError(model)


if __name__ == "__main__":
    main()
