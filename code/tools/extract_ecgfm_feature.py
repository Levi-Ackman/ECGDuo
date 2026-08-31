#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.runtime import configure_runtime, suppress_external_output
configure_runtime()

import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from fm_extractors.data_io import discover_subjects, load_subject_windows
from fm_extractors.fm_backbones import FMFeatureExtractor, canonical_fm_name
from fm_extractors.utils import assert_not_within, ensure_dir, set_global_seed
from utils.npy_io import atomic_save_npy, read_npy_shape


def _prepend_local_fairseq(weight_root: str) -> None:
    import os
    import sys
    repo = Path(weight_root).expanduser().resolve() / "Lib" / "fairseq-signals"
    if (repo / "fairseq_signals").exists():
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        old = os.environ.get("PYTHONPATH", "")
        if str(repo) not in old.split(os.pathsep):
            os.environ["PYTHONPATH"] = str(repo) + (os.pathsep + old if old else "")
    os.environ["ECG_WEIGHT_ROOT"] = str(Path(weight_root).expanduser().resolve())


def default_model_ref(model_name: str, weight_root: str) -> str:
    family = canonical_fm_name(model_name)
    base = Path(weight_root)
    if family == "ecgfm":
        p = base / "ecgfm-base"
        ckpt = p / "mimic_iv_ecg_physionet_pretrained.pt"
        return str(ckpt if ckpt.is_file() and ckpt.stat().st_size > 0 else p)
    if family == "ecgfounder":
        return str(base / "ecgfounder-base" / "12_lead_ECGFounder.pth")
    raise ValueError(model_name)


def parse_gpus(gpus: str) -> List[int]:
    if not gpus or gpus.lower() in {"cpu", "none"}:
        return []
    return [int(x) for x in gpus.split(",") if x.strip() != ""]


def preflight_model(args):
    args.model_family = canonical_fm_name(args.model)
    model_ref = args.model_ref or default_model_ref(args.model, args.weight_root)
    if args.model_family == "ecgfm":
        _prepend_local_fairseq(args.weight_root)
        try:
            import fairseq_signals  # noqa: F401
        except Exception as e:
            raise RuntimeError(
                "ECGFM requires fairseq_signals, but it is not importable. "
                "Run `python tools/download_fm_weights.py --model ecgfm --weight_root <WEIGHT_ROOT>` first. "
                "If the source already exists under <WEIGHT_ROOT>/Lib/fairseq-signals, this extractor will add it to PYTHONPATH before spawning workers."
            ) from e
        p = Path(model_ref).expanduser()
        if p.is_file() and p.stat().st_size > 0:
            return str(p)
        if p.is_dir():
            candidates = ["mimic_iv_ecg_physionet_pretrained.pt", "mimic_iv_ecg_finetuned.pt"]
            for name in candidates:
                if (p / name).is_file() and (p / name).stat().st_size > 0:
                    return str(p / name)
            pts = sorted(p.glob("*.pt"))
            if len(pts) == 1:
                return str(pts[0])
            raise FileNotFoundError(f"Missing ECG-FM checkpoint under {p}; expected mimic_iv_ecg_physionet_pretrained.pt")
        if str(model_ref).endswith(".pt") and (not p.is_file() or p.stat().st_size <= 0):
            raise FileNotFoundError(f"Missing ECG-FM checkpoint: {p}")
    if args.model_family == "ecgfounder":
        p = Path(model_ref).expanduser()
        if p.is_dir():
            checkpoint = p / "12_lead_ECGFounder.pth"
            ok = checkpoint.is_file() and checkpoint.stat().st_size > 0
            if not ok:
                raise FileNotFoundError(f"Missing ECGFounder checkpoint under {p}; expected 12_lead_ECGFounder.pth")
        elif p.suffix == ".pth" and (not p.is_file() or p.stat().st_size <= 0):
            raise FileNotFoundError(f"Missing ECGFounder checkpoint: {p}")
    return model_ref


def run_worker(rank: int, world_size: int, gpu_ids: List[int], args):
    set_global_seed(args.seed + rank, deterministic=True)
    if gpu_ids:
        device = torch.device(f"cuda:{gpu_ids[rank]}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    records = discover_subjects(args.data_root, quick_count=True)
    out_dir = ensure_dir(args.out_dir)
    model_ref = args.model_ref or default_model_ref(args.model, args.weight_root)
    with suppress_external_output(True):
        extractor = FMFeatureExtractor(
            name=args.model,
            model_ref=model_ref,
            device=device,
            local_files_only=args.local_files_only,
        )

    shard = [r for i, r in enumerate(records) if i % world_size == rank]
    skipped = 0
    # Match TSFM logging style: only rank 0 owns a visible progress bar;
    # all other workers run silently to avoid interleaved tqdm lines.
    pbar = tqdm(
        shard,
        desc=f"ECGFM-{args.model_family}",
        position=0,
        dynamic_ncols=True,
        disable=(rank != 0),
    )
    for rec in pbar:
        out_path = out_dir / f"sub_{rec.subject_id}.npy"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            x = load_subject_windows(rec.path)  # [W,12,T]
            feats = []
            for start in range(0, x.shape[0], args.batch_size):
                batch = torch.from_numpy(x[start:start + args.batch_size])
                with suppress_external_output(True):
                    emb = extractor.encode(batch)
                feats.append(emb.numpy())
            feat = np.concatenate(feats, axis=0).astype(np.float32, copy=False)
            if feat.ndim != 2:
                raise RuntimeError(f"Native ECGFM feature must be [M,D_ecgfm], got {feat.shape}")
            if not np.isfinite(feat).all():
                raise FloatingPointError(f"Non-finite feature detected for {rec.path}")
            dtype = np.float16 if args.save_dtype == "float16" else np.float32
            atomic_save_npy(out_path, feat.astype(dtype, copy=False))
        except Exception as e:
            if args.strict:
                raise


def _complete_extraction(args) -> bool:
    records = discover_subjects(args.data_root, quick_count=True)
    out_dir = Path(args.out_dir)
    if not records:
        return False
    dims = set()
    for rec in records:
        p = out_dir / f"sub_{rec.subject_id}.npy"
        if not p.exists():
            return False
        shape = read_npy_shape(p)
        if len(shape) != 2 or int(shape[0]) != int(rec.num_windows) or int(shape[1]) <= 0:
            return False
        dims.add(int(shape[1]))
        if len(dims) > 1:
            return False
    return True


def audit_extraction(args):
    records = discover_subjects(args.data_root, quick_count=True)
    out_dir = Path(args.out_dir)
    missing = []
    dims = []
    total_windows = 0
    for rec in records:
        p = out_dir / f"sub_{rec.subject_id}.npy"
        if not p.exists():
            missing.append(rec.subject_id)
            continue
        shape = read_npy_shape(p)
        if len(shape) != 2:
            raise RuntimeError(f"Feature file must be [windows, dim], got {p}: {shape}")
        if shape[0] != rec.num_windows:
            raise RuntimeError(f"Window mismatch for sub_{rec.subject_id}: raw={rec.num_windows}, feature={shape[0]}")
        dims.append(int(shape[1]))
        total_windows += int(shape[0])
    if missing:
        raise RuntimeError(f"Feature extraction incomplete. Missing {len(missing)} subjects, first={missing[:10]}")
    if len(set(dims)) != 1:
        raise RuntimeError(f"Inconsistent feature dimensions: {sorted(set(dims))}")
    dim = dims[0] if dims else 0
    print(f"[OK] ECGFM native features checked: subjects={len(records)}, windows={total_windows}, dim={dim}")


def main():
    ap = argparse.ArgumentParser(description="Extract native ECG-FM features as [M,D_ecgfm] for ECGDuo")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True, choices=["ecgfm", "ecgfounder"])
    ap.add_argument("--model_ref", default=None)
    ap.add_argument("--weight_root", default="./weights")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--save_dtype", default="float32", choices=["float16", "float32"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    try:
        torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    except Exception:
        pass

    args.model_family = canonical_fm_name(args.model)
    assert_not_within(args.out_dir, args.data_root, name="out_dir")
    ensure_dir(args.out_dir)
    if not args.overwrite and _complete_extraction(args):
        audit_extraction(args)
        return
    try:
        args.model_ref = preflight_model(args)
    except Exception as e:
        raise SystemExit(f"[ERROR] {e}") from None

    gpu_ids = parse_gpus(args.gpus)
    world_size = max(1, len(gpu_ids))
    if world_size == 1:
        run_worker(0, 1, gpu_ids, args)
    else:
        mp.set_start_method("spawn", force=True)
        procs = []
        for rank in range(world_size):
            p = mp.Process(target=run_worker, args=(rank, world_size, gpu_ids, args))
            p.start()
            procs.append(p)
        bad = []
        for rank, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                bad.append((rank, p.exitcode))
        if bad:
            raise RuntimeError(f"Some extraction workers failed: {bad}")
    audit_extraction(args)


if __name__ == "__main__":
    main()
