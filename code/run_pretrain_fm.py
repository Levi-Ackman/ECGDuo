from __future__ import annotations

import os
import warnings
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
warnings.simplefilter("ignore")
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data_provider.dataset_ecgduo import ecgduo_collate
from data_provider.dataset_pretrain import AlignmentPretrainDataset
from fm_extractors.fm_backbones import canonical_fm_name
from exp.exp_pretrain import ExpAlignmentPretrain
from models.backbone_registry import canonical_nb_model
from utils.seed import assert_reproducible_env, make_torch_generator, seed_worker, set_seed
from utils.runtime import configure_runtime

def _split(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description="Label-free ECGDuo distillation on merged ECG datasets")
    p.add_argument("--data_roots", required=True)
    p.add_argument("--tsfm", default="sundial")
    p.add_argument("--ecgfm", default="ecgfounder")
    p.add_argument("--ts_dirs", default="none")
    p.add_argument("--ecgfm_dirs", default="none")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "2026")))
    p.add_argument("--pretrain_dim", type=int, default=int(os.environ.get("PRETRAIN_DIM", "2048")))
    p.add_argument("--batch_size", type=int, default=int(os.environ.get("PRETRAIN_BATCH_SIZE", "1024")))
    p.add_argument("--num_workers", type=int, default=32)
    p.add_argument("--epochs", type=int, default=int(os.environ.get("PRETRAIN_EPOCHS", "5")))
    p.add_argument("--lr", type=float, default=float(os.environ.get("PRETRAIN_LR", "1e-2")))
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--tsfm_weight", type=float, default=1.0, help="weight of the first-slot branch relative to the ECG branch")
    p.add_argument("--nce_tau", type=float, default=float(os.environ.get("NCE_TAU", "0.1")))
    p.add_argument("--dropout", type=float, default=0.1)
    return p.parse_args()


def main():
    configure_runtime()
    args = parse_args()
    args.num_classes = 2
    args.tsfm = canonical_nb_model(args.tsfm)
    args.ecgfm = canonical_fm_name(args.ecgfm)
    if args.tsfm == "none" and args.ecgfm == "none":
        raise ValueError("At least one teacher family is required for label-free alignment pretraining.")
    if args.nce_tau <= 0:
        raise ValueError(f"--nce_tau must be positive, got {args.nce_tau}")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError(f"--dropout must be in [0, 1), got {args.dropout}")
    if args.pretrain_dim <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        raise ValueError("--pretrain_dim, --batch_size, and --epochs must all be positive")
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    assert_reproducible_env(strict=True)
    set_seed(args.seed, deterministic=True)
    data_roots = _split(args.data_roots)
    ts_dirs = ["none"] * len(data_roots) if args.tsfm == "none" else _split(args.ts_dirs)
    ecg_dirs = ["none"] * len(data_roots) if args.ecgfm == "none" else _split(args.ecgfm_dirs)
    if len(ts_dirs) != len(data_roots):
        raise ValueError("ts_dirs must contain one path per data_root, or none when TSFM=none.")
    if len(ecg_dirs) != len(data_roots):
        raise ValueError("ecgfm_dirs must contain one path per data_root, or none when ECGFM=none.")
    dataset = AlignmentPretrainDataset(data_roots, ts_dirs, ecg_dirs)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=make_torch_generator(args.seed),
        collate_fn=ecgduo_collate,
    )
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    ExpAlignmentPretrain(args, loader).train()


if __name__ == "__main__":
    main()
