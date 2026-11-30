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
import contextlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from data_provider.dataset_ecgduo import RawECGDataset
from exp.exp_head_finetune import ExpHeadFinetune, student_embeddings
from tools.split_subject_cv import make_cv_splits
from utils.path_safety import assert_not_inside_source
from utils.runtime import configure_runtime
from utils.seed import assert_reproducible_env, set_seed
from utils.table import center_table

PATIENCE = 10
VAL_RATIO = 0.25
DROPOUT = 0.
METRIC_ORDER = ["acc", "macro_f1", "macro_precision", "macro_recall", "auprc", "auroc"]
METRIC_NAMES = {
    "acc": "acc",
    "macro_f1": "f1",
    "macro_precision": "precision",
    "macro_recall": "recall",
    "auprc": "auprc",
    "auroc": "auroc",
}


def _slug_float(x: float) -> str:
    return str(x).replace(".", "p").replace("-", "m")


def _count_classes(data_root: Path) -> int:
    labels = np.load(data_root / "label" / "label.npy", allow_pickle=False).astype(int).reshape(-1)
    return int(len(np.unique(labels)))


def _pct(v: float) -> float:
    return round(float(v) * 100.0, 4)


def _fmt(v: float) -> str:
    return f"{float(v):.2f}"


def _out_key(k: str) -> str:
    return METRIC_NAMES[k]


def _metrics_to_percent(metrics: dict) -> dict:
    return {
        _out_key(k): _pct(metrics[k])
        for k in METRIC_ORDER
        if k in metrics and math.isfinite(float(metrics[k]))
    }


def _mean_std_strings(folds_raw: dict) -> dict:
    out = {}
    for k in METRIC_ORDER:
        vals = [float(f["final_test_metrics"][k]) for f in folds_raw.values() if k in f["final_test_metrics"]]
        vals = [v for v in vals if math.isfinite(v)]
        if vals:
            arr = np.asarray([_pct(v) for v in vals], dtype=float)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            out[_out_key(k)] = f"{mean:.2f}+{std:.2f}"
    return out


def _table(headers: list[str], rows: list[list[str]]) -> str:
    return center_table(headers, rows)


def _metric_cell(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _metrics_table(title: str, rows: list[tuple[str, dict]]) -> str:
    headers = ["fold", *[METRIC_NAMES[k] for k in METRIC_ORDER]]
    table_rows = []
    for name, metrics in rows:
        table_rows.append([name, *[_metric_cell(metrics.get(METRIC_NAMES[k], "NA")) for k in METRIC_ORDER]])
    table = _table(headers, table_rows)
    return "\n".join(["", f"==> {title}", "-" * len(table.splitlines()[0]), table, ""])


def _params_table(rows: list[tuple[str, object]]) -> str:
    table = _table(["name", "value"], [[k, str(v)] for k, v in rows])
    return "\n".join(["", "==> finetune parameters", "-" * len(table.splitlines()[0]), table, ""])


def _dump_result(result: dict, path: Path) -> None:
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Frozen ECGDuo encoder + classifier-head tuning")
    p.add_argument("--dataset", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--pretrained_ckpt", required=True)
    p.add_argument("--tsfm", default="sundial")
    p.add_argument("--ecgfm", default="ecgfounder")
    p.add_argument("--save_root", default="./results")
    p.add_argument("--log_root", default="./logs")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "2026")))
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--num_classes", type=int, default=0)
    p.add_argument("--finetune_dim", type=int, default=int(os.environ.get("FINETUNE_DIM", "2048")))
    p.add_argument("--epochs", type=int, default=int(os.environ.get("FINETUNE_EPOCHS", "50")))
    p.add_argument("--batch_size", type=int, default=int(os.environ.get("FINETUNE_BATCH_SIZE", "128")))
    p.add_argument("--num_workers", type=int, default=32)
    p.add_argument("--lr", type=float, default=float(os.environ.get("FINETUNE_LR", "1e-4")))
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_ratio_in_trainval", type=float, default=VAL_RATIO)
    p.add_argument("--dropout", type=float, default=DROPOUT)
    p.add_argument("--patience", type=int, default=PATIENCE)
    return p.parse_args()


def _run(args) -> tuple[dict, str]:
    configure_runtime()
    if args.n_folds < 2:
        raise ValueError(f"--n_folds must be at least 2, got {args.n_folds}")
    if not 0.0 < args.val_ratio_in_trainval < 1.0:
        raise ValueError(f"--val_ratio_in_trainval must be in (0, 1), got {args.val_ratio_in_trainval}")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError(f"--dropout must be in [0, 1), got {args.dropout}")
    if args.patience <= 0 or args.finetune_dim <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        raise ValueError("--patience, --finetune_dim, --batch_size, and --epochs must all be positive")
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    assert_reproducible_env(strict=True)
    set_seed(args.seed, deterministic=True)

    data_root = Path(args.data_root).resolve()
    result_root = Path(args.save_root).resolve()
    log_root = Path(args.log_root).resolve()
    ckpt_path = Path(args.pretrained_ckpt).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {ckpt_path}")
    if args.num_classes <= 0:
        args.num_classes = _count_classes(data_root)
    if args.num_classes < 2:
        raise ValueError(f"Invalid num_classes={args.num_classes} for {args.dataset}")

    assert_not_inside_source(data_root, [result_root, log_root])
    dataset_result_root = result_root / args.dataset
    dataset_log_root = log_root / args.dataset
    dataset_result_root.mkdir(parents=True, exist_ok=True)
    dataset_log_root.mkdir(parents=True, exist_ok=True)

    run_name = (
        f"finetune_ecgduo_{args.tsfm}_{args.ecgfm}_seed{args.seed}_D{args.finetune_dim}"
        f"_bs{args.batch_size}_lr{_slug_float(args.lr)}"
    )
    result_path = dataset_result_root / f"{run_name}_test_results.json"
    log_path = dataset_log_root / f"{run_name}.log"

    folds_payload: dict[str, dict] = {}
    folds_raw: dict[str, dict] = {}
    predictions = {}
    total_params = trainable_params = None
    explicit_cv_tmp = os.environ.get("ECGDUO_CV_TMP")
    if explicit_cv_tmp:
        tmp_path = Path(explicit_cv_tmp).expanduser().resolve() / f"{args.dataset}_finetune_cv"
        tmp_path.mkdir(parents=True, exist_ok=True)
        cv_workspace = contextlib.nullcontext(str(tmp_path))
    else:
        tmp_parent = Path(os.environ.get("ECGDUO_TMP_ROOT", tempfile.gettempdir())).expanduser()
        tmp_parent.mkdir(parents=True, exist_ok=True)
        cv_workspace = tempfile.TemporaryDirectory(prefix=f"{args.dataset}_finetune_cv_", dir=tmp_parent)
    with cv_workspace as tmp:
        embeddings = student_embeddings(args, data_root, Path(tmp))
        split_root = Path(tmp) / "split_cv"
        make_cv_splits(data_root, args.n_folds, args.seed, args.val_ratio_in_trainval, split_root)
        for fold in range(args.n_folds):
            fold_args = argparse.Namespace(**vars(args))
            fold_args.fold = fold
            fold_args.seed = args.seed + fold
            fold_args.data_root = str(data_root)
            fold_args.pretrained_ckpt = str(ckpt_path)
            fold_args.split_dir = str(split_root / f"fold_{fold}")
            fold_args.save_dir = str(Path(tmp) / "unused")
            fold_args.print_epochs = True
            fold_args.print_dataset = True
            set_seed(fold_args.seed, deterministic=True)
            datasets = {split: RawECGDataset(str(data_root), split, fold_args.split_dir)
                        for split in ("train", "val", "test")}
            fold_out = ExpHeadFinetune(fold_args, datasets, embeddings).train()
            total_params = fold_out["total_params"]
            trainable_params = fold_out["trainable_params"]
            fold_name = f"fold_{fold}"
            folds_raw[fold_name] = {"final_test_metrics": fold_out["final_test_metrics"]}
            folds_payload[fold_name] = {
                "final_test_metrics": _metrics_to_percent(fold_out["final_test_metrics"]),
                "best_epoch": fold_out["best_epoch"],
                "val_metrics": _metrics_to_percent(fold_out["val_metrics"]),
            }
            predictions.update({f"{fold_name}_{key}": value for key, value in fold_out["predictions"].items()})

    avg = _mean_std_strings(folds_raw)
    result = {
        "protocol": {
            "dataset": args.dataset,
            "seed": args.seed,
            "teachers": {"time_series": args.tsfm, "ecg": args.ecgfm},
            "n_folds": args.n_folds,
            "validation_ratio_within_trainval": args.val_ratio_in_trainval,
            "num_classes": args.num_classes,
            "student_dim": args.finetune_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "patience": args.patience,
        },
        "test_mean_std": avg,
        "folds": folds_payload,
    }
    _dump_result(result, result_path)
    np.savez_compressed(dataset_result_root / f"{run_name}_predictions.npz", **predictions)

    avg_block = _metrics_table(f"{args.n_folds}-fold average test metrics", [("mean+std", avg)])
    param_rows = [
        ("dataset", args.dataset),
        ("run_name", run_name),
        ("student", "dscnn"),
        ("tsfm", args.tsfm),
        ("ecgfm", args.ecgfm),
        ("pretrained_ckpt", ckpt_path),
        ("data_root", data_root),
        ("seed", args.seed),
        ("n_folds", args.n_folds),
        ("val_ratio_in_trainval", args.val_ratio_in_trainval),
        ("num_classes", args.num_classes),
        ("finetune_dim/model_dim", args.finetune_dim),
        ("batch_size", args.batch_size),
        ("num_workers", args.num_workers),
        ("lr", args.lr),
        ("weight_decay", args.weight_decay),
        ("dropout", args.dropout),
        ("epochs", args.epochs),
        ("patience", args.patience),
        ("device", args.device),
        ("total_params", total_params),
        ("trainable_params", trainable_params),
    ]
    fold_rows = [(fold_name, _metrics_to_percent(fold["final_test_metrics"])) for fold_name, fold in folds_raw.items()]
    fold_block = _metrics_table("fold test metrics using best-val classifier head", fold_rows)
    log_text = (avg_block + _params_table(param_rows) + fold_block).lstrip()
    log_path.write_text(log_text, encoding="utf-8")
    return result, log_text


def main():
    args = parse_args()
    _, log_text = _run(args)
    print(log_text, flush=True)


if __name__ == "__main__":
    main()
