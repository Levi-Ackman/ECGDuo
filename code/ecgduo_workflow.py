"""Exact, portable orchestration for the ECGDuo paper-main experiment."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from tools.download_backbones import file_sha256, snapshot_ready


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "main_results.json"
EXPECTED_PATH = ROOT / "reference" / "paper_results.json"
DATA_CONTRACT_PATH = ROOT / "reference" / "dataset_contract.json"


def load_protocol() -> dict:
    payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol") != "paper_main_results":
        raise ValueError(f"Unexpected protocol in {CONFIG_PATH}")
    if payload["teachers"] != {"time_series": "sundial", "ecg": "ecgfounder"}:
        raise ValueError("The paper-main protocol requires Sundial and ECGFounder")
    if payload["distillation"]["student_dim"] != 2048:
        raise ValueError("The paper-main protocol requires student_dim=2048")
    if payload["linear_probe"]["student_dim"] != payload["distillation"]["student_dim"]:
        raise ValueError("Distillation and linear-probe dimensions must match")
    if payload["seed"] != 2026:
        raise ValueError("The paper-main protocol requires seed=2026")
    if payload["distillation"] != {
        "datasets": ["MIMIC_500", "CODE15_400"], "student_dim": 2048,
        "epochs": 40, "batch_size": 1024, "learning_rate": 0.01,
        "weight_decay": 0.0001, "temperature": 0.1, "tsfm_weight": 0.5,
        "dropout": 0.1, "num_workers": 32,
    }:
        raise ValueError("Distillation does not match the seed-2026 paper recipe")
    if payload["linear_probe"] != {
        "datasets": ["CPSC2018_500", "CSN_500", "G12EC_500", "PTBXL_500", "PTB_1000"],
        "classes": {"CPSC2018_500": 5, "CSN_500": 5, "G12EC_500": 4, "PTBXL_500": 4, "PTB_1000": 2},
        "folds": 5, "validation_ratio_within_trainval": 0.25, "student_dim": 2048,
        "epochs": 50, "batch_size": 128, "learning_rate": 0.0003,
        "weight_decay": 0.0001, "dropout": 0.0, "patience": 10, "num_workers": 32,
    }:
        raise ValueError("Linear probe does not match the seed-2026 paper recipe")
    return payload


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def _python(script: str, *arguments: object) -> list[str]:
    return [sys.executable, str(ROOT / script), *(str(value) for value in arguments)]


def _display(command: list[str]) -> str:
    return shlex.join(command)


def _paper_environment(seed: int) -> dict[str, str]:
    """Return the deterministic environment inherited at child-process startup."""
    environment = os.environ.copy()
    environment.update({
        "PYTHONHASHSEED": str(seed),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "ALLOW_TF32": "0",
        "NVIDIA_TF32_OVERRIDE": "0",
    })
    return environment


def _run(command: list[str], dry_run: bool, environment: dict[str, str]) -> None:
    print(f"$ {_display(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, env=environment, check=True)


def _gpu_selector(device: str) -> str:
    if device.lower() == "cpu":
        return "cpu"
    if not device.startswith("cuda"):
        raise ValueError("--device must be 'cpu' or use the form 'cuda:<index>'")
    return device.split(":", 1)[1] if ":" in device else "0"


def commands_for(stage: str, data_dir: Path, work_dir: Path, weights_dir: Path, device: str, workers: int) -> list[list[str]]:
    cfg = load_protocol()
    artifacts = cfg["artifacts"]
    distill = cfg["distillation"]
    extract = cfg["feature_extraction"]
    validation = cfg["validation"]
    probe = cfg["linear_probe"]
    seed = cfg["seed"]
    pretrain_sets = distill["datasets"]
    downstream_sets = probe["datasets"]
    feature_dir = work_dir / "features"
    checkpoint_dir = work_dir / "checkpoints" / "main_results"
    checkpoint = checkpoint_dir / "ecgduo_pretrained.pt"
    commands: list[list[str]] = []

    if stage in {"download", "all"}:
        commands.extend([
            _python(
                "tools/download_backbones.py",
                "--weight_root", weights_dir,
                "--nb_model", "sundial",
                "--revision", artifacts["sundial"]["revision"],
                "--expected_sha256", artifacts["sundial"]["sha256"],
            ),
            _python(
                "tools/download_fm_weights.py",
                "--weight_root", weights_dir,
                "--model", "ecgfounder",
                "--revision", artifacts["ecgfounder"]["revision"],
                "--expected_sha256", artifacts["ecgfounder"]["sha256"],
            ),
        ])

    if stage in {"validate", "all"}:
        for dataset in [*pretrain_sets, *downstream_sets]:
            command = _python(
                "tools/validate_dataset.py",
                "--data_root", data_dir / dataset,
                "--contract", DATA_CONTRACT_PATH,
                "--dataset", dataset,
            )
            if validation["full_finite_check"]:
                command.append("--full_finite_check")
            commands.append(command)

    if stage in {"extract", "all"}:
        for dataset in pretrain_sets:
            raw = data_dir / dataset
            ts_out = feature_dir / dataset / "TSFM" / "sundial"
            ecg_out = feature_dir / dataset / "ECGFM" / "ecgfounder"
            tsfm_command = _python(
                "tools/extract_tsfm_feature.py",
                "--data_root", raw,
                "--out_dir", ts_out,
                "--weight_root", weights_dir,
                "--nb_model", "sundial",
                "--device", device,
                "--batch_size", extract["batch_size"],
                "--chunk_len", extract["sundial_chunk_length"],
                "--chunk_stride", extract["sundial_chunk_stride"],
                "--chunk_agg", extract["sundial_chunk_aggregation"],
                "--pool", extract["sundial_token_pooling"],
                "--lead_agg", extract["sundial_lead_aggregation"],
                "--save_dtype", extract["save_dtype"],
                "--seed", seed,
                "--local_files_only",
                "--deterministic",
            )
            tsfm_command.append("--amp" if extract["sundial_amp"] else "--no-amp")
            commands.append(tsfm_command)
            commands.append(_python(
                "tools/extract_ecgfm_feature.py",
                "--data_root", raw,
                "--out_dir", ecg_out,
                "--weight_root", weights_dir,
                "--model", "ecgfounder",
                "--gpus", _gpu_selector(device),
                "--batch_size", extract["batch_size"],
                "--save_dtype", extract["save_dtype"],
                "--seed", seed,
                "--local_files_only",
                "--strict",
            ))

    if stage in {"validate-features", "all"}:
        for dataset in pretrain_sets:
            command = _python(
                "tools/validate_features.py",
                "--data_root", data_dir / dataset,
                "--tsfm_dir", feature_dir / dataset / "TSFM" / "sundial",
                "--ecgfm_dir", feature_dir / dataset / "ECGFM" / "ecgfounder",
                "--expected_dtype", extract["save_dtype"],
            )
            if validation["full_finite_check"]:
                command.append("--full_finite_check")
            commands.append(command)

    if stage in {"distill", "all"}:
        data_roots = ",".join(str(data_dir / name) for name in pretrain_sets)
        ts_dirs = ",".join(str(feature_dir / name / "TSFM" / "sundial") for name in pretrain_sets)
        ecg_dirs = ",".join(str(feature_dir / name / "ECGFM" / "ecgfounder") for name in pretrain_sets)
        commands.append(_python(
            "run_pretrain_fm.py",
            "--data_roots", data_roots,
            "--tsfm", "sundial",
            "--ecgfm", "ecgfounder",
            "--ts_dirs", ts_dirs,
            "--ecgfm_dirs", ecg_dirs,
            "--save_dir", checkpoint_dir,
            "--device", device,
            "--seed", seed,
            "--pretrain_dim", distill["student_dim"],
            "--epochs", distill["epochs"],
            "--batch_size", distill["batch_size"],
            "--num_workers", workers,
            "--lr", distill["learning_rate"],
            "--weight_decay", distill["weight_decay"],
            "--nce_tau", distill["temperature"],
            "--tsfm_weight", distill["tsfm_weight"],
            "--dropout", distill["dropout"],
        ))

    if stage in {"probe", "all"}:
        for dataset in downstream_sets:
            commands.append(_python(
                "run_head_finetune_cv.py",
                "--dataset", dataset,
                "--data_root", data_dir / dataset,
                "--pretrained_ckpt", checkpoint,
                "--tsfm", "sundial",
                "--ecgfm", "ecgfounder",
                "--save_root", work_dir / "results",
                "--log_root", work_dir / "logs",
                "--device", device,
                "--seed", seed,
                "--n_folds", probe["folds"],
                "--num_classes", probe["classes"][dataset],
                "--finetune_dim", probe["student_dim"],
                "--epochs", probe["epochs"],
                "--batch_size", probe["batch_size"],
                "--num_workers", workers,
                "--lr", probe["learning_rate"],
                "--weight_decay", probe["weight_decay"],
                "--val_ratio_in_trainval", probe["validation_ratio_within_trainval"],
                "--dropout", probe["dropout"],
                "--patience", probe["patience"],
            ))

    if stage in {"compare", "all"}:
        commands.append(_python(
            "tools/compare_paper_results.py",
            "--results_root", work_dir / "results",
            "--expected", EXPECTED_PATH,
            "--protocol", CONFIG_PATH,
        ))
    return commands


def doctor(data_dir: Path, weights_dir: Path, device: str = "cuda:0", *, verify_hashes: bool = True) -> int:
    cfg = load_protocol()
    errors: list[str] = []
    print(f"Python: {sys.version.split()[0]}")
    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
        import torch
        print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                errors.append(f"requested device {device}, but CUDA is unavailable")
            else:
                try:
                    index = int(device.split(":", 1)[1]) if ":" in device else 0
                except ValueError:
                    errors.append("--device must be 'cpu' or use the form 'cuda:<index>'")
                else:
                    if index < 0 or index >= torch.cuda.device_count():
                        errors.append(f"requested device {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible")
        elif device != "cpu":
            errors.append("--device must be 'cpu' or use the form 'cuda:<index>'")
    except ImportError as exc:
        errors.append(f"missing Python dependency: {exc.name}")
    required = [*cfg["distillation"]["datasets"], *cfg["linear_probe"]["datasets"]]
    missing_data = [name for name in required if not (data_dir / name / "label" / "label.npy").is_file()]
    if missing_data:
        errors.append("missing prepared datasets: " + ", ".join(missing_data))
    sundial = weights_dir / "sundial-base-128m"
    founder = weights_dir / "ecgfounder-base" / "12_lead_ECGFounder.pth"
    artifacts = cfg["artifacts"]
    sundial_ok, sundial_missing = snapshot_ready(
        sundial,
        expected_weight_file=artifacts["sundial"]["weight_file"] if verify_hashes else None,
        expected_sha256=artifacts["sundial"]["sha256"] if verify_hashes else None,
    )
    if not sundial_ok:
        errors.append(f"incomplete Sundial snapshot under {sundial}; missing {', '.join(sundial_missing)}")
    if not founder.is_file() or founder.stat().st_size <= 0:
        errors.append(f"missing ECGFounder checkpoint at {founder}")
    elif verify_hashes and file_sha256(founder) != artifacts["ecgfounder"]["sha256"]:
        errors.append(f"ECGFounder checkpoint SHA-256 does not match the release contract: {founder}")
    if errors:
        print("Doctor: NOT READY")
        for error in errors:
            print(f"- {error}")
        return 1
    print("Doctor: READY")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["doctor", "download", "validate", "extract", "validate-features", "distill", "probe", "compare", "all", "plan"])
    parser.add_argument("--data-dir", default=os.environ.get("ECGDUO_DATA", "data"))
    parser.add_argument("--work-dir", default=os.environ.get("ECGDUO_WORK", "runs"))
    parser.add_argument("--weights-dir", default=os.environ.get("ECGDUO_WEIGHTS", "weights"))
    parser.add_argument("--device", default=os.environ.get("ECGDUO_DEVICE", "cuda:0"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("ECGDUO_WORKERS", "32")))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    data_dir, work_dir, weights_dir = _path(args.data_dir), _path(args.work_dir), _path(args.weights_dir)
    if args.stage == "doctor":
        return doctor(data_dir, weights_dir, args.device)
    environment = _paper_environment(load_protocol()["seed"])
    stage = "all" if args.stage == "plan" else args.stage
    commands = commands_for(stage, data_dir, work_dir, weights_dir, args.device, args.workers)
    for command in commands:
        _run(command, dry_run=args.dry_run or args.stage == "plan", environment=environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
