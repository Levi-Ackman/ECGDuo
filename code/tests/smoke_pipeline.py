"""CPU smoke test for data validation, dual-teacher distillation, and frozen probing."""
from __future__ import annotations

import csv
import contextlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def run(script: str, *arguments: object) -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONHASHSEED", "2026")
    if env.get("ECGDUO_SMOKE_DIR"):
        env.setdefault("ECGDUO_CV_TMP", str(Path(env["ECGDUO_SMOKE_DIR"]) / "cv_tmp"))
    subprocess.run([sys.executable, str(ROOT / script), *(str(item) for item in arguments)], cwd=ROOT, env=env, check=True)


def main() -> None:
    requested = os.environ.get("ECGDUO_SMOKE_DIR")
    if requested:
        smoke_root = Path(requested).expanduser().resolve()
        smoke_root.mkdir(parents=True, exist_ok=True)
        workspace = contextlib.nullcontext(str(smoke_root))
    else:
        workspace = tempfile.TemporaryDirectory(prefix="ecgduo_smoke_")
    with workspace as temporary:
        work = Path(temporary)
        data, tsfm, ecgfm = work / "SYNTH_500", work / "tsfm", work / "ecgfm"
        (data / "sub").mkdir(parents=True, exist_ok=True)
        (data / "label").mkdir(exist_ok=True)
        tsfm.mkdir(exist_ok=True)
        ecgfm.mkdir(exist_ok=True)
        labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        np.save(data / "label" / "label.npy", labels)
        with (data / "meta.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["label_id", "label_abbr", "label_name", "fs_hz", "segment_sec"])
            writer.writeheader()
            writer.writerows([
                {"label_id": 0, "label_abbr": "A", "label_name": "Class A", "fs_hz": 500, "segment_sec": 3},
                {"label_id": 1, "label_abbr": "B", "label_name": "Class B", "fs_hz": 500, "segment_sec": 3},
            ])
        for subject_id in range(1, len(labels) + 1):
            np.save(data / "sub" / f"sub_{subject_id}.npy", np.random.default_rng(subject_id).normal(size=(1, 1500, 12)).astype(np.float32))
            np.save(tsfm / f"sub_{subject_id}.npy", np.random.default_rng(100 + subject_id).normal(size=(1, 16)).astype(np.float32))
            np.save(ecgfm / f"sub_{subject_id}.npy", np.random.default_rng(200 + subject_id).normal(size=(1, 32)).astype(np.float32))

        run("tools/validate_dataset.py", "--data_root", data, "--full_finite_check")
        run("tools/validate_features.py", "--data_root", data, "--tsfm_dir", tsfm, "--ecgfm_dir", ecgfm, "--full_finite_check")
        checkpoint_dir = work / "checkpoint"
        run(
            "run_pretrain_fm.py",
            "--data_roots", data, "--tsfm", "sundial", "--ecgfm", "ecgfounder",
            "--ts_dirs", tsfm, "--ecgfm_dirs", ecgfm, "--save_dir", checkpoint_dir,
            "--device", "cpu", "--seed", 2026, "--pretrain_dim", 16, "--batch_size", 8,
            "--num_workers", 0, "--epochs", 1, "--lr", 0.001, "--nce_tau", 0.1, "--tsfm_weight", 0.5,
        )
        checkpoint = checkpoint_dir / "ecgduo_pretrained.pt"
        run("tools/checkpoint_info.py", "--checkpoint", checkpoint)
        run(
            "run_head_finetune_cv.py",
            "--dataset", "SYNTH_500", "--data_root", data, "--pretrained_ckpt", checkpoint,
            "--tsfm", "sundial", "--ecgfm", "ecgfounder", "--save_root", work / "results",
            "--log_root", work / "logs", "--device", "cpu", "--seed", 2026, "--n_folds", 2,
            "--num_classes", 2, "--finetune_dim", 16, "--epochs", 1, "--batch_size", 4,
            "--num_workers", 0, "--lr", 0.001,
        )
        results = list((work / "results" / "SYNTH_500").glob("*_test_results.json"))
        if len(results) != 1:
            raise RuntimeError(f"Expected one result file, found {len(results)}")
        import json
        result_payload = json.loads(results[0].read_text(encoding="utf-8"))
        if result_payload.get("protocol", {}).get("teachers") != {"time_series": "sundial", "ecg": "ecgfounder"}:
            raise RuntimeError("Result JSON is missing the dual-teacher protocol metadata")
        print("ECGDuo CPU smoke pipeline: PASS")


if __name__ == "__main__":
    main()
