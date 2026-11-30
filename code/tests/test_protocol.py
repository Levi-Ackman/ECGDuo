from __future__ import annotations

import json
import contextlib
import hashlib
import io
import os
import unittest
from pathlib import Path

from ecgduo_workflow import _paper_environment, commands_for, doctor, load_protocol
from tools.download_backbones import file_sha256, snapshot_ready
from tools.compare_paper_results import _expected_protocol, compare_results


ROOT = Path(__file__).resolve().parents[1]


class PaperProtocolTest(unittest.TestCase):
    def test_main_recipe_is_exact(self) -> None:
        protocol = load_protocol()
        self.assertEqual(protocol, {
            "protocol": "paper_main_results",
            "seed": 2026,
            "teachers": {"time_series": "sundial", "ecg": "ecgfounder"},
            "artifacts": {
                "sundial": {
                    "repo_id": "thuml/sundial-base-128m",
                    "revision": "2f40cf7dd765a0eb63b1773c20cc8f61341d13d2",
                    "weight_file": "model.safetensors",
                    "sha256": "414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78",
                },
                "ecgfounder": {
                    "repo_id": "PKUDigitalHealth/ECGFounder",
                    "revision": "47a965eaa6c8bf98c0a3a1026fc1560cacc5c440",
                    "weight_file": "12_lead_ECGFounder.pth",
                    "sha256": "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997",
                },
            },
            "distillation": {
                "datasets": ["MIMIC_500", "CODE15_400"],
                "student_dim": 2048,
                "epochs": 40,
                "batch_size": 1024,
                "learning_rate": 0.01,
                "weight_decay": 0.0001,
                "temperature": 0.1,
                "tsfm_weight": 0.5,
                "dropout": 0.1,
                "num_workers": 32,
            },
            "feature_extraction": {
                "batch_size": 512,
                "sundial_chunk_length": 512,
                "sundial_chunk_stride": 512,
                "sundial_token_pooling": "mean",
                "sundial_chunk_aggregation": "mean",
                "sundial_lead_aggregation": "mean",
                "sundial_amp": True,
                "save_dtype": "float32",
            },
            "validation": {"full_finite_check": True},
            "linear_probe": {
                "datasets": ["CPSC2018_500", "CSN_500", "G12EC_500", "PTBXL_500", "PTB_1000"],
                "classes": {
                    "CPSC2018_500": 5,
                    "CSN_500": 5,
                    "G12EC_500": 4,
                    "PTBXL_500": 4,
                    "PTB_1000": 2,
                },
                "folds": 5,
                "validation_ratio_within_trainval": 0.25,
                "student_dim": 2048,
                "epochs": 50,
                "batch_size": 128,
                "learning_rate": 0.0003,
                "weight_decay": 0.0001,
                "dropout": 0.0,
                "patience": 10,
                "num_workers": 32,
            },
        })

    def test_full_plan_contains_every_stage(self) -> None:
        commands = commands_for("all", Path("D:/data"), Path("D:/runs"), Path("D:/weights"), "cuda:0", 32)
        rendered = "\n".join(" ".join(command) for command in commands)
        self.assertEqual(len(commands), 22)
        self.assertIn("extract_tsfm_feature.py", rendered)
        self.assertIn("--revision 2f40cf7dd765a0eb63b1773c20cc8f61341d13d2", rendered)
        self.assertIn("--expected_sha256 414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78", rendered)
        self.assertIn("--revision 47a965eaa6c8bf98c0a3a1026fc1560cacc5c440", rendered)
        self.assertIn("--expected_sha256 ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997", rendered)
        self.assertIn("--chunk_len 512", rendered)
        self.assertIn("--chunk_stride 512", rendered)
        self.assertIn("--chunk_agg mean", rendered)
        self.assertIn("--pool mean", rendered)
        self.assertIn("--lead_agg mean", rendered)
        self.assertEqual(rendered.count("--save_dtype float32"), 4)
        self.assertIn("--dropout 0.1", rendered)
        self.assertIn("--val_ratio_in_trainval 0.25", rendered)
        self.assertIn("--dropout 0.0", rendered)
        self.assertIn("--patience 10", rendered)
        self.assertIn("extract_ecgfm_feature.py", rendered)
        self.assertIn("--model ecgfounder", rendered)
        self.assertEqual(rendered.count("--full_finite_check"), 9)
        self.assertEqual(rendered.count("--expected_dtype float32"), 2)
        self.assertIn("--epochs 40", rendered)
        self.assertIn("--tsfm_weight 0.5", rendered)
        self.assertIn("--nce_tau 0.1", rendered)
        self.assertIn("--lr 0.01", rendered)
        self.assertEqual(rendered.count("--lr 0.0003"), 5)
        self.assertIn("--pretrain_dim 2048", rendered)
        self.assertIn("--n_folds 5", rendered)
        self.assertIn("compare_paper_results.py", rendered)

    def test_child_process_environment_is_locked_before_startup(self) -> None:
        original = {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "ALLOW_TF32": os.environ.get("ALLOW_TF32"),
            "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        }
        try:
            os.environ["PYTHONHASHSEED"] = "999"
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            os.environ["ALLOW_TF32"] = "1"
            os.environ["NVIDIA_TF32_OVERRIDE"] = "1"
            environment = _paper_environment(2026)
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.assertEqual(environment["PYTHONHASHSEED"], "2026")
        self.assertEqual(environment["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual(environment["ALLOW_TF32"], "0")
        self.assertEqual(environment["NVIDIA_TF32_OVERRIDE"], "0")

    def test_recorded_core_environment_is_pinned(self) -> None:
        requirements = set((ROOT.parent / "requirements.txt").read_text(encoding="utf-8").splitlines())
        self.assertTrue({
            "numpy==2.1.2",
            "scikit-learn==1.5.2",
            "torch==2.4.1",
            "transformers==4.40.1",
        }.issubset(requirements))

    def test_reported_avg_values_are_arithmetic_means(self) -> None:
        payload = json.loads((ROOT / "reference" / "paper_results.json").read_text(encoding="utf-8"))
        metric_order = ("acc", "precision", "recall", "f1", "auroc", "auprc")
        dataset_averages = []
        for row in payload["datasets"].values():
            calculated = sum(float(row[name][0]) for name in metric_order) / len(metric_order)
            self.assertAlmostEqual(calculated, float(row["avg"][0]), delta=0.01)
            calculated_spread = sum(float(row[name][1]) for name in metric_order) / len(metric_order)
            self.assertAlmostEqual(calculated_spread, float(row["avg"][1]), delta=0.01)
            dataset_averages.append(float(row["avg"][0]))
        self.assertAlmostEqual(sum(dataset_averages) / len(dataset_averages), payload["five_dataset_avg_mean"], delta=0.01)

    def test_comparison_checks_component_standard_deviations(self) -> None:
        expected_path = ROOT / "reference" / "paper_results.json"
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        results_root = ROOT / "tests" / "_runtime" / "comparison"
        for dataset, row in expected["datasets"].items():
            folder = results_root / dataset
            folder.mkdir(parents=True, exist_ok=True)
            payload = {
                "protocol": _expected_protocol(load_protocol(), dataset),
                "test_mean_std": {
                    metric: f"{row[metric][0]:.2f}+{row[metric][1]:.2f}"
                    for metric in ("acc", "precision", "recall", "f1", "auroc", "auprc")
                }
            }
            (folder / "locked_test_results.json").write_text(json.dumps(payload), encoding="utf-8")
        _, _, failures = compare_results(results_root, expected_path)
        self.assertEqual(failures, [])

        bad_path = results_root / "CPSC2018_500" / "locked_test_results.json"
        bad = json.loads(bad_path.read_text(encoding="utf-8"))
        bad["test_mean_std"]["acc"] = "75.30+9.99"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        _, _, failures = compare_results(results_root, expected_path)
        self.assertTrue(any("CPSC2018_500/acc std/spread" in failure for failure in failures))

    def test_doctor_requires_complete_teacher_artifacts(self) -> None:
        runtime = ROOT / "tests" / "_runtime" / "doctor"
        data_root, weights_root = runtime / "data", runtime / "weights"
        protocol = load_protocol()
        for dataset in [*protocol["distillation"]["datasets"], *protocol["linear_probe"]["datasets"]]:
            label_dir = data_root / dataset / "label"
            label_dir.mkdir(parents=True, exist_ok=True)
            (label_dir / "label.npy").write_bytes(b"present")
        sundial = weights_root / "sundial-base-128m"
        sundial.mkdir(parents=True, exist_ok=True)
        (sundial / "config.json").write_text("{}", encoding="utf-8")
        (sundial / "model.safetensors").write_bytes(b"weights")
        (sundial / "modeling_sundial.py").write_text("# local model code\n", encoding="utf-8")
        fake_digest = hashlib.sha256(b"weights").hexdigest()
        self.assertTrue(snapshot_ready(
            sundial,
            expected_weight_file="model.safetensors",
            expected_sha256=fake_digest,
        )[0])
        self.assertFalse(snapshot_ready(
            sundial,
            expected_weight_file="model.safetensors",
            expected_sha256="0" * 64,
        )[0])
        founder = weights_root / "ecgfounder-base" / "12_lead_ECGFounder.pth"
        founder.parent.mkdir(parents=True, exist_ok=True)
        founder.write_bytes(b"weights")
        self.assertEqual(file_sha256(founder), fake_digest)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(doctor(data_root, weights_root, "cpu", verify_hashes=False), 0)
            self.assertEqual(doctor(data_root, weights_root, "bogus", verify_hashes=False), 1)
        (sundial / "model.safetensors").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(doctor(data_root, weights_root, "cpu", verify_hashes=False), 1)


if __name__ == "__main__":
    unittest.main()
