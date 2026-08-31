"""Compare completed five-fold ECGDuo outputs with the paper table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = ("acc", "precision", "recall", "f1", "auroc", "auprc")
DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "configs" / "main_results.json"


def _mean_std(value: object) -> tuple[float, float]:
    parts = str(value).split("+", 1)
    if len(parts) != 2:
        raise ValueError(f"Expected a mean+std value, got {value!r}")
    return float(parts[0]), float(parts[1])


def _find_result(results_root: Path, dataset: str) -> Path:
    matches = sorted((results_root / dataset).glob("*_test_results.json"), key=lambda p: p.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"No result JSON found for {dataset} under {results_root}")
    return matches[-1]


def _expected_protocol(config: dict, dataset: str) -> dict:
    probe = config["linear_probe"]
    return {
        "dataset": dataset,
        "seed": config["seed"],
        "teachers": config["teachers"],
        "n_folds": probe["folds"],
        "validation_ratio_within_trainval": probe["validation_ratio_within_trainval"],
        "num_classes": probe["classes"][dataset],
        "student_dim": probe["student_dim"],
        "epochs": probe["epochs"],
        "batch_size": probe["batch_size"],
        "num_workers": probe["num_workers"],
        "learning_rate": probe["learning_rate"],
        "weight_decay": probe["weight_decay"],
        "dropout": probe["dropout"],
        "patience": probe["patience"],
    }


def compare_results(
    results_root: Path,
    expected_path: Path,
    tolerance: float = 0.05,
    protocol_path: Path = DEFAULT_PROTOCOL,
) -> tuple[dict, float, list[str]]:
    expected = json.loads(Path(expected_path).read_text(encoding="utf-8"))
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    root = Path(results_root)
    measured: dict[str, dict[str, tuple[float, float]]] = {}
    failures: list[str] = []
    for dataset, target in expected["datasets"].items():
        result_path = _find_result(root, dataset)
        result_payload = json.loads(result_path.read_text(encoding="utf-8"))
        actual_protocol = result_payload.get("protocol")
        required_protocol = _expected_protocol(protocol, dataset)
        if actual_protocol != required_protocol:
            failures.append(f"{dataset}/protocol: result metadata does not match the locked paper-main recipe")
        payload = result_payload["test_mean_std"]
        row = {metric: _mean_std(payload[metric]) for metric in METRICS}
        row["avg"] = (
            sum(row[metric][0] for metric in METRICS) / len(METRICS),
            sum(row[metric][1] for metric in METRICS) / len(METRICS),
        )
        measured[dataset] = row
        for metric, (actual_mean, actual_std) in row.items():
            reference_mean, reference_std = (float(value) for value in target[metric])
            if abs(actual_mean - reference_mean) > tolerance:
                failures.append(f"{dataset}/{metric} mean: measured={actual_mean:.2f}, paper={reference_mean:.2f}")
            if abs(actual_std - reference_std) > tolerance:
                failures.append(f"{dataset}/{metric} std/spread: measured={actual_std:.2f}, paper={reference_std:.2f}")
    mean_avg = sum(row["avg"][0] for row in measured.values()) / len(measured)
    if abs(mean_avg - float(expected["five_dataset_avg_mean"])) > tolerance:
        failures.append(f"five-dataset mean: measured={mean_avg:.2f}, paper={expected['five_dataset_avg_mean']:.2f}")
    return measured, mean_avg, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL), help="Locked paper-main protocol JSON")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Allowed absolute difference in percentage points")
    args = parser.parse_args()
    measured, mean_avg, failures = compare_results(
        Path(args.results_root), Path(args.expected), args.tolerance, Path(args.protocol)
    )
    for dataset, row in measured.items():
        print(f"{dataset:14s} Avg={row['avg'][0]:.2f}+{row['avg'][1]:.2f}")
    print(f"Five-dataset mean: {mean_avg:.2f}")
    if failures:
        raise SystemExit("Paper-result comparison FAILED:\n- " + "\n- ".join(failures))
    print("Paper-result comparison: PASS")


if __name__ == "__main__":
    main()
