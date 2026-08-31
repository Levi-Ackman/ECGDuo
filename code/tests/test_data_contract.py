from __future__ import annotations

import csv
import unittest
from pathlib import Path

import numpy as np

from tools.validate_dataset import validate_against_contract, validate_dataset
from tools.validate_features import build_manifest
from tools.extract_tsfm_feature import load_subject


class DataContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = Path(__file__).resolve().parent / "_runtime"
        self.root = self.runtime / "SYNTH_500"
        (self.root / "sub").mkdir(parents=True, exist_ok=True)
        (self.root / "label").mkdir(exist_ok=True)
        np.save(self.root / "label" / "label.npy", np.asarray([0, 1], dtype=np.int64))
        np.save(self.root / "sub" / "sub_1.npy", np.zeros((2, 1500, 12), dtype=np.float32))
        np.save(self.root / "sub" / "sub_2.npy", np.ones((3, 12, 1500), dtype=np.float32))
        with (self.root / "meta.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["label_id", "label_abbr", "label_name", "fs_hz", "segment_sec"])
            writer.writeheader()
            writer.writerow({"label_id": 0, "label_abbr": "A", "label_name": "Class A", "fs_hz": 500, "segment_sec": 3})
            writer.writerow({"label_id": 1, "label_abbr": "B", "label_name": "Class B", "fs_hz": 500, "segment_sec": 3})

    def test_dataset_validator(self) -> None:
        report = validate_dataset(self.root, full_finite_check=True)
        self.assertEqual(report["subjects"], 2)
        self.assertEqual(report["windows"], 5)
        self.assertEqual(report["window_lengths"], [1500])
        self.assertEqual(report["sampling_hz"], 500.0)
        self.assertEqual(report["segment_sec"], 3.0)

    def test_teacher_alignment_manifest(self) -> None:
        tsfm = self.runtime / "tsfm"
        ecgfm = self.runtime / "ecgfm"
        tsfm.mkdir(parents=True, exist_ok=True)
        ecgfm.mkdir(parents=True, exist_ok=True)
        for sid, windows in ((1, 2), (2, 3)):
            np.save(tsfm / f"sub_{sid}.npy", np.zeros((windows, 16), dtype=np.float32))
            np.save(ecgfm / f"sub_{sid}.npy", np.zeros((windows, 32), dtype=np.float32))
        manifest = build_manifest(self.root, tsfm_dir=str(tsfm), ecgfm_dir=str(ecgfm), full_finite_check=True)
        self.assertEqual(manifest["windows"], 5)
        self.assertEqual(manifest["teachers"]["tsfm"]["dimension"], 16)
        self.assertEqual(manifest["teachers"]["ecgfm"]["dimension"], 32)

    def test_tsfm_loader_accepts_both_documented_layouts(self) -> None:
        samples_last = self.runtime / "samples_last.npy"
        leads_first = self.runtime / "leads_first.npy"
        np.save(samples_last, np.zeros((2, 1500, 12), dtype=np.float64))
        np.save(leads_first, np.zeros((2, 12, 1500), dtype=np.float64))
        for path in (samples_last, leads_first):
            loaded = load_subject(path)
            self.assertEqual(loaded.shape, (2, 1500, 12))
            self.assertEqual(loaded.dtype, np.float32)
            self.assertTrue(loaded.flags.c_contiguous)

    def test_paper_contract_rejects_count_drift(self) -> None:
        contract = self.runtime / "contract.json"
        contract.write_text(
            '{"window_seconds":3,"datasets":{"SYNTH_500":{"subjects":2,"ecgs":5,"classes":2,"sampling_hz":500}}}',
            encoding="utf-8",
        )
        report = validate_dataset(self.root, full_finite_check=True)
        validate_against_contract(report, contract, "SYNTH_500")
        report["windows"] = 4
        with self.assertRaisesRegex(ValueError, "ecgs/windows"):
            validate_against_contract(report, contract, "SYNTH_500")


if __name__ == "__main__":
    unittest.main()
