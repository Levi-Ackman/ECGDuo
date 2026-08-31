from __future__ import annotations

import unittest
from pathlib import Path

import torch

from models.ecg_student import TinyECGDSCNN
from utils.checkpoint import load_student_checkpoint, save_student_checkpoint


class CheckpointTest(unittest.TestCase):
    def test_round_trip_schema(self) -> None:
        runtime = Path(__file__).resolve().parent / "_runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        path = runtime / "student.pt"
        model = TinyECGDSCNN(num_classes=2, model_dim=16, dropout=0.0)
        state = model.state_dict()
        save_student_checkpoint(
            {
                "student": "dscnn",
                "student_dim": 16,
                "state_dict": state,
                "encoder_state_dict": {key: value for key, value in state.items() if not key.startswith("classifier.")},
                "teacher_projector_state_dict": {},
                "teachers": {"tsfm": "sundial", "ecgfm": "ecgfounder"},
                "args": {},
            },
            path,
        )
        loaded = load_student_checkpoint(path)
        self.assertEqual(loaded["schema_version"], 1)
        self.assertEqual(loaded["method"], "ECGDuo")
        self.assertEqual(loaded["student_dim"], 16)


if __name__ == "__main__":
    unittest.main()
