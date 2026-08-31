"""Print portable metadata from an ECGDuo student checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.checkpoint import load_student_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    checkpoint = load_student_checkpoint(args.checkpoint)
    state = checkpoint["encoder_state_dict"]
    summary = {
        "schema_version": checkpoint["schema_version"],
        "method": checkpoint.get("method"),
        "student": checkpoint.get("student"),
        "student_dim": checkpoint["student_dim"],
        "tsfm": checkpoint.get("teachers", {}).get("tsfm", checkpoint.get("args", {}).get("tsfm")),
        "ecgfm": checkpoint.get("teachers", {}).get("ecgfm", checkpoint.get("args", {}).get("ecgfm")),
        "encoder_tensors": len(state),
        "encoder_parameters": int(sum(tensor.numel() for tensor in state.values())),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
