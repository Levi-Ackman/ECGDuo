"""Versioned, atomic ECGDuo checkpoint I/O."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


SCHEMA_VERSION = 1
REQUIRED_KEYS = {"schema_version", "method", "student", "student_dim", "state_dict", "encoder_state_dict", "args"}


def save_student_checkpoint(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = dict(payload)
    normalized["schema_version"] = SCHEMA_VERSION
    normalized["method"] = "ECGDuo"
    missing = REQUIRED_KEYS - set(normalized)
    if missing:
        raise ValueError(f"Cannot save incomplete ECGDuo checkpoint; missing {sorted(missing)}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(normalized, temporary)
    temporary.replace(path)


def load_student_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a checkpoint dictionary, got {type(payload).__name__}")
    # Authoritative pre-release checkpoints did not carry schema metadata. They
    # remain loadable, but all newly written checkpoints use the public schema.
    if "schema_version" not in payload:
        payload = {"schema_version": 0, "method": "ECGDuo-legacy", **payload}
    missing = {"student_dim", "encoder_state_dict"} - set(payload)
    if missing:
        raise ValueError(f"Invalid ECGDuo checkpoint; missing {sorted(missing)}")
    return payload
