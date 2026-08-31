"""Backbone registry for ECGDuo TSFM teachers.

Clean persistent layout:
  WEIGHT_ROOT/sundial-base-128m/...
  FEATURE_ROOT/TSFM/<tsfm>/sub_i.npy      # native TSFM dim
  FEATURE_ROOT/ECGFM/<ecgfm>/sub_i.npy    # native ECGFM dim
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class NumericalBackboneSpec:
    name: str
    family: Literal["causal_lm"]
    hf_id: str
    local_dir: str
    default_dim: int | None


NUMERICAL_BACKBONES: dict[str, NumericalBackboneSpec] = {
    "sundial": NumericalBackboneSpec(
        name="sundial",
        family="causal_lm",
        hf_id="thuml/sundial-base-128m",
        local_dir="sundial-base-128m",
        default_dim=768,
    ),
}


def canonical_nb_model(name: str) -> str:
    key = name.lower().replace("-", "_")
    if key == "none":
        return "none"
    if key not in NUMERICAL_BACKBONES:
        valid = ", ".join([*NUMERICAL_BACKBONES.keys(), "none"])
        raise ValueError(f"Unknown nb_model={name!r}. Valid choices: {valid}")
    return key


def resolve_local_or_hf(
    weight_root: str | Path,
    local_dir: str,
    hf_id: str,
    explicit_path: str | None,
    *,
    local_files_only: bool,
) -> str:
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.exists():
            return str(p.resolve())
        if local_files_only:
            raise FileNotFoundError(f"Explicit model path does not exist: {p}")
        return explicit_path

    local_path = Path(weight_root).expanduser() / local_dir
    if local_path.exists():
        return str(local_path.resolve())
    if local_files_only:
        raise FileNotFoundError(
            f"Missing local weights for {hf_id}: {local_path}\n"
            f"Expected clean layout: WEIGHT_ROOT/{local_dir}. Run tools/download_backbones.py first."
        )
    return hf_id
