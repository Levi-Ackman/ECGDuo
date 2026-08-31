from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from utils.runtime import suppress_external_output


@dataclass
class FeatureBundle:
    name: str
    model: torch.nn.Module
    dim: Optional[int]


def canonical_fm_name(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_")
    if key in {"ecgfm", "ecgfounder", "none"}:
        return key
    raise ValueError(f"Unknown FM model/version: {name}. Valid choices: ecgfm, ecgfounder, none.")


def _strip_prefix_if_present(state_dict: dict, prefix: str) -> dict:
    if state_dict and all(str(k).startswith(prefix) for k in state_dict.keys()):
        return {str(k)[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def _best_shape_matched_state_dict(state_dict: dict, model: torch.nn.Module) -> tuple[dict, dict]:
    """Return the prefix-stripped, shape-compatible subset with the largest match.

    Official and downstream ECGFounder checkpoints may be saved as raw
    state_dicts or under wrappers such as module/model/net/backbone.  We do not
    silently accept arbitrary partial loads: after prefix normalization, all
    non-dense backbone tensors are required to match the bundled Net1D shapes.
    The dense classification head is allowed to be absent/mismatched because we
    only extract frozen pooled features.
    """
    model_sd = model.state_dict()
    prefixes = [
        "",
        "module.",
        "model.",
        "net.",
        "backbone.",
        "encoder.",
        "ecg_encoder.",
        "module.model.",
        "module.net.",
        "module.backbone.",
        "model.module.",
        "state_dict.",
    ]

    candidates = []
    for prefix in prefixes:
        if prefix and not any(str(k).startswith(prefix) for k in state_dict.keys()):
            continue
        stripped = {}
        for k, v in state_dict.items():
            kk = str(k)
            if prefix and kk.startswith(prefix):
                kk = kk[len(prefix):]
            stripped[kk] = v
        shape_ok = {k: v for k, v in stripped.items() if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}
        candidates.append((prefix, stripped, shape_ok))

    if not candidates:
        return {}, {"prefix": None, "matched": 0, "missing_backbone": [], "shape_mismatch": []}

    prefix, stripped, shape_ok = max(candidates, key=lambda x: len(x[2]))
    expected_backbone = [k for k in model_sd.keys() if not k.startswith("dense.")]
    matched_backbone = [k for k in expected_backbone if k in shape_ok]
    missing_backbone = [k for k in expected_backbone if k not in shape_ok]
    shape_mismatch = []
    for k, v in stripped.items():
        if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape):
            shape_mismatch.append({"key": k, "checkpoint_shape": list(v.shape), "model_shape": list(model_sd[k].shape)})

    info = {
        "prefix": prefix,
        "matched": len(shape_ok),
        "matched_backbone": len(matched_backbone),
        "expected_backbone": len(expected_backbone),
        "missing_backbone": missing_backbone,
        "shape_mismatch": shape_mismatch,
        "ignored_keys": [k for k in stripped.keys() if k not in model_sd][:20],
    }
    return shape_ok, info


def _bootstrap_fairseq_signals_from_model_ref(model_ref: str) -> None:
    """Make a locally cloned fairseq-signals importable for ECG-FM.

    This is intentionally path-only: it does not install packages from inside
    feature workers. The launcher/download script is responsible for cloning or
    installing when needed. Workers only add the already-known local source path.
    """
    import os
    import sys
    candidates = []
    env_root = os.environ.get("ECG_WEIGHT_ROOT") or os.environ.get("WEIGHT_ROOT")
    if env_root:
        candidates.append(Path(env_root).expanduser() / "Lib" / "fairseq-signals")
    try:
        p = Path(str(model_ref)).expanduser().resolve()
        for parent in [p, *p.parents]:
            candidates.append(parent / "Lib" / "fairseq-signals")
    except Exception:
        pass
    for cand in candidates:
        if (cand / "fairseq_signals").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            old = os.environ.get("PYTHONPATH", "")
            if str(cand) not in old.split(os.pathsep):
                os.environ["PYTHONPATH"] = str(cand) + (os.pathsep + old if old else "")
            break


class FMFeatureExtractor:
    def __init__(self, name: str, model_ref: str, device: torch.device, local_files_only: bool = False):
        self.name = canonical_fm_name(name)
        self.requested_name = name
        self.model_ref = model_ref
        self.device = device
        self.local_files_only = local_files_only
        self.bundle = self._load()
        self.model = self.bundle.model
        self.model.eval()
        self.model.to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load(self) -> FeatureBundle:
        if self.name == "ecgfounder":
            return self._load_ecgfounder()
        if self.name == "ecgfm":
            return self._load_ecgfm()
        raise ValueError(f"Unknown FM model: {self.name}")

    def _resolve_ecgfm_checkpoint(self) -> Path:
        p = Path(str(self.model_ref)).expanduser()
        candidates = [
            "mimic_iv_ecg_physionet_pretrained.pt",
            "mimic_iv_ecg_finetuned.pt",
        ]
        if p.is_file():
            return p
        if p.is_dir():
            for name in candidates:
                cand = p / name
                if cand.exists():
                    return cand
            pts = sorted(p.glob("*.pt"))
            if len(pts) == 1:
                return pts[0]
            raise FileNotFoundError(
                f"Missing ECG-FM checkpoint under directory: {p}\n"
                f"Expected one of: {', '.join(candidates)}"
            )
        if "/" in str(self.model_ref) and not str(self.model_ref).endswith(".pt"):
            try:
                from huggingface_hub import hf_hub_download
                ckpt = hf_hub_download(
                    repo_id=str(self.model_ref),
                    filename="mimic_iv_ecg_physionet_pretrained.pt",
                    local_files_only=self.local_files_only,
                )
                return Path(ckpt)
            except Exception as e:
                raise FileNotFoundError(
                    f"Could not resolve ECG-FM checkpoint from HF repo '{self.model_ref}'. "
                    "Run the ECGFM extraction script once with network access, or set ECGFM_MODEL_REF "
                    "to the downloaded mimic_iv_ecg_physionet_pretrained.pt file."
                ) from e
        raise FileNotFoundError(
            f"Missing ECG-FM checkpoint: {p}\n"
            "Set ECGFM_MODEL_REF to mimic_iv_ecg_physionet_pretrained.pt, or run the provided ECGFM extraction script with network access first."
        )

    def _load_ecgfm(self) -> FeatureBundle:
        ckpt = self._resolve_ecgfm_checkpoint()
        _bootstrap_fairseq_signals_from_model_ref(str(ckpt))
        try:
            from fairseq_signals.models import build_model_from_checkpoint
        except Exception as e:
            raise ImportError(
                "ECGFM requires fairseq_signals, but it is not importable. "
                "Install/clone fairseq-signals under $WEIGHT_ROOT/Lib/fairseq-signals "
                "or run tools/download_fm_weights.py --model ecgfm first."
            ) from e

        with suppress_external_output(True):
            model = build_model_from_checkpoint(checkpoint_path=str(ckpt))
        return FeatureBundle(name="ecgfm", model=model, dim=None)

    def _resolve_ecgfounder_checkpoint(self) -> Path:
        p = Path(str(self.model_ref)).expanduser()
        candidates = ["12_lead_ECGFounder.pth"]
        if p.is_file():
            return p
        if p.is_dir():
            for name in candidates:
                cand = p / name
                if cand.exists():
                    return cand
            raise FileNotFoundError(
                f"Missing ECGFounder checkpoint under directory: {p}\n"
                f"Expected one of: {', '.join(candidates)}"
            )
        # Allow MODEL_REF=PKUDigitalHealth/ECGFounder for manual/online usage.
        if "/" in str(self.model_ref) and not str(self.model_ref).endswith(".pth"):
            try:
                from huggingface_hub import hf_hub_download
                ckpt = hf_hub_download(
                    repo_id=str(self.model_ref),
                    filename="12_lead_ECGFounder.pth",
                    local_files_only=self.local_files_only,
                )
                return Path(ckpt)
            except Exception as e:
                raise FileNotFoundError(
                    f"Could not resolve ECGFounder checkpoint from HF repo '{self.model_ref}'. "
                    "Run `python tools/download_fm_weights.py --model ecgfounder --weight_root <WEIGHT_ROOT>` first, or set ECGFM_MODEL_REF to 12_lead_ECGFounder.pth."
                ) from e
        raise FileNotFoundError(
            f"Missing ECGFounder checkpoint: {p}\n"
            "Run `python tools/download_fm_weights.py --model ecgfounder --weight_root <WEIGHT_ROOT>` or set ECGFM_MODEL_REF to the downloaded 12_lead_ECGFounder.pth."
        )

    def _load_ecgfounder(self) -> FeatureBundle:
        from fm_extractors.ecgfounder_net import build_ecgfounder_12lead

        ckpt = self._resolve_ecgfounder_checkpoint()
        model = build_ecgfounder_12lead(return_features=True, n_classes=150)
        try:
            checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(ckpt, map_location="cpu")
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model", "model_state_dict", "net"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    state_dict = checkpoint[key]
                    break
            else:
                state_dict = checkpoint
        else:
            raise RuntimeError(f"Unsupported ECGFounder checkpoint object type: {type(checkpoint)}")
        state_dict = {str(k): v for k, v in state_dict.items() if torch.is_tensor(v)}
        matched_state, match_info = _best_shape_matched_state_dict(state_dict, model)
        if not matched_state:
            example = list(state_dict.keys())[:8]
            raise RuntimeError(
                "ECGFounder checkpoint does not look compatible with the bundled Net1D architecture. "
                f"No shape-compatible keys found. Example checkpoint keys: {example}"
            )
        missing_backbone = match_info.get("missing_backbone", [])
        expected_backbone = int(match_info.get("expected_backbone", 0))
        matched_backbone = int(match_info.get("matched_backbone", 0))
        if missing_backbone:
            raise RuntimeError(
                "ECGFounder checkpoint is not a complete match for the Net1D backbone. "
                f"Matched backbone tensors {matched_backbone}/{expected_backbone}. "
                f"First missing backbone keys: {missing_backbone[:10]}. "
                f"Prefix tried/selected: {match_info.get('prefix')!r}."
            )
        load_msg = model.load_state_dict(matched_state, strict=False)
        missing = list(getattr(load_msg, "missing_keys", []))
        unexpected = list(getattr(load_msg, "unexpected_keys", []))
        # Dense keys are allowed to be missing/mismatched because this baseline
        # uses pooled ECGFounder features and trains its own downstream head.
        non_dense_missing = [k for k in missing if not k.startswith("dense.")]
        if non_dense_missing:
            raise RuntimeError(
                "Unexpected non-dense ECGFounder weights missing after compatibility filtering. "
                f"First missing keys: {non_dense_missing[:10]}"
            )
        return FeatureBundle(name="ecgfounder", model=model, dim=model.feature_dim)

    @torch.inference_mode()
    def encode(self, windows_bcl: torch.Tensor) -> torch.Tensor:
        """Encode ECG windows [B, 12, T] into [B, D] at each dataset's native sampling rate."""
        windows_bcl = windows_bcl.to(self.device, non_blocking=True).float()
        if self.name == "ecgfounder":
            return self._encode_ecgfounder(windows_bcl)
        if self.name == "ecgfm":
            return self._encode_ecgfm(windows_bcl)
        raise ValueError(self.name)


    def _extract_embedding_from_output(self, out, *, model_name: str) -> torch.Tensor:
        for attr in ("pooler_output", "embeddings", "embedding", "features", "last_hidden_state"):
            if hasattr(out, attr):
                v = getattr(out, attr)
                if v is not None:
                    out = v
                    break
        if isinstance(out, dict):
            for key in ("pooler_output", "embeddings", "embedding", "features", "last_hidden_state", "hidden_states"):
                if key in out and out[key] is not None:
                    out = out[key]
                    break
        if isinstance(out, (list, tuple)) and len(out) > 0:
            # Prefer the last hidden state / pooled feature. If hidden_states is returned,
            # use its final element.
            out = out[0]
        if isinstance(out, (list, tuple)) and len(out) > 0 and torch.is_tensor(out[-1]):
            out = out[-1]
        if not torch.is_tensor(out):
            raise RuntimeError(f"Unsupported {model_name} output type: {type(out)}")
        if out.dim() == 3:
            out = out.mean(dim=1)
        elif out.dim() > 3:
            out = out.reshape(out.shape[0], -1)
        if out.dim() != 2:
            raise RuntimeError(f"Expected {model_name} pooled feature [B,D], got {tuple(out.shape)}")
        return torch.nan_to_num(out.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)

    def _encode_ecgfm(self, windows_bcl: torch.Tensor) -> torch.Tensor:
        out = self.model(source=windows_bcl)
        if isinstance(out, dict):
            if "encoder_out" in out and torch.is_tensor(out["encoder_out"]):
                h = out["encoder_out"]
                if h.dim() == 3:
                    denom = (h != 0).sum(dim=1).clamp_min(1)
                    emb = h.sum(dim=1) / denom
                elif h.dim() == 2:
                    emb = h
                else:
                    raise RuntimeError(f"Unsupported ECG-FM encoder_out shape: {tuple(h.shape)}")
                return torch.nan_to_num(emb.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
            for key in ("features", "embedding", "embeddings", "x", "out"):
                if key in out and torch.is_tensor(out[key]):
                    return self._extract_embedding_from_output(out[key], model_name="ECGFM")
            raise RuntimeError(f"Unsupported ECG-FM output keys: {list(out.keys())}")
        return self._extract_embedding_from_output(out, model_name="ECGFM")

    def _encode_ecgfounder(self, windows_bcl: torch.Tensor) -> torch.Tensor:
        # Deliberately uses the project's existing fixed-window signal tensor directly:
        # no ECGFounder dataset.py filtering/z-score/resampling pipeline is applied here.
        out = self.model(windows_bcl)
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            emb = out[1]
        elif isinstance(out, dict):
            for key in ("features", "deep_features", "embedding", "embeddings"):
                if key in out:
                    emb = out[key]
                    break
            else:
                raise RuntimeError(f"Unsupported ECGFounder output keys: {list(out.keys())}")
        elif torch.is_tensor(out) and out.dim() == 2:
            emb = out
        else:
            raise RuntimeError(f"Unsupported ECGFounder output type/shape: {type(out)}")
        if emb.dim() != 2:
            raise RuntimeError(f"Expected ECGFounder pooled features [B,D], got {tuple(emb.shape)}")
        emb = torch.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
        return emb.detach().float().cpu()
