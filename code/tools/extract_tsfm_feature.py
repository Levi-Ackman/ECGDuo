import argparse
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.runtime import configure_runtime, suppress_external_output
configure_runtime()

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from models.backbone_registry import (
    NUMERICAL_BACKBONES,
    canonical_nb_model,
    resolve_local_or_hf,
)
from utils.path_safety import assert_not_inside_source, assert_source_layout
from utils.seed import set_seed, assert_reproducible_env
from utils.npy_io import pool_leads_to_2d, read_npy_shape


def _extract_hidden_state(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    for attr in ["embeddings", "last_hidden_state", "encoder_last_hidden_state"]:
        if hasattr(output, attr):
            value = getattr(output, attr)
            if value is not None:
                return value
    if hasattr(output, "hidden_states") and output.hidden_states is not None:
        return output.hidden_states[-1]
    if isinstance(output, dict):
        for key in ["embeddings", "last_hidden_state", "encoder_last_hidden_state"]:
            if key in output and output[key] is not None:
                return output[key]
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise RuntimeError(f"Unsupported numerical backbone output type: {type(output)}")




def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "cublas" in msg and "alloc" in msg


def _run_causal_target(target, x_in: torch.Tensor, *, output_hidden_states: bool):
    kwargs = dict(input_ids=x_in, use_cache=False, return_dict=True)
    if output_hidden_states:
        kwargs["output_hidden_states"] = True
    try:
        return target(**kwargs)
    except TypeError:
        # Some custom TS causal decoders do not expose the full HF forward
        # signature. Remove optional flags stepwise while preserving the same
        # continuous input tensor.
        kwargs.pop("use_cache", None)
        try:
            return target(**kwargs)
        except TypeError:
            kwargs.pop("return_dict", None)
            kwargs.pop("output_hidden_states", None)
            return target(input_ids=x_in)

def _pool_hidden(h: torch.Tensor, pool: str) -> torch.Tensor:
    if h.ndim == 4:
        h = h.mean(dim=1)
    if h.ndim == 3:
        if pool == "last":
            h = h[:, -1, :]
        elif pool == "mean":
            h = h.mean(dim=1)
        else:
            raise ValueError(f"Unsupported pool: {pool}")
    elif h.ndim != 2:
        h = h.reshape(h.shape[0], -1)
    return h.float()


def _validate_feature_batch(feat: torch.Tensor, *, model_name: str, expected_dim: int | None, stage: str) -> torch.Tensor:
    """Fail early if any backbone returns an unexpected representation shape/value.

    This catches branch-specific issues at feature extraction time rather than
    allowing stale/wrong-dimension features to reach packing or training. The
    check skips the
    expected-dimension equality check when a registry entry deliberately uses
    default_dim=None.
    """
    if feat.ndim != 2:
        raise RuntimeError(f"{stage}/{model_name} must return [B, D], got {tuple(feat.shape)}")
    if feat.shape[0] <= 0 or feat.shape[1] <= 0:
        raise RuntimeError(f"{stage}/{model_name} returned an empty feature tensor: {tuple(feat.shape)}")
    if expected_dim is not None and int(feat.shape[1]) != int(expected_dim):
        raise RuntimeError(
            f"{stage}/{model_name} feature dim mismatch: got D={int(feat.shape[1])}, "
            f"expected D={int(expected_dim)} from backbone registry. This usually means the loader "
            "is pooling the wrong output or the selected checkpoint is not the intended base model."
        )
    if not torch.isfinite(feat).all():
        raise RuntimeError(f"{stage}/{model_name} produced NaN/Inf features.")
    return feat




def _make_fixed_length_chunks(
    x: torch.Tensor,
    *,
    chunk_len: int = 512,
    chunk_stride: int | None = None,
    pad_last: bool = True,
) -> tuple[torch.Tensor, int]:
    """Split each lead signal into fixed-length chunks without downsampling.

    The previous extractor compressed a full ECG lead from T samples to a bounded
    length before sending it to the TSFM. This function implements the updated
    design: preserve the native temporal samples, split the lead into 512-sample
    windows, encode each window independently, and aggregate chunk-level features
    back to one feature per lead.

    Args:
        x: [B, T] lead-signal batch.
        chunk_len: TSFM input length per chunk. Default 512.
        chunk_stride: Step between chunk starts. Default equals chunk_len, i.e.,
            non-overlapping chunks.
        pad_last: Pad the final partial chunk with zeros instead of dropping it.

    Returns:
        chunks: [B * K, chunk_len].
        K: number of chunks per original lead signal.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected [B, T] lead batch, got {tuple(x.shape)}")
    chunk_len = int(chunk_len)
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be positive, got {chunk_len}")
    if chunk_stride is None or int(chunk_stride) <= 0:
        chunk_stride = chunk_len
    chunk_stride = int(chunk_stride)
    B, T = x.shape
    if T <= 0:
        raise ValueError("Cannot chunk an empty ECG signal with T=0")

    starts = list(range(0, T, chunk_stride))
    if not starts:
        starts = [0]
    parts = []
    for start in starts:
        end = min(start + chunk_len, T)
        seg = x[:, start:end]
        if seg.shape[1] < chunk_len:
            if not pad_last:
                continue
            seg = F.pad(seg, (0, chunk_len - seg.shape[1]), mode="constant", value=0.0)
        parts.append(seg)
    if not parts:
        # This only happens when pad_last=False and T<chunk_len. Keep one padded
        # chunk so that every input window still produces a valid feature.
        parts = [F.pad(x, (0, chunk_len - T), mode="constant", value=0.0)]
    stacked = torch.stack(parts, dim=1).contiguous()  # [B, K, chunk_len]
    K = stacked.shape[1]
    return stacked.view(B * K, chunk_len), K

def _torch_load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(path), map_location="cpu")
    except Exception as e:
        msg = str(e).lower()
        if "weights_only" in msg or "safe" in msg or "pickle" in msg:
            state = torch.load(str(path), map_location="cpu", weights_only=False)
        else:
            raise
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported checkpoint object in {path}: {type(state)}")
    return {str(k): v for k, v in state.items() if torch.is_tensor(v)}


def _local_pytorch_bin(model_ref: str | Path) -> Path | None:
    p = Path(model_ref).expanduser()
    if p.is_dir():
        candidate = p / "pytorch_model.bin"
        if candidate.exists():
            return candidate
    return None


def _load_transformers_auto_with_bin_fallback(
    auto_model_cls,
    auto_config_cls,
    model_ref,
    *,
    local_files_only: bool,
    trust_remote_code: bool,
    torch_dtype=None,
):
    load_kwargs = dict(
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        use_safetensors=True,
    )
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    try:
        return auto_model_cls.from_pretrained(
            model_ref,
            **load_kwargs,
        )
    except Exception as e:
        bin_path = _local_pytorch_bin(model_ref)
        msg = str(e)
        if bin_path is None or ("torch.load" not in msg and "safetensors" not in msg and "vulnerability" not in msg):
            raise
        config = auto_config_cls.from_pretrained(
            model_ref,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        model = auto_model_cls.from_config(config, trust_remote_code=trust_remote_code)
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        state = _torch_load_state_dict(bin_path)
        missing, unexpected = model.load_state_dict(state, strict=False)
        loaded = len(state) - len(unexpected)
        if loaded <= 0:
            raise RuntimeError(
                f"Manual .bin fallback loaded no matching numerical weights from {bin_path}. "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            ) from e
        return model






def load_numerical_model(args, device: torch.device):
    nb_model = canonical_nb_model(args.nb_model)
    spec = NUMERICAL_BACKBONES[nb_model]
    model_ref = resolve_local_or_hf(
        args.weight_root,
        spec.local_dir,
        spec.hf_id,
        args.model_path,
        local_files_only=args.local_files_only,
    )
    if spec.family != "causal_lm":
        raise ValueError(f"Unsupported numerical backbone family: {spec.family}")
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as e:
        raise ImportError("Numerical backbone extraction requires `transformers`.") from e
    torch_dtype = None
    with suppress_external_output(True):
        model = _load_transformers_auto_with_bin_fallback(
            AutoModelForCausalLM,
            AutoConfig,
            model_ref,
            local_files_only=args.local_files_only,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        ).to(device)
    model.eval()

    return {"model": model, "spec": spec, "model_ref": model_ref}



def _encode_fixed_chunk_batch(bundle: dict, x: torch.Tensor, pool: str = "mean", amp: bool = True) -> torch.Tensor:
    """Encode an already fixed-length chunk batch: [B_chunk, chunk_len] -> [B_chunk, D]."""
    model = bundle["model"]
    spec = bundle["spec"]
    autocast_enabled = bool(amp and x.is_cuda)

    h = None
    with torch.amp.autocast("cuda", enabled=autocast_enabled):
        if spec.family != "causal_lm":
            raise ValueError(f"Unsupported numerical backbone family: {spec.family}")
        # Sundial uses a causal decoder-like interface. We run the
        # decoder/body instead of the LM head to avoid materializing logits.
        target = None
        if hasattr(model, "get_decoder"):
            try:
                target = model.get_decoder()
            except Exception:
                target = None
        if target is None and hasattr(model, "model"):
            target = model.model
        if target is None:
            target = model

        output = _run_causal_target(target, x, output_hidden_states=False)
        try:
            h = _extract_hidden_state(output)
        except RuntimeError:
            output = _run_causal_target(target, x, output_hidden_states=True)
            h = _extract_hidden_state(output)

    if h is None:
        h = _extract_hidden_state(output)
    return _pool_hidden(h, pool=pool)


@torch.no_grad()
def encode_lead(
    bundle: dict,
    x: torch.Tensor,
    pool: str = "mean",
    amp: bool = True,
    chunk_len: int = 512,
    chunk_stride: int | None = None,
    chunk_agg: str = "mean",
    chunk_batch_size: int | None = None,
) -> torch.Tensor:
    """Encode one ECG lead batch by 512-window TSFM extraction + aggregation.

    Args:
        bundle: returned by load_numerical_model.
        x: [B, T] float tensor. No temporal downsampling/compression is applied.
        pool: mean or last over the TSFM tokens inside each chunk.
        chunk_len: length of each TSFM input window. Default 512.
        chunk_stride: non-overlapping by default.
        chunk_agg: aggregation over chunk features. Currently mean is the default
            and recommended setting for one final feature per lead.
        chunk_batch_size: micro-batch size over flattened chunks.

    Returns:
        feature: [B, D], one aggregated feature per original lead signal.
    """
    x = x.float()
    chunks, n_chunks = _make_fixed_length_chunks(
        x, chunk_len=chunk_len, chunk_stride=chunk_stride, pad_last=True
    )
    if chunk_batch_size is None or int(chunk_batch_size) <= 0:
        chunk_batch_size = chunks.shape[0]
    chunk_batch_size = max(1, int(chunk_batch_size))

    feat_parts = []
    for st in range(0, chunks.shape[0], chunk_batch_size):
        feat_parts.append(_encode_fixed_chunk_batch(bundle, chunks[st:st + chunk_batch_size], pool=pool, amp=amp))
    chunk_feat = torch.cat(feat_parts, dim=0)  # [B*K, D]
    B = x.shape[0]
    chunk_feat = chunk_feat.view(B, n_chunks, -1)

    if chunk_agg == "mean":
        return chunk_feat.mean(dim=1)
    if chunk_agg == "max":
        return chunk_feat.max(dim=1).values
    raise ValueError(f"Unsupported chunk_agg: {chunk_agg}")


def load_subject(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)
    if arr.ndim != 3:
        raise ValueError(f"{path} must be [M, T, 12] or [M, 12, T], got {arr.shape}")
    if arr.shape[-1] == 12:
        canonical = arr
    elif arr.shape[1] == 12:
        canonical = np.transpose(arr, (0, 2, 1))
    else:
        raise ValueError(f"{path} must have exactly 12 ECG leads, got {arr.shape}")
    return np.ascontiguousarray(canonical, dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Extract native TSFM features as [M, D_tsfm]; per-lead features are averaged before saving")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--weight_root", type=str, default="./weights")
    parser.add_argument("--nb_model", type=str, default="sundial")
    parser.add_argument("--model_path", type=str, default=None, help="Optional explicit local numerical backbone path")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64, help="Initial batch over flattened lead windows [M*12, T]. The extractor automatically backs off on CUDA OOM.")
    parser.add_argument("--min_batch_size", type=int, default=1, help="Smallest micro-batch allowed during automatic CUDA OOM backoff")
    parser.add_argument("--chunk_len", type=int, default=512, help="TSFM input length for each non-downsampled ECG chunk")
    parser.add_argument("--chunk_stride", type=int, default=512, help="Stride between ECG chunks; default 512 gives non-overlapping windows")
    parser.add_argument("--chunk_agg", type=str, default="mean", choices=["mean", "max"], help="Aggregation over chunk-level features to obtain one feature per lead")
    parser.add_argument("--chunk_batch_size", type=int, default=None, help="Micro-batch size over flattened chunks. Default: same as --batch_size")
    parser.add_argument("--pool", type=str, default="mean", choices=["mean", "last"])
    parser.add_argument("--lead_agg", type=str, default="mean", choices=["mean"], help="Aggregation over the 12 lead features; the paper-main protocol uses mean")
    parser.add_argument("--save_dtype", type=str, default="float32", choices=["float32", "float16"])
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False, help="Use autocast during extraction for speed/memory")
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validate_dim", action=argparse.BooleanOptionalAction, default=False, help="Strictly compare extracted D with registry dim. Default is off because TSFM wrappers may expose different hidden/projection dims; downstream dims are inferred from saved features.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-rank startup lines and progress bars")
    return parser.parse_args()


def main():
    args = parse_args()
    args.nb_model = canonical_nb_model(args.nb_model)
    os.environ["PYTHONHASHSEED"] = str(args.seed + args.rank)
    if args.deterministic:
        assert_reproducible_env(strict=True)
    set_seed(args.seed + args.rank, deterministic=args.deterministic)
    torch.set_grad_enabled(False)

    if args.local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    assert_source_layout(data_root)
    assert_not_inside_source(data_root, [out_dir])

    out_dir.mkdir(parents=True, exist_ok=True)

    label_path = data_root / "label" / "label.npy"
    n_subjects = int(len(np.load(label_path, allow_pickle=False)))
    subject_ids = list(range(1, n_subjects + 1))
    subject_ids = subject_ids[args.rank :: args.world_size]

    complete = True
    for sid in subject_ids:
        src = data_root / "sub" / f"sub_{sid}.npy"
        dst = out_dir / f"sub_{sid}.npy"
        if not src.exists() or not dst.exists():
            complete = False
            break
        src_shape = read_npy_shape(src)
        dst_shape = read_npy_shape(dst)
        if len(src_shape) != 3 or len(dst_shape) != 2 or int(dst_shape[0]) != int(src_shape[0]) or int(dst_shape[1]) <= 0:
            complete = False
            break
    if complete:
        if args.rank == 0 and not args.quiet:
            print(f"[OK] TSFM native features already complete: {out_dir}", flush=True)
        return

    device = torch.device(args.device)
    bundle = load_numerical_model(args, device)
    if args.rank == 0 and not args.quiet:
        print(
            f"[TSFM extractor] model={args.nb_model}, "
            f"family={bundle['spec'].family}, chunk_len={args.chunk_len}, "
            f"chunk_stride={args.chunk_stride}, chunk_agg={args.chunk_agg}, "
            f"lead_batch_size={args.batch_size}, chunk_batch_size={args.chunk_batch_size or args.batch_size}, "
            f"model_ref={bundle['model_ref']}",
            flush=True,
        )

    show_progress = (args.rank == 0) and (not args.quiet)
    for sid in tqdm(subject_ids, desc=f"NB-{args.nb_model}", disable=not show_progress):
        src = data_root / "sub" / f"sub_{sid}.npy"
        dst = out_dir / f"sub_{sid}.npy"
        if dst.exists():
            continue
        tmp_dst = dst.with_name(dst.name + f".rank{args.rank}.tmp.npy")
        if tmp_dst.exists():
            tmp_dst.unlink()
        if not src.exists():
            continue

        x = load_subject(src)  # [M, T, 12]
        M, T, n_leads = x.shape
        flat = np.transpose(x, (0, 2, 1)).reshape(M * n_leads, T)  # [M*12, T]
        feats = []
        st = 0
        cur_bs = max(1, int(args.batch_size))
        min_bs = max(1, int(args.min_batch_size))
        while st < flat.shape[0]:
            end = min(st + cur_bs, flat.shape[0])
            batch_np = flat[st:end]
            batch = None
            try:
                batch = torch.from_numpy(batch_np).to(device, non_blocking=True)
                with suppress_external_output(True):
                    feat = encode_lead(
                        bundle,
                        batch,
                        pool=args.pool,
                        amp=args.amp,
                        chunk_len=args.chunk_len,
                        chunk_stride=args.chunk_stride,
                        chunk_agg=args.chunk_agg,
                        chunk_batch_size=args.chunk_batch_size or cur_bs,
                    )
                expected_dim = bundle["spec"].default_dim if args.validate_dim else None
                feat = _validate_feature_batch(feat, model_name=args.nb_model, expected_dim=expected_dim, stage="numerical")
                feats.append(feat.cpu())
                st = end
                # Conservative recovery: after an OOM-triggered shrink, do not
                # automatically grow back. This keeps memory stable across subjects.
            except RuntimeError as e:
                if not _is_cuda_oom(e):
                    raise
                if batch is not None:
                    del batch
                torch.cuda.empty_cache()
                if cur_bs <= min_bs:
                    raise RuntimeError(
                        f"CUDA OOM even at lead batch_size={cur_bs}, chunk_len={args.chunk_len}. "
                        "Reduce EXTRACT_BATCH_SIZE or chunk_len."
                    )
                new_bs = max(min_bs, cur_bs // 2)
                if args.rank == 0 and not args.quiet:
                    print(
                        f"[INFO] CUDA OOM in TS extractor at subject {sid}: "
                        f"lead_batch_size {cur_bs} -> {new_bs}; chunk_len={args.chunk_len}",
                        flush=True,
                    )
                cur_bs = new_bs
                continue
        flat_feat = torch.cat(feats, dim=0).numpy()  # [M*12, D_NB]
        # ECGDuo protocol: average all ECG leads during extraction but keep native TSFM dimension.
        if args.lead_agg != "mean":
            raise ValueError(f"Unsupported lead_agg: {args.lead_agg}")
        numerical = pool_leads_to_2d(flat_feat.reshape(M, n_leads, -1))  # [M, D_tsfm_native]
        if numerical.ndim != 2:
            raise RuntimeError(f"Native TSFM feature must be [M,D_tsfm], got {numerical.shape}")
        if not np.isfinite(numerical).all():
            raise FloatingPointError(f"Non-finite native TSFM feature for subject {sid}")
        dtype = np.float16 if args.save_dtype == "float16" else np.float32
        np.save(tmp_dst, numerical.astype(dtype, copy=False))
        tmp_dst.replace(dst)


if __name__ == "__main__":
    main()
