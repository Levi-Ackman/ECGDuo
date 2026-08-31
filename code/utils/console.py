from __future__ import annotations
from typing import Mapping, Sequence, Any

_WIDTH = 112


def _print(msg: str = "") -> None:
    print(msg, flush=True)


def section(title: str) -> None:
    _print("")
    _print(f"==> {title}")
    _print("-" * _WIDTH)


def kv(items: Mapping[str, Any] | Sequence[tuple[str, Any]], indent: int = 2) -> None:
    pairs = list(items.items()) if isinstance(items, Mapping) else list(items)
    width = max((len(str(k)) for k, _ in pairs), default=0)
    prefix = " " * indent
    for k, v in pairs:
        _print(f"{prefix}{str(k):<{width}} : {v}")


def ok(msg: str) -> None:
    _print(f"[OK] {msg}")


def warn(msg: str) -> None:
    _print(f"[INFO] {msg}")


def fmt_metric(v: float) -> str:
    try:
        return f"{float(v) * 100.0:.2f}"
    except Exception:
        return "NA"
