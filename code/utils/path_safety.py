from pathlib import Path
from typing import Iterable, Union

PathLike = Union[str, Path]


def _resolve_existing_or_future(path: Path) -> Path:
    """Resolve a path even when the final directory/file does not exist yet."""
    path = Path(path).expanduser()
    if path.exists():
        return path.resolve()

    parts = []
    cur = path
    while not cur.exists() and cur != cur.parent:
        parts.append(cur.name)
        cur = cur.parent
    base = cur.resolve() if cur.exists() else Path.cwd().resolve()
    for name in reversed(parts):
        base = base / name
    return base


def is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def assert_not_inside_source(data_root: PathLike, write_paths: Iterable[PathLike]) -> None:
    """Reject any writable path that is the source dataset root or inside it.

    The raw ECG dataset directory must be treated as read-only. This prevents
    accidental creation of split files, features, checkpoints, logs, caches, or
    temporary files under directories such as:
        /datasets/ECGDuo/CPSC2018_500
    """
    src = _resolve_existing_or_future(Path(data_root))
    for path in write_paths:
        dst = _resolve_existing_or_future(Path(path))
        if dst == src or is_relative_to(dst, src):
            raise ValueError(
                "Unsafe writable path detected. The source dataset directory is read-only.\n"
                f"  data_root:  {src}\n"
                f"  write_path: {dst}\n"
                "Move all derived artifacts to a separate feature/output directory, e.g.\n"
                "  ./features/CPSC2018_500"
            )


def assert_source_layout(data_root: PathLike) -> None:
    root = Path(data_root)
    label_path = root / "label" / "label.npy"
    sub_dir = root / "sub"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing source label file: {label_path}")
    if not sub_dir.exists():
        raise FileNotFoundError(f"Missing source subject directory: {sub_dir}")
