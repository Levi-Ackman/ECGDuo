import json
from pathlib import Path
import numpy as np


def load_labels(data_root: Path) -> np.ndarray:
    label_src = Path(data_root) / "label" / "label.npy"
    if not label_src.exists():
        raise FileNotFoundError(f"Missing source label file: {label_src}")
    return np.load(label_src, allow_pickle=False).astype(int).reshape(-1)


def _class_counts(subjects, labels: np.ndarray) -> dict[str, int]:
    sub_labels = labels[np.asarray(subjects, dtype=int) - 1]
    uniq, cnt = np.unique(sub_labels, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(uniq, cnt)}


def _stratified_subject_folds(labels: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    subjects = np.arange(1, len(labels) + 1, dtype=int)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for cls in sorted(np.unique(labels).tolist()):
        cls_subjects = subjects[labels == cls].copy()
        rng.shuffle(cls_subjects)
        for i, sid in enumerate(cls_subjects.tolist()):
            folds[i % n_folds].append(int(sid))
    return [np.array(sorted(f), dtype=int) for f in folds]


def make_cv_splits(
    data_root: Path,
    n_folds: int,
    seed: int,
    val_ratio_in_trainval: float,
    split_root: Path,
) -> dict:
    labels = load_labels(Path(data_root))
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    if not 0.0 < val_ratio_in_trainval < 1.0:
        raise ValueError(f"val_ratio_in_trainval must be in (0, 1), got {val_ratio_in_trainval}")
    classes, counts = np.unique(labels, return_counts=True)
    undersized = {int(cls): int(count) for cls, count in zip(classes, counts) if count < n_folds}
    if undersized:
        raise ValueError(f"Each class needs at least n_folds subjects; insufficient counts: {undersized}")
    split_root = Path(split_root).resolve()
    split_root.mkdir(parents=True, exist_ok=True)

    folds = _stratified_subject_folds(labels, n_folds=n_folds, seed=seed)
    all_subjects = set(range(1, len(labels) + 1))
    summaries = []

    for fold_id, test_subjects in enumerate(folds):
        test_set = set(test_subjects.tolist())
        trainval_subjects = np.array(sorted(all_subjects - test_set), dtype=int)

        val_subjects = []
        train_subjects = []
        for cls in sorted(np.unique(labels).tolist()):
            cls_trainval = trainval_subjects[labels[trainval_subjects - 1] == cls].copy()
            if len(cls_trainval) < 2:
                raise ValueError(f"fold {fold_id}, class {int(cls)} has fewer than two train/validation subjects")
            rng_fold = np.random.default_rng(seed + 1009 + fold_id * 97 + int(cls))
            rng_fold.shuffle(cls_trainval)
            n_val = max(1, int(round(len(cls_trainval) * val_ratio_in_trainval)))
            n_val = min(n_val, len(cls_trainval) - 1)
            val_subjects.extend(cls_trainval[:n_val].tolist())
            train_subjects.extend(cls_trainval[n_val:].tolist())

        train_subjects = np.array(sorted(train_subjects), dtype=int)
        val_subjects = np.array(sorted(val_subjects), dtype=int)
        test_subjects = np.array(sorted(test_subjects), dtype=int)

        if not set(train_subjects).isdisjoint(set(val_subjects)):
            raise RuntimeError(f"fold {fold_id}: train/val subject overlap")
        if not set(train_subjects).isdisjoint(set(test_subjects)):
            raise RuntimeError(f"fold {fold_id}: train/test subject overlap")
        if not set(val_subjects).isdisjoint(set(test_subjects)):
            raise RuntimeError(f"fold {fold_id}: val/test subject overlap")

        fold_dir = split_root / f"fold_{fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.save(fold_dir / "train_subjects.npy", train_subjects)
        np.save(fold_dir / "val_subjects.npy", val_subjects)
        np.save(fold_dir / "test_subjects.npy", test_subjects)

        summary = {
            "fold": fold_id,
            "train_subjects": int(len(train_subjects)),
            "val_subjects": int(len(val_subjects)),
            "test_subjects": int(len(test_subjects)),
            "class_count_train": _class_counts(train_subjects, labels),
            "class_count_val": _class_counts(val_subjects, labels),
            "class_count_test": _class_counts(test_subjects, labels),
        }
        (fold_dir / "split_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summaries.append(summary)

    payload = {
        "source_data_root_read_only": str(Path(data_root).resolve()),
        "split_root": str(split_root),
        "seed": int(seed),
        "n_folds": int(n_folds),
        "val_ratio_in_trainval": float(val_ratio_in_trainval),
        "num_subjects": int(len(labels)),
        "class_count_all": _class_counts(np.arange(1, len(labels) + 1), labels),
        "folds": summaries,
    }
    (split_root / "cv_info.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
