# Derived from the corresponding authoritative ECGDuo preprocessing notebook.
# The release wrapper requires explicit raw and output roots to fail safely.

# %% [code cell 1]
from pathlib import Path
import os
from collections import Counter
import re
import shutil

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if not os.environ.get("ECGDUO_RAW_ROOT") or not os.environ.get("ECGDUO_OUTPUT_ROOT"):
    raise EnvironmentError("Set ECGDUO_RAW_ROOT and ECGDUO_OUTPUT_ROOT before preprocessing.")
ROOT = Path(os.environ["ECGDUO_RAW_ROOT"]).expanduser().resolve()
PROCESSED_ROOT = Path(os.environ["ECGDUO_OUTPUT_ROOT"]).expanduser().resolve()
OUT_DIR = PROCESSED_ROOT / "CODE15_400"
DATASET_ID = "CODE15_400"

FS = 400
SEG_LEN = 3 * FS
EXPECTED_CODE15_SHAPE = (4096, 12)
CHUNK_SIZE = 512
PADDING_EPS = 1e-8

OVERWRITE = os.environ.get("ECGDUO_OVERWRITE", "0") == "1"
SKIP_INVALID_RECORDS = True

STD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

LABEL_GROUPS = [
    {"id": 0, "abbr": "NORM", "name": "Normal ECG", "cols": ["normal_ecg", "normal", "NORM"]},
    {"id": 1, "abbr": "AF", "name": "Atrial fibrillation", "cols": ["AF", "af", "atrial_fibrillation"]},
    {"id": 2, "abbr": "SB", "name": "Sinus bradycardia", "cols": ["SB", "sb", "sinus_bradycardia", "bradycardia"]},
    {"id": 3, "abbr": "ST", "name": "Sinus tachycardia", "cols": ["ST", "st", "sinus_tachycardia", "tachycardia"]},
    {"id": 4, "abbr": "CD", "name": "Conduction disturbance", "cols": ["1dAVb", "1dAVB", "IAVB", "AVB", "RBBB", "LBBB"]},
]


PREPROCESS_FLOW = 'CODE-15@400Hz -> exams.csv labels (+patient consistency if available) -> HDF5 [4096,12] shape check -> remove zero-padding -> per-lead z-score -> 3s segments -> save sub_i.npy + label.npy'


# %% [code cell 2]
def find_hdf5_parts(root: Path):
    files = sorted(
        root.glob("exams_part*.hdf5"),
        key=lambda p: int(re.search(r"part(\d+)", p.name).group(1))
    )
    if len(files) == 0:
        files = sorted(
            root.rglob("exams_part*.hdf5"),
            key=lambda p: int(re.search(r"part(\d+)", p.name).group(1))
        )
    if len(files) == 0:
        raise FileNotFoundError("No exams_part*.hdf5 files found.")
    return files


def find_exams_csv(root: Path):
    p = root / "exams.csv"
    if p.exists():
        return p
    files = sorted(root.rglob("exams.csv"))
    if len(files) == 0:
        raise FileNotFoundError("Cannot find exams.csv.")
    return files[0]


H5_FILES = find_hdf5_parts(ROOT)
EXAMS_CSV = find_exams_csv(ROOT)

print("EXAMS_CSV:", EXAMS_CSV)
print("HDF5 files:", len(H5_FILES))
print("first:", H5_FILES[0])
print("last:", H5_FILES[-1])
print("OUT_DIR:", OUT_DIR)


# %% [code cell 3]
# Inspect HDF5 structure.

with h5py.File(H5_FILES[0], "r") as f:
    print("keys:", list(f.keys()))
    for k in f.keys():
        obj = f[k]
        if hasattr(obj, "shape"):
            print(k, obj.shape, obj.dtype)
    print("attrs:", dict(f.attrs))


# %% [code cell 4]
def find_key(f, candidates):
    keys = list(f.keys())
    low = {k.lower(): k for k in keys}

    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]

    for k in keys:
        lk = k.lower()
        if any(c.lower() in lk for c in candidates):
            return k

    return None


def get_h5_keys(h5_path):
    with h5py.File(h5_path, "r") as f:
        trace_key = find_key(f, ["tracings", "trace", "signals", "signal", "ecg", "data", "x"])
        id_key = find_key(f, ["exam_id", "exam_ids", "id", "ids"])

        if trace_key is None:
            raise KeyError(f"Cannot find ECG tracing dataset in {h5_path}. Keys={list(f.keys())}")
        if id_key is None:
            raise KeyError(f"Cannot find exam_id dataset in {h5_path}. Keys={list(f.keys())}")

    return trace_key, id_key


TRACE_KEY, ID_KEY = get_h5_keys(H5_FILES[0])
print("TRACE_KEY:", TRACE_KEY)
print("ID_KEY:", ID_KEY)


# %% [code cell 5]
def bool_value(x):
    if pd.isna(x):
        return False
    if isinstance(x, str):
        return x.strip().lower() in {"1", "true", "t", "yes", "y"}
    return bool(x)


def resolve_existing_cols(df, candidates):
    col_map = {c.lower(): c for c in df.columns}
    out = []
    for c in candidates:
        if c.lower() in col_map:
            out.append(col_map[c.lower()])
    return sorted(set(out))


df = pd.read_csv(EXAMS_CSV)
df.columns = [str(c).strip() for c in df.columns]

print("exams.csv shape:", df.shape)
print("columns:", list(df.columns))

col_lookup = {c.lower(): c for c in df.columns}
exam_id_col = None
for c in ["exam_id", "id_exam", "id", "examid"]:
    if c in col_lookup:
        exam_id_col = col_lookup[c]
        break

if exam_id_col is None:
    raise KeyError("Cannot find exam_id column in exams.csv.")

print("exam_id_col:", exam_id_col)

# Optional but strict: if CODE-15 metadata exposes a patient/subject identifier,
# discard patients whose selected ECG exams map to different target labels.
subject_id_col = None
for c in ["patient_id", "id_patient", "subject_id", "id_subject", "patientid", "subjectid"]:
    if c in col_lookup:
        subject_id_col = col_lookup[c]
        break
print("subject_id_col:", subject_id_col if subject_id_col is not None else "not found; exam-level samples only")

resolved_cols = {}
for g in LABEL_GROUPS:
    cols = resolve_existing_cols(df, g["cols"])
    resolved_cols[g["abbr"]] = cols
    print(g["abbr"], "->", cols)

missing = [g["abbr"] for g in LABEL_GROUPS if len(resolved_cols[g["abbr"]]) == 0]
if missing:
    raise KeyError(f"Missing label columns for groups: {missing}")


# %% [code cell 6]
LABEL_MAP = {
    g["id"]: {
        "id": g["id"],
        "abbr": g["abbr"],
        "name": g["name"],
        "raw": resolved_cols[g["abbr"]],
    }
    for g in LABEL_GROUPS
}


def row_hits(row):
    hits = []
    for g in LABEL_GROUPS:
        cols = resolved_cols[g["abbr"]]
        if any(bool_value(row[c]) for c in cols):
            hits.append(g["id"])
    return hits


exam_to_label = {}
drop_no_target = 0
drop_multi_target = 0
drop_norm_with_other = 0

for _, row in df.iterrows():
    exam_id = int(row[exam_id_col])
    hits = row_hits(row)

    if len(hits) == 0:
        drop_no_target += 1
        continue

    if 0 in hits and len(hits) > 1:
        drop_norm_with_other += 1
        continue

    if len(hits) != 1:
        drop_multi_target += 1
        continue

    exam_to_label[exam_id] = hits[0]

print("total exams in csv:", len(df))
print("usable labeled exams:", len(exam_to_label))
print("drop_no_target:", drop_no_target)
print("drop_multi_target:", drop_multi_target)
print("drop_norm_with_other:", drop_norm_with_other)

# Enforce subject-level label consistency when a patient/subject id column is available.
if subject_id_col is not None and len(exam_to_label) > 0:
    tmp = df[[exam_id_col, subject_id_col]].copy()
    tmp = tmp[tmp[exam_id_col].notna() & tmp[subject_id_col].notna()]
    tmp[exam_id_col] = tmp[exam_id_col].astype(int)
    tmp = tmp[tmp[exam_id_col].isin(exam_to_label)]
    tmp["_label"] = tmp[exam_id_col].map(exam_to_label)

    subject_label_sets = tmp.groupby(subject_id_col)["_label"].agg(lambda s: set(map(int, s)))
    inconsistent_subjects = set(subject_label_sets[subject_label_sets.apply(len) > 1].index)
    drop_inconsistent_subject = int(tmp[subject_id_col].isin(inconsistent_subjects).sum())

    if inconsistent_subjects:
        bad_exam_ids = set(tmp.loc[tmp[subject_id_col].isin(inconsistent_subjects), exam_id_col].astype(int).tolist())
        exam_to_label = {eid: lab for eid, lab in exam_to_label.items() if eid not in bad_exam_ids}

    print("drop_inconsistent_subject_exams:", drop_inconsistent_subject)

print("label counts:", Counter(exam_to_label.values()))


# %% [code cell 7]
def fix_signal_shape(x):
    x = np.asarray(x, dtype=np.float32)

    # CODE-15 HDF5 tracing contract is fixed [4096, 12].
    # Do not silently transpose here; a different shape means the source schema changed.
    if x.shape != EXPECTED_CODE15_SHAPE:
        raise ValueError(f"Expected CODE-15 tracing shape {EXPECTED_CODE15_SHAPE}, got {x.shape}")

    return x


def remove_zero_padding(x, eps=PADDING_EPS):
    # CODE-15 stores all tracings as 4096 samples by zero-padding both sides.
    # Keep the contiguous region between the first and last non-zero row.
    row_valid = np.any(np.abs(x) > eps, axis=1)
    if not row_valid.any():
        raise ValueError("all_zero_signal")

    idx = np.where(row_valid)[0]
    return x[idx[0]:idx[-1] + 1]


def normalize_record(x, eps=1e-8):
    return (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + eps)


def segment_record(x):
    n = x.shape[0] // SEG_LEN
    return [x[i * SEG_LEN:(i + 1) * SEG_LEN] for i in range(n)]


def save_meta(out_dir: Path):
    rows = []
    flow = PREPROCESS_FLOW
    lead_order = ",".join(STD_LEADS)
    output_contract = "sub/sub_i.npy;label/label.npy;meta.csv only"

    for key, info in LABEL_MAP.items():
        raw = info.get("raw", [])
        if isinstance(raw, (list, tuple, set)):
            raw_labels = "|".join(map(str, raw))
        else:
            raw_labels = str(raw)

        raw_label_names = ""
        if "code_name" in globals() and callable(code_name) and isinstance(raw, (list, tuple, set)):
            try:
                raw_label_names = "|".join([f"{c}:{code_name(c)}" for c in raw])
            except Exception:
                raw_label_names = ""

        rows.append({
            "label_id": int(info["id"]),
            "label_abbr": str(info.get("abbr", key)),
            "label_name": str(info["name"]),
            "raw_labels": raw_labels,
            "raw_label_names": raw_label_names,
            "fs_hz": FS,
            "segment_sec": 3,
            "lead_order": lead_order,
            "preprocessing_flow": flow,
            "output_contract": output_contract,
        })

    pd.DataFrame(rows).sort_values("label_id").to_csv(out_dir / "meta.csv", index=False)


def save_one_exam(x, label_id, out_dir, labels):
    x = fix_signal_shape(x)

    if x.shape[1] != 12:
        raise ValueError(f"Expected 12 leads, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("NaN/Inf detected")

    x = remove_zero_padding(x)
    x = normalize_record(x)
    segs = segment_record(x)

    if len(segs) == 0:
        raise ValueError("shorter_than_one_segment_after_padding_removal")

    sub_id = len(labels) + 1
    np.save(out_dir / "sub" / f"sub_{sub_id}.npy", np.stack(segs).astype(np.float32))
    labels.append(int(label_id))


# %% [code cell 8]
def preprocess(h5_files, out_dir: Path):
    if out_dir.exists() and not OVERWRITE:
        raise FileExistsError(f"Output already exists: {out_dir}. Set ECGDUO_OVERWRITE=1 to rebuild it.")
    if OVERWRITE and out_dir.exists():
        shutil.rmtree(out_dir)

    (out_dir / "sub").mkdir(parents=True, exist_ok=True)
    (out_dir / "label").mkdir(parents=True, exist_ok=True)
    save_meta(out_dir)

    labels = []
    skipped = []
    not_selected = 0
    seen_selected = 0
    seen_selected_exam_ids = set()

    for h5_path in h5_files:
        trace_key, id_key = get_h5_keys(h5_path)

        with h5py.File(h5_path, "r") as f:
            traces = f[trace_key]
            ids = f[id_key]

            if traces.ndim != 3 or tuple(traces.shape[1:]) != EXPECTED_CODE15_SHAPE:
                raise ValueError(f"Bad tracing dataset shape in {h5_path}: {traces.shape}; expected [N, 4096, 12]")
            if ids.ndim != 1:
                raise ValueError(f"Bad exam_id dataset shape in {h5_path}: {ids.shape}; expected [N]")
            if len(ids) != traces.shape[0]:
                raise ValueError(f"ID/tracing length mismatch in {h5_path}: {len(ids)} vs {traces.shape[0]}")

            n = len(ids)
            for start in range(0, n, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, n)
                batch_ids = np.asarray(ids[start:end]).astype(int)
                batch_x = traces[start:end]

                for j, exam_id in enumerate(batch_ids):
                    if exam_id not in exam_to_label:
                        not_selected += 1
                        continue

                    if int(exam_id) in seen_selected_exam_ids:
                        raise ValueError(f"Duplicate selected exam_id in HDF5 parts: {exam_id}")
                    seen_selected_exam_ids.add(int(exam_id))
                    seen_selected += 1
                    try:
                        save_one_exam(batch_x[j], exam_to_label[exam_id], out_dir, labels)
                    except Exception as e:
                        if SKIP_INVALID_RECORDS:
                            skipped.append((str(h5_path), int(exam_id), str(e)))
                            continue
                        raise

        print("processed", h5_path.name, "saved so far:", len(labels))

    labels = np.asarray(labels, dtype=np.int64)
    np.save(out_dir / "label" / "label.npy", labels)

    missing_selected_exam_ids = sorted(set(exam_to_label) - seen_selected_exam_ids)
    if missing_selected_exam_ids:
        raise RuntimeError(f"Selected exams absent from HDF5 parts: {missing_selected_exam_ids[:20]}")

    print("seen selected exams in hdf5:", seen_selected)
    print("not selected exams in hdf5:", not_selected)
    print("saved samples:", len(labels))
    print("skipped invalid records:", len(skipped))
    print("label counts:", pd.Series(labels).value_counts().sort_index().to_dict())

    if len(skipped) > 0:
        print("first skipped records:", skipped[:20])

    existing = set(labels.tolist())
    expected = set(info["id"] for info in LABEL_MAP.values())
    missing = sorted(expected - existing)
    if missing:
        raise RuntimeError(f"These selected label_ids have no saved samples after invalid-record skipping: {missing}")


preprocess(H5_FILES, OUT_DIR)


# %% [code cell 9]
# Visualization: label distribution + one representative waveform per class
# This cell only displays figures/tables; it does not write any files.

sub_dir = OUT_DIR / "sub"
label_path = OUT_DIR / "label" / "label.npy"
meta_path = OUT_DIR / "meta.csv"

labels = np.load(label_path)
meta = pd.read_csv(meta_path).sort_values("label_id").reset_index(drop=True)
label_to_name = {
    int(row["label_id"]): f'{row["label_name"]} ({row["label_abbr"]})'
    for _, row in meta.iterrows()
}

# Include every class defined in meta.csv, even if its saved count is 0.
raw_counts = pd.Series(labels, name="label_id").value_counts().sort_index()
count_df = meta[["label_id", "label_name", "label_abbr"]].copy()
count_df["count"] = count_df["label_id"].map(raw_counts).fillna(0).astype(int)
total_count = int(count_df["count"].sum())
if total_count == 0:
    raise ValueError("No saved samples/subjects are available for visualization.")
count_df["ratio_%"] = (100.0 * count_df["count"] / total_count).round(2)
count_df["class"] = count_df.apply(lambda r: f'{r["label_name"]} ({r["label_abbr"]})', axis=1)
count_df = count_df[["label_id", "class", "count", "ratio_%"]]

display(count_df)

# Distribution overview before per-class waveform visualization.
x_pos = np.arange(len(count_df))
counts = count_df["count"].to_numpy(dtype=np.int64)
ratios = count_df["ratio_%"].to_numpy(dtype=np.float64)
class_names = count_df["class"].astype(str).tolist()
max_count = max(int(counts.max()) if len(counts) else 0, 1)

fig, ax = plt.subplots(figsize=(max(8.0, 2.0 * len(count_df)), 5.6))
bars = ax.bar(x_pos, counts)
ax.set_title("Class Distribution", pad=56)
ax.set_xlabel("Class")
ax.set_ylabel("Number of saved sub_i.npy files")
ax.set_xticks(x_pos)
ax.set_xticklabels(class_names, rotation=25, ha="right")
ax.set_ylim(0, max_count * 1.22)
for bar, count, ratio in zip(bars, counts, ratios):
    text_y = max(float(count), max_count * 0.025)
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        text_y,
        f"{int(count)}\n{ratio:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9,
    )
fig.tight_layout(rect=[0, 0.04, 1, 0.78])
plt.show()

# Representative visualization for each non-empty class: first segment of the first saved subject/sample in that class.
lead_offsets = np.arange(len(STD_LEADS), dtype=np.float32) * 6.0
time_axis = np.arange(SEG_LEN) / FS

for _, row in count_df.iterrows():
    label_id = int(row["label_id"])
    if int(row["count"]) == 0:
        print(f"Skip representative ECG for empty class: {label_to_name[label_id]}")
        continue

    match = np.where(labels == label_id)[0]
    if len(match) == 0:
        raise ValueError(f"No saved sub_i.npy found for non-empty label_id={label_id}")
    idx = int(match[0]) + 1
    x = np.load(sub_dir / f"sub_{idx}.npy", mmap_mode="r")
    seg = np.asarray(x[0], dtype=np.float32)

    if seg.shape != (SEG_LEN, 12):
        raise ValueError(f"Bad representative shape for sub_{idx}.npy: {seg.shape}")

    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    for lead_i, lead in enumerate(STD_LEADS):
        y = seg[:, lead_i] + lead_offsets[lead_i]
        ax.plot(time_axis, y, linewidth=0.8)

    ax.set_title(f"Representative ECG: {label_to_name[label_id]} | sub_{idx}.npy", pad=68)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Lead")
    ax.set_yticks(lead_offsets)
    ax.set_yticklabels(STD_LEADS)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout(rect=[0, 0.03, 1, 0.76])
    plt.show()


# %% [code cell 10]
# Final strict saved-data and output-contract check
# This cell intentionally uses explicit exceptions rather than bare assert,
# so checks cannot be disabled by Python optimization flags.

def strict(condition, message):
    if not bool(condition):
        raise AssertionError(message)


sub_dir = OUT_DIR / "sub"
label_dir = OUT_DIR / "label"
meta_path = OUT_DIR / "meta.csv"
label_path = label_dir / "label.npy"

expected_out_dir_name = globals().get("DATASET_ID", OUT_DIR.name)
strict(OUT_DIR.name == expected_out_dir_name, f"OUT_DIR name mismatch: got {OUT_DIR.name}, expected {expected_out_dir_name}")
strict(OUT_DIR.is_dir(), f"Missing output directory: {OUT_DIR}")
strict(sub_dir.is_dir(), "Missing output directory: sub/")
strict(label_dir.is_dir(), "Missing output directory: label/")
strict(meta_path.is_file(), "Missing meta.csv")
strict(label_path.is_file(), "Missing label/label.npy")

# Hard output contract: only sub/, label/, and meta.csv may exist at OUT_DIR root.
allowed_root = {"sub", "label", "meta.csv"}
actual_root = {p.name for p in OUT_DIR.iterdir()}
strict(actual_root == allowed_root, f"OUT_DIR must contain exactly {sorted(allowed_root)}, got {sorted(actual_root)}")

# Hard output contract inside label/: only label.npy.
label_items = sorted(p.name for p in label_dir.iterdir())
strict(label_items == ["label.npy"], f"Redundant or missing label outputs detected: {label_items}")

# Hard output contract inside sub/: only contiguous 1-based sub_i.npy files.
all_sub_items = sorted(p.name for p in sub_dir.iterdir())
malformed_sub_items = [name for name in all_sub_items if re.fullmatch(r"sub_\d+\.npy", name) is None]
strict(not malformed_sub_items, f"Redundant or malformed sub outputs detected: {malformed_sub_items[:20]}")
sub_files = sorted((sub_dir / name for name in all_sub_items), key=lambda p: int(p.stem.split("_")[1]))

labels = np.load(label_path)
strict(labels.ndim == 1, f"label.npy must be shape [M], got {labels.shape}")
strict(np.issubdtype(labels.dtype, np.integer), f"label.npy must contain integer class ids, got {labels.dtype}")
strict(len(labels) > 0, "No saved subjects/samples; preprocessing produced an empty dataset")
strict(len(sub_files) == len(labels), f"Mismatched sub files and labels: {len(sub_files)} vs {len(labels)}")
strict(
    [p.name for p in sub_files] == [f"sub_{i}.npy" for i in range(1, len(sub_files) + 1)],
    "sub_i.npy files must be contiguous and 1-based",
)

bad = []
for p in sub_files:
    x = np.load(p, mmap_mode="r")
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1:] != (SEG_LEN, 12):
        bad.append((p.name, x.shape))
    if x.dtype != np.float32:
        bad.append((p.name, f"dtype={x.dtype}"))
if bad:
    raise ValueError(f"Bad saved arrays: {bad[:10]}")

meta = pd.read_csv(meta_path)
required_meta_cols = [
    "label_id", "label_abbr", "label_name", "raw_labels", "fs_hz", "segment_sec",
    "lead_order", "preprocessing_flow", "output_contract"
]
missing_meta_cols = sorted(set(required_meta_cols) - set(meta.columns))
strict(not missing_meta_cols, f"Missing meta columns: {missing_meta_cols}")
strict(not meta[required_meta_cols].isna().any().any(), "meta.csv contains NA in required columns")
strict(meta["label_id"].is_unique, "meta.csv label_id must be unique")
strict(meta["label_id"].astype(int).tolist() == list(range(len(meta))), "meta label_id must be contiguous from 0")
strict(meta["label_abbr"].is_unique, "meta label_abbr must be unique")
strict(meta["label_name"].is_unique, "meta label_name must be unique")

# Meta must match the in-notebook LABEL_MAP exactly.
expected_meta = {}
for key, info in LABEL_MAP.items():
    label_id = int(info["id"])
    expected_meta[label_id] = {
        "abbr": str(info.get("abbr", key)),
        "name": str(info["name"]),
    }

strict(set(meta["label_id"].astype(int)) == set(expected_meta), "meta label_id set differs from LABEL_MAP")
for _, row in meta.iterrows():
    label_id = int(row["label_id"])
    strict(str(row["label_abbr"]) == expected_meta[label_id]["abbr"],
           f"meta label_abbr mismatch for label_id={label_id}")
    strict(str(row["label_name"]) == expected_meta[label_id]["name"],
           f"meta label_name mismatch for label_id={label_id}")

string_meta_cols = ["label_abbr", "label_name", "raw_labels", "lead_order", "preprocessing_flow", "output_contract"]
for col in string_meta_cols:
    strict(meta[col].astype(str).str.strip().ne("").all(), f"meta.csv contains empty values in {col}")

expected_label_ids = set(meta["label_id"].astype(int).tolist())
observed_label_ids = set(int(x) for x in labels.tolist())
strict(observed_label_ids.issubset(expected_label_ids), "label.npy contains label_id absent from meta.csv")
missing_output_label_ids = sorted(expected_label_ids - observed_label_ids)
strict(not missing_output_label_ids, f"These meta label_ids have no saved sub_i.npy: {missing_output_label_ids}")

strict(set(meta["fs_hz"].astype(int).tolist()) == {FS}, "meta fs_hz inconsistent with notebook FS")
strict(set(meta["segment_sec"].astype(int).tolist()) == {3}, "meta segment_sec must be 3")
strict(set(meta["lead_order"].tolist()) == {",".join(STD_LEADS)}, "meta lead_order inconsistent with STD_LEADS")
strict(set(meta["output_contract"].tolist()) == {"sub/sub_i.npy;label/label.npy;meta.csv only"}, "Wrong output contract in meta.csv")
strict(set(meta["preprocessing_flow"].astype(str).tolist()) == {PREPROCESS_FLOW}, "meta preprocessing_flow must exactly match PREPROCESS_FLOW")
strict(meta["preprocessing_flow"].astype(str).str.contains("->", regex=False).all(), "preprocessing_flow should be arrow-structured")
strict(meta["preprocessing_flow"].astype(str).str.len().min() > 20, "preprocessing_flow is missing or too short")
strict(meta["preprocessing_flow"].astype(str).str.len().max() <= 260, "preprocessing_flow should remain concise")
strict(not any("metadata" in p.name.lower() or "feature" in p.name.lower() or p.name.lower().startswith("skipped") for p in OUT_DIR.iterdir()),
       "Forbidden redundant output detected at root")

_counts_for_ratio = pd.Series(labels).value_counts()
_ratio_sum = round(float((100.0 * _counts_for_ratio / _counts_for_ratio.sum()).sum()), 2)
strict(abs(_ratio_sum - 100.0) <= 0.01, "class ratio percentages look invalid")

print("FINAL ULTRA-STRICT CHECK PASSED")
print("output contract: sub/sub_i.npy + label/label.npy + meta.csv only")
print("output:", OUT_DIR)
print("subjects/samples:", len(labels))
print("label counts:", pd.Series(labels).value_counts().sort_index().to_dict())
