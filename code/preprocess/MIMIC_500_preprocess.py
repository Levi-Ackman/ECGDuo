# Derived from the corresponding authoritative ECGDuo preprocessing notebook.
# The release wrapper requires explicit raw and output roots to fail safely.

# %% [code cell 1]
from pathlib import Path
import os
from collections import Counter
import re
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb

if not os.environ.get("ECGDUO_RAW_ROOT") or not os.environ.get("ECGDUO_OUTPUT_ROOT"):
    raise EnvironmentError("Set ECGDUO_RAW_ROOT and ECGDUO_OUTPUT_ROOT before preprocessing.")
ROOT = Path(os.environ["ECGDUO_RAW_ROOT"]).expanduser().resolve()
PROCESSED_ROOT = Path(os.environ["ECGDUO_OUTPUT_ROOT"]).expanduser().resolve()
OUT_DIR = PROCESSED_ROOT / "MIMIC_500"
DATASET_ID = "MIMIC_500"

FS = 500
SEG_LEN = 3 * FS

OVERWRITE = os.environ.get("ECGDUO_OVERWRITE", "0") == "1"
SKIP_INVALID_RECORDS = True
STRICT_SUBJECT_ALL_RECORDS_VALID = True

# Strict mode:
# retain a subject only when all its machine-reported studies map to the same clean target label.
STRICT_SUBJECT_ALL_REPORTED_STUDIES_CLEAN = True

STD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STD_KEYS = ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"]

LABEL_MAP = {
    "NORM": {"id": 0, "name": "Normal ECG", "raw": ["normal", "normal sinus rhythm"]},
    "AF":   {"id": 1, "name": "Atrial fibrillation", "raw": ["atrial fibrillation"]},
    "SB":   {"id": 2, "name": "Sinus bradycardia", "raw": ["sinus bradycardia", "bradycardia"]},
    "ST":   {"id": 3, "name": "Sinus tachycardia", "raw": ["sinus tachycardia", "tachycardia"]},
}


PREPROCESS_FLOW = 'MIMIC-IV-ECG@500Hz -> merge record_list + machine_measurements -> clean report-derived subject label -> drop invalid/inconsistent subjects -> WFDB canonical 12-lead reorder -> full-record per-lead z-score -> 3s segments -> save sub_i.npy + label.npy'


# %% [code cell 2]
def find_required_csv(root: Path, name: str):
    p = root / name
    if p.exists():
        return p
    files = sorted(root.rglob(name))
    if len(files) == 0:
        raise FileNotFoundError(f"Cannot find {name} under {root}")
    return files[0]


RECORD_LIST_CSV = find_required_csv(ROOT, "record_list.csv")
MEASUREMENTS_CSV = find_required_csv(ROOT, "machine_measurements.csv")

print("RECORD_LIST_CSV:", RECORD_LIST_CSV)
print("MEASUREMENTS_CSV:", MEASUREMENTS_CSV)
print("OUT_DIR:", OUT_DIR)


# %% [code cell 3]
def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def get_col(df, candidates):
    lookup = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lookup:
            return lookup[c.lower()]
    raise KeyError(f"Cannot find any of {candidates}. Existing columns={list(df.columns)}")


records_df = normalize_columns(pd.read_csv(RECORD_LIST_CSV))
meas_df = normalize_columns(pd.read_csv(MEASUREMENTS_CSV, low_memory=False))

print("record_list shape:", records_df.shape)
print("machine_measurements shape:", meas_df.shape)

rec_subject_col = get_col(records_df, ["subject_id"])
rec_study_col = get_col(records_df, ["study_id"])
path_col = get_col(records_df, ["path", "file_name", "filename", "record_path"])

meas_subject_col = get_col(meas_df, ["subject_id"])
meas_study_col = get_col(meas_df, ["study_id"])

report_cols = [c for c in meas_df.columns if re.match(r"^report_\d+$", str(c).lower())]
if len(report_cols) == 0:
    report_cols = [c for c in meas_df.columns if "report" in str(c).lower()]
if len(report_cols) == 0:
    raise KeyError("Cannot find report columns in machine_measurements.csv.")

print("path_col:", path_col)
print("report_cols:", report_cols[:20], "n=", len(report_cols))


# %% [code cell 4]
def clean_report_text(row):
    parts = []
    for c in report_cols:
        v = row.get(c)
        if pd.isna(v):
            continue
        s = str(v).strip()
        if len(s) > 0 and s.lower() != "nan":
            parts.append(s)

    text = " ".join(parts).lower()
    text = re.sub(r"\s+", " ", text)
    return text


def has_any(text, patterns):
    return any(re.search(p, text) for p in patterns)


AF_PATTERNS = [r"\batrial fibrillation\b", r"\ba[- ]?fib\b", r"\bafib\b"]
SB_PATTERNS = [r"\bsinus bradycardia\b", r"\bbradycardia\b"]
ST_PATTERNS = [r"\bsinus tachycardia\b", r"\btachycardia\b"]

# Used only to keep NORM clean.
NON_TARGET_ABNORMAL_PATTERNS = [
    r"\babnormal\b", r"\batrial flutter\b", r"\bflutter\b", r"\bblock\b",
    r"\bbranch block\b", r"\bav block\b", r"\binfarct\b", r"\binfarction\b",
    r"\bischemi", r"\bst[- ]?t\b", r"\bst depression\b", r"\bst elevation\b",
    r"\bt wave\b", r"\bq wave\b", r"\bpvc\b", r"\bpremature ventricular\b",
    r"\bpac\b", r"\bpremature atrial\b", r"\bectop", r"\bhypertroph",
    r"\blvh\b", r"\brvh\b", r"\bprolonged qt\b", r"\bqt prolong",
    r"\bpaced\b", r"\bpacemaker\b"
]
NORMAL_PATTERNS = [r"\bnormal ecg\b", r"\bnormal sinus rhythm\b", r"\bnormal\b", r"\bsinus rhythm\b"]


def map_report_to_label(text):
    if len(text) == 0:
        return None

    hits = []
    if has_any(text, AF_PATTERNS):
        hits.append("AF")
    if has_any(text, SB_PATTERNS):
        hits.append("SB")
    if has_any(text, ST_PATTERNS):
        hits.append("ST")

    hits = sorted(set(hits))
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return None

    if has_any(text, NORMAL_PATTERNS) and not has_any(text, NON_TARGET_ABNORMAL_PATTERNS):
        return "NORM"

    # Cardioformer-style fallback: no target hit and no explicit abnormal keyword -> NORM.
    if not has_any(text, NON_TARGET_ABNORMAL_PATTERNS):
        return "NORM"

    return None


meas_df["report_text_clean"] = meas_df.apply(clean_report_text, axis=1)
meas_df["label_abbr"] = meas_df["report_text_clean"].apply(map_report_to_label)

print("study-level label counts including None:")
print(meas_df["label_abbr"].fillna("None").value_counts())
display(meas_df[[meas_subject_col, meas_study_col, "label_abbr", "report_text_clean"]].head(10))


# %% [code cell 5]
def normalize_rel_path(x):
    s = str(x).strip().replace("\\", "/")
    if s.endswith(".hea") or s.endswith(".dat"):
        s = s.rsplit(".", 1)[0]
    return s


def resolve_record_base(root: Path, rel_path: str):
    rel = normalize_rel_path(rel_path)

    candidates = [root / rel]
    if not rel.startswith("files/"):
        candidates.append(root / "files" / rel)
    else:
        candidates.append(root / rel[len("files/"):])

    for c in candidates:
        if c.with_suffix(".hea").exists() and c.with_suffix(".dat").exists():
            return c

    raise FileNotFoundError(f"Cannot resolve WFDB record path: {rel_path}")


records_df["_record_base"] = records_df[path_col].apply(lambda x: resolve_record_base(ROOT, x))
records_df["_subject_id"] = records_df[rec_subject_col].astype(int)
records_df["_study_id"] = records_df[rec_study_col].astype(int)

meas_df["_subject_id"] = meas_df[meas_subject_col].astype(int)
meas_df["_study_id"] = meas_df[meas_study_col].astype(int)

merged = records_df.merge(
    meas_df[["_subject_id", "_study_id", "label_abbr", "report_text_clean"]],
    on=["_subject_id", "_study_id"],
    how="left",
    indicator=True,
)

missing_measurement = int((merged["_merge"] != "both").sum())
if missing_measurement > 0:
    print("records without machine_measurements entry:", missing_measurement)

print("records after left merge:", len(merged))
print("merged label counts:")
print(merged["label_abbr"].fillna("None").value_counts())
display(merged[["_subject_id", "_study_id", "_record_base", "label_abbr", "_merge"]].head())


# %% [code cell 6]
def build_subjects(merged_df):
    subjects = {}
    dropped_no_clean = 0
    dropped_with_unclean_report = 0
    dropped_inconsistent = 0

    for sid, g in merged_df.groupby("_subject_id"):
        all_labels = g["label_abbr"].tolist()
        clean_labels = [x for x in all_labels if isinstance(x, str) and x in LABEL_MAP]

        if len(clean_labels) == 0:
            dropped_no_clean += 1
            continue

        if STRICT_SUBJECT_ALL_REPORTED_STUDIES_CLEAN and len(clean_labels) != len(all_labels):
            dropped_with_unclean_report += 1
            continue

        if len(set(clean_labels)) != 1:
            dropped_inconsistent += 1
            continue

        label_abbr = clean_labels[0]
        kept_rows = g[g["label_abbr"] == label_abbr]

        subjects[int(sid)] = {
            "label_abbr": label_abbr,
            "record_bases": kept_rows["_record_base"].tolist(),
            "study_ids": kept_rows["_study_id"].astype(int).tolist(),
        }

    print("subjects kept:", len(subjects))
    print("dropped_no_clean:", dropped_no_clean)
    print("dropped_with_unclean_report:", dropped_with_unclean_report)
    print("dropped_inconsistent:", dropped_inconsistent)
    print("subject label counts:", Counter(v["label_abbr"] for v in subjects.values()))

    return subjects


subjects = build_subjects(merged)


# %% [code cell 7]
def norm_lead_name(s):
    return str(s).lower().replace(" ", "").replace("-", "")


def load_12lead(record_base: Path):
    rec = wfdb.rdrecord(str(record_base))

    fs = int(float(rec.fs))
    if fs != FS:
        raise ValueError(f"Unexpected sampling frequency {fs}, expected {FS}")
    if rec.p_signal is None:
        raise ValueError(f"WFDB record has no physical signal: {record_base}")

    keys = [norm_lead_name(x) for x in rec.sig_name]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"Duplicate lead names after normalization in {record_base}: {duplicates}")

    missing = [lead for lead in STD_KEYS if lead not in keys]
    if missing:
        raise ValueError(f"Missing leads {missing}")

    idx = [keys.index(lead) for lead in STD_KEYS]
    x = rec.p_signal[:, idx].astype(np.float32)

    if x.ndim != 2 or x.shape[1] != 12 or x.shape[0] != int(rec.sig_len):
        raise ValueError(f"Expected [sig_len, 12], got {x.shape}, sig_len={rec.sig_len}")
    if not np.isfinite(x).all():
        raise ValueError("NaN/Inf detected")

    return x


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


# %% [code cell 8]
def preprocess(subjects, out_dir: Path):
    if out_dir.exists() and not OVERWRITE:
        raise FileExistsError(f"Output already exists: {out_dir}. Set ECGDUO_OVERWRITE=1 to rebuild it.")
    if OVERWRITE and out_dir.exists():
        shutil.rmtree(out_dir)

    sub_dir = out_dir / "sub"
    label_dir = out_dir / "label"
    sub_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    save_meta(out_dir)

    labels = []
    skipped_subjects = []

    for sid in sorted(subjects.keys()):
        label_abbr = subjects[sid]["label_abbr"]
        segs = []
        errors = []

        for rb in subjects[sid]["record_bases"]:
            try:
                x = load_12lead(rb)
                x = normalize_record(x)
                segs.extend(segment_record(x))
            except Exception as e:
                errors.append((str(rb), str(e)))

        if len(segs) == 0:
            skipped_subjects.append((sid, "no_valid_segments", errors[:5]))
            continue

        if len(errors) > 0:
            if STRICT_SUBJECT_ALL_RECORDS_VALID:
                skipped_subjects.append((sid, "discard_subject_due_to_invalid_record", errors[:5]))
                continue
            if not SKIP_INVALID_RECORDS:
                raise RuntimeError((sid, errors))

        sub_id = len(labels) + 1
        np.save(sub_dir / f"sub_{sub_id}.npy", np.stack(segs).astype(np.float32))
        labels.append(LABEL_MAP[label_abbr]["id"])

        if len(errors) > 0:
            skipped_subjects.append((sid, "partial_invalid_records_skipped", errors[:5]))

    labels = np.asarray(labels, dtype=np.int64)
    np.save(label_dir / "label.npy", labels)

    if len(skipped_subjects) > 0:
        print("first skipped/discarded subjects:", skipped_subjects[:10])

    print("saved subjects:", len(labels))
    print("skipped/discarded subjects:", len(skipped_subjects))
    print("label counts:", pd.Series(labels).value_counts().sort_index().to_dict())

    existing = set(labels.tolist())
    expected = set(info["id"] for info in LABEL_MAP.values())
    missing = sorted(expected - existing)
    if missing:
        raise RuntimeError(f"These selected label_ids have no saved subjects after invalid-record skipping: {missing}")


preprocess(subjects, OUT_DIR)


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
