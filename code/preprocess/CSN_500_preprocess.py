# Derived from the corresponding authoritative ECGDuo preprocessing notebook.
# The release wrapper requires explicit raw and output roots to fail safely.

# %% [code cell 1]
from pathlib import Path
import os
from collections import Counter
import shutil
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat

if not os.environ.get("ECGDUO_RAW_ROOT") or not os.environ.get("ECGDUO_OUTPUT_ROOT"):
    raise EnvironmentError("Set ECGDUO_RAW_ROOT and ECGDUO_OUTPUT_ROOT before preprocessing.")
ROOT = Path(os.environ["ECGDUO_RAW_ROOT"]).expanduser().resolve()
PROCESSED_ROOT = Path(os.environ["ECGDUO_OUTPUT_ROOT"]).expanduser().resolve()

OVERWRITE = os.environ.get("ECGDUO_OVERWRITE", "0") == "1"
SKIP_INVALID_RECORDS = True

AUTO_SELECT_LABELS = True
TOP_K = 5
MIN_RECORDS = 500
EXPECTED_MAIN_FS = 500

MANUAL_TARGET_CODES = None
# Example:
# MANUAL_TARGET_CODES = ["426783006", "164889003", "426177001", "427084000"]

STD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STD_KEYS = ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"]


PREPROCESS_FLOW = 'CSN@500Hz -> parse .hea Dx/leads -> strict single-label -> .mat load -> canonical 12-lead reorder -> full-record per-lead z-score -> 3s non-overlap segments -> save sub_i.npy + label.npy'


# %% [code cell 2]
BUILTIN_DX_MAP = {
    "426783006": ("NSR", "Normal sinus rhythm"),
    "426177001": ("SB", "Sinus bradycardia"),
    "427084000": ("STach", "Sinus tachycardia"),
    "164889003": ("AF", "Atrial fibrillation"),
    "164890007": ("AFL", "Atrial flutter"),
    "195080001": ("PAC", "Atrial premature beat"),
    "164884008": ("PVC", "Ventricular premature beat"),
    "270492004": ("IAVB", "First-degree atrioventricular block"),
    "59118001":  ("RBBB", "Right bundle branch block"),
    "164909002": ("LBBB", "Left bundle branch block"),
    "713426002": ("CRBBB", "Complete right bundle branch block"),
    "713427006": ("CLBBB", "Complete left bundle branch block"),
    "164934002": ("TAb", "T wave abnormal"),
    "428750005": ("NSTTA", "Nonspecific ST-T abnormality"),
    "59931005":  ("TInv", "T wave inversion"),
    "164917005": ("QAb", "Q wave abnormal"),
    "111975006": ("LQT", "Prolonged QT interval"),
    "39732003":  ("LAD", "Left axis deviation"),
    "47665007":  ("RAD", "Right axis deviation"),
}


# %% [code cell 3]
def find_records_root(root: Path):
    candidates = [
        root / "WFDBRecords",
        root / "1.0.0" / "WFDBRecords",
    ]
    for c in candidates:
        if c.exists() and len(list(c.rglob("*.hea"))) > 0:
            return c

    if len(list(root.rglob("*.hea"))) > 0:
        return root

    raise FileNotFoundError("Cannot locate WFDBRecords or .hea files.")


RECORDS_ROOT = find_records_root(ROOT)
print("RECORDS_ROOT:", RECORDS_ROOT)


# %% [code cell 4]
def norm_lead_name(s):
    return str(s).lower().replace(" ", "").replace("-", "")


def parse_num_prefix(token):
    m = re.match(r"^[+-]?\d+(\.\d+)?", str(token))
    if m is None:
        return None
    return float(m.group(0))


def parse_dx_line(line):
    x = line.strip()
    if not x.startswith("#"):
        return None
    body = x[1:].strip()
    if not body.lower().startswith("dx"):
        return None
    if ":" not in body:
        return None
    return [c.strip() for c in body.split(":", 1)[1].split(",") if c.strip()]


def read_header_manual(hea_path: Path):
    lines = hea_path.read_text(errors="ignore").splitlines()
    first = lines[0].split()

    if len(first) < 3:
        raise ValueError(f"Bad header first line: {hea_path}")

    n_leads = int(parse_num_prefix(first[1]))
    fs = int(parse_num_prefix(first[2]))

    n_samples = -1
    if len(first) > 3:
        val = parse_num_prefix(first[3])
        if val is not None:
            n_samples = int(val)

    dx = []
    for line in lines:
        parsed = parse_dx_line(line)
        if parsed is not None:
            dx = parsed
            break

    lead_names = []
    for line in lines[1:1 + n_leads]:
        parts = line.split()
        if len(parts) > 0:
            lead_names.append(parts[-1])

    if n_leads != 12:
        raise ValueError(f"Expected 12 leads in header, got {n_leads}: {hea_path}")
    if len(lead_names) != n_leads:
        raise ValueError(f"Header lead-name count mismatch in {hea_path}: {len(lead_names)} vs {n_leads}")
    if n_samples <= 0:
        raise ValueError(f"Header sample count is missing or invalid in {hea_path}: {n_samples}")

    return {
        "record_id": first[0],
        "record_base": hea_path.with_suffix(""),
        "fs": fs,
        "n_leads": n_leads,
        "n_samples": n_samples,
        "dx_codes": dx,
        "lead_names": lead_names,
    }


headers = []
bad_headers = []
for p in sorted(RECORDS_ROOT.rglob("*.hea")):
    try:
        headers.append(read_header_manual(p))
    except Exception as e:
        bad_headers.append((str(p), str(e)))

if len(headers) == 0:
    raise RuntimeError("No valid .hea files found.")

print("headers:", len(headers))
print("bad_headers:", len(bad_headers))
if bad_headers:
    print("first bad headers:", bad_headers[:5])

print("fs counts:", Counter(h["fs"] for h in headers))
print("lead counts:", Counter(h["n_leads"] for h in headers))
print("records with empty Dx:", sum(len(h["dx_codes"]) == 0 for h in headers))
print("first non-empty Dx examples:", [h["dx_codes"] for h in headers if len(h["dx_codes"]) > 0][:5])

MAIN_FS = Counter(h["fs"] for h in headers).most_common(1)[0][0]
if MAIN_FS != EXPECTED_MAIN_FS:
    raise ValueError(f"Expected dominant sampling rate {EXPECTED_MAIN_FS} Hz, got {MAIN_FS} Hz. Do not silently change the output contract.")
FS = EXPECTED_MAIN_FS
SEG_LEN = 3 * FS
OUT_DIR = PROCESSED_ROOT / "CSN_500"
DATASET_ID = "CSN_500"

print("MAIN_FS:", MAIN_FS)
print("FS:", FS)
print("OUT_DIR:", OUT_DIR)


# %% [code cell 5]
def load_condition_mapping(root: Path):
    files = sorted(root.rglob("ConditionNames_SNOMED-CT.csv"))

    if len(files) == 0:
        print("Warning: ConditionNames_SNOMED-CT.csv not found. Built-in map is used for display only.")
        rows = [
            {"code": code, "abbr": abbr, "name": name, "mapping_file": "builtin_display_only"}
            for code, (abbr, name) in BUILTIN_DX_MAP.items()
        ]
        return pd.DataFrame(rows).set_index("code")

    f = files[0]
    df = pd.read_csv(f)
    low = {c.lower().replace(" ", "").replace("_", "").replace("-", ""): c for c in df.columns}

    code_col = next((v for k, v in low.items() if "snomed" in k or k in ["code", "snomedctcode"]), None)
    abbr_col = next((v for k, v in low.items() if "acronym" in k or "abbr" in k), None)
    name_col = next((v for k, v in low.items() if "full" in k or "diagnosis" in k or "description" in k or "condition" in k), None)

    if code_col is None:
        raise RuntimeError(f"Cannot parse SNOMED code column from {f}. Columns: {list(df.columns)}")

    out = pd.DataFrame()
    out["code"] = df[code_col].astype(str)
    out["abbr"] = df[abbr_col].astype(str) if abbr_col else out["code"]
    out["name"] = df[name_col].astype(str) if name_col else out["abbr"]
    out["mapping_file"] = f.name

    return out.drop_duplicates("code", keep="first").set_index("code")


dx_map = load_condition_mapping(ROOT)
print("mapping entries:", len(dx_map))
display(dx_map.head(30))


# %% [code cell 6]
def code_abbr(code):
    code = str(code)
    return dx_map.loc[code, "abbr"] if code in dx_map.index else code


def code_name(code):
    code = str(code)
    return dx_map.loc[code, "name"] if code in dx_map.index else code


records_single = []
drop_not_main_fs_or_not_12lead = 0
drop_empty_dx = 0
drop_multi_dx = 0

for h in headers:
    if h["fs"] != FS or h["n_leads"] != 12:
        drop_not_main_fs_or_not_12lead += 1
        continue

    codes = sorted(set(str(c) for c in h["dx_codes"] if str(c).strip()))
    if len(codes) == 0:
        drop_empty_dx += 1
        continue
    if len(codes) != 1:
        drop_multi_dx += 1
        continue

    records_single.append({**h, "label_code": codes[0]})

print("records after fs/lead check:", len(headers) - drop_not_main_fs_or_not_12lead)
print("drop_empty_dx:", drop_empty_dx)
print("drop_multi_dx:", drop_multi_dx)
print("single-label records:", len(records_single))

if len(records_single) == 0:
    raise RuntimeError("No single-label records found. Inspect Dx examples above.")

count_df = pd.DataFrame([
    {
        "code": code,
        "abbr": code_abbr(code),
        "name": code_name(code),
        "count": cnt,
    }
    for code, cnt in Counter(r["label_code"] for r in records_single).most_common()
])

display(count_df.head(50))


# %% [code cell 7]
if AUTO_SELECT_LABELS:
    selected_codes = [
        row["code"] for _, row in count_df.iterrows()
        if row["count"] >= MIN_RECORDS
    ][:TOP_K]
else:
    if MANUAL_TARGET_CODES is None:
        raise RuntimeError("Set MANUAL_TARGET_CODES or use AUTO_SELECT_LABELS=True.")
    selected_codes = [str(x) for x in MANUAL_TARGET_CODES]

if len(selected_codes) == 0:
    raise RuntimeError("No selected labels. Lower MIN_RECORDS or set MANUAL_TARGET_CODES.")

LABEL_MAP = {}
for label_id, code in enumerate(selected_codes):
    LABEL_MAP[code] = {
        "id": label_id,
        "abbr": code_abbr(code),
        "name": code_name(code),
        "raw": [code],
    }

records = [r for r in records_single if r["label_code"] in LABEL_MAP]

print("selected labels:")
for code, info in LABEL_MAP.items():
    print(info["id"], info["name"], f'({info["abbr"]})', code)

print("kept records:", len(records))
print("kept label counts:", Counter(r["label_code"] for r in records))

if len(records) == 0:
    raise RuntimeError("No records kept after label selection.")


# %% [code cell 8]
def load_mat_signal(record):
    record_base = record["record_base"]
    mat_path = record_base.with_suffix(".mat")
    if not mat_path.exists():
        raise FileNotFoundError(f"Missing .mat file: {mat_path}")

    m = loadmat(mat_path)

    if "val" in m:
        x = m["val"]
    else:
        candidates = [
            v for k, v in m.items()
            if not k.startswith("__") and isinstance(v, np.ndarray)
            and v.ndim == 2 and np.issubdtype(v.dtype, np.number)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one 2D numeric array in {mat_path}, got {len(candidates)}")
        x = candidates[0]

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D signal array in {mat_path}, got {x.shape}")

    expected_leads = int(record["n_leads"])
    expected_samples = int(record["n_samples"])

    if x.shape == (expected_leads, expected_samples):
        x = x.T
    elif x.shape == (expected_samples, expected_leads):
        pass
    else:
        raise ValueError(
            f"MAT/header shape mismatch in {mat_path}: mat={x.shape}, "
            f"header expects leads={expected_leads}, samples={expected_samples}"
        )

    if x.shape != (expected_samples, expected_leads):
        raise ValueError(f"Unexpected oriented signal shape in {mat_path}: {x.shape}")

    return x


def load_12lead(record):
    x_raw = load_mat_signal(record)
    keys = [norm_lead_name(x) for x in record["lead_names"]]

    if len(keys) != int(record["n_leads"]):
        raise ValueError(f"Header lead-name count mismatch: {len(keys)} vs {record['n_leads']}")
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"Duplicate header lead names after normalization: {duplicates}")

    missing = [lead for lead in STD_KEYS if lead not in keys]
    if missing:
        raise ValueError(f"Missing leads {missing}")

    idx = [keys.index(lead) for lead in STD_KEYS]
    x = x_raw[:, idx].astype(np.float32)

    if x.ndim != 2 or x.shape != (int(record["n_samples"]), 12):
        raise ValueError(f"Expected [{record['n_samples']}, 12], got {x.shape}")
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


def preprocess(records, out_dir: Path):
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
    skipped = []

    for r in records:
        try:
            x = load_12lead(r)
            x = normalize_record(x)
            segs = segment_record(x)

            if len(segs) == 0:
                skipped.append((str(r["record_base"]), "shorter_than_one_segment"))
                continue

        except Exception as e:
            if SKIP_INVALID_RECORDS:
                skipped.append((str(r["record_base"]), str(e)))
                continue
            raise

        sub_id = len(labels) + 1
        np.save(sub_dir / f"sub_{sub_id}.npy", np.stack(segs).astype(np.float32))
        labels.append(LABEL_MAP[r["label_code"]]["id"])

    labels = np.asarray(labels, dtype=np.int64)
    np.save(label_dir / "label.npy", labels)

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


preprocess(records, OUT_DIR)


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
