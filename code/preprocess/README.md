# Dataset preprocessing

These scripts convert locally downloaded source records into the subject-level ECGDuo data contract. They do not download or redistribute clinical data.

## Setup

From the repository root:

```bash
python -m pip install -r requirements.txt
```

Each script reads two environment variables:

- `ECGDUO_RAW_ROOT`: the downloaded corpus, or a parent directory containing it.
- `ECGDUO_OUTPUT_ROOT`: the common processed-data directory. The script creates the dataset-named child directory itself.
- `ECGDUO_OVERWRITE=1`: optional explicit permission to remove and rebuild an existing dataset-named output directory. Without it, preprocessing fails if that output already exists.

Linux/macOS example:

```bash
ECGDUO_RAW_ROOT=/data/raw/mimic-iv-ecg \
ECGDUO_OUTPUT_ROOT=/data/ecgduo \
python code/preprocess/MIMIC_500_preprocess.py
```

Windows PowerShell example:

```powershell
$env:ECGDUO_RAW_ROOT = 'D:\data\raw\mimic-iv-ecg'
$env:ECGDUO_OUTPUT_ROOT = 'D:\data\ecgduo'
python code/preprocess/MIMIC_500_preprocess.py
```

## Dataset commands

| Output directory | Script | Raw input expected under `ECGDUO_RAW_ROOT` |
|---|---|---|
| `MIMIC_500` | `MIMIC_500_preprocess.py` | MIMIC-IV-ECG WFDB records, `record_list.csv`, and `machine_measurements.csv` |
| `CODE15_400` | `CODE15_400_preprocess.py` | `exams.csv` and `exams_part*.hdf5` |
| `CPSC2018_500` | `CPSC2018_500_preprocess.py` | PhysioNet/CinC Challenge 2020 training records containing the CPSC source files |
| `CSN_500` | `CSN_500_preprocess.py` | Chapman-Shaoxing-Ningbo `.hea` and `.mat` records |
| `G12EC_500` | `G12EC_500_preprocess.py` | Georgia 12-lead `.hea` and `.mat` records |
| `PTBXL_500` | `PTBXL_500_preprocess.py` | PTB-XL records, `ptbxl_database.csv`, and `scp_statements.csv` |
| `PTB_1000` | `PTB_1000_preprocess.py` | PTB Diagnostic ECG Database WFDB records |

Replace the script name in either example with the appropriate row above. The output is always `<ECGDUO_OUTPUT_ROOT>/<dataset>/`.

## Validate the conversion

Run the repository validator immediately after each conversion:

```bash
python ecgduo.py validate --data-dir /data/ecgduo --dry-run
python code/tools/validate_dataset.py --data_root /data/ecgduo/MIMIC_500
```

The first command prints all seven validation commands; the second example performs a full validation of one prepared dataset. Repeat it for every dataset used in the experiment.
