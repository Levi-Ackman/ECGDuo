# ECGDuo

ECGDuo compresses complementary knowledge from an ECG foundation model and a general time-series foundation model into one compact raw-ECG encoder. The teachers supervise the student offline and are removed before downstream use; evaluation freezes the encoder and trains only a linear head.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Python 3.10 or newer is required. The retained paper-run environment used Python 3.12.7, PyTorch 2.4.1 with CUDA 12.1, NumPy 2.1.2, scikit-learn 1.5.2, and Transformers 4.40.1; `requirements.txt` pins the four recorded Python-package versions. Install the official CUDA 12.1 PyTorch wheel before the remaining requirements when reproducing on GPU.

```bash
python ecgduo.py plan
python ecgduo.py doctor
python ecgduo.py all
```

The defaults are `data/`, `weights/`, `runs/`, `cuda:0`, and 32 workers. Override them with `--data-dir`, `--weights-dir`, `--work-dir`, `--device`, and `--workers`. Every execution stage accepts `--dry-run`.

## One-command reproduction

With the seven datasets prepared under one folder, a single command reproduces the ECGDuo row of the paper's main table from zero:

```bash
python ecgduo.py all --data-dir /path/to/prepared_datasets --weights-dir /path/to/weights --work-dir /path/to/run --device cuda:0
```

It downloads the pinned Sundial and ECGFounder checkpoints and verifies their SHA-256 values, validates the datasets, caches both teachers' targets, distils the student, fits the five-fold linear probes, and compares the result with the paper. Nothing is reused from an earlier run when `--weights-dir` and `--work-dir` are new folders. A successful run ends with:

```text
CPSC2018_500   Avg=80.40+1.43
CSN_500        Avg=91.30+0.47
G12EC_500      Avg=81.57+1.09
PTBXL_500      Avg=82.94+0.65
PTB_1000       Avg=91.60+4.06
Five-dataset mean: 85.56
Paper-result comparison: PASS
```

The final stage exits with an error when any of the 70 reported values (30 metric means, 30 fold standard deviations, and the five Avg means and spreads) or the five-dataset mean differs from the paper by more than 0.05 percentage points. `python ecgduo.py plan` prints the same commands without running them; the four teacher-extraction commands and the five probe commands are independent of one another and may run on separate GPUs.

## Reproduction stages

1. Download the release-pinned Sundial and ECGFounder checkpoints and verify their SHA-256 values.
2. Validate seven locally prepared ECG datasets against the paper's exact subject, window, class, sampling, shape, metadata, and finite-value contract.
3. Cache and fully validate aligned teacher targets for unlabeled MIMIC-IV-ECG and CODE-15 windows.
4. Distill ECGDuo with two teacher-specific contrastive branches.
5. Freeze the encoder and fit five subject-independent linear-probe folds per target dataset.
6. Recompute Avg and compare the completed table with the paper.

Individual commands are `download`, `validate`, `extract`, `validate-features`, `distill`, `probe`, and `compare`.

## Data

| Corpus | Role | Sampling | Classes | Official source |
|---|---|---:|---:|---|
| MIMIC-IV-ECG | unlabeled distillation | 500 Hz | — | [PhysioNet](https://physionet.org/content/mimic-iv-ecg/1.0/) |
| CODE-15 | unlabeled distillation | 400 Hz | — | [Zenodo](https://doi.org/10.5281/zenodo.4916206) |
| CPSC2018 | downstream | 500 Hz | 5 | [PhysioNet](https://physionet.org/content/challenge-2020/1.0.2/) |
| CSN | downstream | 500 Hz | 5 | [PhysioNet](https://physionet.org/content/ecg-arrhythmia/1.0.0/) |
| G12EC | downstream | 500 Hz | 4 | [PhysioNet](https://physionet.org/content/challenge-2021/1.0.3/training/georgia/) |
| PTB-XL | downstream | 500 Hz | 4 | [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) |
| PTB | downstream | 1000 Hz | 2 | [PhysioNet](https://physionet.org/content/ptbdb/1.0.0/) |

```text
data/<dataset>/
├── label/label.npy
├── meta.csv
└── sub/
    ├── sub_1.npy
    └── ...
```

Each `sub_i.npy` stores all three-second windows for one subject as `[windows, samples, 12]` or `[windows, 12, samples]`; labels contain one integer per subject.

The single `requirements.txt` covers both preprocessing and model execution. Exact commands and expected raw files are documented in the [preprocessing guide](code/preprocess/README.md). Clinical records and teacher weights are not redistributed: obtain them from the official sources, comply with their access and license terms, and validate every prepared folder before feature extraction. Sundial uses upstream custom model code through `trust_remote_code=True`; inspect that downloaded code before execution.

## Exact protocol

The locked main-results recipe is Sundial + ECGFounder distillation on unlabeled MIMIC-IV-ECG and CODE-15, followed by a frozen encoder and five subject-independent linear-probe folds on the five target datasets. The student dimension is 2048; distillation uses 40 epochs, batch size 1024, learning rate 0.01, weight decay 0.0001, and symmetric InfoNCE temperature 0.1, TSFM branch weight 0.5 relative to ECGFounder weight 1.0. Each probe uses 50 epochs, batch size 128, learning rate 0.0003, weight decay 0.0001, validation ratio 0.25, patience 10, and seed 2026.

The complete machine-readable recipe is [`code/configs/main_results.json`](code/configs/main_results.json); the evidence-aligned explanation is [`code/reference/FACTS.md`](code/reference/FACTS.md). Checkpoint provenance and the recorded software environment are documented in [`UPSTREAM_MODELS.md`](code/reference/UPSTREAM_MODELS.md) and [`ENVIRONMENT.md`](code/reference/ENVIRONMENT.md). The download stage uses immutable official revisions and verifies both teacher weight files before extraction. Table 3 of the paper profiles this `d=2048` encoder (ECGDuo, 336,128 parameters) and the compact `d=512` variant ECGDuo-S.

## Expected main result

| Dataset | Paper Avg (mean ± spread) |
|---|---:|
| CPSC2018 | 80.40 ± 1.43 |
| CSN | 91.30 ± 0.47 |
| G12EC | 81.57 ± 1.09 |
| PTB-XL | 82.94 ± 0.65 |
| PTB | 91.60 ± 4.06 |
| Five-dataset mean | 85.56 |

Completed runs place cached teacher features, the compact checkpoint, per-fold logits, logs, and result JSON files under `runs/`. `compare` recomputes each six-metric Avg and checks the five completed dataset rows against the paper targets.

Here, each component metric's standard deviation is the sample standard deviation over five folds. The displayed Avg spread is the arithmetic mean of the six component standard deviations, matching the paper table; it is not the standard deviation of a separately aggregated per-fold score.

## Verification

```bash
cd code
python -m unittest discover -s tests
python tests/smoke_pipeline.py
```

The unit tests lock the complete paper recipe, deterministic child-process environment, recorded package versions, and data/checkpoint contracts. The synthetic CPU smoke test exercises the complete training path without downloading clinical data or foundation-model weights. The release was checked against the retained paper source, original scripts, and five-fold logs, including all 30 reported component mean/standard-deviation pairs and the five displayed Avg values. A from-zero run of this release on 2026-11-20, from teacher feature extraction to the five linear probes, reproduced the five-dataset mean Avg of 85.56 and passed `compare`. The historical logs did not record immutable teacher revisions; the release pins verified official artifacts to prevent future drift but does not misrepresent those release pins as recovered historical metadata.

The distillation loss is `(0.5 * L_Sundial + L_ECGFounder) / 1.5`, with student dropout 0.1. Windows are visited in corpus, subject, then window order without shuffling. The frozen float32 student embeds all downstream windows once in subject/window order with batch size 128. Each probe resets seed to `2026 + fold`, initializes the same full student before using its linear head, shuffles with a dedicated seeded generator, and selects the first best validation macro-F1 epoch. Probe dropout is 0.0. Fold metrics are rounded to four decimal percentage points before computing their mean and sample SD.
