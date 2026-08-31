# Recorded software environment

An inspection of the retained experiment environment associated with the original artifacts reported the following core versions. This is provenance evidence, not an immutable lockfile captured inside every training log:

| Component | Version |
|---|---:|
| Python | 3.12.7 |
| PyTorch | 2.4.1+cu121 |
| NumPy | 2.1.2 |
| scikit-learn | 1.5.2 |
| Transformers | 4.40.1 |

`requirements.txt` pins the recorded NumPy, scikit-learn, PyTorch, and Transformers versions. Dependencies whose exact versions were not retained are constrained to compatible ranges rather than assigned invented pins. The requested CUDA device and the presence/completeness of downloaded teacher files are checked separately by `python ecgduo.py doctor`.

For the closest environment match, install the CUDA 12.1 PyTorch 2.4.1 wheel following the official PyTorch instructions, then install `requirements.txt`. The deterministic flags and seed are set by the workflow, but exact floating-point identity can still depend on GPU architecture and compiled CUDA libraries; reproduction should be assessed from the five-fold metrics rather than byte-identical tensors.
