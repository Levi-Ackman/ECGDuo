# Upstream model provenance

The locked main-results recipe uses exactly these public teacher artifacts:

| Teacher | Official identifier | Release-pinned revision | Verified weight SHA-256 |
|---|---|---|---|
| Sundial | `thuml/sundial-base-128m` | `2f40cf7dd765a0eb63b1773c20cc8f61341d13d2` | `414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78` (`model.safetensors`) |
| ECGFounder | `PKUDigitalHealth/ECGFounder` | `47a965eaa6c8bf98c0a3a1026fc1560cacc5c440` | `ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997` (`12_lead_ECGFounder.pth`) |

`python ecgduo.py download` retrieves these immutable official revisions into `weights/sundial-base-128m/` and `weights/ecgfounder-base/` and verifies the two weight hashes above. Feature extraction is then offline (`local_files_only=True`). Sundial is loaded with `trust_remote_code=True` because its Hugging Face implementation contains custom model code; users should review that downloaded code before executing it in a controlled environment.

The original experiment records the model identifiers and ECGFounder filename above but does not record immutable Hugging Face commit revisions or artifact hashes. The revisions in this table are therefore release pins verified against the official repositories, not claims about unrecorded historical metadata. Preserve the downloaded `weights/` directory with the run outputs for archival reruns.
