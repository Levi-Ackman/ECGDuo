from __future__ import annotations
from pathlib import Path
import torch
import torch.nn as nn
from models.ecg_student import TinyECGDSCNN
from models.losses import alignment_pretrain_loss
from utils.console import kv, section
from utils.checkpoint import save_student_checkpoint


class ExpAlignmentPretrain:
    def __init__(self, args, loader):
        self.args = args
        self.loader = loader
        self.device = torch.device(args.device if torch.cuda.is_available() or str(args.device).startswith("cpu") else "cpu")
        self.save_dir = Path(args.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.use_tsfm = str(args.tsfm).lower() != "none"
        self.use_ecgfm = str(args.ecgfm).lower() != "none"
        self.ts_dim = getattr(loader.dataset, "ts_dim", None)
        self.ecgfm_dim = getattr(loader.dataset, "ecgfm_dim", None)
        if self.use_tsfm and not self.ts_dim:
            raise ValueError("TSFM is enabled but dataset.ts_dim is missing.")
        if self.use_ecgfm and not self.ecgfm_dim:
            raise ValueError("ECGFM is enabled but dataset.ecgfm_dim is missing.")

        self.model = TinyECGDSCNN(args.num_classes, args.pretrain_dim, args.dropout).to(self.device)
        self.teacher_projectors = nn.ModuleDict()
        if self.use_tsfm:
            self.teacher_projectors["tsfm"] = nn.Linear(args.pretrain_dim, int(self.ts_dim), bias=True)
        if self.use_ecgfm:
            self.teacher_projectors["ecgfm"] = nn.Linear(args.pretrain_dim, int(self.ecgfm_dim), bias=True)
        self.teacher_projectors.to(self.device)

        params = list(self.model.parameters()) + list(self.teacher_projectors.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, int(args.epochs)))

    def train(self):
        section("label-free alignment pretraining")
        kv([
            ("student", "dscnn"),
            ("student_dim", self.args.pretrain_dim),
            ("tsfm", self.args.tsfm),
            ("tsfm_dim", self.ts_dim if self.use_tsfm else "none"),
            ("ecgfm", self.args.ecgfm),
            ("ecgfm_dim", self.ecgfm_dim if self.use_ecgfm else "none"),
            ("windows", len(self.loader.dataset)),
            ("epochs", self.args.epochs),
            ("batch_size", self.args.batch_size),
            ("loss", "symmetric_infonce"),
            ("nce_tau", self.args.nce_tau),
            ("save_dir", self.save_dir),
        ])
        for epoch in range(1, self.args.epochs + 1):
            self.model.train()
            self.teacher_projectors.train()
            nce_sum, num_windows = 0.0, 0
            for batch in self.loader:
                x = batch["x"].to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                hs = self.model.encode(x)
                pairs = []
                if self.use_tsfm:
                    ht = batch.get("h_t")
                    if ht is None:
                        raise ValueError("TSFM feature is required but missing from batch.")
                    pairs.append((self.teacher_projectors["tsfm"](hs), ht.to(self.device)))
                if self.use_ecgfm:
                    he = batch.get("h_e")
                    if he is None:
                        raise ValueError("ECGFM feature is required but missing from batch.")
                    pairs.append((self.teacher_projectors["ecgfm"](hs), he.to(self.device)))
                loss, parts = alignment_pretrain_loss(
                    pairs,
                    nce_tau=float(self.args.nce_tau),
                    weights=[float(self.args.tsfm_weight), 1.0] if len(pairs) == 2 else None,
                )
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite pretrain loss: {parts}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + list(self.teacher_projectors.parameters()), max_norm=16.0, error_if_nonfinite=False)
                self.optimizer.step()
                bs = x.size(0)
                nce_sum += parts["nce_loss"] * bs
                num_windows += bs
            self.scheduler.step()
            n = max(num_windows, 1)
            row_values = [nce_sum / n]
            widths = [5, 10]
            if epoch == 1:
                headers = ["epoch", "nce_loss"]
                header = " | ".join(h.center(w) for h, w in zip(headers, widths))
                print("", flush=True)
                print(header, flush=True)
                print("-" * len(header), flush=True)
            row = [f"{epoch:03d}", *(f"{v:.6f}" for v in row_values)]
            print(" | ".join(v.center(w) for v, w in zip(row, widths)), flush=True)
        ckpt = {
            "student": "dscnn",
            "student_dim": self.args.pretrain_dim,
            "tsfm_dim": self.ts_dim if self.use_tsfm else None,
            "ecgfm_dim": self.ecgfm_dim if self.use_ecgfm else None,
            "state_dict": self.model.state_dict(),
            "encoder_state_dict": {k: v for k, v in self.model.state_dict().items() if not k.startswith("classifier.")},
            "teacher_projector_state_dict": self.teacher_projectors.state_dict(),
            "teachers": {"tsfm": self.args.tsfm, "ecgfm": self.args.ecgfm},
            "args": vars(self.args),
        }
        save_student_checkpoint(ckpt, self.save_dir / "ecgduo_pretrained.pt")
