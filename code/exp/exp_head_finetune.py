from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_provider.dataset_ecgduo import RawECGDataset, ecgduo_collate
from utils.seed import make_torch_generator
import torch.nn.functional as F

from models.ecg_student import TinyECGDSCNN
from utils.metrics import classification_metrics
from utils.table import center_table
from utils.checkpoint import load_student_checkpoint


def _param_count(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return int(sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only)))


EPOCH_HEADERS = ["epoch", "train_loss", "val_acc", "val_f1", "test_acc", "test_f1", "best_f1", "wait"]


def _epoch_header(fold: int) -> None:
    header_only = center_table(EPOCH_HEADERS, [])
    print("", flush=True)
    print(f"==> fold {fold} classifier-head training", flush=True)
    print(header_only, flush=True)


def _epoch_row(epoch: int, train_loss: float, val: dict, test: dict, best_f1: float, wait: int) -> str:
    vals = [
        f"{epoch:d}",
        f"{train_loss:.4f}",
        f"{val['acc'] * 100.0:.2f}",
        f"{val['macro_f1'] * 100.0:.2f}",
        f"{test['acc'] * 100.0:.2f}",
        f"{test['macro_f1'] * 100.0:.2f}",
        f"{best_f1 * 100.0:.2f}",
        f"{wait:d}",
    ]
    # Widths are fixed from the header so streaming epoch rows stay aligned.
    widths = [len(h) for h in EPOCH_HEADERS]
    return " | ".join(v.center(w) for v, w in zip(vals, widths))


@torch.inference_mode()
def student_embeddings(args, data_root: Path, tmp: Path) -> dict:
    """Cache the frozen float32 student in canonical subject/window order."""
    tmp.mkdir(parents=True, exist_ok=True)
    n = int(np.load(data_root / "label" / "label.npy", allow_pickle=False).reshape(-1).shape[0])
    np.save(tmp / "all_subjects.npy", np.arange(1, n + 1))
    ds = RawECGDataset(str(data_root), "all", str(tmp))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=ecgduo_collate)
    ckpt = load_student_checkpoint(args.pretrained_ckpt, map_location="cpu")
    if int(ckpt["student_dim"]) != args.finetune_dim:
        raise ValueError(f"checkpoint student_dim {ckpt['student_dim']} != --finetune_dim {args.finetune_dim}")
    model = TinyECGDSCNN(2, args.finetune_dim, 0.0)
    load_msg = model.load_state_dict(ckpt["encoder_state_dict"], strict=False)
    if load_msg.unexpected_keys:
        raise RuntimeError(f"Unexpected pretrained keys: {load_msg.unexpected_keys[:10]}")
    model.eval()
    model.to(torch.device(args.device))
    emb = {}
    for batch in loader:
        z = model.encode(batch["x"].to(args.device)).float().cpu().numpy()
        for sid, wid, value in zip(batch["sid"].tolist(), batch["wid"].tolist(), z):
            emb[(sid, wid)] = value
    return emb


def _split_arrays(ds: RawECGDataset, emb: dict) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    keys = ds.index
    x = torch.from_numpy(np.stack([emb[k] for k in keys]).astype(np.float32))
    sid = np.asarray([k[0] for k in keys])
    y = torch.from_numpy(ds.labels[sid - 1].astype(np.int64))
    return x, y, sid, np.asarray([k[1] for k in keys])


class ExpHeadFinetune:
    def __init__(self, args, datasets, embeddings):
        self.args = args
        self.device = torch.device(args.device)
        self.arrays = {split: _split_arrays(ds, embeddings) for split, ds in datasets.items()}
        # Construct the full student on CPU to preserve the paper head's RNG state.
        model = TinyECGDSCNN(args.num_classes, args.finetune_dim, args.dropout)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("classifier."))
        self.total_params = _param_count(model)
        self.trainable_params = _param_count(model, trainable_only=True)
        self.head = model.classifier.to(self.device)
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, int(args.epochs)))
        self.xtr, self.ytr = self.arrays["train"][0].to(self.device), self.arrays["train"][1].to(self.device)
        self.generator = make_torch_generator(args.seed)
        self.xv, self.yv = self.arrays["val"][0].to(self.device), self.arrays["val"][1]
        self.xte, self.yte = self.arrays["test"][0].to(self.device), self.arrays["test"][1]

    def _run_epoch(self):
        self.head.train()
        total_loss, total_n = 0.0, 0
        n_tr = self.xtr.shape[0]
        # Match the cached paper probe: iterator seed, shuffle, trailing randperm.
        torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        perm = torch.randperm(n_tr, generator=self.generator).to(self.device)
        torch.randperm(n_tr, generator=self.generator)
        for i in range(0, n_tr, self.args.batch_size):
            idx = perm[i:i + self.args.batch_size]
            xb, yb = self.xtr[idx], self.ytr[idx]
            self.optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.head(xb), yb)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite classifier-head loss.")
            loss.backward()
            self.optimizer.step()
            bs = yb.size(0)
            total_loss += float(loss.detach().cpu().item()) * bs
            total_n += bs
        self.scheduler.step()
        return total_loss / max(total_n, 1)

    def evaluate(self, x, y):
        self.head.eval()
        with torch.inference_mode():
            logits = self.head(x).float().cpu()
        return classification_metrics(logits, y, self.args.num_classes)

    def train(self):
        best_score, best_epoch, best_state = -1.0, -1, None
        bad_epochs = 0
        if getattr(self.args, "print_epochs", True):
            _epoch_header(int(self.args.fold))
        for epoch in range(1, self.args.epochs + 1):
            train_loss = self._run_epoch()
            val = self.evaluate(self.xv, self.yv)
            test = self.evaluate(self.xte, self.yte)
            score = val["macro_f1"]
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().clone() for k, v in self.head.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
            if getattr(self.args, "print_epochs", True):
                print(_epoch_row(epoch, train_loss, val, test, best_score, bad_epochs), flush=True)
            if bad_epochs >= self.args.patience:
                if getattr(self.args, "print_epochs", True):
                    print(f"[fold {int(self.args.fold)}] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
                break
        if best_state is None:
            raise RuntimeError("No valid classifier-head checkpoint.")
        self.head.load_state_dict(best_state)
        self.head.eval()
        with torch.inference_mode():
            logits = self.head(self.xte).float().cpu()
            val_logits = self.head(self.xv).float().cpu()
        return {
            "best_epoch": int(best_epoch),
            "final_test_metrics": classification_metrics(logits, self.yte, self.args.num_classes),
            "val_metrics": classification_metrics(val_logits, self.yv, self.args.num_classes),
            "predictions": {
                "test_logits": logits.numpy(), "test_y": self.yte.numpy(),
                "test_sid": self.arrays["test"][2], "test_wid": self.arrays["test"][3],
                "val_logits": val_logits.numpy(), "val_y": self.yv.numpy(),
                "val_sid": self.arrays["val"][2],
            },
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
        }
