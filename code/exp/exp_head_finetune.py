from __future__ import annotations

import torch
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


class ExpHeadFinetune:
    def __init__(self, args, train_loader, val_loader, test_loader):
        self.args = args
        self.train_loader, self.val_loader, self.test_loader = train_loader, val_loader, test_loader
        self.device = torch.device(args.device if torch.cuda.is_available() or str(args.device).startswith("cpu") else "cpu")
        ckpt = load_student_checkpoint(args.pretrained_ckpt, map_location="cpu")
        ckpt_dim = ckpt.get("student_dim") if isinstance(ckpt, dict) else None
        if ckpt_dim is not None and int(ckpt_dim) != int(args.finetune_dim):
            raise ValueError(
                f"FINETUNE_DIM={args.finetune_dim} does not match pretrained student_dim={ckpt_dim}. "
                "Use the same FINETUNE_DIM as PRETRAIN_DIM unless you train a matching checkpoint."
            )
        self.model = TinyECGDSCNN(args.num_classes, args.finetune_dim, args.dropout).to(self.device)
        state = ckpt.get("encoder_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        load_msg = self.model.load_state_dict(state, strict=False)
        unexpected = list(getattr(load_msg, "unexpected_keys", []))
        if unexpected:
            raise RuntimeError(f"Unexpected pretrained keys: {unexpected[:10]}")
        for name, p in self.model.named_parameters():
            p.requires_grad_(name.startswith("classifier."))
        self.total_params = _param_count(self.model, trainable_only=False)
        self.trainable_params = _param_count(self.model, trainable_only=True)
        self.optimizer = torch.optim.AdamW(self.model.classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, int(args.epochs)))

    def _run_epoch(self):
        self.model.train()
        self.model.encoder.eval()
        self.model.projector.eval()
        total_loss, total_n = 0.0, 0
        for batch in self.train_loader:
            x, y = batch["x"].to(self.device), batch["y"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite classifier-head loss.")
            loss.backward()
            self.optimizer.step()
            bs = y.size(0)
            total_loss += float(loss.detach().cpu().item()) * bs
            total_n += bs
        self.scheduler.step()
        return total_loss / max(total_n, 1)

    def evaluate(self, loader):
        self.model.eval()
        logits_all, labels_all = [], []
        with torch.inference_mode():
            for batch in loader:
                x, y = batch["x"].to(self.device), batch["y"].to(self.device)
                logits = self.model(x)
                logits_all.append(logits.float().cpu())
                labels_all.append(y.cpu())
        return classification_metrics(torch.cat(logits_all), torch.cat(labels_all), self.args.num_classes)

    def train(self):
        best_score, best_epoch, best_state = -1.0, -1, None
        bad_epochs = 0
        if getattr(self.args, "print_epochs", True):
            _epoch_header(int(self.args.fold))
        for epoch in range(1, self.args.epochs + 1):
            train_loss = self._run_epoch()
            val = self.evaluate(self.val_loader)
            test = self.evaluate(self.test_loader)
            score = val["macro_f1"]
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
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
        self.model.load_state_dict(best_state)
        return {
            "best_epoch": int(best_epoch),
            "final_test_metrics": self.evaluate(self.test_loader),
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
        }
