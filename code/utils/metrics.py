import warnings

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def _assert_finite_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        bad = int((~np.isfinite(arr)).sum())
        raise FloatingPointError(f"Non-finite values detected in {name}: {bad}")


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor, num_classes: int):
    logits_np = logits.detach().float().cpu().numpy()
    y = labels.detach().cpu().numpy().astype(int)
    _assert_finite_array("logits", logits_np)
    probs = torch.softmax(torch.from_numpy(logits_np), dim=1).numpy()
    _assert_finite_array("probabilities", probs)
    preds = probs.argmax(axis=1)

    out = {
        "acc": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, preds, average="macro", zero_division=0)),
    }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if num_classes == 2:
                out["auroc"] = float(roc_auc_score(y, probs[:, 1]))
                out["auprc"] = float(average_precision_score(y, probs[:, 1]))
            else:
                present = np.unique(y)
                if len(present) < 2:
                    raise ValueError("Only one class present in labels.")
                y_bin = label_binarize(y, classes=np.arange(num_classes))
                out["auroc"] = float(roc_auc_score(y_bin, probs, multi_class="ovr", average="macro"))
                out["auprc"] = float(average_precision_score(y_bin, probs, average="macro"))
    except ValueError:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")

    return out
