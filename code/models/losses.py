from __future__ import annotations

import torch
import torch.nn.functional as F


def _clean_float(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(_clean_float(x), dim=-1, eps=1e-8)


def alignment_pretrain_loss(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    nce_tau: float,
    weights: list[float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not pairs:
        raise ValueError("At least one projected student / teacher pair is required.")
    if nce_tau <= 0:
        raise ValueError(f"nce_tau must be positive, got {nce_tau}")

    losses = []
    for student, teacher in pairs:
        if student.shape != teacher.shape:
            raise ValueError(
                f"Projected student and teacher shapes must match for InfoNCE, got {tuple(student.shape)} vs {tuple(teacher.shape)}"
            )
        if student.shape[0] < 2:
            losses.append(student.sum() * 0.0)
            continue

        s = _normalize(student)
        t = _normalize(teacher.detach())
        logits = (s @ t.t()) / nce_tau
        labels = torch.arange(logits.shape[0], device=logits.device)
        losses.append(0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)))

    w = torch.tensor(weights if weights else [1.0] * len(losses), device=losses[0].device)
    loss = (torch.stack(losses) * w).sum() / w.sum()
    return loss, {"nce_loss": float(loss.detach().cpu().item()), "branch": [float(v.detach().cpu().item()) for v in losses]}
