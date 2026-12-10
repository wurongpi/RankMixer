"""Pure-PyTorch evaluation metrics (AUC, UAUC, LogLoss) and efficiency profiler."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@torch.no_grad()
def binary_auc(y_true: Tensor, y_score: Tensor) -> float:
    """Exact ROC-AUC in pure PyTorch via average-rank Mann-Whitney U statistic.

    Handles ties accurately without NumPy or scikit-learn.
    """
    y_true = y_true.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    y_score = y_score.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    pos_mask = y_true > 0.5
    n_pos = int(pos_mask.sum().item())
    n_total = y_true.numel()
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Sort scores ascending and assign average ranks (1-indexed) for tied values.
    sorted_scores, order = torch.sort(y_score)
    sorted_pos = pos_mask[order]

    # Detect tie group boundaries.
    n = sorted_scores.numel()
    diff = torch.ones(n + 1, dtype=torch.bool)
    if n > 1:
        diff[1:n] = sorted_scores[1:] != sorted_scores[:-1]
    boundaries = torch.nonzero(diff, as_tuple=False).squeeze(-1)  # starts + end sentinel

    starts = boundaries[:-1]
    ends = boundaries[1:]  # exclusive
    # Average 1-indexed rank for group [start, end) is (start + 1 + end) / 2.0
    avg_ranks = (starts.to(torch.float64) + ends.to(torch.float64) + 1.0) * 0.5
    counts = ends - starts
    ranks = torch.repeat_interleave(avg_ranks, counts)

    pos_rank_sum = ranks[sorted_pos].sum().item()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
    return float(auc)


@torch.no_grad()
def user_auc(user_ids: Tensor, y_true: Tensor, y_score: Tensor) -> float:
    """Exact User-level AUC (UAUC) in pure PyTorch.

    Averages per-user ROC-AUC across all users who have both positive and negative
    samples in the evaluation split (matching Section 4.1.2 of the paper).
    """
    user_ids = user_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    y_true = y_true.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    y_score = y_score.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    if user_ids.numel() == 0:
        return float("nan")

    # Group by user_id with a single sort.
    sorted_uid, uid_order = torch.sort(user_ids)
    y_true = y_true[uid_order]
    y_score = y_score[uid_order]

    unique_uids, counts = torch.unique_consecutive(sorted_uid, return_counts=True)
    offsets = torch.zeros(unique_uids.numel() + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(counts, dim=0)

    total_auc = 0.0
    valid_users = 0
    for i in range(unique_uids.numel()):
        s = int(offsets[i].item())
        e = int(offsets[i + 1].item())
        if e - s < 2:
            continue
        yt = y_true[s:e]
        pos = int((yt > 0.5).sum().item())
        if pos == 0 or pos == (e - s):
            continue
        auc_u = binary_auc(yt, y_score[s:e])
        total_auc += auc_u
        valid_users += 1

    return total_auc / valid_users if valid_users > 0 else float("nan")


@torch.no_grad()
def binary_logloss(y_true: Tensor, logits: Tensor) -> float:
    """Binary cross-entropy loss from raw logits."""
    return float(
        F.binary_cross_entropy_with_logits(
            logits.detach().to(device="cpu", dtype=torch.float64),
            y_true.detach().to(device="cpu", dtype=torch.float64),
        ).item()
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Separate sparse embedding parameters from dense interaction parameters (Section 4.1.2)."""
    sparse_params = 0
    dense_params = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name.lower() or ".emb" in name.lower():
            sparse_params += param.numel()
        else:
            dense_params += param.numel()
    return {
        "dense": dense_params,
        "sparse": sparse_params,
        "total": dense_params + sparse_params,
    }


def estimate_dense_flops_per_batch(
    model: nn.Module,
    sample_batch: dict[str, Tensor],
    batch_size: int = 512,
) -> int:
    """Estimate forward FLOPs for dense Linear/BMM layers via forward hooks, scaled to batch_size.

    Matches Section 4.1.2 (Training FLOPs / Batch of 512) without external profiler libraries.
    """
    was_training = model.training
    model.eval()

    # Slice a small micro-batch for fast exact shape tracing.
    micro_bs = min(8, next(iter(sample_batch.values())).shape[0])
    micro_batch = {k: v[:micro_bs] for k, v in sample_batch.items()}

    flops_acc = [0]
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def linear_hook(module: nn.Linear, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        x = inputs[0]
        # 2 * M * K * N MACs->FLOPs
        m = x.numel() // x.shape[-1]
        flops_acc[0] += 2 * m * module.in_features * module.out_features

    def custom_flops_hook(module: nn.Module, inputs: tuple[Tensor, ...], output: object) -> None:
        if hasattr(module, "last_forward_flops"):
            flops_acc[0] += int(getattr(module, "last_forward_flops"))

    for m in model.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif hasattr(m, "track_custom_flops"):
            handles.append(m.register_forward_hook(custom_flops_hook))

    try:
        with torch.no_grad():
            model(micro_batch)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    per_sample = flops_acc[0] / micro_bs
    return int(round(per_sample * batch_size))
