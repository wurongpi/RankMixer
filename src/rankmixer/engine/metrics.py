"""Pure-PyTorch evaluation metrics (exact tie-aware AUC, LogLoss) and FLOPs profiler."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rankmixer.data.loader import CriteoBatch


@torch.no_grad()
def binary_auc(y_true: Tensor, y_score: Tensor) -> float:
    """Exact ROC-AUC via average-rank Mann-Whitney U statistic in pure PyTorch."""
    y_true = y_true.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    y_score = y_score.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    pos_mask = y_true > 0.5
    n_pos = int(pos_mask.sum().item())
    n_total = y_true.numel()
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    sorted_scores, order = torch.sort(y_score)
    sorted_pos = pos_mask[order]

    n = sorted_scores.numel()
    diff = torch.ones(n + 1, dtype=torch.bool)
    if n > 1:
        diff[1:n] = sorted_scores[1:] != sorted_scores[:-1]
    boundaries = torch.nonzero(diff, as_tuple=False).squeeze(-1)

    starts = boundaries[:-1]
    ends = boundaries[1:]
    avg_ranks = (starts.to(torch.float64) + ends.to(torch.float64) + 1.0) * 0.5
    ranks = torch.repeat_interleave(avg_ranks, ends - starts)

    pos_rank_sum = ranks[sorted_pos].sum().item()
    return float((pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


@torch.no_grad()
def binary_logloss(y_true: Tensor, logits: Tensor) -> float:
    """Exact binary cross-entropy loss computed in float64."""
    return float(
        F.binary_cross_entropy_with_logits(
            logits.detach().to(device="cpu", dtype=torch.float64).reshape(-1),
            y_true.detach().to(device="cpu", dtype=torch.float64).reshape(-1),
        ).item()
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Separate sparse embedding parameters from dense interaction parameters (Section 4.1.2)."""
    sparse_params = 0
    dense_params = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "sparse_embedding" in name or "embedding" in name.lower():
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
    sample_batch: CriteoBatch,
    batch_size: int = 512,
) -> int:
    """Estimate forward FLOPs for dense Linear/BMM layers via forward hooks, scaled to batch_size.

    Matches Section 4.1.2 (FLOPs / Batch of 512) without external profiling libraries.
    """
    was_training = model.training
    model.eval()

    micro_bs = min(8, sample_batch.label.shape[0])
    micro_batch = CriteoBatch(
        dense=sample_batch.dense[:micro_bs],
        sparse=sample_batch.sparse[:micro_bs],
        label=sample_batch.label[:micro_bs],
    )

    flops_acc = [0]
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def linear_hook(module: nn.Linear, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
        x = inputs[0]
        m = x.numel() // x.shape[-1]
        flops_acc[0] += 2 * m * module.in_features * module.out_features

    def custom_flops_hook(module: nn.Module, _inputs: tuple[Tensor, ...], _output: object) -> None:
        if hasattr(module, "last_forward_flops"):
            flops_acc[0] += int(module.last_forward_flops)

    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif hasattr(module, "track_custom_flops"):
            handles.append(module.register_forward_hook(custom_flops_hook))

    try:
        with torch.no_grad():
            model(micro_batch)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return int(round((flops_acc[0] / micro_bs) * batch_size))
