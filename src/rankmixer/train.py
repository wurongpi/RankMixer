"""Modern NVIDIA-CUDA-first training and evaluation engine for RankMixer."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rankmixer.config import TrainConfig
from rankmixer.data import ML1MDataset, SplitTensors, TensorBatchLoader
from rankmixer.metrics import (
    binary_auc,
    binary_logloss,
    count_parameters,
    estimate_dense_flops_per_batch,
    user_auc,
)
from rankmixer.modules import ModelOutput


@dataclass(slots=True)
class EvalMetrics:
    """Evaluation snapshot across multi-task objectives."""

    like_auc: float
    like_uauc: float
    like_logloss: float
    strong_like_auc: float
    strong_like_uauc: float
    active_expert_ratio: float
    latency_ms_per_batch: float
    token_active_ratios: list[list[float]] | None = None


@dataclass(slots=True)
class RunResult:
    """Complete result record for a single trained model."""

    name: str
    dense_params: int
    sparse_params: int
    flops_per_512: int
    best_epoch: int
    train_seconds: float
    val: EvalMetrics
    test: EvalMetrics


def resolve_device(device_str: str = "auto") -> torch.device:
    """Prefer NVIDIA CUDA when available, otherwise CPU (MPS intentionally disabled)."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _split_dense_sparse_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    dense_params: list[nn.Parameter] = []
    sparse_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name.lower() or ".emb" in name.lower():
            sparse_params.append(param)
        else:
            dense_params.append(param)
    return dense_params, sparse_params


def _build_optimizers(model: nn.Module, cfg: TrainConfig) -> list[torch.optim.Optimizer]:
    dense_params, sparse_params = _split_dense_sparse_params(model)
    if cfg.optimizer == "paper":
        # Section 4.1.3: RMSprop for dense parameters + Adagrad for sparse embeddings
        opts: list[torch.optim.Optimizer] = []
        if dense_params:
            opts.append(
                torch.optim.RMSprop(
                    dense_params, lr=cfg.dense_lr, alpha=0.99, weight_decay=cfg.weight_decay
                )
            )
        if sparse_params:
            opts.append(torch.optim.Adagrad(sparse_params, lr=cfg.sparse_lr))
        return opts

    param_groups = []
    if dense_params:
        param_groups.append({"params": dense_params, "lr": cfg.dense_lr, "weight_decay": cfg.weight_decay})
    if sparse_params:
        param_groups.append({"params": sparse_params, "lr": cfg.sparse_lr, "weight_decay": 0.0})
    return [torch.optim.AdamW(param_groups)]


def _compute_multitask_bce(logits: Tensor, batch: dict[str, Tensor]) -> Tensor:
    targets = torch.stack([batch["label_like"], batch["label_strong_like"]], dim=-1)
    return F.binary_cross_entropy_with_logits(logits, targets)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    split: SplitTensors,
    batch_size: int,
    device: torch.device,
    use_amp: bool = False,
) -> EvalMetrics:
    model.eval()
    loader = TensorBatchLoader(split, batch_size=batch_size, shuffle=False, device=device)

    all_uids: list[Tensor] = []
    all_y_like: list[Tensor] = []
    all_y_strong: list[Tensor] = []
    all_logits: list[Tensor] = []
    active_ratios: list[float] = []
    tok_ratio_acc: Tensor | None = None
    tok_ratio_batches = 0

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in loader:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out: ModelOutput = model(batch)
        all_uids.append(batch["user_id"].detach().cpu())
        all_y_like.append(batch["label_like"].detach().cpu())
        all_y_strong.append(batch["label_strong_like"].detach().cpu())
        all_logits.append(out.logits.detach().float().cpu())
        active_ratios.append(out.active_ratio)
        if out.token_active_ratios is not None:
            tr = out.token_active_ratios.detach().cpu()
            tok_ratio_acc = tr if tok_ratio_acc is None else tok_ratio_acc + tr
            tok_ratio_batches += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latency_ms = elapsed_ms / max(1, len(loader))

    uids = torch.cat(all_uids, dim=0)
    y_like = torch.cat(all_y_like, dim=0)
    y_strong = torch.cat(all_y_strong, dim=0)
    logits = torch.cat(all_logits, dim=0)
    probs = torch.sigmoid(logits)

    mean_tok_ratios = (
        (tok_ratio_acc / tok_ratio_batches).tolist()
        if (tok_ratio_acc is not None and tok_ratio_batches > 0)
        else None
    )

    return EvalMetrics(
        like_auc=binary_auc(y_like, probs[:, 0]),
        like_uauc=user_auc(uids, y_like, probs[:, 0]),
        like_logloss=binary_logloss(y_like, logits[:, 0]),
        strong_like_auc=binary_auc(y_strong, probs[:, 1]),
        strong_like_uauc=user_auc(uids, y_strong, probs[:, 1]),
        active_expert_ratio=sum(active_ratios) / max(1, len(active_ratios)),
        latency_ms_per_batch=latency_ms,
        token_active_ratios=mean_tok_ratios,
    )


def train_and_evaluate(
    name: str,
    model: nn.Module,
    dataset: ML1MDataset,
    cfg: TrainConfig,
    compile_model: bool = False,
    verbose: bool = True,
) -> RunResult:
    """Train a model with early stopping on Val Like-AUC and evaluate on Test."""
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = model.to(device)
    param_counts = count_parameters(model)

    # Profile FLOPs/Batch(512) before optional torch.compile
    sample_batch = {k: v[:16].to(device) for k, v in dataset.train.data.items()}
    flops_512 = estimate_dense_flops_per_batch(model, sample_batch, batch_size=512)

    train_model = torch.compile(model) if (compile_model and device.type == "cuda") else model
    optimizers = _build_optimizers(model, cfg)
    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs), eta_min=1e-5)
        for opt in optimizers
    ]

    amp_enabled = cfg.use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_loader = TensorBatchLoader(
        dataset.train,
        batch_size=cfg.batch_size,
        shuffle=True,
        device=device,
        seed=cfg.seed,
    )

    best_val_auc = -1.0
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    best_val_metrics: EvalMetrics | None = None
    patience_left = cfg.early_stop_patience

    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        train_model.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out: ModelOutput = train_model(batch)
                loss = _compute_multitask_bce(out.logits, batch)
                # DTSI-MoE: jointly supervise sparse h_infer stream without penalizing h_train
                if out.aux_logits is not None:
                    loss = 0.5 * (loss + _compute_multitask_bce(out.aux_logits, batch))
                if out.reg_loss is not None:
                    loss = loss + out.reg_loss

            if use_scaler:
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0:
                    for opt in optimizers:
                        scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                for opt in optimizers:
                    scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                for opt in optimizers:
                    opt.step()

            running_loss += float(loss.detach().item())
            steps += 1

        for sch in schedulers:
            sch.step()

        val_m = evaluate_model(model, dataset.val, batch_size=cfg.batch_size * 2, device=device, use_amp=cfg.use_amp)
        if verbose:
            print(
                f"  [{name}] Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"loss={running_loss / max(1, steps):.4f} | "
                f"val_AUC={val_m.like_auc:.4f} | val_UAUC={val_m.like_uauc:.4f} | "
                f"active_exp={val_m.active_expert_ratio:.2f}"
            )

        if val_m.like_auc > best_val_auc:
            best_val_auc = val_m.like_auc
            best_epoch = epoch
            best_val_metrics = val_m
            best_state = copy.deepcopy(model.state_dict())
            patience_left = cfg.early_stop_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    train_seconds = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Re-estimate inference FLOPs after training (important for DTSI-MoE sparsity ratio!)
    flops_512 = estimate_dense_flops_per_batch(model, sample_batch, batch_size=512)
    test_m = evaluate_model(model, dataset.test, batch_size=cfg.batch_size * 2, device=device, use_amp=cfg.use_amp)
    assert best_val_metrics is not None

    return RunResult(
        name=name,
        dense_params=param_counts["dense"],
        sparse_params=param_counts["sparse"],
        flops_per_512=flops_512,
        best_epoch=best_epoch,
        train_seconds=train_seconds,
        val=best_val_metrics,
        test=test_m,
    )
