"""NVIDIA-CUDA-first training and evaluation engine for Criteo-45M."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rankmixer.config import TrainConfig
from rankmixer.data.criteo import CriteoDataset, CriteoSplit
from rankmixer.data.loader import CriteoBatch, CriteoBatchLoader
from rankmixer.engine.metrics import (
    binary_auc,
    binary_logloss,
    count_parameters,
    estimate_dense_flops_per_batch,
)
from rankmixer.models.rankmixer import ModelOutput


@dataclass(slots=True)
class EvalMetrics:
    """Evaluation snapshot on Criteo validation or test split."""

    auc: float
    logloss: float
    active_expert_ratio: float
    latency_ms_per_batch: float
    throughput_samples_per_sec: float
    token_active_ratios: list[list[float]] | None = None


@dataclass(slots=True)
class RunResult:
    """Structured result record for one trained model."""

    name: str
    dense_params: int
    sparse_params: int
    flops_per_512: int
    best_step: int
    train_seconds: float
    val: EvalMetrics
    test: EvalMetrics


def resolve_device(device_str: str = "auto") -> torch.device:
    """Prefer NVIDIA CUDA when available, otherwise CPU (MPS intentionally disabled)."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _split_dense_sparse_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    dense_decay: list[nn.Parameter] = []
    dense_no_decay: list[nn.Parameter] = []
    sparse_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "sparse_embedding" in name or "embedding" in name.lower():
            sparse_params.append(param)
        elif "router_" in name or "norm" in name or name.endswith(".bias") or name.endswith("_b"):
            dense_no_decay.append(param)
        else:
            dense_decay.append(param)
    return dense_decay, dense_no_decay, sparse_params


def _build_optimizers(model: nn.Module, cfg: TrainConfig) -> list[torch.optim.Optimizer]:
    dense_decay, dense_no_decay, sparse_params = _split_dense_sparse_params(model)
    if cfg.optimizer == "paper":
        # Section 4.1.3: RMSprop for dense parameters + Adagrad for sparse embeddings
        opts: list[torch.optim.Optimizer] = []
        dense_groups = []
        if dense_decay:
            dense_groups.append(
                {"params": dense_decay, "lr": cfg.dense_lr, "weight_decay": cfg.weight_decay}
            )
        if dense_no_decay:
            dense_groups.append({"params": dense_no_decay, "lr": cfg.dense_lr, "weight_decay": 0.0})
        if dense_groups:
            opts.append(torch.optim.RMSprop(dense_groups, lr=cfg.dense_lr, alpha=0.99))
        if sparse_params:
            opts.append(torch.optim.Adagrad(sparse_params, lr=cfg.sparse_lr))
        return opts

    param_groups = []
    if dense_decay:
        param_groups.append(
            {"params": dense_decay, "lr": cfg.dense_lr, "weight_decay": cfg.weight_decay}
        )
    if dense_no_decay:
        param_groups.append({"params": dense_no_decay, "lr": cfg.dense_lr, "weight_decay": 0.0})
    if sparse_params:
        param_groups.append({"params": sparse_params, "lr": cfg.sparse_lr, "weight_decay": 0.0})
    return [torch.optim.AdamW(param_groups)]


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    split: CriteoSplit,
    batch_size: int,
    device: torch.device,
    use_amp: bool = True,
    preload_to_gpu: bool = False,
) -> EvalMetrics:
    model.eval()
    loader = CriteoBatchLoader(
        split,
        batch_size=batch_size,
        shuffle=False,
        device=device,
        preload_to_gpu=preload_to_gpu,
    )

    all_y: list[Tensor] = []
    all_logits: list[Tensor] = []
    active_ratios: list[float] = []
    tok_ratio_acc: Tensor | None = None
    tok_ratio_batches = 0

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in loader:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out: ModelOutput = model(batch)
        all_y.append(batch.label.detach().cpu())
        all_logits.append(out.logits.detach().float().cpu())
        active_ratios.append(out.active_ratio)
        if out.token_active_ratios is not None:
            tr = out.token_active_ratios.detach().cpu()
            tok_ratio_acc = tr if tok_ratio_acc is None else tok_ratio_acc + tr
            tok_ratio_batches += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    latency_ms = (elapsed_s * 1000.0) / max(1, len(loader))
    throughput = split.num_samples / elapsed_s

    y_true = torch.cat(all_y, dim=0)
    logits = torch.cat(all_logits, dim=0)
    probs = torch.sigmoid(logits)

    mean_tok_ratios = (
        (tok_ratio_acc / tok_ratio_batches).tolist()
        if (tok_ratio_acc is not None and tok_ratio_batches > 0)
        else None
    )

    return EvalMetrics(
        auc=binary_auc(y_true, probs),
        logloss=binary_logloss(y_true, logits),
        active_expert_ratio=sum(active_ratios) / max(1, len(active_ratios)),
        latency_ms_per_batch=latency_ms,
        throughput_samples_per_sec=throughput,
        token_active_ratios=mean_tok_ratios,
    )


def train_and_evaluate(
    name: str,
    model: nn.Module,
    dataset: CriteoDataset,
    cfg: TrainConfig,
    verbose: bool = True,
) -> RunResult:
    """Train a CTR model on Criteo-45M with checkpointing on best validation AUC."""
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = model.to(device)
    param_counts = count_parameters(model)

    sample_batch = CriteoBatch(
        dense=dataset.train.dense[:16].to(device),
        sparse=dataset.train.sparse[:16].to(device),
        label=dataset.train.label[:16].to(device),
    )
    flops_512 = estimate_dense_flops_per_batch(model, sample_batch, batch_size=512)

    train_model = torch.compile(model) if (cfg.compile_model and device.type == "cuda") else model
    optimizers = _build_optimizers(model, cfg)

    train_loader = CriteoBatchLoader(
        dataset.train,
        batch_size=cfg.batch_size,
        shuffle=True,
        device=device,
        preload_to_gpu=cfg.preload_to_gpu,
        seed=cfg.seed,
    )
    total_steps = max(1, len(train_loader) * cfg.epochs)
    warmup_steps = max(1, int(0.05 * total_steps)) if total_steps > 20 else 0

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        import math

        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda) for opt in optimizers]

    amp_enabled = cfg.use_amp and device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    )
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_auc = -1.0
    best_step = 0
    best_state: dict[str, Tensor] | None = None
    best_val_metrics: EvalMetrics | None = None
    patience_left = cfg.early_stop_patience
    global_step = 0

    def run_val_check() -> bool:
        nonlocal best_val_auc, best_step, best_state, best_val_metrics, patience_left
        val_m = evaluate_model(
            model,
            dataset.val,
            batch_size=cfg.batch_size * 2,
            device=device,
            use_amp=cfg.use_amp,
            preload_to_gpu=cfg.preload_to_gpu,
        )
        if verbose:
            print(
                f"  [{name}] step={global_step:06d} | val_AUC={val_m.auc:.5f} | "
                f"val_LogLoss={val_m.logloss:.5f} | active_exp={val_m.active_expert_ratio:.2f} | "
                f"eval_sps={val_m.throughput_samples_per_sec:,.0f}"
            )
        if val_m.auc > best_val_auc:
            best_val_auc = val_m.auc
            best_step = global_step
            best_val_metrics = val_m
            best_state = copy.deepcopy(model.state_dict())
            patience_left = cfg.early_stop_patience
        else:
            patience_left -= 1
        train_model.train()
        return patience_left <= 0

    t_start = time.perf_counter()
    stop_early = False

    for epoch in range(1, cfg.epochs + 1):
        train_model.train()
        running_loss = 0.0
        log_steps = 0

        for batch in train_loader:
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out: ModelOutput = train_model(batch)
                loss = F.binary_cross_entropy_with_logits(out.logits, batch.label)
                if out.aux_logits is not None:
                    aux_bce = F.binary_cross_entropy_with_logits(out.aux_logits, batch.label)
                    loss = 0.5 * (loss + aux_bce)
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

            for sch in schedulers:
                sch.step()

            global_step += 1
            running_loss += float(loss.detach().item())
            log_steps += 1

            if verbose and cfg.log_interval > 0 and global_step % cfg.log_interval == 0:
                print(
                    f"  [{name}] epoch={epoch}/{cfg.epochs} step={global_step:06d} | "
                    f"train_loss={running_loss / log_steps:.5f}"
                )
                running_loss = 0.0
                log_steps = 0

            if cfg.eval_every_steps > 0 and global_step % cfg.eval_every_steps == 0:
                stop_early = run_val_check()
                if stop_early:
                    break

        if stop_early:
            break
        if cfg.eval_every_steps == 0 or global_step % cfg.eval_every_steps != 0:
            stop_early = run_val_check()
            if stop_early:
                break

    train_seconds = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    flops_512 = estimate_dense_flops_per_batch(model, sample_batch, batch_size=512)
    test_m = evaluate_model(
        model,
        dataset.test,
        batch_size=cfg.batch_size * 2,
        device=device,
        use_amp=cfg.use_amp,
        preload_to_gpu=cfg.preload_to_gpu,
    )
    if best_val_metrics is None:
        raise RuntimeError("Validation did not execute during training.")

    return RunResult(
        name=name,
        dense_params=param_counts["dense"],
        sparse_params=param_counts["sparse"],
        flops_per_512=flops_512,
        best_step=best_step,
        train_seconds=train_seconds,
        val=best_val_metrics,
        test=test_m,
    )
