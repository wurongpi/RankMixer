"""Training engine, evaluation metrics, and efficiency profilers."""

from rankmixer.engine.metrics import (
    binary_auc,
    binary_logloss,
    count_parameters,
    estimate_dense_flops_per_batch,
)
from rankmixer.engine.trainer import (
    EvalMetrics,
    RunResult,
    evaluate_model,
    resolve_device,
    train_and_evaluate,
)


__all__ = [
    "EvalMetrics",
    "RunResult",
    "binary_auc",
    "binary_logloss",
    "count_parameters",
    "estimate_dense_flops_per_batch",
    "evaluate_model",
    "resolve_device",
    "train_and_evaluate",
]
