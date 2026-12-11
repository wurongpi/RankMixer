"""Typed configuration dataclasses for RankMixer on Criteo-45M."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


MixingMode = Literal[
    "token_mixing",  # Paper default: Parameter-free Multi-Head Token Mixing (Eq. 3-5)
    "none",  # Table 2 ablation: w/o multi-head token mixing
    "all_concat_mlp",  # Table 3 ablation: All-Concat-MLP
    "all_share",  # Table 3 ablation: All-Share
    "self_attention",  # Table 3 ablation: Self-Attention
]

FFNMode = Literal[
    "per_token",  # Paper default: Fused Dense Per-Token FFN (Eq. 6-9)
    "shared",  # Table 2 ablation: Per-token FFN -> shared FFN
    "dtsi_smoe",  # Section 3.4: DTSI + ReLU Routing Sparse-MoE (Eq. 10-11)
    "vanilla_smoe",  # Figure 3 baseline: Vanilla Top-k Softmax Sparse-MoE
    "balanced_smoe",  # Figure 3 baseline: Vanilla Top-k SMoE + Load-Balance Loss
]

OptimizerMode = Literal["adamw", "paper"]


@dataclass(frozen=True, slots=True)
class CriteoSchema:
    """Dataset metadata for Criteo Display Advertising Challenge (13 dense + 26 sparse)."""

    num_dense_fields: int
    vocab_sizes: tuple[int, ...]  # Length 26; index 0 is reserved for <OOV>/<MISSING>
    train_rows: int
    val_rows: int
    test_rows: int

    @property
    def num_sparse_fields(self) -> int:
        return len(self.vocab_sizes)

    @property
    def total_fields(self) -> int:
        return self.num_dense_fields + self.num_sparse_fields


@dataclass(slots=True)
class RankMixerConfig:
    """Architecture configuration for RankMixer and its paper ablations."""

    # Embedding space (Section 3.2)
    embed_dim: int = 16  # Unified per-field embedding dimension for all 39 fields

    # Core scaling axes (Section 3.5)
    num_tokens: int = 16  # T (paper sets H = T; e.g., T=16 for 100M, T=32 for 1B)
    d_model: int = 256  # D (must be divisible by num_tokens)
    num_layers: int = 2  # L (paper uses L=2 for both 100M and 1B)
    ffn_expansion: float = 2.0  # k (hidden dim = int(k * D))
    dropout: float = 0.0  # Criteo 1-epoch training typically uses 0.0-0.1

    # Architectural ablation switches (Tables 2 & 3)
    mixing_mode: MixingMode = "token_mixing"
    ffn_mode: FFNMode = "per_token"
    use_skip: bool = True
    use_layernorm: bool = True

    # Sparse-MoE hyperparameters (Section 3.4)
    num_experts: int = 4  # N_e experts per token
    expert_expansion: float = 1.0  # Per-expert hidden dim = int(expert_expansion * D)
    target_sparsity: float = 0.5  # Target active expert fraction s in (0, 1]
    moe_l1_lambda: float = 1e-4  # Initial adaptive L1 coefficient lambda
    moe_l1_adapt_rate: float = 1.005  # Multiplicative step for adaptive lambda (ReMoE)
    moe_lb_weight: float = 1e-2  # Switch load-balance weight for balanced_smoe

    def __post_init__(self) -> None:
        if self.d_model % self.num_tokens != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_tokens ({self.num_tokens}) "
                "because Multi-Head Token Mixing enforces H = T."
            )
        if not (0.0 < self.target_sparsity <= 1.0):
            raise ValueError(f"target_sparsity must be in (0, 1], got {self.target_sparsity}")


@dataclass(slots=True)
class TrainConfig:
    """Training, optimization, and NVIDIA CUDA runtime configuration."""

    batch_size: int = 4096
    epochs: int = 1  # Standard 1-epoch CTR protocol on Criteo-45M
    dense_lr: float = 1e-3
    sparse_lr: float = 1e-3
    weight_decay: float = 1e-5
    optimizer: OptimizerMode = "adamw"  # "paper" = RMSprop(dense) + Adagrad(sparse)
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"  # "auto" selects CUDA when available, else CPU
    use_amp: bool = True  # BF16/FP16 autocast on NVIDIA CUDA
    compile_model: bool = False  # Optional torch.compile on CUDA
    preload_to_gpu: bool = False  # True on 40-80GB A100/H100 for zero host->device IO
    log_interval: int = 500  # Steps between training progress logs
    eval_every_steps: int = 0  # Optional mid-epoch validation interval (0 = end of epoch)
    early_stop_patience: int = 2
