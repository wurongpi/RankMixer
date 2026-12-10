"""Configuration dataclasses for RankMixer academic reproduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


MixingMode = Literal[
    "token_mixing",     # Paper default: Multi-Head Token Mixing (Eq. 3-5)
    "none",             # Ablation Table 2: w/o multi-head token mixing
    "all_concat_mlp",   # Ablation Table 3: All-Concat-MLP
    "all_share",        # Ablation Table 3: All-Share
    "self_attention",   # Ablation Table 3: Self-Attention
]

FFNMode = Literal[
    "per_token",        # Paper default: Dense Per-Token FFN (Eq. 6-9)
    "shared",           # Ablation Table 2: Per-token FFN -> shared FFN
    "dtsi_smoe",        # Paper Section 3.4: DTSI + ReLU Routing Sparse-MoE (Eq. 10-11)
    "vanilla_smoe",     # Figure 3 baseline: Vanilla Top-k Softmax Sparse-MoE
    "balanced_smoe",    # Figure 3 baseline: Vanilla Top-k SMoE + Load-Balance Loss
]


@dataclass(slots=True)
class DatasetMeta:
    """Vocabulary sizes and feature layout for heterogeneous tabular + sequence data."""

    # User features
    num_users: int
    num_genders: int
    num_ages: int
    num_occupations: int
    num_zips: int
    num_user_act_buckets: int
    num_user_rating_buckets: int

    # Candidate / Item features
    num_items: int
    num_decades: int
    num_genres: int  # includes 0 as padding/unknown
    num_item_pop_buckets: int

    # Context / Cross features
    num_hours: int
    num_weekdays: int
    num_overlap_buckets: int
    num_hist_len_buckets: int
    num_recency_buckets: int

    max_seq_len: int = 20
    task_names: tuple[str, ...] = ("like", "strong_like")


@dataclass(slots=True)
class RankMixerConfig:
    """Architecture configuration for RankMixer and its ablations."""

    # Core scaling axes (Section 3.5)
    num_tokens: int = 8              # T (paper sets H = T)
    d_model: int = 128               # D (must be divisible by num_tokens)
    num_layers: int = 2              # L
    ffn_expansion: float = 2.0       # k (hidden dim = int(k * D))
    dropout: float = 0.1

    # Embedding dimensions (diverse dimensions across feature groups, Section 3.2)
    id_emb_dim: int = 32
    cat_emb_dim: int = 16
    ctx_emb_dim: int = 8

    # Architectural ablation switches (Tables 2 & 3)
    mixing_mode: MixingMode = "token_mixing"
    ffn_mode: FFNMode = "per_token"
    use_skip: bool = True
    use_layernorm: bool = True

    # Sparse-MoE hyperparameters (Section 3.4)
    num_experts: int = 4             # N_e experts per token
    expert_expansion: float = 0.5    # Each expert hidden dim = int(expert_expansion * D)
    target_sparsity: float = 0.5     # Target active expert ratio s in (0, 1]
    moe_l1_lambda: float = 5e-4      # Initial adaptive L1 coefficient lambda
    moe_l1_adapt_rate: float = 1.02  # Multiplicative step for adaptive lambda (ReMoE)
    moe_lb_weight: float = 1e-2      # Load-balance loss weight for balanced_smoe

    def __post_init__(self) -> None:
        if self.d_model % self.num_tokens != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_tokens ({self.num_tokens}) "
                "because Multi-Head Token Mixing sets H = T."
            )
        if not (0.0 < self.target_sparsity <= 1.0):
            raise ValueError(f"target_sparsity must be in (0, 1], got {self.target_sparsity}")


@dataclass(slots=True)
class TrainConfig:
    """Training and evaluation hyperparameters."""

    batch_size: int = 1024
    epochs: int = 8
    dense_lr: float = 1.5e-3
    sparse_lr: float = 2.0e-3
    weight_decay: float = 1e-4
    optimizer: Literal["adamw", "paper"] = "adamw"  # "paper" = RMSprop(dense) + Adagrad(sparse)
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "auto"
    use_amp: bool = False
    early_stop_patience: int = 3
    data_dir: str = "data/ml-1m"
    extra_tags: dict[str, str] = field(default_factory=dict)
