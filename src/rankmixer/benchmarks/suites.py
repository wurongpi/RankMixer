"""Four academic reproduction suites for RankMixer (arXiv:2507.15551v3) on Criteo-45M.

1. ``main``:     Table 1 SOTA comparison (DLRM-MLP, DCNv2, AutoInt, RankMixer-Dense, RankMixer-DTSI-SMoE)
2. ``ablation``: Table 2 (component ablations) & Table 3 (token-to-FFN routing strategies)
3. ``scaling``:  Figure 2 Scaling Law sweep across (T, D, L) up to ~100M dense params
4. ``smoe``:     Figure 3 & 4 Sparse-MoE sparsity sweep & per-token activation diversity
"""

from __future__ import annotations

from rankmixer.config import RankMixerConfig, TrainConfig
from rankmixer.data.criteo import CriteoDataset
from rankmixer.engine.trainer import RunResult, train_and_evaluate
from rankmixer.models.baselines import DLRMMLP, AutoInt, DCNv2
from rankmixer.models.rankmixer import RankMixer


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _fmt_flops(n: int) -> str:
    if n >= 1_000_000_000_000:
        return f"{n / 1e12:.2f}T"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}G"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    return f"{n / 1e3:.1f}K"


def print_results_table(title: str, results: list[RunResult], ref_name: str | None = None) -> None:
    print(f"\n{'=' * 102}\n{title}\n{'=' * 102}")
    ref = next((r for r in results if r.name == ref_name), None) if ref_name else None

    header = (
        f"{'Model':<28} | {'Test AUC':>8} | {'ΔAUC':>8} | {'LogLoss':>8} | "
        f"{'DenseP':>7} | {'FLOPs/512':>9} | {'ActExp':>6} | {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        delta = f"{(r.test.auc - ref.test.auc) * 100:+.3f}%" if ref is not None else "    —   "
        print(
            f"{r.name:<28} | {r.test.auc:>8.5f} | {delta:>8} | {r.test.logloss:>8.5f} | "
            f"{_fmt_params(r.dense_params):>7} | {_fmt_flops(r.flops_per_512):>9} | "
            f"{r.test.active_expert_ratio:>6.2f} | {r.train_seconds:>7.1f}"
        )


def run_main_suite(
    dataset: CriteoDataset, train_cfg: TrainConfig, embed_dim: int = 16
) -> list[RunResult]:
    schema = dataset.schema
    models = [
        ("DLRM-MLP", DLRMMLP(schema, embed_dim=embed_dim, hidden_dims=(1024, 512, 256))),
        (
            "DCNv2",
            DCNv2(
                schema, embed_dim=embed_dim, cross_layers=3, low_rank=64, deep_dims=(1024, 512, 256)
            ),
        ),
        ("AutoInt", AutoInt(schema, embed_dim=embed_dim, d_model=64, num_layers=3, num_heads=4)),
        (
            "RankMixer-Dense",
            RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=embed_dim,
                    num_tokens=16,
                    d_model=256,
                    num_layers=2,
                    ffn_expansion=2.0,
                ),
            ),
        ),
        (
            "RankMixer-DTSI-SMoE",
            RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=embed_dim,
                    num_tokens=16,
                    d_model=256,
                    num_layers=2,
                    ffn_mode="dtsi_smoe",
                    num_experts=4,
                    expert_expansion=1.0,
                    target_sparsity=0.5,
                ),
            ),
        ),
    ]
    results = [train_and_evaluate(name, model, dataset, train_cfg) for name, model in models]
    print_results_table(
        "Table 1 Reproduction: SOTA Comparison on Criteo-45M", results, ref_name="DLRM-MLP"
    )
    return results


def run_ablation_suite(
    dataset: CriteoDataset, train_cfg: TrainConfig, embed_dim: int = 16
) -> list[RunResult]:
    schema = dataset.schema
    base = dict(embed_dim=embed_dim, num_tokens=16, d_model=256, num_layers=2, ffn_expansion=2.0)
    configs = [
        ("RankMixer (Full)", RankMixerConfig(**base)),
        ("w/o skip connections", RankMixerConfig(**base, use_skip=False)),
        ("w/o token mixing", RankMixerConfig(**base, mixing_mode="none")),
        ("w/o layer norm", RankMixerConfig(**base, use_layernorm=False)),
        ("PFFN -> Shared FFN", RankMixerConfig(**base, ffn_mode="shared")),
        ("Routing: All-Concat-MLP", RankMixerConfig(**base, mixing_mode="all_concat_mlp")),
        ("Routing: All-Share", RankMixerConfig(**base, mixing_mode="all_share")),
        ("Routing: Self-Attention", RankMixerConfig(**base, mixing_mode="self_attention")),
    ]
    results = [
        train_and_evaluate(name, RankMixer(schema, cfg), dataset, train_cfg)
        for name, cfg in configs
    ]
    print_results_table(
        "Table 2 & 3 Reproduction: Component & Routing Ablations",
        results,
        ref_name="RankMixer (Full)",
    )
    return results


def run_scaling_suite(
    dataset: CriteoDataset, train_cfg: TrainConfig, embed_dim: int = 16
) -> list[RunResult]:
    import dataclasses
    import math

    schema = dataset.schema
    # Mirrors Section 4.3 scaling up to paper's RankMixer-100M shape (T=16, D=768, L=2).
    # Apply width-aware dense LR scaling (1 / sqrt(D / 256)) and light dropout on wider models
    # to prevent 1-epoch overshooting on Criteo-45M.
    configs = [
        (
            "RM-Small (T=8,D=128,L=2)",
            RankMixerConfig(
                embed_dim=embed_dim, num_tokens=8, d_model=128, num_layers=2, ffn_expansion=2.0
            ),
        ),
        (
            "RM-Base (T=16,D=256,L=2)",
            RankMixerConfig(
                embed_dim=embed_dim, num_tokens=16, d_model=256, num_layers=2, ffn_expansion=2.0
            ),
        ),
        (
            "RM-Large (T=16,D=512,L=2)",
            RankMixerConfig(
                embed_dim=embed_dim,
                num_tokens=16,
                d_model=512,
                num_layers=2,
                ffn_expansion=2.0,
                dropout=0.1,
            ),
        ),
        (
            "RM-100M (T=16,D=768,L=2)",
            RankMixerConfig(
                embed_dim=embed_dim,
                num_tokens=16,
                d_model=768,
                num_layers=2,
                ffn_expansion=2.5,
                dropout=0.1,
            ),
        ),
    ]
    results: list[RunResult] = []
    for name, cfg in configs:
        width_scale = math.sqrt(256.0 / max(256, cfg.d_model))
        run_cfg = dataclasses.replace(train_cfg, dense_lr=train_cfg.dense_lr * width_scale)
        results.append(train_and_evaluate(name, RankMixer(schema, cfg), dataset, run_cfg))
    print_results_table(
        "Figure 2 Reproduction: RankMixer Scaling Law on Criteo-45M",
        results,
        ref_name="RM-Small (T=8,D=128,L=2)",
    )
    return results


def run_smoe_suite(
    dataset: CriteoDataset, train_cfg: TrainConfig, embed_dim: int = 16
) -> list[RunResult]:
    schema = dataset.schema
    results: list[RunResult] = []
    for sparsity in (1.0, 0.5, 0.25):
        for mode, label in (
            ("dtsi_smoe", "DTSI+ReLU-SMoE"),
            ("balanced_smoe", "Balanced-SMoE"),
            ("vanilla_smoe", "Vanilla-SMoE"),
        ):
            name = f"{label} (s={sparsity:.2f})"
            cfg = RankMixerConfig(
                embed_dim=embed_dim,
                num_tokens=16,
                d_model=256,
                num_layers=2,
                ffn_mode=mode,
                num_experts=4,
                expert_expansion=1.0,
                target_sparsity=sparsity,
            )
            res = train_and_evaluate(name, RankMixer(schema, cfg), dataset, train_cfg)
            results.append(res)
            if mode == "dtsi_smoe" and res.test.token_active_ratios is not None:
                for layer_idx, ratios in enumerate(res.test.token_active_ratios, start=1):
                    r_str = ", ".join(f"{x:.2f}" for x in ratios)
                    print(
                        f"    [Fig.4 Token Active Ratios | {name} | Layer {layer_idx}]: [{r_str}]"
                    )

    print_results_table("Figure 3 Reproduction: Sparse-MoE Sparsity vs AUC", results)
    return results
