"""Academic benchmark suite reproducing RankMixer (arXiv:2507.15551v3).

Suites:
  - main:     Table 1 SOTA comparison (DLRM-MLP, DCNv2, AutoInt, RankMixer-Dense, RankMixer-DTSI-SMoE)
  - ablation: Table 2 (component ablations) & Table 3 (token-to-FFN routing strategies)
  - scaling:  Figure 2 Scaling Law sweep across (D, T, L)
  - smoe:     Figure 3 & 4 Sparse-MoE sparsity sweep (DTSI+ReLU vs Vanilla Top-k vs Load-Balanced)
  - all:      Runs all four suites sequentially and exports results.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rankmixer.baselines import AutoInt, DCNv2, DLRMMLP
from rankmixer.config import RankMixerConfig, TrainConfig
from rankmixer.data import ML1MDataset, load_or_prepare_ml1m
from rankmixer.modules import RankMixer
from rankmixer.train import RunResult, resolve_device, train_and_evaluate


def _fmt_num(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def _fmt_flops(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}G"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    return f"{n / 1e3:.1f}K"


def print_results_table(title: str, results: list[RunResult], ref_name: str | None = None) -> None:
    print(f"\n{'=' * 96}\n{title}\n{'=' * 96}")
    ref = next((r for r in results if r.name == ref_name), None) if ref_name else None

    header = (
        f"{'Model':<28} | {'Like AUC':>8} | {'ΔAUC':>7} | {'Like UAUC':>9} | "
        f"{'Strong AUC':>10} | {'DenseP':>7} | {'FLOPs/512':>9} | {'ActExp':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        delta = f"{(r.test.like_auc - ref.test.like_auc) * 100:+.2f}%" if ref is not None else "   —   "
        print(
            f"{r.name:<28} | {r.test.like_auc:>8.4f} | {delta:>7} | {r.test.like_uauc:>9.4f} | "
            f"{r.test.strong_like_auc:>10.4f} | {_fmt_num(r.dense_params):>7} | "
            f"{_fmt_flops(r.flops_per_512):>9} | {r.test.active_expert_ratio:>6.2f}"
        )


def run_main_suite(dataset: ML1MDataset, train_cfg: TrainConfig, compile_model: bool) -> list[RunResult]:
    meta = dataset.meta
    models = [
        ("DLRM-MLP", DLRMMLP(meta, hidden_dims=(512, 256, 128))),
        ("DCNv2", DCNv2(meta, cross_layers=3, low_rank=64, deep_dims=(512, 256))),
        ("AutoInt", AutoInt(meta, d_model=64, num_layers=3, num_heads=4)),
        (
            "RankMixer-Dense",
            RankMixer(meta, RankMixerConfig(num_tokens=8, d_model=128, num_layers=2, ffn_expansion=2.0)),
        ),
        (
            "RankMixer-DTSI-SMoE",
            RankMixer(
                meta,
                RankMixerConfig(
                    num_tokens=8,
                    d_model=128,
                    num_layers=2,
                    ffn_mode="dtsi_smoe",
                    num_experts=4,
                    expert_expansion=1.0,
                    target_sparsity=0.5,
                ),
            ),
        ),
    ]
    results = [
        train_and_evaluate(name, m, dataset, train_cfg, compile_model=compile_model)
        for name, m in models
    ]
    print_results_table("Table 1 Reproduction: SOTA Comparison on MovieLens-1M", results, ref_name="DLRM-MLP")
    return results


def run_ablation_suite(dataset: ML1MDataset, train_cfg: TrainConfig, compile_model: bool) -> list[RunResult]:
    meta = dataset.meta
    base_kwargs = dict(num_tokens=8, d_model=128, num_layers=2, ffn_expansion=2.0)
    configs = [
        ("RankMixer (Full)", RankMixerConfig(**base_kwargs)),
        ("w/o skip connections", RankMixerConfig(**base_kwargs, use_skip=False)),
        ("w/o token mixing", RankMixerConfig(**base_kwargs, mixing_mode="none")),
        ("w/o layer norm", RankMixerConfig(**base_kwargs, use_layernorm=False)),
        ("PFFN -> Shared FFN", RankMixerConfig(**base_kwargs, ffn_mode="shared")),
        ("Routing: All-Concat-MLP", RankMixerConfig(**base_kwargs, mixing_mode="all_concat_mlp")),
        ("Routing: All-Share", RankMixerConfig(**base_kwargs, mixing_mode="all_share")),
        ("Routing: Self-Attention", RankMixerConfig(**base_kwargs, mixing_mode="self_attention")),
    ]
    results = [
        train_and_evaluate(name, RankMixer(meta, cfg), dataset, train_cfg, compile_model=compile_model)
        for name, cfg in configs
    ]
    print_results_table(
        "Table 2 & 3 Reproduction: Component & Routing Ablations", results, ref_name="RankMixer (Full)"
    )
    return results


def run_scaling_suite(dataset: ML1MDataset, train_cfg: TrainConfig, compile_model: bool) -> list[RunResult]:
    meta = dataset.meta
    configs = [
        ("RM-Small (T=4,D=64,L=2)", RankMixerConfig(num_tokens=4, d_model=64, num_layers=2, ffn_expansion=2.0)),
        ("RM-Base (T=8,D=128,L=2)", RankMixerConfig(num_tokens=8, d_model=128, num_layers=2, ffn_expansion=2.0)),
        ("RM-Large (T=16,D=256,L=2)", RankMixerConfig(num_tokens=16, d_model=256, num_layers=2, ffn_expansion=2.0)),
        ("RM-XL (T=16,D=512,L=2)", RankMixerConfig(num_tokens=16, d_model=512, num_layers=2, ffn_expansion=2.0)),
    ]
    results = [
        train_and_evaluate(name, RankMixer(meta, cfg), dataset, train_cfg, compile_model=compile_model)
        for name, cfg in configs
    ]
    print_results_table(
        "Figure 2 Reproduction: RankMixer Scaling Law (T, D, L)", results, ref_name="RM-Small (T=4,D=64,L=2)"
    )
    return results


def run_smoe_suite(dataset: ML1MDataset, train_cfg: TrainConfig, compile_model: bool) -> list[RunResult]:
    meta = dataset.meta
    results: list[RunResult] = []
    for sparsity in (1.0, 0.5, 0.25):
        for mode, label in (
            ("dtsi_smoe", "DTSI+ReLU-SMoE"),
            ("balanced_smoe", "Balanced-SMoE"),
            ("vanilla_smoe", "Vanilla-SMoE"),
        ):
            name = f"{label} (s={sparsity:.2f})"
            cfg = RankMixerConfig(
                num_tokens=8,
                d_model=128,
                num_layers=2,
                ffn_mode=mode,
                num_experts=4,
                expert_expansion=1.0,
                target_sparsity=sparsity,
            )
            res = train_and_evaluate(name, RankMixer(meta, cfg), dataset, train_cfg, compile_model=compile_model)
            results.append(res)
            if mode == "dtsi_smoe" and res.test.token_active_ratios is not None:
                for layer_idx, ratios in enumerate(res.test.token_active_ratios, start=1):
                    r_str = ", ".join(f"{x:.2f}" for x in ratios)
                    print(f"    [Fig.4 Token Active Ratios | {name} | Layer {layer_idx}]: [{r_str}]")

    print_results_table("Figure 3 Reproduction: Sparse-MoE Sparsity vs AUC", results)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RankMixer (arXiv:2507.15551v3) Pure PyTorch Reproduction")
    p.add_argument("--suite", choices=["main", "ablation", "scaling", "smoe", "all"], default="main")
    p.add_argument("--data-dir", type=str, default="data/ml-1m")
    p.add_argument("--max-seq-len", type=int, default=20)
    p.add_argument("--max-users", type=int, default=None, help="Optional user cap for quick smoke tests")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--dense-lr", type=float, default=1.5e-3)
    p.add_argument("--sparse-lr", type=float, default=2.0e-3)
    p.add_argument("--optimizer", choices=["adamw", "paper"], default="adamw")
    p.add_argument("--device", type=str, default="auto", help="'auto' prefers CUDA then CPU")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP (bf16/fp16)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default=None, help="Optional path to save JSON results")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    dev = resolve_device(args.device)
    print(f"[RankMixer] Running suite='{args.suite}' on device={dev} (CUDA available: {dev.type == 'cuda'})")

    dataset = load_or_prepare_ml1m(
        data_dir=args.data_dir,
        max_seq_len=args.max_seq_len,
        max_users=args.max_users,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        dense_lr=args.dense_lr,
        sparse_lr=args.sparse_lr,
        optimizer=args.optimizer,
        device=args.device,
        use_amp=args.amp,
        seed=args.seed,
        data_dir=args.data_dir,
    )

    all_results: dict[str, list[dict]] = {}
    suites = ["main", "ablation", "scaling", "smoe"] if args.suite == "all" else [args.suite]

    for s in suites:
        if s == "main":
            res = run_main_suite(dataset, train_cfg, compile_model=args.compile)
        elif s == "ablation":
            res = run_ablation_suite(dataset, train_cfg, compile_model=args.compile)
        elif s == "scaling":
            res = run_scaling_suite(dataset, train_cfg, compile_model=args.compile)
        else:
            res = run_smoe_suite(dataset, train_cfg, compile_model=args.compile)
        all_results[s] = [asdict(r) for r in res]

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\n[RankMixer] Saved full results -> {out_path}")


if __name__ == "__main__":
    main()
