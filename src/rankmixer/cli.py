"""Command-line interface for RankMixer Criteo-45M academic benchmarks."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from rankmixer.benchmarks.suites import (
    run_ablation_suite,
    run_main_suite,
    run_scaling_suite,
    run_smoe_suite,
)
from rankmixer.config import TrainConfig
from rankmixer.data.criteo import (
    CriteoDataset,
    build_synthetic_criteo,
    download_criteo_dac,
    load_criteo_dataset,
    preprocess_criteo_tsv,
)
from rankmixer.engine.trainer import resolve_device


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rankmixer",
        description="RankMixer (arXiv:2507.15551v3) Pure PyTorch Reproduction on Criteo-45M",
    )
    p.add_argument(
        "--suite", choices=["main", "ablation", "scaling", "smoe", "all"], default="main"
    )

    # Data source options
    data_grp = p.add_argument_group("Criteo-45M Data")
    data_grp.add_argument(
        "--cache-dir", type=str, default="data/criteo_bin", help="Preprocessed binary cache dir"
    )
    data_grp.add_argument("--raw-file", type=str, default=None, help="Path to Criteo train.txt TSV")
    data_grp.add_argument(
        "--download", action="store_true", help="Download official Criteo dac.tar.gz (~4.5 GB)"
    )
    data_grp.add_argument(
        "--min-freq", type=int, default=10, help="Categorical frequency threshold on train split"
    )
    data_grp.add_argument(
        "--hash-buckets", type=int, default=0, help="If >0, use single-pass hashing per field"
    )
    data_grp.add_argument(
        "--max-rows", type=int, default=None, help="Optional row cap when preprocessing train.txt"
    )
    data_grp.add_argument(
        "--synthetic-rows",
        type=int,
        default=0,
        help="If >0, generate synthetic Criteo-schema data for smoke testing",
    )

    # Model & training options
    train_grp = p.add_argument_group("Training & Hardware")
    train_grp.add_argument("--embed-dim", type=int, default=16)
    train_grp.add_argument("--epochs", type=int, default=1)
    train_grp.add_argument("--batch-size", type=int, default=4096)
    train_grp.add_argument("--dense-lr", type=float, default=1e-3)
    train_grp.add_argument("--sparse-lr", type=float, default=1e-3)
    train_grp.add_argument("--weight-decay", type=float, default=1e-5)
    train_grp.add_argument("--optimizer", choices=["adamw", "paper"], default="adamw")
    train_grp.add_argument(
        "--device", type=str, default="auto", help="'auto' prefers CUDA then CPU"
    )
    train_grp.add_argument("--no-amp", action="store_true", help="Disable CUDA BF16/FP16 autocast")
    train_grp.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    train_grp.add_argument(
        "--preload-to-gpu", action="store_true", help="Preload dataset into VRAM (40-80GB GPUs)"
    )
    train_grp.add_argument("--log-interval", type=int, default=500)
    train_grp.add_argument("--eval-every-steps", type=int, default=0)
    train_grp.add_argument("--seed", type=int, default=42)
    train_grp.add_argument("--output-json", type=str, default=None, help="Export full results JSON")
    return p


def _prepare_dataset(args: argparse.Namespace) -> CriteoDataset:
    cache_dir = Path(args.cache_dir)
    if args.synthetic_rows > 0:
        return build_synthetic_criteo(cache_dir, num_rows=args.synthetic_rows, seed=args.seed)

    if not (cache_dir / "meta.json").exists():
        raw_path: Path | None = Path(args.raw_file) if args.raw_file else None
        if raw_path is None and args.download:
            raw_path = download_criteo_dac(cache_dir.parent / "criteo_raw")
        if raw_path is None:
            raise SystemExit(
                f"No preprocessed Criteo cache found at '{cache_dir}'.\n"
                "Provide one of:\n"
                "  --raw-file /path/to/train.txt   (preprocess existing Criteo-45M TSV)\n"
                "  --download                      (download official dac.tar.gz ~4.5 GB)\n"
                "  --synthetic-rows 50000          (run local smoke test on Criteo schema)"
            )
        preprocess_criteo_tsv(
            raw_file=raw_path,
            cache_dir=cache_dir,
            min_freq=args.min_freq,
            hash_buckets=args.hash_buckets,
            max_rows=args.max_rows,
        )
    return load_criteo_dataset(cache_dir)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    dev = resolve_device(args.device)
    print(f"[RankMixer] Suite='{args.suite}' | device={dev} | CUDA={dev.type == 'cuda'}")

    dataset = _prepare_dataset(args)
    print(
        f"[RankMixer] Criteo ready | train={dataset.schema.train_rows:,} | "
        f"val={dataset.schema.val_rows:,} | test={dataset.schema.test_rows:,} | "
        f"total_vocab={sum(dataset.schema.vocab_sizes):,}"
    )

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        dense_lr=args.dense_lr,
        sparse_lr=args.sparse_lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        seed=args.seed,
        device=args.device,
        use_amp=not args.no_amp,
        compile_model=args.compile,
        preload_to_gpu=args.preload_to_gpu,
        log_interval=args.log_interval,
        eval_every_steps=args.eval_every_steps,
    )

    suites = ["main", "ablation", "scaling", "smoe"] if args.suite == "all" else [args.suite]
    all_results: dict[str, list[dict]] = {}

    for suite_name in suites:
        if suite_name == "main":
            res = run_main_suite(dataset, train_cfg, embed_dim=args.embed_dim)
        elif suite_name == "ablation":
            res = run_ablation_suite(dataset, train_cfg, embed_dim=args.embed_dim)
        elif suite_name == "scaling":
            res = run_scaling_suite(dataset, train_cfg, embed_dim=args.embed_dim)
        else:
            res = run_smoe_suite(dataset, train_cfg, embed_dim=args.embed_dim)
        all_results[suite_name] = [asdict(r) for r in res]

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\n[RankMixer] Exported results -> {out_path}")


if __name__ == "__main__":
    main()
