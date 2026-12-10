# RankMixer: Pure Modern PyTorch Reproduction on Criteo-45M

Academic reproduction of **RankMixer: Scaling Up Ranking Models in Industrial Recommenders** ([arXiv:2507.15551v3](https://arxiv.org/abs/2507.15551), ByteDance) implemented in pure modern PyTorch with **zero external runtime dependencies** beyond `torch` and the Python standard library.

## Key Design Choices

- **Zero External Dependencies**: Streaming Criteo-45M TSV preprocessing (`< 2 GB` peak host RAM), zero-copy `mmap` tensor loading (`torch.from_file`), exact tie-aware ROC-AUC / LogLoss, and `FLOPs/Batch(512)` profiling are implemented purely with Python stdlib + PyTorch.
- **Hardware-Aligned NVIDIA CUDA Implementation**:
  - Single fused `nn.Embedding` lookup across all 26 sparse Criteo fields with constant offsets (`CriteoFeatureEncoder`), ordered by cardinality for semantic locality.
  - Parameter-free, zero-FLOP **Multi-Head Token Mixing** (`H = T`, Section 3.3.1, Eq. 3–5).
  - Fused batched-GEMM **Per-Token FFN** (`torch.bmm`, Section 3.3.2, Eq. 6–9 & Section 4.6).
  - **DTSI + ReLU-Routed Sparse-MoE** (Section 3.4, Eq. 10–11) with dual routers (`h_train` dense / `h_infer` sparse) and adaptive $\ell_1$ sparsity control, alongside Vanilla Top-$k$ and Load-Balanced SMoE baselines.
  - Automatic `cuda` device selection (TF32 enabled, BF16/FP16 AMP, optional `--compile` and `--preload-to-gpu` for 40–80 GB GPUs, plus `--optimizer paper` for Section 4.1.3 `RMSprop + Adagrad`).

## Project Structure

```text
src/rankmixer/
├── config.py              # CriteoSchema, RankMixerConfig, TrainConfig
├── cli.py                 # Entry point (`rankmixer`)
├── data/
│   ├── criteo.py          # Streaming 2-pass Criteo-45M preprocessor & mmap loader
│   └── loader.py          # Pinned-memory streaming & GPU-preloaded batch iterator
├── models/
│   ├── embeddings.py      # Fused CriteoFeatureEncoder (13 dense + 26 sparse)
│   ├── rankmixer.py       # SemanticTokenizer, MultiHeadTokenMixing, PerTokenFFN, RankMixer
│   ├── moe.py             # DTSISparseMoEFFN & VanillaSparseMoEFFN
│   └── baselines.py       # DLRM-MLP, DCNv2, AutoInt
├── engine/
│   ├── metrics.py         # Pure PyTorch tie-aware AUC, LogLoss, Params & FLOPs/512
│   └── trainer.py         # NVIDIA CUDA training & evaluation engine
└── benchmarks/
    └── suites.py          # Table 1 (main), Table 2&3 (ablation), Fig. 2 (scaling), Fig. 3&4 (smoe)
tests/
└── test_rankmixer.py
```

## Usage (NVIDIA GPU)

### 1. Run Unit Tests & Local Smoke Test

```bash
uv run python -m unittest discover -s tests -v
uv run rankmixer --suite main --synthetic-rows 20000 --cache-dir data/criteo_syn --epochs 2 --batch-size 1024
```

### 2. Full Criteo-45M Academic Benchmarks

Preprocess an existing `train.txt` (or pass `--download` once to fetch `dac.tar.gz`, ~4.5 GB):

```bash
# Table 1: SOTA Comparison (DLRM-MLP, DCNv2, AutoInt, RankMixer-Dense, RankMixer-DTSI-SMoE)
uv run rankmixer --suite main --raw-file /path/to/criteo/train.txt --cache-dir data/criteo_bin \
  --epochs 1 --batch-size 4096 --compile

# Table 2 & 3: Component & Routing Ablations
uv run rankmixer --suite ablation --cache-dir data/criteo_bin --epochs 1 --batch-size 4096 --compile

# Figure 2: Scaling Law (Small -> Base -> Large -> RankMixer-100M)
uv run rankmixer --suite scaling --cache-dir data/criteo_bin --epochs 1 --batch-size 4096 --compile

# Figure 3 & 4: Sparse-MoE Sparsity Sweep & Per-Token Activation Diversity
uv run rankmixer --suite smoe --cache-dir data/criteo_bin --epochs 1 --batch-size 4096 --compile

# Run all 4 suites on A100/H100 (preloading ~7.5 GB dataset directly into VRAM)
uv run rankmixer --suite all --cache-dir data/criteo_bin \
  --epochs 1 --batch-size 4096 --compile --preload-to-gpu --output-json results/criteo_all.json
```

> Use `--optimizer paper --dense-lr 1e-3 --sparse-lr 1e-2` to switch from `AdamW` to Section 4.1.3's `RMSprop (dense) + Adagrad (sparse)` split.
