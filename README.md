# RankMixer: Pure Modern PyTorch Academic Reproduction

Pure modern PyTorch reproduction of **RankMixer: Scaling Up Ranking Models in Industrial Recommenders** ([arXiv:2507.15551v3](https://arxiv.org/abs/2507.15551), ByteDance) with **zero external dependencies** beyond `torch` and the Python standard library.

## Highlights

- **Zero External Dependencies**: Only `torch` is required. Dataset downloading/parsing, causal sequence feature construction, exact tie-aware **AUC / UAUC / LogLoss**, and **FLOPs/Batch(512)** profiling are implemented in pure Python + PyTorch.
- **Faithful Paper Implementation**:
  - **Semantic Feature Tokenization** (Section 3.2, Eq. 2): Encodes 4 heterogeneous feature groups (User Profiles, Candidate Items, DIN Target-Attention Sequences, Context & Cross features) and projects semantic chunks via fused `torch.bmm`.
  - **Parameter-Free Multi-Head Token Mixing** (Section 3.3.1, Eq. 3–5): Zero-parameter, zero-FLOP subspace head transposition (`H = T`).
  - **Hardware-Aligned Fused Per-Token FFN** (Section 3.3.2, Eq. 6–9 & Section 4.6): Fuses all `T` independent token FFNs into single batched GEMM kernels (`torch.bmm`) for high GPU MFU.
  - **DTSI + ReLU-Routed Sparse-MoE** (Section 3.4, Eq. 10–11): Dual routers (`h_train` dense + `h_infer` sparse) with ReLU gating and adaptive $\ell_1$ sparsity regularization, alongside Vanilla Top-k and Load-Balanced SMoE baselines.
- **NVIDIA CUDA First**: Automatic `cuda` device selection (no MPS), TF32 matmul enabled, GPU dataset preloading, optional `--amp` (BF16/FP16) and `--compile` (`torch.compile`), and optional `--optimizer paper` (`RMSprop` for dense + `Adagrad` for sparse, Section 4.1.3).

## Dataset

Automatically downloads and caches **MovieLens-1M** (1,000,209 interactions, 6,040 users, 3,706 movies) with a **strict per-user chronological 80 / 10 / 10 split** (zero future leakage) and two ranking objectives (`like`: `rating >= 4`, `strong_like`: `rating == 5`) for both **AUC** and **UAUC** evaluation.

## Quick Start (NVIDIA GPU)

```bash
# 1. Verify all modules, math invariants, gradients, and FLOPs profiler
uv run python -m unittest discover -s tests -v

# 2. Table 1: SOTA Comparison (DLRM-MLP, DCNv2, AutoInt, RankMixer-Dense, RankMixer-DTSI-SMoE)
uv run rankmixer --suite main --amp --compile --epochs 10 --batch-size 2048

# 3. Table 2 & 3: Component & Routing Ablations
uv run rankmixer --suite ablation --amp --compile --epochs 10 --batch-size 2048

# 4. Figure 2: Scaling Law Sweep (Small -> Base -> Large -> XL)
uv run rankmixer --suite scaling --amp --compile --epochs 10 --batch-size 2048

# 5. Figure 3 & 4: Sparse-MoE Sparsity Sweep & Per-Token Activation Diversity
uv run rankmixer --suite smoe --amp --compile --epochs 10 --batch-size 2048

# 6. Run all 4 suites and export JSON report
uv run rankmixer --suite all --amp --compile --epochs 10 --batch-size 2048 --output-json results/ml1m_all.json
```

## Project Structure

```text
src/rankmixer/
├── config.py       # Typed dataclasses for DatasetMeta, RankMixerConfig, TrainConfig
├── data.py         # Pure stdlib + PyTorch MovieLens-1M pipeline (4 semantic groups, causal seq)
├── metrics.py      # Exact vectorized AUC, UAUC, LogLoss, Dense/Sparse params, FLOPs/512
├── modules.py      # SemanticTokenizer, MultiHeadTokenMixing, PerTokenFFN, DTSISparseMoEFFN, RankMixer
├── baselines.py    # DLRM-MLP, DCNv2, AutoInt sharing the exact same SemanticFeatureEncoder
├── train.py        # NVIDIA CUDA training loop (AMP, TF32, torch.compile, dual optimizer)
└── experiments.py  # CLI benchmark suites (main, ablation, scaling, smoe, all)
tests/
└── test_rankmixer.py
```
