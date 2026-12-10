"""Zero-dependency unittest verification suite for RankMixer on Criteo-45M."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from rankmixer.config import CriteoSchema, RankMixerConfig
from rankmixer.data.criteo import (
    CRITEO_NUM_DENSE,
    CRITEO_NUM_SPARSE,
    build_synthetic_criteo,
    load_criteo_dataset,
    preprocess_criteo_tsv,
)
from rankmixer.data.loader import CriteoBatch, CriteoBatchLoader
from rankmixer.engine.metrics import binary_auc, count_parameters, estimate_dense_flops_per_batch
from rankmixer.models import (
    DLRMMLP,
    AutoInt,
    DCNv2,
    MultiHeadTokenMixing,
    PerTokenFFN,
    RankMixer,
)


def _make_dummy_schema() -> CriteoSchema:
    return CriteoSchema(
        num_dense_fields=CRITEO_NUM_DENSE,
        vocab_sizes=tuple(32 + (i % 4) * 16 for i in range(CRITEO_NUM_SPARSE)),
        train_rows=100,
        val_rows=20,
        test_rows=20,
    )


def _make_dummy_batch(schema: CriteoSchema, bsz: int = 8) -> CriteoBatch:
    g = torch.Generator().manual_seed(0)
    dense = torch.randn(bsz, schema.num_dense_fields, generator=g).abs().log1p()
    sparse = torch.stack(
        [torch.randint(0, v, (bsz,), generator=g, dtype=torch.int32) for v in schema.vocab_sizes],
        dim=1,
    )
    label = torch.randint(0, 2, (bsz,), generator=g).float()
    return CriteoBatch(dense=dense, sparse=sparse, label=label)


class TestRankMixerCriteo(unittest.TestCase):
    def test_multi_head_token_mixing_exact_eq3_eq4(self) -> None:
        bsz, t, d = 4, 8, 64
        dh = d // t
        x = torch.randn(bsz, t, d)
        mixer = MultiHeadTokenMixing(num_tokens=t, d_model=d)
        self.assertEqual(sum(p.numel() for p in mixer.parameters()), 0)

        s = mixer(x)
        self.assertEqual(s.shape, (bsz, t, d))

        for h in range(t):
            expected_sh = torch.cat([x[:, tok, h * dh : (h + 1) * dh] for tok in range(t)], dim=-1)
            self.assertTrue(torch.allclose(s[:, h, :], expected_sh, atol=1e-6))

        # Involution property when H == T
        self.assertTrue(torch.allclose(mixer(s), x, atol=1e-6))

    def test_per_token_ffn_matches_naive_loop(self) -> None:
        bsz, t, d = 5, 4, 32
        x = torch.randn(bsz, t, d)
        pffn = PerTokenFFN(num_tokens=t, d_model=d, expansion=2.0, dropout=0.0)
        pffn.eval()

        fused = pffn(x)
        naive_chunks = []
        for tok in range(t):
            h = F.gelu(x[:, tok, :] @ pffn.w1[tok] + pffn.b1[tok])
            y = h @ pffn.w2[tok] + pffn.b2[tok]
            naive_chunks.append(y)
        naive = torch.stack(naive_chunks, dim=1)
        self.assertTrue(torch.allclose(fused, naive, atol=1e-5))

    def test_binary_auc_with_ties(self) -> None:
        y_true = torch.tensor([0.0, 1.0, 0.0, 1.0])
        y_score = torch.tensor([0.1, 0.4, 0.4, 0.9])
        self.assertAlmostEqual(binary_auc(y_true, y_score), 0.875, places=6)

    def test_criteo_tsv_preprocess_and_mmap_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tsv_path = root / "train.txt"
            lines = []
            for r in range(50):
                label = str(r % 2)
                dense = [str(r + i) if (r + i) % 5 != 0 else "" for i in range(CRITEO_NUM_DENSE)]
                sparse = [
                    f"{(r % 3):08x}" if (r + j) % 7 != 0 else "" for j in range(CRITEO_NUM_SPARSE)
                ]
                lines.append("\t".join([label, *dense, *sparse]))
            tsv_path.write_text("\n".join(lines) + "\n", encoding="ascii")

            cache_dir = preprocess_criteo_tsv(tsv_path, root / "bin", min_freq=2)
            ds = load_criteo_dataset(cache_dir)
            self.assertEqual(ds.schema.train_rows, 40)
            self.assertEqual(ds.schema.val_rows, 5)
            self.assertEqual(ds.schema.test_rows, 5)

            loader = CriteoBatchLoader(ds.train, batch_size=16, shuffle=True, seed=7)
            seen = sum(b.label.shape[0] for b in loader)
            self.assertEqual(seen, 40)

    def test_synthetic_criteo_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = build_synthetic_criteo(Path(tmp) / "syn", num_rows=200, seed=1)
            self.assertEqual(ds.train.dense.shape, (160, CRITEO_NUM_DENSE))
            self.assertEqual(ds.train.sparse.shape, (160, CRITEO_NUM_SPARSE))
            self.assertEqual(ds.test.label.shape, (20,))

    def test_all_models_forward_backward_and_flops(self) -> None:
        schema = _make_dummy_schema()
        batch = _make_dummy_batch(schema, bsz=8)

        models = {
            "DLRM-MLP": DLRMMLP(schema, embed_dim=8, hidden_dims=(64, 32)),
            "DCNv2": DCNv2(schema, embed_dim=8, cross_layers=2, low_rank=16, deep_dims=(64, 32)),
            "AutoInt": AutoInt(schema, embed_dim=8, d_model=32, num_layers=2, num_heads=4),
            "RM-Dense": RankMixer(
                schema, RankMixerConfig(embed_dim=8, num_tokens=4, d_model=32, num_layers=2)
            ),
            "RM-NoSkip": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8, num_tokens=4, d_model=32, num_layers=2, use_skip=False
                ),
            ),
            "RM-NoMix": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8, num_tokens=4, d_model=32, num_layers=2, mixing_mode="none"
                ),
            ),
            "RM-NoLN": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8, num_tokens=4, d_model=32, num_layers=2, use_layernorm=False
                ),
            ),
            "RM-SharedFFN": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8, num_tokens=4, d_model=32, num_layers=2, ffn_mode="shared"
                ),
            ),
            "RM-ConcatMLP": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8,
                    num_tokens=4,
                    d_model=32,
                    num_layers=2,
                    mixing_mode="all_concat_mlp",
                ),
            ),
            "RM-AllShare": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8, num_tokens=4, d_model=32, num_layers=2, mixing_mode="all_share"
                ),
            ),
            "RM-SelfAttn": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8,
                    num_tokens=4,
                    d_model=32,
                    num_layers=2,
                    mixing_mode="self_attention",
                ),
            ),
            "RM-DTSI-SMoE": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8,
                    num_tokens=4,
                    d_model=32,
                    num_layers=2,
                    ffn_mode="dtsi_smoe",
                    num_experts=4,
                    target_sparsity=0.5,
                ),
            ),
            "RM-Vanilla-SMoE": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8,
                    num_tokens=4,
                    d_model=32,
                    num_layers=2,
                    ffn_mode="vanilla_smoe",
                    num_experts=4,
                    target_sparsity=0.5,
                ),
            ),
            "RM-Balanced-SMoE": RankMixer(
                schema,
                RankMixerConfig(
                    embed_dim=8,
                    num_tokens=4,
                    d_model=32,
                    num_layers=2,
                    ffn_mode="balanced_smoe",
                    num_experts=4,
                    target_sparsity=0.5,
                ),
            ),
        }

        for name, model in models.items():
            with self.subTest(model=name):
                model.train()
                out = model(batch)
                self.assertEqual(out.logits.shape, (8,))
                loss = F.binary_cross_entropy_with_logits(out.logits, batch.label)
                if out.aux_logits is not None:
                    loss = 0.5 * (
                        loss + F.binary_cross_entropy_with_logits(out.aux_logits, batch.label)
                    )
                if out.reg_loss is not None:
                    loss = loss + out.reg_loss
                loss.backward()

                if name == "RM-DTSI-SMoE":
                    blk_ffn = model.blocks[0].ffn
                    self.assertIsNotNone(blk_ffn.router_train_w.grad)
                    self.assertIsNotNone(blk_ffn.router_infer_w.grad)

                model.eval()
                eval_out = model(batch)
                self.assertIsNone(eval_out.aux_logits)
                flops = estimate_dense_flops_per_batch(model, batch, batch_size=512)
                self.assertGreater(flops, 0)
                params = count_parameters(model)
                self.assertGreater(params["dense"], 0)
                self.assertGreater(params["sparse"], 0)


if __name__ == "__main__":
    unittest.main()
